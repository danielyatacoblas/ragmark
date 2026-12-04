"""HTTP API over a real temp SQLite index; retriever, LLM and generation are stubs."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import ragmark.generate
import ragmark.retrieve.factory
from ragmark.api import Settings, create_app
from ragmark.api import app as app_module
from ragmark.api.app import resolve_inside
from ragmark.chunk import ChunkConfig, build_chunker
from ragmark.embed import Embedder, make_embedder
from ragmark.generate import Answer, Citation
from ragmark.llm.base import LLMResponse, Message
from ragmark.pipeline import ingest
from ragmark.retrieve.base import RetrievalResult
from ragmark.store import SQLiteVecStore
from ragmark.store.base import Store

QUESTION = "¿Cuántos días tengo para devolver un producto?"


@dataclass(slots=True)
class Resp:
    status: int
    body: Any


class Api:
    """Typed wrapper: starlette's TestClient is untyped here (it prefers httpx2)."""

    def __init__(self, app: FastAPI) -> None:
        self._client: Any = TestClient(app)

    def get(self, path: str) -> Resp:
        r = self._client.get(path)
        return Resp(r.status_code, r.json())

    def post(self, path: str, payload: dict[str, Any]) -> Resp:
        r = self._client.post(path, json=payload)
        return Resp(r.status_code, r.json())


class StubRetriever:
    def __init__(self, name: str, store: Store) -> None:
        self.name = name
        self.store = store

    def retrieve(self, query: str, k: int = 5) -> RetrievalResult:
        hits = self.store.search_bm25(query, k)
        return RetrievalResult(
            query=query, hits=hits, method=self.name, latency_ms={"retrieve": 1.0}
        )


class StubBuilder:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, name: str, store: Store, embedder: Embedder, **opts: Any) -> StubRetriever:
        self.calls.append(name)
        return StubRetriever(name, store)


class StubLLM:
    provider = "mock"
    model = "stub"

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        cache_prefix: str | None = None,
    ) -> LLMResponse:
        return LLMResponse(text="ok [1]", provider="mock", model="stub", source="synthetic")


@pytest.fixture
def settings(tmp_path: Path, examples: Path) -> Settings:
    db = tmp_path / "idx.db"
    emb = make_embedder("fake")
    with SQLiteVecStore(db, emb.spec, emb.dim) as store:
        ingest([examples], store, emb, build_chunker(ChunkConfig()))
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "tiny.yaml").write_text("name: tiny\n", encoding="utf-8")
    return Settings(db=str(db), ingest_root=str(examples), bench_root=str(bench))


@pytest.fixture
def builder() -> StubBuilder:
    return StubBuilder()


@pytest.fixture
def client(settings: Settings, builder: StubBuilder) -> Api:
    return Api(create_app(settings, retriever_builder=builder))


def test_health(client: Api) -> None:
    body = client.get("/health").body
    assert body["status"] == "ok" and body["store"] == "sqlite"
    assert body["embedder"] == "fake:256" and body["docs"] == 4 and body["chunks"] > 0


def test_query_retrieval_only(client: Api, builder: StubBuilder) -> None:
    r = client.post("/query", {"question": QUESTION, "k": 3, "method": "bm25"})
    assert r.status == 200
    body = r.body
    assert builder.calls == ["bm25"]
    assert body["method"] == "bm25" and body["answer"] is None
    assert [h["rank"] for h in body["hits"]] == [1, 2, 3]
    assert "politica-devoluciones" in body["hits"][0]["source"]
    assert set(body["hits"][0]) == {
        "rank",
        "chunk_id",
        "source",
        "score",
        "scores",
        "headings",
        "text",
    }
    assert body["latency_ms"]["retrieve"] == 1.0 and body["latency_ms"]["total"] > 0
    assert body["source"] == "local:ragmark" and body["cost_usd_estimated"] == 0.0


def test_query_validation(client: Api) -> None:
    assert client.post("/query", {"question": "x", "k": 0}).status == 422
    assert client.post("/query", {"question": "x", "method": "magic"}).status == 422
    assert client.post("/query", {"question": ""}).status == 422


def test_generate_needs_llm(client: Api, builder: StubBuilder) -> None:
    r = client.post("/query", {"question": QUESTION, "generate": True})
    assert r.status == 400 and "RAGMARK_LLM" in r.body["detail"]
    assert builder.calls == []  # rejected before retrieval


def test_generate_with_llm(
    settings: Settings, builder: StubBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_generate(question: str, result: RetrievalResult, llm: Any) -> Answer:
        top = result.hits[0]
        return Answer(
            question=question,
            text=f"{llm.complete([]).text}",
            citations=[Citation(1, top.chunk.id, top.source, supported=True)],
            context_chunk_ids=[h.chunk.id for h in result.hits],
            source="synthetic",
            latency_ms=2.0,
            cost_usd_estimated=0.001,
        )

    monkeypatch.setattr(ragmark.generate, "generate_answer", fake_generate)
    client = Api(create_app(settings, retriever_builder=builder, llm=StubLLM()))
    body = client.post("/query", {"question": QUESTION, "generate": True}).body
    answer = body["answer"]
    assert answer["text"] == "ok [1]" and answer["source"] == "synthetic"
    assert answer["citations"][0]["chunk_id"] == body["hits"][0]["chunk_id"]
    assert answer["citations"][0]["supported"] is True and answer["citations"][0]["marker"] == 1
    assert body["cost_usd_estimated"] == pytest.approx(0.001)
    assert body["latency_ms"]["generate"] == 2.0
    assert body["method"] == "hybrid"  # default


def test_default_builder_uses_factory(
    settings: Settings, builder: StubBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ragmark.retrieve.factory, "build_retriever", builder)
    r = Api(create_app(settings)).post("/query", {"question": QUESTION})
    assert r.status == 200 and builder.calls == ["hybrid"]


def test_not_implemented_is_501(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("wip")

    monkeypatch.setattr(ragmark.retrieve.factory, "build_retriever", boom)
    r = Api(create_app(settings)).post("/query", {"question": QUESTION})
    assert r.status == 501


def test_embedder_mismatch_is_409(settings: Settings) -> None:
    other = Settings(db=settings.db, embedder="fake:64")
    assert Api(create_app(other)).get("/health").status == 409


def test_ingest(tmp_path: Path, examples: Path) -> None:
    db = str(tmp_path / "new.db")
    client = Api(create_app(Settings(db=db, ingest_root=str(examples))))
    r = client.post("/ingest", {"paths": ["rag-hibrido.md"]})
    assert r.status == 200, r.body
    body = r.body
    assert body["documents"] == 1 and body["chunks"] > 0
    assert body["total_documents"] == 1 and body["skipped"] == []
    assert client.post("/ingest", {"paths": ["nope.md"]}).status == 404
    assert client.post("/ingest", {"paths": []}).status == 422


@pytest.mark.parametrize(
    "path", ["../pyproject.toml", "..", "sub/../../x", str(Path(__file__).resolve())]
)
def test_ingest_rejects_paths_outside_root(client: Api, path: str) -> None:
    r = client.post("/ingest", {"paths": ["rag-hibrido.md", path]})
    assert r.status == 403


def test_ingest_disabled_without_root(tmp_path: Path) -> None:
    client = Api(create_app(Settings(db=str(tmp_path / "x.db"))))
    assert client.post("/ingest", {"paths": ["a.md"]}).status == 403


def test_resolve_inside(tmp_path: Path) -> None:
    assert resolve_inside(tmp_path, "a/b.md") == (tmp_path / "a" / "b.md").resolve()
    assert resolve_inside(tmp_path, ".") == tmp_path.resolve()


def test_eval_run(client: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.post("/eval/run", {"config": "../idx.db"}).status == 403
    assert client.post("/eval/run", {"config": "missing.yaml"}).status == 404

    monkeypatch.setitem(sys.modules, "ragmark.bench.runner", None)
    assert client.post("/eval/run", {"config": "tiny.yaml"}).status == 501

    seen: list[Path] = []

    def run_bench(path: Path) -> dict[str, Any]:
        seen.append(path)
        return {"recall@5": 1.0}

    fake = types.ModuleType("ragmark.bench.runner")
    fake.run_bench = run_bench  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ragmark.bench.runner", fake)
    r = client.post("/eval/run", {"config": "tiny.yaml"})
    assert r.status == 200
    assert r.body == {"config": "tiny.yaml", "result": {"recall@5": 1.0}}
    assert seen[0].name == "tiny.yaml"


def test_module_level_app_is_lazy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGMARK_DB", str(tmp_path / "lazy.db"))
    monkeypatch.setattr(app_module, "_app", None)
    lazy: Any = app_module.app
    assert isinstance(lazy, FastAPI)
    assert Api(lazy).get("/health").body["docs"] == 0
