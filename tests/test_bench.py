from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

import ragmark.generate.answer as answer_module
from ragmark.bench.config import LLMSpecs, RunConfig, load_bench_config
from ragmark.bench.cost_model import Usage, cost_per_1k, usage_cost
from ragmark.bench.runner import (
    PENDING_DATA,
    PENDING_LOCAL_MODELS,
    PENDING_OLLAMA,
    PENDING_SPEND,
    pending_reason,
    run_bench,
)
from ragmark.bench.vertex_rag import VertexRagEngineRetriever
from ragmark.embed.base import Embedder
from ragmark.generate.answer import Answer, Citation
from ragmark.llm.base import ALLOW_SPEND_ENV, LLMResponse, Message, SpendNotAllowedError
from ragmark.pipeline import search
from ragmark.retrieve.base import RetrievalResult
from ragmark.store.base import Store

FIX = Path(__file__).parent / "fixtures" / "bench"

# -- cost model ---------------------------------------------------------------


def test_local_usage_is_free() -> None:
    assert usage_cost(Usage("ollama:qwen3:8b", 10_000, 5_000)) == (0.0, None)
    assert usage_cost(Usage("synthetic", 10_000)) == (0.0, None)


def test_paid_usage_uses_price_table() -> None:
    # claude-haiku-5-5: $0.10 in, $0.50 out per MTok (ragmark.cost, 2026-12-03).
    # 2 queries x (1,000 in + 200 out) = 2,000 in + 400 out
    # = 0.0002 + 0.0002 = $0.0004 total -> $0.2 per 1,000 queries.
    usages = [Usage("live:anthropic:claude-haiku-5-5", 1_000, 200)] * 2
    est = cost_per_1k(usages, n_queries=2)
    assert est.usd_total == pytest.approx(0.0004)
    assert est.usd_per_1k_queries == pytest.approx(0.2)
    assert est.price_sources and est.price_sources[0].startswith("https://")


def test_cost_pending_when_price_table_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ragmark.cost", None)  # import now raises ImportError
    est = cost_per_1k([Usage("claude-haiku-5-5", 1_000)], 1)
    assert est.usd_per_1k_queries is None
    assert est.note is not None
    assert cost_per_1k([Usage("ollama:x", 1_000)], 4).usd_per_1k_queries == 0.0


# -- vertex adapter (httpx.MockTransport only) ----------------------------------


def _vertex(handler: Any, corpus: str | None = "projects/p/locations/l/ragCorpora/7") -> Any:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return VertexRagEngineRetriever(
        "p", "l", rag_corpus=corpus, token_provider=lambda: "tok", client=client
    )


def test_vertex_refuses_without_spend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ALLOW_SPEND_ENV, raising=False)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={})

    with pytest.raises(SpendNotAllowedError):
        _vertex(handler).retrieve("q")
    assert calls == []


def test_vertex_retrieve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ALLOW_SPEND_ENV, "1")
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        contexts = [
            {"sourceUri": "gs://b/docs/horario.md", "text": "abre a las 8", "score": 0.9},
            {"sourceUri": "gs://b/docs/envios.md", "text": "15 soles", "distance": 0.4},
        ]
        return httpx.Response(200, json={"contexts": {"contexts": contexts}})

    result = _vertex(handler).retrieve("¿hora?", k=2)
    assert (
        seen["url"]
        == "https://l-aiplatform.googleapis.com/v1/projects/p/locations/l:retrieveContexts"
    )
    assert seen["auth"] == "Bearer tok"
    assert seen["body"]["query"] == {"text": "¿hora?", "rag_retrieval_config": {"top_k": 2}}
    rag = seen["body"]["vertex_rag_store"]["rag_resources"][0]["rag_corpus"]
    assert rag == "projects/p/locations/l/ragCorpora/7"
    assert result.source == "live:vertex:rag-engine"
    assert [Path(h.source).name for h in result.hits] == ["horario.md", "envios.md"]
    assert [h.score for h in result.hits] == pytest.approx([0.9, 0.6])


def test_vertex_corpus_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ALLOW_SPEND_ENV, "1")
    log: list[tuple[str, str]] = []
    corpus = "projects/p/locations/l/ragCorpora/42"

    def handler(request: httpx.Request) -> httpx.Response:
        log.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path.endswith("/ragCorpora"):
            return httpx.Response(200, json={"name": "projects/p/locations/l/operations/1"})
        if request.method == "GET":
            return httpx.Response(200, json={"done": True, "response": {"name": corpus}})
        return httpx.Response(200, json={"name": "op"})

    vertex = _vertex(handler, corpus=None)
    op = vertex.create_corpus("ragmark-bench")
    vertex.wait_operation(op, poll_s=0)
    assert vertex.rag_corpus == corpus
    vertex.import_files(["gs://b/docs/"], chunk_size=512, chunk_overlap=50)
    vertex.delete_corpus()
    assert vertex.rag_corpus is None
    assert log == [
        ("POST", "/v1/projects/p/locations/l/ragCorpora"),
        ("GET", "/v1/projects/p/locations/l/operations/1"),
        ("POST", f"/v1/{corpus}/ragFiles:import"),
        ("DELETE", f"/v1/{corpus}"),
    ]


# -- config and pending rules ----------------------------------------------------


def test_shipped_configs_load() -> None:
    root = Path(__file__).resolve().parent.parent
    for name in ("demo-es", "es", "en"):
        cfg = load_bench_config(root / "configs" / "bench" / f"{name}.yaml")
        assert cfg.root == root
        ids = {c.id for c in cfg.configs}
        assert {"C0", "C1", "C2", "C3", "C4", "C5", "C6", "V1", "V2"} <= ids
        assert all(c.requires_spend for c in cfg.configs if c.id in ("V1", "V2"))


def test_config_validation(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "name: x\ncorpus: {type: dir, path: d}\nconfigs:\n  - {id: C0, retriever: none}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="closed-book"):
        load_bench_config(path)
    path.write_text("name: x\ncorpus: {type: web}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="corpus type"):
        load_bench_config(path)


def test_pending_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ALLOW_SPEND_ENV, raising=False)

    def up() -> bool:
        return True

    def down() -> bool:
        return False

    vector = RunConfig("C1", "v", "vector")
    assert pending_reason(vector, "fake:64", down) is None
    assert pending_reason(vector, "bge-m3", up, local_models=down) == PENDING_LOCAL_MODELS
    flagged = RunConfig("V1", "v", "vertex", requires_spend=True)
    assert pending_reason(flagged, "fake:64", up) == PENDING_SPEND
    paid_llm = RunConfig("C0", "c", "none", llm=LLMSpecs(generation="anthropic:claude-haiku-5-5"))
    assert pending_reason(paid_llm, "fake:64", up) == PENDING_SPEND
    paid_embed = RunConfig("V2", "v", "vector", embedder="vertex:gemini-embedding-001")
    assert pending_reason(paid_embed, "fake:64", up) == PENDING_SPEND
    ollama = RunConfig("C0", "c", "none", llm=LLMSpecs(generation="ollama:qwen3:8b"))
    assert pending_reason(ollama, "fake:64", down) == PENDING_OLLAMA
    assert pending_reason(ollama, "fake:64", up) is None
    local_rr = RunConfig("C5", "c", "hybrid", reranker="local:some-model")
    assert pending_reason(local_rr, "fake:64", up, local_models=down) == PENDING_LOCAL_MODELS
    monkeypatch.setenv(ALLOW_SPEND_ENV, "1")
    assert pending_reason(flagged, "fake:64", up) is None


# -- runner end to end (temp SQLite index, fake embedder, stub retriever) --------


class StubRetriever:
    def __init__(self, name: str, store: Store, embedder: Embedder) -> None:
        self.name = name
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, k: int = 5) -> RetrievalResult:
        method = "bm25" if self.name == "bm25" else "vector"
        hits = search(self.store, self.embedder, query, k, method=method)
        return RetrievalResult(query=query, hits=hits, method=self.name, source="local:test")


def stub_factory(name: str, store: Store, embedder: Embedder, **opts: Any) -> StubRetriever:
    return StubRetriever(name, store, embedder)


class JudgeStub:
    """Synthetic LLM: answers judge prompts with fixed valid JSON."""

    provider = "stub"
    model = "stub-judge"

    def complete(self, messages: list[Message], **_: Any) -> LLMResponse:
        prompt = messages[-1].content
        if "atomic factual claims" in prompt:
            text = '{"claims": [{"claim": "x", "supported": true}]}'
        else:
            text = '{"score": 1.0, "reason": "ok"}'
        return LLMResponse(
            text, self.provider, self.model, "synthetic", tokens_in=50, tokens_out=10
        )


def fake_generate(question: str, result: RetrievalResult, llm: Any) -> Answer:
    return Answer(
        question=question,
        text="No lo sé.",
        citations=[Citation(1, h.chunk.id, h.source) for h in result.hits[:1]],
        context_chunk_ids=[h.chunk.id for h in result.hits],
        source="synthetic",
        tokens_in=30,
        tokens_out=5,
    )


def _write_config(tmp_path: Path, extra_corpus: str = "") -> Path:
    docs = (FIX / "docs").as_posix()
    queries = (FIX / "queries.json").as_posix()
    path = tmp_path / "bench.yaml"
    path.write_text(
        f"""
name: tiny
lang: es
embedder: "fake:64"
chunker: {{strategy: heading, size: 400, overlap: 0}}
corpus:
  - {{id: tiny, type: dir, path: "{docs}", queries: "{queries}"}}
{extra_corpus}
k: 2
k_values: [1, 3]
repetitions: 2
configs:
  - {{id: C1, retriever: vector}}
  - {{id: C2, retriever: bm25}}
  - id: C0
    retriever: none
    llm: {{generation: "mock", judge: "mock"}}
    corpora: [tiny]
  - id: C4
    retriever: hybrid
    contextual: true
    llm: {{contextual: "ollama:qwen3:8b"}}
  - {{id: C5, retriever: hybrid, reranker: "local:m"}}
  - {{id: V1, retriever: vertex, requires_spend: true}}
""",
        encoding="utf-8",
    )
    return path


def test_run_bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ALLOW_SPEND_ENV, raising=False)
    monkeypatch.setattr(answer_module, "generate_answer", fake_generate)
    missing = "  - {id: gone, type: squad, path: no/such/file.json}"
    out = tmp_path / "results"
    report = run_bench(
        _write_config(tmp_path, missing),
        out_dir=out,
        retriever_factory=stub_factory,
        llm_factory=lambda spec: JudgeStub(),
        ollama_check=lambda: False,
        local_models_check=lambda: False,
    )
    written = json.loads(Path(report["output_path"]).read_text(encoding="utf-8"))
    assert Path(report["output_path"]).parent == out
    assert Path(report["output_path"]).name.startswith("tiny-")
    meta = written["meta"]
    assert isinstance(meta["git_commit"], str) and meta["git_commit"]
    assert meta["embedder"] == "fake:64"
    assert meta["python"]
    assert meta["prices"]["consulted"] == "2026-12-03"

    runs = {(r["config"], r["corpus"]): r for r in written["runs"]}
    c2 = runs[("C2", "tiny")]
    assert c2["status"] == "done"
    assert c2["sources"] == ["local:test"]
    assert c2["index"]["documents"] == 3
    retrieval = c2["retrieval"]
    assert retrieval["n_items"] == 3
    # 3 documents, k=3: every document is retrieved, so recall@3 is exactly 1.
    assert retrieval["aggregates"]["recall@3"]["mean"] == 1.0
    assert set(retrieval["aggregates"]) >= {"recall@1", "hit@3", "mrr@3", "ndcg@3", "latency_ms"}
    assert retrieval["rows"][0]["retrieved"][0].endswith(".md")

    c0 = runs[("C0", "tiny")]
    assert c0["status"] == "done"
    assert "retrieval" not in c0
    assert len(c0["generation"]) == 2  # repetitions
    agg = c0["generation"][0]["aggregates"]
    assert agg["answer_relevance"]["mean"] == 1.0
    assert agg["faithfulness"]["n"] == 0  # closed-book: no contexts to judge
    assert c0["cost"]["generation"]["usd_per_1k_queries"] == 0.0  # synthetic

    assert runs[("C4", "tiny")]["reason"] == PENDING_OLLAMA
    assert runs[("C5", "tiny")]["reason"] == PENDING_LOCAL_MODELS
    assert runs[("V1", "tiny")]["reason"] == PENDING_SPEND
    assert runs[("C1", "gone")]["status"] == "pending"
    assert runs[("C1", "gone")]["reason"] == PENDING_DATA
    assert ("C0", "gone") not in runs  # restricted to corpus tiny
    assert "error" in written["corpora"][1]
