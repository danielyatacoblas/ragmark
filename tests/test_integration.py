"""End to end with the real modules (no stubs): ingest, hybrid retrieval, generation
with MockLLM, citations, API. Still offline and free."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from ragmark.api import Settings, create_app
from ragmark.chunk import HeadingChunker
from ragmark.embed import FakeEmbedder
from ragmark.llm.mock import MockLLM
from ragmark.pipeline import ingest
from ragmark.store import SQLiteVecStore

CORPUS = Path(__file__).resolve().parent.parent / "corpora" / "ragmark-demo-es" / "docs"


def test_api_query_with_generation(tmp_path: Path) -> None:
    db = tmp_path / "i.db"
    emb = FakeEmbedder()
    with SQLiteVecStore(db, emb.spec, emb.dim) as store:
        ingest([CORPUS], store, emb, HeadingChunker())
    llm = MockLLM(["La constante k de RRF suele valer 60 [1]."])
    app = create_app(Settings(db=str(db)), llm=llm)
    client: Any = TestClient(app)

    health = client.get("/health").json()
    assert health["docs"] == 14 and health["embedder"] == "fake:256"

    body = client.post(
        "/query",
        json={
            "question": "¿Qué valor tiene la constante k en RRF?",
            "method": "hybrid",
            "generate": True,
        },
    ).json()
    assert body["method"] == "hybrid"
    assert Path(body["hits"][0]["source"]).name == "rrf.md"
    assert {"bm25", "vector", "rrf"} & set(body["hits"][0]["scores"])
    assert body["answer"]["source"] == "synthetic"  # mock output is labeled as such
    citation = body["answer"]["citations"][0]
    assert citation["marker"] == 1 and citation["supported"] is True
    assert body["cost_usd_estimated"] == 0

    for method in ("vector", "bm25", "full"):
        r = client.post("/query", json={"question": "pgvector HNSW", "method": method})
        assert r.status_code == 200, r.text
