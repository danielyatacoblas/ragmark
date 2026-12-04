from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ragmark.chunk import HeadingChunker
from ragmark.embed import FakeEmbedder
from ragmark.models import Chunk, SearchHit
from ragmark.pipeline import ingest
from ragmark.retrieve import (
    BM25Index,
    ContextTooLargeError,
    FullContextRetriever,
    build_retriever,
    rrf_fuse,
    tokenize,
)
from ragmark.store import SQLiteVecStore


def hit(cid: str, score: float, method: str) -> SearchHit:
    return SearchHit(Chunk(cid, "d", 0, cid), score, "s.md", method)


def test_tokenize_folds_accents() -> None:
    assert tokenize("¿Política de DEVOLUCIÓN?") == ["politica", "de", "devolucion"]


def test_bm25_hand_computed() -> None:
    # N=2, "gato" appears in doc a only: df=1 -> idf = ln(1 + (2-1+0.5)/(1+0.5)) = ln 2.
    # doc a has 2 tokens, avgdl = (2+3)/2 = 2.5, tf=1:
    # score = ln2 * 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * 2/2.5)) = ln2 * 2.2 / 2.02
    index = BM25Index.build([("a", "gato negro"), ("b", "perro muy negro")])
    [(doc_id, score)] = index.search("gato")
    assert doc_id == "a"
    assert score == pytest.approx(math.log(2) * 2.2 / 2.02)
    assert index.search("nada") == []
    both = index.search("negro")
    assert [d for d, _ in both] == ["a", "b"]  # shorter doc wins at equal tf


def test_bm25_json_round_trip() -> None:
    index = BM25Index.build([("a", "gato negro"), ("b", "perro muy negro")])
    data = json.loads(json.dumps(index.to_json()))
    assert data["format"] == "ragmark-bm25/1" and data["n_docs"] == 2
    again = BM25Index.from_json(data)
    assert again.search("negro perro") == index.search("negro perro")


def test_rrf_hand_computed() -> None:
    fused = rrf_fuse(
        {
            "bm25": [hit("x", 9.0, "bm25"), hit("y", 5.0, "bm25")],
            "vector": [hit("y", 0.9, "vector")],
        },
        k=60,
    )
    assert [h.chunk.id for h in fused] == ["y", "x"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0].scores == {
        "bm25": 5.0,
        "bm25_rank": 2.0,
        "vector": 0.9,
        "vector_rank": 1.0,
        "rrf": pytest.approx(1 / 62 + 1 / 61),
    }
    assert fused[1].score == pytest.approx(1 / 61) and fused[1].method == "hybrid"


def test_rrf_ties_are_deterministic() -> None:
    fused = rrf_fuse({"a": [hit("p", 1, "a")], "b": [hit("q", 1, "b")]}, top_k=1)
    assert [h.chunk.id for h in fused] == ["p"]


@pytest.fixture
def store(tmp_path: Path, examples: Path) -> SQLiteVecStore:
    emb = FakeEmbedder()
    s = SQLiteVecStore(tmp_path / "i.db", emb.spec, emb.dim)
    ingest([examples], s, emb, HeadingChunker())
    return s


@pytest.mark.parametrize("name", ["vector", "bm25", "hybrid"])
def test_retrievers_on_examples(store: SQLiteVecStore, name: str) -> None:
    retriever = build_retriever(name, store, FakeEmbedder())
    result = retriever.retrieve("¿Cuántos días de vacaciones tengo al año?", k=3)
    assert result.method == name and len(result.hits) == 3
    assert Path(result.hits[0].source).name == "manual-bienvenida.docx"
    assert result.latency_ms["total"] >= 0
    assert f"{name}_rank" in result.hits[0].scores or name == "hybrid"


def test_hybrid_keeps_both_scores(store: SQLiteVecStore) -> None:
    result = build_retriever("hybrid", store, FakeEmbedder()).retrieve("vacaciones", k=5)
    top = result.hits[0]
    assert {"bm25", "vector", "rrf"} <= set(top.scores)
    assert result.source == "local:fake:256"
    assert result.data["lexical_impl"] == "bm25"


def test_full_context(store: SQLiteVecStore) -> None:
    result = build_retriever("full", store, FakeEmbedder()).retrieve("x")
    assert result.method == "full" and len(result.hits) == 4
    assert result.data["full_context"] is True
    small = FullContextRetriever(store, max_tokens=10)
    with pytest.raises(ContextTooLargeError):
        small.retrieve("x")
    fallback = build_retriever("full", store, FakeEmbedder(), max_tokens=10).retrieve("vacaciones")
    assert fallback.method == "hybrid" and fallback.data["full_context"] is False


def test_unknown_retriever(store: SQLiteVecStore) -> None:
    with pytest.raises(ValueError):
        build_retriever("magic", store, FakeEmbedder())
