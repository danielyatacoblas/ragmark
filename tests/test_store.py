from __future__ import annotations

from pathlib import Path

import pytest

from ragmark.chunk import HeadingChunker, chunk_documents
from ragmark.embed import FakeEmbedder
from ragmark.models import Document
from ragmark.store import EmbedderMismatchError, SQLiteVecStore
from ragmark.store.sqlite_vec import fts_query

EMB = FakeEmbedder(64)


def make_doc(doc_id: str, text: str) -> Document:
    return Document(id=doc_id, source=f"{doc_id}.md", text=text, format="md")


def add(store: SQLiteVecStore, doc: Document) -> int:
    chunks = chunk_documents([doc], HeadingChunker(200, 20))
    store.upsert_document(doc, chunks, EMB.embed_documents([c.text for c in chunks]))
    return len(chunks)


@pytest.fixture
def store(tmp_path: Path) -> SQLiteVecStore:
    s = SQLiteVecStore(tmp_path / "idx.db", EMB.spec, EMB.dim)
    add(s, make_doc("a", "# Gatos\n\nLos gatos duermen mucho.\n\n## Comida\n\nComen pescado."))
    add(s, make_doc("b", "# Trenes\n\nEl tren sale a las nueve desde la estación central."))
    return s


def test_round_trip_vector(store: SQLiteVecStore) -> None:
    text = "Trenes\n\nEl tren sale a las nueve desde la estación central."
    hits = store.search_vector(EMB.embed_query(text), k=5)
    assert hits[0].chunk.text == text
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert hits[0].source == "b.md" and hits[0].method == "vector"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert len(hits) == store.count_chunks() == 3


def test_bm25(store: SQLiteVecStore) -> None:
    hits = store.search_bm25("¿a qué hora sale el TREN?", k=5)
    assert hits[0].chunk.doc_id == "b" and hits[0].score > 0 and hits[0].method == "bm25"
    assert store.search_bm25("estacion")[0].chunk.doc_id == "b"  # diacritics folded
    assert store.search_bm25("???") == []
    assert store.search_bm25("zzzz inexistente") == []


@pytest.mark.parametrize("q", ['"unbalanced', "gatos AND (", "NEAR(x y)", "col:val*", "-x"])
def test_bm25_survives_fts_syntax(store: SQLiteVecStore, q: str) -> None:
    store.search_bm25(q)  # must not raise sqlite3.OperationalError


def test_fts_query() -> None:
    assert fts_query('Hola "mundo" hola AND (x)') == '"hola" OR "mundo" OR "and" OR "x"'
    assert fts_query("¿?") == ""


def test_upsert_replaces(store: SQLiteVecStore) -> None:
    add(store, make_doc("a", "# Gatos\n\nSolo una línea nueva."))
    assert store.count_documents() == 2
    assert store.count_chunks() == 2
    assert store.search_bm25("pescado") == []
    assert len(store.search_vector(EMB.embed_query("gatos"), k=10)) == 2
    store.delete_document("a")
    assert store.count_chunks() == 1 and store.get_document("a") is None


def test_get_document(store: SQLiteVecStore) -> None:
    doc = store.get_document("b")
    assert doc is not None and doc.text.startswith("# Trenes")


def test_reopen_and_mismatch(tmp_path: Path, store: SQLiteVecStore) -> None:
    path = store.path
    store.close()
    with SQLiteVecStore(path) as again:
        assert again.embedder_spec == "fake:64" and again.dim == 64
        assert again.count_chunks() == 3
    with pytest.raises(EmbedderMismatchError):
        SQLiteVecStore(path, "fake:128", 128)
    with pytest.raises(EmbedderMismatchError):
        SQLiteVecStore(path, "fake:64", 32)
    with pytest.raises(ValueError, match="new index"):
        SQLiteVecStore(tmp_path / "new.db")


def test_bad_vectors(store: SQLiteVecStore) -> None:
    doc = make_doc("c", "# X\n\ny")
    chunks = chunk_documents([doc], HeadingChunker())
    with pytest.raises(EmbedderMismatchError):
        store.upsert_document(doc, chunks, [[0.1] * 8])
    with pytest.raises(ValueError):
        store.upsert_document(doc, chunks, [])
    with pytest.raises(EmbedderMismatchError):
        store.search_vector([0.0] * 8)
    assert store.search_vector(EMB.embed_query("x"), k=0) == []


def test_large_k_is_capped(store: SQLiteVecStore) -> None:
    assert len(store.search_vector(EMB.embed_query("gatos"), k=10_000)) == 3
