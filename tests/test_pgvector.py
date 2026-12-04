"""PgVectorStore: mirrors tests/test_store.py.

Database tests run only when ``RAGMARK_PG_DSN`` points at a Postgres with pgvector
(CI service container). Each test uses its own table prefix and drops it afterwards.
"""

from __future__ import annotations

import os
import sys
import uuid
from collections.abc import Iterator

import pytest

from ragmark.chunk import HeadingChunker, chunk_documents
from ragmark.embed import FakeEmbedder
from ragmark.models import Document
from ragmark.store import EmbedderMismatchError
from ragmark.store.pgvector import LEXICAL_METHOD, MAX_K, PgVectorStore, ts_query, vector_literal

EMB = FakeEmbedder(64)
DSN = os.environ.get("RAGMARK_PG_DSN", "")
needs_pg = pytest.mark.skipif(not DSN, reason="set RAGMARK_PG_DSN to run Postgres tests")


def make_doc(doc_id: str, text: str) -> Document:
    return Document(id=doc_id, source=f"{doc_id}.md", text=text, format="md")


def add(store: PgVectorStore, doc: Document) -> int:
    chunks = chunk_documents([doc], HeadingChunker(200, 20))
    store.upsert_document(doc, chunks, EMB.embed_documents([c.text for c in chunks]))
    return len(chunks)


@pytest.fixture
def prefix() -> Iterator[str]:
    name = f"t_{uuid.uuid4().hex[:10]}_"
    yield name
    with PgVectorStore(DSN, EMB.spec, EMB.dim, table_prefix=name) as s:
        s.drop()


@pytest.fixture
def store(prefix: str) -> Iterator[PgVectorStore]:
    s = PgVectorStore(DSN, EMB.spec, EMB.dim, table_prefix=prefix)
    add(s, make_doc("a", "# Gatos\n\nLos gatos duermen mucho.\n\n## Comida\n\nComen pescado."))
    add(s, make_doc("b", "# Trenes\n\nEl tren sale a las nueve desde la estación central."))
    yield s
    s.close()


# -- offline -------------------------------------------------------------------------


def test_ts_query() -> None:
    assert ts_query('Hola "mundo" hola AND (x)') == "'hola' | 'mundo' | 'and' | 'x'"
    assert ts_query("ESTACIÓN foo_bar o'k") == "'estacion' | 'foo' | 'bar' | 'o' | 'k'"
    assert ts_query("¿?") == ""


def test_vector_literal() -> None:
    assert vector_literal([0.5, 1, -2e-05]) == "[0.5,1.0,-2e-05]"


def test_bad_prefix_rejected_before_connecting() -> None:
    with pytest.raises(ValueError, match="table_prefix"):
        PgVectorStore("postgresql://unused", table_prefix='x"; DROP TABLE y; --')


def test_missing_psycopg_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "psycopg", None)
    with pytest.raises(ImportError, match="uv sync --extra pg"):
        PgVectorStore("postgresql://unused")


# -- database ------------------------------------------------------------------------


@needs_pg
def test_round_trip_vector(store: PgVectorStore) -> None:
    text = "Trenes\n\nEl tren sale a las nueve desde la estación central."
    hits = store.search_vector(EMB.embed_query(text), k=5)
    assert hits[0].chunk.text == text
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert hits[0].source == "b.md" and hits[0].method == "vector"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert len(hits) == store.count_chunks() == 3


@needs_pg
def test_k_is_capped(store: PgVectorStore) -> None:
    assert len(store.search_vector(EMB.embed_query("x"), k=MAX_K * 10)) == 3


@needs_pg
def test_lexical(store: PgVectorStore) -> None:
    hits = store.search_bm25("¿a qué hora sale el TREN?", k=5)
    assert hits[0].chunk.doc_id == "b" and hits[0].score > 0
    assert hits[0].method == LEXICAL_METHOD
    assert store.search_bm25("estacion")[0].chunk.doc_id == "b"  # accents folded
    assert store.search_bm25("???") == []
    assert store.search_bm25("zzzz inexistente") == []


@needs_pg
@pytest.mark.parametrize("q", ['"unbalanced', "gatos & (", "a <-> b", "col:val*", "!x", "'"])
def test_lexical_survives_tsquery_syntax(store: PgVectorStore, q: str) -> None:
    store.search_bm25(q)  # must not raise psycopg.errors.SyntaxError


@needs_pg
def test_upsert_replaces(store: PgVectorStore) -> None:
    add(store, make_doc("a", "# Gatos\n\nSolo una línea nueva."))
    assert store.count_documents() == 2
    assert store.count_chunks() == 2
    assert store.search_bm25("pescado") == []
    assert len(store.search_vector(EMB.embed_query("gatos"), k=10)) == 2
    store.delete_document("a")
    assert store.count_chunks() == 1 and store.get_document("a") is None


@needs_pg
def test_get_and_list_documents(store: PgVectorStore) -> None:
    doc = store.get_document("b")
    assert doc is not None and doc.text.startswith("# Trenes")
    assert [d.id for d in store.list_documents()] == ["a", "b"]


@needs_pg
def test_reopen_and_mismatch(prefix: str, store: PgVectorStore) -> None:
    store.close()
    with PgVectorStore(DSN, table_prefix=prefix) as again:
        assert again.embedder_spec == "fake:64" and again.dim == 64
        assert again.count_chunks() == 3
    with pytest.raises(EmbedderMismatchError):
        PgVectorStore(DSN, "fake:128", 128, table_prefix=prefix)
    with pytest.raises(EmbedderMismatchError):
        PgVectorStore(DSN, "fake:64", 32, table_prefix=prefix)
    fresh = f"n_{uuid.uuid4().hex[:10]}_"
    try:
        with pytest.raises(ValueError, match="new index"):
            PgVectorStore(DSN, table_prefix=fresh)
    finally:
        with PgVectorStore(DSN, "fake:64", 64, table_prefix=fresh) as s:
            s.drop()


@needs_pg
def test_bad_vectors(store: PgVectorStore) -> None:
    doc = make_doc("c", "# X\n\ny")
    chunks = chunk_documents([doc], HeadingChunker())
    with pytest.raises(EmbedderMismatchError):
        store.upsert_document(doc, chunks, [[0.1] * 8])
    with pytest.raises(ValueError):
        store.upsert_document(doc, chunks, [])
    with pytest.raises(EmbedderMismatchError):
        store.search_vector([0.0] * 8)
    assert store.search_vector(EMB.embed_query("x"), k=0) == []
