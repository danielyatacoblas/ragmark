"""Glue: files -> documents -> chunks -> embeddings -> store, and query -> hits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ragmark.chunk import Chunker, chunk_documents
from ragmark.embed import Embedder
from ragmark.ingest import iter_files, parse_file
from ragmark.models import Document, SearchHit
from ragmark.store import Store

if TYPE_CHECKING:
    from ragmark.context.contextualizer import Contextualizer

Method = Literal["vector", "bm25"]


@dataclass(slots=True)
class IngestStats:
    documents: int = 0
    chunks: int = 0
    skipped: list[str] = field(default_factory=lambda: [])


def ingest(
    paths: Iterable[str | Path],
    store: Store,
    embedder: Embedder,
    chunker: Chunker,
    contextualizer: Contextualizer | None = None,
) -> IngestStats:
    """Parse, chunk, embed and store every supported file under ``paths``.

    Re-ingesting a file replaces its previous chunks. Files with no extractable text
    (for example scanned PDFs) are skipped and listed in ``stats.skipped``.
    """
    docs = (parse_file(path) for path in iter_files(paths))
    return ingest_documents(docs, store, embedder, chunker, contextualizer)


def ingest_documents(
    docs: Iterable[Document],
    store: Store,
    embedder: Embedder,
    chunker: Chunker,
    contextualizer: Contextualizer | None = None,
) -> IngestStats:
    """Like :func:`ingest` but for already-parsed documents (dataset loaders).

    With a ``contextualizer`` (contextual retrieval), each chunk gets a short generated
    context before it is embedded and indexed for BM25.
    """
    stats = IngestStats()
    for doc in docs:
        chunks = chunk_documents([doc], chunker)
        if not chunks:
            stats.skipped.append(doc.source)
            continue
        if contextualizer is not None:
            chunks = contextualizer.contextualize(doc, chunks)
        vectors = embedder.embed_documents([c.text for c in chunks])
        store.upsert_document(doc, chunks, vectors)
        stats.documents += 1
        stats.chunks += len(chunks)
    return stats


def search(
    store: Store, embedder: Embedder, query: str, k: int = 5, method: Method = "vector"
) -> list[SearchHit]:
    if method == "bm25":
        return store.search_bm25(query, k)
    return store.search_vector(embedder.embed_query(query), k)
