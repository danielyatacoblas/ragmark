from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ragmark.models import Chunk, Document, SearchHit


class EmbedderMismatchError(ValueError):
    """The index was built with a different embedder (spec or dimension)."""


class Store(Protocol):
    def upsert_document(
        self, doc: Document, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> None:
        """Insert a document with its chunks, replacing any previous version of it."""
        ...

    def search_vector(self, query_vector: Sequence[float], k: int = 5) -> list[SearchHit]: ...

    def search_bm25(self, query: str, k: int = 5) -> list[SearchHit]: ...

    def list_documents(self) -> list[Document]: ...

    def count_documents(self) -> int: ...

    def count_chunks(self) -> int: ...

    def close(self) -> None: ...
