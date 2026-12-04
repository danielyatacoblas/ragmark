from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol

from ragmark.models import Chunk, Document, stable_id


class Chunker(Protocol):
    name: str

    def split(self, text: str) -> list[tuple[str, dict[str, Any]]]:
        """Return ``(chunk_text, extra_metadata)`` pairs in document order."""
        ...


def validate_window(size: int, overlap: int) -> None:
    if size <= 0:
        raise ValueError("size must be > 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and < size")


def chunk_document(doc: Document, chunker: Chunker) -> list[Chunk]:
    chunks: list[Chunk] = []
    for index, (text, extra) in enumerate(chunker.split(doc.text)):
        metadata: dict[str, Any] = {"strategy": chunker.name, **extra}
        if doc.title:
            metadata.setdefault("title", doc.title)
        chunks.append(
            Chunk(
                id=stable_id(doc.id, str(index)),
                doc_id=doc.id,
                index=index,
                text=text,
                metadata=metadata,
            )
        )
    return chunks


def chunk_documents(docs: Iterable[Document], chunker: Chunker) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, chunker)]
