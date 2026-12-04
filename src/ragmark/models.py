"""Core data contracts shared by ingestion, storage, retrieval and evaluation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

Metadata = dict[str, Any]


def stable_id(*parts: str) -> str:
    """Deterministic short id from text parts."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return digest[:16]


@dataclass(frozen=True, slots=True)
class Document:
    """A parsed source file.

    ``text`` is normalized Markdown-like text: headings are ``#`` lines, list items
    are ``- `` lines and paragraphs are separated by blank lines, whatever the
    original format was. This lets one heading-aware chunker serve every format.
    """

    id: str
    source: str
    text: str
    format: str
    title: str | None = None
    metadata: Metadata = field(default_factory=lambda: {})


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable slice of a document."""

    id: str
    doc_id: str
    index: int
    text: str
    metadata: Metadata = field(default_factory=lambda: {})


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One retrieval result. Higher ``score`` is always better."""

    chunk: Chunk
    score: float
    source: str
    method: str
    scores: dict[str, float] = field(default_factory=lambda: {})
    """Per-method scores and ranks, e.g. ``{"bm25": 3.1, "bm25_rank": 1, "rrf": 0.03}``."""
