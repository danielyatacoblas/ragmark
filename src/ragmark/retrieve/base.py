"""Retriever contract. The eval harness and the bench runner only see this."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ragmark.models import SearchHit


@dataclass(slots=True)
class RetrievalResult:
    query: str
    hits: list[SearchHit]
    method: str  # vector | bm25 | hybrid | hybrid+rerank | full | vertex ...
    latency_ms: dict[str, float] = field(default_factory=lambda: {})  # per stage
    cost_usd_estimated: float = 0.0
    source: str = "local:ragmark"
    data: dict[str, Any] = field(default_factory=lambda: {})


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int = 5) -> RetrievalResult: ...
