"""USD per 1,000 queries from recorded token counts.

Prices come from ``ragmark.cost.estimate_cost`` (list prices with a ``price_source``).
Local models (Ollama, local code, synthetic fixtures) cost 0.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

LOCAL_PREFIXES = ("ollama:", "local:", "synthetic", "fake", "mock")


@dataclass(frozen=True, slots=True)
class Usage:
    model: str  # an honest source ("ollama:<m>", "live:<p>:<m>") or a bare model id
    tokens_in: int = 0
    tokens_out: int = 0
    cache_read: int = 0
    cache_write: int = 0


@dataclass(slots=True)
class CostEstimate:
    usd_per_1k_queries: float | None
    usd_total: float | None
    n_queries: int
    price_sources: list[str] = field(default_factory=lambda: [])
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "usd_per_1k_queries": self.usd_per_1k_queries,
            "usd_total": self.usd_total,
            "n_queries": self.n_queries,
            "price_sources": self.price_sources,
            "note": self.note,
        }


def is_local(model: str) -> bool:
    return model.startswith(LOCAL_PREFIXES)


def model_id(model: str) -> str:
    """``live:<provider>:<model>`` to ``<model>``; anything else unchanged."""
    if model.startswith("live:"):
        return model.split(":", 2)[2]
    return model


def usage_cost(usage: Usage) -> tuple[float, str | None]:
    """USD for one usage record and the price source (``None`` for local)."""
    if is_local(usage.model):
        return 0.0, None
    from ragmark.cost import estimate_cost

    return estimate_cost(
        model_id(usage.model),
        usage.tokens_in,
        usage.tokens_out,
        cache_read=usage.cache_read,
        cache_write=usage.cache_write,
    )


def cost_per_1k(usages: Iterable[Usage], n_queries: int) -> CostEstimate:
    """Total cost of ``usages`` spread over ``n_queries``, scaled to 1,000 queries.

    If a paid model is involved and the price table is unavailable, the estimate is
    ``None`` with a note, never a guessed number.
    """
    total = 0.0
    sources: list[str] = []
    for usage in usages:
        try:
            usd, source = usage_cost(usage)
        except ImportError:
            return CostEstimate(None, None, n_queries, note="pending: ragmark.cost unavailable")
        total += usd
        if source and source not in sources:
            sources.append(source)
    if n_queries <= 0:
        return CostEstimate(None, total, n_queries, sources, note="no queries")
    return CostEstimate(total / n_queries * 1000, total, n_queries, sources)
