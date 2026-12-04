"""Reciprocal Rank Fusion: ``rrf(d) = sum over lists of 1 / (k + rank(d))``, rank from 1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from ragmark.models import SearchHit

DEFAULT_K = 60


def rrf_fuse(
    ranked: Mapping[str, Sequence[SearchHit]], k: int = DEFAULT_K, top_k: int | None = None
) -> list[SearchHit]:
    """Fuse ranked lists keyed by method name.

    Each fused hit keeps every method's score and rank in ``scores`` (``bm25``,
    ``bm25_rank``, ``vector``, ``vector_rank``...) plus ``rrf``. Ties break by best
    single rank, then chunk id, so results are deterministic.
    """
    fused: dict[str, float] = {}
    best: dict[str, SearchHit] = {}
    extra: dict[str, dict[str, float]] = {}
    for method, hits in ranked.items():
        for rank, hit in enumerate(hits, start=1):
            cid = hit.chunk.id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            best.setdefault(cid, hit)
            scores = extra.setdefault(cid, {})
            scores[method] = hit.score
            scores[f"{method}_rank"] = float(rank)

    def order(cid: str) -> tuple[float, float, str]:
        ranks = [v for key, v in extra[cid].items() if key.endswith("_rank")]
        return (-fused[cid], min(ranks), cid)

    out = [
        replace(
            best[cid], score=fused[cid], method="hybrid", scores={**extra[cid], "rrf": fused[cid]}
        )
        for cid in sorted(fused, key=order)
    ]
    return out[:top_k] if top_k is not None else out
