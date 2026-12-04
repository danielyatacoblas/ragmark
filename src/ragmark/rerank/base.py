from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ragmark.models import SearchHit


class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def source(self) -> str:
        """Honest origin of the rerank scores, see ``ragmark.trace``."""
        ...

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        """Return up to ``top_k`` new hits ordered by rerank score, best first.

        Each hit gets ``score`` = rerank score, ``scores["rerank"]`` added (earlier
        scores kept), ``method`` = ``"<old>+rerank"``. ``SearchHit.source`` stays the document
        source; the reranker's provenance goes in ``RetrievalResult.source``.
        """
        ...


def apply_rerank_scores(
    hits: Sequence[SearchHit], scores: Sequence[float], top_k: int, source: str
) -> list[SearchHit]:
    """Build reranked hits from one score per input hit (same order).

    ``source`` (the reranker's) is accepted for logging symmetry; hits keep their own.
    """
    if len(hits) != len(scores):
        raise ValueError(f"got {len(scores)} rerank scores for {len(hits)} hits")
    ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [
        SearchHit(
            chunk=hit.chunk,
            score=float(score),
            source=hit.source,
            method=f"{hit.method}+rerank",
            scores={**hit.scores, "rerank": float(score)},
        )
        for hit, score in ranked[: max(top_k, 0)]
    ]
