"""Build retrievers by name; used by the CLI, the API and the bench runner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ragmark.embed.base import Embedder
from ragmark.retrieve.base import Retriever
from ragmark.retrieve.retrievers import (
    DEFAULT_MAX_TOKENS,
    BM25Retriever,
    FullContextRetriever,
    HybridRetriever,
    VectorRetriever,
)
from ragmark.retrieve.rrf import DEFAULT_K
from ragmark.store.base import Store

if TYPE_CHECKING:
    from ragmark.rerank.base import Reranker

RETRIEVERS = ("vector", "bm25", "hybrid", "full")


def build_retriever(name: str, store: Store, embedder: Embedder, **opts: Any) -> Retriever:
    """name: vector | bm25 | hybrid | full.

    opts: ``k_candidates`` (20), ``rrf_k`` (60), ``reranker`` (Reranker or None, hybrid
    only), ``max_tokens`` (90_000, full only; falls back to hybrid when over budget).
    """
    reranker: Reranker | None = opts.get("reranker")
    k_candidates = int(opts.get("k_candidates", 20))
    rrf_k = int(opts.get("rrf_k", DEFAULT_K))
    if name == "vector":
        return VectorRetriever(store, embedder)
    if name == "bm25":
        return BM25Retriever(store)
    if name == "hybrid":
        return HybridRetriever(store, embedder, k_candidates, rrf_k, reranker)
    if name == "full":
        fallback = HybridRetriever(store, embedder, k_candidates, rrf_k, reranker)
        return FullContextRetriever(
            store, int(opts.get("max_tokens", DEFAULT_MAX_TOKENS)), fallback
        )
    raise ValueError(f"unknown retriever {name!r}; choose one of {RETRIEVERS}")
