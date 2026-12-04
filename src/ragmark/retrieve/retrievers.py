"""Concrete retrievers over a :class:`ragmark.store.Store`."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING

from ragmark.embed.base import Embedder
from ragmark.models import Chunk, SearchHit
from ragmark.retrieve.base import RetrievalResult, Retriever
from ragmark.retrieve.rrf import DEFAULT_K, rrf_fuse
from ragmark.store.base import Store

if TYPE_CHECKING:
    from ragmark.rerank.base import Reranker

DEFAULT_MAX_TOKENS = 90_000
CHARS_PER_TOKEN = 4


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


def _ranked(hits: list[SearchHit], method: str) -> list[SearchHit]:
    return [
        replace(h, scores={**h.scores, method: h.score, f"{method}_rank": float(r)})
        for r, h in enumerate(hits, start=1)
    ]


def _embedder_source(embedder: Embedder) -> str:
    return f"local:{embedder.spec}"


class VectorRetriever:
    name = "vector"

    def __init__(self, store: Store, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, k: int = 5) -> RetrievalResult:
        t0 = time.perf_counter()
        qvec = self.embedder.embed_query(query)
        t_embed = _ms(t0)
        t1 = time.perf_counter()
        hits = _ranked(self.store.search_vector(qvec, k), "vector")
        return RetrievalResult(
            query=query,
            hits=hits,
            method=self.name,
            latency_ms={"embed": t_embed, "search": _ms(t1), "total": _ms(t0)},
            source=_embedder_source(self.embedder),
        )


class BM25Retriever:
    name = "bm25"

    def __init__(self, store: Store) -> None:
        self.store = store

    def retrieve(self, query: str, k: int = 5) -> RetrievalResult:
        t0 = time.perf_counter()
        raw = self.store.search_bm25(query, k)
        method = raw[0].method if raw else "bm25"
        hits = _ranked(raw, "bm25")
        return RetrievalResult(
            query=query,
            hits=hits,
            method=self.name,
            latency_ms={"search": _ms(t0), "total": _ms(t0)},
            source="local:ragmark",
            data={"lexical_impl": method},
        )


class HybridRetriever:
    """BM25 top-``k_candidates`` + vector top-``k_candidates``, fused with RRF, then an
    optional reranker over the fused list."""

    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        k_candidates: int = 20,
        rrf_k: int = DEFAULT_K,
        reranker: Reranker | None = None,
    ) -> None:
        self.vector = VectorRetriever(store, embedder)
        self.bm25 = BM25Retriever(store)
        self.k_candidates = k_candidates
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.name = "hybrid+rerank" if reranker is not None else "hybrid"

    def retrieve(self, query: str, k: int = 5) -> RetrievalResult:
        t0 = time.perf_counter()
        n = max(k, self.k_candidates)
        vec = self.vector.retrieve(query, n)
        lex = self.bm25.retrieve(query, n)
        t1 = time.perf_counter()
        fused = rrf_fuse({"bm25": lex.hits, "vector": vec.hits}, k=self.rrf_k)
        latency = {
            "embed": vec.latency_ms["embed"],
            "vector": vec.latency_ms["search"],
            "bm25": lex.latency_ms["search"],
            "rrf": _ms(t1),
        }
        source = vec.source
        if self.reranker is not None:
            t2 = time.perf_counter()
            fused = self.reranker.rerank(query, fused, k)
            latency["rerank"] = _ms(t2)
            source = f"{source}+{self.reranker.source}"
        latency["total"] = _ms(t0)
        return RetrievalResult(
            query=query,
            hits=fused[:k],
            method=self.name,
            latency_ms=latency,
            source=source,
            data={
                "k_candidates": n,
                "rrf_k": self.rrf_k,
                "lexical_impl": lex.data.get("lexical_impl"),
            },
        )


class ContextTooLargeError(ValueError):
    pass


class FullContextRetriever:
    """Return every document whole when the corpus fits ``max_tokens`` (estimated at
    4 characters per token). Otherwise use ``fallback`` or raise."""

    name = "full"

    def __init__(
        self,
        store: Store,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        fallback: Retriever | None = None,
    ) -> None:
        self.store = store
        self.max_tokens = max_tokens
        self.fallback = fallback

    def retrieve(self, query: str, k: int = 5) -> RetrievalResult:
        t0 = time.perf_counter()
        docs = self.store.list_documents()
        tokens = sum(len(d.text) for d in docs) // CHARS_PER_TOKEN
        if tokens > self.max_tokens:
            if self.fallback is None:
                raise ContextTooLargeError(
                    f"corpus is ~{tokens} tokens, over the {self.max_tokens} budget"
                )
            result = self.fallback.retrieve(query, k)
            result.data.update({"full_context": False, "corpus_tokens_estimated": tokens})
            return result
        hits = [
            SearchHit(
                chunk=Chunk(
                    id=f"{d.id}:full", doc_id=d.id, index=0, text=d.text, metadata={"full": True}
                ),
                score=1.0,
                source=d.source,
                method="full",
            )
            for d in docs
        ]
        return RetrievalResult(
            query=query,
            hits=hits,
            method=self.name,
            latency_ms={"total": _ms(t0)},
            source="local:ragmark",
            data={"full_context": True, "corpus_tokens_estimated": tokens},
        )
