from __future__ import annotations

import os
from typing import Any

import httpx

from ragmark.cost import estimate_cost
from ragmark.llm.base import require_spend
from ragmark.models import SearchHit
from ragmark.rerank.base import apply_rerank_scores

VOYAGE_RERANK_URL = "https://api.voyageai.com/v1/rerank"
DEFAULT_VOYAGE_RERANK_MODEL = "rerank-2.5"


class VoyageReranker:
    """Voyage AI rerank API. Paid: needs ``RAGMARK_ALLOW_SPEND=1``.

    After each call, ``last_tokens``, ``last_cost_usd_estimated`` and ``price_source``
    describe that call; ``total_cost_usd_estimated`` accumulates.
    """

    def __init__(
        self,
        model: str = DEFAULT_VOYAGE_RERANK_MODEL,
        api_key: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 60,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout)
        self.last_tokens = 0
        self.last_cost_usd_estimated = 0.0
        self.total_cost_usd_estimated = 0.0
        self.price_source: str | None = None

    @property
    def name(self) -> str:
        return f"voyage:{self.model}"

    @property
    def source(self) -> str:
        return f"live:voyage:{self.model}"

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        require_spend("voyage")
        if not hits:
            return []
        api_key = self._api_key or os.environ.get("VOYAGE_API_KEY")
        if not api_key:
            raise ValueError("VOYAGE_API_KEY is not set")
        body = {
            "query": query,
            "documents": [hit.chunk.text for hit in hits],
            "model": self.model,
        }
        headers = {"Authorization": f"Bearer {api_key}"}
        resp = self._client.post(VOYAGE_RERANK_URL, json=body, headers=headers)
        if resp.status_code >= 400:
            raise RuntimeError(f"Voyage error {resp.status_code}: {resp.text[:500]}")
        data: dict[str, Any] = resp.json()
        scores = [0.0] * len(hits)
        for item in data.get("data", []):
            scores[int(item["index"])] = float(item["relevance_score"])
        usage: dict[str, Any] = data.get("usage") or {}
        self.last_tokens = int(usage.get("total_tokens") or 0)
        self.last_cost_usd_estimated, self.price_source = estimate_cost(
            self.model, self.last_tokens
        )
        self.total_cost_usd_estimated += self.last_cost_usd_estimated
        return apply_rerank_scores(hits, scores, top_k, self.source)
