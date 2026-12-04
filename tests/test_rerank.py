from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ragmark.cost import estimate_cost
from ragmark.llm import SpendNotAllowedError
from ragmark.models import Chunk, SearchHit
from ragmark.rerank import (
    CrossEncoderReranker,
    VoyageReranker,
    apply_rerank_scores,
    make_reranker,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAGMARK_ALLOW_SPEND", raising=False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)


def make_hits() -> list[SearchHit]:
    return [
        SearchHit(
            chunk=Chunk(id=f"c{i}", doc_id="d", index=i, text=f"text {i}"),
            score=1.0 - i / 10,
            source="local:bm25",
            method="bm25",
            scores={"bm25": 1.0 - i / 10},
        )
        for i in range(3)
    ]


def test_apply_rerank_scores_orders_and_keeps_scores() -> None:
    out = apply_rerank_scores(make_hits(), [0.1, 0.9, 0.5], top_k=2, source="local:x")
    assert [h.chunk.id for h in out] == ["c1", "c2"]
    assert out[0].score == 0.9
    assert out[0].scores == {"bm25": 0.9, "rerank": 0.9}
    assert out[0].method == "bm25+rerank"
    assert out[0].source == "local:bm25"  # document source kept


def test_apply_rerank_scores_length_mismatch() -> None:
    with pytest.raises(ValueError):
        apply_rerank_scores(make_hits(), [0.1], top_k=1, source="s")


class FakeCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[float]:
        return [float(text.endswith("2")) for _, text in pairs]


def test_cross_encoder_with_fake_model() -> None:
    rr = CrossEncoderReranker()
    rr._model = FakeCrossEncoder()  # pyright: ignore[reportPrivateUsage]
    out = rr.rerank("q", make_hits(), top_k=1)
    assert [h.chunk.id for h in out] == ["c2"]
    assert rr.source == "local:BAAI/bge-reranker-v2-m3"
    assert rr.rerank("q", [], top_k=3) == []


def test_voyage_refuses_without_spend() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={})

    rr = VoyageReranker(api_key="k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(SpendNotAllowedError):
        rr.rerank("q", make_hits(), top_k=2)
    assert calls == []


def test_voyage_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGMARK_ALLOW_SPEND", "1")
    monkeypatch.setenv("VOYAGE_API_KEY", "vk")
    seen: list[httpx.Request] = []
    reply: dict[str, Any] = {
        "data": [
            {"index": 2, "relevance_score": 0.8},
            {"index": 0, "relevance_score": 0.3},
            {"index": 1, "relevance_score": 0.1},
        ],
        "usage": {"total_tokens": 1000},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=reply)

    rr = VoyageReranker(client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = rr.rerank("query", make_hits(), top_k=2)
    req = seen[0]
    assert str(req.url) == "https://api.voyageai.com/v1/rerank"
    assert req.headers["Authorization"] == "Bearer vk"
    body = json.loads(req.content)
    assert body == {
        "query": "query",
        "documents": ["text 0", "text 1", "text 2"],
        "model": "rerank-2.5",
    }
    assert [h.chunk.id for h in out] == ["c2", "c0"]
    assert out[0].source == "local:bm25"  # document source kept
    assert rr.last_tokens == 1000
    assert rr.last_cost_usd_estimated == pytest.approx(estimate_cost("rerank-2.5", 1000)[0])
    assert rr.price_source is not None


def test_make_reranker() -> None:
    assert make_reranker("none") is None
    local = make_reranker("local")
    assert isinstance(local, CrossEncoderReranker)
    assert local.model_id == "BAAI/bge-reranker-v2-m3"
    custom = make_reranker("local:org/model")
    assert isinstance(custom, CrossEncoderReranker)
    assert custom.model_id == "org/model"
    voyage = make_reranker("voyage:rerank-2.5-lite")
    assert isinstance(voyage, VoyageReranker)
    assert voyage.model == "rerank-2.5-lite"
    with pytest.raises(ValueError):
        make_reranker("cohere")
