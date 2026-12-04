from __future__ import annotations

import pytest

from ragmark.cost import PRICES, PRICES_CONSULTED, estimate_cost, estimate_tokens


def test_haiku_cost_with_cache() -> None:
    usd, source = estimate_cost(
        "claude-haiku-5-5", 1_000_000, 1_000_000, cache_read=1_000_000, cache_write=1_000_000
    )
    assert usd == pytest.approx(0.10 + 0.50 + 0.01 + 0.125)
    assert source == "https://platform.claude.com/docs/en/about-claude/pricing"


def test_missing_cache_price_falls_back_to_input() -> None:
    usd, _ = estimate_cost("claude-opus-5-5", 0, 0, cache_read=1_000_000)
    assert usd == pytest.approx(4.0)


def test_input_only_models() -> None:
    assert estimate_cost("rerank-2.5", 2_000_000)[0] == pytest.approx(0.10)
    assert estimate_cost("voyage-4-lite", 1_000_000)[0] == pytest.approx(0.02)
    assert estimate_cost("gemini-embedding-001", 1_000_000)[0] == pytest.approx(0.15)


def test_unknown_model() -> None:
    assert estimate_cost("nope", 1000, 1000) == (0.0, None)


def test_every_price_has_source_and_date() -> None:
    assert PRICES_CONSULTED == "2026-12-03"
    for price in PRICES.values():
        assert price.price_source.startswith("https://")
        assert price.consulted == PRICES_CONSULTED


def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcdefgh") == 2
