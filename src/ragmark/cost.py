"""Price table and cost estimates for paid providers.

Prices are USD per million tokens, consulted on ``PRICES_CONSULTED``. They are
estimates for reporting, never billing truth: re-check the source before quoting.
"""

from __future__ import annotations

from dataclasses import dataclass

PRICES_CONSULTED = "2026-12-03"

ANTHROPIC_PRICING_URL = "https://platform.claude.com/docs/en/about-claude/pricing"
GEMINI_PRICING_URL = "https://ai.google.dev/gemini-api/docs/pricing"
VOYAGE_PRICING_URL = "https://docs.voyageai.com/docs/pricing"


@dataclass(frozen=True, slots=True)
class Price:
    """USD per million tokens. Missing cache prices fall back to the input price."""

    input: float
    output: float = 0.0
    cache_read: float | None = None
    cache_write: float | None = None
    price_source: str = ""
    consulted: str = PRICES_CONSULTED


PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, 0.125, ANTHROPIC_PRICING_URL),
    "claude-sonnet-5-5": Price(2.0, 10.0, 0.10, None, ANTHROPIC_PRICING_URL),
    "claude-opus-5-5": Price(4.0, 20.0, None, None, ANTHROPIC_PRICING_URL),
    "gemini-embedding-001": Price(0.15, price_source=GEMINI_PRICING_URL),
    "voyage-4": Price(0.06, price_source=VOYAGE_PRICING_URL),
    "voyage-4-lite": Price(0.02, price_source=VOYAGE_PRICING_URL),
    "voyage-4-large": Price(0.12, price_source=VOYAGE_PRICING_URL),
    "rerank-2.5": Price(0.05, price_source=VOYAGE_PRICING_URL),
}


def estimate_cost(
    model: str,
    tokens_in: int,
    tokens_out: int = 0,
    cache_read: int = 0,
    cache_write: int = 0,
) -> tuple[float, str | None]:
    """Return ``(usd, price_source)``. Unknown models return ``(0.0, None)``.

    ``tokens_in`` counts uncached input only; cache reads and writes are separate,
    as the Anthropic usage block reports them.
    """
    price = PRICES.get(model)
    if price is None:
        return 0.0, None
    read_rate = price.cache_read if price.cache_read is not None else price.input
    write_rate = price.cache_write if price.cache_write is not None else price.input
    usd = (
        tokens_in * price.input
        + tokens_out * price.output
        + cache_read * read_rate
        + cache_write * write_rate
    ) / 1_000_000
    return usd, price.price_source


def estimate_tokens(text: str) -> int:
    """Rough token count: one token per four characters."""
    return len(text) // 4
