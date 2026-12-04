"""LLM interface. Paid adapters refuse to run unless spending is explicitly allowed."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol

ALLOW_SPEND_ENV = "RAGMARK_ALLOW_SPEND"


class SpendNotAllowedError(RuntimeError):
    """A paid provider was called without ``RAGMARK_ALLOW_SPEND=1``."""


def spend_allowed() -> bool:
    return os.environ.get(ALLOW_SPEND_ENV, "") == "1"


def require_spend(provider: str) -> None:
    if not spend_allowed():
        raise SpendNotAllowedError(
            f"{provider} is a paid API. Set {ALLOW_SPEND_ENV}=1 only with spend approval."
        )


@dataclass(frozen=True, slots=True)
class Message:
    role: str  # "user" | "assistant"
    content: str


@dataclass(slots=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    source: str  # honest origin, see ragmark.trace
    tokens_in: int = 0
    tokens_out: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    cost_usd_estimated: float = 0.0
    price_source: str | None = None
    raw: dict[str, Any] = field(default_factory=lambda: {})


class LLM(Protocol):
    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        cache_prefix: str | None = None,
    ) -> LLMResponse:
        """Single-turn completion.

        ``cache_prefix`` is a long, reused block (for example a whole document in
        contextual retrieval). Providers with prompt caching mark it cacheable; others
        prepend it to the first user message.
        """
        ...
