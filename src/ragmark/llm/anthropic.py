from __future__ import annotations

import os
import time
from typing import Any

import httpx

from ragmark.cost import estimate_cost
from ragmark.llm.base import LLMResponse, Message, require_spend

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"


class ClaudeLLM:
    """Claude through the Messages API over plain httpx (no SDK dependency).

    ``cache_prefix`` becomes its own content block marked ``cache_control: ephemeral``
    at the start of the first user message, so reruns over the same document read
    from the prompt cache. ``tokens_in`` is uncached input as the API reports it.
    """

    def __init__(
        self,
        model: str = DEFAULT_CLAUDE_MODEL,
        api_key: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 120,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout)

    @property
    def provider(self) -> str:
        return "anthropic"

    @property
    def model(self) -> str:
        return self._model

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        cache_prefix: str | None = None,
    ) -> LLMResponse:
        require_spend("anthropic")
        api_key = self._api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set")
        body: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": _to_anthropic_messages(messages, cache_prefix),
        }
        if system:
            body["system"] = system
        headers = {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        start = time.perf_counter()
        resp = self._client.post(ANTHROPIC_URL, json=body, headers=headers)
        latency_ms = (time.perf_counter() - start) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"Anthropic error {resp.status_code}: {resp.text[:500]}")
        data: dict[str, Any] = resp.json()
        text = "".join(
            str(block.get("text", ""))
            for block in data.get("content", [])
            if block.get("type") == "text"
        )
        usage: dict[str, Any] = data.get("usage") or {}
        tokens_in = int(usage.get("input_tokens") or 0)
        tokens_out = int(usage.get("output_tokens") or 0)
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        cache_write = int(usage.get("cache_creation_input_tokens") or 0)
        cost, price_source = estimate_cost(
            self._model, tokens_in, tokens_out, cache_read, cache_write
        )
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self._model,
            source=f"live:anthropic:{self._model}",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            latency_ms=latency_ms,
            cost_usd_estimated=cost,
            price_source=price_source,
            raw=data,
        )


def _to_anthropic_messages(
    messages: list[Message], cache_prefix: str | None
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    prefix_pending = cache_prefix is not None
    for m in messages:
        if prefix_pending and m.role == "user":
            content: Any = [
                {"type": "text", "text": cache_prefix, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": m.content},
            ]
            prefix_pending = False
        else:
            content = m.content
        out.append({"role": m.role, "content": content})
    return out
