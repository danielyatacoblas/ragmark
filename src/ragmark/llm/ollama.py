from __future__ import annotations

import os
import re
import time
from typing import Any

import httpx

from ragmark.cost import estimate_cost
from ragmark.llm.base import LLMResponse, Message

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
EQUIVALENT_COST_KEY = "equivalent_cost_usd_if_claude_haiku_5_5"
# Reasoning models think before answering and Ollama counts those tokens in num_predict.
THINKING_FAMILIES = ("deepseek-r1", "qwen3", "gpt-oss", "magistral")
DEFAULT_THINKING_TOKENS = 2048
DEFAULT_TIMEOUT = 900.0  # CPU inference of an 8B model runs at a few tokens per second
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def is_thinking_model(model: str) -> bool:
    return model.lower().startswith(THINKING_FAMILIES)


def resolve_ollama_host(base_url: str | None = None) -> str:
    return (base_url or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST).rstrip("/")


class OllamaLLM:
    """Local model served by Ollama (``POST /api/chat``). Free to run: cost is 0.

    ``raw[EQUIVALENT_COST_KEY]`` holds what the same token counts would cost on
    Claude Haiku 5.5, for comparison only.

    Reasoning models (``deepseek-r1``, ``qwen3``...) get ``thinking_tokens`` added to
    the output budget; their reasoning is kept in ``raw["thinking"]``, never in the
    answer text. ``num_ctx`` raises Ollama's small default context window.
    """

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        thinking_tokens: int | None = None,
        num_ctx: int = 8192,
    ) -> None:
        self._model = model
        self.base_url = resolve_ollama_host(base_url)
        self.timeout = timeout
        self._client = client or httpx.Client(timeout=timeout)
        if thinking_tokens is None:
            thinking_tokens = DEFAULT_THINKING_TOKENS if is_thinking_model(model) else 0
        self.thinking_tokens = thinking_tokens
        self.num_ctx = num_ctx

    @property
    def provider(self) -> str:
        return "ollama"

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
        chat: list[dict[str, str]] = []
        if system:
            chat.append({"role": "system", "content": system})
        prefix_pending = cache_prefix is not None
        for m in messages:
            content = m.content
            if prefix_pending and m.role == "user":
                content = f"{cache_prefix}\n\n{content}"
                prefix_pending = False
            chat.append({"role": m.role, "content": content})
        body = {
            "model": self._model,
            "messages": chat,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens + self.thinking_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        url = f"{self.base_url}/api/chat"
        start = time.perf_counter()
        try:
            resp = self._client.post(url, json=body)
        except httpx.TimeoutException as exc:
            raise RuntimeError(
                f"Ollama did not answer within {self.timeout:.0f} s for {self._model!r}. "
                "CPU inference is slow; raise the timeout or use a smaller model."
            ) from exc
        except httpx.TransportError as exc:
            raise RuntimeError(
                f"Ollama is not reachable at {self.base_url}. Start it with `ollama serve` "
                f"or set OLLAMA_HOST. ({exc})"
            ) from exc
        latency_ms = (time.perf_counter() - start) * 1000
        if resp.status_code == 404:
            raise RuntimeError(
                f"Ollama model {self._model!r} not found. Pull it with `ollama pull {self._model}`."
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"Ollama error {resp.status_code}: {resp.text[:500]}")
        data: dict[str, Any] = resp.json()
        tokens_in = int(data.get("prompt_eval_count") or 0)
        tokens_out = int(data.get("eval_count") or 0)
        raw = dict(data)
        raw[EQUIVALENT_COST_KEY] = estimate_cost("claude-haiku-5-5", tokens_in, tokens_out)[0]
        message: dict[str, Any] = data.get("message") or {}
        content = _THINK_BLOCK.sub("", str(message.get("content", ""))).strip()
        raw["thinking"] = str(message.get("thinking", ""))
        if data.get("done_reason") == "length" and not content:
            raise RuntimeError(
                f"{self._model!r} spent its whole token budget thinking; raise thinking_tokens."
            )
        return LLMResponse(
            text=content,
            provider=self.provider,
            model=self._model,
            source=f"ollama:{self._model}",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            raw=raw,
        )
