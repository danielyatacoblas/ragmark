from __future__ import annotations

import time
from typing import Any

import httpx

from ragmark.cost import estimate_cost
from ragmark.llm.base import LLMResponse, Message, require_spend
from ragmark.llm.gemini_vertex import (
    TokenProvider,
    default_token_provider,
    resolve_location,
    resolve_project,
    vertex_base_url,
)


class DeepSeekVertexLLM:
    """DeepSeek served by Vertex AI Model Garden (MaaS), OpenAI-compatible endpoint.

    Endpoint: ``.../endpoints/openapi/chat/completions`` (endpoint sin verificar
    2026-12-03). DeepSeek's own hosted API is deliberately not supported.
    ``cache_prefix`` is prepended to the first user message.
    """

    def __init__(
        self,
        model: str,
        project: str | None = None,
        location: str | None = None,
        token_provider: TokenProvider | None = None,
        client: httpx.Client | None = None,
        timeout: float = 120,
    ) -> None:
        self._model = model
        self.project = project
        self.location = resolve_location(location)
        self._token_provider = token_provider
        self._client = client or httpx.Client(timeout=timeout)

    @property
    def provider(self) -> str:
        return "deepseek-vertex"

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
        require_spend("deepseek-vertex")
        project = resolve_project(self.project)
        if self._token_provider is None:
            self._token_provider = default_token_provider()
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
        body: dict[str, Any] = {
            "model": self._model,
            "messages": chat,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        url = f"{vertex_base_url(project, self.location)}/endpoints/openapi/chat/completions"
        headers = {"Authorization": f"Bearer {self._token_provider()}"}
        start = time.perf_counter()
        resp = self._client.post(url, json=body, headers=headers)
        latency_ms = (time.perf_counter() - start) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"Vertex DeepSeek error {resp.status_code}: {resp.text[:500]}")
        data: dict[str, Any] = resp.json()
        choices: list[Any] = data.get("choices") or [{}]
        text = str(choices[0].get("message", {}).get("content") or "")
        usage: dict[str, Any] = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens") or 0)
        tokens_out = int(usage.get("completion_tokens") or 0)
        cost, price_source = estimate_cost(self._model, tokens_in, tokens_out)
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self._model,
            source=f"live:deepseek-vertex:{self._model}",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            cost_usd_estimated=cost,
            price_source=price_source,
            raw=data,
        )
