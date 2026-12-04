from __future__ import annotations

import importlib
import os
import time
from collections.abc import Callable
from typing import Any

import httpx

from ragmark.cost import estimate_cost
from ragmark.llm.base import LLMResponse, Message, require_spend

TokenProvider = Callable[[], str]

GCP_INSTALL_HINT = (
    "google-auth is not installed. Install the gcp extra: `uv sync --extra gcp`, "
    "then run `gcloud auth application-default login`."
)
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


class _AuthResponse:
    def __init__(self, resp: httpx.Response) -> None:
        self.status = resp.status_code
        self.headers = dict(resp.headers)
        self.data = resp.content


class _HttpxAuthRequest:
    """Minimal ``google.auth.transport.Request`` on httpx, so ``requests`` is not needed."""

    def __call__(
        self,
        url: str,
        method: str = "GET",
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> _AuthResponse:
        resp = httpx.request(method, url, content=body, headers=headers, timeout=timeout or 30)
        return _AuthResponse(resp)


def default_token_provider() -> TokenProvider:
    """Application Default Credentials, refreshed when expired. Imports google.auth lazily."""
    credentials: Any = None

    def token() -> str:
        nonlocal credentials
        if credentials is None:
            try:
                google_auth = importlib.import_module("google.auth")
            except ImportError as exc:
                raise ImportError(GCP_INSTALL_HINT) from exc
            credentials, _ = google_auth.default(scopes=[CLOUD_PLATFORM_SCOPE])
        if not credentials.valid:
            credentials.refresh(_HttpxAuthRequest())
        return str(credentials.token)

    return token


def vertex_base_url(project: str, location: str) -> str:
    host = (
        "aiplatform.googleapis.com"
        if location == "global"
        else f"{location}-aiplatform.googleapis.com"
    )
    return f"https://{host}/v1/projects/{project}/locations/{location}"


def resolve_project(project: str | None) -> str:
    resolved = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not resolved:
        raise ValueError("GCP project not set: pass project= or set GOOGLE_CLOUD_PROJECT")
    return resolved


def resolve_location(location: str | None) -> str:
    return location or os.environ.get("GOOGLE_CLOUD_LOCATION") or "us-central1"


class GeminiVertexLLM:
    """Gemini on Vertex AI through REST ``generateContent``.

    ``cache_prefix`` is prepended to the first user message; Vertex applies implicit
    caching to repeated prefixes on its own.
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
        return "gemini-vertex"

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
        require_spend("gemini-vertex")
        project = resolve_project(self.project)
        if self._token_provider is None:
            self._token_provider = default_token_provider()
        contents: list[dict[str, Any]] = []
        prefix_pending = cache_prefix is not None
        for m in messages:
            text = m.content
            if prefix_pending and m.role == "user":
                text = f"{cache_prefix}\n\n{text}"
                prefix_pending = False
            role = "model" if m.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": text}]})
        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        url = (
            f"{vertex_base_url(project, self.location)}"
            f"/publishers/google/models/{self._model}:generateContent"
        )
        headers = {"Authorization": f"Bearer {self._token_provider()}"}
        start = time.perf_counter()
        resp = self._client.post(url, json=body, headers=headers)
        latency_ms = (time.perf_counter() - start) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"Vertex Gemini error {resp.status_code}: {resp.text[:500]}")
        data: dict[str, Any] = resp.json()
        candidates: list[Any] = data.get("candidates") or [{}]
        parts: list[Any] = candidates[0].get("content", {}).get("parts", [])
        text_out = "".join(str(p.get("text", "")) for p in parts)
        usage: dict[str, Any] = data.get("usageMetadata") or {}
        cached = int(usage.get("cachedContentTokenCount") or 0)
        tokens_in = int(usage.get("promptTokenCount") or 0) - cached
        tokens_out = int(usage.get("candidatesTokenCount") or 0)
        cost, price_source = estimate_cost(self._model, tokens_in, tokens_out, cached)
        return LLMResponse(
            text=text_out,
            provider=self.provider,
            model=self._model,
            source=f"live:gemini-vertex:{self._model}",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cache_read_tokens=cached,
            latency_ms=latency_ms,
            cost_usd_estimated=cost,
            price_source=price_source,
            raw=data,
        )
