from __future__ import annotations

import time
from collections.abc import Callable

from ragmark.cost import estimate_tokens
from ragmark.llm.base import LLMResponse, Message

Responder = Callable[[list[Message], str | None], str]


class MockLLM:
    """Deterministic fake LLM for tests and demos. Its output is ``synthetic``.

    ``responses`` is either a list cycled in order or a callable
    ``(messages, system) -> text``.
    """

    def __init__(self, responses: list[str] | Responder, model: str = "mock") -> None:
        self._fixed: list[str] | None = None
        self._fn: Responder | None = None
        if callable(responses):
            self._fn = responses
        else:
            if not responses:
                raise ValueError("MockLLM needs at least one response")
            self._fixed = list(responses)
        self._model = model
        self._index = 0
        self.calls: list[list[Message]] = []

    @property
    def provider(self) -> str:
        return "mock"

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
        start = time.perf_counter()
        self.calls.append(list(messages))
        if self._fn is not None:
            text = self._fn(messages, system)
        else:
            assert self._fixed is not None
            text = self._fixed[self._index % len(self._fixed)]
            self._index += 1
        prompt = "".join(m.content for m in messages) + (system or "") + (cache_prefix or "")
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self._model,
            source="synthetic",
            tokens_in=estimate_tokens(prompt),
            tokens_out=estimate_tokens(text),
            latency_ms=(time.perf_counter() - start) * 1000,
        )
