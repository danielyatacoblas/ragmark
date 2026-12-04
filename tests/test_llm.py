from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from ragmark.cost import estimate_cost
from ragmark.llm import (
    ClaudeLLM,
    DeepSeekVertexLLM,
    GeminiVertexLLM,
    Message,
    MockLLM,
    OllamaLLM,
    SpendNotAllowedError,
    make_llm,
    ollama_available,
)
from ragmark.llm.base import LLM
from ragmark.llm.ollama import EQUIVALENT_COST_KEY

ENV_VARS = [
    "RAGMARK_ALLOW_SPEND",
    "ANTHROPIC_API_KEY",
    "OLLAMA_HOST",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


class Recorder:
    """httpx mock transport that records requests and replies with fixed JSON."""

    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self.payload = payload
        self.status = status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(self.status, json=self.payload)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))

    def body(self, i: int = 0) -> dict[str, Any]:
        return json.loads(self.requests[i].content)


def fake_token() -> str:
    return "tok-123"


MESSAGES = [Message("user", "What is X?")]


# --- mock ---------------------------------------------------------------------------


def test_mock_cycles_list() -> None:
    llm = MockLLM(["a", "bb"])
    texts = [llm.complete(MESSAGES).text for _ in range(3)]
    assert texts == ["a", "bb", "a"]
    resp = llm.complete([Message("user", "x" * 40)])
    assert resp.source == "synthetic"
    assert resp.tokens_in == 10
    assert resp.cost_usd_estimated == 0.0
    assert len(llm.calls) == 4


def test_mock_callable() -> None:
    llm = MockLLM(lambda msgs, system: f"{system}:{msgs[-1].content}", model="m1")
    resp = llm.complete(MESSAGES, system="S")
    assert resp.text == "S:What is X?"
    assert resp.model == "m1"


def test_mock_rejects_empty_list() -> None:
    with pytest.raises(ValueError):
        MockLLM([])


# --- ollama -------------------------------------------------------------------------

OLLAMA_REPLY = {
    "message": {"role": "assistant", "content": "answer"},
    "prompt_eval_count": 1000,
    "eval_count": 200,
}


def test_ollama_request_and_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "http://gpu-box:11434/")
    rec = Recorder(OLLAMA_REPLY)
    llm = OllamaLLM("qwen3:8b", client=rec.client())
    resp = llm.complete(
        [Message("user", "q1"), Message("assistant", "a1"), Message("user", "q2")],
        system="sys",
        max_tokens=50,
        temperature=0.3,
        cache_prefix="DOC",
    )
    assert str(rec.requests[0].url) == "http://gpu-box:11434/api/chat"
    body = rec.body()
    assert body["stream"] is False
    # qwen3 is a reasoning model: thinking tokens are added to the output budget
    assert body["options"] == {"temperature": 0.3, "num_predict": 50 + 2048, "num_ctx": 8192}
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][1]["content"] == "DOC\n\nq1"
    assert body["messages"][3]["content"] == "q2"
    assert resp.text == "answer"
    assert resp.source == "ollama:qwen3:8b"
    assert (resp.tokens_in, resp.tokens_out) == (1000, 200)
    assert resp.cost_usd_estimated == 0.0
    expected = estimate_cost("claude-haiku-5-5", 1000, 200)[0]
    assert resp.raw[EQUIVALENT_COST_KEY] == pytest.approx(expected)


def test_ollama_unreachable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    llm = OllamaLLM("m", client=httpx.Client(transport=httpx.MockTransport(refuse)))
    with pytest.raises(RuntimeError, match="not reachable"):
        llm.complete(MESSAGES)


def test_ollama_missing_model() -> None:
    rec = Recorder({"error": "model not found"}, status=404)
    with pytest.raises(RuntimeError, match="ollama pull m"):
        OllamaLLM("m", client=rec.client()).complete(MESSAGES)


# --- paid adapters: spend guard -----------------------------------------------------


def _claude(client: httpx.Client) -> LLM:
    return ClaudeLLM(api_key="sk-test", client=client)


def _gemini(client: httpx.Client) -> LLM:
    return GeminiVertexLLM("gemini-x", project="p", token_provider=fake_token, client=client)


def _deepseek(client: httpx.Client) -> LLM:
    return DeepSeekVertexLLM("deepseek-x", project="p", token_provider=fake_token, client=client)


@pytest.mark.parametrize("factory", [_claude, _gemini, _deepseek])
def test_paid_adapters_refuse_without_spend(factory: Callable[[httpx.Client], LLM]) -> None:
    rec = Recorder({})
    with pytest.raises(SpendNotAllowedError):
        factory(rec.client()).complete(MESSAGES)
    assert rec.requests == []


# --- anthropic ----------------------------------------------------------------------

CLAUDE_REPLY = {
    "content": [{"type": "text", "text": "Hi"}, {"type": "text", "text": " there"}],
    "usage": {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 0,
    },
}


def test_claude_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGMARK_ALLOW_SPEND", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env")
    rec = Recorder(CLAUDE_REPLY)
    llm = ClaudeLLM(client=rec.client())
    resp = llm.complete(MESSAGES, system="sys", max_tokens=99, cache_prefix="DOC")
    req = rec.requests[0]
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == "sk-env"
    assert req.headers["anthropic-version"] == "2023-06-01"
    body = rec.body()
    assert body["model"] == "claude-haiku-5-5"
    assert body["max_tokens"] == 99
    assert body["system"] == "sys"
    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "DOC", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "What is X?"},
    ]
    assert resp.text == "Hi there"
    assert resp.source == "live:anthropic:claude-haiku-5-5"
    assert (resp.tokens_in, resp.tokens_out, resp.cache_read_tokens) == (100, 20, 1000)
    assert resp.cost_usd_estimated == pytest.approx(
        estimate_cost("claude-haiku-5-5", 100, 20, 1000)[0]
    )
    assert resp.price_source is not None


def test_claude_without_prefix_uses_plain_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGMARK_ALLOW_SPEND", "1")
    rec = Recorder(CLAUDE_REPLY)
    ClaudeLLM(api_key="k", client=rec.client()).complete(MESSAGES)
    body = rec.body()
    assert body["messages"] == [{"role": "user", "content": "What is X?"}]
    assert "system" not in body


def test_claude_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGMARK_ALLOW_SPEND", "1")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        ClaudeLLM(client=Recorder({}).client()).complete(MESSAGES)


# --- gemini vertex ------------------------------------------------------------------

GEMINI_REPLY = {
    "candidates": [{"content": {"role": "model", "parts": [{"text": "G"}]}}],
    "usageMetadata": {
        "promptTokenCount": 50,
        "candidatesTokenCount": 5,
        "cachedContentTokenCount": 10,
    },
}


def test_gemini_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGMARK_ALLOW_SPEND", "1")
    rec = Recorder(GEMINI_REPLY)
    llm = GeminiVertexLLM(
        "gemini-x",
        project="proj",
        location="europe-west4",
        token_provider=fake_token,
        client=rec.client(),
    )
    resp = llm.complete(
        [Message("user", "q"), Message("assistant", "a"), Message("user", "q2")],
        system="sys",
        max_tokens=10,
        cache_prefix="DOC",
    )
    req = rec.requests[0]
    assert str(req.url) == (
        "https://europe-west4-aiplatform.googleapis.com/v1/projects/proj/locations/"
        "europe-west4/publishers/google/models/gemini-x:generateContent"
    )
    assert req.headers["Authorization"] == "Bearer tok-123"
    body = rec.body()
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["contents"][0]["parts"][0]["text"] == "DOC\n\nq"
    assert body["systemInstruction"] == {"parts": [{"text": "sys"}]}
    assert body["generationConfig"]["maxOutputTokens"] == 10
    assert resp.text == "G"
    assert resp.source == "live:gemini-vertex:gemini-x"
    assert (resp.tokens_in, resp.tokens_out, resp.cache_read_tokens) == (40, 5, 10)


def test_gemini_project_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGMARK_ALLOW_SPEND", "1")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "envproj")
    rec = Recorder(GEMINI_REPLY)
    GeminiVertexLLM("g", token_provider=fake_token, client=rec.client()).complete(MESSAGES)
    assert "/projects/envproj/locations/us-central1/" in str(rec.requests[0].url)


def test_gemini_missing_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGMARK_ALLOW_SPEND", "1")
    with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
        GeminiVertexLLM("g", token_provider=fake_token, client=Recorder({}).client()).complete(
            MESSAGES
        )


# --- deepseek vertex ----------------------------------------------------------------

DEEPSEEK_REPLY = {
    "choices": [{"message": {"role": "assistant", "content": "D"}}],
    "usage": {"prompt_tokens": 30, "completion_tokens": 3},
}


def test_deepseek_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGMARK_ALLOW_SPEND", "1")
    rec = Recorder(DEEPSEEK_REPLY)
    llm = DeepSeekVertexLLM(
        "deepseek-ai/deepseek-x", project="proj", token_provider=fake_token, client=rec.client()
    )
    resp = llm.complete(MESSAGES, system="sys", cache_prefix="DOC")
    req = rec.requests[0]
    assert str(req.url) == (
        "https://us-central1-aiplatform.googleapis.com/v1/projects/proj/locations/"
        "us-central1/endpoints/openapi/chat/completions"
    )
    assert "deepseek.com" not in str(req.url)
    assert req.headers["Authorization"] == "Bearer tok-123"
    body = rec.body()
    assert body["model"] == "deepseek-ai/deepseek-x"
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "DOC\n\nWhat is X?"},
    ]
    assert resp.text == "D"
    assert resp.source == "live:deepseek-vertex:deepseek-ai/deepseek-x"
    assert (resp.tokens_in, resp.tokens_out) == (30, 3)


# --- registry -----------------------------------------------------------------------


def test_make_llm_specs() -> None:
    mock = make_llm("mock")
    assert isinstance(mock, MockLLM)
    assert mock.complete(MESSAGES).source == "synthetic"
    ollama = make_llm("ollama:qwen3:8b")
    assert isinstance(ollama, OllamaLLM)
    assert ollama.model == "qwen3:8b"
    assert make_llm("anthropic").model == "claude-haiku-5-5"
    assert make_llm("anthropic:claude-sonnet-5-5").model == "claude-sonnet-5-5"
    assert isinstance(make_llm("gemini-vertex:g"), GeminiVertexLLM)
    assert isinstance(make_llm("deepseek-vertex:d"), DeepSeekVertexLLM)


@pytest.mark.parametrize("spec", ["ollama", "gemini-vertex", "deepseek-vertex:", "deepseek", "x"])
def test_make_llm_rejects_bad_specs(spec: str) -> None:
    with pytest.raises(ValueError):
        make_llm(spec)


def test_ollama_available() -> None:
    rec = Recorder({"models": []})
    assert ollama_available("http://h:1", client=rec.client()) is True
    assert str(rec.requests[0].url) == "http://h:1/api/tags"

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    down = httpx.Client(transport=httpx.MockTransport(refuse))
    assert ollama_available(client=down) is False


def test_ollama_thinking_is_kept_out_of_the_answer() -> None:
    reply = {
        "message": {
            "role": "assistant",
            "content": "<think>hmm</think> 60 [1].",
            "thinking": "plan",
        },
        "prompt_eval_count": 10,
        "eval_count": 5,
        "done_reason": "stop",
    }
    llm = OllamaLLM("deepseek-r1:8b", client=Recorder(reply).client())
    resp = llm.complete([Message("user", "q")])
    assert resp.text == "60 [1]." and resp.raw["thinking"] == "plan"
    assert OllamaLLM("llama3.2:3b", client=Recorder(reply).client()).thinking_tokens == 0


def test_ollama_budget_spent_thinking_raises() -> None:
    reply = {"message": {"content": "", "thinking": "..."}, "done_reason": "length"}
    llm = OllamaLLM("deepseek-r1:8b", client=Recorder(reply).client())
    with pytest.raises(RuntimeError, match="thinking"):
        llm.complete([Message("user", "q")])
