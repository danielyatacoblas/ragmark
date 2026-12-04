from __future__ import annotations

import httpx

from ragmark.llm.anthropic import DEFAULT_CLAUDE_MODEL, ClaudeLLM
from ragmark.llm.base import LLM, Message
from ragmark.llm.deepseek_vertex import DeepSeekVertexLLM
from ragmark.llm.gemini_vertex import GeminiVertexLLM
from ragmark.llm.mock import MockLLM
from ragmark.llm.ollama import OllamaLLM, resolve_ollama_host

SPEC_HELP = (
    "mock | ollama:<model> | anthropic[:<model>] | gemini-vertex:<model> | deepseek-vertex:<model>"
)


def _mock_echo(messages: list[Message], system: str | None) -> str:
    last = messages[-1].content if messages else ""
    return f"[mock] {last[:200]}"


def make_llm(spec: str) -> LLM:
    """Build an LLM from a spec string. Vertex adapters read GOOGLE_CLOUD_PROJECT and
    GOOGLE_CLOUD_LOCATION from the environment."""
    name, _, model = spec.partition(":")
    name = name.strip().lower()
    model = model.strip()
    if name == "mock":
        return MockLLM(_mock_echo, model=model or "mock")
    if name == "anthropic":
        return ClaudeLLM(model or DEFAULT_CLAUDE_MODEL)
    if not model and name in {"ollama", "gemini-vertex", "deepseek-vertex"}:
        raise ValueError(f"LLM spec {spec!r} needs a model, e.g. {name}:<model>")
    if name == "ollama":
        return OllamaLLM(model)
    if name == "gemini-vertex":
        return GeminiVertexLLM(model)
    if name == "deepseek-vertex":
        return DeepSeekVertexLLM(model)
    raise ValueError(f"Unknown LLM spec {spec!r}. Use: {SPEC_HELP}")


def ollama_available(base_url: str | None = None, *, client: httpx.Client | None = None) -> bool:
    """True when Ollama answers ``GET /api/tags`` within one second."""
    url = f"{resolve_ollama_host(base_url)}/api/tags"
    try:
        getter = client.get if client is not None else httpx.get
        resp = getter(url, timeout=1.0)
        return resp.status_code == 200
    except Exception:
        return False
