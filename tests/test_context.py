from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ragmark.context import Contextualizer
from ragmark.llm import ClaudeLLM, Message, MockLLM
from ragmark.models import Chunk, Document

DOC = Document(id="doc1", source="a.md", text="# Title\n\nBody about cats.", format="md")
CHUNKS = [
    Chunk(id="c0", doc_id="doc1", index=0, text="Cats sleep a lot.", metadata={"h": "Title"}),
    Chunk(id="c1", doc_id="doc1", index=1, text="Cats purr."),
]


def test_contextualize_prepends_context(tmp_path: Path) -> None:
    llm = MockLLM(["Ctx A.", "Ctx B."])
    ctx = Contextualizer(llm, cache_path=tmp_path / "ctx.json")
    out = ctx.contextualize(DOC, CHUNKS)
    assert [c.text for c in out] == ["Ctx A.\n\nCats sleep a lot.", "Ctx B.\n\nCats purr."]
    assert out[0].metadata == {"h": "Title", "context": "Ctx A.", "context_source": "synthetic"}
    assert out[0].id == "c0"
    assert CHUNKS[0].text == "Cats sleep a lot."
    assert ctx.stats.calls == 2
    assert ctx.stats.cache_hits == 0
    assert ctx.stats.tokens_in > 0


def test_disk_cache_makes_rerun_free(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "ctx.json"
    Contextualizer(MockLLM(["one", "two"]), cache_path=path).contextualize(DOC, CHUNKS)
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 2

    llm2 = MockLLM(["should not be used"])
    ctx2 = Contextualizer(llm2, cache_path=path)
    out = ctx2.contextualize(DOC, CHUNKS)
    assert [c.metadata["context"] for c in out] == ["one", "two"]
    assert ctx2.stats.calls == 0
    assert ctx2.stats.cache_hits == 2
    assert llm2.calls == []


def test_cache_key_depends_on_model(tmp_path: Path) -> None:
    path = tmp_path / "ctx.json"
    Contextualizer(MockLLM(["x"], model="m1"), cache_path=path).contextualize(DOC, CHUNKS[:1])
    ctx = Contextualizer(MockLLM(["y"], model="m2"), cache_path=path)
    assert ctx.contextualize(DOC, CHUNKS[:1])[0].metadata["context"] == "y"
    assert ctx.stats.calls == 1


def test_document_goes_in_cache_prefix() -> None:
    seen: list[tuple[list[Message], str | None]] = []

    def respond(messages: list[Message], system: str | None) -> str:
        seen.append((messages, system))
        return "  ctx  "

    out = Contextualizer(MockLLM(respond)).contextualize(DOC, CHUNKS[:1])
    assert out[0].metadata["context"] == "ctx"
    messages, system = seen[0]
    assert "Cats sleep a lot." in messages[0].content
    assert DOC.text not in messages[0].content
    assert system is not None


def test_empty_context_keeps_text() -> None:
    out = Contextualizer(MockLLM([""])).contextualize(DOC, CHUNKS[:1])
    assert out[0].text == "Cats sleep a lot."


def test_claude_prompt_caching_and_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGMARK_ALLOW_SPEND", "1")
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Ctx."}],
                "usage": {"input_tokens": 50, "output_tokens": 10, "cache_read_input_tokens": 500},
            },
        )

    llm = ClaudeLLM(api_key="k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    ctx = Contextualizer(llm)
    out = ctx.contextualize(DOC, CHUNKS)
    assert out[0].metadata["context_source"] == "live:anthropic:claude-haiku-5-5"
    first_block = bodies[0]["messages"][0]["content"][0]
    assert first_block["cache_control"] == {"type": "ephemeral"}
    assert DOC.text in first_block["text"]
    assert ctx.stats.cache_read_tokens == 1000
    assert ctx.stats.cost_usd_estimated > 0
