from __future__ import annotations

from ragmark.generate import (
    SYSTEM_PROMPT,
    build_prompt,
    extractive_answer,
    generate_answer,
    support_score,
    verify_citations,
)
from ragmark.llm.base import Message
from ragmark.llm.mock import MockLLM
from ragmark.models import Chunk, SearchHit
from ragmark.retrieve.base import RetrievalResult

HITS = [
    SearchHit(
        Chunk("c1", "d1", 0, "El reembolso se hace en 7 días hábiles.", {"headings": ["Política"]}),
        0.9,
        "docs/politica.pdf",
        "hybrid",
    ),
    SearchHit(
        Chunk("c2", "d2", 0, "La biblioteca abre los sábados de 10:00 a 14:00."),
        0.5,
        "docs/biblioteca.html",
        "hybrid",
    ),
]
RESULT = RetrievalResult(query="q", hits=HITS, method="hybrid")


def test_prompt_numbers_context() -> None:
    prompt = build_prompt("¿Cuándo reembolsan?", HITS)
    assert "[1] (politica.pdf § Política)\nEl reembolso" in prompt
    assert "[2] (biblioteca.html)" in prompt
    assert prompt.endswith("Question: ¿Cuándo reembolsan?")


def test_support_score() -> None:
    assert (
        support_score("El reembolso tarda 7 días [1].", HITS[0].chunk.text) == 2 / 3
    )  # reembolso, dias; not tarda
    assert support_score("Los gatos vuelan.", HITS[0].chunk.text) == 0.0
    assert support_score("[1]", "x") == 1.0


def test_verify_good_and_bad_citations() -> None:
    text = "El reembolso se hace en 7 días hábiles [1]. Abre los domingos por la noche [2]."
    cites = verify_citations(text, HITS)
    assert [(c.marker, c.chunk_id, c.supported) for c in cites] == [
        (1, "c1", True),
        (2, "c2", False),
    ]


def test_generate_answer_with_mock_llm() -> None:
    seen: list[tuple[list[Message], str | None]] = []

    def reply(messages: list[Message], system: str | None) -> str:
        seen.append((messages, system))
        return "Se reembolsa en 7 días hábiles [1]. Ver también [9]."

    answer = generate_answer("¿Cuándo reembolsan?", RESULT, MockLLM(reply))
    assert seen[0][1] == SYSTEM_PROMPT
    assert "[1] (politica.pdf" in seen[0][0][0].content
    assert answer.source == "synthetic"  # MockLLM never pretends to be a real model
    assert [c.chunk_id for c in answer.citations] == ["c1"]
    assert answer.citations[0].supported is True
    assert answer.data["invalid_markers"] == [9]
    assert answer.context_chunk_ids == ["c1", "c2"]


def test_extractive_answer() -> None:
    answer = extractive_answer("¿En cuántos días se hace el reembolso?", RESULT)
    assert answer.text == "El reembolso se hace en 7 días hábiles. [1]"
    assert answer.source == "synthetic" and answer.citations[0].supported
    nothing = extractive_answer("xyz", RESULT)
    assert nothing.citations == [] and "No encuentro" in nothing.text
