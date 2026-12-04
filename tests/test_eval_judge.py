from __future__ import annotations

import pytest

from ragmark.eval.judge import JudgeParseError, LLMJudge, parse_json_object, sentences_with_marker
from ragmark.generate.answer import Answer, Citation
from ragmark.llm.base import LLMResponse, Message


class ScriptedLLM:
    """Returns canned replies in order and records the prompts it got."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    @property
    def provider(self) -> str:
        return "scripted"

    @property
    def model(self) -> str:
        return "judge-v0"

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        cache_prefix: str | None = None,
    ) -> LLMResponse:
        self.prompts.append(messages[-1].content)
        return LLMResponse(
            text=self.replies.pop(0),
            provider=self.provider,
            model=self.model,
            source="synthetic",
            tokens_in=100,
            tokens_out=20,
            latency_ms=1.5,
            cost_usd_estimated=0.002,
            price_source="test-price",
        )


def test_parse_json_object_variants() -> None:
    assert parse_json_object('{"score": 1}') == {"score": 1}
    assert parse_json_object('```json\n{"score": 0.5}\n```') == {"score": 0.5}
    assert parse_json_object('Sure! {"a": {"b": 2}} hope it helps {') == {"a": {"b": 2}}
    assert parse_json_object('{broken {"ok": true} tail') == {"ok": True}
    with pytest.raises(JudgeParseError):
        parse_json_object("no json here [1, 2]")


def test_faithfulness_scores_supported_share_and_records_usage() -> None:
    llm = ScriptedLLM(
        [
            '```json\n{"claims": [{"claim": "a", "supported": true},'
            '{"claim": "b", "supported": true}, {"claim": "c", "supported": false}]}\n```'
        ]
    )
    result = LLMJudge(llm).faithfulness("a. b. c.", ["ctx one", "ctx two"])
    assert result.score == pytest.approx(2 / 3)
    assert result.error is None
    assert (result.source, result.provider, result.model) == ("synthetic", "scripted", "judge-v0")
    assert (result.tokens_in, result.tokens_out) == (100, 20)
    assert result.cost_usd_estimated == 0.002
    assert result.price_source == "test-price"
    assert "[1] ctx one" in llm.prompts[0]
    assert "[2] ctx two" in llm.prompts[0]


def test_faithfulness_parse_failure_gives_none() -> None:
    result = LLMJudge(ScriptedLLM(["I think it is faithful."])).faithfulness("x", ["c"])
    assert result.score is None
    assert result.error is not None
    assert result.details["raw"] == "I think it is faithful."
    assert result.tokens_in == 100  # the call still cost tokens


def test_faithfulness_bad_shape_and_no_claims() -> None:
    bad = LLMJudge(ScriptedLLM(['{"claims": [{"claim": "a", "supported": "yes"}]}']))
    assert bad.faithfulness("x", ["c"]).score is None
    empty = LLMJudge(ScriptedLLM(['{"claims": []}'])).faithfulness("x", ["c"])
    assert empty.score is None
    assert empty.error == "no claims extracted"


def test_faithfulness_without_contexts_makes_no_call() -> None:
    llm = ScriptedLLM([])
    result = LLMJudge(llm).faithfulness("x", [])
    assert result.score is None
    assert llm.prompts == []


def test_answer_relevance_and_range_check() -> None:
    judge = LLMJudge(ScriptedLLM(['{"score": 0.8, "reason": "direct"}', '{"score": 1.5}']))
    ok = judge.answer_relevance("q?", "a")
    assert ok.score == 0.8
    assert ok.details["reason"] == "direct"
    out_of_range = judge.answer_relevance("q?", "a")
    assert out_of_range.score is None
    assert out_of_range.error is not None


def test_answer_correctness() -> None:
    llm = ScriptedLLM(['Result: {"score": 1, "reason": "same"}'])
    result = LLMJudge(llm).answer_correctness("q?", "Lima", ["Lima", "la ciudad de Lima"])
    assert result.score == 1.0
    assert "- la ciudad de Lima" in llm.prompts[0]
    no_gold = LLMJudge(ScriptedLLM([])).answer_correctness("q?", "a", [])
    assert no_gold.score is None


def _answer() -> Answer:
    return Answer(
        question="q",
        text="Lima es la capital [1]. Tiene 10 millones [2]. Otro dato [3].",
        citations=[
            Citation(marker=1, chunk_id="c1", source="a.md"),
            Citation(marker=2, chunk_id="c2", source="b.md"),
            Citation(marker=3, chunk_id="gone", source="c.md"),
        ],
        context_chunk_ids=["c1", "c2"],
        source="synthetic",
    )


def test_sentences_with_marker() -> None:
    assert sentences_with_marker(_answer().text, 2) == "Tiene 10 millones [2]."
    assert sentences_with_marker(_answer().text, 9) == ""


def test_citation_precision() -> None:
    llm = ScriptedLLM(
        ['{"citations": [{"citation": 1, "supported": true}, {"citation": 2, "supported": false}]}']
    )
    contexts = {"c1": "Lima es la capital del Perú.", "c2": "Lima tiene 3 millones."}
    result = LLMJudge(llm).citation_precision(_answer(), contexts)
    # [1] supported, [2] not, [3] cites a chunk that was not retrieved -> 1 of 3.
    assert result.score == pytest.approx(1 / 3)
    assert result.source == "synthetic"
    assert "SENTENCE: Tiene 10 millones [2]." in llm.prompts[0]
    assert "gone" not in llm.prompts[0]
    assert [v["supported"] for v in result.details["verdicts"]] == [True, False, False]


def test_citation_precision_edge_cases() -> None:
    no_cit = _answer()
    no_cit.citations = []
    assert LLMJudge(ScriptedLLM([])).citation_precision(no_cit, {}).score is None

    llm = ScriptedLLM([])
    all_missing = LLMJudge(llm).citation_precision(_answer(), {})
    assert all_missing.score == 0.0
    assert llm.prompts == []

    wrong_count = LLMJudge(ScriptedLLM(['{"citations": [{"citation": 1, "supported": true}]}']))
    result = wrong_count.citation_precision(_answer(), {"c1": "x", "c2": "y"})
    assert result.score is None
    assert result.error == "expected 2 verdicts, got 1"
