"""LLM-as-judge metrics: faithfulness, answer relevance, correctness, citation precision.

The judge asks for strict JSON and parses it defensively (code fences, text around the
object). When the reply cannot be parsed the score is ``None`` and ``error`` says why;
a parse failure is never turned into a number. Every result records the judge's
``source``, model, tokens and estimated cost.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, cast

from ragmark.generate.answer import Answer
from ragmark.llm.base import LLM, LLMResponse, Message

SYSTEM = (
    "You are a strict evaluator of answers produced by a retrieval-augmented system. "
    "Reply with one JSON object only, no prose and no code fences."
)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class JudgeParseError(ValueError):
    """The judge reply did not contain the expected JSON."""


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from ``text``.

    Accepts a bare object, an object inside a fenced code block, or an object with
    text before or after it.
    """
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    decoder = json.JSONDecoder()
    for candidate in candidates:
        for start in (i for i, ch in enumerate(candidate) if ch == "{"):
            try:
                obj, _ = decoder.raw_decode(candidate, start)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return cast(dict[str, Any], obj)
    raise JudgeParseError(f"no JSON object in judge reply: {text[:200]!r}")


@dataclass(slots=True)
class JudgeResult:
    metric: str
    score: float | None
    error: str | None = None
    details: dict[str, Any] = field(default_factory=lambda: {})
    source: str = ""
    provider: str = ""
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd_estimated: float = 0.0
    price_source: str | None = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _score(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise JudgeParseError(f"score must be a number, got {value!r}")
    score = float(value)
    if not 0.0 <= score <= 1.0:
        raise JudgeParseError(f"score must be in [0, 1], got {score}")
    return score


def _items(obj: dict[str, Any], key: str) -> list[dict[str, Any]]:
    raw = obj.get(key)
    if not isinstance(raw, list):
        raise JudgeParseError(f"'{key}' must be a list")
    items: list[dict[str, Any]] = []
    for entry in cast(list[Any], raw):
        if not isinstance(entry, dict):
            raise JudgeParseError(f"every '{key}' entry must be an object")
        entry_dict = cast(dict[str, Any], entry)
        if not isinstance(entry_dict.get("supported"), bool):
            raise JudgeParseError(f"every '{key}' entry needs a boolean 'supported'")
        items.append(entry_dict)
    return items


def _numbered(texts: Sequence[str]) -> str:
    return "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, start=1))


def sentences_with_marker(text: str, marker: int) -> str:
    """Sentences of ``text`` that carry the citation ``[marker]``."""
    tag = f"[{marker}]"
    return " ".join(s for s in _SENTENCE.split(text) if tag in s)


class LLMJudge:
    """Scores answers with an LLM. Use temperature 0 for repeatability."""

    def __init__(self, llm: LLM, max_tokens: int = 1024) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def _ask(self, metric: str, prompt: str) -> tuple[JudgeResult, dict[str, Any] | None]:
        response: LLMResponse = self.llm.complete(
            [Message(role="user", content=prompt)],
            system=SYSTEM,
            max_tokens=self.max_tokens,
            temperature=0.0,
        )
        result = JudgeResult(
            metric=metric,
            score=None,
            source=response.source,
            provider=response.provider,
            model=response.model,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
            cost_usd_estimated=response.cost_usd_estimated,
            price_source=response.price_source,
            latency_ms=response.latency_ms,
        )
        try:
            return result, parse_json_object(response.text)
        except JudgeParseError as exc:
            result.error = str(exc)
            result.details["raw"] = response.text
            return result, None

    def _no_call(self, metric: str, error: str | None) -> JudgeResult:
        return JudgeResult(
            metric=metric,
            score=None,
            error=error,
            source="local:ragmark",
            provider=self.llm.provider,
            model=self.llm.model,
        )

    def faithfulness(self, answer: str, contexts: Sequence[str]) -> JudgeResult:
        """Share of the answer's claims supported by ``contexts``."""
        if not contexts:
            return self._no_call("faithfulness", "no contexts to check against")
        prompt = (
            "Split the ANSWER into atomic factual claims. For each claim decide whether "
            "the CONTEXT passages support it.\n"
            'Return {"claims": [{"claim": "...", "supported": true}]}. '
            'Return {"claims": []} if the answer makes no factual claim.\n\n'
            f"CONTEXT:\n{_numbered(contexts)}\n\nANSWER:\n{answer}"
        )
        result, obj = self._ask("faithfulness", prompt)
        if obj is None:
            return result
        try:
            claims = _items(obj, "claims")
        except JudgeParseError as exc:
            result.error = str(exc)
            return result
        result.details["claims"] = claims
        if not claims:
            result.error = "no claims extracted"
            return result
        result.score = sum(1 for c in claims if c["supported"]) / len(claims)
        return result

    def answer_relevance(self, question: str, answer: str) -> JudgeResult:
        """How directly the answer addresses the question, 0 to 1."""
        prompt = (
            "Rate from 0 to 1 how directly and completely the ANSWER addresses the "
            "QUESTION, ignoring whether it is factually correct.\n"
            'Return {"score": 0.0, "reason": "..."}.\n\n'
            f"QUESTION:\n{question}\n\nANSWER:\n{answer}"
        )
        return self._scored("answer_relevance", prompt)

    def answer_correctness(
        self, question: str, answer: str, gold_answers: Sequence[str]
    ) -> JudgeResult:
        """Agreement of the answer with any of the gold answers, 0 to 1."""
        if not gold_answers:
            return self._no_call("answer_correctness", "no gold answers")
        gold = "\n".join(f"- {g}" for g in gold_answers)
        prompt = (
            "Rate from 0 to 1 whether the ANSWER to the QUESTION states the same facts as "
            "any of the GOLD answers. Extra correct detail is fine; contradictions and "
            "missing key facts lower the score.\n"
            'Return {"score": 0.0, "reason": "..."}.\n\n'
            f"QUESTION:\n{question}\n\nGOLD:\n{gold}\n\nANSWER:\n{answer}"
        )
        return self._scored("answer_correctness", prompt)

    def _scored(self, metric: str, prompt: str) -> JudgeResult:
        result, obj = self._ask(metric, prompt)
        if obj is None:
            return result
        try:
            result.score = _score(obj.get("score"))
        except JudgeParseError as exc:
            result.error = str(exc)
            return result
        result.details["reason"] = obj.get("reason")
        return result

    def citation_precision(self, answer: Answer, contexts: Mapping[str, str]) -> JudgeResult:
        """Share of citations whose cited chunk supports the sentence that cites it.

        ``contexts`` maps chunk id to chunk text. A citation to a chunk that is not in
        ``contexts`` counts as unsupported without asking the LLM.
        """
        metric = "citation_precision"
        if not answer.citations:
            return self._no_call(metric, "answer has no citations")
        verdicts: dict[int, bool] = {}
        to_check: list[tuple[int, str, str]] = []
        for i, cit in enumerate(answer.citations):
            passage = contexts.get(cit.chunk_id)
            claim = sentences_with_marker(answer.text, cit.marker)
            if passage is None or not claim:
                verdicts[i] = False
            else:
                to_check.append((i, claim, passage))
        details: dict[str, Any] = {
            "unchecked": [
                {"marker": answer.citations[i].marker, "reason": "chunk or marker not found"}
                for i in verdicts
            ]
        }
        if not to_check:
            result = self._no_call(metric, None)
        else:
            blocks = "\n\n".join(
                f"CITATION {n}\nSENTENCE: {claim}\nPASSAGE: {passage}"
                for n, (_, claim, passage) in enumerate(to_check, start=1)
            )
            prompt = (
                "For each CITATION decide whether the PASSAGE supports the SENTENCE.\n"
                'Return {"citations": [{"citation": 1, "supported": true}]} with one entry '
                "per citation, in order.\n\n" + blocks
            )
            result, obj = self._ask(metric, prompt)
            if obj is None:
                return result
            try:
                checked = _items(obj, "citations")
            except JudgeParseError as exc:
                result.error = str(exc)
                return result
            if len(checked) != len(to_check):
                result.error = f"expected {len(to_check)} verdicts, got {len(checked)}"
                return result
            for (i, _, _), entry in zip(to_check, checked, strict=True):
                verdicts[i] = bool(entry["supported"])
        result.details.update(details)
        result.details["verdicts"] = [
            {"marker": answer.citations[i].marker, "supported": verdicts[i]}
            for i in sorted(verdicts)
        ]
        result.score = sum(verdicts.values()) / len(verdicts)
        return result
