"""Evaluation harness: retrieval metrics and judged generation over a list of QAItems."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from ragmark.eval.datasets import QAItem
from ragmark.eval.judge import JudgeResult, LLMJudge
from ragmark.eval.metrics import (
    bootstrap_ci,
    dedupe,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from ragmark.generate.answer import Answer
from ragmark.models import SearchHit
from ragmark.retrieve.base import RetrievalResult, Retriever

DocKey = Callable[[SearchHit], str]
AnswerFn = Callable[[str, RetrievalResult], Answer]


def default_doc_key(hit: SearchHit) -> str:
    return hit.chunk.doc_id


def summarize(values: Sequence[float], seed: int = 0) -> dict[str, float | int | None]:
    """Mean with 95 % bootstrap CI; ``None`` fields when there are no values."""
    if not values:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    mean, low, high = bootstrap_ci(values, seed=seed)
    return {"n": len(values), "mean": mean, "ci_low": low, "ci_high": high}


def latency_summary(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None}
    return {"p50": percentile(values, 50), "p95": percentile(values, 95)}


def evaluate_retrieval(
    retriever: Retriever,
    items: Sequence[QAItem],
    k_values: Sequence[int] = (1, 5, 10),
    doc_key: DocKey | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Run every item through ``retriever`` and score the ranked document keys.

    ``doc_key`` maps a hit to the id used by the gold labels: by default
    ``hit.chunk.doc_id``; for folder corpora labeled by file name pass
    ``lambda h: Path(h.source).name``. Retrieval asks for ``max(k_values)`` chunks;
    metrics are computed on the de-duplicated documents of those chunks. Items without
    relevant ids are skipped and counted.
    """
    key = doc_key or default_doc_key
    max_k = max(k_values)
    names = [f"recall@{k}" for k in k_values] + [f"hit@{k}" for k in k_values]
    names += [f"mrr@{max_k}", f"ndcg@{max_k}"]
    per_metric: dict[str, list[float]] = {n: [] for n in names}
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    sources: set[str] = set()
    cost = 0.0
    skipped = 0
    for item in items:
        relevant = set(item.relevant_doc_ids)
        if not relevant:
            skipped += 1
            continue
        start = time.perf_counter()
        result = retriever.retrieve(item.question, k=max_k)
        latency = (time.perf_counter() - start) * 1000
        retrieved = dedupe([key(h) for h in result.hits])
        metrics: dict[str, float] = {}
        for k in k_values:
            metrics[f"recall@{k}"] = recall_at_k(retrieved, relevant, k)
            metrics[f"hit@{k}"] = hit_at_k(retrieved, relevant, k)
        metrics[f"mrr@{max_k}"] = mrr_at_k(retrieved, relevant, max_k)
        metrics[f"ndcg@{max_k}"] = ndcg_at_k(retrieved, relevant, max_k)
        for name, value in metrics.items():
            per_metric[name].append(value)
        latencies.append(latency)
        sources.add(result.source)
        cost += result.cost_usd_estimated
        ranks = {d: (retrieved.index(d) + 1 if d in retrieved else None) for d in sorted(relevant)}
        rows.append(
            {
                "id": item.id,
                "question": item.question,
                "retrieved": retrieved,
                "relevant_ranks": ranks,
                "metrics": metrics,
                "latency_ms": latency,
                "stage_latency_ms": dict(result.latency_ms),
                "method": result.method,
                "source": result.source,
                "cost_usd_estimated": result.cost_usd_estimated,
            }
        )
    return {
        "retriever": retriever.name,
        "n_items": len(rows),
        "skipped_no_relevant": skipped,
        "k_values": list(k_values),
        "sources": sorted(sources),
        "aggregates": {
            **{name: summarize(vals, seed) for name, vals in per_metric.items()},
            "latency_ms": latency_summary(latencies),
            "cost_usd_estimated_total": cost,
        },
        "rows": rows,
    }


JUDGE_METRICS = ("faithfulness", "answer_relevance", "answer_correctness", "citation_precision")


def evaluate_generation(
    items: Sequence[QAItem],
    retriever: Retriever,
    answer_fn: AnswerFn,
    judge: LLMJudge | None,
    k: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Retrieve, answer and (optionally) judge every item.

    Scores the judge could not produce (``None``) are excluded from the means and
    counted in ``judge_errors``. Token and cost totals are kept apart for the
    generator and the judge.
    """
    scores: dict[str, list[float]] = {m: [] for m in JUDGE_METRICS}
    errors: dict[str, int] = dict.fromkeys(JUDGE_METRICS, 0)
    latencies: list[float] = []
    rows: list[dict[str, Any]] = []
    gen_totals = {"tokens_in": 0, "tokens_out": 0, "cost_usd_estimated": 0.0}
    judge_totals = {"tokens_in": 0, "tokens_out": 0, "cost_usd_estimated": 0.0}
    sources: set[str] = set()
    for item in items:
        start = time.perf_counter()
        result = retriever.retrieve(item.question, k=k)
        answer = answer_fn(item.question, result)
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)
        sources.add(answer.source)
        gen_totals["tokens_in"] += answer.tokens_in
        gen_totals["tokens_out"] += answer.tokens_out
        gen_totals["cost_usd_estimated"] += answer.cost_usd_estimated
        judged: dict[str, dict[str, Any]] = {}
        if judge is not None:
            contexts = {h.chunk.id: h.chunk.text for h in result.hits}
            results: list[JudgeResult] = [
                judge.faithfulness(answer.text, list(contexts.values())),
                judge.answer_relevance(item.question, answer.text),
                judge.answer_correctness(item.question, answer.text, item.answers),
                judge.citation_precision(answer, contexts),
            ]
            for jr in results:
                judged[jr.metric] = jr.to_dict()
                judge_totals["tokens_in"] += jr.tokens_in
                judge_totals["tokens_out"] += jr.tokens_out
                judge_totals["cost_usd_estimated"] += jr.cost_usd_estimated
                if jr.score is None:
                    errors[jr.metric] += 1
                else:
                    scores[jr.metric].append(jr.score)
        rows.append(
            {
                "id": item.id,
                "question": item.question,
                "answer": answer.text,
                "answer_source": answer.source,
                "citations": [
                    {"marker": c.marker, "chunk_id": c.chunk_id, "source": c.source}
                    for c in answer.citations
                ],
                "retrieval_method": result.method,
                "retrieval_source": result.source,
                "tokens_in": answer.tokens_in,
                "tokens_out": answer.tokens_out,
                "cost_usd_estimated": answer.cost_usd_estimated,
                "latency_ms": latency,
                "judge": judged,
            }
        )
    return {
        "retriever": retriever.name,
        "n_items": len(rows),
        "answer_sources": sorted(sources),
        "judged": judge is not None,
        "aggregates": {
            **{m: summarize(v, seed) for m, v in scores.items()},
            "judge_errors": errors,
            "latency_ms": latency_summary(latencies),
            "generation": gen_totals,
            "judge": judge_totals,
        },
        "rows": rows,
    }
