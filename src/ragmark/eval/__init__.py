"""Evaluation harness: retrieval metrics, LLM judge, dataset loaders."""

from ragmark.eval.datasets import (
    QAItem,
    load_miracl,
    load_queries_json,
    load_squad_format,
    regroup_by_article,
    sample_items,
)
from ragmark.eval.harness import evaluate_generation, evaluate_retrieval
from ragmark.eval.judge import JudgeResult, LLMJudge
from ragmark.eval.metrics import (
    bootstrap_ci,
    cohen_kappa,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)

__all__ = [
    "JudgeResult",
    "LLMJudge",
    "QAItem",
    "bootstrap_ci",
    "cohen_kappa",
    "evaluate_generation",
    "evaluate_retrieval",
    "hit_at_k",
    "load_miracl",
    "load_queries_json",
    "load_squad_format",
    "mrr_at_k",
    "ndcg_at_k",
    "percentile",
    "recall_at_k",
    "regroup_by_article",
    "sample_items",
]
