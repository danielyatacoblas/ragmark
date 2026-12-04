from __future__ import annotations

import math

import pytest

from ragmark.eval.metrics import (
    bootstrap_ci,
    cohen_kappa,
    dedupe,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)

# Chunks of d1 appear twice; after dedupe the ranking is d1, d2, d3, d4.
RETRIEVED = ["d1", "d2", "d1", "d3", "d4"]
RELEVANT = {"d3", "d9"}


def test_dedupe_keeps_first_rank() -> None:
    assert dedupe(RETRIEVED) == ["d1", "d2", "d3", "d4"]


def test_recall() -> None:
    # d3 is at deduped rank 3; d9 is never retrieved. 2 relevant in total.
    assert recall_at_k(RETRIEVED, RELEVANT, 1) == 0.0
    assert recall_at_k(RETRIEVED, RELEVANT, 2) == 0.0
    assert recall_at_k(RETRIEVED, RELEVANT, 3) == 0.5  # 1 of 2
    assert recall_at_k(RETRIEVED, RELEVANT, 10) == 0.5
    # Without dedupe d3 would be at rank 4 and recall@3 would be 0.
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, 2) == 1.0


def test_hit() -> None:
    assert hit_at_k(RETRIEVED, RELEVANT, 2) == 0.0
    assert hit_at_k(RETRIEVED, RELEVANT, 3) == 1.0


def test_mrr() -> None:
    # First relevant at rank 3 -> 1/3; outside the cut-off -> 0.
    assert mrr_at_k(RETRIEVED, RELEVANT, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(RETRIEVED, RELEVANT, 2) == 0.0
    assert mrr_at_k(["x"], {"x"}, 1) == 1.0


def test_ndcg() -> None:
    # DCG = 1/log2(3+1) = 0.5. Ideal: 2 relevant at ranks 1, 2 -> 1 + 1/log2(3) = 1.6309.
    # nDCG@10 = 0.5 / 1.6309 = 0.30657
    assert ndcg_at_k(RETRIEVED, RELEVANT, 10) == pytest.approx(0.5 / (1 + 1 / math.log2(3)))
    assert ndcg_at_k(RETRIEVED, RELEVANT, 10) == pytest.approx(0.30657, abs=1e-5)
    # k=3 caps the ideal too: still 2 relevant fit -> same value.
    assert ndcg_at_k(RETRIEVED, RELEVANT, 3) == pytest.approx(0.30657, abs=1e-5)
    # Perfect ranking -> 1.
    assert ndcg_at_k(["a", "b", "c"], {"a", "b"}, 3) == pytest.approx(1.0)
    # One relevant at rank 2, k=1 ideal = 1 -> DCG@1 = 0.
    assert ndcg_at_k(["b", "a"], {"a"}, 1) == 0.0
    # Same with k=2: 1/log2(3) = 0.63093
    assert ndcg_at_k(["b", "a"], {"a"}, 2) == pytest.approx(0.63093, abs=1e-5)


def test_metric_errors() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 1)
    with pytest.raises(ValueError):
        mrr_at_k(["a"], {"a"}, 0)


def test_percentile() -> None:
    values = [4.0, 1.0, 3.0, 2.0]
    # sorted 1,2,3,4; pos = 3 * q/100
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == 2.5  # pos 1.5 -> 2 + 0.5 * (3 - 2)
    assert percentile(values, 95) == pytest.approx(3.85)  # pos 2.85 -> 3 + 0.85
    assert percentile(values, 100) == 4.0
    assert percentile([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_bootstrap_ci() -> None:
    assert bootstrap_ci([0.5] * 10) == (0.5, 0.5, 0.5)
    values = [0.0, 1.0] * 20
    mean, low, high = bootstrap_ci(values, n_resamples=500, seed=3)
    assert mean == 0.5
    assert 0.0 < low < 0.5 < high < 1.0
    assert bootstrap_ci(values, n_resamples=500, seed=3) == (mean, low, high)
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_cohen_kappa() -> None:
    # po = 3/4; p(a=1)=0.5, p(b=1)=0.25 -> pe = 0.5*0.25 + 0.5*0.75 = 0.5
    # kappa = (0.75 - 0.5) / (1 - 0.5) = 0.5
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    # Total disagreement on balanced labels: po = 0, pe = 0.5 -> -1
    assert cohen_kappa(["y", "n"], ["n", "y"]) == pytest.approx(-1.0)
    # Both raters always say the same single label: pe = 1, perfect agreement -> 1
    assert cohen_kappa(["y", "y"], ["y", "y"]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 0])
