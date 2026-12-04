"""Retrieval metrics, bootstrap confidence intervals and agreement statistics.

Relevance is binary. Retrieved ids are de-duplicated keeping the first rank, because
several chunks of one document may be retrieved and gold labels are per document.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Hashable, Sequence


def dedupe(ids: Sequence[str]) -> list[str]:
    """Drop repeated ids, keeping the first (best) rank of each."""
    return list(dict.fromkeys(ids))


def _check(relevant_ids: set[str], k: int) -> None:
    if k <= 0:
        raise ValueError("k must be >= 1")
    if not relevant_ids:
        raise ValueError("relevant_ids is empty: the metric is undefined")


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant ids found in the top ``k``."""
    _check(relevant_ids, k)
    top = dedupe(retrieved_ids)[:k]
    return sum(1 for d in top if d in relevant_ids) / len(relevant_ids)


def hit_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """1.0 if at least one relevant id is in the top ``k``, else 0.0."""
    _check(relevant_ids, k)
    return 1.0 if any(d in relevant_ids for d in dedupe(retrieved_ids)[:k]) else 0.0


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Reciprocal rank of the first relevant id in the top ``k`` (0.0 if none)."""
    _check(relevant_ids, k)
    for rank, d in enumerate(dedupe(retrieved_ids)[:k], start=1):
        if d in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Binary nDCG: gain 1 per relevant id, discount ``1 / log2(rank + 1)``."""
    _check(relevant_ids, k)
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, d in enumerate(dedupe(retrieved_ids)[:k], start=1)
        if d in relevant_ids
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant_ids), k) + 1))
    return dcg / ideal


def percentile(values: Sequence[float], q: float) -> float:
    """Percentile with linear interpolation between closest ranks (numpy's default)."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be in [0, 100]")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100.0
    low = math.floor(pos)
    high = math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean and percentile-bootstrap ``(1 - alpha)`` interval: ``(mean, low, high)``.

    Deterministic for a given ``seed``.
    """
    if not values:
        raise ValueError("bootstrap_ci of an empty sequence")
    data = list(values)
    n = len(data)
    mean = sum(data) / n
    rng = random.Random(seed)
    means = [sum(rng.choices(data, k=n)) / n for _ in range(n_resamples)]
    return mean, percentile(means, 100 * alpha / 2), percentile(means, 100 * (1 - alpha / 2))


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa between two raters' labels on the same items."""
    if len(a) != len(b):
        raise ValueError("both raters must label the same number of items")
    if not a:
        raise ValueError("cohen_kappa of empty sequences")
    n = len(a)
    observed = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    count_a = Counter(a)
    count_b = Counter(b)
    expected = sum(count_a[label] * count_b[label] for label in count_a) / (n * n)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)
