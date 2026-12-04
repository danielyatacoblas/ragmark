# ADR 0001: hybrid retrieval with Reciprocal Rank Fusion

- Status: accepted
- Date: 2026-12-04

## Context

Vector search catches paraphrases but fails with proper names, codes and rare terms.
BM25 does the opposite. Two lists must be combined whose scores are not comparable:
BM25 is unbounded and cosine goes from -1 to 1. Normalizing scores requires calibration
per corpus and per backend; on top of that, Postgres uses `ts_rank_cd`, another scale.

## Decision

- `HybridRetriever` (`src/ragmark/retrieve/retrievers.py`) asks BM25 for the top-20 and
  vectors for the top-20 (`k_candidates=20`).
- It fuses them with RRF (`src/ragmark/retrieve/rrf.py`):
  `rrf(d) = Σ 1 / (k + rank(d))`, rank starting at 1, `k=60`.
- Ties: best individual rank, then chunk id.
- Each fused hit keeps the score and rank from each method, plus `rrf`.
- The optional reranker runs on the fused list.
- `k_candidates` and `rrf_k` can be changed per config (`options` in `configs/bench/*.yaml`).

## Consequences

- RRF uses only ranks: no score calibration between BM25, `ts_rank_cd` and cosine.
- `k=60` is the usual value in the RRF literature; it keeps the first place of a single
  list from dominating.
- 20 candidates per list give the reranker room without making the query more expensive.
- Deterministic: same index and same query give the same order. The browser demo
  reproduces the Python numbers.
- Score magnitude is lost: a very clear BM25 hit weighs the same as a marginal one at
  the same rank.
- Gain not yet shown: on the demo corpus, BM25, vector and hybrid tie at the ceiling.
  The hypotheses will be measured with MIRACL-es, SQAC and SQuAD 2.0 (pending).
