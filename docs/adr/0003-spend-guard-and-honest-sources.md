# ADR 0003: spend guard and honest `source`

- Status: accepted
- Date: 2026-12-04

## Context

ragmark integrates paid APIs: Claude, Gemini and DeepSeek on Vertex, Voyage rerank and
Vertex AI RAG Engine. A test, a benchmark or a wrong config could spend money without
anyone approving it. Also, an evaluation project loses value if it mixes measured
numbers with numbers that are estimated or come from fixtures or a mock.

## Decision

Spend guard:

- `require_spend(provider)` (`src/ragmark/llm/base.py`) raises `SpendNotAllowedError`
  unless `RAGMARK_ALLOW_SPEND=1`.
- Every paid adapter calls it before any HTTP call.
- The API maps `SpendNotAllowedError` to `403`.
- The benchmark runner does not run paid configs without permission: it writes them as
  `"status": "pending"`, reason `pendiente: requiere gasto`.
- Tests and CI never set the variable and use `httpx.MockTransport`.

Honest `source` on every output (`src/ragmark/trace.py`):

- `local:<x>`: local code with no LLM.
- `ollama:<model>`: real local model.
- `synthetic`: fixtures, `MockLLM`, extractive baseline.
- `live:<provider>:<model>`: real paid API, only with approved spending.

What did not run is not estimated: it stays `pending` with the reason. What failed stays
`error` with the exception.

## Consequences

- No number in the repo comes from a paid model today, and the results show it.
- Spending requires an explicit act: setting the variable.
- The results tables have gaps (`pending`). This is intentional.
- Every new adapter must follow the rule; the PR template checks it.
- `cost.py` records price, source URL and consultation date; the cost is an estimate
  for reports, not billing.
