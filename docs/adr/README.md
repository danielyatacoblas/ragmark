# Architecture Decision Records

| ADR | Decision |
|---|---|
| [0001](0001-hybrid-rrf.md) | Hybrid retrieval: BM25 top-20 + vector top-20 fused with Reciprocal Rank Fusion (`k=60`). |
| [0002](0002-sqlite-vec-default.md) | SQLite + FTS5 + sqlite-vec as the default store; Postgres + pgvector as the alternative. |
| [0003](0003-spend-guard-and-honest-sources.md) | Spend guard (`RAGMARK_ALLOW_SPEND=1`) for paid providers and an honest `source` on every output. |
