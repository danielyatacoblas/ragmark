# ADR 0002: SQLite + FTS5 + sqlite-vec as the default store

- Status: accepted
- Date: 2026-12-04

## Context

ragmark must run for free, offline and on Windows and Linux, including in CI with no services.
Hybrid retrieval needs a lexical index and a vector index. A database server or a
managed vector store complicates installation and may cost money.
The benchmark also needs real BM25, not an approximation.

## Decision

- `SQLiteVecStore` (`src/ragmark/store/sqlite_vec.py`) is the default backend.
- A single file holds documents, chunks, the FTS5 index and the `vec0` index.
- Lexical: FTS5 with `bm25()` and the `unicode61 remove_diacritics 2` tokenizer.
- Vectors: sqlite-vec `vec0` with cosine distance; `score = 1 - distance`.
- `chunks.rowid` joins the two indexes.
- Postgres + pgvector (`src/ragmark/store/pgvector.py`, `pg` extra) is the alternative
  for services. Its lexical search is `ts_rank_cd`, marked as `pg_ts_rank_cd`.

## Consequences

- `uv sync` is enough to index and query. No Docker, no server.
- CI tests the real store on Ubuntu and Windows; Postgres has its own job.
- The index is a file: easy to copy, delete and version outside the repo.
- sqlite-vec is young and is pinned to `>=0.1.9,<0.2`.
- `vec0` vector search is exact, not approximate. It scales well for demo and benchmark
  corpora, not for millions of chunks; pgvector with HNSW is there for that.
- The two backends give different lexical scores. Benchmark results must state the
  backend (`lexical_impl`).
