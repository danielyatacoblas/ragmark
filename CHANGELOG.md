# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-12-15

### Added

- One-command local demo (`docker compose -f infra/docker-compose.yml up --build -d` or
  `make demo`): Postgres + pgvector, a seed job that indexes the demo corpus, the API answering
  with Ollama on the host, and a static browser search page (`demo/web/`). Guide in
  `docs/LOCAL-DEMO.md`.
- `--pg-dsn` (or `RAGMARK_PG_DSN`) for `ragmark ingest`, `query` and `eval`.
- `Makefile` with `demo`, `demo-down`, `demo-reset`, `demo-logs` and `test`.

### Changed

- The compose demo publishes the API on port 8800 and the web page on 8880 (configurable),
  and uses a local-only default database password.
- Demo video, GIF, screenshots and showcase re-recorded in English: fixed header and caption
  bar, the cited passage next to the answer, the real local-model latency, a note that the
  browser embedder is not semantic, and a closing architecture frame. `scripts/record-demo.py`
  now fails if a frame's content overflows.

## [0.1.0] - 2026-12-04

### Added

- Ingestion (`ingest/`): Markdown (`.md`, `.markdown`), HTML (`.html`, `.htm`), PDF (text
  layer, no OCR) and DOCX into a common `Document`.
- Chunking (`chunk/`): `fixed`, `recursive` and `heading` strategies (heading path in
  metadata), sizes in characters, YAML configuration (`configs/chunking.yaml`).
- Embeddings (`embed/`): `fake` embedder (FNV-1a hashing, deterministic, offline) and any
  sentence-transformers model, with the `bge-m3` alias (`local` extra).
- Storage (`store/`): SQLite + FTS5 + sqlite-vec by default; Postgres + pgvector
  (`pg` extra) with `ts_rank_cd` lexical search, marked as `pg_ts_rank_cd`.
- Retrieval (`retrieve/`): vector, BM25, hybrid RRF (k=60 over the top-20 of each list) and
  full context (whole corpus if it fits in 90K tokens; otherwise fallback or error).
- In-process BM25 index serializable to JSON, for backends without BM25 and the browser demo.
- Reranking (`rerank/`): local cross-encoder (`local` extra) and Voyage `rerank-2.5` (paid).
- Contextual retrieval (`context/`): per-chunk context written by an LLM, document as a
  cacheable prefix, and on-disk cache.
- LLMs (`llm/`): `mock`, `ollama:<model>` (with a reasoning budget and a 900 s timeout),
  `anthropic:<model>`, `gemini-vertex:<model>` and `deepseek-vertex:<model>`.
- Spend guard: `require_spend` and `RAGMARK_ALLOW_SPEND=1` for every paid adapter.
- Price table (`cost.py`) with source URL and consultation date (2026-12-03).
- Generation (`generate/`): numbered context, `[n]` citations, LLM-free lexical citation
  checker and LLM-free extractive baseline.
- Evaluation (`eval/`): recall@k, hit@k, MRR, nDCG, bootstrap intervals, Cohen's kappa,
  LLM judge (faithfulness, relevance, correctness, citation precision) and loaders for
  MIRACL, SQAC and SQuAD 2.0.
- Benchmark (`bench/`): YAML configs C0–C6, V1–V2 (`configs/bench/`), runner with
  reproducible JSON results, `pending` status with reason and `error` with the exception,
  cost per 1,000 queries and a Vertex AI RAG Engine adapter (paid, endpoints unverified).
- First retrieval results on the demo corpus (`benchmarks/results/`).
- Shared trace format (`trace.py`) with honest `source`: `local:*`, `ollama:*`,
  `synthetic`, `live:*`.
- FastAPI API (`api/`): `/health`, `/ingest`, `/query`, `/eval/run`, configured through
  environment variables; `/ingest` limited to `RAGMARK_INGEST_ROOT` and `/eval/run` to
  `configs/bench`, both rejecting path traversal.
- `ragmark` CLI: `ingest`, `query`, `eval`, `bench`, `demo export`, `serve`.
- Demo export (`demo/`): JSON indexes and `search.js`, a dependency-free ES module that
  reproduces BM25 + vector + RRF in the browser; `scripts/check_search_js.mjs` verifies it.
- Spanish-language demo corpus (`corpora/ragmark-demo-es`, CC BY 4.0) with 30 labeled questions.
- `scripts/download_datasets.py` (dry run by default, `--yes` to download).
- `infra/` folder: `infra/Dockerfile` (non-root), `infra/docker-compose.yml` with API +
  Postgres/pgvector and an optional `ollama` profile (default `RAGMARK_LLM` is `mock`;
  run with `docker compose -f infra/docker-compose.yml up`), unverified, and
  `infra/cloudrun/service.yaml`, a Cloud Run template that is not applied.
- `scripts/record-demo.py`: demo video and screenshots with Playwright.
- README in English with screenshots.
- CI on GitHub Actions: ruff, pyright and pytest on Ubuntu and Windows, plus a job with pgvector.

### Fixed

- CI now also runs on pushes to `develop` and `staging`, and uses Node 24 action majors
  (`actions/checkout@v7`, `astral-sh/setup-uv@v10.4.2`, pinned exactly because setup-uv
  publishes no floating major tag).

### Verified

- Postgres + pgvector backend: 17 tests pass in CI against `pgvector/pgvector:pg17`.
