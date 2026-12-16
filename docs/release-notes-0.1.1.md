# ragmark 0.1.1: one-command local demo and a clearer walkthrough

## Added

- **One-command local demo:** `docker compose -f infra/docker-compose.yml up --build -d` (or `make demo`) starts Postgres + pgvector, indexes the demo corpus, serves the API with a local Ollama model and a static browser search page. Guide in [docs/LOCAL-DEMO.md](docs/LOCAL-DEMO.md).
- **Postgres from the CLI:** `--pg-dsn` or `RAGMARK_PG_DSN` for `ingest`, `query` and `eval`.
- **Makefile** shortcuts: `demo`, `demo-down`, `demo-reset`, `demo-logs`, `test`.

## Changed

- **New demo video, GIF, screenshots and showcase**, in English: the cited passage is shown next to the answer, the in-browser search states that its embedder is a non-semantic hash, and the real local-model latency is on screen.
- The compose demo uses ports 8800 (API) and 8880 (web) and a local-only default database password.

## Assets

- `demo.mp4`: walkthrough on a CPU-only laptop (ingest, hybrid search, cited answer, benchmark, in-browser search).
