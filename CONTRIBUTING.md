# Contributing to ragmark

Thanks for your interest. This guide explains how to work in the repo.
The rules are few and strict: tests with no network, no spending and an honest `source`.

## Requirements

- Python 3.12 (see `.python-version`).
- [uv](https://docs.astral.sh/uv/).
- Optional: Ollama to try a local LLM. Docker for Postgres + pgvector.

## Branch flow (gitflow)

| Branch | Branches off | Merges into | Use |
|---|---|---|---|
| `feature/<topic>` | `develop` | `develop` (PR) | New feature |
| `fix/<topic>` | `develop` | `develop` (PR) | Non-urgent fix |
| `develop` | | `staging` (PR) | Integration |
| `staging` | | `main` (PR) | Pre-release validation |
| `hotfix/<topic>` | `main` | `main` and `develop` (PR) | Urgent production fix |

Steps:

1. Create the branch from `develop`: `git switch develop && git switch -c feature/my-change`.
2. Open a PR into `develop`. Use the PR template.
3. `develop` moves to `staging` through a PR. `staging` moves to `main` through a PR.
4. Every release on `main` gets a `vX.Y.Z` tag (for example `v0.1.0`).
5. A `hotfix/*` branches off `main`. Afterwards it is also merged into `develop`.

Do not push directly to `develop`, `staging` or `main`.

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/):

```text
feat(retrieve): add weighted RRF option
fix(store): reject embeddings with wrong dimension
docs: explain spend guard
test(api): cover path traversal on /ingest
```

Common types: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci`, `chore`.
The scope is the module (`ingest`, `chunk`, `embed`, `store`, `retrieve`, `rerank`,
`context`, `llm`, `generate`, `eval`, `bench`, `api`, `demo`, `cli`).

## Local checks

Run these before opening a PR. CI (`.github/workflows/ci.yml`) runs the same on
Ubuntu and Windows, plus a job with Postgres + pgvector.

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$HOME\.venvs\ragmark"
uv sync
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest
```

`UV_PROJECT_ENVIRONMENT` keeps the environment outside the project folder. This helps
when the Desktop is synced to a cloud drive.

Optional tests, outside the default run:

- `uv run pytest -m local_model`: needs `uv sync --extra local` and downloads models.
- `RAGMARK_PG_DSN=... uv run pytest tests/test_pgvector.py`: needs Postgres with pgvector.

## Test rules

- Tests **never** call paid APIs.
- Tests **never** use the network or download models.
- For HTTP adapters, inject an `httpx.Client` with `httpx.MockTransport`.
  See `tests/test_llm.py`, `tests/test_rerank.py` and `tests/test_bench.py`.
- For embeddings, use the `fake` embedder (deterministic, offline).
- For LLMs, use `MockLLM` (`src/ragmark/llm/mock.py`).
- CI has no secrets and does not set `RAGMARK_ALLOW_SPEND`.

## Adding a storage backend

1. Implement the `Store` protocol from `src/ragmark/store/base.py`:
   `upsert_document`, `search_vector`, `search_bm25`, `list_documents`,
   `count_documents`, `count_chunks` and `close`.
2. `upsert_document` replaces the previous version of the document.
3. If the index was built with another embedder (spec or dimension), raise `EmbedderMismatchError`.
4. If your lexical search is not BM25, say so in `SearchHit.method`.
   Example: `PgVectorStore` uses `ts_rank_cd` and sets `method="pg_ts_rank_cd"`.
5. Add tests with the same cases as `tests/test_store.py`. If you need an external
   service, mark them as optional, like `tests/test_pgvector.py`.

## Adding an LLM provider

1. Implement the `LLM` protocol from `src/ragmark/llm/base.py`: the `provider` and
   `model` properties, and the `complete(...)` method, which returns an `LLMResponse`.
2. If the provider charges, call `require_spend("<provider>")` **before** any HTTP
   call. Without `RAGMARK_ALLOW_SPEND=1` it raises `SpendNotAllowedError`.
3. Fill `tokens_in`, `tokens_out`, `latency_ms` and `cost_usd_estimated` with
   `ragmark.cost.estimate_cost`. Add the price to `src/ragmark/cost.py` with its source
   URL and consultation date.
4. Read the key from an environment variable. Add only the **name** to `.env.example`.
5. Register the spec in `make_llm` (`src/ragmark/llm/registry.py`).
6. Accept an injectable `httpx.Client` so it can be tested with `httpx.MockTransport`.

## Honest `source`

Every output states where it comes from. Use only these values (see `src/ragmark/trace.py`):

| Value | When |
|---|---|
| `local:<x>` | Local code with no LLM: BM25, RRF, hashing embedder, local models |
| `ollama:<model>` | Real output from a local model in Ollama |
| `synthetic` | Fixtures, `MockLLM`, extractive baseline: no model wrote it |
| `live:<provider>:<model>` | Real output from a paid API, only with approved spending |

Never publish an estimated number as measured. A configuration that did not run is
stored as `"status": "pending"` with the reason.

## Before the PR

- Update `CHANGELOG.md` under `[Unreleased]`.
- Do not commit `.env`, keys or datasets (`data/` is not versioned).
