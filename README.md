<div align="center">

# ragmark

**Small, measurable RAG: hybrid search with cited answers, and a benchmark that tells you if a small knowledge base needs a managed RAG service.**

[![CI](https://github.com/danielyatacoblas/ragmark/actions/workflows/ci.yml/badge.svg)](https://github.com/danielyatacoblas/ragmark/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/danielyatacoblas/ragmark?include_prereleases&label=release)](https://github.com/danielyatacoblas/ragmark/releases)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9)](https://docs.astral.sh/uv/)
[![pyright strict](https://img.shields.io/badge/pyright-strict-informational)](pyproject.toml)
![Paid APIs off by default](https://img.shields.io/badge/paid%20APIs-off%20by%20default-black)

![ragmark: hybrid search with per-method scores, cited answer with its passage, benchmark](docs/showcase.png)

<img src="docs/media/demo.gif" alt="Demo on a CPU-only laptop: ingest, hybrid search with scores, cited answer with its passage, benchmark, in-browser search" width="760">

<sub><a href="docs/media/demo.mp4">Full demo video (MP4, 69 s)</a> · live demo on the portfolio platform: coming soon</sub>

</div>

> Portfolio project by [danielyatacoblas](https://github.com/danielyatacoblas). The demo corpus and its 30 questions were written for this repository (CC BY 4.0). Every number below says where it came from.

**Contents:** [Problem](#2-the-problem) · [Purpose](#3-purpose--objective) · [Solution](#4-the-solution) · [Who it's for](#5-who-its-for) · [Value](#6-why-it-matters--costs) · [Architecture](#7-architecture--tech) · [Infrastructure](#8-infrastructure) · [Quality](#9-quality) · [Try it](#10-try-it) · [Roadmap](#11-roadmap) · [Gitflow](#branching-strategy-gitflow) · [License](#12-license-credits--author) · [Español](#resumen-en-español)

---

## 2. The problem

**Who:** small teams with a knowledge base of 1,000 to 100,000 text chunks, in Spanish or English, deciding between building their own retrieval-augmented generation (RAG) or paying for a managed service.

**What they face today:**

- Managed RAG services are easy to start, but they bill the resources underneath (a database that stays on, embeddings, reranking) even when nobody asks a question.
- Public comparisons are mostly opinions. Few publish recall, latency and cost per query measured the same way for every engine.
- Frameworks with hundreds of connectors hide the few pieces that matter in a small RAG: chunking, lexical plus vector search, fusion and citations.
- Answers without verifiable citations cannot be trusted, and LLM-judged metrics are rarely checked against human labels.

## 3. Purpose & objective

**Purpose:** show, with numbers anyone can reproduce, how far a small hybrid RAG goes and what it costs, next to a vector-only baseline and Vertex AI RAG Engine.

**Objective for v0.1.0:** a library, CLI and API that ingest documents, search them with BM25 + vectors + Reciprocal Rank Fusion, answer with checked citations, and run a benchmark that never invents a number: anything that cannot run is written as `pending` with the reason.

**How success is measured** (targets; measured values are in [Quality](#9-quality)):

| Metric | Target | How it is measured |
|---|---|---|
| Hybrid recall@5 vs vector-only (Spanish) | Hybrid ≥ vector-only | `ragmark bench configs/bench/es.yaml` on MIRACL-es, 95 % bootstrap CI |
| Cost per 1,000 queries | Below a managed service on bases ≤ 100K chunks | Token counts × list prices, with source and date in every trace |
| Answer faithfulness | Judge agreement with humans κ ≥ 0.6 | 50 hand-labeled items, Cohen's kappa |
| Demo cost | $0 | Local models only; paid adapters refuse to run without `RAGMARK_ALLOW_SPEND=1` |
| Browser search parity | Same ranking as Python | `node scripts/check_search_js.mjs` (30 of 30 queries today) |

## 4. The solution

ragmark turns Markdown, HTML, PDF and DOCX files into chunks, indexes them twice (full-text BM25 and vectors) in one SQLite file, fuses both rankings with RRF and answers with numbered citations that a verifier checks against the cited chunk. The same `RetrievalResult` contract feeds the evaluation harness, the benchmark and the Vertex AI RAG Engine adapter, so every engine lands in the same table.

| | | |
|---|---|---|
| ![Ingest](docs/screens/ingest.png) | ![Hybrid search](docs/screens/hybrid-search.png) | ![Answer with citations](docs/screens/answer-citations.png) |
| **Ingest:** 14 documents become 58 heading-aware chunks with local multilingual embeddings and an FTS5 index. | **Hybrid search:** each hit shows its BM25 rank and score, vector rank and score, and the fused RRF score. | **Cited answer:** generated locally by `ollama:deepseek-r1:8b`; each `[n]` is checked against its chunk. |
| ![Benchmark](docs/screens/benchmark.png) | ![Browser search](docs/screens/browser-search.png) | ![Architecture](docs/screens/architecture.png) |
| **Benchmark:** recall@5 and MRR@10 with 95 % confidence intervals; unrun configs say why. | **In the browser:** the exported index and `search.js` rank exactly like Python, no server. | **Pipeline:** ingest, chunk, embed + BM25, store, fuse, rerank, answer. |

Also: **contextual retrieval** (an LLM writes a line of context per chunk, with the document as a cacheable prompt prefix), an optional **reranker** (local cross-encoder or Voyage), a **full-context mode** for corpora under 90K tokens, a **FastAPI service** and **`ragmark demo export`** for the portfolio platform.

### Why these choices

- **Hybrid with RRF.** BM25 nails names, codes and exact terms; vectors catch paraphrases. RRF fuses ranks, not scores, so nothing needs calibrating ([ADR 0001](docs/adr/0001-hybrid-rrf.md)).
- **SQLite + sqlite-vec by default.** Text, lexical index and vectors live in one file; small bases need no server ([ADR 0002](docs/adr/0002-sqlite-vec-default.md)).
- **Honest sources and a spend guard.** Every output says whether it came from local code, a local model, a fixture or a paid API; paid adapters refuse to run unless spending is enabled ([ADR 0003](docs/adr/0003-spend-guard-and-honest-sources.md)).
- **Local first.** With local embeddings and Ollama no text leaves the machine.

## 5. Who it's for

| Audience | Use case |
|---|---|
| Small teams with internal docs | Search and cited answers over a few thousand pages, on one machine, without a vendor. |
| Engineers evaluating RAG | Recall, MRR, faithfulness and cost per query with confidence intervals, reproducible from YAML. |
| Teams deciding build vs buy | The same harness runs the local engine and Vertex AI RAG Engine on the same questions. |
| Readers of the code | A hybrid RAG in about 6,000 lines of typed Python, without a large framework. |

## 6. Why it matters / costs

| You get | Because |
|---|---|
| Numbers, not opinions | Every config is measured with the same contract and bootstrap CIs |
| No surprise bills | Paid providers are off unless `RAGMARK_ALLOW_SPEND=1`; unrun configs stay `pending` |
| Private by default | Local embeddings and Ollama keep documents on the machine |
| A demo that costs nothing to host | The browser runs the exported index; no server, no API key |

### Costs

| Operation | Cost | Source |
|---|---|---|
| Full demo (Ollama, local embeddings, SQLite) | $0 | local |
| Answer with `claude-haiku-5-5`, same prompts (~440 input, ~270 output tokens) | ~$0.18 per 1,000 queries (estimate) | [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing), consulted 2026-12-03 |
| `gemini-embedding-001` embeddings | $0.15 per million tokens | [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing), 2026-12-03 |
| Voyage `rerank-2.5` | $0.05 per million tokens | [Voyage pricing](https://docs.voyageai.com/docs/pricing), 2026-12-03 |
| Vertex AI RAG Engine | No fee of its own; you pay Spanner, embeddings and reranking | [RAG Engine billing](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/rag-engine/rag-engine-billing), 2026-12-03 |

Each trace stores `cost_usd_estimated` with its `price_source`; for Ollama the cost is 0 and the "equivalent if Claude Haiku 5.5 answered" is shown apart, labeled as an estimate.

## 7. Architecture & tech

```mermaid
flowchart LR
  subgraph Ingest
    A[PDF HTML MD DOCX] --> P[parsers]
    P --> C[chunker]
    C -. optional .-> X[contextualizer: LLM + cache]
  end
  C --> E[embedder]
  X --> E
  C --> L[lexical index]
  E --> S[(SQLite + FTS5 + sqlite-vec<br/>or Postgres + pgvector)]
  L --> S
  Q[question] --> R[retriever: vector, BM25, hybrid RRF, full context]
  S --> R
  R --> K[optional reranker]
  K --> G[answer with numbered citations]
  G --> V[citation verifier]
  V --> O[answer + citations + cost + latency + source]
  subgraph Evaluation
    D[datasets] --> H[harness: recall, MRR, nDCG, LLM judge]
    H --> B[bench runner: YAML configs, honest pending]
  end
  R -. RetrievalResult .-> H
  G -. Answer .-> H
```

### Modules

| Module | Folder | Responsibility |
|---|---|---|
| Models & traces | `src/ragmark/models.py`, `trace.py` | `Document`, `Chunk`, `SearchHit`, shared trace format |
| Ingest | `src/ragmark/ingest/` | Markdown, HTML, PDF (text layer), DOCX into Markdown-like text |
| Chunking | `src/ragmark/chunk/` | `fixed`, `recursive`, `heading`; YAML config |
| Embeddings | `src/ragmark/embed/` | `fake` (FNV-1a hashing, portable to JS), sentence-transformers |
| Store | `src/ragmark/store/` | SQLite + FTS5 + sqlite-vec; Postgres + pgvector |
| Retrieval | `src/ragmark/retrieve/` | Vector, BM25, RRF, hybrid, full context, in-memory BM25 |
| Reranking | `src/ragmark/rerank/` | Local cross-encoder, Voyage |
| Context | `src/ragmark/context/` | Contextual retrieval with a disk cache |
| LLM | `src/ragmark/llm/` | Mock, Ollama, Claude, Gemini on Vertex, DeepSeek on Vertex MaaS |
| Generation | `src/ragmark/generate/` | Numbered prompt, citations, verifier, extractive baseline |
| Evaluation | `src/ragmark/eval/` | Metrics, bootstrap, kappa, LLM judge, MIRACL / SQAC / SQuAD loaders |
| Benchmark | `src/ragmark/bench/` | YAML runner, cost model, Vertex AI RAG Engine adapter |
| Service | `src/ragmark/api/`, `cli.py` | FastAPI and the `ragmark` CLI |
| Demo | `src/ragmark/demo/` | Static export for the portfolio platform |

### Repository layout

```
src/ragmark/        library, CLI and API
tests/              170 tests with mocks; small hand-made fixtures
configs/            chunking.yaml and benchmark configs (configs/bench/)
corpora/            Spanish demo corpus (CC BY 4.0) and its 30 labeled questions
benchmarks/         how to reproduce, versioned JSON results (results/)
demo/export/        output of `ragmark demo export` for the portfolio platform
infra/              Dockerfile, docker compose (pgvector, Ollama), Cloud Run template
docs/               architecture, ADRs, screenshots, media, release notes
examples/           one sample file per format (md, html, pdf, docx)
scripts/            dataset download, demo recording, search.js parity check
.github/            CI workflow, pull request and issue templates
```

### Stack

| Area | Package / tool | Version |
|---|---|---|
| Language | Python | 3.12 |
| Packaging | uv | 0.13 |
| API | FastAPI / Uvicorn | 0.165.1 / 0.55.0 |
| Vector search | sqlite-vec (SQLite 3.49 with FTS5) | 0.1.9 |
| Postgres | psycopg (pgvector via SQL) | 3.3.9 |
| Parsing | pypdf, python-docx, beautifulsoup4 | 7.2.0, 1.2.0, 4.15.0 |
| Local models | sentence-transformers, torch (CPU) | 6.3.0, 2.15.0 |
| Local LLM | Ollama with `deepseek-r1:8b` | 0.40.20 |
| HTTP clients | httpx (all providers, no SDKs) | 0.29.0 |
| Quality | ruff, pyright (strict), pytest | 0.17.6, 1.1.414, 9.2.0 |
| Demo recording | Playwright (system Chrome), ffmpeg | 1.65.3 |

Resolved versions from `uv.lock` (2026-12-04).

### Key decisions

- **RRF over score mixing:** ranks only, k = 60 over the top 20 of each method.
- **Postgres lexical search is not BM25:** `ts_rank_cd` scores differently, and results record which lexical variant each engine used.
- **One contract:** `RetrievalResult` is the same for the harness, the benchmark and the Vertex adapter.
- **Pending, never fabricated:** a config that needs spend, a missing model or data is written as `pending` with the reason.
- **Character-based chunk sizes:** deterministic and tokenizer-free (about 4 characters per token).
- **A JS-portable fake embedder:** FNV-1a feature hashing lets the browser embed queries exactly like Python.

### Architecture & engineering practices

- **[Architecture overview](docs/architecture.md)** with diagrams and the reasoning per module.
- **Architecture Decision Records ([index](docs/adr/README.md)):** [0001 Hybrid RRF](docs/adr/0001-hybrid-rrf.md) · [0002 SQLite + sqlite-vec by default](docs/adr/0002-sqlite-vec-default.md) · [0003 Spend guard and honest sources](docs/adr/0003-spend-guard-and-honest-sources.md)
- **Practices:** Gitflow with pull requests, Conventional Commits, CI on every push and pull request, [Keep a Changelog](CHANGELOG.md) with SemVer, [contributing guide](CONTRIBUTING.md) and [security policy](SECURITY.md).

### Security & privacy

| Threat | Defence |
|---|---|
| Leaked API keys | Keys only from environment variables; `.env.example` has names, no values |
| Unexpected spend | Paid adapters raise before any request unless `RAGMARK_ALLOW_SPEND=1` |
| Documents sent to third parties | Local embeddings and Ollama keep everything on the machine; paid providers receive chunks and questions only when enabled |
| Path traversal through the API | `/ingest` only reads inside `RAGMARK_INGEST_ROOT`; `/eval/run` only reads `configs/bench/` |
| Prompt injection in documents | The prompt treats passages as data; citations are verified; no tools are executed from answers |
| Exposed API | No authentication by design: bind to `127.0.0.1`; the public demo is static and read-only |

## 8. Infrastructure

| File | What it is | Status |
|---|---|---|
| [`infra/Dockerfile`](infra/Dockerfile) | API image: Python 3.12 slim, uv, non-root, healthcheck | Not built in CI yet |
| [`infra/docker-compose.yml`](infra/docker-compose.yml) | Local demo: Postgres/pgvector, corpus seed, API with Ollama, browser search page | Tested locally, see [LOCAL-DEMO](docs/LOCAL-DEMO.md) |
| [`infra/cloudrun/service.yaml`](infra/cloudrun/service.yaml) | Read-only API demo, scale to zero, max one instance | Template, **not applied** |

```mermaid
flowchart LR
  subgraph Local ["Local: docker compose, $0"]
    SEED[seed: ingest corpus] --> PG[(Postgres + pgvector)]
    API[ragmark API :8800] --> PG
    API --> OL[Ollama on the host :11434]
    WEB[web :8880] --> EXP[demo/export + search.js]
  end
  subgraph Demo ["Public demo: static, $0"]
    V[Portfolio platform] --> EX[demo/export: JSON index + search.js]
  end
  subgraph Optional ["Optional: not applied"]
    CR[Cloud Run, min 0 / max 1] --> IMG[image with a read-only index]
  end
```

```powershell
docker compose -f infra/docker-compose.yml up --build -d   # or: make demo
```

Browser search at http://127.0.0.1:8880/web/, API at http://127.0.0.1:8800/docs, answers from `ollama:deepseek-r1:8b` on the host. Full walkthrough, live-demo script and how to stop it: [docs/LOCAL-DEMO.md](docs/LOCAL-DEMO.md).

The public demo needs no server: the platform serves `demo/export/` and `search.js` ranks in the browser. Deploying the Cloud Run template needs approval, a GCP project and a budget alert. Details in [infra/README.md](infra/README.md).

## 9. Quality

| Check | Result |
|---|---|
| `ruff format --check`, `ruff check` | Clean (2026-12-04) |
| `pyright` strict | 0 errors (2026-12-04) |
| `pytest` | 170 passed locally, 13 skipped there (Postgres, need a database), 1 opt-in (bge-m3) |
| Browser parity | `search.js` matches Python on 30 / 30 queries |
| CI | Format, lint, pyright and tests on Ubuntu and Windows; the Postgres + pgvector job passes 17 / 17 |

- **Unit:** parsers per format, chunkers (size limits, overlap, code fences), BM25 and RRF computed by hand, metrics with hand-computed values, cost table, citation verifier.
- **Providers:** every adapter tested with `httpx.MockTransport`, including the request shape and the spend guard; no test touches the network.
- **Integration:** ingest → hybrid retrieval → generation → citations → API, with the real modules and a mock LLM.
- **Backends:** SQLite tested live; Postgres + pgvector tested in CI against a real `pgvector/pgvector:pg17` service (17 tests).

### Results

Demo corpus: 14 documents, 58 chunks, 30 hand-labeled Spanish questions; 95 % bootstrap CI; 2026-12-04 ([JSON](benchmarks/results/)).

| Config | Retrieval | recall@5 | MRR@10 | p50 | source |
|---|---|---|---|---|---|
| C1 | vector, multilingual MiniLM | 0.983 [0.95–1.00] | 0.950 [0.90–1.00] | 15 ms | `local:st:paraphrase-multilingual-MiniLM-L12-v2` |
| C1f | vector, `fake` embedder | 0.917 [0.82–1.00] | 0.723 [0.60–0.84] | 1 ms | `local:fake:256` |
| C2 | BM25 (FTS5) | 0.983 [0.95–1.00] | 0.950 [0.90–1.00] | 0.5 ms | `local:ragmark` |
| C3 | hybrid RRF, MiniLM | 0.983 [0.95–1.00] | 0.950 [0.90–1.00] | 16 ms | `local:st:paraphrase-multilingual-MiniLM-L12-v2` |
| C3f | hybrid RRF, `fake` (browser index) | 0.950 [0.87–1.00] | 0.874 [0.78–0.96] | 2 ms | `local:fake:256` |
| C0 | closed book (control) | pending | | | Ollama on CPU, hours |
| C4 | + contextual retrieval | pending | | | Ollama on CPU, hours |
| C5 | + local reranker | pending | | | model download not approved |
| C6 | full context | pending | | | needs a generator |
| V1, V2 | Vertex AI RAG Engine and control | pending | | | needs spend |

p50 was measured on an idle machine. Answers in `demo/export/`: 3 from `ollama:deepseek-r1:8b`, 27 `synthetic` (extractive baseline, no LLM). Claude and Gemini columns stay "pending a real run".

**Reading the table honestly:** this corpus is small and written by the same author as the questions, so lexical and semantic search both hit the ceiling. It proves the pipeline works; it does not say which method wins. The hypotheses need MIRACL-es, SQAC and SQuAD 2.0 ([benchmarks/README.md](benchmarks/README.md)).

Reproduce: `uv run ragmark bench configs/bench/demo-es.yaml`.

## 10. Try it

**Fastest way to see it:** `make demo` (Docker + Ollama), see [docs/LOCAL-DEMO.md](docs/LOCAL-DEMO.md).

**Requirements:** Python 3.12 and [uv](https://docs.astral.sh/uv/). Optional: [Ollama](https://ollama.com) for local answers, Docker for Postgres, Node for the parity check.

```powershell
git clone https://github.com/danielyatacoblas/ragmark
cd ragmark
uv sync
uv run ragmark ingest corpora/ragmark-demo-es/docs --db demo.db
uv run ragmark query "¿Qué valor suele tener el parámetro k1 en BM25?" --db demo.db --answer
# answer (synthetic): El parámetro k1 controla esa saturación; un valor típico es 1,2. [1]
#   [1] bm25.md (ok)
```

With semantic local embeddings and a local model (no cost):

```powershell
uv sync --extra local
ollama pull deepseek-r1:8b
uv run ragmark ingest corpora/ragmark-demo-es/docs --db demo.db --embedder st:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
uv run ragmark query "¿Qué valor se usa normalmente para la constante k de RRF?" --db demo.db --llm ollama:deepseek-r1:8b
```

```text
1. [0.0325] rrf.md § Reciprocal Rank Fusion > La fórmula
   bm25 #1 6.756 · vector #2 0.529 · rrf 0.0325
   La fórmula Cada documento recibe la suma de 1 / (k + posición) ...

answer (ollama:deepseek-r1:8b):
60 [1].
  [1] rrf.md (ok)
```

| Command | What it does |
|---|---|
| `ragmark ingest <paths> --db x.db [--embedder] [--strategy] [--contextual-llm]` | Parse, chunk, embed and index |
| `ragmark query "<question>" [--method vector\|bm25\|hybrid\|full] [--rerank] [--answer \| --llm]` | Search, optionally answer with citations |
| `ragmark eval <queries.json> --db x.db --method hybrid` | Retrieval metrics with 95 % CI |
| `ragmark bench configs/bench/demo-es.yaml` | Run the benchmark, write `benchmarks/results/*.json` |
| `ragmark demo export [--llm ollama:<model>] [--llm-limit 5]` | Write `demo/export/` |
| `ragmark serve` | API on `127.0.0.1:8000` (`/health`, `/ingest`, `/query`, `/eval/run`) |

### Providers

| Provider | Used for | Status | Enable with |
|---|---|---|---|
| Ollama (`deepseek-r1:8b` or any model) | Answers, context, judge | Tested live, local | `--llm ollama:<model>`, `OLLAMA_HOST` |
| sentence-transformers | Embeddings, local reranker | Embeddings live; reranker with mocks | `uv sync --extra local` |
| Claude (Anthropic API) | Answers, context with prompt caching, judge | Tested with mocks | `ANTHROPIC_API_KEY` + `RAGMARK_ALLOW_SPEND=1` |
| Gemini (Vertex AI) | Answers | Tested with mocks | `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` + `RAGMARK_ALLOW_SPEND=1` |
| DeepSeek (Vertex AI MaaS) | Answers | Tested with mocks; endpoint unverified | Same as Gemini; DeepSeek's hosted API is deliberately not implemented |
| Voyage | Reranker `rerank-2.5` | Tested with mocks | `VOYAGE_API_KEY` + `RAGMARK_ALLOW_SPEND=1` |
| Vertex AI RAG Engine | Managed baseline (V1) | Tested with mocks | `RAGMARK_ALLOW_SPEND=1` and a GCP project |

| Backend | Status |
|---|---|
| SQLite + FTS5 + sqlite-vec 0.1.9 | Tested live (default) |
| Postgres + pgvector | Tested in CI against `pgvector/pgvector:pg17` (17 tests); not run on a local machine yet |

## 11. Roadmap

**v0.2 (next)**
- [ ] Run C0, C4 and C5 locally and publish them
- [ ] Download MIRACL-es, SQAC and SQuAD 2.0; publish the Spanish and English tables
- [ ] Validate the LLM judge against 50 hand-labeled items (Cohen's kappa)
- [ ] Run the Postgres + pgvector backend on a local machine and in the benchmark

**v0.3**
- [ ] Approved-spend run against Vertex AI RAG Engine (V1, V2), Claude and Gemini
- [ ] Results page with a verdict per hypothesis
- [ ] HotpotQA for multi-hop questions

**Known limitations:** the demo corpus saturates every method; the browser index uses a non-semantic hashing embedder; `deepseek-r1:8b` on CPU answers at about 3 tokens/s and sometimes replies in English; the lexical citation verifier marks correct paraphrases as weak; no OCR for scanned PDFs.

### Branching strategy (Gitflow)

| Branch | Purpose | Merges into |
|---|---|---|
| `main` | Released code; every release is tagged. | - |
| `staging` | Release candidate, checked against the full test suite and the demo. | `main` |
| `develop` | Integration of finished work for the next release. | `staging` |
| `feature/*` | One feature, e.g. `feature/hybrid-retrieval`. | `develop` |
| `test/*`, `chore/*`, `docs/*` | Tests, tooling and CI, documentation. | `develop` |
| `hotfix/*` | Urgent fix to released code; starts from `main`. | `main`, then `staging` and `develop` |

**Flow:** `feature/*` → `develop` → `staging` → `main` → version tag on `main`, each step merged with a merge commit and checked by CI. A `hotfix/*` starts from `main` and is merged back into `staging` and `develop`.

Real history up to v0.1.1:

```mermaid
gitGraph
   commit id: "Scaffold, Apache-2.0"
   branch staging
   checkout main
   branch develop
   branch feature/ingestion
   commit id: "Parsers md, html, pdf, docx"
   checkout develop
   merge feature/ingestion
   branch feature/chunking
   commit id: "Fixed, recursive, heading"
   checkout develop
   merge feature/chunking
   branch feature/sqlite-store
   commit id: "SQLite + FTS5 + sqlite-vec"
   checkout develop
   merge feature/sqlite-store
   branch feature/cli
   commit id: "ingest and query"
   checkout develop
   merge feature/cli
   branch feature/hybrid-retrieval
   commit id: "BM25, RRF, full context"
   checkout develop
   merge feature/hybrid-retrieval
   branch feature/rerank-contextual
   commit id: "Reranker, contextual retrieval"
   checkout develop
   merge feature/rerank-contextual
   branch feature/llm-providers
   commit id: "Providers and spend guard"
   checkout develop
   merge feature/llm-providers
   branch feature/grounded-answers
   commit id: "Cited answers, verifier"
   checkout develop
   merge feature/grounded-answers
   branch feature/eval-harness
   commit id: "Metrics, judge, datasets"
   checkout develop
   merge feature/eval-harness
   branch feature/benchmark
   commit id: "YAML bench runner"
   checkout develop
   merge feature/benchmark
   branch feature/pgvector
   commit id: "Postgres + pgvector"
   checkout develop
   merge feature/pgvector
   branch feature/api
   commit id: "FastAPI service"
   checkout develop
   merge feature/api
   branch feature/demo-export
   commit id: "Corpus, demo export"
   checkout develop
   merge feature/demo-export
   branch test/integration
   commit id: "End-to-end test"
   checkout develop
   merge test/integration
   branch chore/ci
   commit id: "GitHub Actions"
   checkout develop
   merge chore/ci
   branch chore/infra
   commit id: "Docker, compose, Cloud Run"
   checkout develop
   merge chore/infra
   branch docs/architecture
   commit id: "Architecture, ADRs"
   checkout develop
   merge docs/architecture
   branch docs/contributing
   commit id: "CONTRIBUTING, SECURITY"
   checkout develop
   merge docs/contributing
   branch docs/readme
   commit id: "README, media"
   checkout develop
   merge docs/readme
   branch chore/release-0.1.0
   commit id: "Changelog 0.1.0"
   checkout develop
   merge chore/release-0.1.0
   checkout staging
   merge develop
   checkout main
   merge staging
   branch hotfix/ci-triggers
   commit id: "CI on develop and staging"
   checkout main
   merge hotfix/ci-triggers
   checkout staging
   merge hotfix/ci-triggers
   checkout develop
   merge hotfix/ci-triggers
   checkout hotfix/ci-triggers
   commit id: "Pin setup-uv v10.4.2"
   checkout main
   merge hotfix/ci-triggers
   checkout staging
   merge hotfix/ci-triggers
   checkout develop
   merge hotfix/ci-triggers
   branch docs/backend-status
   commit id: "pgvector status, final graph"
   checkout develop
   merge docs/backend-status
   checkout staging
   merge develop
   checkout main
   merge staging tag: "v0.1.0"
   checkout develop
   branch feature/local-demo
   commit id: "One-command local demo"
   checkout develop
   merge feature/local-demo
   branch chore/media-polish
   commit id: "English demo media"
   checkout develop
   merge chore/media-polish
   branch chore/release-0.1.1
   commit id: "Changelog 0.1.1"
   checkout develop
   merge chore/release-0.1.1
   checkout staging
   merge develop
   checkout main
   merge staging tag: "v0.1.1"
```

### How to contribute

Read [CONTRIBUTING.md](CONTRIBUTING.md). In short:

1. Open an issue (bug or feature template) before a large pull request.
2. Branch from `develop`, use Conventional Commits, open the pull request against `develop`.
3. Run `uv run ruff check .`, `uv run pyright` and `uv run pytest` before pushing; CI runs them too.
4. Never let a test call a paid API or the network; new paid adapters must call `require_spend` first.

**Suggested good first issues:**
- Add an English demo corpus with its labeled questions.
- A semantic in-browser embedder (ONNX) for the static demo.
- A `--version` flag and `ragmark doctor` to check local models and Ollama.
- More citation-verifier cases for paraphrased answers.

## 12. License, credits & author

- **License:** Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Demo corpus under CC BY 4.0 ([corpora/ragmark-demo-es/LICENSE.md](corpora/ragmark-demo-es/LICENSE.md)).
- **Libraries:** FastAPI, sqlite-vec, pypdf, python-docx, Beautiful Soup, sentence-transformers, psycopg, httpx and others in `uv.lock`.
- **Models:** `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers) and `deepseek-r1:8b` through Ollama, used locally; not redistributed.
- **Datasets:** MIRACL, SQAC and SQuAD 2.0 are downloaded by `scripts/download_datasets.py` under their own licenses and never redistributed.
- **Author:** danielyatacoblas · [GitHub @danielyatacoblas](https://github.com/danielyatacoblas) · portfolio: link coming with the platform.

---

## Resumen en español

**ragmark** es un RAG pequeño y medible. Indexa Markdown, HTML, PDF y DOCX en un solo archivo SQLite con búsqueda léxica (BM25) y vectorial, fusiona ambos rankings con Reciprocal Rank Fusion y responde con citas que un verificador revisa. Su objetivo es decir con números si una base chica necesita un servicio RAG gestionado.

- **Problema:** los servicios gestionados cobran los recursos de fondo aunque nadie consulte, y las comparaciones públicas suelen ser opiniones.
- **Para quién:** equipos con bases de 1.000 a 100.000 fragmentos, quien evalúa RAG y quiere cifras reproducibles, y quien decide entre construir o comprar.
- **Calidad:** 170 pruebas automáticas con mocks, pyright strict, CI en Ubuntu y Windows, y búsqueda en el navegador idéntica a Python en 30 de 30 consultas.
- **Resultados:** en el corpus de demo (30 preguntas en español), el híbrido llega a recall@5 = 0,983. El corpus es chico y todos los métodos tocan el techo; las configuraciones que requieren gasto o modelos no aprobados quedan "pendientes".
- **Costo:** la demo corre a $0 con Ollama y embeddings locales. Los proveedores pagos solo corren con `RAGMARK_ALLOW_SPEND=1`.
- **Probarlo:** `uv sync` y `uv run ragmark ingest corpora/ragmark-demo-es/docs --db demo.db`; luego `uv run ragmark query "..." --db demo.db --answer`.
