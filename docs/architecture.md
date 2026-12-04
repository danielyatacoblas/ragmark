# ragmark architecture

ragmark is a small, measurable RAG library. It has two paths: indexing documents and
answering questions. A third loop, evaluation, measures both with the same contracts.

Decisions recorded as ADRs (index in [adr/README.md](adr/README.md)):

- [ADR 0001: hybrid retrieval with RRF](adr/0001-hybrid-rrf.md)
- [ADR 0002: SQLite + sqlite-vec by default](adr/0002-sqlite-vec-default.md)
- [ADR 0003: spend guard and honest `source`](adr/0003-spend-guard-and-honest-sources.md)

## Flow

```mermaid
flowchart TD
    subgraph Indexing
        F[Files .md .html .pdf .docx] --> I[ingest: Document]
        I --> C[chunk: fixed / recursive / heading]
        C --> X{contextual?}
        X -- yes --> CTX[context: Contextualizer with LLM]
        X -- no --> E
        CTX --> E[embed: fake / sentence-transformers]
        E --> S[(store: SQLite FTS5 + sqlite-vec<br/>or Postgres + pgvector)]
    end

    subgraph Query
        Q[Question] --> R{retrieve}
        R --> RV[vector]
        R --> RB[BM25]
        R --> RH[hybrid: BM25 top-20 + vector top-20 → RRF k=60]
        R --> RF[full: whole corpus if it fits in 90K tokens]
        RF -. does not fit .-> RH
        S --> RV & RB & RH & RF
        RV & RB & RH & RF --> RR[optional rerank: local / Voyage]
        RR --> G[generate: numbered context and citations n]
        G --> V[verify_citations: lexical support without LLM]
        V --> A[Answer + citations + trace]
    end

    subgraph Evaluation
        Y[configs/bench/*.yaml] --> B[bench.runner]
        B --> H[eval.harness]
        H -- "Retriever → RetrievalResult" --> R
        H --> M[metrics: recall, hit, MRR, nDCG + bootstrap CI]
        H --> J[LLM judge: faithfulness, relevance, correctness, citations]
        M & J --> O[benchmarks/results/*.json]
        B -. no spend, no Ollama, no model .-> P[status: pending + reason]
        VX[bench.vertex_rag: Vertex AI RAG Engine] -- RetrievalResult --> H
    end
```

`pipeline.py` ties indexing together (files → documents → chunks → embeddings → store).
`cli.py` and `api/` expose both paths.

## Core contracts

| Contract | Path | Purpose |
|---|---|---|
| `Document`, `Chunk`, `SearchHit` | `src/ragmark/models.py` | Data shared by ingestion, store, retrieval and eval |
| `Store` | `src/ragmark/store/base.py` | Storage backend |
| `Embedder` | `src/ragmark/embed/base.py` | Embeddings with a `spec` stored in the index |
| `Retriever`, `RetrievalResult` | `src/ragmark/retrieve/base.py` | The only thing the harness and the runner see |
| `Reranker` | `src/ragmark/rerank/base.py` | Reorders hits with its own `source` |
| `LLM`, `LLMResponse` | `src/ragmark/llm/base.py` | Single-turn completion with tokens, cost and `source` |
| `Trace`, `Step` | `src/ragmark/trace.py` | Trace format shared with the demo |

## Modules

### ingest

- Path: `src/ragmark/ingest/`
- Responsibility: convert Markdown, HTML, PDF and DOCX into a `Document` with
  Markdown-like text. `loader.py` dispatches by extension.
- Decisions:
  - One output format. Chunkers do not know which file the text came from.
  - PDF reads only the text layer. No OCR: a scanned PDF yields empty text. This avoids
    a heavy dependency and an unreliable result.
  - HTML drops `script`, `style`, `nav`, `form` and similar tags before extracting text.

### chunk

- Path: `src/ragmark/chunk/`
- Responsibility: split documents into chunks. Strategies `fixed`, `recursive` and
  `heading`. Default `heading`, 1200 characters, 100 of overlap.
- Decisions:
  - **Sizes in characters, not tokens.** It is deterministic and does not depend on a
    tokenizer. Rule of thumb: 1 token ≈ 4 characters in English or Spanish.
  - `heading` stores the heading path in metadata. Generation shows it in the label of
    each cited passage.
  - `fixed` cuts at the last space in the second half of the window so it does not split words.

### context

- Path: `src/ragmark/context/contextualizer.py`
- Responsibility: contextual retrieval. An LLM writes a short context per chunk, which is
  prepended to the text before indexing.
- Decisions:
  - The whole document goes in `cache_prefix`. With prompt caching (Claude) it is paid
    in full once per document.
  - On-disk cache per document and chunk. Repeating the run costs nothing.

### embed

- Path: `src/ragmark/embed/`
- Responsibility: embeddings behind an interface. Specs: `fake[:dim]`, `bge-m3`,
  `st:<model id>`.
- Decisions:
  - **`fake` embedder with 32-bit FNV-1a.** Hashing of words and features into
    `dim` positions. It is deterministic, offline and free: tests and CI use it. FNV-1a is
    trivial to port to JavaScript, so the demo computes the query embedding in the
    browser with the same numbers as Python. It is not semantic, and the demo manifest
    says so.
  - sentence-transformers models live in the `local` extra because they bring torch and
    download weights on first use.
  - The embedder `spec` is stored in the index. Mixing embedders raises `EmbedderMismatchError`.

### store

- Path: `src/ragmark/store/`
- Responsibility: store documents, chunks, the lexical index and the vector index.
- Decisions:
  - **SQLite by default**: one file with FTS5 (`bm25()`) and sqlite-vec (`vec0`, cosine).
    See ADR 0002.
  - **Postgres + pgvector** (`pg` extra): cosine HNSW for vectors. Lexical search
    uses `ts_rank_cd` over `tsvector`. **It is not BM25.** Hits carry
    `method="pg_ts_rank_cd"` and the result reports it as `lexical_impl`, so a
    benchmark does not compare two different lexical formulas without knowing it.
  - SQLite returns BM25 with an inverted sign; the store exposes `score = -bm25` (higher is better).

### retrieve

- Path: `src/ragmark/retrieve/`
- Responsibility: `vector`, `bm25`, `hybrid` and `full`, built by `build_retriever`.
- Decisions:
  - **Hybrid with RRF, k=60, over the top-20 of each list.** See ADR 0001.
  - RRF ties: the best individual rank wins, then the chunk id. Deterministic results.
  - **Full context with a 90K-token threshold** (estimated at 4 characters per token).
    If the corpus fits, it is passed whole. If not, it falls back to hybrid (`build_retriever`)
    or raises `ContextTooLargeError` with no fallback. This way C6 measures "is RAG needed?"
    without breaking on large corpora.
  - `bm25.py` is an in-process Okapi BM25 (k1=1.2, b=0.75) that serializes to JSON.
    It serves backends without real BM25 and the browser demo.
  - **A single contract, `RetrievalResult`.** Every retriever returns it, and so does
    the Vertex AI RAG Engine adapter. The harness and the runner do not distinguish a
    local retriever from a managed one: the comparison is fair by construction.

### rerank

- Path: `src/ragmark/rerank/`
- Responsibility: reorder the fused list. `local[:model]` (cross-encoder, `local`
  extra) or `voyage[:model]` (`rerank-2.5`, paid).
- Decisions:
  - The reranker runs after RRF, inside `HybridRetriever`. The result `source`
    combines both (for example `local:fake:256+live:voyage:rerank-2.5`).

### llm

- Path: `src/ragmark/llm/`
- Responsibility: adapters `mock`, `ollama:<model>`, `anthropic:<model>`,
  `gemini-vertex:<model>`, `deepseek-vertex:<model>`. `make_llm` builds them by spec.
- Decisions:
  - **Spend guard.** Every paid adapter calls `require_spend` before the network.
    See ADR 0003.
  - Injectable `httpx` client in every adapter: tests use `httpx.MockTransport`.
  - Ollama adds a reasoning budget for thinking models (`deepseek-r1`,
    `qwen3`) and uses a 900 s timeout, because on CPU they run at a few tokens per second.
    The reasoning goes to `raw["thinking"]`, not to the answer.
  - The hosted DeepSeek API is deliberately not implemented. DeepSeek runs on
    Vertex (MaaS) or locally with Ollama.
  - Vertex uses Application Default Credentials (`google-auth`, `gcp` extra).

### generate

- Path: `src/ragmark/generate/answer.py`
- Responsibility: answers with citations. The prompt numbers the passages `[1]..[n]` and asks for citations.
- Decisions:
  - `verify_citations` checks, without an LLM, that each cited sentence shares enough
    content words with its passage (threshold 0.5). It is cheap and always runs. The
    LLM judge in `eval` is the strict check.
  - `extractive_answer` is an LLM-free baseline, with `source="synthetic"`.

### eval

- Path: `src/ragmark/eval/`
- Responsibility: retrieval metrics, LLM judge and dataset loaders.
- Decisions:
  - Binary relevance at document level. Several chunks of the same document count
    once, at their best rank.
  - 95 % bootstrap confidence intervals. Cohen's kappa ready to validate the judge.
  - If the judge returns something that cannot be parsed, the score is `None` with the
    reason. It is never turned into a number.
  - The loaders (MIRACL, SQAC, SQuAD 2.0) download nothing.

### bench

- Path: `src/ragmark/bench/`
- Responsibility: a YAML config goes in, a reproducible JSON comes out
  (`benchmarks/results/<name>-<YYYYMMDD>.json`). Configs C0–C6, V1–V2.
- Decisions:
  - **`pending` instead of made-up numbers.** A config that needs spending, Ollama,
    a local model or data not yet downloaded does not run and is not estimated: it is
    stored as `"status": "pending"` with the reason. If it fails, `"status": "error"`
    with the exception.
  - The JSON records commit, versions, embedder, chunker, seed, date, whether spending
    was allowed and the price table used.
  - `cost_model.py` computes USD per 1,000 queries from recorded tokens. Local runs cost 0.
  - `vertex_rag.py` adapts Vertex AI RAG Engine to the `Retriever` contract. It is paid and
    its endpoints are not verified against a real project.

### api

- Path: `src/ragmark/api/`
- Responsibility: FastAPI with `/health`, `/ingest`, `/query` and `/eval/run`.
  Configuration through environment variables (`settings.py`).
- Decisions:
  - `/ingest` is off if there is no `RAGMARK_INGEST_ROOT`. `/eval/run` only reads
    `configs/bench`. Both use `resolve_inside` and reject path traversal with `403`.
  - No authentication: meant for local use. See `SECURITY.md`.
  - `SpendNotAllowedError` maps to `403`; an embedder different from the index's, to `409`.

### demo

- Path: `src/ragmark/demo/export.py`
- Responsibility: `ragmark demo export` writes `demo/export/`: corpus, JSON indexes,
  questions with per-method scores, traces, `bench.json`, `manifest.json` and `search.js`.
- Decisions:
  - `search.js` is a dependency-free ES module that runs BM25 + vector + RRF in the
    browser with no server. `scripts/check_search_js.mjs` checks that it reproduces the
    Python numbers.
  - It uses the `fake` embedder so the query can be embedded in the browser.

## Cross-cutting

- `cost.py`: prices in USD per million tokens, with source URL and consultation date.
  They are estimates for reports, not billing.
- `trace.py`: every trace and step carries an honest `source`.
- `cli.py`: `ingest`, `query`, `eval`, `bench`, `demo export`, `serve`.
