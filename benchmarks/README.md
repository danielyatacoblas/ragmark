# ragmark benchmarks

Every number published from this folder comes from a JSON file in `results/`, written by
`ragmark.bench.run_bench`. Nothing is filled in by hand: a configuration that did not run
is stored as `"status": "pending"` with the reason, and one that failed as
`"status": "error"` with the exception.

## Reproduce

```bash
uv sync --extra local                                   # bge-m3 embedder and local reranker
uv run python scripts/download_datasets.py              # dry run: URLs, licenses, sizes
uv run python scripts/download_datasets.py --yes        # downloads into data/ (not versioned)
uv run python -c "from ragmark.bench import run_bench; run_bench('configs/bench/demo-es.yaml')"
uv run python -c "from ragmark.bench import run_bench; run_bench('configs/bench/es.yaml')"
uv run python -c "from ragmark.bench import run_bench; run_bench('configs/bench/en.yaml')"
```

Each run writes `benchmarks/results/<name>-<YYYYMMDD>.json`.

| Config file | Corpus | Questions |
|---|---|---|
| `configs/bench/demo-es.yaml` | `corpora/ragmark-demo-es/docs` (gold labels are file names) | `corpora/ragmark-demo-es/queries.json` |
| `configs/bench/es.yaml` | MIRACL-es dev (passages regrouped into articles) and SQAC dev | 300 sampled per corpus, seed 0 |
| `configs/bench/en.yaml` | SQuAD 2.0 dev, answerable questions only | 300 sampled, seed 0 |

## Configurations

| Id | Retriever | Notes |
|---|---|---|
| C0 | none (closed-book) | Contamination control: the LLM answers without context |
| C1 | vector | Baseline |
| C2 | BM25 | SQLite FTS5 |
| C3 | hybrid | BM25 + vector + RRF |
| C4 | hybrid + contextual retrieval | Chunks prefixed with LLM-written context before indexing |
| C5 | hybrid + reranker | Local cross-encoder |
| C6 | full context | Whole corpus in the prompt, only if it fits the token cap |
| V1 | Vertex AI RAG Engine | Default parameters, `gemini-embedding-001` |
| V2 | vector with the V1 embedding | Separates the engine effect from the embedding effect |

## What each result file holds

- `meta`: git commit (`uncommitted` if none), Python and package versions, embedder,
  chunker, k values, repetitions, seed, date (UTC), whether spending was allowed, and
  the price table used (`ragmark.cost`, with source URLs and consultation date).
- `corpora`: documents, items, sampled item ids, and loader checks: for MIRACL, judged
  passages missing from the downloaded shards and passage ids that do not match the
  assumed `<article>#<n>` format.
- `runs`: one entry per (config, corpus) with `status`, the honest `source` of every
  output (`local:*`, `ollama:*`, `synthetic`, `live:*`), retrieval metrics
  (recall@k, hit@k, MRR, nDCG, each with a 95 % bootstrap CI), latency p50/p95, and for
  generation configs the judge scores per repetition plus USD per 1,000 queries.

Retrieval metrics are computed on documents: chunks of the same document count once,
at their best rank. Retrieval is deterministic and runs once; generation runs
`repetitions` times.

## Pending, and why

| Status reason | Affects | What unblocks it |
|---|---|---|
| `pendiente: requiere gasto` | V1, V2 everywhere; C0 and C4 in `es`/`en` (Claude Haiku 5.5) | Spend approval, then `RAGMARK_ALLOW_SPEND=1` |
| `pendiente: requiere Ollama local` | C0 and C4 in `demo-es` | A running Ollama with the configured model |
| `pendiente: requiere el extra local (sentence-transformers)` | Every config using `bge-m3` or the local reranker | `uv sync --extra local` |
| `pendiente: datos no descargados` | `es`, `en` | `scripts/download_datasets.py --yes` |

Also not done yet:

- Generation and judge on C1-C6 (only C0 generates). Add an `llm:` block to a config
  to enable it; with Claude it needs spend approval.
- V1 needs a corpus already imported in Vertex AI RAG Engine (`options.rag_corpus`)
  and a real GCP project. Delete the corpus when done: an idle RagManagedDb corpus
  keeps billing Spanner. The REST endpoints are not yet verified against a real
  project (2026-12-03).
- V2 needs a `vertex:gemini-embedding-001` embedder, which `make_embedder` does not
  provide yet: with spend allowed it will end as `status: "error"`.
- Judge validation (Cohen's kappa against 50 hand-labeled items) needs the labels;
  `ragmark.eval.metrics.cohen_kappa` is ready for it.

## Data and licenses

Datasets are never committed. `scripts/download_datasets.py` lists each source with its
license as read on the dataset card (2026-12-03). MessIRve is excluded because its
license (`cc-by-nc-4.0`) is non-commercial. MIRACL, SQAC and SQuAD are built from
Wikipedia, which is in LLM pre-training data: that is why C0 exists.

## Limitations

Subsampled questions; for MIRACL the corpus is the judged articles of the dev topics
(the distractors are other topics' relevant articles), not the full Wikipedia dump; one
generator; Vertex in one region.
