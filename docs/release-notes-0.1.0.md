# ragmark 0.1.0: hybrid RAG you can measure

First public release. Everything runs locally at $0; paid providers are implemented and tested with mocks, and refuse to run unless `RAGMARK_ALLOW_SPEND=1`.

## Highlights

- **Ingest** Markdown, HTML, PDF (text layer) and DOCX; chunk with `fixed`, `recursive` or `heading` strategies.
- **Hybrid search** in one SQLite file: FTS5 BM25 + sqlite-vec vectors, fused with Reciprocal Rank Fusion (k = 60). Postgres + pgvector backend included.
- **Cited answers** with a citation verifier; local models through Ollama (`deepseek-r1:8b` tested), adapters for Claude, Gemini and DeepSeek on Vertex.
- **Evaluation harness**: recall@k, MRR, nDCG, bootstrap confidence intervals, Cohen's kappa, LLM judge, loaders for MIRACL, SQAC and SQuAD 2.0.
- **Benchmark runner** from YAML: configurations that need spend, a missing model or data are written as `pending` with the reason, never estimated.
- **FastAPI service, CLI, Docker Compose** (pgvector, optional Ollama) and a Cloud Run template (not applied).
- **`ragmark demo export`**: a static JSON index and `search.js` that rank in the browser exactly like Python (30 / 30 queries).

## Results on the demo corpus

14 documents, 58 chunks, 30 labeled Spanish questions: hybrid RRF with local multilingual MiniLM reaches recall@5 = 0.983 [0.95–1.00], MRR@10 = 0.950. The corpus is small and saturates every method; the real benchmark needs MIRACL-es, SQAC and SQuAD 2.0 (v0.2).

## Assets

- `demo.mp4`: 72 s walkthrough (ingest, hybrid search with scores, answer with citations, benchmark, in-browser search).

## Known limitations

Postgres + pgvector verified in CI (17 tests) but not yet on a local machine; the demo corpus saturates every method; the browser demo embedder is not semantic; no OCR for scanned PDFs.
