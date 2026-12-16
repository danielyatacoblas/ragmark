"""Command line: ``ragmark ingest | query | eval | bench | demo export | serve``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from ragmark.chunk import ChunkConfig, build_chunker, load_chunk_config
from ragmark.chunk.config import STRATEGIES
from ragmark.embed import make_embedder
from ragmark.llm.base import SpendNotAllowedError
from ragmark.pipeline import ingest
from ragmark.retrieve import RETRIEVERS, build_retriever
from ragmark.store import EmbedderMismatchError, SQLiteVecStore

DEFAULT_DB = "ragmark.db"


def _open_store(args: argparse.Namespace, spec: str | None = None, dim: int | None = None) -> Any:
    """SQLite by default; Postgres + pgvector with ``--pg-dsn`` or ``RAGMARK_PG_DSN``."""
    dsn = getattr(args, "pg_dsn", None) or os.environ.get("RAGMARK_PG_DSN")
    if dsn:
        from ragmark.store.pgvector import PgVectorStore

        return PgVectorStore(dsn, spec, dim)
    return SQLiteVecStore(args.db, spec, dim)


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def _cmd_ingest(args: argparse.Namespace) -> int:
    config = load_chunk_config(args.config) if args.config else ChunkConfig()
    if args.strategy:
        config = replace(config, strategy=args.strategy)
    if args.size:
        config = replace(config, size=args.size)
    if args.overlap is not None:
        config = replace(config, overlap=args.overlap)
    chunker = build_chunker(config)
    embedder = make_embedder(args.embedder)
    contextualizer = None
    if args.contextual_llm:
        from ragmark.context import Contextualizer
        from ragmark.llm.registry import make_llm

        cache = Path(args.db).with_suffix(".context-cache.json")
        contextualizer = Contextualizer(make_llm(args.contextual_llm), cache_path=cache)
    where = "postgres" if (args.pg_dsn or os.environ.get("RAGMARK_PG_DSN")) else args.db
    with _open_store(args, embedder.spec, embedder.dim) as store:
        stats = ingest(args.paths, store, embedder, chunker, contextualizer)
        store.set_meta(
            "chunker",
            json.dumps(
                {"strategy": config.strategy, "size": config.size, "overlap": config.overlap}
            ),
        )
        total_docs, total_chunks = store.count_documents(), store.count_chunks()
    print(
        f"ingested {stats.documents} documents, {stats.chunks} chunks into {where} "
        f"(index now: {total_docs} documents, {total_chunks} chunks; "
        f"embedder {embedder.spec}; chunker {config.strategy} size={config.size} "
        f"overlap={config.overlap})"
    )
    if contextualizer is not None:
        s = contextualizer.stats
        print(
            f"contextual retrieval: {s.calls} LLM calls, {s.cache_hits} disk cache hits, "
            f"{s.tokens_in} in / {s.tokens_out} out tokens, "
            f"{s.cache_read_tokens} prompt-cache read tokens, "
            f"cost ~${s.cost_usd_estimated:.4f} (estimated)"
        )
    for skipped in stats.skipped:
        print(f"skipped (no text): {skipped}", file=sys.stderr)
    return 0


def _snippet(text: str, width: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _score_detail(scores: dict[str, float]) -> str:
    """``bm25 #1 6.210 · vector #3 0.512 · rrf 0.0323`` for hybrid hits."""
    parts: list[str] = []
    for method in ("bm25", "vector", "rerank"):
        if method in scores:
            rank = scores.get(f"{method}_rank")
            prefix = f"#{int(rank)} " if rank is not None else ""
            parts.append(f"{method} {prefix}{scores[method]:.3f}")
    if "rrf" in scores:
        parts.append(f"rrf {scores['rrf']:.4f}")
    return " · ".join(parts) if len(parts) > 1 else ""


def _cmd_query(args: argparse.Namespace) -> int:
    if not (args.pg_dsn or os.environ.get("RAGMARK_PG_DSN")) and not Path(args.db).exists():
        print(f"index not found: {args.db} (run `ragmark ingest` first)", file=sys.stderr)
        return 2
    from ragmark.generate import extractive_answer, generate_answer
    from ragmark.rerank import make_reranker

    with _open_store(args) as store:
        embedder = make_embedder(store.embedder_spec)
        reranker = make_reranker(args.rerank) if args.rerank else None
        retriever = build_retriever(args.method, store, embedder, reranker=reranker)
        result = retriever.retrieve(args.text, k=args.k)
    answer = None
    if args.llm:
        from ragmark.llm.registry import make_llm

        answer = generate_answer(args.text, result, make_llm(args.llm))
    elif args.answer:
        answer = extractive_answer(args.text, result)
    if args.json:
        payload: dict[str, Any] = {
            "query": args.text,
            "method": result.method,
            "source": result.source,
            "latency_ms": result.latency_ms,
            "hits": [
                {
                    "rank": i,
                    "score": round(h.score, 6),
                    "scores": {key: round(v, 6) for key, v in h.scores.items()},
                    "method": h.method,
                    "source": h.source,
                    "chunk_id": h.chunk.id,
                    "headings": h.chunk.metadata.get("headings", []),
                    "text": h.chunk.text,
                }
                for i, h in enumerate(result.hits, start=1)
            ],
        }
        if answer is not None:
            payload["answer"] = {
                "text": answer.text,
                "source": answer.source,
                "citations": [
                    {
                        "marker": c.marker,
                        "chunk_id": c.chunk_id,
                        "source": c.source,
                        "supported": c.supported,
                    }
                    for c in answer.citations
                ],
                "cost_usd_estimated": answer.cost_usd_estimated,
            }
        _print_json(payload)
        return 0
    if not result.hits:
        print("no results")
    for i, h in enumerate(result.hits, start=1):
        headings = " > ".join(h.chunk.metadata.get("headings", []))
        where = f"{Path(h.source).name}" + (f" § {headings}" if headings else "")
        print(f"{i}. [{h.score:.4f}] {where}")
        if detail := _score_detail(h.scores):
            print(f"   {detail}")
        print(f"   {_snippet(h.chunk.text)}")
    if answer is not None:
        print(f"\nanswer ({answer.source}):\n{answer.text}")
        for c in answer.citations:
            mark = {True: "ok", False: "weak", None: "?"}[c.supported]
            print(f"  [{c.marker}] {Path(c.source).name} ({mark})")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from ragmark.eval.datasets import load_queries_json
    from ragmark.eval.harness import evaluate_retrieval

    items = load_queries_json(args.queries)
    with _open_store(args) as store:
        embedder = make_embedder(store.embedder_spec)
        retriever = build_retriever(args.method, store, embedder)
        report = evaluate_retrieval(retriever, items, doc_key=lambda h: Path(h.source).name)
    if not args.rows:
        report.pop("rows", None)
    _print_json(report)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from ragmark.bench.runner import run_bench

    result = run_bench(args.config, out_dir=args.out)
    if args.json:
        _print_json(result)
        return 0
    for run in result.get("runs", []):
        cid, status = str(run.get("config")), str(run.get("status"))
        if status != "done":
            print(f"{cid:4} {status:8} {run.get('reason', '')}")
            continue
        agg = run.get("retrieval", {}).get("aggregates", {})

        def cell(name: str, agg: dict[str, Any] = agg) -> str:
            m: dict[str, Any] = agg.get(name) or {}
            if m.get("mean") is None:
                return "-"
            return f"{m['mean']:.3f} [{m['ci_low']:.2f}-{m['ci_high']:.2f}]"

        latency: dict[str, Any] = agg.get("latency_ms") or {}
        p50 = latency.get("p50")
        print(
            f"{cid:4} done     recall@5={cell('recall@5')} mrr@10={cell('mrr@10')} "
            f"p50={p50:.1f}ms  {run.get('label', '')}"
            if p50 is not None
            else f"{cid:4} done     recall@5={cell('recall@5')} mrr@10={cell('mrr@10')}"
        )
    return 0


def _cmd_demo_export(args: argparse.Namespace) -> int:
    from ragmark.demo.export import DEFAULT_OUT, export_demo

    llm = None
    if args.llm:
        from ragmark.llm.registry import make_llm, ollama_available

        if args.llm.startswith("ollama:") and not ollama_available():
            print(
                "Ollama is not reachable; use the extractive baseline (omit --llm).",
                file=sys.stderr,
            )
            return 2
        llm = make_llm(args.llm)
    out = Path(args.out) if args.out else DEFAULT_OUT
    manifest = export_demo(
        out=out,
        embedder_spec=args.embedder,
        llm=llm,
        llm_limit=args.llm_limit,
        progress=lambda line: print(line, file=sys.stderr, flush=True),
    )
    print(
        f"demo exported to {out}: {manifest['corpus']['documents']} documents, "
        f"{manifest['corpus']['chunks']} chunks, {len(manifest['items']) - 2} traces, "
        f"embedder {manifest['embedder']['spec']}, answers {manifest['answers']['by_source']}"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("ragmark.api.app:create_app", factory=True, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragmark", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="parse, chunk, embed and index files or folders")
    p.add_argument("paths", nargs="+", help="files or folders (.md .html .pdf .docx)")
    p.add_argument("--db", default=DEFAULT_DB, help=f"SQLite index file (default {DEFAULT_DB})")
    p.add_argument("--pg-dsn", help="use Postgres + pgvector instead (or set RAGMARK_PG_DSN)")
    p.add_argument("--embedder", default="fake", help="fake[:dim] | bge-m3 | st:<model id>")
    p.add_argument("--config", help="YAML with a 'chunker:' section")
    p.add_argument("--strategy", choices=STRATEGIES, help="override chunking strategy")
    p.add_argument("--size", type=int, help="override chunk size (characters)")
    p.add_argument("--overlap", type=int, help="override overlap (characters)")
    p.add_argument("--contextual-llm", help="contextual retrieval with this LLM, e.g. ollama:qwen3")
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("query", help="search the index, optionally answer with citations")
    p.add_argument("text", help="question or keywords")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--pg-dsn", help="use Postgres + pgvector instead (or set RAGMARK_PG_DSN)")
    p.add_argument("-k", type=int, default=5, help="number of results (default 5)")
    p.add_argument("--method", choices=RETRIEVERS, default="hybrid")
    p.add_argument("--rerank", help="none | local[:model] | voyage[:model] (hybrid only)")
    p.add_argument("--answer", action="store_true", help="extractive answer, no LLM")
    p.add_argument("--llm", help="answer with an LLM: mock | ollama:<model> | anthropic:<model>")
    p.add_argument("--json", action="store_true", help="print JSON")
    p.set_defaults(func=_cmd_query)

    p = sub.add_parser("eval", help="retrieval metrics for labeled questions")
    p.add_argument("queries", help="queries.json with relevant_doc_ids as file names")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--pg-dsn", help="use Postgres + pgvector instead (or set RAGMARK_PG_DSN)")
    p.add_argument("--method", choices=RETRIEVERS, default="hybrid")
    p.add_argument("--rows", action="store_true", help="include per-question rows")
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("bench", help="run a benchmark config (YAML)")
    p.add_argument("config")
    p.add_argument("--out", help="results folder (default benchmarks/results)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_bench)

    p = sub.add_parser("demo", help="portfolio demo files")
    demo_sub = p.add_subparsers(dest="demo_command", required=True)
    p_exp = demo_sub.add_parser("export", help="write demo/export/ (no spend)")
    p_exp.add_argument("--out", help="output folder (default demo/export)")
    p_exp.add_argument("--embedder", default="fake")
    p_exp.add_argument("--llm", help="answers from a local model, e.g. ollama:deepseek-r1:8b")
    p_exp.add_argument(
        "--llm-limit",
        type=int,
        default=5,
        help="questions answered by --llm (default 5; the rest use the extractive baseline)",
    )
    p_exp.set_defaults(func=_cmd_demo_export)

    p = sub.add_parser("serve", help="run the FastAPI service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_cmd_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    reconfigure: Any = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):  # Windows consoles default to cp1252; results carry accents
        reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (EmbedderMismatchError, SpendNotAllowedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
