"""Benchmark runner: one YAML config in, one reproducible JSON file out.

For every corpus it builds a temporary SQLite index, then runs each config through
:func:`~ragmark.eval.harness.evaluate_retrieval` and, when a generation LLM is
configured, :func:`~ragmark.eval.harness.evaluate_generation`. Nothing is faked: a
config that cannot run here is written with ``status: "pending"`` and the reason,
and a config that fails is written with ``status: "error"``.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import platform
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from ragmark.bench.config import BenchConfig, CorpusSpec, RunConfig, load_bench_config
from ragmark.bench.cost_model import Usage, cost_per_1k
from ragmark.chunk import Chunker, build_chunker, chunk_documents
from ragmark.embed import Embedder, make_embedder
from ragmark.eval.datasets import (
    QAItem,
    load_miracl,
    load_queries_json,
    load_squad_format,
    regroup_by_article,
    sample_items,
)
from ragmark.eval.harness import DocKey, default_doc_key, evaluate_generation, evaluate_retrieval
from ragmark.eval.judge import LLMJudge
from ragmark.llm.base import LLM, spend_allowed
from ragmark.models import Document, SearchHit
from ragmark.pipeline import ingest_documents
from ragmark.retrieve.base import RetrievalResult, Retriever
from ragmark.store import SQLiteVecStore

RetrieverFactory = Callable[..., Retriever]  # (name, store, embedder, **opts)
LLMFactory = Callable[[str], LLM]
RerankerFactory = Callable[[str], Any]

PENDING_SPEND = "pendiente: requiere gasto"
PENDING_OLLAMA = "pendiente: requiere Ollama local"
PENDING_LOCAL_MODELS = "pendiente: requiere el extra local (sentence-transformers)"
PENDING_DATA = "pendiente: datos no descargados (scripts/download_datasets.py)"

FREE_LLMS = ("mock", "ollama")
LOCAL_EMBEDDERS = ("bge-m3", "st")
PACKAGES = ("ragmark", "sqlite-vec", "httpx", "pyyaml", "sentence-transformers")


class ClosedBook:
    """No retrieval: config C0, the contamination control."""

    name = "none"

    def retrieve(self, query: str, k: int = 5) -> RetrievalResult:
        return RetrievalResult(query=query, hits=[], method="none", source="local:ragmark")


@dataclasses.dataclass(slots=True)
class LoadedCorpus:
    spec: CorpusSpec
    docs: list[Document]
    items: list[QAItem]
    doc_key: DocKey
    info: dict[str, Any]


def _file_name_key(hit: SearchHit) -> str:
    return Path(hit.source).name


def _require(path: Path | None, what: str) -> Path:
    if path is None:
        raise ValueError(f"corpus needs '{what}'")
    if not path.exists():
        raise FileNotFoundError(f"{what} not found: {path} (see scripts/download_datasets.py)")
    return path


def load_corpus(spec: CorpusSpec, lang: str, seed: int) -> LoadedCorpus:
    info: dict[str, Any] = {"id": spec.id, "type": spec.type}
    doc_key: DocKey = default_doc_key
    if spec.type == "dir":
        from ragmark.ingest import iter_files, parse_file

        folder = _require(spec.path, "path")
        docs = [parse_file(p) for p in iter_files([folder])]
        items = load_queries_json(_require(spec.queries, "queries"))
        doc_key = _file_name_key
        info["doc_key"] = "file name"
    elif spec.type == "squad":
        docs, items = load_squad_format(_require(spec.path, "path"), lang, spec.dataset)
        info["dataset"] = spec.dataset
    else:
        if not spec.corpus_files:
            raise ValueError("miracl corpus needs 'corpus_files'")
        files = [_require(f, "corpus_files") for f in spec.corpus_files]
        docs, items, mstats = load_miracl(
            _require(spec.topics, "topics"),
            _require(spec.qrels, "qrels"),
            files,
            lang,
            only_judged_articles=True,
        )
        info["miracl"] = {
            "topics": mstats.topics,
            "passages": mstats.passages,
            "queries_without_positive": mstats.queries_without_positive,
            "queries_without_corpus_passage": mstats.queries_without_corpus_passage,
            "missing_relevant": len(mstats.missing_relevant),
            "missing_relevant_examples": mstats.missing_relevant[:20],
        }
        if spec.regroup:
            docs, items, rstats = regroup_by_article(docs, items)
            info["regroup"] = {
                "passages": rstats.passages,
                "articles": rstats.articles,
                "unmatched_ids": len(rstats.unmatched_ids),
                "unmatched_examples": rstats.unmatched_ids[:20],
            }
    info["items_total"] = len(items)
    if spec.sample is not None:
        items = sample_items(items, spec.sample, seed)
    info["items"] = len(items)
    info["item_ids"] = [it.id for it in items]
    info["documents"] = len(docs)
    return LoadedCorpus(spec, docs, items, doc_key, info)


def _llm_free(spec: str) -> bool:
    return spec.partition(":")[0].strip().lower() in FREE_LLMS


def _embedder_kind(spec: str) -> str:
    name = spec.partition(":")[0]
    if name == "fake":
        return "free"
    return "local" if name in LOCAL_EMBEDDERS else "paid"


def _local_models_installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def pending_reason(
    run: RunConfig,
    bench_embedder: str,
    ollama_up: Callable[[], bool],
    local_models: Callable[[], bool] = _local_models_installed,
) -> str | None:
    """Why ``run`` cannot run here, or ``None`` if it can."""
    if run.pending:
        return f"pendiente: {run.pending}"
    embedder = run.embedder or bench_embedder
    reranker = (run.reranker or "none").partition(":")[0].lower()
    paid = (
        run.requires_spend
        or any(not _llm_free(s) for s in run.llm.all())
        or reranker == "voyage"
        or (run.retriever != "none" and _embedder_kind(embedder) == "paid")
    )
    if paid and not spend_allowed():
        return PENDING_SPEND
    if any(s.lower().startswith("ollama:") for s in run.llm.all()) and not ollama_up():
        return PENDING_OLLAMA
    needs_local = reranker == "local" or (
        run.retriever not in ("none", "vertex") and _embedder_kind(embedder) == "local"
    )
    if needs_local and not local_models():
        return PENDING_LOCAL_MODELS
    return None


class _Indexes:
    """Temporary SQLite indexes, one per (corpus, embedder, contextual LLM)."""

    def __init__(self, folder: Path, chunker: Chunker) -> None:
        self.folder = folder
        self.chunker = chunker
        self.cache: dict[tuple[str, str, str], tuple[SQLiteVecStore, Embedder, dict[str, Any]]] = {}

    def get(
        self, corpus: LoadedCorpus, embedder_spec: str, contextual_llm: LLM | None
    ) -> tuple[SQLiteVecStore, Embedder, dict[str, Any]]:
        ctx_key = f"{contextual_llm.provider}:{contextual_llm.model}" if contextual_llm else ""
        key = (corpus.spec.id, embedder_spec, ctx_key)
        if key in self.cache:
            return self.cache[key]
        embedder = make_embedder(embedder_spec)
        store = SQLiteVecStore(
            self.folder / f"index-{len(self.cache)}.db", embedder.spec, embedder.dim
        )
        start = time.perf_counter()
        stats: dict[str, Any] = {"embedder": embedder.spec, "contextual": ctx_key or None}
        if contextual_llm is None:
            ist = ingest_documents(corpus.docs, store, embedder, self.chunker)
            stats.update(documents=ist.documents, chunks=ist.chunks, skipped=ist.skipped)
        else:
            from ragmark.context.contextualizer import Contextualizer

            ctx = Contextualizer(contextual_llm)
            n_docs = n_chunks = 0
            for doc in corpus.docs:
                chunks = chunk_documents([doc], self.chunker)
                if not chunks:
                    continue
                chunks = ctx.contextualize(doc, chunks)
                store.upsert_document(
                    doc, chunks, embedder.embed_documents([c.text for c in chunks])
                )
                n_docs += 1
                n_chunks += len(chunks)
            stats.update(
                documents=n_docs, chunks=n_chunks, contextual_stats=dataclasses.asdict(ctx.stats)
            )
        stats["seconds"] = time.perf_counter() - start
        self.cache[key] = (store, embedder, stats)
        return self.cache[key]

    def close(self) -> None:
        for store, _, _ in self.cache.values():
            store.close()


def _default_retriever_factory(name: str, store: Any, embedder: Any, **opts: Any) -> Retriever:
    from ragmark.retrieve.factory import build_retriever

    return build_retriever(name, store, embedder, **opts)


def _default_llm_factory(spec: str) -> LLM:
    from ragmark.llm.registry import make_llm

    return make_llm(spec)


def _default_reranker_factory(spec: str) -> Any:
    from ragmark.rerank import make_reranker

    return make_reranker(spec)


def _default_ollama_check() -> bool:
    from ragmark.llm.registry import ollama_available

    return ollama_available()


def _cost(rows: Sequence[dict[str, Any]], n: int) -> dict[str, Any]:
    gen = [Usage(r["answer_source"], r["tokens_in"], r["tokens_out"]) for r in rows]
    judge = [
        Usage(j["source"], j["tokens_in"], j["tokens_out"])
        for r in rows
        for j in r["judge"].values()
    ]
    return {
        "generation": cost_per_1k(gen, n).to_dict(),
        "judge": cost_per_1k(judge, n).to_dict(),
    }


def _execute(
    run: RunConfig,
    cfg: BenchConfig,
    corpus: LoadedCorpus,
    indexes: _Indexes,
    retriever_factory: RetrieverFactory,
    llm_factory: LLMFactory,
    reranker_factory: RerankerFactory,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if run.retriever == "none":
        retriever: Retriever = ClosedBook()
    elif run.retriever == "vertex":
        from ragmark.bench.vertex_rag import VertexRagEngineRetriever

        retriever = VertexRagEngineRetriever(**run.options)
    else:
        contextual_llm = (
            llm_factory(run.llm.contextual) if run.contextual and run.llm.contextual else None
        )
        store, embedder, index_stats = indexes.get(
            corpus, run.embedder or cfg.embedder, contextual_llm
        )
        out["index"] = index_stats
        opts = dict(run.options)
        if run.reranker:
            opts["reranker"] = reranker_factory(run.reranker)
        retriever = retriever_factory(run.retriever, store, embedder, **opts)
    sources: set[str] = set()
    if run.retriever != "none":
        retrieval = evaluate_retrieval(
            retriever, corpus.items, cfg.k_values, corpus.doc_key, seed=cfg.seed
        )
        out["retrieval"] = retrieval
        sources.update(retrieval["sources"])
        n = retrieval["n_items"]
        total = retrieval["aggregates"]["cost_usd_estimated_total"]
        out["cost"] = {"retrieval_usd_per_1k_queries": total / n * 1000 if n else None}
    if run.llm.generation:
        from ragmark.generate.answer import generate_answer

        gen_llm = llm_factory(run.llm.generation)
        judge = LLMJudge(llm_factory(run.llm.judge)) if run.llm.judge else None

        def answer_fn(question: str, result: RetrievalResult) -> Any:
            return generate_answer(question, result, gen_llm)

        reps = [
            evaluate_generation(
                corpus.items, retriever, answer_fn, judge, k=cfg.k, seed=cfg.seed + rep
            )
            for rep in range(cfg.repetitions)
        ]
        out["generation"] = reps
        for rep in reps:
            sources.update(rep["answer_sources"])
        out.setdefault("cost", {}).update(_cost(reps[0]["rows"], reps[0]["n_items"]))
    out["sources"] = sorted(sources)
    return out


def git_commit(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "uncommitted"
    return out.stdout.strip() or "uncommitted"


def _versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for pkg in PACKAGES:
        try:
            found[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            found[pkg] = None
    return found


def _prices() -> dict[str, Any] | None:
    try:
        from ragmark import cost
    except ImportError:
        return None
    return {
        "consulted": cost.PRICES_CONSULTED,
        "usd_per_mtok": {m: dataclasses.asdict(p) for m, p in cost.PRICES.items()},
    }


def run_bench(
    config_path: str | Path,
    out_dir: str | Path | None = None,
    retriever_factory: RetrieverFactory | None = None,
    llm_factory: LLMFactory | None = None,
    *,
    reranker_factory: RerankerFactory | None = None,
    ollama_check: Callable[[], bool] | None = None,
    local_models_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run every config of ``config_path`` and write ``<name>-<YYYYMMDD>.json``.

    ``out_dir`` defaults to ``<project root>/benchmarks/results``. The factories are
    injectable for tests; defaults are ``build_retriever``, ``make_llm`` and
    ``make_reranker``. Returns the written report with ``output_path`` added.
    """
    cfg = load_bench_config(config_path)
    retriever_factory = retriever_factory or _default_retriever_factory
    llm_factory = llm_factory or _default_llm_factory
    reranker_factory = reranker_factory or _default_reranker_factory
    ollama_state: list[bool] = []

    def ollama_up() -> bool:
        if not ollama_state:
            ollama_state.append((ollama_check or _default_ollama_check)())
        return ollama_state[0]

    now = datetime.now(UTC)
    report: dict[str, Any] = {
        "meta": {
            "name": cfg.name,
            "lang": cfg.lang,
            "date": now.isoformat(timespec="seconds"),
            "git_commit": git_commit(cfg.root),
            "python": platform.python_version(),
            "packages": _versions(),
            "config_file": str(Path(config_path).resolve().relative_to(cfg.root))
            if Path(config_path).resolve().is_relative_to(cfg.root)
            else str(config_path),
            "embedder": cfg.embedder,
            "chunker": dataclasses.asdict(cfg.chunker),
            "k": cfg.k,
            "k_values": list(cfg.k_values),
            "repetitions": cfg.repetitions,
            "seed": cfg.seed,
            "spend_allowed": spend_allowed(),
            "prices": _prices(),
        },
        "corpora": [],
        "runs": [],
    }
    with tempfile.TemporaryDirectory(prefix="ragmark-bench-", ignore_cleanup_errors=True) as tmp:
        indexes = _Indexes(Path(tmp), build_chunker(cfg.chunker))
        try:
            for spec in cfg.corpora:
                try:
                    corpus: LoadedCorpus | None = load_corpus(spec, cfg.lang, cfg.seed)
                except FileNotFoundError as exc:
                    corpus = None
                    report["corpora"].append({"id": spec.id, "type": spec.type, "error": str(exc)})
                else:
                    report["corpora"].append(corpus.info)
                for run in cfg.configs:
                    if run.corpora and spec.id not in run.corpora:
                        continue
                    entry: dict[str, Any] = {
                        "config": run.id,
                        "label": run.label,
                        "corpus": spec.id,
                        "retriever": run.retriever,
                        "reranker": run.reranker,
                        "contextual": run.contextual,
                        "embedder": run.embedder or cfg.embedder,
                        "llm": dataclasses.asdict(run.llm),
                        "requires_spend": run.requires_spend,
                    }
                    reason = pending_reason(
                        run,
                        cfg.embedder,
                        ollama_up,
                        local_models_check or _local_models_installed,
                    )
                    if reason is not None:
                        entry.update(status="pending", reason=reason)
                    elif corpus is None:
                        entry.update(status="pending", reason=PENDING_DATA)
                    else:
                        try:
                            result = _execute(
                                run,
                                cfg,
                                corpus,
                                indexes,
                                retriever_factory,
                                llm_factory,
                                reranker_factory,
                            )
                            entry.update(status="done", **result)
                        except Exception as exc:  # recorded, never hidden or replaced
                            entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
                    report["runs"].append(entry)
        finally:
            indexes.close()
    target = Path(out_dir) if out_dir is not None else cfg.root / "benchmarks" / "results"
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{cfg.name}-{now:%Y%m%d}.json"

    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    report["output_path"] = str(path)
    return report
