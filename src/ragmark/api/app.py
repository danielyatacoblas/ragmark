"""FastAPI app: ``/health``, ``/ingest``, ``/query`` and ``/eval/run``.

Run with ``uvicorn ragmark.api.app:app`` (built lazily on first access) or
``uvicorn --factory ragmark.api.app:create_app``. Configuration comes from environment
variables, see :class:`ragmark.api.settings.Settings`.
"""

from __future__ import annotations

import importlib
import json
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

import ragmark
from ragmark.api.schemas import (
    AnswerOut,
    CitationOut,
    EvalRunRequest,
    EvalRunResponse,
    HealthResponse,
    HitOut,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from ragmark.api.settings import Settings
from ragmark.chunk import ChunkConfig, build_chunker
from ragmark.embed import Embedder, make_embedder
from ragmark.llm.base import LLM, SpendNotAllowedError
from ragmark.pipeline import ingest
from ragmark.retrieve.base import Retriever
from ragmark.store import EmbedderMismatchError, SQLiteVecStore
from ragmark.store.base import Store

if TYPE_CHECKING:
    from ragmark.store.pgvector import PgVectorStore


class RetrieverBuilder(Protocol):
    def __call__(self, name: str, store: Store, embedder: Embedder, **opts: Any) -> Retriever: ...


def _default_builder(name: str, store: Store, embedder: Embedder, **opts: Any) -> Retriever:
    from ragmark.retrieve.factory import build_retriever

    return build_retriever(name, store, embedder, **opts)


def resolve_inside(root: str | Path, relative: str) -> Path:
    """Resolve ``relative`` under ``root``; raise 403 if it escapes (``..``, absolute, links)."""
    base = Path(root).resolve()
    target = (base / relative).resolve()
    if not target.is_relative_to(base):
        raise HTTPException(403, f"path outside the allowed root: {relative!r}")
    return target


class _State:
    def __init__(self, settings: Settings, builder: RetrieverBuilder, llm: LLM | None) -> None:
        self.settings = settings
        self.builder = builder
        self._llm = llm
        self._embedder: Embedder | None = None
        self._lock = threading.Lock()

    @property
    def embedder(self) -> Embedder:
        with self._lock:
            if self._embedder is None:
                self._embedder = make_embedder(self.settings.embedder)
            return self._embedder

    def llm(self) -> LLM | None:
        if self._llm is None and self.settings.llm:
            from ragmark.llm.registry import make_llm

            with self._lock:
                self._llm = make_llm(self.settings.llm)
        return self._llm

    @property
    def store_kind(self) -> str:
        return "pgvector" if self.settings.pg_dsn else "sqlite"

    @contextmanager
    def store(self) -> Generator[SQLiteVecStore | PgVectorStore]:
        emb = self.embedder
        if self.settings.pg_dsn:
            from ragmark.store.pgvector import PgVectorStore

            with PgVectorStore(self.settings.pg_dsn, emb.spec, emb.dim) as pg:
                yield pg
        else:
            with SQLiteVecStore(self.settings.db, emb.spec, emb.dim) as lite:
                yield lite


def create_app(
    settings: Settings | None = None,
    *,
    retriever_builder: RetrieverBuilder | None = None,
    llm: LLM | None = None,
) -> FastAPI:
    state = _State(settings or Settings.from_env(), retriever_builder or _default_builder, llm)
    app = FastAPI(title="ragmark", version=ragmark.__version__)
    app.state.ragmark = state

    @app.exception_handler(EmbedderMismatchError)
    async def _mismatch(request: Request, exc: Exception) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(NotImplementedError)
    async def _not_impl(request: Request, exc: Exception) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        return JSONResponse({"detail": f"not implemented: {exc}"}, status_code=501)

    @app.exception_handler(SpendNotAllowedError)
    async def _spend(request: Request, exc: Exception) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        return JSONResponse({"detail": str(exc)}, status_code=403)

    @app.get("/health")
    def health() -> HealthResponse:  # pyright: ignore[reportUnusedFunction]
        with state.store() as store:
            docs, chunks = store.count_documents(), store.count_chunks()
        return HealthResponse(
            status="ok",
            version=ragmark.__version__,
            store=state.store_kind,
            embedder=state.embedder.spec,
            docs=docs,
            chunks=chunks,
        )

    @app.post("/ingest")
    def ingest_paths(req: IngestRequest) -> IngestResponse:  # pyright: ignore[reportUnusedFunction]
        root = state.settings.ingest_root
        if not root:
            raise HTTPException(403, "ingest is disabled: RAGMARK_INGEST_ROOT is not set")
        targets = [resolve_inside(root, p) for p in req.paths]
        missing = [p for p, t in zip(req.paths, targets, strict=True) if not t.exists()]
        if missing:
            raise HTTPException(404, f"not found: {missing}")
        config = ChunkConfig()
        base = Path(root).resolve()
        with state.store() as store:
            stats = ingest(targets, store, state.embedder, build_chunker(config))
            store.set_meta(
                "chunker",
                json.dumps(
                    {"strategy": config.strategy, "size": config.size, "overlap": config.overlap}
                ),
            )
            total_docs, total_chunks = store.count_documents(), store.count_chunks()
        return IngestResponse(
            documents=stats.documents,
            chunks=stats.chunks,
            skipped=[Path(s).resolve().relative_to(base).as_posix() for s in stats.skipped],
            total_documents=total_docs,
            total_chunks=total_chunks,
        )

    @app.post("/query")
    def query(req: QueryRequest) -> QueryResponse:  # pyright: ignore[reportUnusedFunction]
        start = time.perf_counter()
        model = state.llm() if req.generate else None
        if req.generate and model is None:
            raise HTTPException(400, "generate=true needs an LLM: set RAGMARK_LLM")
        with state.store() as store:
            retriever = state.builder(req.method, store, state.embedder)
            result = retriever.retrieve(req.question, k=req.k)
        latency = dict(result.latency_ms)
        cost = result.cost_usd_estimated
        answer_out: AnswerOut | None = None
        if model is not None:
            generate = importlib.import_module("ragmark.generate")
            answer = generate.generate_answer(req.question, result, model)
            latency["generate"] = answer.latency_ms
            cost += answer.cost_usd_estimated
            answer_out = AnswerOut(
                text=answer.text,
                citations=[
                    CitationOut(
                        marker=c.marker, chunk_id=c.chunk_id, source=c.source, supported=c.supported
                    )
                    for c in answer.citations
                ],
                source=answer.source,
            )
        latency["total"] = (time.perf_counter() - start) * 1000
        return QueryResponse(
            query=result.query,
            method=result.method,
            hits=[
                HitOut(
                    rank=i,
                    chunk_id=h.chunk.id,
                    source=h.source,
                    score=h.score,
                    scores=h.scores,
                    headings=[str(x) for x in h.chunk.metadata.get("headings", [])],
                    text=h.chunk.text,
                )
                for i, h in enumerate(result.hits, start=1)
            ],
            answer=answer_out,
            latency_ms=latency,
            cost_usd_estimated=cost,
            source=result.source,
        )

    @app.post("/eval/run")
    def eval_run(req: EvalRunRequest) -> EvalRunResponse:  # pyright: ignore[reportUnusedFunction]
        path = resolve_inside(state.settings.bench_root, req.config)
        if not path.is_file():
            raise HTTPException(404, f"config not found: {req.config!r}")
        try:
            runner = importlib.import_module("ragmark.bench.runner")
        except ImportError as exc:
            raise HTTPException(501, "bench runner not available") from exc
        run_bench: Any = getattr(runner, "run_bench", None)
        if run_bench is None:
            raise HTTPException(501, "bench runner not available")
        return EvalRunResponse(config=req.config, result=jsonable_encoder(run_bench(path)))

    return app


_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Build the module-level ``app`` on first access, so importing this module is cheap."""
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
