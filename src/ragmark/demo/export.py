"""``ragmark demo export``: static files for the portfolio platform (CONTRATO-DEMO).

Writes only inside ``demo/export/`` of this project:

- ``corpus/``: the demo documents and their license.
- ``index/chunks.json``, ``index/bm25.json``, ``index/vectors.json``: everything the
  browser needs to run BM25 + vector + RRF live, with no server.
- ``queries.json``: the labeled questions with ranked chunks, per-method scores, an
  answer with citations and a link to its trace.
- ``traces/<id>.json``: one trace per question, in the shared trace format.
- ``bench.json``: retrieval metrics per configuration; unrun configurations are
  marked pending with the reason.
- ``manifest.json``.

The recorded scores in ``queries.json`` come from the same JSON index the browser
loads (in-process BM25, exported vectors, RRF k=60), so the browser reproduces them.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragmark import __version__
from ragmark.chunk import HeadingChunker, chunk_documents
from ragmark.cost import estimate_cost, estimate_tokens
from ragmark.embed import Embedder, make_embedder
from ragmark.eval.datasets import load_queries_json
from ragmark.generate import Answer, build_prompt, extractive_answer, generate_answer
from ragmark.ingest import load_documents
from ragmark.llm.base import LLM
from ragmark.models import Chunk, SearchHit, stable_id
from ragmark.retrieve.base import RetrievalResult
from ragmark.retrieve.bm25 import BM25Index
from ragmark.retrieve.rrf import DEFAULT_K, rrf_fuse
from ragmark.trace import Step, Trace

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CORPUS = ROOT / "corpora" / "ragmark-demo-es"
DEFAULT_OUT = ROOT / "demo" / "export"
DEFAULT_BENCH_CONFIG = ROOT / "configs" / "bench" / "demo-es.yaml"
REPO_URL = "https://github.com/danielyatacoblas/ragmark"
EQUIVALENT_MODEL = "claude-haiku-5-5"
K_CANDIDATES = 20
VECTOR_DECIMALS = 6
_GENERATED = (
    "corpus",
    "index",
    "traces",
    "manifest.json",
    "queries.json",
    "bench.json",
    "search.js",
)

FAKE_ALGORITHM = (
    "fold text (lowercase, Unicode NFKD, drop combining marks); words = runs of Unicode "
    "letters, digits or underscore; features: 'w:'+word (weight 1.0) and 'c:'+each "
    "3-character window of '#'+word+'#' (weight 0.3); h = FNV-1a 32-bit over the UTF-8 "
    "bytes of the feature; vec[h % dim] += (bit 16 of h set ? +1 : -1) * weight; "
    "L2-normalize. Not semantic: it only rewards shared words and sub-words."
)


@dataclass(slots=True)
class JsonIndex:
    """The exported index, usable from Python exactly as the browser uses it."""

    chunks: list[Chunk]
    sources: dict[str, str]  # chunk id -> corpus file name
    bm25: BM25Index
    vectors: list[list[float]]
    embedder: Embedder

    def _hit(self, i: int, score: float, method: str) -> SearchHit:
        c = self.chunks[i]
        return SearchHit(chunk=c, score=score, source=self.sources[c.id], method=method)

    def search_bm25(self, query: str, k: int) -> list[SearchHit]:
        pos = {cid: i for i, cid in enumerate(self.bm25.ids)}
        return [self._hit(pos[cid], s, "bm25") for cid, s in self.bm25.search(query, k)]

    def search_vector(self, query: str, k: int) -> list[SearchHit]:
        q = self.embedder.embed_query(query)
        scored = [
            (sum(a * b for a, b in zip(q, v, strict=True)), i) for i, v in enumerate(self.vectors)
        ]
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [self._hit(i, s, "vector") for s, i in scored[:k]]

    def hybrid(self, query: str, k: int) -> RetrievalResult:
        t0 = time.perf_counter()
        lex = self.search_bm25(query, K_CANDIDATES)
        t1 = time.perf_counter()
        vec = self.search_vector(query, K_CANDIDATES)
        t2 = time.perf_counter()
        fused = rrf_fuse({"bm25": lex, "vector": vec}, k=DEFAULT_K, top_k=k)
        t3 = time.perf_counter()
        return RetrievalResult(
            query=query,
            hits=fused,
            method="hybrid",
            latency_ms={
                "bm25": round((t1 - t0) * 1000, 3),
                "vector": round((t2 - t1) * 1000, 3),
                "rrf": round((t3 - t2) * 1000, 3),
                "total": round((t3 - t0) * 1000, 3),
            },
            source=f"local:{self.embedder.spec}",
            data={"bm25_hits": lex, "vector_hits": vec},
        )


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _clean(out: Path) -> None:
    for name in _GENERATED:
        target = out / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()


def _hit_json(rank: int, h: SearchHit) -> dict[str, Any]:
    return {
        "rank": rank,
        "chunk_id": h.chunk.id,
        "file": h.source,
        "headings": h.chunk.metadata.get("headings", []),
        "score": round(h.score, 6),
        "scores": {key: round(v, 6) for key, v in h.scores.items()},
    }


def _answer_json(answer: Answer, hits: list[SearchHit]) -> dict[str, Any]:
    by_id = {h.chunk.id: h for h in hits}
    return {
        "text": answer.text,
        "source": answer.source,
        "generator": answer.data.get("generator") or answer.data.get("model"),
        "citations": [
            {
                "marker": c.marker,
                "chunk_id": c.chunk_id,
                "file": by_id[c.chunk_id].source if c.chunk_id in by_id else c.source,
                "supported": c.supported,
                "support_score": c.support_score,
            }
            for c in answer.citations
        ],
    }


def _trace(qid: str, question: str, result: RetrievalResult, answer: Answer) -> Trace:
    lex: list[SearchHit] = result.data["bm25_hits"]
    vec: list[SearchHit] = result.data["vector_hits"]
    lat = result.latency_ms
    prompt = build_prompt(question, result.hits)
    tokens_in = answer.tokens_in or estimate_tokens(prompt)
    tokens_out = answer.tokens_out or estimate_tokens(answer.text)
    equivalent, price_source = estimate_cost(EQUIVALENT_MODEL, tokens_in, tokens_out)
    clock = 0.0
    steps: list[Step] = []
    for name, hits, model in (
        ("bm25", lex, "bm25(k1=1.2,b=0.75)"),
        ("vector", vec, result.source.removeprefix("local:")),
    ):
        steps.append(
            Step(
                type="retrieval",
                provider="local",
                model=model,
                started_ms=clock,
                duration_ms=lat[name],
                content=f"{name} top-{len(hits)}",
                data={"hits": [_hit_json(r, h) for r, h in enumerate(hits[:10], start=1)]},
            )
        )
        clock += lat[name]
    steps.append(
        Step(
            type="retrieval",
            provider="local",
            model=f"rrf(k={DEFAULT_K})",
            started_ms=clock,
            duration_ms=lat["rrf"],
            content=f"hybrid top-{len(result.hits)}",
            data={"hits": [_hit_json(r, h) for r, h in enumerate(result.hits, start=1)]},
        )
    )
    clock += lat["rrf"]
    is_llm = "provider" in answer.data  # generate_answer sets it; extractive does not
    steps.append(
        Step(
            type="llm" if is_llm else "message",
            provider=answer.data.get("provider", "local") if is_llm else "local",
            model=answer.data.get("model") if is_llm else "extractive-baseline",
            started_ms=clock,
            duration_ms=answer.latency_ms,
            tokens_in=tokens_in if is_llm else 0,
            tokens_out=tokens_out if is_llm else 0,
            cost_usd_estimated=answer.cost_usd_estimated,
            price_source=answer.data.get("price_source"),
            content=answer.text,
            data={
                "source": answer.source,
                "prompt_tokens_estimated": estimate_tokens(prompt),
                "equivalent_cost_usd_if_claude_haiku_5_5": round(equivalent, 8),
                "equivalent_price_source": price_source,
                "equivalent_note": "estimate: same prompt and answer length at list price",
            },
        )
    )
    total = clock + answer.latency_ms
    return Trace(
        id=qid,
        title=question,
        source=answer.source,
        input=question,
        steps=steps,
        output=answer.text,
        metrics={
            "latency_ms": round(total, 3),
            "ttft_ms": None,
            "tokens_total": tokens_in + tokens_out if is_llm else 0,
            "cost_usd_estimated": answer.cost_usd_estimated,
            "equivalent_cost_usd_if_claude_haiku_5_5": round(equivalent, 8),
        },
    )


BenchFn = Callable[[Path], dict[str, Any]]


def _default_bench(config: Path) -> dict[str, Any]:
    from ragmark.bench.runner import run_bench

    with tempfile.TemporaryDirectory() as tmp:
        return run_bench(config, out_dir=Path(tmp))


def export_demo(
    out: Path = DEFAULT_OUT,
    corpus: Path = DEFAULT_CORPUS,
    embedder_spec: str = "fake",
    llm: LLM | None = None,
    llm_limit: int | None = None,
    progress: Callable[[str], None] | None = None,
    k: int = 5,
    generated_at: str | None = None,
    bench_config: Path | None = DEFAULT_BENCH_CONFIG,
    bench_fn: BenchFn | None = None,
) -> dict[str, Any]:
    """Write the demo export and return the manifest.

    With ``llm``, the first ``llm_limit`` questions (all when None) are answered by the
    model and the rest by the extractive baseline; each trace states its own source.
    """
    out.mkdir(parents=True, exist_ok=True)
    _clean(out)
    generated_at = generated_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    # corpus
    docs_dir = corpus / "docs"
    shutil.copytree(docs_dir, out / "corpus")
    shutil.copy2(corpus / "LICENSE.md", out / "corpus" / "LICENSE.md")

    # chunks and indexes
    # Ids from file names, not absolute paths, so the export is identical on any machine.
    docs = [
        replace(d, id=stable_id(corpus.name, Path(d.source).name), source=Path(d.source).name)
        for d in load_documents([docs_dir])
    ]
    chunker = HeadingChunker()
    chunks = chunk_documents(docs, chunker)
    sources = {c.id: next(d.source for d in docs if d.id == c.doc_id) for c in chunks}
    embedder = make_embedder(embedder_spec)
    vectors = [
        [round(x, VECTOR_DECIMALS) for x in v]
        for v in embedder.embed_documents([c.text for c in chunks])
    ]
    bm25 = BM25Index.build([(c.id, c.text) for c in chunks])
    index = JsonIndex(chunks, sources, bm25, vectors, embedder)
    _write_json(
        out / "index" / "chunks.json",
        [
            {
                "id": c.id,
                "file": sources[c.id],
                "index": c.index,
                "headings": c.metadata.get("headings", []),
                "text": c.text,
            }
            for c in chunks
        ],
    )
    _write_json(out / "index" / "bm25.json", bm25.to_json())
    vector_meta: dict[str, Any] = {
        "format": "ragmark-vectors/1",
        "embedder": embedder.spec,
        "dim": embedder.dim,
        "normalized": True,
        "similarity": "cosine (dot product of L2-normalized vectors)",
        "decimals": VECTOR_DECIMALS,
        "semantic": not embedder.spec.startswith("fake"),
    }
    if embedder.spec.startswith("fake"):
        vector_meta["algorithm"] = FAKE_ALGORITHM
    _write_json(
        out / "index" / "vectors.json",
        {**vector_meta, "ids": [c.id for c in chunks], "vectors": vectors},
    )

    shutil.copy2(Path(__file__).parent / "assets" / "search.js", out / "search.js")

    # queries, answers, traces
    items = load_queries_json(corpus / "queries.json")
    rows: list[dict[str, Any]] = []
    manifest_items: list[dict[str, Any]] = []
    for n, item in enumerate(items):
        result = index.hybrid(item.question, k)
        use_llm = llm is not None and (llm_limit is None or n < llm_limit)
        answer = (
            generate_answer(item.question, result, llm)
            if use_llm and llm is not None
            else extractive_answer(item.question, result)
        )
        if progress is not None:
            progress(f"{item.id} {answer.source} {answer.latency_ms / 1000:.1f}s")
        trace = _trace(item.id, item.question, result, answer)
        trace_path = f"traces/{item.id}.json"
        _write_json(out / trace_path, trace.to_dict())
        files = [h.source for h in result.hits]
        rows.append(
            {
                "id": item.id,
                "question": item.question,
                "lang": item.lang,
                "relevant_files": item.relevant_doc_ids,
                "gold_answers": item.answers,
                "hit_at_k": any(f in item.relevant_doc_ids for f in files),
                "chunks": [_hit_json(r, h) for r, h in enumerate(result.hits, start=1)],
                "answer": _answer_json(answer, result.hits),
                "trace": trace_path,
            }
        )
        manifest_items.append(
            {
                "id": item.id,
                "title": item.question,
                "kind": "trace",
                "path": trace_path,
                "source": answer.source,
            }
        )
    _write_json(
        out / "queries.json",
        {
            "k": k,
            "retrieval": (
                f"hybrid: bm25 top-{K_CANDIDATES} + vector top-{K_CANDIDATES}, RRF k={DEFAULT_K}"
            ),
            "embedder": embedder.spec,
            "queries": rows,
        },
    )

    # benchmark
    if bench_config is not None:
        bench = (bench_fn or _default_bench)(bench_config)
    else:
        bench = {"status": "pending", "reason": "no bench config given"}
    _write_json(out / "bench.json", bench)

    counts: dict[str, int] = {}
    for it in manifest_items:
        counts[it["source"]] = counts.get(it["source"], 0) + 1
    answer_source = next(iter(counts)) if len(counts) == 1 else "mixed"
    manifest: dict[str, Any] = {
        "project": "ragmark",
        "version": __version__,
        "generated_at": generated_at,
        "repo_url": REPO_URL,
        "repo_status": "not published yet",
        "corpus": {
            "name": "ragmark-demo-es",
            "documents": len(docs),
            "chunks": len(chunks),
            "license": "CC BY 4.0",
            "license_file": "corpus/LICENSE.md",
        },
        "embedder": {
            "spec": embedder.spec,
            "dim": embedder.dim,
            "semantic": vector_meta["semantic"],
            "browser_reproducible": embedder.spec.startswith("fake"),
        },
        "chunker": {"strategy": chunker.name, "size": chunker.size, "overlap": chunker.overlap},
        "answers": {
            "source": answer_source,
            "by_source": counts,
            "note": (
                "synthetic = extractive baseline (context sentences picked by word overlap, "
                "no LLM); ollama:<model> = generated locally by that model"
            ),
            "claude_gemini": "pendiente de corrida real (requiere gasto)",
        },
        "files": {
            "corpus": "corpus/",
            "chunks": "index/chunks.json",
            "bm25": "index/bm25.json",
            "vectors": "index/vectors.json",
            "queries": "queries.json",
            "bench": "bench.json",
            "search_js": "search.js",
        },
        "items": [
            *manifest_items,
            {
                "id": "queries",
                "title": "Labeled questions with answers",
                "kind": "queries",
                "path": "queries.json",
                "source": answer_source,
            },
            {
                "id": "bench",
                "title": "Retrieval benchmark",
                "kind": "bench",
                "path": "bench.json",
                "source": f"local:{embedder.spec}",
            },
        ],
    }
    _write_json(out / "manifest.json", manifest)
    return manifest
