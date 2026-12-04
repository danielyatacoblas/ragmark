"""Benchmark configuration (YAML).

Relative paths are resolved against the project root: the nearest ancestor of the
config file that holds ``pyproject.toml`` (or the config's folder if none does).

Example::

    name: demo-es
    lang: es
    embedder: bge-m3
    chunker: {strategy: heading, size: 1200, overlap: 100}
    corpus: {type: dir, path: corpora/ragmark-demo-es/docs}
    queries: corpora/ragmark-demo-es/queries.json
    k: 5
    k_values: [1, 5, 10]
    repetitions: 3
    seed: 0
    configs:
      - {id: C1, label: Vector only, retriever: vector}
      - id: C0
        label: Closed-book
        retriever: none
        llm: {generation: "ollama:qwen3:8b", judge: "ollama:qwen3:8b"}

``corpus`` may also be a list of corpora, each with an ``id``; a run config can then
restrict itself with ``corpora: [ids]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from ragmark.chunk import ChunkConfig

CorpusType = Literal["dir", "squad", "miracl"]
CORPUS_TYPES: tuple[CorpusType, ...] = ("dir", "squad", "miracl")
RETRIEVERS = ("vector", "bm25", "hybrid", "full", "vertex", "none")


@dataclass(frozen=True, slots=True)
class CorpusSpec:
    id: str
    type: CorpusType
    path: Path | None = None  # dir: folder of files; squad: the JSON file
    queries: Path | None = None  # dir: queries JSON (demo format)
    dataset: str = ""  # squad: name used in doc ids (squad, sqac)
    topics: Path | None = None  # miracl
    qrels: Path | None = None  # miracl
    corpus_files: tuple[Path, ...] = ()  # miracl: JSONL shards (.jsonl or .jsonl.gz)
    regroup: bool = True  # miracl: one document per article
    sample: int | None = None


@dataclass(frozen=True, slots=True)
class LLMSpecs:
    generation: str | None = None
    judge: str | None = None
    contextual: str | None = None

    def all(self) -> list[str]:
        return [s for s in (self.generation, self.judge, self.contextual) if s]


@dataclass(frozen=True, slots=True)
class RunConfig:
    id: str
    label: str
    retriever: str
    reranker: str | None = None
    contextual: bool = False
    llm: LLMSpecs = field(default_factory=LLMSpecs)
    requires_spend: bool = False
    embedder: str | None = None  # overrides the bench embedder (separate index)
    corpora: tuple[str, ...] = ()  # empty: every corpus
    options: dict[str, Any] = field(default_factory=lambda: {})
    pending: str | None = None  # explicit reason not to run (e.g. download not approved)


@dataclass(frozen=True, slots=True)
class BenchConfig:
    name: str
    lang: str
    corpora: list[CorpusSpec]
    chunker: ChunkConfig
    embedder: str
    configs: list[RunConfig]
    root: Path
    k: int = 5
    k_values: tuple[int, ...] = (1, 5, 10)
    repetitions: int = 1
    seed: int = 0


def project_root(start: Path) -> Path:
    for folder in [start, *start.parents]:
        if (folder / "pyproject.toml").exists():
            return folder
    return start


def _mapping(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be a mapping")
    return cast(dict[str, Any], value)


def _path(root: Path, value: Any) -> Path | None:
    if value is None:
        return None
    p = Path(str(value))
    return p if p.is_absolute() else root / p


def _corpus(raw: dict[str, Any], root: Path, default_id: str, queries: Any) -> CorpusSpec:
    ctype = raw.get("type")
    if ctype not in CORPUS_TYPES:
        raise ValueError(f"corpus type must be one of {CORPUS_TYPES}, got {ctype!r}")
    files_raw: Any = raw.get("corpus_files", [])
    files = [files_raw] if isinstance(files_raw, str) else cast(list[Any], files_raw)
    sample = raw.get("sample")
    return CorpusSpec(
        id=str(raw.get("id", default_id)),
        type=ctype,
        path=_path(root, raw.get("path")),
        queries=_path(root, raw.get("queries", queries)),
        dataset=str(raw.get("dataset", ctype)),
        topics=_path(root, raw.get("topics")),
        qrels=_path(root, raw.get("qrels")),
        corpus_files=tuple(p for p in (_path(root, f) for f in files) if p is not None),
        regroup=bool(raw.get("regroup", True)),
        sample=int(sample) if sample is not None else None,
    )


def _run(raw: dict[str, Any]) -> RunConfig:
    for key in ("id", "retriever"):
        if key not in raw:
            raise ValueError(f"every config needs '{key}': {raw}")
    retriever = str(raw["retriever"])
    if retriever not in RETRIEVERS:
        raise ValueError(f"retriever must be one of {RETRIEVERS}, got {retriever!r}")
    llm_raw: Any = raw.get("llm")
    if llm_raw is None:
        llm = LLMSpecs()
    elif isinstance(llm_raw, str):
        llm = LLMSpecs(generation=llm_raw)
    else:
        m = _mapping(llm_raw, "llm")
        llm = LLMSpecs(m.get("generation"), m.get("judge"), m.get("contextual"))
    if retriever == "none" and not llm.generation:
        raise ValueError(f"config {raw['id']}: retriever none (closed-book) needs llm.generation")
    if raw.get("contextual") and not llm.contextual:
        raise ValueError(f"config {raw['id']}: contextual: true needs llm.contextual")
    corpora: Any = raw.get("corpora", [])
    return RunConfig(
        id=str(raw["id"]),
        label=str(raw.get("label", raw["id"])),
        retriever=retriever,
        reranker=raw.get("reranker"),
        contextual=bool(raw.get("contextual", False)),
        llm=llm,
        requires_spend=bool(raw.get("requires_spend", False)),
        embedder=raw.get("embedder"),
        corpora=tuple(str(c) for c in cast(list[Any], corpora)),
        options=_mapping(raw.get("options", {}), "options"),
        pending=str(raw["pending"]) if raw.get("pending") else None,
    )


def load_bench_config(path: str | Path) -> BenchConfig:
    config_path = Path(path).resolve()
    data = _mapping(yaml.safe_load(config_path.read_text(encoding="utf-8")), "bench config")
    root = project_root(config_path.parent)
    name = str(data["name"])
    corpus_raw: Any = data.get("corpus")
    if corpus_raw is None:
        raise ValueError("bench config needs 'corpus'")
    raw_list = cast(list[Any], [corpus_raw] if isinstance(corpus_raw, dict) else corpus_raw)
    corpora = [_corpus(_mapping(c, "corpus"), root, name, data.get("queries")) for c in raw_list]
    if data.get("sample") is not None:
        corpora = [
            c if c.sample is not None else replace(c, sample=int(data["sample"])) for c in corpora
        ]
    configs_raw: Any = data.get("configs", [])
    configs = [_run(_mapping(c, "config")) for c in cast(list[Any], configs_raw)]
    ids = [c.id for c in configs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate config ids in {config_path}")
    return BenchConfig(
        name=name,
        lang=str(data.get("lang", "")),
        corpora=corpora,
        chunker=ChunkConfig.from_dict(_mapping(data.get("chunker", {}), "chunker")),
        embedder=str(data.get("embedder", "fake:256")),
        configs=configs,
        root=root,
        k=int(data.get("k", 5)),
        k_values=tuple(int(k) for k in cast(list[Any], data.get("k_values", [1, 5, 10]))),
        repetitions=int(data.get("repetitions", 1)),
        seed=int(data.get("seed", 0)),
    )
