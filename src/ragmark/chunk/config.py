from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from ragmark.chunk.base import Chunker
from ragmark.chunk.fixed import FixedChunker
from ragmark.chunk.heading import HeadingChunker
from ragmark.chunk.recursive import RecursiveChunker

Strategy = Literal["fixed", "recursive", "heading"]
STRATEGIES: tuple[Strategy, ...] = ("fixed", "recursive", "heading")


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    strategy: Strategy = "heading"
    size: int = 1200
    overlap: int = 100

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkConfig:
        unknown = set(data) - {"strategy", "size", "overlap"}
        if unknown:
            raise ValueError(f"unknown chunker keys: {sorted(unknown)}")
        strategy = data.get("strategy", cls.strategy)
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
        return cls(
            strategy=strategy,
            size=int(data.get("size", cls.size)),
            overlap=int(data.get("overlap", cls.overlap)),
        )


def load_chunk_config(path: str | Path) -> ChunkConfig:
    """Read the ``chunker:`` section of a YAML file (or the whole file if absent)."""
    raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("chunk config must be a mapping")
    data = cast(dict[str, Any], raw)
    section: Any = data.get("chunker", data)
    if not isinstance(section, dict):
        raise ValueError("'chunker' must be a mapping")
    return ChunkConfig.from_dict(cast(dict[str, Any], section))


def build_chunker(config: ChunkConfig) -> Chunker:
    if config.strategy == "fixed":
        return FixedChunker(config.size, config.overlap)
    if config.strategy == "recursive":
        return RecursiveChunker(config.size, config.overlap)
    return HeadingChunker(config.size, config.overlap)
