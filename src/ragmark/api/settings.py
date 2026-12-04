"""API settings, read from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Settings:
    db: str = "ragmark.db"  # RAGMARK_DB: SQLite index file
    pg_dsn: str | None = None  # RAGMARK_PG_DSN: use Postgres + pgvector when set
    llm: str | None = None  # RAGMARK_LLM: llm spec; unset means /query returns retrieval only
    ingest_root: str | None = None  # RAGMARK_INGEST_ROOT: /ingest only reads inside it
    embedder: str = "fake"  # RAGMARK_EMBEDDER
    bench_root: str = "configs/bench"  # RAGMARK_BENCH_ROOT: /eval/run configs live here

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        names = {
            "db": "RAGMARK_DB",
            "pg_dsn": "RAGMARK_PG_DSN",
            "llm": "RAGMARK_LLM",
            "ingest_root": "RAGMARK_INGEST_ROOT",
            "embedder": "RAGMARK_EMBEDDER",
            "bench_root": "RAGMARK_BENCH_ROOT",
        }
        return cls(**{field: e[var] for field, var in names.items() if e.get(var)})
