"""Request and response models of the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

QueryMethod = Literal["vector", "bm25", "hybrid", "full"]


class HealthResponse(BaseModel):
    status: str
    version: str
    store: str  # "sqlite" | "pgvector" (no paths or DSNs)
    embedder: str
    docs: int
    chunks: int


class IngestRequest(BaseModel):
    paths: list[str] = Field(min_length=1, description="relative to RAGMARK_INGEST_ROOT")


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    skipped: list[str]
    total_documents: int
    total_chunks: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=5, ge=1, le=100)
    method: QueryMethod = "hybrid"
    generate: bool = False


class HitOut(BaseModel):
    rank: int
    chunk_id: str
    source: str
    score: float
    scores: dict[str, float]
    headings: list[str]
    text: str


class CitationOut(BaseModel):
    marker: int
    chunk_id: str
    source: str
    supported: bool | None


class AnswerOut(BaseModel):
    text: str
    citations: list[CitationOut]
    source: str


class QueryResponse(BaseModel):
    query: str
    method: str
    hits: list[HitOut]
    answer: AnswerOut | None = None
    latency_ms: dict[str, float]
    cost_usd_estimated: float
    source: str


class EvalRunRequest(BaseModel):
    config: str = Field(min_length=1, description="relative to configs/bench")


class EvalRunResponse(BaseModel):
    config: str
    result: Any
