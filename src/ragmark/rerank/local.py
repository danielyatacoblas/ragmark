from __future__ import annotations

import importlib
from typing import Any

from ragmark.models import SearchHit
from ragmark.rerank.base import apply_rerank_scores

DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"  # model id sin verificar 2026-12-03

INSTALL_HINT = (
    "sentence-transformers is not installed. Install the local extra: "
    "`uv sync --extra local` (pulls torch; the model downloads on first use)."
)


class CrossEncoderReranker:
    """Local cross-encoder reranker (sentence-transformers ``CrossEncoder``).

    The model loads lazily on the first non-empty ``rerank`` call.
    """

    def __init__(
        self, model_id: str = DEFAULT_RERANK_MODEL, batch_size: int = 16, device: str | None = None
    ) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self.device = device
        self._model: Any = None

    @property
    def name(self) -> str:
        return f"local:{self.model_id}"

    @property
    def source(self) -> str:
        return f"local:{self.model_id}"

    def _load(self) -> Any:
        if self._model is None:
            try:
                module = importlib.import_module("sentence_transformers")
            except ImportError as exc:
                raise ImportError(INSTALL_HINT) from exc
            self._model = module.CrossEncoder(self.model_id, device=self.device)
        return self._model

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        pairs = [(query, hit.chunk.text) for hit in hits]
        raw_scores: Any = self._load().predict(pairs, batch_size=self.batch_size)
        scores = [float(s) for s in raw_scores]
        return apply_rerank_scores(hits, scores, top_k, self.source)
