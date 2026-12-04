from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

from ragmark.embed.base import Vector

INSTALL_HINT = (
    "sentence-transformers is not installed. Install the local extra: "
    "`uv sync --extra local` (pulls torch; the model downloads on first use)."
)


class SentenceTransformerEmbedder:
    """Local embeddings with sentence-transformers (default use: ``BAAI/bge-m3``, 1024 dim).

    The model loads lazily on first use, so building this object is cheap and never
    triggers a download by itself.
    """

    def __init__(self, model_id: str, batch_size: int = 16, device: str | None = None) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self.device = device
        self._model: Any = None

    @property
    def spec(self) -> str:
        return f"st:{self.model_id}"

    def _load(self) -> Any:
        if self._model is None:
            try:
                module = importlib.import_module("sentence_transformers")
            except ImportError as exc:
                raise ImportError(INSTALL_HINT) from exc
            self._model = module.SentenceTransformer(self.model_id, device=self.device)
        return self._model

    @property
    def dim(self) -> int:
        model = self._load()
        # sentence-transformers 6 renamed the method; keep the old name for older versions.
        getter = getattr(model, "get_embedding_dimension", None)
        if getter is None:
            getter = model.get_sentence_embedding_dimension
        return int(getter())

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        vectors = self._load().encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True
        )
        return [[float(x) for x in row] for row in vectors]

    def embed_query(self, text: str) -> Vector:
        return self.embed_documents([text])[0]
