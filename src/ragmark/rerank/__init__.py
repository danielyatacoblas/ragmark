from ragmark.rerank.base import Reranker, apply_rerank_scores
from ragmark.rerank.local import DEFAULT_RERANK_MODEL, CrossEncoderReranker
from ragmark.rerank.voyage import DEFAULT_VOYAGE_RERANK_MODEL, VoyageReranker


def make_reranker(spec: str) -> Reranker | None:
    """``none`` | ``local[:<model_id>]`` | ``voyage[:<model>]``. ``none`` returns None."""
    name, _, model = spec.partition(":")
    name = name.strip().lower()
    model = model.strip()
    if name in {"", "none"}:
        return None
    if name == "local":
        return CrossEncoderReranker(model or DEFAULT_RERANK_MODEL)
    if name == "voyage":
        return VoyageReranker(model or DEFAULT_VOYAGE_RERANK_MODEL)
    raise ValueError(f"Unknown reranker spec {spec!r}. Use: none | local[:model] | voyage[:model]")


__all__ = [
    "CrossEncoderReranker",
    "Reranker",
    "VoyageReranker",
    "apply_rerank_scores",
    "make_reranker",
]
