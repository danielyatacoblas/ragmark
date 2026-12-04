from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence

from ragmark.embed.base import Vector

_WORD = re.compile(r"\w+", re.UNICODE)


def _fold(text: str) -> str:
    """Lowercase and strip accents so 'Política' and 'politica' match."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def fnv1a32(text: str) -> int:
    """32-bit FNV-1a over UTF-8 bytes. Trivial to port (the browser demo does)."""
    h = 0x811C9DC5
    for byte in text.encode("utf-8"):
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return h


class FakeEmbedder:
    """Deterministic feature-hashing embedder: word unigrams plus character trigrams.

    It has no semantics beyond shared words and sub-words, but it is free, offline,
    stable across runs and machines, and good enough to test the whole pipeline.
    Vectors are L2-normalized.

    Algorithm (the browser demo reimplements it to embed queries):
    fold text (lowercase, NFKD, drop combining marks); words = ``[\\w]+``; features are
    ``"w:" + word`` (weight 1.0) and ``"c:" + trigram`` of ``"#" + word + "#"`` (weight
    0.3); each feature adds ``sign * weight`` at ``fnv1a32(feature) % dim``, with
    sign ``+1`` when bit 16 of the hash is set, else ``-1``; finally L2-normalize.
    """

    def __init__(self, dim: int = 256) -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self._dim = dim

    @property
    def spec(self) -> str:
        return f"fake:{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        words = _WORD.findall(_fold(text))
        feats: list[tuple[str, float]] = [(f"w:{w}", 1.0) for w in words]
        for w in words:
            padded = f"#{w}#"
            feats.extend((f"c:{padded[i : i + 3]}", 0.3) for i in range(len(padded) - 2))
        return feats

    def _embed(self, text: str) -> Vector:
        vec = [0.0] * self._dim
        for feat, weight in self._features(text):
            h = fnv1a32(feat)
            sign = 1.0 if (h >> 16) & 1 else -1.0
            vec[h % self._dim] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> Vector:
        return self._embed(text)
