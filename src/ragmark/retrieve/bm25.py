"""In-process Okapi BM25 that serializes to JSON.

SQLite uses FTS5's native ``bm25()``. This index exists for backends without real BM25
(Postgres ``ts_rank_cd`` is not BM25) and for the browser demo, which loads
``index/bm25.json`` and scores queries with the same formula.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

_WORD = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase, strip accents, split on word characters (same rule as the fake embedder)."""
    folded = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return _WORD.findall(folded)


@dataclass(slots=True)
class BM25Index:
    """``score = sum idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avgdl))``,
    with ``idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))`` (Lucene variant, never negative).
    """

    k1: float = 1.2
    b: float = 0.75
    ids: list[str] = field(default_factory=lambda: [])
    doc_len: list[int] = field(default_factory=lambda: [])
    postings: dict[str, list[tuple[int, int]]] = field(default_factory=lambda: {})

    @classmethod
    def build(cls, docs: Sequence[tuple[str, str]], k1: float = 1.2, b: float = 0.75) -> BM25Index:
        index = cls(k1=k1, b=b)
        for i, (doc_id, text) in enumerate(docs):
            tokens = tokenize(text)
            index.ids.append(doc_id)
            index.doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                index.postings.setdefault(term, []).append((i, tf))
        return index

    @property
    def avgdl(self) -> float:
        return sum(self.doc_len) / len(self.doc_len) if self.doc_len else 0.0

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        n = len(self.ids)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        avgdl = self.avgdl or 1.0
        scores: dict[int, float] = {}
        for term in dict.fromkeys(tokenize(query)):
            idf = self.idf(term)
            for i, tf in self.postings.get(term, ()):
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / avgdl)
                scores[i] = scores.get(i, 0.0) + idf * tf * (self.k1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [(self.ids[i], s) for i, s in ranked]

    def to_json(self) -> dict[str, Any]:
        return {
            "format": "ragmark-bm25/1",
            "k1": self.k1,
            "b": self.b,
            "n_docs": len(self.ids),
            "avgdl": self.avgdl,
            "tokenizer": r"lowercase, NFKD, drop combining marks, split on \w+",
            "ids": self.ids,
            "doc_len": self.doc_len,
            "postings": {t: [list(p) for p in ps] for t, ps in sorted(self.postings.items())},
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> BM25Index:
        postings: dict[str, list[list[int]]] = data["postings"]
        return cls(
            k1=float(data["k1"]),
            b=float(data["b"]),
            ids=list(data["ids"]),
            doc_len=[int(x) for x in data["doc_len"]],
            postings={t: [(int(i), int(tf)) for i, tf in ps] for t, ps in postings.items()},
        )
