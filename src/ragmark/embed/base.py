from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

Vector = list[float]


class Embedder(Protocol):
    @property
    def spec(self) -> str:
        """Identifier stored in the index, e.g. ``fake:256`` or ``st:BAAI/bge-m3``."""
        ...

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


def make_embedder(spec: str) -> Embedder:
    """Build an embedder from its spec string.

    - ``fake`` or ``fake:<dim>``: hashing embedder, offline and free (tests, CI, demos).
    - ``bge-m3``: alias of ``st:BAAI/bge-m3`` (needs the ``local`` extra).
    - ``st:<model id>``: any sentence-transformers model (needs the ``local`` extra).
    """
    from ragmark.embed.fake import FakeEmbedder

    name, _, arg = spec.partition(":")
    if name == "fake":
        return FakeEmbedder(dim=int(arg) if arg else 256)
    if name == "bge-m3":
        from ragmark.embed.st_local import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder("BAAI/bge-m3")
    if name == "st" and arg:
        from ragmark.embed.st_local import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(arg)
    raise ValueError(f"unknown embedder spec: {spec!r} (use fake[:dim], bge-m3 or st:<model>)")
