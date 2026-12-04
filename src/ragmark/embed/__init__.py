"""Embedders behind one interface.

``fake`` is deterministic and offline; ``bge-m3`` runs locally.
"""

from ragmark.embed.base import Embedder, make_embedder
from ragmark.embed.fake import FakeEmbedder

__all__ = ["Embedder", "FakeEmbedder", "make_embedder"]
