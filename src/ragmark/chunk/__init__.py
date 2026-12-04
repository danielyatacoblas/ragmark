"""Chunkers: fixed window, recursive separators and Markdown-heading aware.

Sizes are measured in characters, not tokens: deterministic and tokenizer-free.
As a rule of thumb, 1 token is about 4 characters of English or Spanish text.
"""

from ragmark.chunk.base import Chunker, chunk_documents
from ragmark.chunk.config import ChunkConfig, build_chunker, load_chunk_config
from ragmark.chunk.fixed import FixedChunker
from ragmark.chunk.heading import HeadingChunker
from ragmark.chunk.recursive import RecursiveChunker

__all__ = [
    "ChunkConfig",
    "Chunker",
    "FixedChunker",
    "HeadingChunker",
    "RecursiveChunker",
    "build_chunker",
    "chunk_documents",
    "load_chunk_config",
]
