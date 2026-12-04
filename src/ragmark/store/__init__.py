"""Storage backends behind one interface. v0.1: SQLite (FTS5 + sqlite-vec)."""

from ragmark.store.base import EmbedderMismatchError, Store
from ragmark.store.sqlite_vec import SQLiteVecStore

__all__ = ["EmbedderMismatchError", "SQLiteVecStore", "Store"]
