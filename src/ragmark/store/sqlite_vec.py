"""SQLite backend: FTS5 for BM25 and sqlite-vec (``vec0``, cosine) for vectors.

One file holds documents, chunks, the full-text index and the vector index. The
``chunks.rowid`` is the join key for both indexes.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import sqlite_vec

from ragmark.models import Chunk, Document, SearchHit
from ragmark.store.base import EmbedderMismatchError

SCHEMA_VERSION = "1"
VEC0_MAX_K = 4096  # sqlite-vec rejects larger KNN k
_TOKEN = re.compile(r"\w+", re.UNICODE)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    format TEXT NOT NULL,
    title TEXT,
    text TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS chunks (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='rowid', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
END;
"""


def fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query: every word quoted, joined with OR."""
    words = dict.fromkeys(t.lower() for t in _TOKEN.findall(text))
    return " OR ".join(f'"{w}"' for w in words)


class SQLiteVecStore:
    """Store in one SQLite file.

    ``embedder_spec`` and ``dim`` are recorded on first use; opening the same file
    later with a different embedder raises :class:`EmbedderMismatchError`. Pass
    ``None`` for both to open an existing index with whatever it was built with.
    """

    def __init__(
        self,
        path: str | Path,
        embedder_spec: str | None = None,
        dim: int | None = None,
    ) -> None:
        self.path = str(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.enable_load_extension(True)
        sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(_SCHEMA)
        self._init_meta(embedder_spec, dim)

    def _init_meta(self, spec: str | None, dim: int | None) -> None:
        meta = self.meta()
        if "embedder" in meta:
            if spec is not None and spec != meta["embedder"]:
                raise EmbedderMismatchError(
                    f"index {self.path} was built with {meta['embedder']!r}, not {spec!r}"
                )
            if dim is not None and dim != int(meta["dim"]):
                raise EmbedderMismatchError(
                    f"index {self.path} has dim {meta['dim']}, embedder gives {dim}"
                )
            return
        if spec is None or dim is None:
            raise ValueError(f"{self.path} is a new index: embedder_spec and dim are required")
        with self.conn:
            self.conn.executemany(
                "INSERT INTO meta(key, value) VALUES (?, ?)",
                [("schema", SCHEMA_VERSION), ("embedder", spec), ("dim", str(dim))],
            )
            self.conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING "
                f"vec0(embedding float[{int(dim)}] distance_metric=cosine)"
            )

    def meta(self) -> dict[str, str]:
        return {k: v for k, v in self.conn.execute("SELECT key, value FROM meta")}

    @property
    def embedder_spec(self) -> str:
        return self.meta()["embedder"]

    @property
    def dim(self) -> int:
        return int(self.meta()["dim"])

    def set_meta(self, key: str, value: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # -- writes ---------------------------------------------------------------

    def _delete_document(self, doc_id: str) -> None:
        rowids = [
            r for (r,) in self.conn.execute("SELECT rowid FROM chunks WHERE doc_id = ?", (doc_id,))
        ]
        self.conn.executemany("DELETE FROM vec_chunks WHERE rowid = ?", [(r,) for r in rowids])
        self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def upsert_document(
        self, doc: Document, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        dim = self.dim
        for vec in embeddings:
            if len(vec) != dim:
                raise EmbedderMismatchError(f"embedding has dim {len(vec)}, index expects {dim}")
        with self.conn:
            self._delete_document(doc.id)
            self.conn.execute(
                "INSERT INTO documents(id, source, format, title, text, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (doc.id, doc.source, doc.format, doc.title, doc.text, json.dumps(doc.metadata)),
            )
            for chunk, vec in zip(chunks, embeddings, strict=True):
                cur = self.conn.execute(
                    "INSERT INTO chunks(id, doc_id, idx, text, metadata) VALUES (?, ?, ?, ?, ?)",
                    (chunk.id, chunk.doc_id, chunk.index, chunk.text, json.dumps(chunk.metadata)),
                )
                self.conn.execute(
                    "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                    (cur.lastrowid, sqlite_vec.serialize_float32(list(vec))),
                )

    def delete_document(self, doc_id: str) -> None:
        with self.conn:
            self._delete_document(doc_id)

    # -- reads ----------------------------------------------------------------

    def _hits(self, scored: list[tuple[int, float]], method: str) -> list[SearchHit]:
        if not scored:
            return []
        marks = ",".join("?" * len(scored))
        rows: dict[int, tuple[Any, ...]] = {
            row[0]: row
            for row in self.conn.execute(
                "SELECT c.rowid, c.id, c.doc_id, c.idx, c.text, c.metadata, d.source "
                f"FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.rowid IN ({marks})",
                [r for r, _ in scored],
            )
        }
        hits: list[SearchHit] = []
        for rowid, score in scored:
            row = rows.get(rowid)
            if row is None:
                continue
            _, cid, doc_id, idx, text, metadata, source = row
            chunk = Chunk(
                id=cid, doc_id=doc_id, index=idx, text=text, metadata=json.loads(metadata)
            )
            hits.append(SearchHit(chunk=chunk, score=score, source=source, method=method))
        return hits

    def search_vector(self, query_vector: Sequence[float], k: int = 5) -> list[SearchHit]:
        """KNN by cosine distance; ``score = 1 - distance`` (1 is identical)."""
        if k <= 0:
            return []
        k = min(k, VEC0_MAX_K)
        if len(query_vector) != self.dim:
            raise EmbedderMismatchError(
                f"query has dim {len(query_vector)}, index expects {self.dim}"
            )
        rows = self.conn.execute(
            "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ? "
            "ORDER BY distance",
            (sqlite_vec.serialize_float32(list(query_vector)), k),
        ).fetchall()
        return self._hits([(r, 1.0 - float(d)) for r, d in rows], "vector")

    def search_bm25(self, query: str, k: int = 5) -> list[SearchHit]:
        """FTS5 BM25; SQLite returns lower-is-better, so ``score = -bm25``."""
        match = fts_query(query)
        if not match or k <= 0:
            return []
        rows = self.conn.execute(
            "SELECT rowid, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? "
            "ORDER BY s LIMIT ?",
            (match, k),
        ).fetchall()
        return self._hits([(r, -float(s)) for r, s in rows], "bm25")

    def get_document(self, doc_id: str) -> Document | None:
        row = self.conn.execute(
            "SELECT id, source, text, format, title, metadata FROM documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if row is None:
            return None
        return Document(
            id=row[0],
            source=row[1],
            text=row[2],
            format=row[3],
            title=row[4],
            metadata=json.loads(row[5]),
        )

    def list_documents(self) -> list[Document]:
        ids = [r for (r,) in self.conn.execute("SELECT id FROM documents ORDER BY source, id")]
        return [d for d in (self.get_document(i) for i in ids) if d is not None]

    def count_documents(self) -> int:
        return int(self.conn.execute("SELECT count(*) FROM documents").fetchone()[0])

    def count_chunks(self) -> int:
        return int(self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0])

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
