"""Postgres backend: pgvector (HNSW, cosine) for vectors and ``tsvector`` for lexical search.

Lexical search here is NOT BM25. It ranks with ``ts_rank_cd`` (cover density) over a
generated ``tsvector`` column (config ``simple``, lowercased, common Latin accents folded),
matching any query word (OR). SQLite uses FTS5 ``bm25()``, so the two backends give
different lexical scores and rankings; hits from this store carry
``method="pg_ts_rank_cd"`` so benchmarks report which variant ran. The method keeps the
name ``search_bm25`` only to satisfy the :class:`~ragmark.store.base.Store` interface.

Needs the ``pg`` extra (``uv sync --extra pg``) and a database where
``CREATE EXTENSION vector`` is allowed. Vectors are sent as text literals ``'[...]'``,
so the ``pgvector`` Python package is not required.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, LiteralString, Self

from ragmark.models import Chunk, Document, SearchHit
from ragmark.store.base import EmbedderMismatchError

if TYPE_CHECKING:
    import psycopg
    from psycopg import sql

SCHEMA_VERSION = "1"
LEXICAL_METHOD = "pg_ts_rank_cd"
HNSW_MAX_DIM = 2000  # pgvector limit for HNSW on the `vector` type
MAX_K = 1000  # hnsw.ef_search upper bound; an HNSW scan returns at most ef_search rows
_PREFIX = re.compile(r"^[a-z_][a-z0-9_]{0,40}$")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)  # \w without "_", which the ts parser splits on

# Same fold on both sides: SQL translate() in the generated column, str.translate in Python.
_ACCENTED = "áàäâãéèëêíìïîóòöôõúùüûñçÁÀÄÂÃÉÈËÊÍÌÏÎÓÒÖÔÕÚÙÜÛÑÇ"
_PLAIN = "aaaaaeeeeiiiiooooouuuuncaaaaaeeeeiiiiooooouuuunc"
_FOLD = str.maketrans(_ACCENTED, _PLAIN)


def fold(text: str) -> str:
    return text.lower().translate(_FOLD)


def ts_query(text: str) -> str:
    """Turn free text into a safe ``to_tsquery`` string: quoted words joined with ``|``.

    Words come from ``[^\\W_]+`` so they never contain quotes, backslashes or operators.
    """
    words = dict.fromkeys(fold(t) for t in _WORD.findall(text))
    return " | ".join(f"'{w}'" for w in words)


def vector_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def _connect(dsn: str) -> psycopg.Connection[tuple[Any, ...]]:
    try:
        import psycopg
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "PgVectorStore needs psycopg 3. Install the extra: uv sync --extra pg"
        ) from exc
    return psycopg.connect(dsn, autocommit=True)


class PgVectorStore:
    """Store in Postgres with pgvector.

    Same API and embedder rules as :class:`~ragmark.store.sqlite_vec.SQLiteVecStore`:
    ``embedder_spec`` and ``dim`` are recorded on first use, a different embedder later
    raises :class:`EmbedderMismatchError`, and ``None`` for both opens an existing index.
    ``table_prefix`` names the tables (``<prefix>meta``, ``<prefix>documents``,
    ``<prefix>chunks``) so several indexes, or tests, can share one database.
    """

    def __init__(
        self,
        dsn: str,
        embedder_spec: str | None = None,
        dim: int | None = None,
        *,
        table_prefix: str = "ragmark_",
    ) -> None:
        if not _PREFIX.match(table_prefix):
            raise ValueError(f"table_prefix must match {_PREFIX.pattern}, got {table_prefix!r}")
        self.table_prefix = table_prefix
        self.conn = _connect(dsn)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self._exec("CREATE TABLE IF NOT EXISTS {meta} (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._exec(
            "CREATE TABLE IF NOT EXISTS {documents} ("
            " id TEXT PRIMARY KEY, source TEXT NOT NULL, format TEXT NOT NULL, title TEXT,"
            " text TEXT NOT NULL, metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb)"
        )
        self._init_meta(embedder_spec, dim)

    # -- sql helpers ------------------------------------------------------------

    def _sql(self, template: LiteralString, **extra: sql.Composable) -> sql.Composed:
        from psycopg import sql

        p = self.table_prefix
        return sql.SQL(template).format(
            meta=sql.Identifier(f"{p}meta"),
            documents=sql.Identifier(f"{p}documents"),
            chunks=sql.Identifier(f"{p}chunks"),
            chunks_doc=sql.Identifier(f"{p}chunks_doc"),
            chunks_tsv=sql.Identifier(f"{p}chunks_tsv"),
            chunks_hnsw=sql.Identifier(f"{p}chunks_hnsw"),
            accented=sql.Literal(_ACCENTED),
            plain=sql.Literal(_PLAIN),
            **extra,
        )

    def _exec(
        self, template: LiteralString, params: Sequence[Any] | Mapping[str, Any] | None = None
    ) -> Any:
        return self.conn.execute(self._sql(template), params)

    def _init_meta(self, spec: str | None, dim: int | None) -> None:
        meta = self.meta()
        if "embedder" in meta:
            if spec is not None and spec != meta["embedder"]:
                raise EmbedderMismatchError(
                    f"index {self.table_prefix!r} was built with {meta['embedder']!r}, not {spec!r}"
                )
            if dim is not None and dim != int(meta["dim"]):
                raise EmbedderMismatchError(
                    f"index {self.table_prefix!r} has dim {meta['dim']}, embedder gives {dim}"
                )
            return
        if spec is None or dim is None:
            raise ValueError(
                f"{self.table_prefix!r} is a new index: embedder_spec and dim are required"
            )
        from psycopg import sql

        with self.conn.transaction():
            for key, value in (("schema", SCHEMA_VERSION), ("embedder", spec), ("dim", str(dim))):
                self._exec("INSERT INTO {meta}(key, value) VALUES (%s, %s)", (key, value))
            self.conn.execute(
                self._sql(
                    "CREATE TABLE IF NOT EXISTS {chunks} ("
                    " rowid BIGSERIAL PRIMARY KEY,"
                    " id TEXT NOT NULL UNIQUE,"
                    " doc_id TEXT NOT NULL REFERENCES {documents}(id) ON DELETE CASCADE,"
                    " idx INTEGER NOT NULL,"
                    " text TEXT NOT NULL,"
                    " metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,"
                    " tsv tsvector GENERATED ALWAYS AS"
                    " (to_tsvector('simple'::regconfig,"
                    " translate(lower(text), {accented}, {plain})))"
                    " STORED,"
                    " embedding vector({dim}) NOT NULL)",
                    dim=sql.Literal(int(dim)),
                )
            )
            self._exec("CREATE INDEX IF NOT EXISTS {chunks_doc} ON {chunks}(doc_id)")
            self._exec("CREATE INDEX IF NOT EXISTS {chunks_tsv} ON {chunks} USING GIN (tsv)")
            if dim <= HNSW_MAX_DIM:
                self._exec(
                    "CREATE INDEX IF NOT EXISTS {chunks_hnsw} ON {chunks}"
                    " USING hnsw (embedding vector_cosine_ops)"
                )

    def meta(self) -> dict[str, str]:
        rows = self._exec("SELECT key, value FROM {meta}").fetchall()
        return {str(k): str(v) for k, v in rows}

    @property
    def embedder_spec(self) -> str:
        return self.meta()["embedder"]

    @property
    def dim(self) -> int:
        return int(self.meta()["dim"])

    def set_meta(self, key: str, value: str) -> None:
        self._exec(
            "INSERT INTO {meta}(key, value) VALUES (%s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # -- writes -------------------------------------------------------------------

    def upsert_document(
        self, doc: Document, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> None:
        from psycopg.types.json import Jsonb

        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        dim = self.dim
        for vec in embeddings:
            if len(vec) != dim:
                raise EmbedderMismatchError(f"embedding has dim {len(vec)}, index expects {dim}")
        with self.conn.transaction():
            self._exec("DELETE FROM {documents} WHERE id = %s", (doc.id,))  # cascades
            self._exec(
                "INSERT INTO {documents}(id, source, format, title, text, metadata) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (doc.id, doc.source, doc.format, doc.title, doc.text, Jsonb(doc.metadata)),
            )
            with self.conn.cursor() as cur:
                cur.executemany(
                    self._sql(
                        "INSERT INTO {chunks}(id, doc_id, idx, text, metadata, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, %s::vector)"
                    ),
                    [
                        (c.id, c.doc_id, c.index, c.text, Jsonb(c.metadata), vector_literal(v))
                        for c, v in zip(chunks, embeddings, strict=True)
                    ],
                )

    def delete_document(self, doc_id: str) -> None:
        self._exec("DELETE FROM {documents} WHERE id = %s", (doc_id,))

    # -- reads --------------------------------------------------------------------

    @staticmethod
    def _hit(row: Sequence[Any], score: float, method: str) -> SearchHit:
        cid, doc_id, idx, text, metadata, source = row[:6]
        chunk = Chunk(id=cid, doc_id=doc_id, index=idx, text=text, metadata=dict(metadata))
        return SearchHit(chunk=chunk, score=score, source=source, method=method)

    def search_vector(self, query_vector: Sequence[float], k: int = 5) -> list[SearchHit]:
        """KNN by cosine distance (HNSW); ``score = 1 - distance`` (1 is identical).

        ``k`` is capped at :data:`MAX_K`; ``hnsw.ef_search`` is raised to ``k`` for the
        query so the approximate scan can return ``k`` rows.
        """
        if k <= 0:
            return []
        k = min(k, MAX_K)
        if len(query_vector) != self.dim:
            raise EmbedderMismatchError(
                f"query has dim {len(query_vector)}, index expects {self.dim}"
            )
        with self.conn.transaction():
            self.conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(40, k)),))
            rows = self._exec(
                "WITH nn AS ("
                " SELECT rowid, embedding <=> %(q)s::vector AS dist FROM {chunks}"
                " ORDER BY embedding <=> %(q)s::vector LIMIT %(k)s)"
                " SELECT c.id, c.doc_id, c.idx, c.text, c.metadata, d.source, nn.dist"
                " FROM nn JOIN {chunks} c ON c.rowid = nn.rowid"
                " JOIN {documents} d ON d.id = c.doc_id ORDER BY nn.dist, c.rowid",
                {"q": vector_literal(query_vector), "k": k},
            ).fetchall()
        return [self._hit(r, 1.0 - float(r[6]), "vector") for r in rows]

    def search_bm25(self, query: str, k: int = 5) -> list[SearchHit]:
        """Lexical search with ``ts_rank_cd`` (NOT BM25); see the module docstring."""
        q = ts_query(query)
        if not q or k <= 0:
            return []
        rows = self._exec(
            "SELECT c.id, c.doc_id, c.idx, c.text, c.metadata, d.source,"
            " ts_rank_cd(c.tsv, q.query) AS s"
            " FROM {chunks} c JOIN {documents} d ON d.id = c.doc_id,"
            " to_tsquery('simple'::regconfig, %s) AS q(query)"
            " WHERE c.tsv @@ q.query ORDER BY s DESC, c.rowid LIMIT %s",
            (q, k),
        ).fetchall()
        return [self._hit(r, float(r[6]), LEXICAL_METHOD) for r in rows]

    def get_document(self, doc_id: str) -> Document | None:
        row = self._exec(
            "SELECT id, source, text, format, title, metadata FROM {documents} WHERE id = %s",
            (doc_id,),
        ).fetchone()
        return None if row is None else self._doc(row)

    @staticmethod
    def _doc(row: Sequence[Any]) -> Document:
        return Document(
            id=row[0],
            source=row[1],
            text=row[2],
            format=row[3],
            title=row[4],
            metadata=dict(row[5]),
        )

    def list_documents(self) -> list[Document]:
        """Every document, ordered by source then id."""
        rows = self._exec(
            "SELECT id, source, text, format, title, metadata FROM {documents} ORDER BY source, id"
        ).fetchall()
        return [self._doc(r) for r in rows]

    def count_documents(self) -> int:
        return int(self._exec("SELECT count(*) FROM {documents}").fetchone()[0])

    def count_chunks(self) -> int:
        return int(self._exec("SELECT count(*) FROM {chunks}").fetchone()[0])

    def drop(self) -> None:
        """Drop this index's tables (all data under ``table_prefix``)."""
        self._exec("DROP TABLE IF EXISTS {chunks}, {documents}, {meta}")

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
