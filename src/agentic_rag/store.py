"""Every database query. One PostgreSQL holds the documents, the vectors and the keyword index."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .documents import Chunk
from .models import Embedder

Collections = Sequence[str] | None  # None means every collection


class WrongModel(RuntimeError):
    """The stored vectors were made by another embedding model."""


@dataclass(frozen=True)
class Passage:
    id: int
    source: str
    title: str
    heading: str
    text: str

    @property
    def label(self) -> str:
        return " > ".join(p for p in (self.title, self.heading) if p)

    @property
    def full(self) -> str:
        return f"{self.label}\n{self.text}"


# Okapi BM25. PostgreSQL's own ts_rank ignores how rare a word is, which matters most for long questions.
BM25 = """
WITH stats AS (
  SELECT count(*)::float AS n, avg(words)::float AS mean FROM chunks
  WHERE %(all)s OR collection = ANY(%(collections)s)),
hits AS (
  SELECT t.chunk_id, t.uses, c.words, count(*) OVER (PARTITION BY t.lexeme) AS holders
  FROM unnest(to_tsvector('english', %(query)s)) q JOIN terms t USING (lexeme) JOIN chunks c ON c.id = t.chunk_id
  WHERE %(all)s OR c.collection = ANY(%(collections)s))
SELECT chunk_id AS id FROM hits, stats GROUP BY chunk_id
ORDER BY sum(ln(1 + (n - holders + 0.5) / (holders + 0.5)) * uses * 2.2
             / (uses + 1.2 * (0.25 + 0.75 * words / mean))) DESC, chunk_id
LIMIT %(limit)s"""

NEAREST = """
SELECT id FROM chunks WHERE %(all)s OR collection = ANY(%(collections)s)
ORDER BY embedding <=> %(vector)s::vector LIMIT %(limit)s"""


class Store:
    def __init__(self, url: str, size: int = 8) -> None:
        self.pool: ConnectionPool[Any] = ConnectionPool(
            url, min_size=1, max_size=size, open=False, kwargs={"row_factory": dict_row, "client_encoding": "utf8"}
        )

    def open(self, embedder: Embedder) -> None:
        self.pool.open(wait=True, timeout=60)
        schema = files("agentic_rag").joinpath("schema.sql").read_text()
        with self.pool.connection() as conn:
            # Two replicas starting together must not race on CREATE TABLE.
            conn.execute("SELECT pg_advisory_xact_lock(7241002)")
            conn.execute(schema.replace("{dimensions}", str(embedder.dimensions)).encode())
            conn.execute("INSERT INTO settings VALUES ('embedding_model', %s) ON CONFLICT DO NOTHING", (embedder.name,))
            row = conn.execute("SELECT value FROM settings WHERE key = 'embedding_model'").fetchone()
        if row["value"] != embedder.name:
            raise WrongModel(
                f"the vectors in this database were made by {row['value']}, not {embedder.name}. Use that model, "
                "or load the documents into an empty database"
            )

    def close(self) -> None:
        self.pool.close()

    def ping(self) -> None:
        with self.pool.connection(timeout=3) as conn:
            conn.execute("SELECT 1")

    def has(self, collection: str, source: str, text: str) -> bool:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM documents WHERE (collection, source, body_hash) = (%s, %s, %s)",
                (collection, source, _hash(text)),
            ).fetchone()
        return row is not None

    def put(
        self, collection: str, source: str, title: str, text: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> int:
        """Adds a document, or replaces the old version in one transaction. A reader never sees half of one."""
        with self.pool.connection() as conn:
            # Two writers of the same document take turns.
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"{collection}\n{source}",))
            conn.execute("DELETE FROM documents WHERE collection = %s AND source = %s", (collection, source))
            row = conn.execute(
                """INSERT INTO documents (collection, source, title, body_hash) VALUES (%s, %s, %s, %s)
                   RETURNING id""",
                (collection, source, title, _hash(text)),
            ).fetchone()
            document: int = row["id"]
            with conn.cursor() as cursor:
                cursor.executemany(
                    """WITH doc AS (SELECT to_tsvector('english', %(full)s) AS v),
                       new AS (
                         INSERT INTO chunks (document_id, collection, position, heading, body, words, embedding)
                         SELECT %(document)s, %(collection)s, %(position)s, %(heading)s, %(body)s,
                                (SELECT coalesce(sum(cardinality(positions)), 0) FROM unnest(v)), %(vector)s::vector
                         FROM doc RETURNING id)
                       INSERT INTO terms SELECT u.lexeme, new.id, cardinality(u.positions)
                       FROM new, doc, unnest(doc.v) u""",
                    [
                        {
                            "document": document,
                            "collection": collection,
                            "position": i,
                            "heading": c.heading,
                            "body": c.body,
                            "full": f"{title}\n{c.heading}\n{c.body}",
                            "vector": str(v),
                        }
                        for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
                    ],
                )
        return document

    def delete(self, document_id: int) -> bool:
        with self.pool.connection() as conn:
            return bool(conn.execute("DELETE FROM documents WHERE id = %s", (document_id,)).rowcount)

    def documents(self, collections: Collections) -> list[dict[str, Any]]:
        with self.pool.connection() as conn:
            rows: list[dict[str, Any]] = conn.execute(
                """SELECT d.id, d.collection, d.source, d.title, d.updated_at, count(c.id) AS chunks
                   FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                   WHERE %(all)s OR d.collection = ANY(%(collections)s) GROUP BY d.id ORDER BY d.collection, d.source
                   LIMIT 1000""",
                _scope(collections),
            ).fetchall()
        return rows

    def nearest(self, vector: list[float], collections: Collections, limit: int) -> list[int]:
        with self.pool.connection() as conn:
            # Keep scanning until enough rows pass the collection filter.
            conn.execute("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)")
            conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(100, 2 * limit)),))
            rows = conn.execute(NEAREST, _scope(collections) | {"vector": str(vector), "limit": limit}).fetchall()
        return [r["id"] for r in rows]

    def keywords(self, query: str, collections: Collections, limit: int) -> list[int]:
        with self.pool.connection() as conn:
            rows = conn.execute(BM25, _scope(collections) | {"query": query, "limit": limit}).fetchall()
        return [r["id"] for r in rows]

    def passages(self, ids: Sequence[int]) -> list[Passage]:
        """In the order asked for. A chunk that was deleted meanwhile is left out."""
        with self.pool.connection() as conn:
            rows = conn.execute(
                """SELECT c.id, d.source, d.title, c.heading, c.body AS text
                   FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY(%s)""",
                (list(ids),),
            ).fetchall()
        found = {r["id"]: Passage(**r) for r in rows}
        return [found[i] for i in ids if i in found]


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _scope(collections: Collections) -> dict[str, Any]:
    return {"all": collections is None, "collections": list(collections or [])}
