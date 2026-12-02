"""Persistent SQLite-backed vector storage for the local RAG workflow."""
from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any


class SQLiteVectorStore:
    """A small persistent vector store using exact cosine similarity.

    This implementation is intended for local projects and small/medium
    collections. It performs an exact scan and is not a replacement for a
    distributed ANN database at large scale.
    """

    def __init__(self, database_path: str | Path = "data/vectors.sqlite3") -> None:
        self.database_path = Path(database_path)
        self._connection: sqlite3.Connection | None = None

    def connect(self) -> None:
        """Open the database and create its schema if necessary."""
        if self._connection is not None:
            return
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.database_path))
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS collections (
                name TEXT PRIMARY KEY,
                dimension INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS vectors (
                collection_name TEXT NOT NULL,
                id TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                PRIMARY KEY (collection_name, id),
                FOREIGN KEY (collection_name) REFERENCES collections(name)
                    ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_vectors_collection "
            "ON vectors(collection_name)"
        )
        connection.commit()
        self._connection = connection

    def close(self) -> None:
        """Close the database connection."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def _db(self) -> sqlite3.Connection:
        self.connect()
        assert self._connection is not None
        return self._connection

    @staticmethod
    def _validated_vector(vector: Sequence[float]) -> list[float]:
        if not vector:
            raise ValueError("Embedding vectors must not be empty")
        values = [float(value) for value in vector]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Embedding vectors must contain only finite numbers")
        return values

    def upsert(self, collection: str, records: Sequence[dict[str, Any]]) -> int:
        """Insert or replace records and return the number written."""
        if not collection.strip():
            raise ValueError("collection must not be empty")
        if not records:
            return 0

        prepared = []
        dimensions = set()
        for record in records:
            record_id = str(record.get("id", "")).strip()
            if not record_id:
                raise ValueError("Every vector record must have a non-empty id")
            vector = self._validated_vector(record.get("vector", []))
            dimensions.add(len(vector))
            payload = record.get("payload", {})
            metadata = record.get("metadata", {})
            prepared.append(
                (
                    collection,
                    record_id,
                    json.dumps(vector, separators=(",", ":"), allow_nan=False),
                    json.dumps(payload, ensure_ascii=False, allow_nan=False),
                    json.dumps(metadata, ensure_ascii=False, allow_nan=False),
                )
            )

        if len(dimensions) != 1:
            raise ValueError("All vectors in a batch must have the same dimension")
        dimension = dimensions.pop()
        db = self._db()
        with db:
            row = db.execute(
                "SELECT dimension FROM collections WHERE name = ?", (collection,)
            ).fetchone()
            if row is None:
                db.execute(
                    "INSERT INTO collections(name, dimension) VALUES (?, ?)",
                    (collection, dimension),
                )
            elif row["dimension"] != dimension:
                raise ValueError(
                    f"Collection '{collection}' expects {row['dimension']} dimensions, "
                    f"received {dimension}"
                )
            db.executemany(
                """
                INSERT INTO vectors(
                    collection_name, id, vector_json, payload_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(collection_name, id) DO UPDATE SET
                    vector_json = excluded.vector_json,
                    payload_json = excluded.payload_json,
                    metadata_json = excluded.metadata_json
                """,
                prepared,
            )
        return len(prepared)

    def search(
        self,
        collection: str,
        query_vector: Sequence[float],
        top_k: int = 5,
        score_threshold: float = -1.0,
    ) -> list[dict[str, Any]]:
        """Return the top-k records ranked by cosine similarity."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query = self._validated_vector(query_vector)
        db = self._db()
        collection_row = db.execute(
            "SELECT dimension FROM collections WHERE name = ?", (collection,)
        ).fetchone()
        if collection_row is None:
            return []
        if collection_row["dimension"] != len(query):
            raise ValueError(
                f"Query has {len(query)} dimensions; collection "
                f"'{collection}' expects {collection_row['dimension']}"
            )

        query_norm = math.sqrt(sum(value * value for value in query))
        if query_norm == 0:
            raise ValueError("Query embedding must not be a zero vector")

        rows = db.execute(
            """
            SELECT id, vector_json, payload_json, metadata_json
            FROM vectors WHERE collection_name = ?
            """,
            (collection,),
        ).fetchall()

        results = []
        for row in rows:
            vector = json.loads(row["vector_json"])
            vector_norm = math.sqrt(sum(value * value for value in vector))
            if vector_norm == 0:
                score = 0.0
            else:
                dot = sum(left * right for left, right in zip(query, vector, strict=True))
                score = dot / (query_norm * vector_norm)
            if score >= score_threshold:
                results.append(
                    {
                        "id": row["id"],
                        "score": float(score),
                        "vector": vector,
                        "payload": json.loads(row["payload_json"]),
                        "metadata": json.loads(row["metadata_json"]),
                    }
                )

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]

    def delete(self, collection: str, ids: Sequence[str]) -> int:
        """Delete records by id and return the number removed."""
        if not ids:
            return 0
        db = self._db()
        with db:
            cursor = db.executemany(
                "DELETE FROM vectors WHERE collection_name = ? AND id = ?",
                [(collection, str(record_id)) for record_id in ids],
            )
        return cursor.rowcount

    def count(self, collection: str) -> int:
        """Return the number of records in a collection."""
        row = self._db().execute(
            "SELECT COUNT(*) AS count FROM vectors WHERE collection_name = ?",
            (collection,),
        ).fetchone()
        return int(row["count"])

    def list_collections(self) -> list[str]:
        """List known collection names."""
        rows = self._db().execute(
            "SELECT name FROM collections ORDER BY name"
        ).fetchall()
        return [str(row["name"]) for row in rows]
