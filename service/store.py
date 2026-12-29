"""SQLite store that maps your string ids and metadata to the index's integer ids.

The C index only knows integer ids in insertion order (0, 1, 2, ...). Users want ids like
"doc-42#chunk-3" plus metadata to filter on. Each live vector has exactly one row here:

    items(internal_id INTEGER PRIMARY KEY, external_id TEXT UNIQUE, metadata TEXT JSON)

A deleted vector has no row, so "has a row" == "is live". On startup the service reconciles
the index with this table (see app.py), which keeps the two consistent after a crash.
"""
import json
import re
import sqlite3
import threading

# Filter keys go into a JSON path inside SQL, so allow only plain names (no injection).
_KEY = re.compile(r"^[A-Za-z0-9_]{1,64}$")


class Store:
    def __init__(self, path):
        # One connection shared by FastAPI's worker threads, guarded by one lock.
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._db:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("""CREATE TABLE IF NOT EXISTS items (
                                    internal_id INTEGER PRIMARY KEY,
                                    external_id TEXT UNIQUE NOT NULL,
                                    metadata    TEXT NOT NULL)""")

    def get_internal(self, external_id):
        with self._lock:
            row = self._db.execute("SELECT internal_id FROM items WHERE external_id = ?",
                                   (external_id,)).fetchone()
        return row[0] if row else None

    def put(self, internal_id, external_id, metadata):
        """Insert or replace the row for external_id (an upsert moves it to a new internal id)."""
        with self._lock, self._db:
            self._db.execute("DELETE FROM items WHERE external_id = ?", (external_id,))
            self._db.execute("INSERT INTO items VALUES (?, ?, ?)",
                             (int(internal_id), external_id, json.dumps(metadata)))

    def remove(self, external_id):
        """Delete the row; returns its internal id, or None if unknown."""
        with self._lock, self._db:
            row = self._db.execute("SELECT internal_id FROM items WHERE external_id = ?",
                                   (external_id,)).fetchone()
            if row:
                self._db.execute("DELETE FROM items WHERE external_id = ?", (external_id,))
        return row[0] if row else None

    def lookup(self, internal_ids):
        """internal_id -> (external_id, metadata dict) for the given ids that still exist."""
        ids = [int(i) for i in internal_ids if i >= 0]
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._db.execute(
                f"SELECT internal_id, external_id, metadata FROM items WHERE internal_id IN ({marks})",
                ids).fetchall()
        return {r[0]: (r[1], json.loads(r[2])) for r in rows}

    def matching(self, filters):
        """Internal ids whose metadata equals every key/value in filters, e.g. {"source": "wiki"}."""
        where, args = [], []
        for key, value in filters.items():
            if not _KEY.match(key):
                raise ValueError(f"filter key must be letters, digits or _ (got {key!r})")
            where.append(f"json_extract(metadata, '$.{key}') = ?")
            args.append(json.dumps(value) if isinstance(value, (dict, list)) else value)
        sql = "SELECT internal_id FROM items" + (" WHERE " + " AND ".join(where) if where else "")
        with self._lock:
            return [r[0] for r in self._db.execute(sql, args)]

    def all_internal_ids(self):
        with self._lock:
            return [r[0] for r in self._db.execute("SELECT internal_id FROM items")]

    def drop_from(self, first_missing):
        """Remove rows whose vector is not in the index (internal_id >= index size)."""
        with self._lock, self._db:
            cur = self._db.execute("DELETE FROM items WHERE internal_id >= ?", (int(first_missing),))
        return cur.rowcount

    def count(self):
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM items").fetchone()[0]

    def close(self):
        with self._lock:
            self._db.close()
