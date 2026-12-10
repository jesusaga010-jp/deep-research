"""A small thread-safe key/value cache on SQLite for API responses."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


def make_key(payload: Any) -> str:
    """Stable SHA-256 key of a JSON-serialisable payload (dict key order does not matter)."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Cache:
    """Namespaced JSON cache. ``read_enabled=False`` forces fresh calls but still writes."""

    def __init__(self, path: str | Path, read_enabled: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.read_enabled = read_enabled
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS kv (ns TEXT, key TEXT, value TEXT, PRIMARY KEY (ns, key))"
        )
        self._conn.commit()

    def get(self, ns: str, key: str) -> Any | None:
        """Return the cached value or None."""
        if not self.read_enabled:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM kv WHERE ns=? AND key=?", (ns, key)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, ns: str, key: str, value: Any) -> None:
        """Store a JSON-serialisable value."""
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO kv VALUES (?,?,?)",
                (ns, key, json.dumps(value, ensure_ascii=False)),
            )
            self._conn.commit()

    def count(self, ns: str | None = None) -> int:
        """Number of entries (optionally in one namespace)."""
        with self._lock:
            if ns is None:
                return self._conn.execute("SELECT COUNT(*) FROM kv").fetchone()[0]
            return self._conn.execute("SELECT COUNT(*) FROM kv WHERE ns=?", (ns,)).fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
