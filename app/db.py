"""SQLite-backed progress and annotation-version store.

Durability rule: the training side confirms a batch only after its
checkpoint is written. Confirmations are committed in a short transaction,
so after a restart the service resumes at exactly the first unconfirmed
batch. The image bytes are never stored: they are rebuilt
deterministically from (seed, image set, batch index, session-pinned
annotation version).

Published annotation sets are immutable rows in ``annotation_versions``; a
detection session pins one version number at creation and never follows
later publishes.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id          TEXT PRIMARY KEY,
    seed                INTEGER NOT NULL,
    batch_size          INTEGER NOT NULL,
    manifest            TEXT NOT NULL,
    next_batch          INTEGER NOT NULL DEFAULT 0,
    total_batches       INTEGER NOT NULL,
    mode                TEXT NOT NULL DEFAULT 'crop',
    annotation_version  INTEGER,
    created_at          TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS confirmations (
    session_id  TEXT NOT NULL,
    batch_idx   INTEGER NOT NULL,
    confirmed_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (session_id, batch_idx),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
CREATE TABLE IF NOT EXISTS annotation_versions (
    version         INTEGER PRIMARY KEY,
    content_sha256  TEXT NOT NULL,
    document        TEXT NOT NULL,
    file_count      INTEGER NOT NULL,
    box_count       INTEGER NOT NULL,
    note            TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

# Columns added after the original release; applied to pre-existing DBs so
# an upgraded container volume keeps its sessions and resume cursors.
SESSION_MIGRATIONS = [
    ("mode", "ALTER TABLE sessions ADD COLUMN mode TEXT NOT NULL DEFAULT 'crop'"),
    ("annotation_version", "ALTER TABLE sessions ADD COLUMN annotation_version INTEGER"),
]


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(db_path), check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._migrate_sessions()

    def _migrate_sessions(self) -> None:
        columns = {
            row["name"] for row in self._conn.execute("PRAGMA table_info(sessions)")
        }
        for name, ddl in SESSION_MIGRATIONS:
            if name not in columns:
                self._conn.execute(ddl)

    def create_session(
        self,
        session_id: str,
        seed: int,
        batch_size: int,
        manifest: str,
        total_batches: int,
        mode: str = "crop",
        annotation_version: int | None = None,
    ) -> bool:
        """Insert a session. Returns False if it already exists (idempotent)."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO sessions"
                "(session_id, seed, batch_size, manifest, next_batch, "
                " total_batches, mode, annotation_version)"
                " VALUES (?, ?, ?, ?, 0, ?, ?, ?)",
                (
                    session_id, seed, batch_size, manifest, total_batches,
                    mode, annotation_version,
                ),
            )
            return cur.rowcount > 0

    def get_session(self, session_id: str) -> sqlite3.Row | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            )
            return cur.fetchone()

    def list_sessions(self) -> list[sqlite3.Row]:
        with self._lock:
            return list(
                self._conn.execute(
                    "SELECT * FROM sessions ORDER BY created_at, session_id"
                )
            )

    def confirm_batch(self, session_id: str, batch_idx: int) -> tuple[str, int]:
        """Record a confirmation and advance the cursor.

        Returns (status, new_next_batch).
        status is one of:
          * ``ok``       - newly confirmed, cursor advanced (possibly to end);
          * ``duplicate``- batch already confirmed, cursor untouched;
          * ``gap``      - cannot confirm a batch beyond the next one
                            (would skip unconfirmed batches), cursor untouched;
          * ``unknown``  - no such session.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT next_batch, total_batches FROM sessions"
                " WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return "unknown", -1
            next_batch = row["next_batch"]
            total = row["total_batches"]

            if batch_idx < next_batch:
                # Already confirmed. Repeated confirmations must never skip
                # batches: return the same cursor the caller already knew.
                return "duplicate", next_batch
            if batch_idx > next_batch or batch_idx >= total:
                return "gap", next_batch

            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT OR IGNORE INTO confirmations(session_id, batch_idx)"
                    " VALUES (?, ?)",
                    (session_id, batch_idx),
                )
                self._conn.execute(
                    "UPDATE sessions SET next_batch = ? WHERE session_id = ?",
                    (batch_idx + 1, session_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return "ok", batch_idx + 1

    # ------------------------------------------------- annotation versions

    def publish_annotation_version(
        self,
        document_json: str,
        content_sha256: str,
        file_count: int,
        box_count: int,
        note: str | None = None,
    ) -> int:
        """Persist a validated annotation set as the next immutable version.

        Version numbers are monotonic per database and assigned inside a
        write transaction so concurrent publishes never reuse a number.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT COALESCE(MAX(version), 0) + 1 AS next_version"
                    " FROM annotation_versions"
                ).fetchone()
                version = int(row["next_version"])
                self._conn.execute(
                    "INSERT INTO annotation_versions"
                    "(version, content_sha256, document, file_count, box_count, note)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (version, content_sha256, document_json, file_count,
                     box_count, note),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return version

    def get_annotation_version(self, version: int) -> sqlite3.Row | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM annotation_versions WHERE version = ?", (version,)
            )
            return cur.fetchone()

    def latest_annotation_version(self) -> sqlite3.Row | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM annotation_versions ORDER BY version DESC LIMIT 1"
            )
            return cur.fetchone()

    def list_annotation_versions(self) -> list[sqlite3.Row]:
        with self._lock:
            return list(
                self._conn.execute(
                    "SELECT version, content_sha256, file_count, box_count, note,"
                    " created_at FROM annotation_versions"
                    " ORDER BY version"
                )
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
