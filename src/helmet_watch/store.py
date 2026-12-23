from __future__ import annotations

import csv
import io
import sqlite3
import threading
from pathlib import Path

from .types import ViolationEvent

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id INTEGER NOT NULL,
    frame_index INTEGER NOT NULL,
    timestamp_s REAL NOT NULL,
    confidence REAL NOT NULL,
    votes_no_helmet INTEGER NOT NULL,
    votes_total INTEGER NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    evidence_path TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events (timestamp_s);
"""

_COLUMNS = (
    "id, track_id, frame_index, timestamp_s, confidence, "
    "votes_no_helmet, votes_total, x1, y1, x2, y2, evidence_path"
)


def _csv_safe(value: str) -> str:
    """Neutralise spreadsheet formula injection in exported text cells."""
    if value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


class EventStore:
    """SQLite storage for confirmed violation events.

    One row per violator, written at confirmation time. The pipeline never
    writes per-frame rows, so the table stays small and every row means
    something a human can review. A lock guards the connection because
    FastAPI serves sync endpoints from a thread pool.
    """

    def __init__(self, db_path: str | Path = "data/events.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)

    def add(self, event: ViolationEvent) -> int:
        x1, y1, x2, y2 = event.bbox
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO events (track_id, frame_index, timestamp_s, "
                "confidence, votes_no_helmet, votes_total, x1, y1, x2, y2, "
                "evidence_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event.track_id,
                    event.frame_index,
                    event.timestamp_s,
                    event.confidence,
                    event.votes_no_helmet,
                    event.votes_total,
                    x1,
                    y1,
                    x2,
                    y2,
                    event.evidence_path,
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def list_events(
        self,
        limit: int = 100,
        offset: int = 0,
        min_confidence: float | None = None,
        since_s: float | None = None,
        until_s: float | None = None,
    ) -> list[dict]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if offset < 0:
            raise ValueError("offset must not be negative")
        clauses = []
        params: list = []
        if min_confidence is not None:
            clauses.append("confidence >= ?")
            params.append(min_confidence)
        if since_s is not None:
            clauses.append("timestamp_s >= ?")
            params.append(since_s)
        if until_s is not None:
            clauses.append("timestamp_s <= ?")
            params.append(until_s)
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM events {where}"
                "ORDER BY timestamp_s, id LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS total, "
                "COALESCE(AVG(confidence), 0) AS avg_confidence, "
                "MIN(timestamp_s) AS first_at, MAX(timestamp_s) AS last_at "
                "FROM events"
            ).fetchone()
            per_hour = self._conn.execute(
                "SELECT CAST(timestamp_s / 3600 AS INTEGER) AS hour, "
                "COUNT(*) AS count FROM events GROUP BY hour ORDER BY hour"
            ).fetchall()
        return {
            "total_events": row["total"],
            "avg_confidence": round(row["avg_confidence"], 4),
            "first_event_s": row["first_at"],
            "last_event_s": row["last_at"],
            "events_per_hour": [
                {"hour": r["hour"], "count": r["count"]} for r in per_hour
            ],
        }

    def export_csv(
        self,
        min_confidence: float | None = None,
        since_s: float | None = None,
        until_s: float | None = None,
    ) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "id", "track_id", "frame_index", "timestamp_s", "confidence",
                "votes_no_helmet", "votes_total", "x1", "y1", "x2", "y2",
                "evidence_path",
            ]
        )
        events = self.list_events(
            limit=100_000,
            min_confidence=min_confidence,
            since_s=since_s,
            until_s=until_s,
        )
        for event in events:
            writer.writerow(
                [
                    event["id"], event["track_id"], event["frame_index"],
                    event["timestamp_s"], event["confidence"],
                    event["votes_no_helmet"], event["votes_total"],
                    event["x1"], event["y1"], event["x2"], event["y2"],
                    _csv_safe(event["evidence_path"] or ""),
                ]
            )
        return buffer.getvalue()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
