"""Tests for SQLite schema creation, foreign keys, and legacy DB migration."""
from __future__ import annotations

import sqlite3

from videokb import db


def test_schema_creation_and_cascade(tmp_path):
    db_path = tmp_path / "fresh.db"
    conn = db.connect(db_path)

    tables = {
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    assert {"works", "keyframes", "chunks", "segments", "queries", "notes"} <= tables

    cols = {r[1] for r in conn.execute("PRAGMA table_info(works)").fetchall()}
    assert "size_bytes" in cols

    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, status) VALUES ('file', 'a.mp4', 'A', 'done')"
    )
    wid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, text) VALUES (?, 0, 0, 5, 'hi')",
        (wid,),
    )
    conn.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail) VALUES (?, 0, 1.0, 'p', 'd')",
        (wid,),
    )
    conn.commit()

    db.touch(conn, wid, title="Updated")
    row = conn.execute("SELECT title FROM works WHERE id=?", (wid,)).fetchone()
    assert row["title"] == "Updated"

    conn.execute("DELETE FROM works WHERE id=?", (wid,))
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 0
    conn.close()


def test_legacy_db_migration_adds_size_bytes(tmp_path):
    legacy_path = tmp_path / "legacy.db"
    raw = sqlite3.connect(legacy_path)
    raw.execute(
        """CREATE TABLE works (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_type TEXT NOT NULL,
            source_ref TEXT NOT NULL UNIQUE,
            file_path TEXT,
            title TEXT DEFAULT '',
            author TEXT DEFAULT '',
            duration_s REAL DEFAULT 0,
            status TEXT DEFAULT 'new',
            error TEXT,
            summary TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            updated_at TEXT DEFAULT (datetime('now'))
        )"""
    )
    raw.execute(
        "INSERT INTO works (source_type, source_ref, title, status) VALUES ('file', 'old.mp4', 'Old', 'done')"
    )
    raw.commit()
    raw.close()

    conn = db.connect(legacy_path)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(works)").fetchall()}
    assert "size_bytes" in cols
    row = conn.execute("SELECT title, size_bytes FROM works WHERE source_ref='old.mp4'").fetchone()
    assert row["title"] == "Old"
    assert row["size_bytes"] is None
    conn.close()
