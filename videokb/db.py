"""SQLite storage: works / keyframes / chunks / segments / queries / notes."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS works (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type TEXT NOT NULL,            -- 'file' | 'url' | 'douyin_link'
    source_ref TEXT NOT NULL UNIQUE,      -- original path or http url
    file_path TEXT,                       -- local playable path (set after download for urls)
    title TEXT DEFAULT '',
    author TEXT DEFAULT '',
    duration_s REAL DEFAULT 0,
    status TEXT DEFAULT 'new',            -- pending_link/new/transcribed/keyed/visioned/chunked/done/error
    error TEXT,
    summary TEXT,                         -- JSON: {one_sentence, key_points, tags}
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS keyframes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    work_id INTEGER NOT NULL REFERENCES works(id) ON DELETE CASCADE,
    t_s REAL NOT NULL,
    path TEXT NOT NULL,
    ocr_text TEXT DEFAULT '',
    visual_desc TEXT DEFAULT '',
    UNIQUE(work_id, t_s)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    work_id INTEGER NOT NULL REFERENCES works(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    start_s REAL, end_s REAL,
    asr_text TEXT DEFAULT '',
    ocr_text TEXT DEFAULT '',
    visual_text TEXT DEFAULT '',
    text TEXT NOT NULL,
    embedding BLOB,
    UNIQUE(work_id, idx)
);
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    work_id INTEGER NOT NULL REFERENCES works(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    start_s REAL NOT NULL, end_s REAL NOT NULL,
    text TEXT NOT NULL,
    UNIQUE(work_id, idx)
);
CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    answer TEXT DEFAULT '',
    hit_work_ids TEXT DEFAULT '',
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    work_id INTEGER NOT NULL REFERENCES works(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    t_s REAL,                             -- 要点时间锚（引用溯源用）
    point TEXT NOT NULL,                  -- 一句话要点
    detail TEXT DEFAULT '',               -- 展开：关键数字/步骤/结论
    embedding BLOB,
    UNIQUE(work_id, idx)
);
"""


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or config.get_path("DB_PATH")
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    # 轻量迁移：旧库补 size_bytes 列（重复检测用）
    cols = {r[1] for r in conn.execute("PRAGMA table_info(works)")}
    if "size_bytes" not in cols:
        conn.execute("ALTER TABLE works ADD COLUMN size_bytes INTEGER")
        conn.commit()
    return conn


def touch(conn: sqlite3.Connection, work_id: int, **fields) -> None:
    fields = dict(fields)
    fields["updated_at"] = "datetime('now')"
    sets = ", ".join(
        f"{k} = {v}" if v == "datetime('now')" else f"{k} = ?" for k, v in fields.items()
    )
    params = [v for v in fields.values() if v != "datetime('now')"]
    conn.execute(f"UPDATE works SET {sets} WHERE id = ?", (*params, work_id))
    conn.commit()
