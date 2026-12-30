"""SQLite storage: works / keyframes / chunks / segments / queries / notes + FTS5."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from . import config, fts

_WORK_TOUCH_FIELDS = frozenset({
    "source_type",
    "source_ref",
    "file_path",
    "title",
    "author",
    "duration_s",
    "status",
    "error",
    "summary",
    "size_bytes",
})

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
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    work_id UNINDEXED,
    title_tokens,
    body_tokens
);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
    note_id UNINDEXED,
    work_id UNINDEXED,
    title_tokens,
    body_tokens
);
"""


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name=? AND type IN ('table','view')",
        (name,),
    ).fetchone()
    return row is not None


def sync_fts_for_work(
    conn: sqlite3.Connection,
    work_id: int,
    *,
    commit: bool = True,
) -> None:
    """Rebuild FTS5 rows in chunks_fts and notes_fts for a single work (or clear if deleted)."""
    has_cf = _table_exists(conn, "chunks_fts")
    has_nf = _table_exists(conn, "notes_fts")
    if not has_cf and not has_nf:
        return

    w = conn.execute("SELECT title FROM works WHERE id = ?", (work_id,)).fetchone()
    if has_cf:
        conn.execute("DELETE FROM chunks_fts WHERE work_id = ?", (work_id,))
    if has_nf:
        conn.execute("DELETE FROM notes_fts WHERE work_id = ?", (work_id,))

    if w is not None:
        title_tok = fts.tokenize_for_fts(w[0] or "")
        if has_cf and _table_exists(conn, "chunks"):
            rows = conn.execute(
                "SELECT rowid, text FROM chunks WHERE work_id = ? AND text != ''",
                (work_id,),
            ).fetchall()
            if rows:
                conn.executemany(
                    "INSERT INTO chunks_fts (chunk_id, work_id, title_tokens, body_tokens) "
                    "VALUES (?,?,?,?)",
                    [(r[0], work_id, title_tok, fts.tokenize_for_fts(r[1] or "")) for r in rows],
                )
        if has_nf and _table_exists(conn, "notes"):
            nrows = conn.execute(
                "SELECT rowid, point, detail FROM notes WHERE work_id = ?",
                (work_id,),
            ).fetchall()
            if nrows:
                conn.executemany(
                    "INSERT INTO notes_fts (note_id, work_id, title_tokens, body_tokens) "
                    "VALUES (?,?,?,?)",
                    [
                        (r[0], work_id, title_tok, fts.tokenize_for_fts(f"{r[1] or ''} {r[2] or ''}"))
                        for r in nrows
                    ],
                )
    if commit:
        conn.commit()


def ensure_fts_populated(conn: sqlite3.Connection) -> bool:
    """Backfill chunks_fts and notes_fts if counts diverge from source tables.

    Returns True if backfill ran, False if already in sync or FTS tables missing/read-only.
    """
    has_cf = _table_exists(conn, "chunks_fts") and _table_exists(conn, "chunks")
    has_nf = _table_exists(conn, "notes_fts") and _table_exists(conn, "notes")
    if not has_cf and not has_nf:
        return False

    need_chunks = False
    need_notes = False
    if has_cf:
        c_src = conn.execute("SELECT COUNT(*) FROM chunks WHERE text != ''").fetchone()[0]
        c_fts = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        need_chunks = c_src != c_fts
    if has_nf:
        n_src = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
        n_fts = conn.execute("SELECT COUNT(*) FROM notes_fts").fetchone()[0]
        need_notes = n_src != n_fts

    if not need_chunks and not need_notes:
        return False

    try:
        title_map = {
            r[0]: fts.tokenize_for_fts(r[1] or "")
            for r in conn.execute("SELECT id, title FROM works").fetchall()
        }
        if need_chunks:
            conn.execute("DELETE FROM chunks_fts")
            rows = conn.execute(
                "SELECT rowid, work_id, text FROM chunks WHERE text != ''"
            ).fetchall()
            if rows:
                conn.executemany(
                    "INSERT INTO chunks_fts (chunk_id, work_id, title_tokens, body_tokens) "
                    "VALUES (?,?,?,?)",
                    [
                        (
                            r[0],
                            r[1],
                            title_map.get(r[1], ""),
                            fts.tokenize_for_fts(r[2] or ""),
                        )
                        for r in rows
                    ],
                )
        if need_notes:
            conn.execute("DELETE FROM notes_fts")
            nrows = conn.execute("SELECT rowid, work_id, point, detail FROM notes").fetchall()
            if nrows:
                conn.executemany(
                    "INSERT INTO notes_fts (note_id, work_id, title_tokens, body_tokens) "
                    "VALUES (?,?,?,?)",
                    [
                        (
                            r[0],
                            r[1],
                            title_map.get(r[1], ""),
                            fts.tokenize_for_fts(f"{r[2] or ''} {r[3] or ''}"),
                        )
                        for r in nrows
                    ],
                )
        conn.commit()
        return True
    except sqlite3.OperationalError:
        return False


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or config.get_path("DB_PATH")
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    # 轻量迁移：旧库补 size_bytes 列（重复检测用）
    cols = {r[1] for r in conn.execute("PRAGMA table_info(works)")}
    if "size_bytes" not in cols:
        conn.execute("ALTER TABLE works ADD COLUMN size_bytes INTEGER")
        conn.commit()
    ensure_fts_populated(conn)
    return conn


def touch(conn: sqlite3.Connection, work_id: int, **fields: Any) -> None:
    clean_fields = {k: v for k, v in fields.items() if k != "updated_at"}
    bad_cols = [k for k in clean_fields if k not in _WORK_TOUCH_FIELDS]
    if bad_cols:
        raise ValueError(f"非法 works 更新字段: {bad_cols}")
    assignments = [f"{col} = ?" for col in clean_fields]
    assignments.append("updated_at = datetime('now')")
    params: list[Any] = list(clean_fields.values())
    params.append(work_id)
    conn.execute(f"UPDATE works SET {', '.join(assignments)} WHERE id = ?", params)
    if "title" in clean_fields:
        sync_fts_for_work(conn, work_id, commit=False)
    conn.commit()
