"""Export works to Obsidian-friendly markdown (summary + notes + transcript + keyframes)."""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
from pathlib import Path

from .db import connect


def _fmt_t(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


def _slugify(text: str, limit: int = 40) -> str:
    """标题转安全文件名（/ \\ : 等在 Windows 里是路径分隔或非法字符，work 36 的教训）。"""
    s = re.sub(r'[\\/:*?"<>|]+', "_", text).strip()
    return (s[:limit] or "untitled").rstrip("._ ")


def export_all(out_dir: str | Path, work_id: int | None = None) -> list[Path]:
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    conn = connect()
    if work_id:
        works = conn.execute("SELECT * FROM works WHERE id=?", (work_id,)).fetchall()
    else:
        works = conn.execute("SELECT * FROM works WHERE status='done' ORDER BY id").fetchall()
    written = []
    for w in works:
        slug = f"{w['id']:04d}_{_slugify(w['title'])}"
        note_dir = out / slug
        # 同 id 旧目录名变了就清掉（标题后期修正不再留双份目录）
        for old in out.glob(f"{w['id']:04d}_*"):
            if old != note_dir and old.is_dir():
                shutil.rmtree(old, ignore_errors=True)
        written.append(_export_work(conn, w, out))
    return written


def _export_work(conn: sqlite3.Connection, w: sqlite3.Row, out: Path) -> Path:
    slug = f"{w['id']:04d}_{_slugify(w['title'])}"
    note_dir = out / slug
    try:
        (note_dir / "keyframes").mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise RuntimeError(f"作品 {w['id']} 目录创建失败（标题含非法字符？）: {e}") from e

    summary = json.loads(w["summary"]) if w["summary"] else {}
    tags = summary.get("tags", [])
    lines = [
        "---",
        f'title: "{w["title"]}"',
        f'source: "{w["source_ref"]}"',
        f'duration: "{_fmt_t(w["duration_s"] or 0)}"',
        f'processed: "{w["updated_at"]}"',
        f'tags: {json.dumps(tags, ensure_ascii=False)}',
        "---",
        "",
        f"# {w['title']}",
        "",
    ]
    if summary.get("one_sentence"):
        lines += [f"> {summary['one_sentence']}", ""]
    for i, kp in enumerate(summary.get("key_points", []), 1):
        lines.append(f"{i}. {kp}")
    if summary.get("key_points"):
        lines.append("")

    notes = conn.execute(
        "SELECT t_s, point, detail FROM notes WHERE work_id=? ORDER BY idx",
        (w["id"],)).fetchall()
    if notes:
        lines += ["## 知识卡片", ""]
        for n in notes:
            t = _fmt_t(n["t_s"] or 0)
            lines.append(f"- **[{t}] {n['point']}**")
            if n["detail"]:
                lines.append(f"  - {n['detail']}")
        lines.append("")

    lines += ["## 逐段知识", ""]
    chunks = conn.execute(
        "SELECT * FROM chunks WHERE work_id=? ORDER BY idx", (w["id"],)).fetchall()
    for c in chunks:
        t = _fmt_t(c["start_s"] or 0)
        lines.append(f"- **[{t}]** {c['asr_text'] or '（无语音）'}")
        if c["ocr_text"]:
            lines.append(f"  - 画面文字：{c['ocr_text']}")
    lines.append("")

    kfs = conn.execute(
        "SELECT * FROM keyframes WHERE work_id=? ORDER BY t_s", (w["id"],)).fetchall()
    kf_lines = []
    for k in kfs:
        src = Path(k["path"])
        if src.exists():
            dest = note_dir / "keyframes" / src.name
            shutil.copy2(src, dest)
            desc = k["visual_desc"] or ""
            ocr = f"｜OCR: {k['ocr_text']}" if k["ocr_text"] else ""
            kf_lines.append(f"`![[keyframes/{src.name}]]` **{_fmt_t(k['t_s'])}** {desc}{ocr}")
    if kf_lines:
        lines += ["## 关键帧", ""] + kf_lines + [""]

    note = note_dir / f"{slug}.md"
    note.write_text("\n".join(lines), encoding="utf-8")
    return note
