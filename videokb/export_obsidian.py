"""Export works to Obsidian vault with protected user zone, incremental hash, and MOCs."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from . import config, embedder, media_links
from .db import connect
from .ingest import is_valid_http_url

logger = logging.getLogger("videokb.export_obsidian")

AUTO_START = "<!-- videokb:auto-start -->"
AUTO_END = "<!-- videokb:auto-end -->"
VALID_LINK_MODES = ("external", "local", "plain")
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8765"
STATE_FILENAME = ".videokb_export_state.json"
INDEX_FILENAME = "_VideoKB_Index.md"
RELATED_MIN_SIM = 0.55

_SYS_FM_KEYS = frozenset({
    "title",
    "source",
    "duration",
    "processed",
    "tags",
    "work_id",
    "videokb_hash",
})
# Allow arbitrary non-indented YAML top-level keys (including non-ASCII / Chinese keys),
# while excluding indented lines, YAML list items (`- ...`), and comments (`# ...`).
_FM_KEY_RE = re.compile(r"^([^\s:#-][^:\r\n]*?)\s*:(.*)$")
_BAD_URL_CHARS_RE = re.compile(r"""[()\[\]"'<>\s\x00-\x1f\x7f]""")
_WIN_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def _fmt_t(seconds: float) -> str:
    s = max(0, int(seconds or 0))
    return f"{s // 60:02d}:{s % 60:02d}"


def _slugify(text: str, limit: int = 40) -> str:
    """标题转安全文件名，处理非法/控制字符、方括号、截断尾点空格及 Windows 保留设备名。"""
    s = re.sub(r'[\\/:*?"<>|\[\]\x00-\x1f]+', "_", text).strip().rstrip("._ ")
    s = s[:limit].rstrip("._ ")
    if not s:
        s = "untitled"
    stem = s.split(".", 1)[0].upper()
    if stem in _WIN_RESERVED:
        s = f"_{s}"
    return s


def _safe_wikilink_title(title: str) -> str:
    """Escape newlines, pipe aliases, and square brackets so Obsidian [[slug|title]] never breaks."""
    cleaned = re.sub(r"[\r\n\t]+", " ", str(title or ""))
    cleaned = cleaned.replace("|", "｜").replace("[", "【").replace("]", "】")
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned or "（未命名）"


def validate_local_base_url(url: str) -> str:
    """Validate local_base_url as a clean HTTP(S) base URL without Markdown/XSS injection chars.

    Allows standard IPv6 bracketed host literals (e.g. ``http://[::1]:8765``) while still
    rejecting square brackets and Markdown link injection characters in paths/netloc.
    """
    if not isinstance(url, str):
        raise TypeError("local_base_url 必须是字符串")
    if re.search(r"[\r\n\t\x00-\x1f\x7f]", url):
        raise ValueError(f"local_base_url 包含非法控制字符: {url!r}")
    s = url.strip()
    if not s:
        raise ValueError("local_base_url 不能为空")
    if not s.lower().startswith(("http://", "https://")):
        raise ValueError(f"local_base_url 必须以 http:// 或 https:// 开头: {s!r}")
    scheme, sep, rest = s.partition("://")
    norm = f"{scheme.lower()}{sep}{rest}"
    if not is_valid_http_url(norm):
        raise ValueError(f"无效的 local_base_url: {s!r}")
    parts = urlsplit(norm)
    if parts.query or parts.fragment or "?" in norm or "#" in norm:
        raise ValueError(f"local_base_url 不能包含查询参数或 # 片段: {s!r}")
    if _BAD_URL_CHARS_RE.search(parts.path or ""):
        raise ValueError(f"local_base_url 包含非法字符: {s!r}")
    netloc = parts.netloc
    # Strip a single valid IPv6 bracketed literal before checking disallowed chars in netloc
    netloc_check = netloc
    if parts.hostname and ":" in parts.hostname:
        import ipaddress
        try:
            ipaddress.IPv6Address(parts.hostname)
        except ValueError as exc:
            raise ValueError(f"无效的 IPv6 地址: {s!r}") from exc
        bracketed = f"[{parts.hostname}]"
        if bracketed in netloc_check:
            netloc_check = netloc_check.replace(bracketed, "ipv6host", 1)
    if _BAD_URL_CHARS_RE.search(netloc_check):
        raise ValueError(f"local_base_url 包含非法字符: {s!r}")
    return norm.rstrip("/")


def _work_slug(work_id: int, title: str) -> str:
    return f"{int(work_id):04d}_{_slugify(str(title or ''))}"


def _format_ts_link(
    work_id: int,
    source_ref: str,
    t_s: float | None,
    link_mode: str,
    local_base_url: str,
) -> str:
    sec_float = float(t_s or 0.0)
    ts_label = _fmt_t(sec_float)
    if link_mode == "external":
        url = media_links.timestamped_external_url(source_ref, sec_float)
        if url:
            return f"[{ts_label}]({url})"
        return f"**[{ts_label}]**"
    if link_mode == "local":
        base = local_base_url.rstrip("/")
        sec = max(0, int(sec_float))
        return f"[{ts_label}]({base}/#work={work_id}&t={sec})"
    return f"**[{ts_label}]**"


def _parse_existing_note(path: Path) -> dict[str, Any]:
    """Parse an existing markdown note for videokb_hash, custom frontmatter, and user zones."""
    empty = {
        "exists": False,
        "videokb_hash": "",
        "custom_blocks": [],
        "has_markers": False,
        "needs_backup": False,
        "raw_for_backup": "",
        "prefix_raw": "\n",
        "suffix_raw": "\n\n## 我的批注\n",
    }
    if not path.is_file():
        return empty
    try:
        raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    except OSError:
        return empty

    fm_lines: list[str] = []
    body = raw
    if raw.startswith("---\n"):
        if raw.startswith("---\n---") and (len(raw) == 7 or raw[7] == "\n"):
            fm_lines = []
            body = raw[8:] if len(raw) > 7 else ""
        else:
            end_match = re.search(r"\n---(?:\n|$)", raw[4:])
            if end_match:
                fm_end = 4 + end_match.start()
                fm_text = raw[4:fm_end]
                fm_lines = fm_text.splitlines()
                body = raw[4 + end_match.end():]

    videokb_hash = ""
    custom_blocks: list[str] = []
    cur_key: str | None = None
    cur_lines: list[str] = []

    def _flush() -> None:
        nonlocal videokb_hash
        if cur_key is None:
            return
        if cur_key == "videokb_hash":
            val = cur_lines[0].split(":", 1)[1].strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            videokb_hash = val
        elif cur_key not in _SYS_FM_KEYS:
            block = "\n".join(cur_lines).rstrip("\n")
            if block.strip():
                custom_blocks.append(block)

    for line in fm_lines:
        m = _FM_KEY_RE.match(line)
        if m:
            _flush()
            cur_key = m.group(1).strip()
            cur_lines = [line]
        elif cur_key is not None:
            cur_lines.append(line)
    _flush()

    s_idx = body.find(AUTO_START)
    e_idx = body.find(AUTO_END)
    if s_idx != -1 and e_idx != -1 and s_idx < e_idx:
        prefix_raw = body[:s_idx]
        if not prefix_raw:
            prefix_raw = "\n"
        suffix_raw = body[e_idx + len(AUTO_END):]
        if not suffix_raw.endswith("\n"):
            suffix_raw += "\n"
        return {
            "exists": True,
            "videokb_hash": videokb_hash,
            "custom_blocks": custom_blocks,
            "has_markers": True,
            "needs_backup": False,
            "raw_for_backup": "",
            "prefix_raw": prefix_raw,
            "suffix_raw": suffix_raw,
        }

    # Missing, single-sided, or inverted markers (including v0.4 markerless notes):
    # back up original file before writing and preserve all non-empty body safely below protected zone.
    cleaned_body = body.replace(AUTO_START, "").replace(AUTO_END, "").strip()
    if cleaned_body:
        suffix_raw = (
            "\n\n## 我的批注\n\n"
            "## 原笔记保留（升级前）\n\n"
            f"{cleaned_body}\n"
        )
    else:
        suffix_raw = "\n\n## 我的批注\n"

    return {
        "exists": True,
        "videokb_hash": "",
        "custom_blocks": custom_blocks,
        "has_markers": False,
        "needs_backup": bool(raw.strip()),
        "raw_for_backup": raw,
        "prefix_raw": "\n",
        "suffix_raw": suffix_raw,
    }


def _write_upgrade_backup(backup_dir: Path, stem: str, raw: str) -> Path:
    """Write a non-destructive backup markdown file before upgrading/repairing a note."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    bak_path = backup_dir / f"{stem}.bak.md"
    if bak_path.exists():
        try:
            if bak_path.read_text(encoding="utf-8").replace("\r\n", "\n") == raw:
                return bak_path
        except OSError:
            pass
        idx = 1
        while True:
            cand = backup_dir / f"{stem}.bak.{idx}.md"
            if not cand.exists():
                bak_path = cand
                break
            try:
                if cand.read_text(encoding="utf-8").replace("\r\n", "\n") == raw:
                    return cand
            except OSError:
                pass
            idx += 1
    bak_path.write_text(raw, encoding="utf-8")
    return bak_path


def _is_pure_videokb_work_dir(dir_path: Path) -> bool:
    """Return True only if dir_path strictly looks like an unmanaged VideoKB export directory."""
    if not dir_path.is_dir():
        return False
    expected_md = f"{dir_path.name}.md"
    try:
        entries = list(dir_path.iterdir())
    except OSError:
        return False
    if not entries:
        return False
    has_expected_md = False
    bak_pat = re.compile(rf"^{re.escape(dir_path.name)}\.bak(?:\.\d+)?\.md$")
    for entry in entries:
        if entry.name == expected_md and entry.is_file():
            has_expected_md = True
            continue
        if bak_pat.match(entry.name) and entry.is_file():
            continue
        if entry.name == "keyframes" and entry.is_dir():
            try:
                if any(not child.is_file() for child in entry.iterdir()):
                    return False
            except OSError:
                return False
            continue
        return False
    return has_expected_md


def _find_old_note_file(old_dir: Path) -> Path | None:
    preferred = old_dir / f"{old_dir.name}.md"
    if preferred.is_file():
        return preferred
    return None


def _resolve_keyframe_source(work_id: int, stored_path: str | None) -> Path | None:
    raw = (stored_path or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p
    relocated = config.get_path("ASSETS_DIR") / f"{work_id:04d}" / p.name
    if relocated.is_file():
        return relocated
    return None


def _work_mean_vectors(conn: sqlite3.Connection, work_ids: list[int]) -> dict[int, np.ndarray]:
    """Compute L2-normalized mean embedding vector per work from chunks + notes."""
    if not work_ids:
        return {}
    out: dict[int, np.ndarray] = {}
    for wid in work_ids:
        by_dim: dict[int, list[np.ndarray]] = {}
        for tbl in ("chunks", "notes"):
            rows = conn.execute(
                f"SELECT embedding FROM {tbl} WHERE work_id=? AND embedding IS NOT NULL",
                (wid,),
            ).fetchall()
            for (blob,) in rows:
                vec = embedder.from_blob(blob)
                if vec is None or vec.ndim != 1 or vec.size == 0 or not np.all(np.isfinite(vec)):
                    continue
                by_dim.setdefault(int(vec.shape[0]), []).append(
                    np.array(vec, dtype=np.float32, copy=True)
                )
        if not by_dim:
            continue
        dom_vecs = max(by_dim.values(), key=len)
        mean_vec = np.mean(np.vstack(dom_vecs), axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 1e-12:
            out[wid] = (mean_vec / norm).astype(np.float32, copy=False)
    return out


def _compute_related_map(
    conn: sqlite3.Connection,
    target_work_ids: list[int],
    *,
    related_top_k: int,
    min_similarity: float = RELATED_MIN_SIM,
) -> dict[int, list[dict[str, Any]]]:
    """Compute top-K related done works via pairwise normalized mean-vector cosine similarity."""
    if related_top_k <= 0 or not target_work_ids:
        return {wid: [] for wid in target_work_ids}

    done_rows = conn.execute(
        "SELECT id, title, summary FROM works WHERE status='done' ORDER BY id"
    ).fetchall()
    meta: dict[int, dict[str, Any]] = {}
    all_done_ids: list[int] = []
    for r in done_rows:
        wid = int(r["id"])
        all_done_ids.append(wid)
        parsed = media_links.parse_summary(r["summary"])
        meta[wid] = {
            "id": wid,
            "title": str(r["title"] or ""),
            "slug": _work_slug(wid, str(r["title"] or "")),
            "tags": parsed["tags"],
        }

    pool_ids = list(dict.fromkeys([*all_done_ids, *target_work_ids]))
    vecs = _work_mean_vectors(conn, pool_ids)

    related_map: dict[int, list[dict[str, Any]]] = {}
    for wid in target_work_ids:
        u = vecs.get(wid)
        if u is None:
            related_map[wid] = []
            continue
        my_tags = set(meta.get(wid, {}).get("tags", []))
        cands: list[tuple[float, int, dict[str, Any]]] = []
        for oid in all_done_ids:
            if oid == wid:
                continue
            v = vecs.get(oid)
            if v is None or v.shape != u.shape:
                continue
            sim = float(np.dot(u, v))
            if sim >= min_similarity:
                ometa = meta[oid]
                common_tags = [t for t in ometa["tags"] if t in my_tags]
                cands.append((
                    sim,
                    -oid,
                    {
                        "work_id": oid,
                        "slug": ometa["slug"],
                        "title": ometa["title"],
                        "similarity": round(sim, 3),
                        "common_tags": common_tags,
                    },
                ))
        cands.sort(key=lambda item: (item[0], item[1]), reverse=True)
        related_map[wid] = [item[2] for item in cands[:related_top_k]]
    return related_map


def _build_content_hash(
    w: sqlite3.Row,
    summary: dict[str, Any],
    notes_rows: list[sqlite3.Row],
    chunks_rows: list[sqlite3.Row],
    kf_meta: list[tuple[float, str, str, str]],
    related: list[dict[str, Any]],
    link_mode: str,
    local_base_url: str,
) -> str:
    payload = {
        "v": 1,
        "work_id": int(w["id"]),
        "title": str(w["title"] or ""),
        "source": str(w["source_ref"] or ""),
        "duration": _fmt_t(w["duration_s"] or 0),
        "summary": summary,
        "notes": [
            [round(float(n["t_s"] or 0.0), 3), str(n["point"] or ""), str(n["detail"] or "")]
            for n in notes_rows
        ],
        "chunks": [
            [round(float(c["start_s"] or 0.0), 3), str(c["asr_text"] or ""), str(c["ocr_text"] or "")]
            for c in chunks_rows
        ],
        "keyframes": [
            [round(float(t_s), 3), fname, desc, ocr]
            for t_s, fname, desc, ocr in kf_meta
        ],
        "related": related,
        "link_mode": link_mode,
        "local_base_url": local_base_url.strip().rstrip("/") if link_mode == "local" else "",
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _keyframes_complete(kf_sources: list[Path], kf_dir: Path) -> bool:
    for src in kf_sources:
        dest = kf_dir / src.name
        if not dest.is_file():
            return False
        try:
            if dest.stat().st_size != src.stat().st_size:
                return False
        except OSError:
            return False
    return True


def _migrate_old_backups(old_d: Path, note_dir: Path, new_stem: str) -> None:
    """Move VideoKB-created .bak*.md files from old_d into note_dir before cleaning old_d."""
    bak_pat = re.compile(rf"^{re.escape(old_d.name)}\.bak(?:\.\d+)?\.md$")
    try:
        entries = sorted(old_d.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.is_file() and bak_pat.match(entry.name):
            try:
                raw = entry.read_text(encoding="utf-8")
                _write_upgrade_backup(note_dir, new_stem, raw)
                entry.unlink()
            except OSError:
                pass


def _cleanup_old_managed_dir(old_d: Path) -> None:
    """Safely remove managed VideoKB files inside old_d, sparing any user-created files."""
    old_md = old_d / f"{old_d.name}.md"
    if old_md.is_file():
        try:
            old_md.unlink()
        except OSError:
            pass
    kf_dir = old_d / "keyframes"
    if kf_dir.is_dir():
        shutil.rmtree(kf_dir, ignore_errors=True)
    try:
        if old_d.is_dir() and not any(old_d.iterdir()):
            old_d.rmdir()
    except OSError:
        pass


def _export_work(
    conn: sqlite3.Connection,
    w: sqlite3.Row,
    out: Path,
    *,
    related: list[dict[str, Any]],
    link_mode: str,
    incremental: bool,
    local_base_url: str,
    tracked_dir_name: str | None = None,
) -> tuple[Path, bool, str]:
    wid = int(w["id"])
    title = str(w["title"] or "")
    source_ref = str(w["source_ref"] or "")
    slug = _work_slug(wid, title)
    note_dir = out / slug
    note = note_dir / f"{slug}.md"

    # Discover stale managed directories for this work_id BEFORE deleting anything
    out_resolved = out.resolve()
    note_dir_resolved = note_dir.resolve()
    old_dirs: list[Path] = []
    if tracked_dir_name:
        cand = (out / tracked_dir_name).resolve()
        if (
            cand != out_resolved
            and cand != note_dir_resolved
            and cand.is_relative_to(out_resolved)
            and cand.is_dir()
        ):
            old_dirs.append(cand)
    else:
        for d in out.glob(f"{wid:04d}_*"):
            d_res = d.resolve()
            if d_res != note_dir_resolved and _is_pure_videokb_work_dir(d):
                old_dirs.append(d_res)

    migrated_state: dict[str, Any] | None = None
    if not note.is_file():
        for old_d in old_dirs:
            old_md = _find_old_note_file(old_d)
            if old_md is not None:
                migrated_state = _parse_existing_note(old_md)
                break

    existing = migrated_state if migrated_state is not None else _parse_existing_note(note)

    summary = media_links.parse_summary(w["summary"])
    tags = summary["tags"]
    notes_rows = conn.execute(
        "SELECT t_s, point, detail FROM notes WHERE work_id=? ORDER BY idx, id",
        (wid,),
    ).fetchall()
    chunks_rows = conn.execute(
        "SELECT start_s, asr_text, ocr_text FROM chunks WHERE work_id=? ORDER BY idx, id",
        (wid,),
    ).fetchall()
    kfs_rows = conn.execute(
        "SELECT t_s, path, ocr_text, visual_desc FROM keyframes WHERE work_id=? ORDER BY t_s, id",
        (wid,),
    ).fetchall()

    kf_entries: list[tuple[sqlite3.Row, Path]] = []
    kf_meta: list[tuple[float, str, str, str]] = []
    for k in kfs_rows:
        src = _resolve_keyframe_source(wid, k["path"])
        if src is not None:
            kf_entries.append((k, src))
            kf_meta.append((
                float(k["t_s"] or 0.0),
                src.name,
                str(k["visual_desc"] or ""),
                str(k["ocr_text"] or ""),
            ))

    content_hash = _build_content_hash(
        w, summary, notes_rows, chunks_rows, kf_meta, related, link_mode, local_base_url
    )

    kf_dir = note_dir / "keyframes"
    if (
        incremental
        and not old_dirs
        and existing["exists"]
        and existing["has_markers"]
        and existing["videokb_hash"] == content_hash
        and _keyframes_complete([src for _k, src in kf_entries], kf_dir)
    ):
        return note, False, slug

    try:
        kf_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise RuntimeError(f"作品 {wid} 目录创建失败（标题含非法字符？）: {e}") from e

    if existing["needs_backup"] and existing["raw_for_backup"]:
        _write_upgrade_backup(note_dir, note.stem, existing["raw_for_backup"])

    heading_title = re.sub(r"[\r\n\t]+", " ", title).strip() or "（未命名）"
    auto_lines: list[str] = [f"# {heading_title}", ""]
    if summary["one_sentence"]:
        auto_lines += [f"> {summary['one_sentence']}", ""]
    for i, kp in enumerate(summary["key_points"], 1):
        auto_lines.append(f"{i}. {kp}")
    if summary["key_points"]:
        auto_lines.append("")

    if notes_rows:
        auto_lines += ["## 知识卡片", ""]
        for n in notes_rows:
            ts_link = _format_ts_link(wid, source_ref, n["t_s"], link_mode, local_base_url)
            auto_lines.append(f"- {ts_link} **{n['point']}**")
            if n["detail"]:
                auto_lines.append(f"  - {n['detail']}")
        auto_lines.append("")

    auto_lines += ["## 逐段知识", ""]
    for c in chunks_rows:
        ts_link = _format_ts_link(wid, source_ref, c["start_s"], link_mode, local_base_url)
        auto_lines.append(f"- {ts_link} {c['asr_text'] or '（无语音）'}")
        if c["ocr_text"]:
            auto_lines.append(f"  - 画面文字：{c['ocr_text']}")
    auto_lines.append("")

    kf_lines: list[str] = []
    for k, src in kf_entries:
        dest = kf_dir / src.name
        if not dest.is_file() or dest.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dest)
        ts_link = _format_ts_link(wid, source_ref, k["t_s"], link_mode, local_base_url)
        desc = k["visual_desc"] or ""
        ocr = f"｜OCR: {k['ocr_text']}" if k["ocr_text"] else ""
        kf_lines.append(f"![[keyframes/{src.name}]] {ts_link} {desc}{ocr}".rstrip())
    if kf_lines:
        auto_lines += ["## 关键帧", ""] + kf_lines + [""]

    if related:
        auto_lines += ["## 相关视频", ""]
        for rel in related:
            tag_part = (
                f" · 共同标签: {', '.join('#' + t for t in rel['common_tags'])}"
                if rel["common_tags"]
                else ""
            )
            safe_rel_title = _safe_wikilink_title(rel["title"])
            auto_lines.append(
                f"- [[{rel['slug']}|{safe_rel_title}]] (相似度 {rel['similarity']:.2f}{tag_part})"
            )
        auto_lines.append("")

    fm_lines = [
        "---",
        f"title: {json.dumps(title, ensure_ascii=False)}",
        f"source: {json.dumps(source_ref, ensure_ascii=False)}",
        f'duration: "{_fmt_t(w["duration_s"] or 0)}"',
        f'processed: "{w["updated_at"] or ""}"',
        f"tags: {json.dumps(tags, ensure_ascii=False)}",
        f"work_id: {wid}",
        f'videokb_hash: "{content_hash}"',
    ]
    fm_lines.extend(existing["custom_blocks"])
    fm_lines.append("---")

    auto_body = "\n".join(auto_lines).rstrip("\n")
    full_text = (
        "\n".join(fm_lines)
        + "\n"
        + existing["prefix_raw"]
        + AUTO_START
        + "\n"
        + auto_body
        + "\n"
        + AUTO_END
        + existing["suffix_raw"]
    )
    note.write_text(full_text, encoding="utf-8")

    # Only clean up stale managed directories AFTER verifying the new note was written cleanly
    if old_dirs and note.is_file() and note.stat().st_size > 0:
        for old_d in old_dirs:
            _migrate_old_backups(old_d, note_dir, note.stem)
            _cleanup_old_managed_dir(old_d)

    return note, True, slug


def _load_export_state(state_path: Path) -> dict[str, Any]:
    empty: dict[str, Any] = {"managed_tag_files": set(), "work_dirs": {}}
    if not state_path.is_file():
        return empty
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty
    if not isinstance(data, dict):
        return empty
    files = data.get("managed_tag_files")
    managed = {str(x) for x in files if isinstance(x, str) and x.strip()} if isinstance(files, list) else set()
    raw_dirs = data.get("work_dirs")
    work_dirs: dict[str, str] = {}
    if isinstance(raw_dirs, dict):
        for k, v in raw_dirs.items():
            if isinstance(v, str) and v.strip():
                work_dirs[str(k)] = v.strip()
    return {"managed_tag_files": managed, "work_dirs": work_dirs}


def _save_export_state(
    state_path: Path,
    managed_tag_files: list[str] | set[str],
    work_dirs: dict[str, str],
) -> None:
    payload = {
        "version": 1,
        "managed_tag_files": sorted(set(managed_tag_files)),
        "work_dirs": dict(sorted(work_dirs.items())),
    }
    state_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_if_changed(path: Path, content: str) -> None:
    if path.is_file():
        try:
            if path.read_text(encoding="utf-8") == content:
                return
        except OSError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _generate_mocs(
    conn: sqlite3.Connection,
    out: Path,
    prev_managed_tags: set[str],
) -> tuple[list[Path], list[str]]:
    """Generate _VideoKB_Index.md and Tags/<safe_tag>.md MOCs; prune stale VideoKB tag files."""
    moc_paths: list[Path] = []
    all_works = conn.execute(
        "SELECT id, status, title, duration_s, summary, updated_at FROM works ORDER BY id DESC"
    ).fetchall()

    done_items: list[dict[str, Any]] = []
    all_items: list[dict[str, Any]] = []
    tag_buckets: dict[str, list[dict[str, Any]]] = {}

    for w in all_works:
        wid = int(w["id"])
        raw_title = str(w["title"] or "") or "（未命名）"
        parsed = media_links.parse_summary(w["summary"])
        slug = _work_slug(wid, raw_title)
        item = {
            "id": wid,
            "status": str(w["status"] or ""),
            "title": raw_title,
            "safe_title": _safe_wikilink_title(raw_title),
            "slug": slug,
            "duration": _fmt_t(w["duration_s"] or 0),
            "tags": parsed["tags"],
            "one_sentence": parsed["one_sentence"],
            "key_points": parsed["key_points"],
        }
        all_items.append(item)
        if item["status"] == "done":
            done_items.append(item)
            for tag in item["tags"]:
                tag_buckets.setdefault(tag, []).append(item)

    idx_lines = [
        "# VideoKB 知识库总目录",
        "",
        f"> 共 {len(all_items)} 个作品（已入库 {len(done_items)} 篇），覆盖 {len(tag_buckets)} 个标签。",
        "",
    ]
    tag_slug_map: dict[str, str] = {}
    if tag_buckets:
        sorted_tags = sorted(tag_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        idx_lines += ["## 标签索引", ""]
        used_slugs_cf: set[str] = set()
        for tag, _items in sorted_tags:
            base_slug = _slugify(tag, limit=60)
            safe_slug = base_slug
            if safe_slug.casefold() in used_slugs_cf:
                suffix = hashlib.sha1(tag.encode("utf-8")).hexdigest()[:6]
                safe_slug = f"{base_slug[:53]}_{suffix}"
            salt = 0
            while safe_slug.casefold() in used_slugs_cf:
                salt += 1
                suffix = hashlib.sha1(f"{tag}:{salt}".encode()).hexdigest()[:8]
                safe_slug = f"{base_slug[:51]}_{suffix}"
            used_slugs_cf.add(safe_slug.casefold())
            tag_slug_map[tag] = safe_slug
            idx_lines.append(f"- [[Tags/{safe_slug}|#{_safe_wikilink_title(tag)}]] ({len(_items)})")
        idx_lines.append("")

    idx_lines += ["## 视频清单", ""]
    if not all_items:
        idx_lines.append("（暂无入库视频）")
    else:
        for it in all_items:
            link = (
                f"[[{it['slug']}|{it['safe_title']}]]"
                if it["status"] == "done"
                else it["safe_title"]
            )
            tag_str = " ".join(f"#{t}" for t in it["tags"]) if it["tags"] else "无标签"
            idx_lines.append(
                f"- {link} · `{it['duration']}` · 状态: `{it['status']}` · {tag_str}"
            )
            if it["one_sentence"]:
                idx_lines.append(f"  - {it['one_sentence']}")
    idx_lines.append("")

    index_path = out / INDEX_FILENAME
    _write_if_changed(index_path, "\n".join(idx_lines))
    moc_paths.append(index_path)

    tags_dir = out / "Tags"
    cur_managed: list[str] = []
    cur_resolved_paths: list[Path] = []
    for tag, items in sorted(tag_buckets.items(), key=lambda kv: kv[0]):
        safe_slug = tag_slug_map[tag]
        rel_name = f"Tags/{safe_slug}.md"
        cur_managed.append(rel_name)
        tag_path = tags_dir / f"{safe_slug}.md"
        cur_resolved_paths.append(tag_path.resolve())
        t_lines = [
            f"# #{_safe_wikilink_title(tag)}",
            "",
            f"> 返回 [[_VideoKB_Index|总目录]] · 共 {len(items)} 篇视频",
            "",
        ]
        for it in items:
            summary_tail = f" - {it['one_sentence']}" if it["one_sentence"] else ""
            t_lines.append(
                f"- [[{it['slug']}|{it['safe_title']}]] (`{it['duration']}`){summary_tail}"
            )
            for kp in it["key_points"][:3]:
                t_lines.append(f"  - {kp}")
        t_lines.append("")
        _write_if_changed(tag_path, "\n".join(t_lines))
        moc_paths.append(tag_path)

    # Remove only stale files previously created by VideoKB inside Tags/
    # Compare filesystem identity via samefile() so case-only renames on Windows never unlink active files.
    resolved_tags_dir = tags_dir.resolve()
    for old_rel in prev_managed_tags:
        old_path = (out / old_rel).resolve()
        if not old_path.is_relative_to(resolved_tags_dir) or not old_path.is_file():
            continue
        if any(
            old_path == cp or (cp.exists() and old_path.samefile(cp))
            for cp in cur_resolved_paths
        ):
            continue
        try:
            old_path.unlink()
        except OSError as exc:
            logger.warning("清理旧标签页失败 %s: %s", old_path, exc)

    return moc_paths, cur_managed


def export_vault(
    out_dir: str | Path,
    work_id: int | None = None,
    *,
    link_mode: str = "external",
    incremental: bool = True,
    generate_moc: bool = True,
    related_top_k: int = 3,
    local_base_url: str = DEFAULT_LOCAL_BASE_URL,
) -> dict[str, Any]:
    """Export VideoKB works to an Obsidian vault with incremental hash, protected user notes, and MOCs."""
    if link_mode not in VALID_LINK_MODES:
        raise ValueError(f"link_mode 必须是 {', '.join(VALID_LINK_MODES)} 之一")
    if isinstance(related_top_k, bool) or not isinstance(related_top_k, int) or related_top_k < 0:
        raise ValueError("related_top_k 必须是非负整数")

    if link_mode == "local" or (local_base_url is not None and local_base_url != ""):
        norm_base = validate_local_base_url(local_base_url)
    else:
        norm_base = DEFAULT_LOCAL_BASE_URL

    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / STATE_FILENAME
    state = _load_export_state(state_path)
    work_dirs: dict[str, str] = dict(state["work_dirs"])
    managed_tags: set[str] | list[str] = state["managed_tag_files"]

    with closing(connect()) as conn:
        if work_id is not None:
            works = conn.execute("SELECT * FROM works WHERE id=?", (work_id,)).fetchall()
        else:
            works = conn.execute("SELECT * FROM works WHERE status='done' ORDER BY id").fetchall()

        target_ids = [int(w["id"]) for w in works]
        related_map = _compute_related_map(conn, target_ids, related_top_k=related_top_k)

        written = 0
        skipped = 0
        paths: list[Path] = []
        for w in works:
            wid = int(w["id"])
            note_path, did_write, cur_slug = _export_work(
                conn,
                w,
                out,
                related=related_map.get(wid, []),
                link_mode=link_mode,
                incremental=incremental,
                local_base_url=norm_base,
                tracked_dir_name=work_dirs.get(str(wid)),
            )
            work_dirs[str(wid)] = cur_slug
            paths.append(note_path)
            if did_write:
                written += 1
            else:
                skipped += 1

        moc_files: list[Path] = []
        if generate_moc and (work_id is None or (out / "_VideoKB_Index.md").is_file()):
            moc_files, cur_managed = _generate_mocs(conn, out, state["managed_tag_files"])
            managed_tags = cur_managed

    _save_export_state(state_path, managed_tags, work_dirs)

    return {
        "ok": True,
        "out_dir": str(out),
        "written": written,
        "skipped": skipped,
        "moc_files": moc_files,
        "total": len(paths),
        "paths": paths,
    }


def export_all(
    out_dir: str | Path,
    work_id: int | None = None,
    **kwargs: Any,
) -> list[Path]:
    """Backward-compatible wrapper returning the list of exported markdown note paths."""
    res = export_vault(out_dir, work_id=work_id, **kwargs)
    return list(res["paths"])
