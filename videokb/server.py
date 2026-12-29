"""VideoKB local web app: link submit, inbox, QA, settings, log viewer, eval annotation."""
from __future__ import annotations

import calendar
import json
import logging
import math
import re
import shutil
import sqlite3
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, StrictInt

from . import __version__, config, embedder, ingest, llm, media_links, retrieve
from .db import connect
from .ffmpeg import VIDEO_EXTS
from .logging_setup import get_log_path, setup_logging
from .pipeline import HIGH as PRIORITY_HIGH
from .pipeline import LOW as PRIORITY_LOW
from .pipeline import TaskPipeline

logger = logging.getLogger("videokb.server")

URL_RE = re.compile(r"https?://[^\s'\"，,；;（）()<>]+")
DOUYIN_RE = re.compile(r"douyin\.com|iesdouyin", re.IGNORECASE)
TAG_RE = re.compile(r"#\s?\S+")
CJK_RE = re.compile(r"[\u4e00-\u9fff【】]")
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_ASSET_MIME_TYPES: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
_ASSET_EXTS = frozenset(_ASSET_MIME_TYPES.keys())
_STATIC_MIME_TYPES: dict[str, str] = {
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
_VIDEO_MIME_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".flv": "video/x-flv",
    ".ts": "video/mp2t",
}


def _title_from_context(pre: str) -> str:
    """从分享文案中 URL 前的文本提取标题（抖音/B站分享格式：标题 #标签 链接）。"""
    pre = pre.strip()
    for tail in ("复制此链接", "打开抖音", "打开Dou音"):
        i = pre.find(tail)
        if i >= 0:
            pre = pre[:i]
    pre = TAG_RE.sub(" ", pre).strip()
    if not pre:
        return ""
    m = CJK_RE.search(pre)
    if m:
        pre = pre[m.start():]
    last = None
    for i, ch in enumerate(pre):
        if CJK_RE.match(ch):
            last = i
    pre = pre[:last + 1].strip() if last is not None else pre
    return pre[:100]


def _process_work(work_id: int) -> str:
    return ingest.process(
        work_id,
        log=lambda m, _w=work_id: logger.info("[work %s] %s", _w, m),
    )


pipeline = TaskPipeline(processor=_process_work)
_resume_stop = threading.Event()


def _resume_pending() -> None:
    """重启后把中断在中间态的任务低优先重新入队；按当前配置情况有条件补洞。"""
    if _resume_stop.wait(2.0):
        return
    try:
        with closing(connect()) as conn:
            rows = conn.execute(
                "SELECT id FROM works WHERE status IN "
                "('new','transcribed','keyed','visioned','chunked') ORDER BY id"
            ).fetchall()
            now = time.time()
            vision_ok = llm.is_vision_configured()
            text_ok = llm.is_text_configured()
            if vision_ok or text_ok:
                conds = []
                if vision_ok:
                    conds.append(
                        "EXISTS(SELECT 1 FROM keyframes k WHERE k.work_id=w.id AND k.visual_desc='')"
                    )
                if text_ok:
                    conds.append("NOT EXISTS(SELECT 1 FROM notes n WHERE n.work_id=w.id)")
                where_heal = " OR ".join(conds)
                for r in conn.execute(
                    f"SELECT w.id, w.updated_at FROM works w WHERE w.status='done' AND ({where_heal}) "
                    "ORDER BY w.id"
                ).fetchall():
                    try:
                        touched = calendar.timegm(
                            time.strptime(r["updated_at"], "%Y-%m-%d %H:%M:%S")
                        )
                    except (ValueError, TypeError):
                        touched = 0
                    if now - touched > 3600:
                        rows.append(r)

        queued_ids = []
        for r in rows:
            if pipeline.enqueue(r["id"], priority=PRIORITY_LOW):
                queued_ids.append(r["id"])
        if queued_ids:
            logger.info("恢复 %d 个未完成任务(低优先): %s", len(queued_ids), queued_ids)
    except Exception as exc:  # noqa: BLE001
        logger.warning("启动恢复扫描跳过: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _resume_stop.clear()
    pipeline.start()
    threading.Thread(target=_resume_pending, name="videokb-resume", daemon=True).start()
    try:
        yield
    finally:
        _resume_stop.set()
        pipeline.stop(wait=False)


app = FastAPI(title="VideoKB", version=__version__, lifespan=lifespan)


class SubmitBody(BaseModel):
    text: str


class AskBody(BaseModel):
    question: str
    work_ids: list[StrictInt] | None = None
    tags: list[str] | None = None
    history: list[dict[str, Any]] | None = None


class ExportBody(BaseModel):
    out: str = ""


class SearchBody(BaseModel):
    question: str
    top_k: int = 8
    work_ids: list[StrictInt] | None = None
    tags: list[str] | None = None


class TestSettingsBody(BaseModel):
    kind: str = "text"
    overrides: dict[str, Any] | None = None


def _eval_dir() -> Path:
    return config.get_path("DATA_DIR") / "eval"


def _eval_file() -> Path:
    return _eval_dir() / "queries.jsonl"


def _classify(text: str) -> dict:
    auto_ids, douyin, skipped = [], 0, 0
    matches = list(URL_RE.finditer(text))
    for i, m in enumerate(matches):
        u = m.group(0)
        if not ingest.is_valid_http_url(u):
            logger.warning("跳过非法链接: %s", u)
            skipped += 1
            continue
        pre_start = matches[i - 1].end() if i > 0 else 0
        title = _title_from_context(text[pre_start:m.start()])
        if DOUYIN_RE.search(u):
            with closing(connect()) as conn:
                if not conn.execute("SELECT 1 FROM works WHERE source_ref=?", (u,)).fetchone():
                    conn.execute(
                        "INSERT INTO works (source_type, source_ref, title, status) "
                        "VALUES ('douyin_link', ?, ?, 'pending_link')",
                        (u, title),
                    )
                    conn.commit()
                    douyin += 1
                else:
                    skipped += 1
            continue
        try:
            ids = ingest.add(u, title=title)
        except (SystemExit, ValueError) as e:
            logger.warning("跳过 %s: %s", u, e)
            skipped += 1
            continue
        if not ids:
            skipped += 1
        auto_ids.extend(ids)
    return {"auto_ids": auto_ids, "douyin": douyin, "skipped": skipped}


@app.get("/api/health")
def api_health():
    settings = config.load_settings()
    text_ok = llm.is_text_configured(settings)
    vision_ok = llm.is_vision_configured(settings)
    mode = "hybrid" if (text_ok or vision_ok) else "zero_key"
    with closing(connect()) as conn:
        return {
            "ok": True,
            "version": __version__,
            "mode": mode,
            "text_configured": text_ok,
            "vision_configured": vision_ok,
            "embed_mode": settings["embed_mode"],
            "db": {
                "works": conn.execute("SELECT COUNT(*) FROM works").fetchone()[0],
                "done": conn.execute("SELECT COUNT(*) FROM works WHERE status='done'").fetchone()[0],
                "chunks": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
                "keyframes": conn.execute("SELECT COUNT(*) FROM keyframes").fetchone()[0],
                "notes": conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0],
            },
        }


@app.get("/api/settings")
def api_get_settings():
    settings = config.load_settings()
    return {
        "ok": True,
        "settings": config.get_public_settings(),
        "text_configured": llm.is_text_configured(settings),
        "vision_configured": llm.is_vision_configured(settings),
        "env_overridden": config.get_env_overridden_keys(),
    }


@app.put("/api/settings")
def api_put_settings(patch: dict[str, Any]):
    try:
        public = config.save_settings(patch)
    except (ValueError, TypeError) as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
    settings = config.load_settings()
    return {
        "ok": True,
        "settings": public,
        "text_configured": llm.is_text_configured(settings),
        "vision_configured": llm.is_vision_configured(settings),
        "env_overridden": config.get_env_overridden_keys(),
    }


@app.post("/api/settings/test")
def api_test_settings(body: TestSettingsBody):
    try:
        return llm.test_connection(body.kind, overrides=body.overrides)
    except (ValueError, TypeError) as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)


@app.post("/api/submit")
def api_submit(body: SubmitBody):
    if not (body.text or "").strip():
        return JSONResponse({"ok": False, "message": "没有识别到链接"}, status_code=400)
    r = _classify(body.text)
    if not r["auto_ids"] and not r["douyin"]:
        msg = "没有识别到有效新链接" if r["skipped"] else "没有识别到链接"
        return JSONResponse(
            {"ok": False, "message": msg, "skipped": r["skipped"]},
            status_code=400,
        )
    for wid in r["auto_ids"]:
        pipeline.enqueue(wid, priority=PRIORITY_HIGH)
    logger.info(
        "提交：自动处理 %d，抖音待解析 %d，跳过 %d",
        len(r["auto_ids"]), r["douyin"], r["skipped"],
    )
    return {
        "ok": True,
        "queued": len(r["auto_ids"]),
        "douyin": r["douyin"],
        "skipped": r["skipped"],
    }


@app.post("/api/process-inbox")
def api_process_inbox():
    inbox = config.get_inbox_dir()
    if not inbox.is_dir():
        return {"ok": True, "queued": 0, "message": "inbox 不存在"}
    try:
        ids = ingest.add(str(inbox))
    except SystemExit as e:
        return {"ok": True, "queued": 0, "message": str(e)}
    for wid in ids:
        pipeline.enqueue(wid, priority=PRIORITY_HIGH)
    return {
        "ok": True,
        "queued": len(ids),
        "message": f"新入库 {len(ids)} 个视频" if ids else "inbox 里没有新视频",
    }


@app.post("/api/retry/{work_id}")
def api_retry(work_id: int):
    with closing(connect()) as conn:
        if not conn.execute("SELECT 1 FROM works WHERE id=?", (work_id,)).fetchone():
            return JSONResponse({"ok": False}, status_code=404)
    pipeline.enqueue(work_id, priority=PRIORITY_HIGH)
    return {"ok": True}


@app.post("/api/delete/{work_id}")
def api_delete(work_id: int):
    with closing(connect()) as conn:
        w = conn.execute("SELECT file_path FROM works WHERE id=?", (work_id,)).fetchone()
        if not w:
            return JSONResponse({"ok": False}, status_code=404)
        conn.execute("DELETE FROM works WHERE id=?", (work_id,))
        for tbl in ("chunks", "segments", "keyframes", "notes"):
            conn.execute(f"DELETE FROM {tbl} WHERE work_id=?", (work_id,))
        conn.commit()
    sources_dir = config.get_path("SOURCES_DIR").resolve()
    if w["file_path"]:
        p = Path(w["file_path"]).resolve()
        if p.is_relative_to(sources_dir):
            if p.parent.name.isdigit():
                shutil.rmtree(p.parent, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
    shutil.rmtree(config.get_path("ASSETS_DIR") / f"{work_id:04d}", ignore_errors=True)
    logger.info("已删除 work %d", work_id)
    return {"ok": True}


@app.post("/api/export")
def api_export(body: ExportBody):
    from .export_obsidian import export_all
    out_dir = (
        (body.out or "").strip()
        or config.load_settings()["export_dir"]
        or str(config.get_path("EXPORT_DIR"))
    )
    try:
        notes = export_all(out_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        return JSONResponse({"ok": False, "message": f"导出失败: {exc}"}, status_code=400)
    logger.info("导出 %d 个笔记 -> %s", len(notes), out_dir)
    return {"ok": True, "count": len(notes)}


def _validate_asset_filename(filename: str) -> bool:
    return bool(
        filename
        and "\x00" not in filename
        and "/" not in filename
        and "\\" not in filename
        and ".." not in filename
        and Path(filename).name == filename
    )


def _resolve_asset_file(work_id: int, filename: str) -> tuple[Path | None, int]:
    """Validate and resolve a keyframe file under ASSETS_DIR/{work_id:04d}."""
    if work_id <= 0 or not _validate_asset_filename(filename):
        return None, 403
    if Path(filename).suffix.lower() not in _ASSET_EXTS:
        return None, 403
    work_assets = (config.get_path("ASSETS_DIR") / f"{work_id:04d}").resolve()
    target = (work_assets / filename).resolve()
    if not target.is_relative_to(work_assets) or target == work_assets:
        return None, 403
    if not target.exists():
        return None, 404
    if not target.is_file():
        return None, 403
    return target, 200


def _keyframe_asset_url(work_id: int, stored_path: str | None) -> tuple[str, str]:
    raw = (stored_path or "").strip()
    if not raw:
        return "", ""
    p = Path(raw)
    filename = p.name
    if not _validate_asset_filename(filename):
        return filename, ""
    if p.is_absolute() or p.parent != Path("."):
        work_assets = (config.get_path("ASSETS_DIR") / f"{work_id:04d}").resolve()
        try:
            resolved_stored = p.expanduser().resolve()
        except OSError:
            return filename, ""
        # Allow portable data-dir relocation when stored path belongs to assets/<work_id:04d>/
        is_relocated_work_asset = (
            p.parent.name == f"{work_id:04d}" and p.parent.parent.name == "assets"
        )
        if not resolved_stored.is_relative_to(work_assets) and not is_relocated_work_asset:
            return filename, ""
    target, status = _resolve_asset_file(work_id, filename)
    if status == 200 and target is not None:
        return filename, f"/api/assets/{work_id}/{filename}"
    return filename, ""


def _build_work_detail(conn, work_id: int) -> dict[str, Any] | None:
    w = conn.execute("SELECT * FROM works WHERE id=?", (work_id,)).fetchone()
    if not w:
        return None
    chunks_cnt = conn.execute("SELECT COUNT(*) FROM chunks WHERE work_id=?", (work_id,)).fetchone()[0]
    kf_rows = conn.execute(
        "SELECT id, t_s, path, ocr_text, visual_desc FROM keyframes WHERE work_id=? ORDER BY t_s, id",
        (work_id,),
    ).fetchall()
    note_rows = conn.execute(
        "SELECT id, idx, t_s, point, detail FROM notes WHERE work_id=? ORDER BY idx, id",
        (work_id,),
    ).fetchall()
    seg_rows = conn.execute(
        "SELECT idx, start_s, end_s, text FROM segments WHERE work_id=? ORDER BY idx",
        (work_id,),
    ).fetchall()

    source_ref = w["source_ref"] or ""
    parsed_summary = media_links.parse_summary(w["summary"])
    has_local = media_links.has_local_media(w["source_type"], w["file_path"])

    notes_list = [
        {
            "id": n["id"],
            "idx": n["idx"],
            "t_s": n["t_s"],
            "point": n["point"],
            "detail": n["detail"] or "",
            "external_url": media_links.timestamped_external_url(source_ref, n["t_s"]),
        }
        for n in note_rows
    ]
    segments_list = [
        {
            "idx": s["idx"],
            "start_s": s["start_s"],
            "end_s": s["end_s"],
            "text": s["text"],
        }
        for s in seg_rows
    ]
    keyframes_list = []
    for k in kf_rows:
        fname, url = _keyframe_asset_url(work_id, k["path"])
        keyframes_list.append({
            "id": k["id"],
            "t_s": k["t_s"],
            "filename": fname,
            "url": url,
            "ocr_text": k["ocr_text"] or "",
            "visual_desc": k["visual_desc"] or "",
            "external_url": media_links.timestamped_external_url(source_ref, k["t_s"]),
        })

    work_obj = {
        "id": w["id"],
        "title": w["title"] or "",
        "author": w["author"] or "",
        "source_type": w["source_type"],
        "source_ref": source_ref,
        "duration_s": w["duration_s"] or 0,
        "status": w["status"],
        "error": w["error"],
        "has_local_media": has_local,
        "summary": parsed_summary,
        "created_at": w["created_at"],
        "updated_at": w["updated_at"],
        "chunks": chunks_cnt,
        "keyframes": len(keyframes_list),
        "notes": len(notes_list),
    }
    return {
        "work": work_obj,
        "notes": notes_list,
        "segments": segments_list,
        "keyframes": keyframes_list,
    }


def _parse_note_t_s(raw_t: Any, duration_s: float) -> tuple[float | None, str | None]:
    if raw_t is None or isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
        return None, "t_s 必须是数字"
    val = float(raw_t)
    if not math.isfinite(val) or val < 0:
        return None, "t_s 必须为非负有限数字"
    if duration_s > 0 and val > duration_s + 5:
        return None, f"t_s ({val:.1f}s) 超出作品时长 ({duration_s:.1f}s)"
    return val, None


def _safe_note_embedding(point: str, detail: str) -> bytes | None:
    text = f"{point}。{detail}" if detail else point
    try:
        vec = embedder.embed([text])[0]
        return embedder.to_blob(vec)
    except (RuntimeError, ValueError, OSError, ImportError, httpx.HTTPError) as exc:
        logger.warning("知识卡片向量化失败，已安全置空: %s", exc)
        return None


def _format_card_item(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "work_id": c["work_id"],
        "title": c["title"],
        "t_s": c["t_s"],
        "point": c["point"],
        "detail": c["detail"],
        "score": c["score"],
        "external_url": c.get("external_url", ""),
        "has_local_media": bool(c.get("has_local_media", False)),
    }


def _format_hit_item(h: dict[str, Any]) -> dict[str, Any]:
    return {
        "work_id": h["work_id"],
        "title": h["title"],
        "start_s": h["start_s"],
        "end_s": h["end_s"],
        "text": h["text"],
        "score": h["score"],
        "evidence_types": list(h.get("evidence_types") or []),
        "external_url": h.get("external_url", ""),
        "has_local_media": bool(h.get("has_local_media", False)),
    }


@app.get("/api/assets/{work_id}/{filename:path}")
def api_asset(work_id: int, filename: str):
    target, status = _resolve_asset_file(work_id, filename)
    if status != 200 or target is None:
        msg = "禁止访问或文件类型非法" if status == 403 else "关键帧文件不存在"
        return JSONResponse({"ok": False, "message": msg}, status_code=status)
    media_type = _ASSET_MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
    return FileResponse(target, media_type=media_type)


@app.get("/api/works")
def api_works():
    conn = connect()
    try:
        rows = conn.execute(
            """SELECT w.id, w.status, w.title, w.source_type, w.source_ref, w.file_path,
                      w.duration_s, w.error, w.summary, w.created_at,
                      (SELECT COUNT(*) FROM chunks c WHERE c.work_id=w.id) AS chunks,
                      (SELECT COUNT(*) FROM keyframes k WHERE k.work_id=w.id) AS keyframes,
                      (SELECT COUNT(*) FROM notes n WHERE n.work_id=w.id) AS notes
               FROM works w ORDER BY w.id DESC"""
        ).fetchall()
        pending = conn.execute(
            "SELECT COUNT(*) FROM works WHERE status IN "
            "('new','transcribed','keyed','visioned','chunked')"
        ).fetchone()[0]
        done_total = conn.execute(
            "SELECT COUNT(*) FROM works WHERE status='done'"
        ).fetchone()[0]
        cur = pipeline.current
        cur_is_pending = bool(cur) and bool(conn.execute(
            "SELECT 1 FROM works WHERE id=? AND status!='done'", (cur,)
        ).fetchone())

        vision_ok = llm.is_vision_configured()
        text_ok = llm.is_text_configured()
        backfilling = 0
        if vision_ok or text_ok:
            conds = []
            if vision_ok:
                conds.append(
                    "EXISTS(SELECT 1 FROM keyframes k WHERE k.work_id=w.id AND k.visual_desc='')"
                )
            if text_ok:
                conds.append("NOT EXISTS(SELECT 1 FROM notes n WHERE n.work_id=w.id)")
            backfilling = conn.execute(
                f"SELECT COUNT(*) FROM works w WHERE w.status='done' AND ({' OR '.join(conds)})"
            ).fetchone()[0]

        works_out = []
        for r in rows:
            parsed = media_links.parse_summary(r["summary"])
            works_out.append({
                "id": r["id"],
                "status": r["status"],
                "title": r["title"],
                "source_type": r["source_type"],
                "source_ref": r["source_ref"],
                "duration_s": r["duration_s"],
                "error": r["error"],
                "chunks": r["chunks"],
                "keyframes": r["keyframes"],
                "notes": r["notes"],
                "tags": parsed["tags"],
                "one_sentence": parsed["one_sentence"],
                "has_local_media": media_links.has_local_media(
                    r["source_type"], r["file_path"]
                ),
                "created_at": r["created_at"],
            })

        return {
            "works": works_out,
            "queue": {
                "waiting": max(pending - (1 if cur_is_pending else 0), 0),
                "current": cur,
                "done": done_total,
                "failed": pipeline.failed_count,
                "backfilling": backfilling,
            },
        }
    finally:
        conn.close()


@app.get("/api/works/{work_id}")
def api_work_detail(work_id: int):
    conn = connect()
    try:
        detail = _build_work_detail(conn, work_id)
        if not detail:
            return JSONResponse({"ok": False, "message": "作品不存在"}, status_code=404)
        return detail
    finally:
        conn.close()


@app.patch("/api/works/{work_id}")
def api_update_work(work_id: int, body: dict[str, Any]):
    if not isinstance(body, dict) or ("title" not in body and "tags" not in body):
        return JSONResponse({"ok": False, "message": "请提供 title 或 tags"}, status_code=400)

    new_title: str | None = None
    if "title" in body:
        raw_title = body["title"]
        if not isinstance(raw_title, str):
            return JSONResponse({"ok": False, "message": "title 必须是字符串"}, status_code=400)
        new_title = raw_title.strip()
        if not new_title:
            return JSONResponse({"ok": False, "message": "title 不能为空"}, status_code=400)
        if len(new_title) > 300:
            return JSONResponse({"ok": False, "message": "title 长度不能超过 300 字符"}, status_code=400)

    new_tags: list[str] | None = None
    if "tags" in body:
        raw_tags = body["tags"]
        if not isinstance(raw_tags, list) or any(not isinstance(t, str) for t in raw_tags):
            return JSONResponse({"ok": False, "message": "tags 必须是字符串列表"}, status_code=400)
        new_tags = media_links.clean_tags(raw_tags, max_count=20)

    conn = connect()
    try:
        w = conn.execute("SELECT id, summary FROM works WHERE id=?", (work_id,)).fetchone()
        if not w:
            return JSONResponse({"ok": False, "message": "作品不存在"}, status_code=404)

        updates: dict[str, Any] = {}
        if new_title is not None:
            updates["title"] = new_title
        if new_tags is not None:
            summary_obj = media_links.parse_summary(w["summary"])
            summary_obj["tags"] = new_tags
            updates["summary"] = json.dumps(summary_obj, ensure_ascii=False)

        from .db import touch
        touch(conn, work_id, **updates)
        detail = _build_work_detail(conn, work_id)
        return {"ok": True, "work": detail["work"] if detail else {}}
    finally:
        conn.close()


@app.post("/api/works/{work_id}/notes")
def api_create_note(work_id: int, body: dict[str, Any]):
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "message": "请求体必须是 JSON 对象"}, status_code=400)
    raw_point = body.get("point")
    if not isinstance(raw_point, str) or not raw_point.strip():
        return JSONResponse({"ok": False, "message": "point 不能为空且必须是字符串"}, status_code=400)
    point = raw_point.strip()

    raw_detail = body.get("detail", "")
    if raw_detail is None:
        detail = ""
    elif not isinstance(raw_detail, str):
        return JSONResponse({"ok": False, "message": "detail 必须是字符串"}, status_code=400)
    else:
        detail = raw_detail.strip()

    raw_t = body.get("t_s", 0.0)
    t_s_prelim, err_msg_prelim = _parse_note_t_s(raw_t, 0.0)
    if err_msg_prelim or t_s_prelim is None:
        return JSONResponse({"ok": False, "message": err_msg_prelim}, status_code=400)

    with closing(connect()) as conn:
        w = conn.execute(
            "SELECT id, duration_s, source_ref FROM works WHERE id=?",
            (work_id,),
        ).fetchone()
        conn.commit()
    if not w:
        return JSONResponse({"ok": False, "message": "作品不存在"}, status_code=404)

    t_s, err_msg = _parse_note_t_s(raw_t, float(w["duration_s"] or 0.0))
    if err_msg or t_s is None:
        return JSONResponse({"ok": False, "message": err_msg}, status_code=400)

    emb = _safe_note_embedding(point, detail)

    with closing(connect()) as conn:
        note_id = 0
        next_idx = 0
        for attempt in range(8):
            try:
                conn.execute("BEGIN IMMEDIATE")
                if not conn.execute("SELECT 1 FROM works WHERE id=?", (work_id,)).fetchone():
                    conn.rollback()
                    return JSONResponse({"ok": False, "message": "作品不存在"}, status_code=404)
                next_idx = conn.execute(
                    "SELECT COALESCE(MAX(idx), -1) + 1 FROM notes WHERE work_id=?",
                    (work_id,),
                ).fetchone()[0]
                cur = conn.execute(
                    "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) "
                    "VALUES (?,?,?,?,?,?)",
                    (work_id, next_idx, t_s, point, detail, emb),
                )
                note_id = int(cur.lastrowid)
                conn.commit()
                break
            except sqlite3.IntegrityError:
                conn.rollback()
                if attempt == 7:
                    raise
        return {
            "ok": True,
            "note": {
                "id": note_id,
                "idx": next_idx,
                "t_s": t_s,
                "point": point,
                "detail": detail,
                "external_url": media_links.timestamped_external_url(w["source_ref"], t_s),
            },
        }


@app.patch("/api/notes/{note_id}")
def api_update_note(note_id: int, body: dict[str, Any]):
    if not isinstance(body, dict) or not any(k in body for k in ("point", "detail", "t_s")):
        return JSONResponse({"ok": False, "message": "请提供需要更新的字段"}, status_code=400)

    new_point: str | None = None
    if "point" in body:
        raw_point = body["point"]
        if not isinstance(raw_point, str) or not raw_point.strip():
            return JSONResponse({"ok": False, "message": "point 不能为空且必须是字符串"}, status_code=400)
        new_point = raw_point.strip()

    new_detail: str | None = None
    if "detail" in body:
        raw_detail = body["detail"]
        if raw_detail is None:
            new_detail = ""
        elif not isinstance(raw_detail, str):
            return JSONResponse({"ok": False, "message": "detail 必须是字符串"}, status_code=400)
        else:
            new_detail = raw_detail.strip()

    conn = connect()
    try:
        row = conn.execute(
            """SELECT n.id, n.work_id, n.idx, n.t_s, n.point, n.detail,
                      w.duration_s, w.source_ref
               FROM notes n JOIN works w ON w.id = n.work_id
               WHERE n.id = ?""",
            (note_id,),
        ).fetchone()
        if not row:
            return JSONResponse({"ok": False, "message": "知识卡片不存在"}, status_code=404)

        final_point = new_point if new_point is not None else row["point"]
        final_detail = new_detail if new_detail is not None else (row["detail"] or "")
        final_t_s = float(row["t_s"] or 0.0)
        if "t_s" in body:
            parsed_t, err_msg = _parse_note_t_s(body["t_s"], float(row["duration_s"] or 0.0))
            if err_msg or parsed_t is None:
                return JSONResponse({"ok": False, "message": err_msg}, status_code=400)
            final_t_s = parsed_t

        emb = _safe_note_embedding(final_point, final_detail)
        conn.execute(
            "UPDATE notes SET point=?, detail=?, t_s=?, embedding=? WHERE id=?",
            (final_point, final_detail, final_t_s, emb, note_id),
        )
        conn.commit()
        return {
            "ok": True,
            "note": {
                "id": note_id,
                "idx": row["idx"],
                "t_s": final_t_s,
                "point": final_point,
                "detail": final_detail,
                "external_url": media_links.timestamped_external_url(
                    row["source_ref"], final_t_s
                ),
            },
        }
    finally:
        conn.close()


@app.delete("/api/notes/{note_id}")
def api_delete_note(note_id: int):
    conn = connect()
    try:
        cur = conn.execute("DELETE FROM notes WHERE id=?", (note_id,))
        conn.commit()
        if cur.rowcount == 0:
            return JSONResponse({"ok": False, "message": "知识卡片不存在"}, status_code=404)
        return {"ok": True}
    finally:
        conn.close()


@app.post("/api/ask")
def api_ask(body: AskBody):
    logger.info("提问: %s", body.question)
    r = retrieve.ask(
        body.question,
        work_ids=body.work_ids,
        tags=body.tags,
        history=body.history,
    )
    return {
        "answer": r["answer"],
        "query_id": r.get("query_id"),
        "cards": [_format_card_item(c) for c in r.get("cards", [])],
        "hits": [_format_hit_item(h) for h in r["hits"]],
    }


@app.post("/api/ask/stream")
def api_ask_stream(body: AskBody):
    logger.info("流式提问: %s", body.question)

    def event_iter():
        for ev in retrieve.ask_stream(
            body.question,
            work_ids=body.work_ids,
            tags=body.tags,
            history=body.history,
        ):
            data = dict(ev["data"])
            if ev["event"] == "context":
                data["cards"] = [_format_card_item(c) for c in data.get("cards", [])]
                data["hits"] = [_format_hit_item(h) for h in data.get("hits", [])]
            payload = json.dumps(data, ensure_ascii=False)
            yield f"event: {ev['event']}\ndata: {payload}\n\n"

    return StreamingResponse(
        event_iter(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/search")
def api_search(body: SearchBody):
    """纯检索不生成回答（标注工具/评测跑批用，不烧 LLM 配额）。"""
    q = (body.question or "").strip()
    if len(q) < 2 or not re.search(r"[\u4e00-\u9fffA-Za-z]", q):
        return {"hits": []}
    hits = retrieve.search(
        q,
        top_k=max(1, min(body.top_k, 30)),
        work_ids=body.work_ids,
        tags=body.tags,
    )
    return {"hits": [_format_hit_item(h) for h in hits]}


@app.get("/api/queries")
def api_queries(limit: int = 30):
    if limit < 1 or limit > 100:
        return JSONResponse(
            {"ok": False, "message": "limit 必须在 1 到 100 之间"},
            status_code=400,
        )
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT id, question, answer, hit_work_ids, created_at "
            "FROM queries ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        items = []
        for r in rows:
            try:
                raw_ids = json.loads(r["hit_work_ids"]) if r["hit_work_ids"] else []
                hit_ids = [
                    int(x)
                    for x in raw_ids
                    if isinstance(x, (int, float, str)) and not isinstance(x, bool)
                ] if isinstance(raw_ids, list) else []
            except (json.JSONDecodeError, TypeError, ValueError):
                hit_ids = []
            items.append({
                "id": r["id"],
                "question": r["question"],
                "answer": r["answer"] or "",
                "hit_work_ids": hit_ids,
                "created_at": r["created_at"],
            })
        return {"ok": True, "queries": items}
    finally:
        conn.close()


@app.delete("/api/queries/{query_id}")
def api_delete_query(query_id: int):
    conn = connect()
    try:
        cur = conn.execute("DELETE FROM queries WHERE id=?", (query_id,))
        conn.commit()
        if cur.rowcount == 0:
            return JSONResponse({"ok": False, "message": "提问记录不存在"}, status_code=404)
        return {"ok": True}
    finally:
        conn.close()


def _parse_http_range(rng: str, size: int) -> tuple[int, int] | None:
    """Parse single byte-range header. Returns (start, end) or None if unsatisfiable."""
    m = RANGE_RE.match(rng.strip())
    if not m:
        return None
    start_s, end_s = m.groups()
    if (not start_s and not end_s) or size <= 0:
        return None
    if not start_s:
        suffix = int(end_s)
        if suffix <= 0:
            return None
        return max(0, size - suffix), size - 1
    start = int(start_s)
    if start >= size:
        return None
    if not end_s:
        return start, size - 1
    end = min(int(end_s), size - 1)
    if start > end:
        return None
    return start, end


@app.get("/api/media/{work_id}")
def api_media(work_id: int, request: Request):
    """原视频流（带安全校验与合规 Range 支持）。"""
    with closing(connect()) as conn:
        w = conn.execute(
            "SELECT source_type, file_path FROM works WHERE id=?", (work_id,)
        ).fetchone()
    if not w or not w["file_path"]:
        return JSONResponse({"ok": False, "message": "源文件不在本机"}, status_code=404)
    p = Path(w["file_path"]).expanduser().resolve()
    if not p.is_file():
        return JSONResponse({"ok": False, "message": "源文件不在本机"}, status_code=404)
    ext = p.suffix.lower()
    if ext not in VIDEO_EXTS:
        return JSONResponse({"ok": False, "message": "非法的媒体文件类型"}, status_code=403)
    if w["source_type"] != "file":
        sources_dir = config.get_path("SOURCES_DIR").resolve()
        if not p.is_relative_to(sources_dir):
            return JSONResponse({"ok": False, "message": "禁止访问受管目录之外的路径"}, status_code=403)

    media_type = _VIDEO_MIME_TYPES.get(ext, "video/mp4")
    size = p.stat().st_size
    rng = request.headers.get("range")
    if rng is not None:
        parsed = _parse_http_range(rng, size)
        if parsed is None:
            return JSONResponse(
                {"ok": False, "message": "Requested Range Not Satisfiable"},
                status_code=416,
                headers={"Content-Range": f"bytes */{size}"},
            )
        start, end = parsed
        status = 206
    else:
        if size == 0:
            return Response(
                status_code=200,
                media_type=media_type,
                headers={"Accept-Ranges": "bytes", "Content-Length": "0"},
            )
        start, end, status = 0, size - 1, 200

    length = end - start + 1

    def iter_file():
        with open(p, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                buf = f.read(min(1 << 20, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                yield buf

    headers = {"Accept-Ranges": "bytes", "Content-Length": str(length)}
    if status == 206:
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    return StreamingResponse(
        iter_file(), status_code=status, media_type=media_type, headers=headers
    )


# ---- 评测集标注 ----


@app.get("/api/eval/works")
def api_eval_works():
    with closing(connect()) as conn:
        rows = conn.execute(
            "SELECT id, title, duration_s FROM works WHERE status='done' ORDER BY id"
        ).fetchall()
    return {"works": [dict(r) for r in rows]}


@app.get("/api/eval/queries-log")
def api_eval_queries_log():
    eval_file = _eval_file()
    annotated = set()
    if eval_file.exists():
        for line in eval_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                annotated.add(json.loads(line).get("query", "").strip())
    with closing(connect()) as conn:
        rows = conn.execute(
            "SELECT DISTINCT question FROM queries WHERE answer NOT LIKE '（生成回答失败%' "
            "ORDER BY rowid DESC LIMIT 200"
        ).fetchall()

    def usable(q: str) -> bool:
        q = q.strip()
        if len(q) < 5 or len(q) > 80:
            return False
        if not re.search(r"[\u4e00-\u9fffA-Za-z]", q):
            return False
        return len(set(q)) >= 4

    return {
        "questions": [
            r["question"]
            for r in rows
            if usable(r["question"]) and r["question"].strip() not in annotated
        ]
    }


@app.get("/api/eval/annotations")
def api_eval_list():
    eval_file = _eval_file()
    items = []
    if eval_file.exists():
        for line in eval_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
    return {"items": items}


@app.get("/api/eval/textsearch")
def api_eval_textsearch(q: str, limit: int = 40):
    qq = q.strip()
    if len(qq) < 2:
        return {"hits": []}
    with closing(connect()) as conn:
        rows = conn.execute(
            """SELECT s.work_id, w.title, s.start_s, s.end_s, s.text
               FROM segments s JOIN works w ON w.id = s.work_id
               WHERE s.text LIKE ? AND w.status='done'
               ORDER BY s.work_id, s.idx LIMIT ?""",
            (f"%{qq}%", min(limit, 100)),
        ).fetchall()
    return {"hits": [dict(r) for r in rows]}


class GoldSpan(BaseModel):
    work_id: int
    start_s: float
    end_s: float


@app.get("/api/eval/context/{work_id}")
def api_eval_context(work_id: int, start: float = 0, end: float = 0):
    with closing(connect()) as conn:
        segs = conn.execute(
            "SELECT start_s, end_s, text FROM segments WHERE work_id=? AND end_s>=? AND start_s<=? "
            "ORDER BY idx",
            (work_id, max(0.0, start - 25), end + 25),
        ).fetchall()
        kfs = conn.execute(
            "SELECT t_s, ocr_text, visual_desc FROM keyframes WHERE work_id=? AND t_s>=? AND t_s<=? "
            "ORDER BY t_s",
            (work_id, max(0.0, start - 5), end + 5),
        ).fetchall()
    return {
        "segments": [dict(r) for r in segs],
        "keyframes": [dict(r) for r in kfs if r["ocr_text"] or r["visual_desc"]],
    }


class EvalAnnotation(BaseModel):
    query: str
    qtype: str
    gold: list[GoldSpan]
    source: str = "human"


@app.post("/api/eval/annotations")
def api_eval_save(body: EvalAnnotation):
    if not body.query.strip():
        return JSONResponse({"ok": False, "message": "问题为空"}, status_code=400)
    if body.qtype not in ("single", "cross", "ooc"):
        return JSONResponse({"ok": False, "message": "类型必须是 single/cross/ooc"}, status_code=400)
    if body.qtype != "ooc" and not body.gold:
        return JSONResponse({"ok": False, "message": "该类型需要至少一个出处标注"}, status_code=400)
    with closing(connect()) as conn:
        for g in body.gold:
            if g.end_s <= g.start_s or g.start_s < 0:
                return JSONResponse(
                    {"ok": False, "message": f"时间段非法: {g.start_s}-{g.end_s}"},
                    status_code=400,
                )
            row = conn.execute("SELECT duration_s FROM works WHERE id=?", (g.work_id,)).fetchone()
            if not row:
                return JSONResponse(
                    {"ok": False, "message": f"作品 {g.work_id} 不存在"}, status_code=400
                )
            dur = row[0]
            if dur and g.end_s > dur + 5:
                return JSONResponse(
                    {"ok": False, "message": f"结束时间 {g.end_s:.0f}s 超出作品时长 {dur:.0f}s"},
                    status_code=400,
                )
    eval_dir = _eval_dir()
    eval_file = _eval_file()
    eval_dir.mkdir(parents=True, exist_ok=True)
    items = []
    if eval_file.exists():
        for line in eval_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
    items = [it for it in items if it["query"].strip() != body.query.strip()]
    max_no = 0
    for it in items:
        try:
            max_no = max(max_no, int(str(it.get("qid", "q0"))[1:]))
        except ValueError:
            continue
    qid = f"q{max_no + 1:03d}"
    items.append({
        "qid": qid,
        "query": body.query.strip(),
        "type": body.qtype,
        "gold": [g.model_dump() for g in body.gold],
        "source": body.source,
    })
    with open(eval_file, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    return {"ok": True, "qid": qid, "total": len(items)}


@app.delete("/api/eval/annotations/{qid}")
def api_eval_delete(qid: str):
    eval_file = _eval_file()
    if not eval_file.exists():
        return JSONResponse({"ok": False}, status_code=404)
    items = [json.loads(ln) for ln in eval_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rest = [it for it in items if it["qid"] != qid]
    with open(eval_file, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in rest)
    return {"ok": True, "removed": len(items) - len(rest)}


@app.get("/api/logs")
def api_logs(n: int = 120):
    if n < 1 or n > 2000:
        return JSONResponse(
            {"ok": False, "message": "n 必须在 1 到 2000 之间"},
            status_code=400,
        )
    log_path = get_log_path()
    if not log_path.exists():
        return {"lines": [], "log_name": log_path.name}
    with open(log_path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 64 * 1024))
        text = f.read().decode("utf-8", errors="replace")
    return {"lines": text.splitlines()[-n:], "log_name": log_path.name}


def _static_dir() -> Path:
    return (Path(__file__).resolve().parent / "static").resolve()


@app.get("/")
def index():
    return FileResponse(
        _static_dir() / "index.html",
        media_type="text/html; charset=utf-8",
    )


@app.get("/static/annotate.html")
def static_annotate():
    p = _static_dir() / "annotate.html"
    if not p.is_file():
        return JSONResponse({"ok": False}, status_code=404)
    return FileResponse(p, media_type="text/html; charset=utf-8")


@app.get("/static/{name}")
def static_file(name: str):
    static_dir = _static_dir()
    p = (static_dir / name).resolve()
    if not p.is_relative_to(static_dir) or not p.is_file():
        return JSONResponse({"ok": False}, status_code=404)
    media_type = _STATIC_MIME_TYPES.get(p.suffix.lower())
    return FileResponse(p, media_type=media_type, headers={"Cache-Control": "no-cache"})


def _format_url_host(host: str) -> str:
    clean = host.strip("[]")
    if clean in ("0.0.0.0", ""):
        return "127.0.0.1"
    if clean == "::":
        return "[::1]"
    if ":" in clean:
        return f"[{clean}]"
    return clean


def _probe_existing_videokb(host: str, port: int) -> bool:
    url_host = _format_url_host(host)
    try:
        resp = httpx.get(
            f"http://{url_host}:{port}/api/health",
            timeout=2.0,
            trust_env=False,
        )
        if resp.status_code == 200:
            data = resp.json()
            return bool(isinstance(data, dict) and data.get("ok") and "version" in data and "db" in data)
    except (httpx.HTTPError, ValueError):
        pass
    return False


def main(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise RuntimeError(f"端口号超出范围 (1-65535): {port}")
    log_path = setup_logging()
    import socket
    clean_host = host.strip("[]")
    try:
        infos = socket.getaddrinfo(clean_host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise RuntimeError(f"无效监听地址 {host}: {exc}") from exc

    busy = False
    for family, socktype, proto, _canon, sockaddr in infos:
        with socket.socket(family, socktype, proto) as s:
            try:
                s.bind(sockaddr)
                busy = False
                break
            except OSError:
                busy = True
    url_host = _format_url_host(clean_host)
    url = f"http://{url_host}:{port}"
    if busy:
        if open_browser and _probe_existing_videokb(clean_host, port):
            logger.info("VideoKB 已在运行，直接打开界面")
            webbrowser.open(url)
            return
        msg = f"端口 {clean_host}:{port} 已被占用，无法启动 VideoKB 服务"
        logger.error(msg)
        sys.exit(1)

    logger.info("VideoKB v%s 启动: %s  (日志: %s)", __version__, url, log_path)
    if open_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    import uvicorn
    uvicorn.run(app, host=clean_host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
