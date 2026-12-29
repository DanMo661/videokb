"""VideoKB local web app: link submit, inbox, QA, settings, log viewer, eval annotation."""
from __future__ import annotations

import calendar
import json
import logging
import re
import shutil
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from . import __version__, config, ingest, llm, retrieve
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
        conn = connect()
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
                    touched = calendar.timegm(time.strptime(r["updated_at"], "%Y-%m-%d %H:%M:%S"))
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


class ExportBody(BaseModel):
    out: str = ""


class SearchBody(BaseModel):
    question: str
    top_k: int = 8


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
            conn = connect()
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
    conn = connect()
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
    conn = connect()
    if not conn.execute("SELECT 1 FROM works WHERE id=?", (work_id,)).fetchone():
        return JSONResponse({"ok": False}, status_code=404)
    pipeline.enqueue(work_id, priority=PRIORITY_HIGH)
    return {"ok": True}


@app.post("/api/delete/{work_id}")
def api_delete(work_id: int):
    conn = connect()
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


@app.get("/api/works")
def api_works():
    conn = connect()
    rows = conn.execute(
        """SELECT w.id, w.status, w.title, w.source_type, w.duration_s, w.error,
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

    return {
        "works": [dict(r) for r in rows],
        "queue": {
            "waiting": max(pending - (1 if cur_is_pending else 0), 0),
            "current": cur,
            "done": done_total,
            "failed": pipeline.failed_count,
            "backfilling": backfilling,
        },
    }


@app.post("/api/ask")
def api_ask(body: AskBody):
    logger.info("提问: %s", body.question)
    r = retrieve.ask(body.question)
    return {
        "answer": r["answer"],
        "cards": [
            {
                "work_id": c["work_id"],
                "title": c["title"],
                "t_s": c["t_s"],
                "point": c["point"],
                "detail": c["detail"],
                "score": c["score"],
            }
            for c in r.get("cards", [])
        ],
        "hits": [
            {
                "work_id": h["work_id"],
                "title": h["title"],
                "start_s": h["start_s"],
                "end_s": h["end_s"],
                "text": h["text"],
                "score": h["score"],
            }
            for h in r["hits"]
        ],
    }


@app.post("/api/search")
def api_search(body: SearchBody):
    """纯检索不生成回答（标注工具/评测跑批用，不烧 LLM 配额）。"""
    q = (body.question or "").strip()
    if len(q) < 2 or not re.search(r"[\u4e00-\u9fffA-Za-z]", q):
        return {"hits": []}
    hits = retrieve.search(q, top_k=max(1, min(body.top_k, 30)))
    return {
        "hits": [
            {
                "work_id": h["work_id"],
                "title": h["title"],
                "start_s": h["start_s"],
                "end_s": h["end_s"],
                "text": h["text"],
                "score": h["score"],
            }
            for h in hits
        ]
    }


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
    conn = connect()
    w = conn.execute("SELECT source_type, file_path FROM works WHERE id=?", (work_id,)).fetchone()
    if not w or not w["file_path"]:
        return JSONResponse({"ok": False, "message": "源文件不在本机"}, status_code=404)
    p = Path(w["file_path"]).expanduser().resolve()
    if not p.is_file():
        return JSONResponse({"ok": False, "message": "源文件不在本机"}, status_code=404)
    if p.suffix.lower() not in VIDEO_EXTS:
        return JSONResponse({"ok": False, "message": "非法的媒体文件类型"}, status_code=403)
    if w["source_type"] != "file":
        sources_dir = config.get_path("SOURCES_DIR").resolve()
        if not p.is_relative_to(sources_dir):
            return JSONResponse({"ok": False, "message": "禁止访问受管目录之外的路径"}, status_code=403)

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
            return Response(status_code=200, media_type="video/mp4", headers={"Accept-Ranges": "bytes", "Content-Length": "0"})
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
    return StreamingResponse(iter_file(), status_code=status, media_type="video/mp4", headers=headers)


# ---- 评测集标注 ----


@app.get("/api/eval/works")
def api_eval_works():
    conn = connect()
    rows = conn.execute(
        "SELECT id, title, duration_s FROM works WHERE status='done' ORDER BY id"
    ).fetchall()
    return {"works": [dict(r) for r in rows]}


@app.get("/api/eval/queries-log")
def api_eval_queries_log():
    conn = connect()
    eval_file = _eval_file()
    annotated = set()
    if eval_file.exists():
        for line in eval_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                annotated.add(json.loads(line).get("query", "").strip())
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
    conn = connect()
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
    conn = connect()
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
    conn = connect()
    for g in body.gold:
        if g.end_s <= g.start_s or g.start_s < 0:
            return JSONResponse(
                {"ok": False, "message": f"时间段非法: {g.start_s}-{g.end_s}"},
                status_code=400,
            )
        row = conn.execute("SELECT duration_s FROM works WHERE id=?", (g.work_id,)).fetchone()
        if not row:
            return JSONResponse({"ok": False, "message": f"作品 {g.work_id} 不存在"}, status_code=400)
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
    log_path = get_log_path()
    if not log_path.exists():
        return {"lines": []}
    with open(log_path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 64 * 1024))
        text = f.read().decode("utf-8", errors="replace")
    return {"lines": text.splitlines()[-n:]}


def _static_dir() -> Path:
    return (Path(__file__).resolve().parent / "static").resolve()


@app.get("/")
def index():
    return FileResponse(_static_dir() / "index.html")


@app.get("/static/annotate.html")
def static_annotate():
    p = _static_dir() / "annotate.html"
    if not p.is_file():
        return JSONResponse({"ok": False}, status_code=404)
    return FileResponse(p)


@app.get("/static/{name}")
def static_file(name: str):
    static_dir = _static_dir()
    p = (static_dir / name).resolve()
    if not p.is_relative_to(static_dir) or not p.is_file():
        return JSONResponse({"ok": False}, status_code=404)
    return FileResponse(p)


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
