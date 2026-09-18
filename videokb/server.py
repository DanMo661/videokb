"""VideoKB local web app: link submit, inbox processing, QA, log viewer, eval annotation."""
from __future__ import annotations

import json
import logging
import queue
import re
import shutil
import threading
import webbrowser
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import ingest, retrieve
from .config import ASSETS_DIR, BASE_DIR, DATA_DIR, SOURCES_DIR
from .db import connect
from .logging_setup import LOG_PATH, setup_logging

logger = logging.getLogger("videokb.server")

URL_RE = re.compile(r"https?://[^\s'\"，,；;（）()<>]+")
DOUYIN_RE = re.compile(r"douyin\.com|iesdouyin", re.I)
TAG_RE = re.compile(r"#\s?\S+")
CJK_RE = re.compile(r"[\u4e00-\u9fff【】]")  # 含【】:锚点不吃开头括号、结尾保住】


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
    if m:  # 去掉开头剪贴板乱码（数字/拉丁杂讯）
        pre = pre[m.start():]
    last = None
    for i, ch in enumerate(pre):
        if CJK_RE.match(ch):
            last = i
    pre = pre[:last + 1].strip() if last is not None else pre
    return pre[:100]

app = FastAPI(title="VideoKB")
_task_q: queue.Queue[int] = queue.Queue()        # 高优先：新提交/用户重试
_backfill_q: queue.Queue[int] = queue.Queue()    # 低优先：自愈补洞，不挡新作品
_worker_state = {"current": None, "done": 0, "failed": 0}


def _worker() -> None:
    while True:
        if not _task_q.empty():
            wid, q = _task_q.get(), _task_q
        else:
            wid, q = _backfill_q.get(), _backfill_q
        _worker_state["current"] = wid
        try:
            ingest.process(wid, log=lambda m, _w=wid: logger.info("[work %s] %s", _w, m))
            _worker_state["done"] += 1
        except Exception as e:  # noqa: BLE001 - 失败留在 works.error，服务不死
            logger.exception("work %s 处理失败: %s", wid, e)
            _worker_state["failed"] += 1
        finally:
            _worker_state["current"] = None
            q.task_done()


threading.Thread(target=_worker, daemon=True).start()


def _resume_pending() -> None:
    """重启后把中断在中间态的任务重新入队（error 不自动重跑，防死循环）。
    done 但有空帧/无卡片的也入队自愈，带 1 小时冷却防重启风暴（QA 实测 429 期
    反复重启会整批重处理 40 分钟）。"""
    import time
    time.sleep(2)  # 等日志初始化
    conn = connect()
    rows = conn.execute(
        "SELECT id FROM works WHERE status IN "
        "('new','transcribed','keyed','visioned','chunked') ORDER BY id").fetchall()
    now = time.time()
    for r in conn.execute(
        "SELECT w.id, w.updated_at FROM works w WHERE w.status='done' AND ("
        "EXISTS(SELECT 1 FROM keyframes k WHERE k.work_id=w.id AND k.visual_desc='') "
        "OR NOT EXISTS(SELECT 1 FROM notes n WHERE n.work_id=w.id)) "
        "ORDER BY w.id").fetchall():
        try:  # updated_at 由 SQLite datetime('now') 写的是 UTC，须按 UTC 解析
            # （strptime+mktime 按本地时区会差 8h，冷却永不生效——nitpick 二轮实锤）
            import calendar
            touched = calendar.timegm(time.strptime(r["updated_at"], "%Y-%m-%d %H:%M:%S"))
        except (ValueError, TypeError):
            touched = 0
        if now - touched > 3600:
            rows.append(r)
    for r in rows:
        _backfill_q.put(r["id"])
    if rows:
        logger.info("恢复 %d 个未完成任务(低优先): %s", len(rows), [r["id"] for r in rows])


threading.Thread(target=_resume_pending, daemon=True).start()


class SubmitBody(BaseModel):
    text: str


class AskBody(BaseModel):
    question: str


def _classify(text: str) -> dict:
    """按 URL 逐条分流：抖音入 pending_link（标题取自分享文案），其余走自动通道。"""
    auto_ids, douyin, skipped = [], 0, 0
    matches = list(URL_RE.finditer(text))
    for i, m in enumerate(matches):
        u = m.group(0)
        pre_start = matches[i - 1].end() if i > 0 else 0
        title = _title_from_context(text[pre_start:m.start()])
        if DOUYIN_RE.search(u):
            conn = connect()
            if not conn.execute("SELECT 1 FROM works WHERE source_ref=?", (u,)).fetchone():
                conn.execute(
                    "INSERT INTO works (source_type, source_ref, title, status) "
                    "VALUES ('douyin_link', ?, ?, 'pending_link')", (u, title))
                conn.commit()
            douyin += 1
            continue
        try:
            ids = ingest.add(u, title=title)
        except SystemExit as e:
            logger.warning("跳过 %s: %s", u, e)
            skipped += 1
            continue
        auto_ids.extend(ids)
    return {"auto_ids": auto_ids, "douyin": douyin, "skipped": skipped}


@app.post("/api/submit")
def api_submit(body: SubmitBody):
    if not (body.text or "").strip():
        return JSONResponse({"ok": False, "message": "没有识别到链接"}, status_code=400)
    r = _classify(body.text)
    if not r["auto_ids"] and not r["douyin"]:
        return JSONResponse({"ok": False, "message": "没有识别到链接"}, status_code=400)
    for wid in r["auto_ids"]:
        _task_q.put(wid)
    logger.info("提交：自动处理 %d，抖音待解析 %d，跳过 %d",
                len(r["auto_ids"]), r["douyin"], r["skipped"])
    return {"ok": True, "queued": len(r["auto_ids"]), "douyin": r["douyin"],
            "skipped": r["skipped"]}


@app.post("/api/process-inbox")
def api_process_inbox():
    inbox = BASE_DIR / "inbox"
    if not inbox.is_dir():
        return {"ok": True, "queued": 0, "message": "inbox 不存在"}
    try:
        ids = ingest.add(str(inbox))
    except SystemExit as e:
        return {"ok": True, "queued": 0, "message": str(e)}
    for wid in ids:
        _task_q.put(wid)
    return {"ok": True, "queued": len(ids),
            "message": f"新入库 {len(ids)} 个视频" if ids else "inbox 里没有新视频"}


@app.post("/api/retry/{work_id}")
def api_retry(work_id: int):
    conn = connect()
    if not conn.execute("SELECT 1 FROM works WHERE id=?", (work_id,)).fetchone():
        return JSONResponse({"ok": False}, status_code=404)
    _task_q.put(work_id)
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
    if w["file_path"] and Path(w["file_path"]).is_relative_to(SOURCES_DIR):
        # 只清理由本软件下载的源文件，用户自己的文件不动
        p = Path(w["file_path"])
        shutil.rmtree(p.parent, ignore_errors=True) if p.parent.name.isdigit() else p.unlink(missing_ok=True)
    shutil.rmtree(ASSETS_DIR / f"{work_id:04d}", ignore_errors=True)  # 关键帧图
    logger.info("已删除 work %d", work_id)
    return {"ok": True}


class ExportBody(BaseModel):
    out: str


@app.post("/api/export")
def api_export(body: ExportBody):
    from .export_obsidian import export_all
    # WAL 模式读不阻塞写；上轮 409 在重启自愈风暴期把用户锁在外面 40 分钟（QA 实测），
    # 半途崩溃的真凶（标题斜杠）已修，改为直接导出（幂等，重复导出无害）
    notes = export_all(body.out)
    logger.info("导出 %d 个笔记 -> %s", len(notes), body.out)
    return {"ok": True, "count": len(notes)}


@app.get("/api/works")
def api_works():
    conn = connect()
    rows = conn.execute(
        """SELECT w.id, w.status, w.title, w.source_type, w.duration_s, w.error,
                  (SELECT COUNT(*) FROM chunks c WHERE c.work_id=w.id) AS chunks,
                  (SELECT COUNT(*) FROM keyframes k WHERE k.work_id=w.id) AS keyframes,
                  (SELECT COUNT(*) FROM notes n WHERE n.work_id=w.id) AS notes
           FROM works w ORDER BY w.id DESC""").fetchall()
    # waiting 以 DB 真实中间态为准；done 计数用 DB 口径（会话内计数在重启后归零，
    # QA 实测与库内 done 数对不上）。current 在补洞（done 作品）时不吃 pending 名额
    pending = conn.execute(
        "SELECT COUNT(*) FROM works WHERE status IN "
        "('new','transcribed','keyed','visioned','chunked')").fetchone()[0]
    done_total = conn.execute(
        "SELECT COUNT(*) FROM works WHERE status='done'").fetchone()[0]
    cur = _worker_state["current"]
    cur_is_pending = bool(cur) and bool(conn.execute(
        "SELECT 1 FROM works WHERE id=? AND status!='done'", (cur,)).fetchone())
    backfilling = conn.execute(
        "SELECT COUNT(*) FROM works w WHERE w.status='done' AND ("
        "EXISTS(SELECT 1 FROM keyframes k WHERE k.work_id=w.id AND k.visual_desc='') "
        "OR NOT EXISTS(SELECT 1 FROM notes n WHERE n.work_id=w.id))").fetchone()[0]
    return {"works": [dict(r) for r in rows], "queue": {
        "waiting": max(pending - (1 if cur_is_pending else 0), 0),
        "current": _worker_state["current"],
        "done": done_total, "failed": _worker_state["failed"],
        "backfilling": backfilling}}


@app.post("/api/ask")
def api_ask(body: AskBody):
    logger.info("提问: %s", body.question)
    r = retrieve.ask(body.question)
    return {"answer": r["answer"],
            "cards": [{"work_id": c["work_id"], "title": c["title"], "t_s": c["t_s"],
                       "point": c["point"], "detail": c["detail"], "score": c["score"]}
                      for c in r.get("cards", [])],
            "hits": [{"work_id": h["work_id"], "title": h["title"], "start_s": h["start_s"],
                      "end_s": h["end_s"], "text": h["text"], "score": h["score"]}
                     for h in r["hits"]]}


class SearchBody(BaseModel):
    question: str
    top_k: int = 8


@app.post("/api/search")
def api_search(body: SearchBody):
    """纯检索不生成回答（标注工具/评测跑批用，不烧 LLM 配额）。"""
    q = (body.question or "").strip()
    if len(q) < 2 or not re.search(r"[\u4e00-\u9fffA-Za-z]", q):
        return {"hits": []}  # 空串/纯标点/零宽不再静默返回默认 hits（QA 二轮）
    hits = retrieve.search(q, top_k=max(1, min(body.top_k, 30)))
    return {"hits": [{"work_id": h["work_id"], "title": h["title"],
                      "start_s": h["start_s"], "end_s": h["end_s"],
                      "text": h["text"], "score": h["score"]} for h in hits]}


@app.get("/api/media/{work_id}")
def api_media(work_id: int, request: Request):
    """原视频流（带 Range，供标注页定位试看）。只读 works 里登记的文件。"""
    conn = connect()
    w = conn.execute("SELECT file_path FROM works WHERE id=?", (work_id,)).fetchone()
    p = Path(w["file_path"]) if w and w["file_path"] else None
    if not p or not p.is_file():
        return JSONResponse({"ok": False, "message": "源文件不在本机"}, status_code=404)
    size = p.stat().st_size
    start, end, status = 0, size - 1, 200
    rng = request.headers.get("range", "")
    m = re.search(r"bytes=(\d*)-(\d*)", rng)
    if m and (m.group(1) or m.group(2)):
        if m.group(1):
            start = int(m.group(1))
        if m.group(2):
            end = min(int(m.group(2)), size - 1)
        status = 206

    def iter_file():
        with open(p, "rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                buf = f.read(min(1 << 20, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                yield buf

    headers = {"Accept-Ranges": "bytes"}
    if status == 206:
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    return StreamingResponse(iter_file(), status_code=status,
                             media_type="video/mp4", headers=headers)


# ---- 评测集标注（Phase 3）----

EVAL_DIR = DATA_DIR / "eval"
EVAL_FILE = EVAL_DIR / "queries.jsonl"


@app.get("/api/eval/works")
def api_eval_works():
    conn = connect()
    rows = conn.execute(
        "SELECT id, title, duration_s FROM works WHERE status='done' ORDER BY id").fetchall()
    return {"works": [dict(r) for r in rows]}


@app.get("/api/eval/queries-log")
def api_eval_queries_log():
    """历史真实提问（未标注的），标注时挑着用最真实。压测脏输入在源头滤掉。"""
    conn = connect()
    annotated = set()
    if EVAL_FILE.exists():
        for line in EVAL_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                annotated.add(json.loads(line).get("query", "").strip())
    rows = conn.execute(
        "SELECT DISTINCT question FROM queries WHERE answer NOT LIKE '（生成回答失败%' "
        "ORDER BY rowid DESC LIMIT 200").fetchall()
    def usable(q: str) -> bool:
        q = q.strip()
        if len(q) < 5 or len(q) > 80:          # 太短是误触，太长是压测
            return False
        if not re.search(r"[\u4e00-\u9fffA-Za-z]", q):  # 纯标点/符号
            return False
        if len(set(q)) < 4:                     # 单字符复读（"神经网络"×180）
            return False
        return True
    return {"questions": [r["question"] for r in rows
                          if usable(r["question"]) and r["question"].strip() not in annotated]}


@app.get("/api/eval/annotations")
def api_eval_list():
    items = []
    if EVAL_FILE.exists():
        for line in EVAL_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
    return {"items": items}


@app.get("/api/eval/textsearch")
def api_eval_textsearch(q: str, limit: int = 40):
    """转写原文直查（盲标通道）：不经系统检索排序，金标产生与被评系统解耦。"""
    qq = q.strip()
    if len(qq) < 2:
        return {"hits": []}
    conn = connect()
    rows = conn.execute(
        """SELECT s.work_id, w.title, s.start_s, s.end_s, s.text
           FROM segments s JOIN works w ON w.id = s.work_id
           WHERE s.text LIKE ? AND w.status='done'
           ORDER BY s.work_id, s.idx LIMIT ?""",
        (f"%{qq}%", min(limit, 100))).fetchall()
    return {"hits": [dict(r) for r in rows]}


class GoldSpan(BaseModel):
    work_id: int
    start_s: float
    end_s: float


@app.get("/api/eval/context/{work_id}")
def api_eval_context(work_id: int, start: float = 0, end: float = 0):
    """时间戳前后的转写原文 + 画面文字（标注核对出处用）。"""
    conn = connect()
    segs = conn.execute(
        "SELECT start_s, end_s, text FROM segments WHERE work_id=? AND end_s>=? AND start_s<=? "
        "ORDER BY idx", (work_id, max(0.0, start - 25), end + 25)).fetchall()
    kfs = conn.execute(
        "SELECT t_s, ocr_text, visual_desc FROM keyframes WHERE work_id=? AND t_s>=? AND t_s<=? "
        "ORDER BY t_s", (work_id, max(0.0, start - 5), end + 5)).fetchall()
    return {"segments": [dict(r) for r in segs],
            "keyframes": [dict(r) for r in kfs if r["ocr_text"] or r["visual_desc"]]}


class EvalAnnotation(BaseModel):
    query: str
    qtype: str  # single | cross | ooc
    gold: list[GoldSpan]
    source: str = "human"  # human | pilot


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
            return JSONResponse({"ok": False, "message": f"时间段非法: {g.start_s}-{g.end_s}"},
                                status_code=400)
        row = conn.execute("SELECT 1 FROM works WHERE id=?", (g.work_id,)).fetchone()
        if not row:
            return JSONResponse({"ok": False, "message": f"作品 {g.work_id} 不存在"}, status_code=400)
        # 上界校验：超时长金标在评测里永不命中，静默拉低指标（nitpick 一轮）
        dur = conn.execute("SELECT duration_s FROM works WHERE id=?", (g.work_id,)).fetchone()[0]
        if dur and g.end_s > dur + 5:
            return JSONResponse({"ok": False,
                                 "message": f"结束时间 {g.end_s:.0f}s 超出作品时长 {dur:.0f}s"},
                                status_code=400)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    if EVAL_FILE.exists():
        for line in EVAL_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
    items = [it for it in items if it["query"].strip() != body.query.strip()]
    # qid 取现存最大编号+1：len+1 在删除中间条目后会与现存条目撞号（nitpick 一轮实锤）
    max_no = 0
    for it in items:
        try:
            max_no = max(max_no, int(str(it.get("qid", "q0"))[1:]))
        except ValueError:
            continue
    qid = f"q{max_no + 1:03d}"
    items.append({"qid": qid, "query": body.query.strip(), "type": body.qtype,
                  "gold": [g.model_dump() for g in body.gold],
                  "source": body.source})
    with open(EVAL_FILE, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return {"ok": True, "qid": qid, "total": len(items)}


@app.delete("/api/eval/annotations/{qid}")
def api_eval_delete(qid: str):
    if not EVAL_FILE.exists():
        return JSONResponse({"ok": False}, status_code=404)
    items = [json.loads(l) for l in EVAL_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    rest = [it for it in items if it["qid"] != qid]
    with open(EVAL_FILE, "w", encoding="utf-8") as f:
        for it in rest:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return {"ok": True, "removed": len(items) - len(rest)}


@app.get("/api/logs")
def api_logs(n: int = 120):
    if not LOG_PATH.exists():
        return {"lines": []}
    with open(LOG_PATH, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 64 * 1024))
        text = f.read().decode("utf-8", errors="replace")
    return {"lines": text.splitlines()[-n:]}


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "videokb" / "static" / "index.html")


@app.get("/static/{name}")
def static_file(name: str):
    p = BASE_DIR / "videokb" / "static" / name
    if not p.is_file():
        return JSONResponse({"ok": False}, status_code=404)
    return FileResponse(p)


def main() -> None:
    setup_logging()
    import socket
    busy = False
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", 8765))
        except OSError:
            busy = True
    if busy:
        logger.info("VideoKB 已在运行，直接打开界面")
        webbrowser.open("http://127.0.0.1:8765")
        return
    logger.info("VideoKB 启动: http://127.0.0.1:8765  (日志: %s)", LOG_PATH)
    threading.Timer(1.5, webbrowser.open, args=("http://127.0.0.1:8765",)).start()
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")


if __name__ == "__main__":
    main()
