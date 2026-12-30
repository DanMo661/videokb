"""Native MCP Server for VideoKB (stdio & streamable-http transports)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import re
import socket
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
from pydantic import StrictInt

from . import __version__, ingest, llm, media_links, retrieve
from .db import connect
from .logging_setup import setup_logging

logger = logging.getLogger("videokb.mcp")

VALID_TRANSPORTS = ("stdio", "streamable-http")
DEFAULT_SERVER_BASE_URL = "http://127.0.0.1:8765"
_DOUYIN_RE = re.compile(r"douyin\.com|iesdouyin", re.IGNORECASE)


def _fmt_t(seconds: float | None) -> str:
    s = max(0, int(seconds or 0))
    return f"{s // 60:02d}:{s % 60:02d}"


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    if isinstance(val, bool):
        return default
    try:
        n = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def _validate_scope_args(
    tags: list[str] | None,
    work_ids: list[int] | None,
) -> tuple[list[str] | None, list[int] | None, str | None]:
    clean_work_ids: list[int] | None = None
    if work_ids is not None:
        if not isinstance(work_ids, list) or any(
            isinstance(x, bool) or not isinstance(x, int) for x in work_ids
        ):
            return None, None, "work_ids 必须是整数列表"
        if work_ids:
            clean_work_ids = list(work_ids)

    clean_tags: list[str] | None = None
    if tags is not None:
        if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
            return None, None, "tags 必须是字符串列表"
        stripped_tags = [t.strip() for t in tags if t.strip()]
        if stripped_tags:
            clean_tags = stripped_tags

    return clean_tags, clean_work_ids, None


def _format_card(c: dict[str, Any]) -> dict[str, Any]:
    t_s = c.get("t_s")
    return {
        "work_id": c["work_id"],
        "title": c["title"],
        "t_s": t_s,
        "timestamp": _fmt_t(t_s),
        "point": c["point"],
        "detail": c.get("detail") or "",
        "score": c["score"],
        "external_url": c.get("external_url", ""),
    }


def _format_hit(h: dict[str, Any]) -> dict[str, Any]:
    return {
        "work_id": h["work_id"],
        "title": h["title"],
        "start_s": h["start_s"],
        "end_s": h["end_s"],
        "timestamp": _fmt_t(h["start_s"]),
        "text": h["text"],
        "evidence_types": list(h.get("evidence_types") or []),
        "score": h["score"],
        "external_url": h.get("external_url", ""),
    }


def search_video_knowledge(
    query: str,
    top_k: StrictInt = 6,
    tags: list[str] | None = None,
    work_ids: list[StrictInt] | None = None,
    include_cards: bool = True,
) -> dict[str, Any]:
    """核心混合检索工具（零二次 LLM 调用、毫秒级返回知识卡片与原文片段及溯源时间戳）。

    当 tags 或 work_ids 传入空列表 []（或仅含空白标签）时视为未启用筛选，检索全库。
    """
    q = query.strip() if isinstance(query, str) else ""
    if not q:
        return {
            "ok": False,
            "error": "query 不能为空",
            "query": "",
            "cards": [],
            "hits": [],
            "citation_hint": "",
        }
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        return {
            "ok": False,
            "error": "top_k 必须是整数",
            "query": q,
            "cards": [],
            "hits": [],
            "citation_hint": "",
        }
    clean_tags, clean_wids, scope_err = _validate_scope_args(tags, work_ids)
    if scope_err:
        return {
            "ok": False,
            "error": scope_err,
            "query": q,
            "cards": [],
            "hits": [],
            "citation_hint": "",
        }

    k = _clamp_int(top_k, 6, 1, 20)
    with closing(connect()) as conn:
        hits = retrieve.search(
            q,
            top_k=k,
            conn=conn,
            work_ids=clean_wids,
            tags=clean_tags,
        )
        cards = (
            retrieve.search_notes(
                q,
                top_k=min(k, 6),
                conn=conn,
                work_ids=clean_wids,
                tags=clean_tags,
            )
            if include_cards
            else []
        )

    return {
        "ok": True,
        "query": q,
        "cards": [_format_card(c) for c in cards],
        "hits": [_format_hit(h) for h in hits],
        "citation_hint": (
            "回答时请优先参考 cards 中的核心结论并用 hits 原文片段核对细节；"
            "每个结论后请使用 [标题 mm:ss] 格式标注溯源时间戳，如命中条目包含 external_url 可一并提供直达链接。"
        ),
    }


def ask_videokb(
    question: str,
    top_k: StrictInt = 6,
    tags: list[str] | None = None,
    work_ids: list[StrictInt] | None = None,
) -> dict[str, Any]:
    """带来源检索问答（兼容 Zero-Key 纯本地检索模式与已配置大模型模式）。

    当 tags 或 work_ids 传入空列表 []（或仅含空白标签）时视为未启用筛选，检索全库。
    """
    q = question.strip() if isinstance(question, str) else ""
    if not q:
        return {
            "ok": False,
            "error": "question 不能为空",
            "answer": "",
            "cards": [],
            "hits": [],
            "mode": "invalid",
        }
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        return {
            "ok": False,
            "error": "top_k 必须是整数",
            "answer": "",
            "cards": [],
            "hits": [],
            "mode": "invalid",
        }
    clean_tags, clean_wids, scope_err = _validate_scope_args(tags, work_ids)
    if scope_err:
        return {
            "ok": False,
            "error": scope_err,
            "answer": "",
            "cards": [],
            "hits": [],
            "mode": "invalid",
        }

    k = _clamp_int(top_k, 6, 1, 20)
    res = retrieve.ask(q, top_k=k, work_ids=clean_wids, tags=clean_tags)
    hits = res.get("hits") or []
    cards = res.get("cards") or []
    if not hits and not cards:
        mode = "rejected"
    elif llm.is_text_configured():
        mode = "llm"
    else:
        mode = "zero_key"

    return {
        "ok": True,
        "answer": res.get("answer") or "",
        "cards": [_format_card(c) for c in cards],
        "hits": [_format_hit(h) for h in hits],
        "mode": mode,
        "query_id": res.get("query_id"),
    }


def list_videos(
    query: str = "",
    tag: str = "",
    status: str = "",
    limit: StrictInt = 20,
) -> dict[str, Any]:
    """浏览和筛选视频知识库馆藏，返回作品列表与全库标签计数。"""
    if isinstance(limit, bool) or not isinstance(limit, int):
        return {"ok": False, "error": "limit 必须是整数", "total": 0, "videos": [], "all_tags": []}
    lim = _clamp_int(limit, 20, 1, 100)
    q_low = query.strip().lower() if isinstance(query, str) else ""
    tag_filter = tag.strip() if isinstance(tag, str) else ""
    status_filter = status.strip() if isinstance(status, str) else ""

    with closing(connect()) as conn:
        rows = conn.execute(
            """SELECT w.id, w.title, w.status, w.duration_s, w.summary, w.source_ref,
                      (SELECT COUNT(*) FROM chunks c WHERE c.work_id=w.id) AS chunks,
                      (SELECT COUNT(*) FROM notes n WHERE n.work_id=w.id) AS notes
               FROM works w ORDER BY w.id DESC"""
        ).fetchall()

    tag_counts: dict[str, int] = {}
    matched: list[dict[str, Any]] = []
    for r in rows:
        parsed = media_links.parse_summary(r["summary"])
        w_tags = parsed["tags"]
        for t in w_tags:
            tag_counts[t] = tag_counts.get(t, 0) + 1

        if status_filter and r["status"] != status_filter:
            continue
        if tag_filter and tag_filter not in w_tags:
            continue
        if q_low:
            hay = "\n".join([
                str(r["title"] or ""),
                parsed["one_sentence"],
                " ".join(w_tags),
            ]).lower()
            if q_low not in hay:
                continue

        matched.append({
            "id": int(r["id"]),
            "title": str(r["title"] or ""),
            "status": str(r["status"] or ""),
            "duration_s": float(r["duration_s"] or 0.0),
            "duration": _fmt_t(r["duration_s"]),
            "tags": w_tags,
            "one_sentence": parsed["one_sentence"],
            "chunks": int(r["chunks"]),
            "notes": int(r["notes"]),
            "source_ref": str(r["source_ref"] or ""),
        })

    all_tags = [
        {"tag": t, "count": cnt}
        for t, cnt in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {
        "ok": True,
        "total": len(matched),
        "videos": matched[:lim],
        "all_tags": all_tags,
    }


def get_video_detail(
    work_id: StrictInt,
    include_transcript: bool = False,
    max_segments: StrictInt = 80,
) -> dict[str, Any]:
    """获取单篇视频的元数据、摘要、全部知识卡片及可选带时间戳转写段。"""
    if isinstance(work_id, bool) or not isinstance(work_id, int) or work_id <= 0:
        return {"ok": False, "error": "作品不存在"}
    if isinstance(max_segments, bool) or not isinstance(max_segments, int):
        return {"ok": False, "error": "max_segments 必须是整数"}

    seg_limit = _clamp_int(max_segments, 80, 1, 500)
    with closing(connect()) as conn:
        w = conn.execute("SELECT * FROM works WHERE id=?", (work_id,)).fetchone()
        if not w:
            return {"ok": False, "error": "作品不存在"}

        chunks_cnt = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE work_id=?", (work_id,)
        ).fetchone()[0]
        kf_cnt = conn.execute(
            "SELECT COUNT(*) FROM keyframes WHERE work_id=?", (work_id,)
        ).fetchone()[0]
        note_rows = conn.execute(
            "SELECT id, idx, t_s, point, detail FROM notes WHERE work_id=? ORDER BY idx, id",
            (work_id,),
        ).fetchall()

        total_segments = conn.execute(
            "SELECT COUNT(*) FROM segments WHERE work_id=?", (work_id,)
        ).fetchone()[0]
        seg_rows = (
            conn.execute(
                "SELECT idx, start_s, end_s, text FROM segments WHERE work_id=? "
                "ORDER BY idx LIMIT ?",
                (work_id, seg_limit),
            ).fetchall()
            if include_transcript
            else []
        )

    source_ref = str(w["source_ref"] or "")
    summary = media_links.parse_summary(w["summary"])
    cards = [
        {
            "id": int(n["id"]),
            "idx": int(n["idx"]),
            "t_s": n["t_s"],
            "timestamp": _fmt_t(n["t_s"]),
            "point": n["point"],
            "detail": n["detail"] or "",
            "external_url": media_links.timestamped_external_url(source_ref, n["t_s"]),
        }
        for n in note_rows
    ]
    transcript = [
        {
            "idx": int(s["idx"]),
            "start_s": float(s["start_s"]),
            "end_s": float(s["end_s"]),
            "timestamp": _fmt_t(s["start_s"]),
            "text": s["text"],
        }
        for s in seg_rows
    ]
    truncated = bool(include_transcript and total_segments > len(transcript))
    video = {
        "id": int(w["id"]),
        "title": str(w["title"] or ""),
        "author": str(w["author"] or ""),
        "status": str(w["status"] or ""),
        "source_type": str(w["source_type"] or ""),
        "source_ref": source_ref,
        "duration_s": float(w["duration_s"] or 0.0),
        "duration": _fmt_t(w["duration_s"]),
        "chunks": int(chunks_cnt),
        "keyframes": int(kf_cnt),
        "notes": len(cards),
        "created_at": str(w["created_at"] or ""),
        "updated_at": str(w["updated_at"] or ""),
    }
    return {
        "ok": True,
        "video": video,
        "summary": summary,
        "cards": cards,
        "transcript": transcript,
        "transcript_truncated": truncated,
        "total_segments": int(total_segments),
    }


def _try_queue_in_local_server(work_ids: list[int], base_url: str | None = None) -> bool:
    """Probe local VideoKB server and enqueue registered works if online."""
    root = (base_url or os.environ.get("VIDEOKB_SERVER_URL", "").strip() or DEFAULT_SERVER_BASE_URL).rstrip("/")
    try:
        with httpx.Client(timeout=0.8, trust_env=False) as client:
            health = client.get(f"{root}/api/health")
            if health.status_code != 200:
                return False
            data = health.json()
            if not (isinstance(data, dict) and data.get("ok")):
                return False
            for wid in work_ids:
                r = client.post(f"{root}/api/retry/{wid}")
                if r.status_code != 200:
                    return False
            return True
    except (httpx.HTTPError, ValueError, OSError):
        return False


def ingest_video(target: str, title: str = "", process_now: bool = False) -> dict[str, Any]:
    """收录在线视频链接或本地音视频文件/目录，可选立即同步处理或交由本地 Web 服务排队。"""
    raw = target.strip() if isinstance(target, str) else ""
    if not raw:
        return {"ok": False, "error": "target 不能为空"}

    clean_title = title.strip() if isinstance(title, str) else ""
    is_url = raw.lower().startswith(("http://", "https://"))

    if is_url:
        scheme, sep, rest = raw.partition("://")
        raw = f"{scheme.lower()}{sep}{rest}"
        if not ingest.is_valid_http_url(raw):
            return {"ok": False, "error": f"无效链接: {raw}"}

        if _DOUYIN_RE.search(raw):
            with closing(connect()) as conn:
                existing = conn.execute(
                    "SELECT id, status FROM works WHERE source_ref=?", (raw,)
                ).fetchone()
                if existing:
                    return {
                        "ok": True,
                        "work_id": int(existing["id"]),
                        "work_ids": [],
                        "status": str(existing["status"]),
                        "skipped": True,
                        "douyin": True,
                        "queued_in_server": False,
                        "message": "抖音链接已存在（已跳过重复登记）",
                    }
                conn.execute(
                    "INSERT INTO works (source_type, source_ref, title, status) "
                    "VALUES ('douyin_link', ?, ?, 'pending_link')",
                    (raw, clean_title),
                )
                wid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
                conn.commit()
            return {
                "ok": True,
                "work_id": wid,
                "work_ids": [wid],
                "status": "pending_link",
                "skipped": False,
                "douyin": True,
                "queued_in_server": False,
                "message": "抖音链接已登记为 pending_link（需在本地服务解析直链后处理）",
            }

        try:
            ids = ingest.add(
                raw,
                title=clean_title,
                log=lambda m: logger.info("[mcp add] %s", m),
            )
        except (SystemExit, ValueError, OSError) as exc:
            return {"ok": False, "error": str(exc)}

        if not ids:
            with closing(connect()) as conn:
                existing = conn.execute(
                    "SELECT id, status FROM works WHERE source_ref=?", (raw,)
                ).fetchone()
            return {
                "ok": True,
                "work_id": int(existing["id"]) if existing else None,
                "work_ids": [],
                "status": str(existing["status"]) if existing else "",
                "skipped": True,
                "queued_in_server": False,
                "message": "链接已存在（已跳过重复收录）",
            }
    else:
        local_path = Path(raw).expanduser()
        if not local_path.exists():
            return {"ok": False, "error": f"本地路径不存在: {raw}"}
        try:
            ids = ingest.add(
                str(local_path),
                title=clean_title,
                log=lambda m: logger.info("[mcp add] %s", m),
            )
        except (SystemExit, ValueError, OSError) as exc:
            return {"ok": False, "error": str(exc)}

        if not ids:
            resolved = str(local_path.resolve())
            with closing(connect()) as conn:
                existing = conn.execute(
                    "SELECT id, status FROM works WHERE source_ref=?", (resolved,)
                ).fetchone()
            return {
                "ok": True,
                "work_id": int(existing["id"]) if existing else None,
                "work_ids": [],
                "status": str(existing["status"]) if existing else "",
                "skipped": True,
                "queued_in_server": False,
                "message": "媒体已存在或指纹重复（已跳过）",
            }

    if process_now:
        statuses: dict[int, str] = {}
        for wid in ids:
            try:
                statuses[wid] = ingest.process(
                    wid,
                    log=lambda m, _w=wid: logger.info("[mcp work %s] %s", _w, m),
                )
            except (Exception, SystemExit) as exc:  # noqa: BLE001
                return {
                    "ok": False,
                    "work_id": wid,
                    "work_ids": ids,
                    "error": f"处理失败: {exc}",
                }
        return {
            "ok": True,
            "work_id": ids[0],
            "work_ids": ids,
            "status": statuses[ids[0]],
            "processed": True,
            "skipped": False,
            "queued_in_server": False,
            "message": f"已完成收录与处理（共 {len(ids)} 篇）",
        }

    queued = _try_queue_in_local_server(ids)
    msg = (
        f"已收录 {len(ids)} 篇并触发本地 VideoKB 服务后台队列处理"
        if queued
        else "已登记入库（本地 VideoKB Web 服务未运行，可启动 videokb serve 自动处理，或传 process_now=True 立即同步处理）"
    )
    return {
        "ok": True,
        "work_id": ids[0],
        "work_ids": ids,
        "status": "new",
        "processed": False,
        "skipped": False,
        "queued_in_server": queued,
        "message": msg,
    }


def get_library_overview() -> str:
    """Return JSON overview for MCP resource videokb://library/overview."""
    with closing(connect()) as conn:
        total_works = conn.execute("SELECT COUNT(*) FROM works").fetchone()[0]
        done_works = conn.execute("SELECT COUNT(*) FROM works WHERE status='done'").fetchone()[0]
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        notes = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
        keyframes = conn.execute("SELECT COUNT(*) FROM keyframes").fetchone()[0]
        all_rows = conn.execute(
            "SELECT id, title, status, duration_s, summary FROM works ORDER BY id DESC"
        ).fetchall()

    tag_counts: dict[str, int] = {}
    recent_videos: list[dict[str, Any]] = []
    for idx, r in enumerate(all_rows):
        parsed = media_links.parse_summary(r["summary"])
        for t in parsed["tags"]:
            tag_counts[t] = tag_counts.get(t, 0) + 1
        if idx < 10:
            recent_videos.append({
                "id": int(r["id"]),
                "title": str(r["title"] or ""),
                "status": str(r["status"] or ""),
                "duration": _fmt_t(r["duration_s"]),
                "tags": parsed["tags"],
            })

    top_tags = [
        {"tag": t, "count": cnt}
        for t, cnt in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    ]
    overview = {
        "version": __version__,
        "stats": {
            "total_works": int(total_works),
            "done_works": int(done_works),
            "chunks": int(chunks),
            "notes": int(notes),
            "keyframes": int(keyframes),
        },
        "top_tags": top_tags,
        "recent_videos": recent_videos,
    }
    return json.dumps(overview, ensure_ascii=False, indent=2)


def _ensure_mcp_available() -> tuple[Any, bool]:
    """Ensure optional `mcp` SDK is installed and return (ServerClass, is_v2)."""
    if importlib.util.find_spec("mcp") is None:
        print(
            '错误: 未安装 MCP 可选依赖，请先执行: uv pip install -e ".[mcp]"（或 pip install "videokb[mcp]"）',
            file=sys.stderr,
        )
        raise SystemExit(1)

    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer, True
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP

            return FastMCP, False
        except ImportError:
            print(
                '错误: 当前 mcp 包版本不兼容或未完整安装，请先执行: uv pip install -e ".[mcp]"（或 pip install "videokb[mcp]"）',
                file=sys.stderr,
            )
            raise SystemExit(1) from None


def create_mcp_app() -> tuple[Any, bool]:
    """Create and register all VideoKB tools and resources on the MCP server instance."""
    server_cls, is_v2 = _ensure_mcp_available()
    instructions = (
        "VideoKB 是本地视频知识库。检索问答请优先调用 search_video_knowledge（毫秒级混合检索，"
        "无需二次 LLM 调用），再用 get_video_detail 按需读取完整卡片或转写细节。"
    )
    if is_v2:
        mcp = server_cls(
            name="videokb",
            title="VideoKB 视频知识库",
            description="本地视频知识库 MCP 服务：混合检索、问答、馆藏浏览与收录",
            instructions=instructions,
            version=__version__,
            log_level=None,
        )
    else:
        mcp = server_cls(name="videokb", instructions=instructions)

    mcp.tool()(search_video_knowledge)
    mcp.tool()(ask_videokb)
    mcp.tool()(list_videos)
    mcp.tool()(get_video_detail)
    mcp.tool()(ingest_video)

    res_kwargs: dict[str, Any] = {
        "name": "library_overview",
        "description": "返回当前馆藏统计、热门标签及最近入库视频列表",
        "mime_type": "application/json",
    }
    if is_v2:
        res_kwargs["title"] = "VideoKB 知识库概览"
    mcp.resource("videokb://library/overview", **res_kwargs)(get_library_overview)

    return mcp, is_v2


def run_mcp_server(
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8766,
) -> None:
    """Validate transport/network params and start the VideoKB MCP server."""
    setup_logging()
    if transport not in VALID_TRANSPORTS:
        raise ValueError(f"不支持的传输方式 {transport!r}，可选: {', '.join(VALID_TRANSPORTS)}")
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"端口号超出范围 (1-65535): {port}")
    clean_host = (host or "").strip().strip("[]")
    if not clean_host:
        raise ValueError("监听地址 host 不能为空")

    mcp, is_v2 = create_mcp_app()
    if transport == "stdio":
        logger.info("VideoKB MCP Server v%s 启动 (transport=stdio)", __version__)
        mcp.run(transport="stdio")
        return

    try:
        socket.getaddrinfo(clean_host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise RuntimeError(f"无效监听地址 {host}: {exc}") from exc

    logger.info(
        "VideoKB MCP Server v%s 启动 (transport=streamable-http, http://%s:%d/mcp)",
        __version__,
        clean_host,
        port,
    )
    if is_v2:
        mcp.run(transport="streamable-http", host=clean_host, port=port)
    else:
        mcp.settings.host = clean_host
        mcp.settings.port = port
        mcp.run(transport="streamable-http")


def main() -> None:
    ap = argparse.ArgumentParser(prog="videokb-mcp", description="VideoKB 原生 MCP 服务")
    ap.add_argument("--transport", default="stdio", help="传输方式: stdio 或 streamable-http")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP 监听地址（默认 127.0.0.1）")
    ap.add_argument("--port", type=int, default=8766, help="HTTP 监听端口（默认 8766）")
    args = ap.parse_args()
    try:
        run_mcp_server(transport=args.transport, host=args.host, port=args.port)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
