"""Ingest orchestration: register works, run pipeline stages with resume support."""
from __future__ import annotations

import json
from pathlib import Path

import httpx

from . import chunking, embedder, notes, summarize, transcribe, vision
from .config import ASSETS_DIR, SOURCES_DIR
from .db import connect, touch
from .ffmpeg import VIDEO_EXTS, extract_keyframes, probe_duration


def _dup_by_fingerprint(conn, path: Path) -> bool:
    """时长 ±1s 且大小 ±2% 同时命中才判重（work 1/3 式重复入库的教训）。"""
    size = path.stat().st_size
    duration = probe_duration(path)
    if duration <= 0:
        return False
    row = conn.execute(
        "SELECT id FROM works WHERE duration_s BETWEEN ? AND ? "
        "AND size_bytes BETWEEN ? AND ? LIMIT 1",
        (duration - 1, duration + 1, int(size * 0.98), int(size * 1.02))).fetchone()
    return bool(row)


def add(target: str, title: str = "") -> list[int]:
    """Register a file / directory / direct URL. Returns new work ids (skips dups)."""
    conn = connect()
    ids: list[int] = []
    if target.startswith(("http://", "https://")):
        if conn.execute("SELECT 1 FROM works WHERE source_ref=?", (target,)).fetchone():
            return []
        name = title or Path(httpx.URL(target).path).name or "video"
        conn.execute("INSERT INTO works (source_type, source_ref, title) VALUES ('url',?,?)",
                     (target, name))
        ids.append(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    else:
        p = Path(target).expanduser().resolve()
        files = sorted(p.iterdir()) if p.is_dir() else [p]
        videos = [f for f in files if f.is_file() and f.suffix.lower() in VIDEO_EXTS]
        if not videos:
            raise SystemExit(f"没有找到视频文件: {p}")
        for f in videos:
            if conn.execute("SELECT 1 FROM works WHERE source_ref=?", (str(f),)).fetchone():
                continue
            if _dup_by_fingerprint(conn, f):
                print(f"跳过疑似重复（时长/大小与已入库条目一致）: {f.name}")
                continue
            conn.execute(
                "INSERT INTO works (source_type, source_ref, file_path, size_bytes, title) "
                "VALUES ('file',?,?,?,?)",
                (str(f), str(f), f.stat().st_size, title or f.stem))
            ids.append(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.commit()
    return ids


def _download(conn, work_id: int, url: str) -> Path:
    if "bilibili.com" in url or "b23.tv" in url:
        # 页面链接：走 yt-dlp（偶发 412 反爬，重试 3 次；连续下载要节流）
        import subprocess
        import sys
        import time as _time
        global _LAST_BILI_DL
        wait = 45 - (_time.time() - _LAST_BILI_DL)
        if wait > 0:
            _time.sleep(wait)  # 距上次 B站下载不足 45s，歇一会再请求
        dest_dir = SOURCES_DIR / f"{work_id:04d}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        last_err = None
        import imageio_ffmpeg
        for _ in range(3):
            _LAST_BILI_DL = _time.time()
            r = subprocess.run(
                [sys.executable, "-m", "yt_dlp", "--no-playlist", "-q",
                 "-f", "bv*+ba/b", "--merge-output-format", "mp4",
                 "--write-info-json",
                 "--ffmpeg-location", imageio_ffmpeg.get_ffmpeg_exe(),
                 "-o", str(dest_dir / "%(id)s.%(ext)s"), url],
                capture_output=True, text=True)
            files = [f for f in dest_dir.iterdir()
                     if f.suffix.lower() in VIDEO_EXTS] if dest_dir.exists() else []
            if files:
                dest = files[0].resolve()
                # 回填真实标题（BV 号标题对词法检索零贡献）；标题已是提交文案时也覆盖
                for jf in dest_dir.glob("*.info.json"):
                    try:
                        real_title = json.loads(jf.read_text(encoding="utf-8")).get("title")
                    except Exception:
                        real_title = None
                    jf.unlink(missing_ok=True)
                    if real_title:
                        conn.execute(
                            "UPDATE works SET title=? WHERE id=? AND (title='' OR title=? OR length(title)>60)",
                            (real_title, work_id, Path(httpx.URL(url).path).name))
                        conn.commit()
                touch(conn, work_id, file_path=str(dest),
                      size_bytes=dest.stat().st_size)
                return dest
            last_err = (r.stderr or "").strip().splitlines()[-1:] or ["未知错误"]
        raise RuntimeError(f"B站下载失败: {last_err}")
    name = Path(httpx.URL(url).path).name or "video.mp4"
    dest = SOURCES_DIR / f"{work_id:04d}_{name}"
    if not dest.exists():
        part = dest.with_suffix(dest.suffix + ".part")  # 中断不留半截成品
        with httpx.stream("GET", url, timeout=600, follow_redirects=True) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        part.replace(dest)
    touch(conn, work_id, file_path=str(dest), size_bytes=dest.stat().st_size)
    return dest


def _db_segs_kfs(conn, work_id: int):
    """从库里读转写与关键帧（卡片生成用，不依赖上游阶段的局部变量）。"""
    segs = [{"start": r["start_s"], "end": r["end_s"], "text": r["text"]}
            for r in conn.execute(
                "SELECT start_s, end_s, text FROM segments WHERE work_id=? ORDER BY idx",
                (work_id,))]
    kfs = [dict(r) for r in conn.execute(
        "SELECT t_s, ocr_text, visual_desc FROM keyframes WHERE work_id=? ORDER BY t_s",
        (work_id,))]
    return segs, kfs


_LAST_BILI_DL = 0.0  # 上次 B站下载发起时刻（节流防 412）


def process(work_id: int, strategy: str = "aligned", log=print) -> str:
    """Run all pending stages for one work. Returns final status."""
    conn = connect()
    w = conn.execute("SELECT * FROM works WHERE id=?", (work_id,)).fetchone()
    if not w:
        raise SystemExit(f"work {work_id} 不存在")
    if w["status"] == "pending_link":
        raise RuntimeError("抖音链接需 AI 解析（浏览器抓直链），处理方式见 CLAUDE.md")
    status = w["status"]
    if status == "error":
        # 从库内容推断真实进度，恢复续跑
        if conn.execute("SELECT 1 FROM chunks WHERE work_id=?", (work_id,)).fetchone():
            status = "visioned"
        elif conn.execute(
                "SELECT 1 FROM keyframes WHERE work_id=? AND visual_desc!=''",
                (work_id,)).fetchone():
            status = "visioned"
        elif conn.execute("SELECT 1 FROM keyframes WHERE work_id=?", (work_id,)).fetchone():
            status = "keyed"
        elif conn.execute("SELECT 1 FROM segments WHERE work_id=?", (work_id,)).fetchone():
            status = "transcribed"
        else:
            status = "new"
        touch(conn, work_id, status=status, error=None)
    try:
        # 只有早期阶段（转写/抽帧）需要源视频；补空帧只用已抽好的帧图，
        # 源文件被清理的 done 作品照样能补洞（work 1 的教训）
        need_video = status in ("new", "transcribed")
        video = Path(w["file_path"] or w["source_ref"])
        if need_video and not video.exists():
            video = _download(conn, work_id, w["source_ref"])  # 下载失败要留 error，不能停在 new
        if status == "new":
            log(f"[{work_id}] 转写中（faster-whisper）...")
            segs = transcribe.transcribe(video)
            conn.execute("DELETE FROM segments WHERE work_id=?", (work_id,))
            for i, s in enumerate(segs):
                conn.execute(
                    "INSERT INTO segments (work_id, idx, start_s, end_s, text) VALUES (?,?,?,?,?)",
                    (work_id, i, s["start"], s["end"], s["text"]))
            duration = segs[-1]["end"] if segs else probe_duration(video)
            status = "transcribed"
            touch(conn, work_id, status=status, duration_s=duration)
            log(f"[{work_id}] 转写完成，{len(segs)} 段，时长 {duration:.0f}s")
        if status == "transcribed":
            log(f"[{work_id}] 抽关键帧...")
            frames = extract_keyframes(video, ASSETS_DIR / f"{work_id:04d}")
            for t, path in frames:
                conn.execute(
                    "INSERT OR IGNORE INTO keyframes (work_id, t_s, path) VALUES (?,?,?)",
                    (work_id, t, str(path)))
            conn.commit()
            status = "keyed"
            touch(conn, work_id, status=status)
            log(f"[{work_id}] 抽出 {len(frames)} 帧")
        if status in ("keyed", "visioned", "done"):
            # done 也进来：历史 429 失败的空帧在这里补齐，补完级联重建分块
            rows = conn.execute(
                "SELECT t_s, path FROM keyframes WHERE work_id=? AND visual_desc='' "
                "ORDER BY t_s", (work_id,)).fetchall()  # 只补未标注的帧（失败重办不重复花钱）
            if not rows:
                if status == "done":
                    if notes.has_notes(conn, work_id):
                        touch(conn, work_id)  # 刷新 updated_at：自愈冷却的依据（否则每次重启都重扫）
                        return "done"  # 无空帧且卡片已备，无事可做
                    # 旧作品补知识卡片：只用库内转写/帧，源视频不必在场
                    segs, kfs = _db_segs_kfs(conn, work_id)
                    n = notes.generate(conn, work_id, w["title"], segs, kfs, log=log)
                    log(f"[{work_id}] 补知识卡片 {n} 条")
                    touch(conn, work_id)
                    return "done"
                log(f"[{work_id}] 全部帧已标注，跳过")
            else:
                log(f"[{work_id}] 视觉理解（补 {len(rows)} 个空帧，GLM-4.6V-Flash）...")
                ann = vision.describe_frames(
                    [(r["t_s"], Path(r["path"])) for r in rows], log=log)
                for t, (ocr, desc) in ann.items():
                    conn.execute(
                        "UPDATE keyframes SET ocr_text=?, visual_desc=? WHERE work_id=? AND t_s=?",
                        (ocr, desc, work_id, t))
                conn.commit()
            status = "visioned"
            touch(conn, work_id, status=status)
        if status == "visioned":
            log(f"[{work_id}] 分块 + 向量化（策略: {strategy}）...")
            segs = [{"start": r["start_s"], "end": r["end_s"], "text": r["text"]}
                    for r in conn.execute(
                        "SELECT start_s, end_s, text FROM segments WHERE work_id=? ORDER BY idx",
                        (work_id,))]
            kfs = [dict(r) for r in conn.execute(
                "SELECT t_s, ocr_text, visual_desc FROM keyframes WHERE work_id=? ORDER BY t_s",
                (work_id,))]
            chunks = chunking.build_chunks(segs, kfs, w["duration_s"], strategy)
            if not chunks:
                raise RuntimeError("分块结果为空，检查转写/抽帧产物")
            vecs = embedder.embed([c["text"] for c in chunks])
            conn.execute("DELETE FROM chunks WHERE work_id=?", (work_id,))
            for i, (c, v) in enumerate(zip(chunks, vecs)):
                conn.execute(
                    """INSERT INTO chunks
                       (work_id, idx, start_s, end_s, asr_text, ocr_text, visual_text,
                        text, embedding) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (work_id, i, c["start_s"], c["end_s"], c["asr_text"], c["ocr_text"],
                     c["visual_text"], c["text"], embedder.to_blob(v)))
            conn.commit()
            status = "chunked"
            touch(conn, work_id, status=status)
            log(f"[{work_id}] {len(chunks)} 块已入库")
        if status == "chunked":
            log(f"[{work_id}] 生成总结...")
            ocr_all = "；".join(dict.fromkeys(
                r["ocr_text"] for r in conn.execute(
                    "SELECT ocr_text FROM keyframes WHERE work_id=? AND ocr_text!=''",
                    (work_id,))
                if r["ocr_text"]))
            asr_all = " ".join(r["text"] for r in conn.execute(
                "SELECT text FROM segments WHERE work_id=? ORDER BY idx", (work_id,)))
            summary = summarize.summarize(w["title"], asr_all, ocr_all)
            log(f"[{work_id}] 生成知识卡片...")
            nsegs, nkfs = _db_segs_kfs(conn, work_id)
            notes.generate(conn, work_id, w["title"], nsegs, nkfs, log=log)
            touch(conn, work_id, status="done",
                  summary=json.dumps(summary, ensure_ascii=False) if summary else None)
            log(f"[{work_id}] 完成 ✅")
            status = "done"
    except Exception as e:
        touch(conn, work_id, status="error", error=str(e)[:500])
        raise
    return status
