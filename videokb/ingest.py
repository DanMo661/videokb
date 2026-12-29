"""Ingest orchestration: register works, run pipeline stages with resume support."""
from __future__ import annotations

import json
import subprocess
import sys
import time as _time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from . import chunking, config, embedder, llm, notes, summarize, transcribe, vision
from .db import connect, touch
from .ffmpeg import VIDEO_EXTS, extract_keyframes, probe_duration

_LAST_BILI_DL = 0.0  # 上次 B站下载发起时刻（节流防 412）


def _dup_by_fingerprint(conn, path: Path) -> bool:
    """时长 ±1s 且大小 ±2% 同时命中才判重。"""
    size = path.stat().st_size
    duration = probe_duration(path)
    if duration <= 0:
        return False
    row = conn.execute(
        "SELECT id FROM works WHERE duration_s BETWEEN ? AND ? "
        "AND size_bytes BETWEEN ? AND ? LIMIT 1",
        (duration - 1, duration + 1, int(size * 0.98), int(size * 1.02)),
    ).fetchone()
    return bool(row)


def is_valid_http_url(url: str) -> bool:
    """Validate an HTTP(S) URL has a non-empty host and valid port."""
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, ValueError):
        return False
    if parsed.scheme not in ("http", "https") or not parsed.host:
        return False
    try:
        port = urlsplit(url).port
    except ValueError:
        return False
    return port is None or port > 0


def add(target: str, title: str = "") -> list[int]:
    """Register a file / directory / direct URL. Returns new work ids (skips dups)."""
    with closing(connect()) as conn:
        ids: list[int] = []
        if target.startswith(("http://", "https://")):
            if not is_valid_http_url(target):
                raise ValueError(f"无效视频链接: {target}")
            if conn.execute("SELECT 1 FROM works WHERE source_ref=?", (target,)).fetchone():
                return []
            name = title or Path(httpx.URL(target).path).name or "video"
            conn.execute(
                "INSERT INTO works (source_type, source_ref, title) VALUES ('url',?,?)",
                (target, name),
            )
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
                    (str(f), str(f), f.stat().st_size, title or f.stem),
                )
                ids.append(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.commit()
        return ids


def _download(conn, work_id: int, url: str) -> Path:
    sources_dir = config.get_path("SOURCES_DIR")
    sources_dir.mkdir(parents=True, exist_ok=True)
    if "bilibili.com" in url or "b23.tv" in url:
        global _LAST_BILI_DL
        wait = 45 - (_time.time() - _LAST_BILI_DL)
        if wait > 0:
            _time.sleep(wait)
        dest_dir = sources_dir / f"{work_id:04d}"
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
                check=False, capture_output=True, text=True,
            )
            files = [f for f in dest_dir.iterdir()
                     if f.suffix.lower() in VIDEO_EXTS] if dest_dir.exists() else []
            if files:
                dest = files[0].resolve()
                for jf in dest_dir.glob("*.info.json"):
                    try:
                        real_title = json.loads(jf.read_text(encoding="utf-8")).get("title")
                    except Exception:  # noqa: BLE001
                        real_title = None
                    jf.unlink(missing_ok=True)
                    if real_title:
                        conn.execute(
                            "UPDATE works SET title=? WHERE id=? AND (title='' OR title=? OR length(title)>60)",
                            (real_title, work_id, Path(httpx.URL(url).path).name),
                        )
                        conn.commit()
                touch(conn, work_id, file_path=str(dest), size_bytes=dest.stat().st_size)
                return dest
            last_err = (r.stderr or "").strip().splitlines()[-1:] or ["未知错误"]
        raise RuntimeError(f"B站下载失败: {last_err}")

    name = Path(httpx.URL(url).path).name or "video.mp4"
    dest = sources_dir / f"{work_id:04d}_{name}"
    if not dest.exists():
        part = dest.with_suffix(dest.suffix + ".part")
        with httpx.stream("GET", url, timeout=600, follow_redirects=True) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                f.writelines(r.iter_bytes(1 << 20))
        part.replace(dest)
    touch(conn, work_id, file_path=str(dest), size_bytes=dest.stat().st_size)
    return dest


def _db_segs_kfs(conn, work_id: int):
    segs = [{"start": r["start_s"], "end": r["end_s"], "text": r["text"]}
            for r in conn.execute(
                "SELECT start_s, end_s, text FROM segments WHERE work_id=? ORDER BY idx",
                (work_id,))]
    kfs = [dict(r) for r in conn.execute(
        "SELECT t_s, ocr_text, visual_desc FROM keyframes WHERE work_id=? ORDER BY t_s",
        (work_id,))]
    return segs, kfs


def process(work_id: int, strategy: str = "full", log=print) -> str:
    """Run all pending stages for one work. Supports Zero-Key local mode. Returns final status."""
    with closing(connect()) as conn:
        return _process_with_conn(conn, work_id, strategy=strategy, log=log)


def _process_with_conn(conn, work_id: int, strategy: str = "full", log=print) -> str:
    w = conn.execute("SELECT * FROM works WHERE id=?", (work_id,)).fetchone()
    if not w:
        raise SystemExit(f"work {work_id} 不存在")
    if w["status"] == "pending_link":
        raise RuntimeError("抖音链接需解析直链后方可处理")
    status = w["status"]
    if status == "error":
        if (
            conn.execute("SELECT 1 FROM chunks WHERE work_id=?", (work_id,)).fetchone()
            or conn.execute(
                "SELECT 1 FROM keyframes WHERE work_id=? AND visual_desc!=''",
                (work_id,),
            ).fetchone()
        ):
            status = "visioned"
        elif conn.execute("SELECT 1 FROM keyframes WHERE work_id=?", (work_id,)).fetchone():
            status = "keyed"
        elif conn.execute("SELECT 1 FROM segments WHERE work_id=?", (work_id,)).fetchone():
            status = "transcribed"
        else:
            status = "new"
        touch(conn, work_id, status=status, error=None)

    try:
        need_video = status in ("new", "transcribed")
        video = Path(w["file_path"] or w["source_ref"])
        if need_video and not video.exists():
            video = _download(conn, work_id, w["source_ref"])

        if status == "new":
            log(f"[{work_id}] 转写中（faster-whisper）...")
            segs = transcribe.transcribe(video)
            conn.execute("DELETE FROM segments WHERE work_id=?", (work_id,))
            for i, s in enumerate(segs):
                conn.execute(
                    "INSERT INTO segments (work_id, idx, start_s, end_s, text) VALUES (?,?,?,?,?)",
                    (work_id, i, s["start"], s["end"], s["text"]),
                )
            duration = segs[-1]["end"] if segs else probe_duration(video)
            status = "transcribed"
            touch(conn, work_id, status=status, duration_s=duration)
            log(f"[{work_id}] 转写完成，{len(segs)} 段，时长 {duration:.0f}s")

        if status == "transcribed":
            log(f"[{work_id}] 抽关键帧...")
            frames = extract_keyframes(video, config.get_path("ASSETS_DIR") / f"{work_id:04d}")
            for t, path in frames:
                conn.execute(
                    "INSERT OR IGNORE INTO keyframes (work_id, t_s, path) VALUES (?,?,?)",
                    (work_id, t, str(path)),
                )
            conn.commit()
            status = "keyed"
            touch(conn, work_id, status=status)
            log(f"[{work_id}] 抽出 {len(frames)} 帧")

        if status in ("keyed", "visioned", "done"):
            rows = conn.execute(
                "SELECT t_s, path FROM keyframes WHERE work_id=? AND visual_desc='' ORDER BY t_s",
                (work_id,),
            ).fetchall()
            vision_ready = llm.is_vision_configured()

            if status == "done":
                if rows and vision_ready:
                    log(f"[{work_id}] 视觉理解（补 {len(rows)} 个空帧）...")
                    ann = vision.describe_frames(
                        [(r["t_s"], Path(r["path"])) for r in rows], log=log
                    )
                    for t, (ocr, desc) in ann.items():
                        conn.execute(
                            "UPDATE keyframes SET ocr_text=?, visual_desc=? WHERE work_id=? AND t_s=?",
                            (ocr, desc, work_id, t),
                        )
                    conn.commit()
                    status = "visioned"
                    touch(conn, work_id, status=status)
                else:
                    if not notes.has_notes(conn, work_id) and llm.is_text_configured():
                        segs, kfs = _db_segs_kfs(conn, work_id)
                        n = notes.generate(conn, work_id, w["title"], segs, kfs, log=log)
                        log(f"[{work_id}] 补知识卡片 {n} 条")
                    touch(conn, work_id)
                    return "done"
            else:
                if rows:
                    if vision_ready:
                        log(f"[{work_id}] 视觉理解（{len(rows)} 帧）...")
                        ann = vision.describe_frames(
                            [(r["t_s"], Path(r["path"])) for r in rows], log=log
                        )
                        for t, (ocr, desc) in ann.items():
                            conn.execute(
                                "UPDATE keyframes SET ocr_text=?, visual_desc=? "
                                "WHERE work_id=? AND t_s=?",
                                (ocr, desc, work_id, t),
                            )
                        conn.commit()
                    else:
                        log(f"[{work_id}] 未配置视觉模型，跳过视觉理解（纯本地模式）")
                else:
                    log(f"[{work_id}] 全部帧已标注，跳过")
                status = "visioned"
                touch(conn, work_id, status=status)

        if status == "visioned":
            log(f"[{work_id}] 分块 + 向量化（策略: {strategy}）...")
            segs, kfs = _db_segs_kfs(conn, work_id)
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
                     c["visual_text"], c["text"], embedder.to_blob(v)),
                )
            conn.commit()
            status = "chunked"
            touch(conn, work_id, status=status)
            log(f"[{work_id}] {len(chunks)} 块已入库")

        if status == "chunked":
            if llm.is_text_configured():
                log(f"[{work_id}] 生成总结与知识卡片...")
                ocr_all = "；".join(dict.fromkeys(
                    r["ocr_text"] for r in conn.execute(
                        "SELECT ocr_text FROM keyframes WHERE work_id=? AND ocr_text!=''",
                        (work_id,),
                    )
                    if r["ocr_text"]
                ))
                asr_all = " ".join(r["text"] for r in conn.execute(
                    "SELECT text FROM segments WHERE work_id=? ORDER BY idx", (work_id,)
                ))
                summary = summarize.summarize(w["title"], asr_all, ocr_all)
                nsegs, nkfs = _db_segs_kfs(conn, work_id)
                notes.generate(conn, work_id, w["title"], nsegs, nkfs, log=log)
            else:
                log(f"[{work_id}] 未配置文本大模型，跳过总结与知识卡片（纯本地模式）")
                summary = None
            touch(
                conn, work_id, status="done",
                summary=json.dumps(summary, ensure_ascii=False) if summary else None,
            )
            log(f"[{work_id}] 完成")
            status = "done"
    except Exception as e:
        touch(conn, work_id, status="error", error=str(e)[:500])
        raise
    return status
