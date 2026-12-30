"""Ingest orchestration: register media works, subtitle-first, OCR/vision, retention."""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import time as _time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from . import (
    chunking,
    config,
    embedder,
    llm,
    media_links,
    notes,
    subtitles,
    summarize,
    transcribe,
    vision,
)
from .db import connect, sync_fts_for_work, touch
from .ffmpeg import (
    MEDIA_EXTS,
    extract_keyframes,
    is_audio_file,
    needs_480p_transcode,
    probe_duration,
    probe_streams,
    transcode_480p,
)

logger = logging.getLogger("videokb.ingest")

_LAST_BILI_DL = 0.0  # 上次 B站下载发起时刻（节流防 412）

_WEBPAGE_HOSTS = (
    "bilibili.com",
    "b23.tv",
    "youtube.com",
    "youtu.be",
    "xiaoyuzhoufm.com",
    "podcasts.apple.com",
    "vimeo.com",
    "twitch.tv",
)


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _is_direct_media_url(url: str) -> bool:
    """Distinguish direct media file URLs from webpage URLs (YouTube/Bilibili/podcasts)."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    if any(_host_matches(host, d) for d in _WEBPAGE_HOSTS):
        return False
    ext = Path(parts.path or "").suffix.lower()
    return ext in MEDIA_EXTS


def _is_audio_only_media(path: Path) -> bool:
    """Return True if file is a pure audio format or a verified audio-only container."""
    if is_audio_file(path):
        return True
    if not path.is_file():
        return False
    has_video, has_audio, parsed_ok = probe_streams(path)
    return parsed_ok and (not has_video) and has_audio


def _emit(progress_cb, stage: str, detail: str = "", percent: float | None = None) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(stage, detail, percent)
    except Exception as exc:  # noqa: BLE001
        logger.debug("progress_cb 调用忽略异常: %s", exc)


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


def add(target: str, title: str = "", log=None) -> list[int]:
    """Register a file / directory / URL (video or audio). Returns new work ids (skips dups)."""
    with closing(connect()) as conn:
        ids: list[int] = []
        raw_target = target.strip()
        if raw_target.lower().startswith(("http://", "https://")):
            scheme, sep, rest = raw_target.partition("://")
            norm_url = f"{scheme.lower()}{sep}{rest}"
            if not is_valid_http_url(norm_url):
                raise ValueError(f"无效视频链接: {target}")
            if conn.execute("SELECT 1 FROM works WHERE source_ref=?", (norm_url,)).fetchone():
                return []
            name = title or Path(httpx.URL(norm_url).path).name or "video"
            conn.execute(
                "INSERT INTO works (source_type, source_ref, title) VALUES ('url',?,?)",
                (norm_url, name),
            )
            ids.append(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        else:
            p = Path(target).expanduser().resolve()
            files = sorted(p.iterdir()) if p.is_dir() else [p]
            media_files = [f for f in files if f.is_file() and f.suffix.lower() in MEDIA_EXTS]
            if not media_files:
                raise SystemExit(f"没有找到媒体文件: {p}")
            for f in media_files:
                if conn.execute("SELECT 1 FROM works WHERE source_ref=?", (str(f),)).fetchone():
                    continue
                if _dup_by_fingerprint(conn, f):
                    msg = f"跳过疑似重复（时长/大小与已入库条目一致）: {f.name}"
                    if log is not None:
                        log(msg)
                    else:
                        logger.info(msg)
                    continue
                conn.execute(
                    "INSERT INTO works (source_type, source_ref, file_path, size_bytes, title) "
                    "VALUES ('file',?,?,?,?)",
                    (str(f), str(f), f.stat().st_size, title or f.stem),
                )
                ids.append(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.commit()
        return ids


def _backfill_info_json(conn, work_id: int, url: str, dest_dir: Path) -> None:
    url_name = Path(httpx.URL(url).path).name
    for jf in dest_dir.glob("*.info.json"):
        try:
            info = json.loads(jf.read_text(encoding="utf-8", errors="replace"))
        except Exception:  # noqa: BLE001
            info = {}
        jf.unlink(missing_ok=True)
        if not isinstance(info, dict):
            continue
        real_title = str(info.get("title") or "").strip()
        real_author = str(info.get("uploader") or info.get("channel") or "").strip()
        if real_title:
            conn.execute(
                "UPDATE works SET title=? WHERE id=? AND "
                "(title='' OR title='video' OR title=? OR length(title)>60)",
                (real_title, work_id, url_name),
            )
        if real_author:
            conn.execute(
                "UPDATE works SET author=? WHERE id=? AND author=''",
                (real_author, work_id),
            )
        conn.commit()


def _download_ytdlp(conn, work_id: int, url: str, dest_dir: Path) -> Path:
    import imageio_ffmpeg

    dest_dir.mkdir(parents=True, exist_ok=True)
    is_bili = "bilibili.com" in url or "b23.tv" in url
    attempts = 3 if is_bili else 2
    last_err: list[str] = ["未知错误"]

    for _ in range(attempts):
        if is_bili:
            global _LAST_BILI_DL
            wait = 45 - (_time.time() - _LAST_BILI_DL)
            if wait > 0:
                _time.sleep(wait)
            _LAST_BILI_DL = _time.time()

        r = subprocess.run(
            [
                sys.executable, "-m", "yt_dlp", "--no-playlist", "-q",
                "-f", "bv*+ba/b", "--merge-output-format", "mp4",
                "--write-info-json",
                "--ffmpeg-location", imageio_ffmpeg.get_ffmpeg_exe(),
                "-o", str(dest_dir / "%(id)s.%(ext)s"),
                url,
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        files = [f for f in dest_dir.iterdir() if f.is_file() and f.suffix.lower() in MEDIA_EXTS]
        if files:
            dest = files[0].resolve()
            _backfill_info_json(conn, work_id, url, dest_dir)
            touch(conn, work_id, file_path=str(dest), size_bytes=dest.stat().st_size)
            return dest
        lines = (r.stderr or "").strip().splitlines()
        if lines:
            last_err = lines[-1:]

    raise RuntimeError(f"媒体下载失败 ({url}): {last_err}")


_NON_MEDIA_CONTENT_TYPES = frozenset({
    "application/json",
    "application/xml",
    "application/xhtml+xml",
    "application/javascript",
    "text/javascript",
    "application/problem+json",
})


def _download(conn, work_id: int, url: str) -> Path:
    sources_dir = config.get_path("SOURCES_DIR")
    sources_dir.mkdir(parents=True, exist_ok=True)

    if not _is_direct_media_url(url):
        return _download_ytdlp(conn, work_id, url, sources_dir / f"{work_id:04d}")

    name = Path(httpx.URL(url).path).name or "video.mp4"
    dest = sources_dir / f"{work_id:04d}_{name}"
    if not dest.exists():
        part = dest.with_suffix(dest.suffix + ".part")
        fallback_ytdlp = False
        try:
            with httpx.stream("GET", url, timeout=600, follow_redirects=True) as r:
                r.raise_for_status()
                ctype = (r.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if ctype in ("text/html", "application/xhtml+xml"):
                    fallback_ytdlp = True
                elif ctype.startswith("text/") or ctype in _NON_MEDIA_CONTENT_TYPES:
                    raise RuntimeError(f"URL 返回非媒体错误响应 ({ctype})，已中止保存")
                else:
                    with open(part, "wb") as f:
                        f.writelines(r.iter_bytes(1 << 20))
            if not fallback_ytdlp:
                part.replace(dest)
        except Exception:
            part.unlink(missing_ok=True)
            raise
        if fallback_ytdlp:
            part.unlink(missing_ok=True)
            return _download_ytdlp(conn, work_id, url, sources_dir / f"{work_id:04d}")
    touch(conn, work_id, file_path=str(dest), size_bytes=dest.stat().st_size)
    return dest


def _db_segs_kfs(conn, work_id: int):
    segs = [
        {"start": r["start_s"], "end": r["end_s"], "text": r["text"]}
        for r in conn.execute(
            "SELECT start_s, end_s, text FROM segments WHERE work_id=? ORDER BY idx",
            (work_id,),
        )
    ]
    kfs = [
        dict(r)
        for r in conn.execute(
            "SELECT t_s, ocr_text, visual_desc FROM keyframes WHERE work_id=? ORDER BY t_s",
            (work_id,),
        )
    ]
    return segs, kfs


def _save_segments(conn, work_id: int, segs: list[dict]) -> None:
    conn.execute("DELETE FROM segments WHERE work_id=?", (work_id,))
    for i, s in enumerate(segs):
        conn.execute(
            "INSERT INTO segments (work_id, idx, start_s, end_s, text) VALUES (?,?,?,?,?)",
            (work_id, i, s["start"], s["end"], s["text"]),
        )
    conn.commit()


def _valid_platform_subtitles(segs: list[dict]) -> bool:
    if len(segs) < 3:
        return False
    total_chars = sum(len((s.get("text") or "").strip()) for s in segs)
    return total_chars >= 30


def apply_media_retention(conn, work_id: int, retention: str | None = None) -> dict:
    """Apply configured media retention policy safely on completed managed works."""
    policy = retention or config.load_settings().get("media_retention", "keep")
    if policy not in config.VALID_MEDIA_RETENTION:
        policy = "keep"

    w = conn.execute(
        "SELECT id, status, source_type, source_ref, file_path, size_bytes FROM works WHERE id=?",
        (work_id,),
    ).fetchone()
    if not w or w["status"] != "done" or policy == "keep" or not w["file_path"]:
        return {"action": policy, "changed": False, "freed_bytes": 0}

    p = Path(w["file_path"]).expanduser().resolve()
    sources_dir = config.get_path("SOURCES_DIR").resolve()
    if not p.is_relative_to(sources_dir) or not p.is_file():
        return {"action": policy, "changed": False, "freed_bytes": 0}

    old_size = p.stat().st_size

    if policy == "compress_480p":
        if not needs_480p_transcode(p):
            return {"action": policy, "changed": False, "freed_bytes": 0}
        new_p = transcode_480p(p)
        new_size = new_p.stat().st_size
        if new_p == p and new_size == old_size:
            return {"action": policy, "changed": False, "freed_bytes": 0}
        touch(conn, work_id, file_path=str(new_p), size_bytes=new_size)
        return {
            "action": policy,
            "changed": True,
            "freed_bytes": max(0, old_size - new_size),
            "file_path": str(new_p),
        }

    if policy == "audio_only":
        ref = str(w["source_ref"] or "")
        if w["source_type"] != "url" or not ref.startswith(("http://", "https://")):
            return {"action": policy, "changed": False, "freed_bytes": 0}
        p.unlink(missing_ok=True)
        work_sub_dir = sources_dir / f"{work_id:04d}"
        if p.parent == work_sub_dir and work_sub_dir.is_dir():
            try:
                if not any(work_sub_dir.iterdir()):
                    work_sub_dir.rmdir()
            except OSError:
                pass
        touch(conn, work_id, file_path=None, size_bytes=0)
        return {"action": policy, "changed": True, "freed_bytes": old_size}

    return {"action": policy, "changed": False, "freed_bytes": 0}


def process(work_id: int, strategy: str = "full", log=print, progress_cb=None) -> str:
    """Run all pending stages for one work. Supports Zero-Key local mode. Returns final status."""
    with closing(connect()) as conn:
        return _process_with_conn(conn, work_id, strategy=strategy, log=log, progress_cb=progress_cb)


def _process_with_conn(
    conn,
    work_id: int,
    strategy: str = "full",
    log=print,
    progress_cb=None,
) -> str:
    w = conn.execute("SELECT * FROM works WHERE id=?", (work_id,)).fetchone()
    if not w:
        raise SystemExit(f"work {work_id} 不存在")
    if w["status"] == "pending_link":
        raise RuntimeError("抖音链接需解析直链后方可处理")

    cfg = config.load_settings()
    status = w["status"]
    was_done = status == "done"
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
        video = Path(w["file_path"] or w["source_ref"])
        is_webpage_url = (
            w["source_type"] == "url"
            and not _is_direct_media_url(w["source_ref"])
        )

        if status == "new":
            used_subtitles = False
            if (
                cfg.get("subtitle_first", "true") == "true"
                and is_webpage_url
                and not video.exists()
            ):
                _emit(progress_cb, "subtitle", "尝试拉取平台字幕", 5)
                sub_dir = config.get_path("SOURCES_DIR") / f"{work_id:04d}" / "_subs"
                try:
                    sub_segs, real_title = subtitles.fetch_platform_subtitles(
                        w["source_ref"], sub_dir
                    )
                    if real_title:
                        url_name = Path(httpx.URL(w["source_ref"]).path).name
                        conn.execute(
                            "UPDATE works SET title=? WHERE id=? AND "
                            "(title='' OR title='video' OR title=? OR length(title)>60)",
                            (real_title, work_id, url_name),
                        )
                        conn.commit()
                    if _valid_platform_subtitles(sub_segs):
                        _save_segments(conn, work_id, sub_segs)
                        duration = sub_segs[-1]["end"]
                        status = "transcribed"
                        touch(conn, work_id, status=status, duration_s=duration)
                        used_subtitles = True
                        log(f"[{work_id}] 命中平台字幕，跳过 Whisper（{len(sub_segs)} 段，时长 {duration:.0f}s）")
                        _emit(progress_cb, "transcribe", f"平台字幕 {len(sub_segs)} 段", 45)
                finally:
                    shutil.rmtree(sub_dir, ignore_errors=True)

            if not used_subtitles:
                if not video.exists():
                    _emit(progress_cb, "download", "下载媒体文件", 15)
                    log(f"[{work_id}] 下载媒体...")
                    video = _download(conn, work_id, w["source_ref"])
                _emit(progress_cb, "transcribe", "语音转写中", 30)
                log(f"[{work_id}] 转写中（faster-whisper）...")
                segs = transcribe.transcribe(video)
                _save_segments(conn, work_id, segs)
                duration = segs[-1]["end"] if segs else probe_duration(video)
                status = "transcribed"
                touch(conn, work_id, status=status, duration_s=duration)
                log(f"[{work_id}] 转写完成，{len(segs)} 段，时长 {duration:.0f}s")
                _emit(progress_cb, "transcribe", f"转写完成 {len(segs)} 段", 45)

        if status == "transcribed":
            if not video.exists() and w["source_type"] == "url":
                _emit(progress_cb, "download", "下载视频以提取关键帧", 48)
                try:
                    video = _download(conn, work_id, w["source_ref"])
                except Exception as dl_exc:  # noqa: BLE001
                    log(f"[{work_id}] 原视频下载跳过（已有字幕，继续分块）: {dl_exc}")

            if video.exists() and _is_audio_only_media(video):
                log(f"[{work_id}] 纯音频媒体，跳过抽帧与视觉识图")
                _emit(progress_cb, "keyframes", "纯音频跳过抽帧", 60)
                status = "visioned"
                touch(conn, work_id, status=status)
            elif video.exists():
                _emit(progress_cb, "keyframes", "提取关键帧与 dHash 去重", 55)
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
            else:
                status = "visioned"
                touch(conn, work_id, status=status)

        if status in ("keyed", "visioned", "done"):
            vision_mode = cfg.get("vision_mode", "hybrid")
            if vision_mode not in config.VALID_VISION_MODES:
                vision_mode = "hybrid"
            vision_ready = llm.is_vision_configured()

            rows = conn.execute(
                "SELECT t_s, path, ocr_text, visual_desc FROM keyframes "
                "WHERE work_id=? AND visual_desc='' ORDER BY t_s",
                (work_id,),
            ).fetchall()

            if status == "done":
                has_any_vlm = bool(
                    conn.execute(
                        "SELECT 1 FROM keyframes WHERE work_id=? AND visual_desc!=''",
                        (work_id,),
                    ).fetchone()
                )
                should_heal_vision = (
                    bool(rows)
                    and vision_ready
                    and vision_mode != "local_ocr"
                    and (vision_mode == "vlm_all" or not has_any_vlm)
                )
                if should_heal_vision:
                    _emit(progress_cb, "vision", f"补全 {len(rows)} 个关键帧视觉理解", 72)
                    log(f"[{work_id}] 视觉理解（补 {len(rows)} 个空帧，模式: {vision_mode}）...")
                    ann = vision.analyze_frames(
                        [(r["t_s"], Path(r["path"])) for r in rows],
                        mode=vision_mode,
                        log=log,
                        progress_cb=progress_cb,
                    )
                    for t, (ocr_txt, desc) in ann.items():
                        conn.execute(
                            "UPDATE keyframes SET "
                            "ocr_text = CASE WHEN ? != '' THEN ? ELSE ocr_text END, "
                            "visual_desc = CASE WHEN ? != '' THEN ? ELSE visual_desc END "
                            "WHERE work_id=? AND t_s=?",
                            (ocr_txt, ocr_txt, desc, desc, work_id, t),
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
                    ann = vision.analyze_frames(
                        [(r["t_s"], Path(r["path"])) for r in rows],
                        mode=vision_mode,
                        log=log,
                        progress_cb=progress_cb,
                    )
                    for t, (ocr_txt, desc) in ann.items():
                        conn.execute(
                            "UPDATE keyframes SET "
                            "ocr_text = CASE WHEN ? != '' THEN ? ELSE ocr_text END, "
                            "visual_desc = CASE WHEN ? != '' THEN ? ELSE visual_desc END "
                            "WHERE work_id=? AND t_s=?",
                            (ocr_txt, ocr_txt, desc, desc, work_id, t),
                        )
                    conn.commit()
                else:
                    log(f"[{work_id}] 全部帧已标注或无关键帧，跳过")
                status = "visioned"
                touch(conn, work_id, status=status)

        if status == "visioned":
            _emit(progress_cb, "chunk", "分块与向量化", 85)
            log(f"[{work_id}] 分块 + 向量化（策略: {strategy}）...")
            segs, kfs = _db_segs_kfs(conn, work_id)
            cur_w = conn.execute("SELECT duration_s FROM works WHERE id=?", (work_id,)).fetchone()
            dur = cur_w["duration_s"] if cur_w else w["duration_s"]
            chunks = chunking.build_chunks(segs, kfs, dur, strategy)
            if not chunks:
                raise RuntimeError("分块结果为空，检查转写/抽帧产物")
            vecs = embedder.embed([c["text"] for c in chunks])
            conn.execute("DELETE FROM chunks WHERE work_id=?", (work_id,))
            for i, (c, v) in enumerate(zip(chunks, vecs)):
                conn.execute(
                    """INSERT INTO chunks
                       (work_id, idx, start_s, end_s, asr_text, ocr_text, visual_text,
                        text, embedding) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        work_id, i, c["start_s"], c["end_s"], c["asr_text"], c["ocr_text"],
                        c["visual_text"], c["text"], embedder.to_blob(v),
                    ),
                )
            sync_fts_for_work(conn, work_id, commit=False)
            conn.commit()
            status = "chunked"
            touch(conn, work_id, status=status)
            log(f"[{work_id}] {len(chunks)} 块已入库")

        if status == "chunked":
            cur_w = conn.execute("SELECT title, summary FROM works WHERE id=?", (work_id,)).fetchone()
            cur_title = cur_w["title"] if cur_w else w["title"]
            raw_prev_summary = cur_w["summary"] if cur_w else w["summary"]
            prev_summary = media_links.parse_summary(raw_prev_summary)
            summary: dict | None = None
            preserve_prev_raw = False

            if llm.is_text_configured():
                _emit(progress_cb, "summarize", "生成总结与知识卡片", 92)
                log(f"[{work_id}] 生成总结与知识卡片...")
                if was_done and raw_prev_summary and prev_summary["one_sentence"]:
                    summary = prev_summary
                else:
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
                    gen_sum = summarize.summarize(cur_title, asr_all, ocr_all)
                    if gen_sum is not None:
                        if was_done and raw_prev_summary:
                            gen_sum["tags"] = prev_summary["tags"]
                        summary = gen_sum
                    elif raw_prev_summary:
                        preserve_prev_raw = True

                if not notes.has_notes(conn, work_id):
                    nsegs, nkfs = _db_segs_kfs(conn, work_id)
                    notes.generate(conn, work_id, cur_title, nsegs, nkfs, log=log)
                else:
                    log(f"[{work_id}] 已有知识卡片，保留不覆写")
            else:
                log(f"[{work_id}] 未配置文本大模型，跳过总结与知识卡片（纯本地模式）")
                if raw_prev_summary:
                    preserve_prev_raw = True

            touch_kwargs: dict[str, object] = {"status": "done"}
            if summary is not None:
                touch_kwargs["summary"] = json.dumps(summary, ensure_ascii=False)
            elif not preserve_prev_raw:
                touch_kwargs["summary"] = None
            touch(conn, work_id, **touch_kwargs)
            status = "done"
            try:
                ret_res = apply_media_retention(
                    conn, work_id, retention=cfg.get("media_retention", "keep")
                )
                if ret_res.get("changed"):
                    log(
                        f"[{work_id}] 存储策略 {ret_res['action']} 执行完成，"
                        f"释放 {ret_res['freed_bytes']} 字节"
                    )
            except Exception as ret_exc:  # noqa: BLE001
                logger.warning("[%s] 存储保留策略执行失败（不影响已入库索引）: %s", work_id, ret_exc)
            _emit(progress_cb, "done", "处理完成", 100)
            log(f"[{work_id}] 完成")
    except Exception as e:
        touch(conn, work_id, status="error", error=str(e)[:500])
        raise
    return status
