"""Comprehensive tests for VideoKB v0.4.0 features (subtitles, dHash, RapidOCR, FTS5, retention, SSE, upload)."""
from __future__ import annotations

import importlib.util
import inspect
import json
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from videokb import (
    __version__,
    config,
    db,
    embedder,
    ffmpeg,
    fts,
    ingest,
    llm,
    ocr,
    pipeline,
    retrieve,
    server,
    subtitles,
    transcribe,
    vision,
)


def _fake_embed(texts: list[str], is_query: bool = False) -> np.ndarray:
    """Deterministic lightweight 512-d unit vectors based on character/ASCII bigrams."""
    vecs = np.zeros((len(texts), 512), dtype=np.float32)
    for row_idx, txt in enumerate(texts):
        clean = txt.replace(embedder.QUERY_PREFIX, "").lower()
        for i in range(max(1, len(clean) - 1)):
            bg = clean[i:i + 2]
            vecs[row_idx, hash(bg) % 512] += 1.0
        norm = np.linalg.norm(vecs[row_idx])
        if norm > 0:
            vecs[row_idx] /= norm
    return vecs


def _make_synthetic_video(out_path: Path, duration_s: int = 12) -> Path:
    """Create a real multi-scene MP4 with distinct spatial patterns and silent audio."""
    seg_d = max(1, duration_s // 3)
    cmd = [
        ffmpeg.FFMPEG, "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc=size=320x240:rate=10:duration={seg_d}",
        "-f", "lavfi", "-i", f"smptebars=size=320x240:rate=10:duration={seg_d}",
        "-f", "lavfi", "-i", f"rgbtestsrc=size=320x240:rate=10:duration={duration_s - 2 * seg_d}",
        "-f", "lavfi", "-i", f"anullsrc=channel_layout=mono:sample_rate=16000:d={duration_s}",
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map", "[v]", "-map", "3:a",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path


def _make_synthetic_audio(out_path: Path, duration_s: int = 4) -> Path:
    cmd = [
        ffmpeg.FFMPEG, "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"anullsrc=channel_layout=mono:sample_rate=16000:d={duration_s}",
        "-t", str(duration_s),
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path


def test_v04_config_extensions_and_validation(monkeypatch):
    assert tuple(int(p) for p in __version__.split(".")[:3]) >= (0, 4, 0)
    cfg = config.load_settings()
    assert cfg["vision_mode"] == "hybrid"
    assert cfg["subtitle_first"] == "true"
    assert cfg["media_retention"] == "keep"

    pub = config.save_settings({
        "vision_mode": "local_ocr",
        "subtitle_first": "false",
        "media_retention": "compress_480p",
    })
    assert pub["vision_mode"] == "local_ocr"
    assert pub["subtitle_first"] == "false"
    assert pub["media_retention"] == "compress_480p"

    # Env overrides settings.json
    monkeypatch.setenv("VISION_MODE", "vlm_all")
    monkeypatch.setenv("SUBTITLE_FIRST", "true")
    monkeypatch.setenv("MEDIA_RETENTION", "audio_only")
    over = config.load_settings()
    assert over["vision_mode"] == "vlm_all"
    assert over["subtitle_first"] == "true"
    assert over["media_retention"] == "audio_only"

    # Invalid values raise ValueError/TypeError and return 400 on PUT /api/settings
    with pytest.raises(ValueError, match="vision_mode"):
        config.save_settings({"vision_mode": "invalid"})
    with pytest.raises(ValueError, match="subtitle_first"):
        config.save_settings({"subtitle_first": "yes"})
    with pytest.raises(TypeError, match="bool"):
        config.save_settings({"subtitle_first": True})
    with pytest.raises(ValueError, match="media_retention"):
        config.save_settings({"media_retention": "delete_all"})

    with TestClient(server.app) as client:
        for bad in (
            {"vision_mode": "bad"},
            {"subtitle_first": "1"},
            {"subtitle_first": False},
            {"media_retention": "bad"},
        ):
            r = client.put("/api/settings", json=bad)
            assert r.status_code == 400
            assert r.json()["ok"] is False


def test_subtitles_parsers_and_fetch_platform_subtitles(tmp_path, monkeypatch):
    vtt = tmp_path / "demo.zh-Hans.vtt"
    vtt.write_text(
        "WEBVTT\nKind: captions\nLanguage: zh\n\n"
        "00:00:01.000 --> 00:00:03.500 align:start position:0%\n"
        "<c>欢迎学习 &amp; 了解 STM32</c>\n\n"
        "00:00:03.500 --> 00:00:06.000\n"
        "欢迎学习 & 了解 STM32\n"
        "今天介绍嵌入式开发\n\n"
        "00:00:06.000 --> 00:00:08.000\n"
        "<00:00:06.500>   \n\n"
        "00:00:08.500 --> 00:00:11.000\n"
        "<i>GPIO 输出配置流程</i>\n",
        encoding="utf-8",
    )
    vtt_segs = subtitles.parse_subtitle_file(vtt)
    assert len(vtt_segs) == 3
    assert vtt_segs[0] == {"start": 1.0, "end": 3.5, "text": "欢迎学习 & 了解 STM32"}
    assert vtt_segs[1]["text"] == "今天介绍嵌入式开发"
    assert vtt_segs[2]["text"] == "GPIO 输出配置流程"

    srt = tmp_path / "demo.srt"
    srt.write_text(
        "1\n00:00:02,000 --> 00:00:05,500\n<b>第一句字幕</b>\n\n"
        "2\n00:00:05,500 --> 00:00:09,000\n第二句\n字幕\n",
        encoding="utf-8",
    )
    srt_segs = subtitles.parse_subtitle_file(srt)
    assert len(srt_segs) == 2
    assert srt_segs[0]["text"] == "第一句字幕"
    assert srt_segs[1]["text"] == "第二句 字幕"

    json3 = tmp_path / "demo.json3"
    json3.write_text(
        json.dumps({
            "events": [
                {"tStartMs": 1000, "dDurationMs": 2500, "segs": [{"utf8": "YouTube "}, {"utf8": "字幕1"}]},
                {"tStartMs": 3500, "dDurationMs": 1000, "segs": [{"utf8": "\n"}]},
                {"tStartMs": 4500, "dDurationMs": 3000, "segs": [{"utf8": "第二段演示代码"}]},
            ]
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    j3_segs = subtitles.parse_subtitle_file(json3)
    assert len(j3_segs) == 2
    assert j3_segs[0] == {"start": 1.0, "end": 3.5, "text": "YouTube 字幕1"}
    assert j3_segs[1] == {"start": 4.5, "end": 7.5, "text": "第二段演示代码"}

    bad_file = tmp_path / "corrupt.json3"
    bad_file.write_text("{not valid json", encoding="utf-8")
    assert subtitles.parse_subtitle_file(bad_file) == []
    assert subtitles.parse_subtitle_file(tmp_path / "missing.vtt") == []

    # Mock subprocess.run for fetch_platform_subtitles
    sub_dir = tmp_path / "sub_fetch"

    def fake_ytdlp_sub(cmd, **_kwargs):
        assert "--skip-download" in cmd
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "abc.info.json").write_text(
            json.dumps({"title": "真实字幕标题"}), encoding="utf-8"
        )
        (sub_dir / "abc.zh-Hans.vtt").write_text(
            "WEBVTT\n\n00:00:00.000 --> 00:00:04.000\n第一段完整讲解\n\n"
            "00:00:04.000 --> 00:00:08.000\n第二段原理分析\n\n"
            "00:00:08.000 --> 00:00:12.000\n第三段总结回顾\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subtitles.subprocess, "run", fake_ytdlp_sub)
    got_segs, got_title = subtitles.fetch_platform_subtitles("https://youtu.be/abc", sub_dir)
    assert got_title == "真实字幕标题"
    assert len(got_segs) == 3


def test_ffmpeg_dhash_segmented_keyframes_audio_and_480p(tmp_path):
    # 1) dHash exact/near-dup vs distinct image
    img_a = tmp_path / "a.jpg"
    img_a_dup = tmp_path / "a_dup.jpg"
    img_b = tmp_path / "b.jpg"

    im1 = Image.new("RGB", (160, 120), (240, 240, 240))
    d1 = ImageDraw.Draw(im1)
    d1.rectangle([10, 10, 75, 110], fill=(20, 20, 20))
    im1.save(img_a, quality=95)
    im1.save(img_a_dup, quality=65)

    im2 = Image.new("RGB", (160, 120), (20, 20, 20))
    d2 = ImageDraw.Draw(im2)
    d2.rectangle([85, 10, 150, 110], fill=(240, 240, 240))
    im2.save(img_b, quality=95)

    ha = ffmpeg.dhash(img_a)
    ha_dup = ffmpeg.dhash(img_a_dup)
    hb = ffmpeg.dhash(img_b)
    assert ffmpeg.hamming_distance(ha, ha) == 0
    assert ffmpeg.hamming_distance(ha, ha_dup) <= 6
    assert ffmpeg.hamming_distance(ha, hb) > 6

    # 2) Segmented keyframe extraction + dHash dedup on real multi-scene MP4
    vid = _make_synthetic_video(tmp_path / "scenes.mp4", duration_s=12)
    assert ffmpeg.has_video_stream(vid) is True
    assert ffmpeg.is_audio_file(vid) is False

    kf_dir = tmp_path / "kfs"
    frames = ffmpeg.extract_keyframes(vid, kf_dir, max_frames=8, dedup_threshold=6)
    assert 2 <= len(frames) <= 8
    # Consecutive identical frames inside each color block are deduplicated, leaving distinct scene reps
    assert len(list(kf_dir.glob("kf_*.jpg"))) == len(frames)
    assert frames[0][0] < 5.0
    assert frames[-1][0] >= 4.0

    # 3) Audio stream detection
    mp3 = _make_synthetic_audio(tmp_path / "voice.mp3", duration_s=3)
    assert ffmpeg.is_audio_file(mp3) is True
    assert ffmpeg.has_video_stream(mp3) is False

    # 4) transcode_480p succeeds & cleans temp files; preserves source on error
    hd_cmd = [
        ffmpeg.FFMPEG, "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=navy:s=1280x720:r=10:d=2",
        "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=16000:d=2",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
        str(tmp_path / "hd_clip.mkv"),
    ]
    subprocess.run(hd_cmd, check=True, capture_output=True)
    mkv_src = tmp_path / "hd_clip.mkv"
    mp4_dst = ffmpeg.transcode_480p(mkv_src)
    assert mp4_dst.suffix == ".mp4"
    assert mp4_dst.is_file() and mp4_dst.stat().st_size > 0
    assert not mkv_src.exists()
    assert not list(tmp_path.glob("*.480p.tmp.mp4"))

    bad_src = tmp_path / "corrupt.mp4"
    bad_src.write_bytes(b"not-a-real-mp4")
    with pytest.raises(subprocess.CalledProcessError):
        ffmpeg.transcode_480p(bad_src)
    assert bad_src.read_bytes() == b"not-a-real-mp4"
    assert not list(tmp_path.glob("*.480p.tmp.mp4"))


def test_audio_ingest_and_subtitle_first_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(embedder, "embed", _fake_embed)

    # 1) Pure audio ingest skips keyframes & vision, streams with audio MIME
    wav_file = _make_synthetic_audio(tmp_path / "podcast.wav", duration_s=4)
    kf_called = False

    def fail_kf(*_a, **_kw):
        nonlocal kf_called
        kf_called = True
        raise AssertionError("extract_keyframes must not run on pure audio")

    monkeypatch.setattr(ingest, "extract_keyframes", fail_kf)
    monkeypatch.setattr(
        transcribe,
        "transcribe",
        lambda _p: [{"start": 0.0, "end": 4.0, "text": "播客纯音频内容验证测试"}],
    )

    ids = ingest.add(str(wav_file), title="纯音频播客")
    assert len(ids) == 1
    status = ingest.process(ids[0], log=lambda _m: None)
    assert status == "done"
    assert kf_called is False

    with TestClient(server.app) as client:
        r_media = client.get(f"/api/media/{ids[0]}")
        assert r_media.status_code == 200
        assert r_media.headers["content-type"].startswith("audio/wav")

    # 2) Webpage URL with subtitle_first="true" skips Whisper completely & gracefully degrades without video
    whisper_called = False

    def fail_whisper(_p):
        nonlocal whisper_called
        whisper_called = True
        raise AssertionError("Whisper must be skipped when platform subtitles succeed")

    with monkeypatch.context() as mp:
        mp.setattr(transcribe, "transcribe", fail_whisper)
        mp.setattr(
            subtitles,
            "fetch_platform_subtitles",
            lambda _u, _d: (
                [
                    {"start": 0.0, "end": 5.0, "text": "第一段平台原生字幕内容介绍"},
                    {"start": 5.0, "end": 10.0, "text": "第二段详细解释 STM32 时钟树"},
                    {"start": 10.0, "end": 15.0, "text": "第三段讲解定时器和中断配置"},
                ],
                "YouTube 原生字幕视频",
            ),
        )
        mp.setattr(ingest, "_download", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no dl")))

        yt_ids = ingest.add("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        assert len(yt_ids) == 1
        yt_status = ingest.process(yt_ids[0], log=lambda _m: None)
        assert yt_status == "done"
        assert whisper_called is False

    conn = db.connect()
    row = conn.execute("SELECT title, status, duration_s FROM works WHERE id=?", (yt_ids[0],)).fetchone()
    assert row["title"] == "YouTube 原生字幕视频"
    assert row["status"] == "done"
    assert row["duration_s"] == 15.0
    conn.close()

    from videokb import notes, summarize

    # 3) HTML/JSON/text content-type guards on direct media URL never save error pages as mp4
    assert ingest._is_direct_media_url("https://www.youtube.com/watch?v=abc") is False
    assert ingest._is_direct_media_url("https://cdn.example.com/clip.mp4?t=1") is True

    class _FakeResp:
        def __init__(self, ctype: str, data: bytes = b"{}"):
            self.headers = {"content-type": ctype}
            self._data = data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_bytes(self, _size):
            yield self._data

    conn_dl = db.connect()
    for bad_ctype in ("application/json; charset=utf-8", "text/plain", "application/xml"):
        monkeypatch.setattr(
            ingest.httpx,
            "stream",
            lambda *_a, _ct=bad_ctype, **_kw: _FakeResp(_ct, b'{"error":"denied"}'),
        )
        with pytest.raises(RuntimeError, match="非媒体错误响应"):
            ingest._download(conn_dl, 999, "https://cdn.example.com/fail.mp4")
        assert not (config.get_path("SOURCES_DIR") / "0999_fail.mp4").exists()
        assert not (config.get_path("SOURCES_DIR") / "0999_fail.mp4.part").exists()
    conn_dl.close()

    # 4) subtitle_first="false" falls back to _download + Whisper transcribe
    monkeypatch.setenv("SUBTITLE_FIRST", "false")
    dl_audio = _make_synthetic_audio(tmp_path / "dl_fallback.m4a", duration_s=3)
    fb_calls = {"dl": 0, "whisper": 0}

    def fake_dl(conn_arg, wid_arg, _url_arg):
        fb_calls["dl"] += 1
        db.touch(conn_arg, wid_arg, file_path=str(dl_audio), size_bytes=dl_audio.stat().st_size)
        return dl_audio

    def fake_whisper(_p):
        fb_calls["whisper"] += 1
        return [{"start": 0.0, "end": 3.0, "text": "回退本地 Whisper 转写结果"}]

    monkeypatch.setattr(ingest, "_download", fake_dl)
    monkeypatch.setattr(transcribe, "transcribe", fake_whisper)
    fb_ids = ingest.add("https://www.youtube.com/watch?v=fallback999")
    assert ingest.process(fb_ids[0], log=lambda _m: None) == "done"
    assert fb_calls == {"dl": 1, "whisper": 1}

    # 5) Done-work self-healing preserves user manual tags & handwritten notes (#3)
    monkeypatch.setenv("TEXT_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("TEXT_MODEL", "qwen2.5")
    monkeypatch.setenv("VISION_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("VISION_MODEL", "qwen2.5vl")
    monkeypatch.setenv("VISION_MODE", "vlm_all")

    kf_heal = tmp_path / "heal_kf.jpg"
    Image.new("RGB", (64, 64), (100, 120, 140)).save(kf_heal)
    conn_h = db.connect()
    conn_h.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status, summary) "
        "VALUES ('file', 'heal.mp4', '自愈保护测试', 20.0, 'done', ?)",
        (
            json.dumps({
                "one_sentence": "原始概括",
                "key_points": ["要点A"],
                "tags": ["用户手工标签1", "用户手工标签2"],
            }, ensure_ascii=False),
        ),
    )
    hw_id = int(conn_h.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn_h.execute(
        "INSERT INTO segments (work_id, idx, start_s, end_s, text) VALUES (?, 0, 0.0, 15.0, '测试语音转写内容')",
        (hw_id,),
    )
    conn_h.execute(
        "INSERT INTO keyframes (work_id, t_s, path, ocr_text, visual_desc) VALUES (?, 5.0, ?, '', '')",
        (hw_id, str(kf_heal)),
    )
    conn_h.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?, 0, 3.0, '手写卡片', '不可被覆盖', ?)",
        (hw_id, embedder.to_blob(_fake_embed(["手写卡片"])[0])),
    )
    conn_h.commit()
    conn_h.close()

    monkeypatch.setattr(vision, "analyze_frames", lambda frames, **_kw: {frames[0][0]: ("OCR", "补全描述")})
    monkeypatch.setattr(
        summarize,
        "summarize",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should preserve existing summary")),
    )
    monkeypatch.setattr(
        notes,
        "generate",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not overwrite user notes")),
    )
    assert ingest.process(hw_id, log=lambda _m: None) == "done"

    conn_chk = db.connect()
    h_row = conn_chk.execute("SELECT summary FROM works WHERE id=?", (hw_id,)).fetchone()
    h_notes = conn_chk.execute("SELECT point, detail FROM notes WHERE work_id=?", (hw_id,)).fetchall()
    conn_chk.close()
    assert json.loads(h_row["summary"])["tags"] == ["用户手工标签1", "用户手工标签2"]
    assert len(h_notes) == 1
    assert h_notes[0]["point"] == "手写卡片"


def test_ocr_and_hybrid_vision_modes(tmp_path, monkeypatch):
    # Create test images (high-info text slide & plain frame)
    img1 = tmp_path / "kf_1.jpg"
    img2 = tmp_path / "kf_2.jpg"
    img3 = tmp_path / "kf_3.jpg"

    slide = Image.new("RGB", (480, 160), "white")
    draw = ImageDraw.Draw(slide)
    draw.text((20, 45), "STM32F103 VideoKB 2026", fill="black")
    slide.save(img1, quality=95)
    slide.save(img2, quality=95)
    Image.new("RGB", (240, 160), (60, 80, 100)).save(img3, quality=95)

    # 1) Real RapidOCR check when installed
    if importlib.util.find_spec("rapidocr_onnxruntime") is not None:
        t0 = time.perf_counter()
        txt = ocr.extract_text(img1)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert "STM32" in txt.upper()
        assert elapsed_ms < 10000

    # 2) Graceful degradation when rapidocr_onnxruntime is absent (core-only wheel simulation)
    monkeypatch.setattr(ocr, "_ocr_engine", None)
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)
    assert ocr.is_available() is False
    assert ocr.extract_text(img1) == ""

    # 3) Hybrid mode significantly reduces VLM calls by pre-filtering with OCR
    monkeypatch.setattr(ocr, "is_available", lambda: True)
    fake_ocrs = {
        str(img1): "STM32F103 GPIO 推挽输出配置寄存器详细说明",  # idx=0 -> VLM
        str(img2): "STM32F103 GPIO 推挽输出配置寄存器详细说明",  # idx=1 -> dup OCR >=0.7 -> skip VLM
        str(img3): "",  # idx=2 -> short/empty OCR -> skip VLM
    }
    monkeypatch.setattr(ocr, "extract_text", lambda p, min_confidence=0.5: fake_ocrs.get(str(p), ""))
    monkeypatch.setattr(llm, "is_vision_configured", lambda settings=None: True)

    vlm_calls: list[Path] = []

    def fake_describe(p):
        vlm_calls.append(Path(p))
        return "VLM文字", "PPT页面"

    monkeypatch.setattr(vision, "describe_frame", fake_describe)

    frames = [(0.0, img1), (2.0, img2), (4.0, img3), (6.0, img2), (8.0, img3)]
    res_hybrid = vision.analyze_frames(frames, mode="hybrid")
    assert len(vlm_calls) == 1  # Only idx=0 called VLM out of 5 frames!
    assert res_hybrid[0.0][1] == "PPT页面"
    assert res_hybrid[2.0] == ("STM32F103 GPIO 推挽输出配置寄存器详细说明", "")

    # 4) local_ocr mode calls VLM 0 times & does not trigger backfilling loop
    vlm_calls.clear()
    res_local = vision.analyze_frames(frames, mode="local_ocr")
    assert len(vlm_calls) == 0
    assert res_local[0.0] == ("STM32F103 GPIO 推挽输出配置寄存器详细说明", "")

    # 5) vlm_all calls VLM on every frame
    vlm_calls.clear()
    vision.analyze_frames(frames[:3], mode="vlm_all")
    assert len(vlm_calls) == 3

    # Verify _heal_vision_sql prevents local_ocr and hybrid infinite loops
    assert server._heal_vision_sql("local_ocr") is None
    assert "NOT EXISTS" in (server._heal_vision_sql("hybrid") or "")


def test_fts_matrix_cache_invalidation_speed_and_notes_hybrid(tmp_path, monkeypatch):
    # 1) Bilingual tokenization & FTS5 query syntax safety
    toks = fts.tokenize_for_fts("STM32F103 与 BGE-small 模型 HTTP 404 状态")
    assert "stm32f103" in toks
    assert "bge" in toks
    assert "small" in toks
    assert "bgesmall" in toks
    assert "http" in toks
    assert "404" in toks
    assert "模型" in toks

    monkeypatch.setattr(embedder, "embed", _fake_embed)
    db_file = tmp_path / "matrix_test.db"
    conn1 = db.connect(db_file)

    conn1.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status) "
        "VALUES ('file', 'a.mp4', '嵌入式开发入门', 120.0, 'done')"
    )
    w1 = int(conn1.execute("SELECT last_insert_rowid()").fetchone()[0])
    c_text = "本节演示 STM32F407 定时器 PWM 输出配置"
    conn1.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, text, embedding) "
        "VALUES (?, 0, 10.0, 40.0, ?, ?, ?)",
        (w1, c_text, c_text, embedder.to_blob(_fake_embed([c_text])[0])),
    )
    # Give note a neutral/weak vector so lexical FTS5 + RRF must lift STM32F407
    neutral_vec = np.zeros(512, dtype=np.float32)
    neutral_vec[0] = 1.0
    conn1.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) "
        "VALUES (?, 0, 12.0, 'STM32F407 定时器', '配置 ARR 与 PSC 控制 PWM 频率', ?)",
        (w1, embedder.to_blob(neutral_vec)),
    )
    db.sync_fts_for_work(conn1, w1)

    # Weird FTS5 operators must not raise sqlite3.OperationalError
    for weird in ('"*AND OR NOT NEAR:^(test)"', '((()))', 'STM32: "404" ^ *'):
        res = retrieve.search(weird, conn=conn1)
        assert isinstance(res, list)

    # Hybrid notes search finds English model name via notes_fts BM25 + RRF
    n_hits = retrieve.search_notes("STM32F407", conn=conn1)
    assert len(n_hits) == 1
    assert n_hits[0]["point"] == "STM32F407 定时器"

    # 2) Cross-connection cache invalidation (both INSERT and in-place UPDATE)
    _ = retrieve.search("STM32F407", conn=conn1)
    conn2 = db.connect(db_file)
    conn2.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status) "
        "VALUES ('file', 'b.mp4', 'Python Web 异步', 120.0, 'done')"
    )
    w2 = int(conn2.execute("SELECT last_insert_rowid()").fetchone()[0])
    new_text = "FastAPI WebSocket 实时消息推送实践"
    conn2.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, text, embedding) "
        "VALUES (?, 0, 20.0, 50.0, ?, ?, ?)",
        (w2, new_text, new_text, embedder.to_blob(_fake_embed([new_text])[0])),
    )
    db.sync_fts_for_work(conn2, w2)
    conn2.commit()

    # conn1 immediately sees w2 inserted by conn2
    hits_after_insert = retrieve.search("FastAPI WebSocket", conn=conn1)
    assert any(h["work_id"] == w2 for h in hits_after_insert)

    # In-place UPDATE on existing note embedding from conn2 invalidates cache for conn3
    conn2.execute(
        "UPDATE notes SET point='已更新 FastAPI 卡片', embedding=? WHERE work_id=?",
        (embedder.to_blob(_fake_embed(["已更新 FastAPI 卡片"])[0]), w1),
    )
    db.sync_fts_for_work(conn2, w1)
    conn2.commit()
    conn2.close()

    conn3 = db.connect(db_file)
    notes_after_update = retrieve.search_notes("已更新 FastAPI", conn=conn3)
    assert any(n["point"] == "已更新 FastAPI 卡片" for n in notes_after_update)
    conn3.close()
    conn1.close()

    # 3) Matrix retrieval speed benchmark on 2,000 chunks (<20ms warm query)
    bench_db = tmp_path / "bench_2k.db"
    bconn = db.connect(bench_db)
    bconn.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status) "
        "VALUES ('file', 'bench.mp4', '基准测试长视频', 3600.0, 'done')"
    )
    bw = int(bconn.execute("SELECT last_insert_rowid()").fetchone()[0])
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(2000, 512)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    rows_to_insert = [
        (
            bw,
            i,
            float(i),
            float(i + 1),
            f"第 {i} 段示例语音内容",
            f"第 {i} 段示例语音内容" + (" STM32H743 主频" if i == 1234 else ""),
            embedder.to_blob(vecs[i]),
        )
        for i in range(2000)
    ]
    bconn.executemany(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, text, embedding) "
        "VALUES (?,?,?,?,?,?,?)",
        rows_to_insert,
    )
    bconn.commit()
    db.sync_fts_for_work(bconn, bw)

    # Cold warm-up builds matrix cache
    _ = retrieve.search("STM32H743 主频", conn=bconn)
    t0 = time.perf_counter()
    bhits = retrieve.search("STM32H743 主频", top_k=5, conn=bconn)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert any("STM32H743" in h["text"] for h in bhits)
    assert elapsed_ms < 20.0, f"Warm 2k matrix+FTS5 search took {elapsed_ms:.2f}ms"
    bconn.close()


def test_storage_retention_cleanup_upload_and_sse_events(tmp_path, monkeypatch):
    monkeypatch.setattr(embedder, "embed", _fake_embed)

    # External user file MUST NEVER be deleted or transcoded by retention/cleanup
    ext_dir = tmp_path / "user_videos"
    ext_dir.mkdir()
    ext_mp4 = _make_synthetic_video(ext_dir / "keep_me.mp4", duration_s=3)
    ext_size = ext_mp4.stat().st_size

    sources = config.get_path("SOURCES_DIR")
    managed_vid_dir = sources / "0002"
    managed_vid_dir.mkdir(parents=True, exist_ok=True)
    managed_mp4 = _make_synthetic_video(managed_vid_dir / "dl.mp4", duration_s=3)

    conn = db.connect()
    conn.execute(
        "INSERT INTO works (source_type, source_ref, file_path, size_bytes, title, status) "
        "VALUES ('file', ?, ?, ?, '用户本地视频', 'done')",
        (str(ext_mp4), str(ext_mp4), ext_size),
    )
    w_ext = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

    conn.execute(
        "INSERT INTO works (source_type, source_ref, file_path, size_bytes, title, status) "
        "VALUES ('url', 'https://www.bilibili.com/video/BV1test', ?, ?, '受管URL视频', 'done')",
        (str(managed_mp4), managed_mp4.stat().st_size),
    )
    w_url = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.commit()

    # Retention audio_only ignores external user files, deletes managed URL video
    res_ext = ingest.apply_media_retention(conn, w_ext, retention="audio_only")
    assert res_ext["changed"] is False
    assert ext_mp4.is_file()

    res_url = ingest.apply_media_retention(conn, w_url, retention="audio_only")
    assert res_url["changed"] is True
    assert res_url["freed_bytes"] > 0
    assert not managed_mp4.exists()
    url_row = conn.execute("SELECT file_path, size_bytes FROM works WHERE id=?", (w_url,)).fetchone()
    assert url_row["file_path"] is None
    assert url_row["size_bytes"] == 0

    # Recreate a managed file for /api/storage & /api/storage/cleanup
    managed_mp4_2 = _make_synthetic_video(sources / "managed_2.mp4", duration_s=3)
    conn.execute(
        "UPDATE works SET file_path=?, size_bytes=? WHERE id=?",
        (str(managed_mp4_2), managed_mp4_2.stat().st_size, w_url),
    )
    conn.commit()
    conn.close()

    with TestClient(server.app) as client:
        r_st = client.get("/api/storage")
        assert r_st.status_code == 200
        st_data = r_st.json()
        assert st_data["ok"] is True
        assert st_data["reclaimable"]["count"] == 1
        assert st_data["reclaimable"]["bytes"] == managed_mp4_2.stat().st_size

        assert client.post("/api/storage/cleanup", json={"action": "bad"}).status_code == 400
        r_clean = client.post("/api/storage/cleanup", json={"action": "delete_sources"})
        assert r_clean.status_code == 200
        cdata = r_clean.json()
        assert cdata["processed"] == 1
        assert cdata["freed_bytes"] > 0
        assert not managed_mp4_2.exists()
        assert ext_mp4.is_file()  # External file untouched!

        # Recreate managed HD video and test compress_480p cleanup
        hd_managed = sources / "hd_managed.mkv"
        subprocess.run(
            [
                ffmpeg.FFMPEG, "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=10:duration=2",
                "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=16000:d=2",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest",
                str(hd_managed),
            ],
            check=True,
            capture_output=True,
        )
        conn_up = db.connect()
        conn_up.execute(
            "UPDATE works SET file_path=?, size_bytes=? WHERE id=?",
            (str(hd_managed), hd_managed.stat().st_size, w_url),
        )
        conn_up.commit()
        conn_up.close()
        r_comp = client.post("/api/storage/cleanup", json={"action": "compress_480p"})
        assert r_comp.status_code == 200
        assert r_comp.json()["processed"] == 1
        assert (sources / "hd_managed.mp4").is_file()
        assert not hd_managed.exists()
        assert ffmpeg.probe_video_height(sources / "hd_managed.mp4") == 480

        # Second compress_480p must be strictly idempotent (processed == 0, count == 0) (#6)
        r_st_after = client.get("/api/storage").json()
        assert r_st_after["compressible_videos"]["count"] == 0
        r_comp_2 = client.post("/api/storage/cleanup", json={"action": "compress_480p"})
        assert r_comp_2.status_code == 200
        assert r_comp_2.json()["processed"] == 0

        # Upload endpoint tests
        enqueued_calls: list[int] = []
        monkeypatch.setattr(
            server.pipeline,
            "enqueue",
            lambda wid, priority=0: enqueued_calls.append(wid) or True,
        )

        # Valid upload with `files` and `file` field names
        r_up = client.post(
            "/api/upload",
            files=[("files", ("demo_clip.mp4", b"fake-mp4-payload-1234", "video/mp4"))],
        )
        assert r_up.status_code == 200
        up_json = r_up.json()
        assert up_json["ok"] is True
        assert up_json["queued"] == 1
        assert len(enqueued_calls) == 1
        uploaded_mp4 = sources / "uploads" / "demo_clip.mp4"
        assert uploaded_mp4.is_file()

        # Uploaded local file (`source_type='file'`) MUST NOT be deleted by delete_sources (#1)
        conn_u = db.connect()
        conn_u.execute("UPDATE works SET status='done' WHERE id=?", (up_json["work_ids"][0],))
        conn_u.commit()
        conn_u.close()
        r_st_up = client.get("/api/storage").json()
        assert r_st_up["deletable_sources"]["count"] == 1  # Only w_url (hd_managed.mp4)
        assert r_st_up["reclaimable"]["count"] == 1
        r_del_all = client.post("/api/storage/cleanup", json={"action": "delete_sources"})
        assert r_del_all.status_code == 200
        assert r_del_all.json()["processed"] == 1
        assert uploaded_mp4.is_file()  # Uploaded file preserved!

        r_up_audio = client.post(
            "/api/upload",
            files=[("file", ("voice_note.mp3", b"fake-mp3-payload-1234", "audio/mpeg"))],
        )
        assert r_up_audio.status_code == 200
        assert r_up_audio.json()["queued"] == 1
        assert (sources / "uploads" / "voice_note.mp3").is_file()

        # Long filename (>= 260 chars) succeeds cleanly & Windows reserved names prefixed with _ (#4, #12)
        long_name = ("超长上传文件名_" * 45) + ".mp4"
        assert len(long_name) >= 260
        r_long = client.post(
            "/api/upload",
            files=[("files", (long_name, b"long-name-mp4-data", "video/mp4"))],
        )
        assert r_long.status_code == 200
        assert r_long.json()["queued"] == 1

        r_con = client.post(
            "/api/upload",
            files=[("files", ("CON.mp4", b"reserved-con-data", "video/mp4"))],
        )
        assert r_con.status_code == 200
        assert (sources / "uploads" / "_CON.mp4").is_file()

        # Reject colon `:` in client filename (#12)
        r_colon = client.post(
            "/api/upload",
            files=[("files", ("C:evil.mp4", b"bad", "video/mp4"))],
        )
        assert r_colon.status_code == 400

        # Invalid extension -> 400
        r_bad_ext = client.post(
            "/api/upload",
            files=[("files", ("malware.exe", b"MZ", "application/octet-stream"))],
        )
        assert r_bad_ext.status_code == 400

        # Empty file -> 400
        r_empty = client.post(
            "/api/upload",
            files=[("files", ("empty.mp3", b"", "audio/mpeg"))],
        )
        assert r_empty.status_code == 400

        # Multi-file atomic rollback: 1st valid + 2nd oversized -> 413, zero orphans left (#5)
        before_uploads = set((sources / "uploads").iterdir())
        monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 1024)
        r_batch_fail = client.post(
            "/api/upload",
            files=[
                ("files", ("atomic_good.mp4", b"small-valid-payload", "video/mp4")),
                ("files", ("atomic_huge.mp4", b"x" * 4096, "video/mp4")),
            ],
        )
        assert r_batch_fail.status_code == 413
        assert set((sources / "uploads").iterdir()) == before_uploads
        assert not list((sources / "uploads").glob("*.part"))

        # SSE /api/events initial status event + asyncio.to_thread usage (#2, #9)
        src_events = inspect.getsource(server.api_events)
        assert "asyncio.to_thread" in src_events
        with client.stream("GET", "/api/events") as sse_resp:
            assert sse_resp.status_code == 200
            assert sse_resp.headers["content-type"].startswith("text/event-stream")
            lines_iter = sse_resp.iter_lines()
            ev_line = next(lines_iter)
            data_line = next(lines_iter)
            assert ev_line == "event: status"
            assert data_line.startswith("data:")
            payload = json.loads(data_line[5:].strip())
            assert {"waiting", "current", "done", "failed", "progress"} <= set(payload.keys())

    # TaskPipeline bounded queue drops oldest without crashing + wake_subscribers
    pipe = pipeline.TaskPipeline(processor=lambda _w: None)
    woke = []
    sub_q = pipe.subscribe(on_event=lambda: woke.append(True))
    for i in range(40):
        pipe.update_progress(1, "ocr", f"step {i}", i)
    assert sub_q.qsize() == 32
    first_item = sub_q.get_nowait()
    assert first_item["data"]["detail"] == "step 8"
    pipe.wake_subscribers()
    assert len(woke) >= 41
    pipe.unsubscribe(sub_q)
    assert re.search(r"step \d+", first_item["data"]["detail"])


def test_nitpick_round1_regressions_subtitles_readonly_fts_and_backfilling(tmp_path, monkeypatch):
    monkeypatch.setattr(embedder, "embed", _fake_embed)

    # 1) #10 Subtitle language ranking (zh-Hans-orig > en-US > ja; zh-Hant not shadowed) + GBK/UTF-16 decoding
    f_orig = tmp_path / "vid.zh-Hans-orig.vtt"
    f_en = tmp_path / "vid.en-US.vtt"
    f_ja = tmp_path / "vid.ja.vtt"
    f_hant = tmp_path / "vid.zh-Hant.vtt"
    f_zh = tmp_path / "vid.zh.vtt"
    ranked = sorted([f_ja, f_en, f_hant, f_orig, f_zh], key=subtitles._rank_subtitle_file)
    assert ranked[0] == f_orig
    assert ranked.index(f_zh) < ranked.index(f_hant) < ranked.index(f_en) < ranked.index(f_ja)

    gbk_srt = tmp_path / "gbk_sub.srt"
    gbk_srt.write_bytes(
        "1\n00:00:01,000 --> 00:00:04,000\n中文字幕编码测试内容\n".encode("gb18030")
    )
    gbk_segs = subtitles.parse_subtitle_file(gbk_srt)
    assert gbk_segs == [{"start": 1.0, "end": 4.0, "text": "中文字幕编码测试内容"}]

    utf16_vtt = tmp_path / "u16.vtt"
    utf16_vtt.write_bytes(
        "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n双字节字幕测试\n".encode("utf-16")
    )
    assert subtitles.parse_subtitle_file(utf16_vtt) == [
        {"start": 1.0, "end": 3.0, "text": "双字节字幕测试"}
    ]

    # 2) #7 Read-only DB with empty chunks_fts/notes_fts falls back to _lexical_score cleanly
    ro_db_path = tmp_path / "readonly_empty_fts.db"
    rw = db.connect(ro_db_path)
    rw.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status) "
        "VALUES ('file', 'ro.mp4', '只读老库测试', 60.0, 'done')"
    )
    rw_wid = int(rw.execute("SELECT last_insert_rowid()").fetchone()[0])
    txt = "向量检索与倒排索引混合打分测试"
    rw.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, text, embedding) "
        "VALUES (?, 0, 5.0, 20.0, ?, ?, ?)",
        (rw_wid, txt, txt, embedder.to_blob(_fake_embed([txt])[0])),
    )
    rw.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) "
        "VALUES (?, 0, 5.0, '倒排索引要点', '只读库降级词法打分', ?)",
        (rw_wid, embedder.to_blob(_fake_embed(["倒排索引要点 只读库降级词法打分"])[0])),
    )
    rw.execute("DELETE FROM chunks_fts")
    rw.execute("DELETE FROM notes_fts")
    rw.commit()
    rw.close()

    ro_conn = sqlite3.connect(f"file:{ro_db_path.as_posix()}?mode=ro", uri=True)
    ro_conn.row_factory = sqlite3.Row
    assert retrieve._fts_is_ready(ro_conn, "chunks", "chunks_fts") is False
    ro_hits = retrieve.search("倒排索引混合打分", use_vector=False, use_lexical=True, conn=ro_conn)
    assert len(ro_hits) == 1
    ro_notes = retrieve.search_notes("倒排索引要点", conn=ro_conn)
    assert len(ro_notes) == 1
    ro_conn.close()

    # 3) #11 Pure-visual done work with 0 segments must NOT trigger backfilling count
    monkeypatch.setenv("TEXT_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("TEXT_MODEL", "qwen2.5")
    c_bf = db.connect()
    c_bf.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status) "
        "VALUES ('file', 'silent_visual.mp4', '纯画面无语音视频', 30.0, 'done')"
    )
    silent_wid = int(c_bf.execute("SELECT last_insert_rowid()").fetchone()[0])
    c_bf.execute(
        "INSERT INTO keyframes (work_id, t_s, path, ocr_text, visual_desc) "
        "VALUES (?, 2.0, 'kf.jpg', '演示图', '动画')",
        (silent_wid,),
    )
    c_bf.commit()
    c_bf.close()

    with TestClient(server.app) as client:
        assert client.get("/api/works").json()["queue"]["backfilling"] == 0
        assert server._queue_snapshot_with_db()["backfilling"] == 0

        # #4 OSError during upload disk write returns structured 400 (never 500)
        import builtins
        real_open = builtins.open

        def fail_part_open(file, mode="r", *args, **kwargs):
            if str(file).endswith(".part") and "w" in str(mode):
                raise OSError("simulated path length or disk write error")
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", fail_part_open)
        r_oserr = client.post(
            "/api/upload",
            files=[("files", ("write_fail.mp4", b"data", "video/mp4"))],
        )
        assert r_oserr.status_code == 400
        assert r_oserr.json()["ok"] is False

    # #2 Verify server.main configures _GracefulServer with timeout_graceful_shutdown=3 & wakes SSE
    src_main = inspect.getsource(server.main)
    assert "timeout_graceful_shutdown=3" in src_main
    assert "wake_subscribers" in src_main


def test_nitpick_round2_regressions(tmp_path, monkeypatch):
    monkeypatch.setattr(embedder, "embed", _fake_embed)

    # 1) R2-#3 Low-res 320x240 stays unscaled; portrait 720x1280 scales to 480x854; cover-art stream ignored
    lowres = tmp_path / "lowres.mp4"
    subprocess.run(
        [
            ffmpeg.FFMPEG, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(lowres),
        ],
        check=True,
        capture_output=True,
    )
    assert ffmpeg.needs_480p_transcode(lowres) is False
    assert ffmpeg.transcode_480p(lowres) == lowres.resolve()
    assert ffmpeg.probe_video_stream_info(lowres)[1:3] == (320, 240)

    portrait = tmp_path / "portrait.mp4"
    subprocess.run(
        [
            ffmpeg.FFMPEG, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=720x1280:rate=10:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(portrait),
        ],
        check=True,
        capture_output=True,
    )
    assert ffmpeg.needs_480p_transcode(portrait) is True
    out_portrait = ffmpeg.transcode_480p(portrait)
    assert out_portrait == portrait.resolve()
    p_codec, p_w, p_h, _ = ffmpeg.probe_video_stream_info(out_portrait)
    assert p_codec == "h264"
    assert (p_w, p_h) == (480, 854)
    assert ffmpeg.needs_480p_transcode(out_portrait) is False

    # Multi-stream MP4 with unmarked mjpeg stream 0 + real 1280x720 video stream 1
    cover_jpg = tmp_path / "cover.jpg"
    Image.new("RGB", (640, 640), (30, 60, 90)).save(cover_jpg)
    multi_mp4 = tmp_path / "multi_cover.mp4"
    subprocess.run(
        [
            ffmpeg.FFMPEG, "-y", "-loglevel", "error",
            "-loop", "1", "-t", "2", "-i", str(cover_jpg),
            "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=10:duration=2",
            "-map", "0:v", "-map", "1:v",
            "-c:v:0", "mjpeg", "-c:v:1", "libx264", "-preset", "ultrafast", "-pix_fmt:1", "yuv420p",
            str(multi_mp4),
        ],
        check=True,
        capture_output=True,
    )
    m_codec, m_w, m_h, m_idx = ffmpeg.probe_video_stream_info(multi_mp4)
    assert m_idx == 1
    assert m_codec == "h264"
    assert (m_w, m_h) == (1280, 720)
    out_multi = ffmpeg.transcode_480p(multi_mp4)
    assert ffmpeg.probe_video_stream_info(out_multi)[1:3] == (854, 480)

    # 2) R2-#1 Same-stem foo.mp4 and foo.mkv in SOURCES_DIR never overwrite each other
    sources = config.get_path("SOURCES_DIR")
    foo_mp4 = sources / "foo.mp4"
    foo_mp4.write_bytes(b"existing-mp4-sentinel")
    foo_mkv = sources / "foo.mkv"
    subprocess.run(
        [
            ffmpeg.FFMPEG, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=10:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(foo_mkv),
        ],
        check=True,
        capture_output=True,
    )
    conn = db.connect()
    conn.execute(
        "INSERT INTO works (source_type, source_ref, file_path, size_bytes, title, status) "
        "VALUES ('url', 'https://example.com/1', ?, ?, 'FooMP4', 'done')",
        (str(foo_mp4), foo_mp4.stat().st_size),
    )
    w_mp4 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.execute(
        "INSERT INTO works (source_type, source_ref, file_path, size_bytes, title, status) "
        "VALUES ('url', 'https://example.com/2', ?, ?, 'FooMKV', 'done')",
        (str(foo_mkv), foo_mkv.stat().st_size),
    )
    w_mkv = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.commit()
    conn.close()

    with TestClient(server.app) as client:
        r_clean = client.post("/api/storage/cleanup", json={"action": "compress_480p"})
        assert r_clean.status_code == 200
        assert foo_mp4.read_bytes() == b"existing-mp4-sentinel"
        assert not foo_mkv.exists()

        conn_chk = db.connect()
        p_mp4 = Path(conn_chk.execute("SELECT file_path FROM works WHERE id=?", (w_mp4,)).fetchone()[0])
        p_mkv = Path(conn_chk.execute("SELECT file_path FROM works WHERE id=?", (w_mkv,)).fetchone()[0])
        conn_chk.close()
        assert p_mp4 != p_mkv
        assert p_mp4.is_file() and p_mkv.is_file()
        assert p_mkv.name.startswith("foo_480p_")

        # 3) R2-#6 Upload allows continuous dots like demo..final.mp4 and GET /favicon.ico returns 200
        monkeypatch.setattr(server.pipeline, "enqueue", lambda *_a, **_kw: True)
        r_dots = client.post(
            "/api/upload",
            files=[("files", ("demo..final.mp4", b"dots-payload", "video/mp4"))],
        )
        assert r_dots.status_code == 200
        assert (sources / "uploads" / "demo..final.mp4").is_file()

        r_fav = client.get("/favicon.ico")
        assert r_fav.status_code == 200
        assert "svg" in r_fav.headers["content-type"]

    # 4) R2-#2 Done self-healing preserves existing ocr_text when new ocr_text == ""
    monkeypatch.setenv("VISION_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("VISION_MODEL", "qwen2.5vl")
    monkeypatch.setenv("VISION_MODE", "hybrid")
    monkeypatch.setattr(ocr, "is_available", lambda: False)
    monkeypatch.setattr(vision, "describe_frame", lambda _p: ("", "PPT架构图"))

    kf_p = tmp_path / "kf_keep_ocr.jpg"
    Image.new("RGB", (64, 64), (50, 50, 50)).save(kf_p)
    conn_ocr = db.connect()
    conn_ocr.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status) "
        "VALUES ('file', 'keep_ocr.mp4', 'OCR保留测试', 20.0, 'done')"
    )
    w_ocr = int(conn_ocr.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn_ocr.execute(
        "INSERT INTO segments (work_id, idx, start_s, end_s, text) VALUES (?, 0, 0.0, 10.0, '语音片段')",
        (w_ocr,),
    )
    conn_ocr.execute(
        "INSERT INTO keyframes (work_id, t_s, path, ocr_text, visual_desc) VALUES (?, 4.0, ?, 'STM32寄存器配置', '')",
        (w_ocr, str(kf_p)),
    )
    conn_ocr.commit()
    conn_ocr.close()

    assert ingest.process(w_ocr, log=lambda _m: None) == "done"
    conn_ocr2 = db.connect()
    kf_row = conn_ocr2.execute(
        "SELECT ocr_text, visual_desc FROM keyframes WHERE work_id=?", (w_ocr,)
    ).fetchone()
    conn_ocr2.close()
    assert kf_row["ocr_text"] == "STM32寄存器配置"
    assert kf_row["visual_desc"] == "PPT架构图"

    # 5) R2-#4 FTS readiness cache hits on warm queries + invalidates across connections;
    #    R2-#5 search_notes recalls NULL-embedding manual cards via notes_fts
    db_p = tmp_path / "fts_cache_null_note.db"
    c1 = db.connect(db_p)
    c1.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status) "
        "VALUES ('file', 'n.mp4', '手写卡片检索', 30.0, 'done')"
    )
    wn = int(c1.execute("SELECT last_insert_rowid()").fetchone()[0])
    c1.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) "
        "VALUES (?, 0, 5.0, 'STM32H743 定时器', '手动补充无向量卡片', NULL)",
        (wn,),
    )
    db.sync_fts_for_work(c1, wn)
    c1.commit()

    # Warm FTS cache + recall NULL-embedding note
    assert retrieve._fts_is_ready(c1, "notes", "notes_fts") is True
    key_notes = (str(db_p.resolve()), "notes_fts")
    assert key_notes in retrieve._fts_ready_cache
    null_hits = retrieve.search_notes("STM32H743", conn=c1)
    assert len(null_hits) == 1
    assert null_hits[0]["point"] == "STM32H743 定时器"
    assert null_hits[0]["score"] >= 0.45

    # Cross-connection modification changes DB/WAL state -> FTS cache recomputes
    c2 = db.connect(db_p)
    c2.execute("DELETE FROM notes_fts")
    c2.commit()
    c2.close()
    assert retrieve._fts_is_ready(c1, "notes", "notes_fts") is True  # Auto-backfilled cleanly!
    c1.close()

