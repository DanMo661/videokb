"""FFmpeg helpers backed by the imageio-ffmpeg bundled binary (no system install)."""
from __future__ import annotations

import logging
import math
import re
import subprocess
import uuid
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

logger = logging.getLogger("videokb.ffmpeg")

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".flv", ".m4v", ".ts"}
AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac"}
MEDIA_EXTS = VIDEO_EXTS | AUDIO_EXTS

_STREAM_LINE_RE = re.compile(r"^\s*Stream\s+#\d+:\d+", re.MULTILINE)
_IMAGE_CODECS = frozenset({"mjpeg", "png", "bmp", "webp", "gif", "tiff"})


def is_audio_file(path: str | Path) -> bool:
    """Return True when the file extension denotes a pure audio format."""
    return Path(path).suffix.lower() in AUDIO_EXTS


def probe_streams(path: str | Path) -> tuple[bool, bool, bool]:
    """Probe media file streams -> (has_video, has_audio, parsed_ok)."""
    p = Path(path)
    if is_audio_file(p):
        return False, True, True
    if not p.is_file():
        return False, False, False
    r = subprocess.run(
        [FFMPEG, "-i", str(p)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stderr = r.stderr or ""
    parsed_ok = bool(_STREAM_LINE_RE.search(stderr))
    if not parsed_ok:
        return False, False, False
    has_video = any(
        "Video:" in line and "(attached pic)" not in line
        for line in stderr.splitlines()
        if "Stream #" in line
    )
    has_audio = any("Audio:" in line for line in stderr.splitlines() if "Stream #" in line)
    return has_video, has_audio, True


def has_video_stream(path: str | Path) -> bool:
    """Return True when `path` contains a real (non-album-art) video stream."""
    has_video, _has_audio, parsed_ok = probe_streams(path)
    return parsed_ok and has_video


def probe_video_stream_info(video: Path) -> tuple[str, int, int, int]:
    """Return (codec, width, height, v_idx) preferring real video over cover-art image streams."""
    p = Path(video)
    if is_audio_file(p) or not p.is_file():
        return "", 0, 0, 0
    r = subprocess.run(
        [FFMPEG, "-i", str(p)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    candidates: list[tuple[bool, str, int, int, int]] = []
    v_idx = 0
    for line in (r.stderr or "").splitlines():
        if "Stream #" not in line or "Video:" not in line:
            continue
        cm = re.search(r"Video:\s*([A-Za-z0-9_.-]+)", line)
        codec = cm.group(1).lower() if cm else ""
        rm = re.search(r"(?:^|[\s,])(\d{2,5})x(\d{2,5})(?:[\s,\[]|$)", line)
        width = int(rm.group(1)) if rm else 0
        height = int(rm.group(2)) if rm else 0
        is_pic = "(attached pic)" in line.lower() or codec in _IMAGE_CODECS
        candidates.append((is_pic, codec, width, height, v_idx))
        v_idx += 1
    if not candidates:
        return "", 0, 0, 0
    for is_pic, codec, width, height, idx in candidates:
        if not is_pic:
            return codec, width, height, idx
    _is_pic, codec, width, height, idx = candidates[0]
    return codec, width, height, idx


def probe_video_codec_and_height(video: Path) -> tuple[str, int]:
    """Return (codec_name, height_px) from FFmpeg stream header, or ('', 0) if unknown."""
    codec, _width, height, _v_idx = probe_video_stream_info(video)
    return codec, height


def probe_video_height(video: Path) -> int:
    """Return video stream height in pixels, or 0 if unavailable."""
    _codec, _width, height, _v_idx = probe_video_stream_info(video)
    return height


def needs_480p_transcode(path: str | Path) -> bool:
    """Return True when `path` is a video that benefits from 480p H.264 MP4 compression."""
    p = Path(path)
    if is_audio_file(p) or not p.is_file():
        return False
    has_video, _has_audio, parsed_ok = probe_streams(p)
    if parsed_ok and not has_video:
        return False
    codec, width, height, _v_idx = probe_video_stream_info(p)
    short_side = min(width, height) if (width > 0 and height > 0) else height
    return not (p.suffix.lower() == ".mp4" and 0 < short_side <= 480 and codec in ("h264", "avc1", ""))


def probe_duration(video: Path) -> float:
    r = subprocess.run(
        [FFMPEG, "-i", str(video)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    m = re.search(r"Duration: (\d+):(\d+):(\d+)\.(\d+)", r.stderr)
    if not m:
        return 0.0
    h, mnt, s, ms = (int(x) for x in m.groups())
    return h * 3600 + mnt * 60 + s + ms / 100


def dhash(img_path: str | Path, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) using Pillow + NumPy."""
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        arr = np.asarray(gray, dtype=np.uint8)
    bits = 0
    for val in (arr[:, :-1] > arr[:, 1:]).ravel():
        bits = (bits << 1) | int(val)
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two integer perceptual hashes."""
    return (a ^ b).bit_count()


def _extract_single_frame(video: Path, timestamp: float, out_path: Path) -> bool:
    try:
        subprocess.run(
            [
                FFMPEG, "-y", "-loglevel", "error",
                "-ss", f"{max(0.0, timestamp):.2f}",
                "-i", str(video),
                "-frames:v", "1", "-q:v", "3", str(out_path),
            ],
            check=True,
            capture_output=True,
        )
        return out_path.is_file() and out_path.stat().st_size > 0
    except subprocess.CalledProcessError:
        out_path.unlink(missing_ok=True)
        return False


def _dedup_and_trim(
    candidates: list[tuple[float, Path]],
    out_dir: Path,
    max_frames: int,
    dedup_threshold: int,
) -> list[tuple[float, Path]]:
    candidates.sort(key=lambda x: x[0])
    kept: list[tuple[float, Path]] = []
    prev_hash: int | None = None
    for t, path in candidates:
        if not path.is_file():
            continue
        try:
            h = dhash(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("计算关键帧 dHash 失败 %s: %s", path, exc)
            path.unlink(missing_ok=True)
            continue
        if prev_hash is not None and hamming_distance(prev_hash, h) <= dedup_threshold:
            path.unlink(missing_ok=True)
            continue
        kept.append((t, path))
        prev_hash = h

    if max_frames <= 0:
        for _, p in kept:
            p.unlink(missing_ok=True)
        return []

    if len(kept) > max_frames:
        if max_frames == 1:
            keep_idx = {0}
        else:
            last = len(kept) - 1
            keep_idx = {round(i * last / (max_frames - 1)) for i in range(max_frames)}
        trimmed: list[tuple[float, Path]] = []
        for idx, item in enumerate(kept):
            if idx in keep_idx:
                trimmed.append(item)
            else:
                item[1].unlink(missing_ok=True)
        kept = trimmed

    # Normalize final filenames to kf_001.jpg ... via temp rename to avoid collisions
    staged: list[tuple[float, Path]] = []
    for i, (t, p) in enumerate(kept):
        tmp_p = out_dir / f".kf_stage_{i + 1:03d}.jpg"
        if p != tmp_p:
            p.replace(tmp_p)
        staged.append((t, tmp_p))

    final_frames: list[tuple[float, Path]] = []
    for i, (t, tmp_p) in enumerate(staged):
        dest = out_dir / f"kf_{i + 1:03d}.jpg"
        tmp_p.replace(dest)
        final_frames.append((t, dest))
    return final_frames


def extract_keyframes(
    video: Path,
    out_dir: Path,
    max_frames: int = 36,
    dedup_threshold: int = 6,
) -> list[tuple[float, Path]]:
    """Segmented-quota scene keyframes across full duration with dHash deduplication."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("kf_*.jpg"):
        stale.unlink(missing_ok=True)
    for stale in out_dir.glob(".kf_*.jpg"):
        stale.unlink(missing_ok=True)

    if max_frames <= 0:
        return []

    duration = probe_duration(video)
    if duration <= 0:
        r = subprocess.run(
            [
                FFMPEG, "-y", "-i", str(video),
                "-vf", "select='gt(scene,0.15)',showinfo",
                "-vsync", "vfr", "-frames:v", str(max_frames), "-q:v", "3",
                str(out_dir / ".kf_cand_%04d.jpg"),
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        times = [float(x) for x in re.findall(r"pts_time:([\d.]+)", r.stderr)]
        cands = [
            (t, out_dir / f".kf_cand_{i + 1:04d}.jpg")
            for i, t in enumerate(times)
            if (out_dir / f".kf_cand_{i + 1:04d}.jpg").exists()
        ]
        return _dedup_and_trim(cands, out_dir, max_frames, dedup_threshold)

    buckets = max(1, min(max_frames, max(6, int(duration // 30) + 4)))
    bucket_dur = duration / buckets
    # Sample at 2fps for very long videos during scene pass to avoid decoding 100k+ frames
    vf_scene = "fps=2,select='gt(scene,0.15)',showinfo" if duration > 300 else "select='gt(scene,0.15)',showinfo"
    r = subprocess.run(
        [
            FFMPEG, "-y", "-i", str(video),
            "-vf", vf_scene, "-vsync", "vfr", "-f", "null", "-",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    scene_times = sorted(
        t for x in re.findall(r"pts_time:([\d.]+)", r.stderr)
        if 0.0 <= (t := float(x)) <= duration
    )

    bucket_hits: list[list[float]] = [[] for _ in range(buckets)]
    for t in scene_times:
        b = min(buckets - 1, max(0, int(t / bucket_dur)))
        bucket_hits[b].append(t)

    per_bucket_quota = max(1, math.ceil((max_frames * 1.5) / buckets))
    selected_times: list[float] = []
    for b in range(buckets):
        hits = bucket_hits[b]
        if hits:
            if len(hits) <= per_bucket_quota:
                selected_times.extend(hits)
            else:
                step_denom = max(1, per_bucket_quota - 1)
                picks = (
                    [hits[0]]
                    if per_bucket_quota == 1
                    else [hits[round(i * (len(hits) - 1) / step_denom)] for i in range(per_bucket_quota)]
                )
                selected_times.extend(dict.fromkeys(picks))
        else:
            midpoint = min((b + 0.5) * bucket_dur, max(0.0, duration - 0.3))
            selected_times.append(midpoint)

    # Deduplicate nearly identical timestamps before invoking ffmpeg
    dedup_times: list[float] = []
    for t in sorted(selected_times):
        if not dedup_times or abs(t - dedup_times[-1]) >= 0.4:
            dedup_times.append(t)

    candidates: list[tuple[float, Path]] = []
    for idx, t in enumerate(dedup_times):
        cand_path = out_dir / f".kf_cand_{idx + 1:04d}.jpg"
        if _extract_single_frame(video, t, cand_path):
            candidates.append((t, cand_path))

    if not candidates and duration > 0:
        fallback_p = out_dir / ".kf_cand_0001.jpg"
        if _extract_single_frame(video, 0.0, fallback_p):
            candidates.append((0.0, fallback_p))

    return _dedup_and_trim(candidates, out_dir, max_frames, dedup_threshold)


def extract_audio(video: Path, out_wav: Path) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            FFMPEG, "-y", "-loglevel", "error", "-i", str(video),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out_wav),
        ],
        check=True,
    )
    return out_wav


def transcode_480p(src: Path) -> Path:
    """Transcode video to 480p H.264/AAC MP4 atomically via temp file; avoids colliding targets."""
    src_path = Path(src).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"源文件不存在: {src_path}")
    _has_v, _has_a, parsed_ok = probe_streams(src_path)
    if parsed_ok and not needs_480p_transcode(src_path):
        return src_path

    _codec, width, height, v_idx = probe_video_stream_info(src_path)
    if width > 0 and height > 0:
        if min(width, height) <= 480:
            vf_scale = "scale=trunc(iw/2)*2:trunc(ih/2)*2"
        elif width >= height:
            vf_scale = "scale=-2:480"
        else:
            vf_scale = "scale=480:-2"
    else:
        vf_scale = (
            "scale='if(lte(min(iw,ih),480),trunc(iw/2)*2,if(gte(iw,ih),-2,480))':"
            "'if(lte(min(iw,ih),480),trunc(ih/2)*2,if(gte(iw,ih),480,-2))'"
        )

    dst = src_path.with_suffix(".mp4")
    if dst != src_path and dst.exists():
        dst = src_path.with_name(f"{src_path.stem}_480p_{uuid.uuid4().hex[:6]}.mp4")
        while dst.exists():
            dst = src_path.with_name(f"{src_path.stem}_480p_{uuid.uuid4().hex[:6]}.mp4")

    tmp = src_path.with_name(f"{src_path.stem}.{uuid.uuid4().hex[:6]}.480p.tmp.mp4")
    try:
        subprocess.run(
            [
                FFMPEG, "-y", "-loglevel", "error",
                "-i", str(src_path),
                "-map", f"0:v:{v_idx}",
                "-map", "0:a?",
                "-vf", vf_scale,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "96k",
                "-movflags", "+faststart",
                str(tmp),
            ],
            check=True,
            capture_output=True,
        )
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError(f"480p 转码输出为空: {tmp}")
        tmp.replace(dst)
        if src_path != dst:
            src_path.unlink(missing_ok=True)
        return dst
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
