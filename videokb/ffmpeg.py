"""FFmpeg helpers backed by the imageio-ffmpeg bundled binary (no system install)."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".flv", ".m4v", ".ts"}


def probe_duration(video: Path) -> float:
    r = subprocess.run(
        [FFMPEG, "-i", str(video)], check=False, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    m = re.search(r"Duration: (\d+):(\d+):(\d+)\.(\d+)", r.stderr)
    if not m:
        return 0.0
    h, mnt, s, ms = (int(x) for x in m.groups())
    return h * 3600 + mnt * 60 + s + ms / 100


def extract_keyframes(video: Path, out_dir: Path, max_frames: int = 40) -> list[tuple[float, Path]]:
    """Scene-change keyframes with timestamps, topped up by uniform sampling."""
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [FFMPEG, "-y", "-i", str(video),
         "-vf", "select='gt(scene,0.15)',showinfo", "-vsync", "vfr",
         "-frames:v", str(max_frames), "-q:v", "3", str(out_dir / "kf_%03d.jpg")],
        check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    times = [float(x) for x in re.findall(r"pts_time:([\d.]+)", r.stderr)]
    frames = [(t, out_dir / f"kf_{i + 1:03d}.jpg")
              for i, t in enumerate(times) if (out_dir / f"kf_{i + 1:03d}.jpg").exists()]

    duration = probe_duration(video)
    if duration <= 0:
        return frames
    # 均匀采样补齐（口播类视频场景变化少，scene 检测经常不足）
    target = min(12, max_frames)
    if len(frames) < target:
        step = duration / target
        idx = len(frames)
        for i in range(target):
            t = min(i * step, duration - 0.5)
            if any(abs(t - ft) < 1.0 for ft, _ in frames):
                continue
            p = out_dir / f"kf_{idx + 1:03d}.jpg"
            try:
                subprocess.run(
                    [FFMPEG, "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video),
                     "-frames:v", "1", "-q:v", "3", str(p)],
                    check=True,
                )
            except subprocess.CalledProcessError:
                continue  # EOF 附近可能取不到帧，跳过
            frames.append((t, p))
            idx += 1
    frames.sort(key=lambda x: x[0])
    return frames[:max_frames]


def extract_audio(video: Path, out_wav: Path) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(video),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out_wav)],
        check=True,
    )
    return out_wav
