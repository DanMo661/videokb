"""Speech-to-text via faster-whisper. GPU (CTranslate2) with CPU fallback."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from .config import MODELS_DIR, WHISPER_MODEL
from .ffmpeg import extract_audio


def _preload_cuda_dlls() -> bool:
    """Make nvidia pip-wheel DLLs visible to CTranslate2 on Windows (venv-safe)."""
    try:
        sp = Path(sys.prefix) / "Lib" / "site-packages"
        found = False
        for name in ("cublas", "cudnn"):
            p = sp / "nvidia" / name / "bin"
            if p.is_dir():
                os.add_dll_directory(str(p))
                found = True
        return found
    except Exception:
        return False


_model = None
_device = None


def get_model(force_cpu: bool = False):
    global _model, _device
    if _model is not None and not (force_cpu and _device != "cpu"):
        return _model, _device
    from faster_whisper import WhisperModel
    last_err = None
    candidates = [("cpu", "int8")] if force_cpu else \
        [("cuda", "int8_float16"), ("cpu", "int8")]
    for device, ctype in candidates:
        try:
            if device == "cuda":
                _preload_cuda_dlls()
            _model = WhisperModel(WHISPER_MODEL, device=device, compute_type=ctype,
                                  download_root=str(MODELS_DIR))
            _device = device
            return _model, _device
        except Exception as e:  # noqa: BLE001 - fall through to CPU
            last_err = e
    raise RuntimeError(f"whisper 模型加载失败（cuda+cpu 均尝试）: {last_err}")


def transcribe(video: Path) -> list[dict]:
    """Return [{start, end, text}] speech segments with timestamps."""
    wav = extract_audio(video, video.parent / f".{video.stem}_audio.wav")
    try:
        model, device = get_model()
        try:
            segments, _info = _run(model, device, wav)
        except RuntimeError:
            # GPU 运行时缺 DLL 等问题 → CPU 重跑一次
            model, device = get_model(force_cpu=True)
            segments, _info = _run(model, device, wav)
        out = [{"start": s.start, "end": s.end, "text": s.text.strip()}
               for s in segments]
        return [s for s in out if s["text"]]
    finally:
        wav.unlink(missing_ok=True)


def _run(model, device: str, wav: Path):
    return model.transcribe(str(wav), vad_filter=True, language=None,
                            beam_size=5 if device == "cuda" else 1)
