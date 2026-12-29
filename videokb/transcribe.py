"""Speech-to-text via faster-whisper (optional [whisper] extra). GPU with CPU fallback."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from . import config
from .ffmpeg import extract_audio

_MISSING_WHISPER_MSG = '未安装 faster-whisper，请先执行: pip install "videokb[whisper]"'


def _ensure_whisper_installed() -> None:
    if importlib.util.find_spec("faster_whisper") is None:
        raise RuntimeError(_MISSING_WHISPER_MSG)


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
    except Exception:  # noqa: BLE001
        return False


_model = None
_model_key: tuple[str, str] | None = None


def get_model(force_cpu: bool = False):
    global _model, _model_key
    model_name = config.load_settings()["whisper_model"]
    models_dir = config.get_path("MODELS_DIR")
    if _model is not None and _model_key is not None:
        cached_name, cached_dev = _model_key
        if cached_name == model_name and not (force_cpu and cached_dev != "cpu"):
            return _model, cached_dev

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(_MISSING_WHISPER_MSG) from exc

    models_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    last_err = None
    candidates = [("cpu", "int8")] if force_cpu else [("cuda", "int8_float16"), ("cpu", "int8")]
    for device, ctype in candidates:
        try:
            if device == "cuda":
                _preload_cuda_dlls()
            _model = WhisperModel(
                model_name,
                device=device,
                compute_type=ctype,
                download_root=str(models_dir),
            )
            _model_key = (model_name, device)
            return _model, device
        except Exception as e:  # noqa: BLE001 - fall through to CPU
            last_err = e
    raise RuntimeError(f"whisper 模型加载失败（cuda+cpu 均尝试）: {last_err}")


def transcribe(video: Path) -> list[dict]:
    """Return [{start, end, text}] speech segments with timestamps."""
    _ensure_whisper_installed()
    wav = extract_audio(video, video.parent / f".{video.stem}_audio.wav")
    try:
        model, device = get_model()
        try:
            segments, _info = _run(model, device, wav)
        except RuntimeError:
            model, device = get_model(force_cpu=True)
            segments, _info = _run(model, device, wav)
        out = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
        return [s for s in out if s["text"]]
    finally:
        wav.unlink(missing_ok=True)


def _run(model, device: str, wav: Path):
    return model.transcribe(
        str(wav),
        vad_filter=True,
        language=None,
        beam_size=5 if device == "cuda" else 1,
    )
