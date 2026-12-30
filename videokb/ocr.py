"""Local keyframe OCR via optional rapidocr-onnxruntime (reuses onnxruntime, zero PyTorch)."""
from __future__ import annotations

import importlib.util
import logging
import re
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger("videokb.ocr")

_ocr_engine: Any = None
_ocr_lock = threading.Lock()
_SPACE_RE = re.compile(r"\s+")


def is_available() -> bool:
    """Return True if rapidocr_onnxruntime is importable (or mocked into sys.modules)."""
    if "rapidocr_onnxruntime" in sys.modules:
        return sys.modules["rapidocr_onnxruntime"] is not None
    if _ocr_engine is not None:
        return True
    try:
        return importlib.util.find_spec("rapidocr_onnxruntime") is not None
    except (ImportError, ValueError):
        return False


def _get_engine() -> Any | None:
    global _ocr_engine
    if not is_available():
        return None
    if _ocr_engine is not None:
        return _ocr_engine
    with _ocr_lock:
        if _ocr_engine is not None:
            return _ocr_engine
        try:
            from rapidocr_onnxruntime import RapidOCR

            _ocr_engine = RapidOCR()
            return _ocr_engine
        except Exception as exc:  # noqa: BLE001
            logger.warning("RapidOCR 初始化失败，已降级跳过本地 OCR: %s", exc)
            return None


def _clean_ocr_lines(raw_result: Any, min_confidence: float) -> str:
    if not raw_result or not isinstance(raw_result, list):
        return ""
    lines: list[str] = []
    for item in raw_result:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        text = str(item[1] or "")
        try:
            score = float(item[2])
        except (TypeError, ValueError):
            score = 0.0
        if score < min_confidence:
            continue
        cleaned = _SPACE_RE.sub(" ", text).strip()
        if cleaned:
            lines.append(cleaned)
    return "；".join(dict.fromkeys(lines))


def extract_text(img_path: str | Path, min_confidence: float = 0.5) -> str:
    """Extract readable text from an image using local RapidOCR, returning '' if unavailable."""
    engine = _get_engine()
    if engine is None:
        return ""
    try:
        # Load via Pillow as BGR numpy array to avoid OpenCV Unicode path issues on Windows.
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        result, _elapse = engine(bgr)
        return _clean_ocr_lines(result, min_confidence=min_confidence)
    except Exception as exc:  # noqa: BLE001
        logger.warning("本地 OCR 识别失败 %s: %s", img_path, exc)
        return ""
