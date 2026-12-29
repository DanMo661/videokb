"""Keyframe OCR + visual description via OpenAI-compatible vision endpoint."""
from __future__ import annotations

import base64
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from . import llm

logger = logging.getLogger("videokb.vision")

PROMPT = (
    "分析这张视频截帧。第一行输出画面中的全部文字（OCR，没有则输出：无文字）；"
    "第二行用不超过40字概括画面内容（如 PPT 页面/代码编辑器/真人出镜/动画等）。"
    "严格按两行输出，不要多余内容。"
)


def _resize_b64(img_path: str | Path, max_side: int = 512) -> str:
    img = Image.open(img_path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def describe_frame(img_path: str | Path) -> tuple[str, str]:
    """Return (ocr_text, visual_desc) for one keyframe. Empty strings if unavailable."""
    if not llm.is_vision_configured():
        return "", ""
    try:
        content = llm.chat_vision(
            _resize_b64(img_path),
            PROMPT,
            temperature=0.1,
            max_tokens=300,
            timeout=60.0,
            max_retries=2,
        )
        lines = [ln.strip() for ln in content.strip().splitlines() if ln.strip()]
        ocr = lines[0] if lines and lines[0] != "无文字" else ""
        desc = lines[1] if len(lines) > 1 else (lines[0] if lines else "")
        return ocr, desc
    except Exception as exc:  # noqa: BLE001
        logger.warning("关键帧 %s 视觉理解失败: %s", img_path, exc)
        return "", ""


def describe_frames(frames: list[tuple[float, Path]], log=None) -> dict[float, tuple[str, str]]:
    """串行标注关键帧（拥堵限速由 llm.py 统一控制）。Zero-Key 模式直接返回空结果。"""
    if not frames:
        return {}
    if not llm.is_vision_configured():
        return {t: ("", "") for t, _ in frames}

    out: dict[float, tuple[str, str]] = {}
    total = len(frames)

    def one(item: tuple[int, tuple[float, Path]]) -> tuple[float, tuple[str, str]]:
        i, (t, path) = item
        res = describe_frame(path)
        if log:
            log(f"  帧 {i + 1}/{total} @ {t:.0f}s: {res[1][:30]}")
        return t, res

    with ThreadPoolExecutor(max_workers=1) as ex:
        for t, res in ex.map(one, enumerate(frames)):
            out[t] = res
    return out
