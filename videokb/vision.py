"""Keyframe OCR + visual description: local RapidOCR pre-filtering + OpenAI-compatible VLM."""
from __future__ import annotations

import base64
import io
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from . import config, llm, ocr

logger = logging.getLogger("videokb.vision")

PROMPT = (
    "分析这张视频截帧。第一行输出画面中的全部文字（OCR，没有则输出：无文字）；"
    "第二行用不超过40字概括画面内容（如 PPT 页面/代码编辑器/真人出镜/动画等）。"
    "严格按两行输出，不要多余内容。"
)

_HIGH_INFO_OCR_LEN = 12
_KEYFRAME_VLM_STRIDE = 6
_OCR_DUP_OVERLAP = 0.7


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
        ocr_txt = lines[0] if lines and lines[0] != "无文字" else ""
        desc = lines[1] if len(lines) > 1 else (lines[0] if lines else "")
        return ocr_txt, desc
    except Exception as exc:  # noqa: BLE001
        logger.warning("关键帧 %s 视觉理解失败: %s", img_path, exc)
        return "", ""


def _ocr_overlap(a: str, b: str) -> float:
    """Jaccard similarity over normalized 2-grams (or chars if short) for OCR deduplication."""
    na = re.sub(r"\s+", "", (a or "").lower())
    nb = re.sub(r"\s+", "", (b or "").lower())
    if not na or not nb:
        return 0.0
    ga = {na[i:i + 2] for i in range(len(na) - 1)} if len(na) >= 2 else set(na)
    gb = {nb[i:i + 2] for i in range(len(nb) - 1)} if len(nb) >= 2 else set(nb)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def _merge_ocr(local_ocr: str, vlm_ocr: str) -> str:
    local_clean = (local_ocr or "").strip()
    vlm_clean = (vlm_ocr or "").strip()
    if not local_clean:
        return vlm_clean
    if not vlm_clean:
        return local_clean
    if vlm_clean in local_clean:
        return local_clean
    if local_clean in vlm_clean:
        return vlm_clean
    parts = [p.strip() for p in f"{local_clean}；{vlm_clean}".split("；") if p.strip()]
    return "；".join(dict.fromkeys(parts))


def _should_call_vlm_hybrid(
    idx: int,
    local_ocr: str,
    last_vlm_ocr: str,
    *,
    ocr_available: bool,
) -> bool:
    if idx == 0 or idx % _KEYFRAME_VLM_STRIDE == 0:
        return True
    if not ocr_available:
        # When RapidOCR is not installed, only periodic keyframes go to VLM
        return False
    return (
        len(local_ocr) >= _HIGH_INFO_OCR_LEN
        and _ocr_overlap(local_ocr, last_vlm_ocr) < _OCR_DUP_OVERLAP
    )


def analyze_frames(
    frames: list[tuple[float, Path]],
    mode: str | None = None,
    log=None,
    progress_cb=None,
) -> dict[float, tuple[str, str]]:
    """Analyze keyframes using `local_ocr`, `hybrid` (default), or `vlm_all`."""
    if not frames:
        return {}
    eff_mode = mode or config.load_settings().get("vision_mode", "hybrid")
    if eff_mode not in config.VALID_VISION_MODES:
        eff_mode = "hybrid"

    total = len(frames)
    vision_ok = llm.is_vision_configured()

    if eff_mode == "vlm_all":
        if not vision_ok:
            # Graceful fallback to local OCR if available
            return analyze_frames(frames, mode="local_ocr", log=log, progress_cb=progress_cb)
        out: dict[float, tuple[str, str]] = {}

        def _one_vlm(item: tuple[int, tuple[float, Path]]) -> tuple[float, tuple[str, str]]:
            i, (t, path) = item
            res = describe_frame(path)
            if log:
                log(f"  帧 {i + 1}/{total} @ {t:.0f}s: {res[1][:30]}")
            if progress_cb:
                pct = 65 + round(15 * (i + 1) / total)
                progress_cb("vision", f"VLM 识图 {i + 1}/{total}", pct)
            return t, res

        with ThreadPoolExecutor(max_workers=1) as ex:
            for t, res in ex.map(_one_vlm, enumerate(frames)):
                out[t] = res
        return out

    # local_ocr or hybrid: run fast local RapidOCR pre-pass first
    ocr_ready = ocr.is_available()
    local_results: list[tuple[float, Path, str]] = []
    for i, (t, path) in enumerate(frames):
        txt = ocr.extract_text(path) if ocr_ready else ""
        local_results.append((t, path, txt))
        if progress_cb:
            pct = 60 + round(8 * (i + 1) / total)
            progress_cb("ocr", f"本地 OCR {i + 1}/{total}", pct)

    if eff_mode == "local_ocr" or not vision_ok:
        if log:
            hits = sum(1 for _, _, txt in local_results if txt)
            log(f"  本地 OCR 完成：{total} 帧中 {hits} 帧含文字")
        return {t: (txt, "") for t, _p, txt in local_results}

    # hybrid mode with VLM configured: selectively call VLM on key & high-info frames
    out_hybrid: dict[float, tuple[str, str]] = {}
    last_vlm_ocr = ""
    vlm_called = 0
    for i, (t, path, local_txt) in enumerate(local_results):
        if _should_call_vlm_hybrid(i, local_txt, last_vlm_ocr, ocr_available=ocr_ready):
            vlm_ocr, vlm_desc = describe_frame(path)
            merged_ocr = _merge_ocr(local_txt, vlm_ocr)
            out_hybrid[t] = (merged_ocr, vlm_desc)
            last_vlm_ocr = local_txt or vlm_ocr
            vlm_called += 1
            if log:
                log(f"  帧 {i + 1}/{total} @ {t:.0f}s [VLM]: {(vlm_desc or merged_ocr)[:30]}")
        else:
            out_hybrid[t] = (local_txt, "")
        if progress_cb:
            pct = 68 + round(12 * (i + 1) / total)
            progress_cb("vision", f"混合识图 {i + 1}/{total} (VLM {vlm_called})", pct)
    if log:
        log(f"  混合识图完成：共 {total} 帧，本地 OCR 预筛后调用 VLM {vlm_called} 帧")
    return out_hybrid


def describe_frames(frames: list[tuple[float, Path]], log=None) -> dict[float, tuple[str, str]]:
    """Backward-compatible wrapper preserving full-frame VLM behavior when configured."""
    return analyze_frames(frames, mode="vlm_all", log=log)
