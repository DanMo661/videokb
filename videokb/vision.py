"""Keyframe OCR + visual description via Zhipu GLM-4.6V-Flash (OpenAI-compatible API)."""
from __future__ import annotations

import base64
import io
import json
import threading
import time

from PIL import Image
from openai import OpenAI

from .config import VISION_MODEL, zhipu_api_key

PROMPT = (
    "分析这张视频截帧。第一行输出画面中的全部文字（OCR，没有则输出：无文字）；"
    "第二行用不超过40字概括画面内容（如 PPT 页面/代码编辑器/真人出镜/动画等）。"
    "严格按两行输出，不要多余内容。"
)

_client: OpenAI | None = None

# 全局令牌间隔限速：免费档被打到 429 风暴时反而更慢且留空帧（202 帧的教训），
# 平滑限速 + AIMD 自适应比事后长退避成功率高
_rate_lock = threading.Lock()
_next_start = 0.0
_interval = 2.5  # 秒，请求起始间隔下限


def _throttle() -> None:
    global _next_start
    with _rate_lock:
        now = time.monotonic()
        wait = max(0.0, _next_start - now)
        _next_start = max(now, _next_start) + _interval
    if wait > 0:
        time.sleep(wait)


def _rate_penalty() -> None:
    global _interval
    with _rate_lock:
        _interval = min(_interval * 1.6, 12.0)


def _rate_relax() -> None:
    global _interval
    with _rate_lock:
        _interval = max(2.5, _interval * 0.7)


def get_client() -> OpenAI | None:
    global _client
    key = zhipu_api_key()
    if not key:
        return None
    if _client is None:
        _client = OpenAI(api_key=key, base_url="https://open.bigmodel.cn/api/paas/v4")
    return _client


def _resize_b64(img_path, max_side: int = 512) -> str:
    img = Image.open(img_path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def describe_frame(img_path) -> tuple[str, str]:
    """Return (ocr_text, visual_desc) for one keyframe. Empty strings if unavailable."""
    client = get_client()
    if client is None:
        return "", ""
    for attempt in range(4):
        _throttle()
        try:
            resp = client.chat.completions.create(
                model=VISION_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _resize_b64(img_path)}},
                        {"type": "text", "text": PROMPT},
                    ],
                }],
                temperature=0.1, max_tokens=300, timeout=60,
            )
            _rate_relax()
            lines = resp.choices[0].message.content.strip().splitlines()
            lines = [ln.strip() for ln in lines if ln.strip()]
            ocr = lines[0] if lines and lines[0] != "无文字" else ""
            desc = lines[1] if len(lines) > 1 else (lines[0] if lines else "")
            return ocr, desc
        except Exception:
            _rate_penalty()
            if attempt == 3:
                return "", ""
            time.sleep(5 * (attempt + 1) ** 2)  # 5s / 20s / 45s 兜底退避
    return "", ""


def describe_frames(frames: list[tuple[float, "Path"]], log=None) -> dict[float, tuple[str, str]]:
    """串行标注关键帧（免费档拥堵时并发只会加重 429，限速器统一放行）。"""
    from concurrent.futures import ThreadPoolExecutor
    out: dict[float, tuple[str, str]] = {}
    total = len(frames)

    def one(item):
        i, (t, path) = item
        res = describe_frame(path)
        if log:
            log(f"  帧 {i + 1}/{total} @ {t:.0f}s: {res[1][:30]}")
        return t, res

    with ThreadPoolExecutor(max_workers=1) as ex:
        for t, res in ex.map(one, enumerate(frames)):
            out[t] = res
    return out
