"""Evidence-enriched chunking（证据增强分块）. 因子化策略是论文的消融变量。

审稿人代理 P0-1 教训：原 "aligned" 与 asr_only 边界仅差 0.8%，"时间对齐"名不副实。
定稿：方法改名「证据增强分块」，切分统一用语音感知窗口，消融测的是**拼入哪些证据**：
  asr          纯语音（最小基线）
  asr+ocr      +画面文字
  asr+visual   +画面描述
  asr+ts       +时间戳头
  full         asr+ocr+visual+ts（默认，原 aligned）
  uniform      均匀切分对照（切分方式的基线，不是证据因子）
旧策略名 aligned/asr_only 保留兼容映射。
"""
from __future__ import annotations

import re

WINDOW_S = 30.0
GAP_S = 3.0  # ASR gap longer than this ends a chunk

FACTOR_RE = re.compile(r"\b(asr|ocr|visual|ts)\b")
STRATEGIES = ("full", "asr", "asr+ocr", "asr+visual", "asr+ts", "uniform")


def _parse_factors(strategy: str) -> tuple[set[str], bool]:
    """返回 (证据因子集合, 是否均匀切分)。旧名兼容：aligned→full, asr_only→asr。"""
    s = {"aligned": "full", "asr_only": "asr"}.get(strategy, strategy)
    if s == "uniform":
        return set(), True
    if s == "full":
        return {"asr", "ocr", "visual", "ts"}, False
    return set(FACTOR_RE.findall(s)), False


def _asr_windows(segments: list[dict]) -> list[tuple[float, float]]:
    """Speech-aware windows: split at long pauses, cap at WINDOW_S."""
    windows: list[tuple[float, float]] = []
    cur_start = None
    cur_end = None
    for seg in segments:
        if cur_start is None:
            cur_start, cur_end = seg["start"], seg["end"]
            continue
        if seg["start"] - cur_end >= GAP_S or seg["end"] - cur_start > WINDOW_S:
            windows.append((cur_start, cur_end))
            cur_start = seg["start"]
        cur_end = seg["end"]
    if cur_start is not None:
        windows.append((cur_start, cur_end))
    return windows


def _uniform_windows(duration: float, width: float = WINDOW_S) -> list[tuple[float, float]]:
    out = []
    t = 0.0
    while t < duration:
        out.append((t, min(t + width, duration)))
        t += width
    return out


def _in(t: float, w: tuple[float, float]) -> bool:
    return w[0] - 0.01 <= t <= w[1] + 0.01


def build_chunks(
    segments: list[dict],
    keyframes: list[dict],  # [{t_s, ocr_text, visual_desc}]
    duration: float,
    strategy: str = "full",
) -> list[dict]:
    """Return [{start_s, end_s, asr_text, ocr_text, visual_text, text}]."""
    factors, is_uniform = _parse_factors(strategy)
    if is_uniform:
        windows = _uniform_windows(duration or 0)
    else:
        windows = _asr_windows(segments)
        if not windows and keyframes:
            # 无语音视频（音乐/纯画面）：用关键帧覆盖范围兜底
            span = duration or max(k["t_s"] for k in keyframes)
            windows = [(0.0, span)]
        elif keyframes and ("ocr" in factors or "visual" in factors):
            # 证据画面在首尾窗口之外时扩展窗口覆盖（边界吸附，只动首尾）
            first_kf, last_kf = keyframes[0]["t_s"], keyframes[-1]["t_s"]
            if windows and first_kf < windows[0][0]:
                windows[0] = (0.0, windows[0][1])
            if windows and last_kf > windows[-1][1]:
                windows[-1] = (windows[-1][0], duration)

    chunks = []
    for w in windows:
        asr = " ".join(s["text"] for s in segments if _in(s["start"], w))
        kfs = [k for k in keyframes if _in(k["t_s"], w)]
        ocr = "；".join(dict.fromkeys(
            ln for k in kfs for ln in (k.get("ocr_text") or "").split("；") if ln
        )) if "ocr" in factors else ""
        visual = "；".join(dict.fromkeys(
            k.get("visual_desc") for k in kfs if k.get("visual_desc")
        )) if "visual" in factors else ""
        if "asr" not in factors and not is_uniform:
            asr = ""  # asr 因子也可拆（极端消融用，正常配置都含 asr）
        if not (asr or ocr or visual):
            continue
        parts = []
        if asr:
            parts.append(f"语音：{asr}")
        if ocr:
            parts.append(f"画面文字：{ocr}")
        if visual:
            parts.append(f"画面：{visual}")
        body = " ｜ ".join(parts)
        head = f"[{w[0]:.0f}-{w[1]:.0f}秒] " if "ts" in factors else ""
        chunks.append({
            "start_s": round(w[0], 2), "end_s": round(w[1], 2),
            "asr_text": asr, "ocr_text": ocr, "visual_text": visual,
            "text": head + body,
        })
    return chunks
