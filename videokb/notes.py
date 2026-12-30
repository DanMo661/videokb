"""知识卡片层：把视频浓缩成带时间锚的要点卡片，作为检索的主对象。

两层检索的上层产物（notes）由本模块生成：
- 输入：标题 + 全量带时间戳转写 + 画面文字摘要
- 输出：3-8 条 {t_s 锚点, point 一句话要点, detail 展开}
- 时间锚校验：LLM 给的 t 会越界，越界锚吸附到关键词最匹配的转写句起点，
  匹配不上就整卡丢弃——宁可少一张不可假引用。
"""
from __future__ import annotations

import json
import re
import time

from . import embedder, llm
from .db import sync_fts_for_work

PROMPT = (
    "你是知识浓缩器。下面是一个视频的标题、带时间戳的转写和画面文字。"
    "提炼 3-8 条知识要点卡片，要求：\n"
    "1. 覆盖视频的核心知识内容，跳过开场白/求关注/预告性废话；\n"
    "2. 每条 JSON：t=要点讨论时刻的秒数(整数)，point=一句话要点，"
    "detail=2-3句展开（保留关键数字、步骤、结论，不要空话）；\n"
    "3. 只输出 JSON 数组，不要其他文字。\n\n"
    "标题：{title}\n\n转写与画面：\n{transcript}"
)

MAX_GAP_SNAP_S = 15.0


def _fmt_t(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


def _match_segment_index(t_s: float, segs: list[dict]) -> int | None:
    """Find containing segment [start, end], or nearest segment within MAX_GAP_SNAP_S."""
    if not segs:
        return None
    for idx, seg in enumerate(segs):
        if seg["start"] <= t_s <= seg["end"]:
            return idx

    best_idx: int | None = None
    best_dist = MAX_GAP_SNAP_S + 1.0
    for idx, seg in enumerate(segs):
        if t_s < seg["start"]:
            dist = seg["start"] - t_s
        else:
            dist = t_s - seg["end"]
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx if best_dist <= MAX_GAP_SNAP_S else None


def _build_transcript(segs: list[dict], kfs: list[dict], cap: int = 24000) -> str:
    """带时间戳的转写为主线，关键帧按区间归属（间隙 <=15s 最近吸附）附着到对应转写段。"""
    seg_notes: dict[int, list[str]] = {}
    for k in kfs:
        text = " ｜ ".join(
            part.strip()
            for part in (k.get("ocr_text"), k.get("visual_desc"))
            if part and str(part).strip()
        )
        if not text:
            continue
        idx = _match_segment_index(float(k["t_s"]), segs)
        if idx is None:
            continue
        seg_notes.setdefault(idx, []).append(text)

    lines = []
    for idx, s in enumerate(segs):
        line = f"[{_fmt_t(s['start'])}] {s['text']}"
        notes_list = seg_notes.get(idx)
        if notes_list:
            deduped = "；".join(dict.fromkeys(notes_list))
            line += f"（画面：{deduped}）"
        lines.append(line)

    out = "\n".join(lines)
    if len(out) > cap:  # 超长视频保留首尾，中段截断
        out = out[: cap // 2] + "\n……（中段截断）……\n" + out[-cap // 2:]
    return out


def _parse_cards(raw: str) -> list[dict]:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        if len(parts) >= 2:
            raw = parts[1].removeprefix("json")
    start = raw.find("[")
    end = raw.rfind("]")
    if start >= 0 and end > start:
        raw = raw[start:end + 1]
    cards = json.loads(raw)
    mark_re = re.compile(r"\[\d+(?:\.\d+)?-\d+(?:\.\d+)?秒\]\s*")
    tag_re = re.compile(r"^(?:语音|画面文字|画面)[:：]\s*")
    out = []
    for c in cards if isinstance(cards, list) else []:
        if not isinstance(c, dict):
            continue
        point = tag_re.sub("", mark_re.sub("", str(c.get("point", "")))).strip()
        detail = tag_re.sub("", mark_re.sub("", str(c.get("detail", "")))).strip()
        try:
            t_val = float(c.get("t", 0))
        except (TypeError, ValueError):
            t_val = 0.0
        if point:
            out.append({"t_s": t_val, "point": point, "detail": detail})
    return out


def _validate_anchors(cards: list[dict], segs: list[dict], duration: float) -> list[dict]:
    """越界锚吸附到关键词最匹配的转写句起点；吸附失败（重合度<0.15）丢卡。"""

    def snap(text: str):
        grams: set[str] = set()
        for tok in re.findall(r"[\u4e00-\u9fff\w]{2,}", text):
            grams.update(tok[i:i + 2] for i in range(len(tok) - 1))
        if not grams:
            return None
        best_t, best_ov = None, 0.0
        for s in segs:
            ov = sum(1 for g in grams if g in s["text"]) / len(grams)
            if ov > best_ov:
                best_t, best_ov = s["start"], ov
        return best_t if best_ov >= 0.15 else None

    out = []
    for c in cards:
        t = c["t_s"]
        if duration > 0 and not (0 <= t <= duration):
            t = snap(c["point"] + "。" + c["detail"])
            if t is None:
                continue
        c["t_s"] = max(0.0, float(t))
        out.append(c)
    return out


def has_notes(conn, work_id: int) -> bool:
    return bool(conn.execute(
        "SELECT 1 FROM notes WHERE work_id=?", (work_id,)).fetchone())


def generate(conn, work_id: int, title: str, segs: list[dict], kfs: list[dict],
             log=print) -> int:
    """生成并入库一张作品的知识卡片，返回卡片数。未配置文本 LLM 时返回 0。"""
    if not segs or not llm.is_text_configured():
        return 0
    prompt = PROMPT.format(title=title or "（无标题）", transcript=_build_transcript(segs, kfs))
    cards: list[dict] = []
    for attempt in range(3):
        try:
            raw = llm.chat_text(
                [{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=2000,
                timeout=180.0,
                max_retries=2,
            )
            cards = _parse_cards(raw or "")
            if cards:
                break
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                log(f"卡片生成失败: {str(e)[:120]}")
            else:
                time.sleep(2 * (attempt + 1))
    if not cards:
        return 0
    dur_row = conn.execute("SELECT duration_s FROM works WHERE id=?", (work_id,)).fetchone()
    cards = _validate_anchors(cards, segs, float(dur_row[0] or 0) if dur_row else 0)
    if not cards:
        return 0
    texts = [f"{c['point']}。{c['detail']}" for c in cards]
    vecs = embedder.embed(texts)
    conn.execute("DELETE FROM notes WHERE work_id=?", (work_id,))
    for i, (c, v) in enumerate(zip(cards, vecs)):
        conn.execute(
            "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?,?,?,?,?,?)",
            (work_id, i, c["t_s"], c["point"], c["detail"], embedder.to_blob(v)))
    sync_fts_for_work(conn, work_id, commit=False)
    conn.commit()
    return len(cards)
