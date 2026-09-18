"""知识卡片层：把视频浓缩成带时间锚的要点卡片，作为检索的主对象。

两层检索的"上层的产物（notes）由本模块生成：
- 输入：标题 + 全量带时间戳转写 + 画面文字摘要
- 输出：3-8 条 {t_s 锚点, point 一句话要点, detail 展开}
- 模型：glm-4-flash（免费档）
- 时间锚校验：LLM 给的 t 会越界（实测锚到视频结尾之外），越界锚吸附到
  关键词最匹配的转写句起点，匹配不上就整卡丢弃——宁可少一张不可假引用
"""
from __future__ import annotations

import json
import re

from .vision import get_client

from .config import TEXT_MODEL

PROMPT = (
    "你是知识浓缩器。下面是一个视频的标题、带时间戳的转写和画面文字。"
    "提炼 3-8 条知识要点卡片，要求：\n"
    "1. 覆盖视频的核心知识内容，跳过开场白/求关注/预告性废话；\n"
    "2. 每条 JSON：t=要点讨论时刻的秒数(整数)，point=一句话要点，"
    "detail=2-3句展开（保留关键数字、步骤、结论，不要空话）；\n"
    "3. 只输出 JSON 数组，不要其他文字。\n\n"
    "标题：{title}\n\n转写与画面：\n{transcript}"
)


def _fmt_t(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


def _build_transcript(segs: list[dict], kfs: list[dict], cap: int = 24000) -> str:
    """带时间戳的转写为主线，画面文字作为行内标注。"""
    ocr_at = {}
    for k in kfs:
        text = " ｜ ".join(x for x in (k.get("ocr_text"), k.get("visual_desc")) if x)
        if text:
            ocr_at[round(k["t_s"])] = text
    lines = []
    for s in segs:
        line = f"[{_fmt_t(s['start'])}] {s['text']}"
        note = ocr_at.get(round(s["start"]))
        if note:
            line += f"（画面：{note}）"
        lines.append(line)
    out = "\n".join(lines)
    if len(out) > cap:  # 超长视频保留首尾，中段截断（免费档上下文内消化不了 42 分钟全稿时才触发）
        out = out[: cap // 2] + "\n……（中段截断）……\n" + out[-cap // 2:]
    return out


def _parse_cards(raw: str) -> list[dict]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    cards = json.loads(raw)
    mark_re = re.compile(r"\[\d+(?:\.\d+)?-\d+(?:\.\d+)?秒\]\s*")
    tag_re = re.compile(r"^(?:语音|画面文字|画面)[:：]\s*")
    out = []
    for c in cards if isinstance(cards, list) else []:
        try:
            point = tag_re.sub("", mark_re.sub("", str(c.get("point", "")))).strip()
            detail = tag_re.sub("", mark_re.sub("", str(c.get("detail", "")))).strip()
            out.append({"t_s": float(c.get("t", 0)), "point": point, "detail": detail})
        except Exception:  # noqa: BLE001
            continue
    return [c for c in out if c["point"]]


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
    """生成并入库一张作品的知识卡片，返回卡片数。"""
    client = get_client()
    if not segs or client is None:
        return 0
    prompt = PROMPT.format(title=title or "（无标题）", transcript=_build_transcript(segs, kfs))
    cards: list[dict] = []
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=TEXT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2, max_tokens=2000, timeout=180,
            )
            cards = _parse_cards(resp.choices[0].message.content or "")
            if cards:
                break
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                log(f"卡片生成失败: {str(e)[:120]}")
            import time
            time.sleep(5 * (attempt + 1))
    if not cards:
        return 0
    dur_row = conn.execute("SELECT duration_s FROM works WHERE id=?", (work_id,)).fetchone()
    cards = _validate_anchors(cards, segs, float(dur_row[0] or 0) if dur_row else 0)
    if not cards:
        return 0
    texts = [f"{c['point']}。{c['detail']}" for c in cards]
    from . import embedder
    vecs = embedder.embed(texts)
    conn.execute("DELETE FROM notes WHERE work_id=?", (work_id,))
    for i, (c, v) in enumerate(zip(cards, vecs)):
        conn.execute(
            "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?,?,?,?,?,?)",
            (work_id, i, c["t_s"], c["point"], c["detail"], embedder.to_blob(v)))
    conn.commit()
    return len(cards)
