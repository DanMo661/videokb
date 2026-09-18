"""Hybrid retrieval (vector cosine + Chinese lexical) and grounded QA."""
from __future__ import annotations

import json
import re
import sqlite3

import numpy as np

from . import embedder
from .config import TEXT_MODEL
from .db import connect
from .vision import get_client


def _grams(text: str) -> set[str]:
    """中文 2/3-gram 集合（词法匹配与标题回声共用）。"""
    grams: set[str] = set()
    for seq in re.findall(r"[\u4e00-\u9fff]+", text):
        for width in (2, 3):
            grams.update(seq[i:i + width] for i in range(len(seq) - width + 1))
    return grams


def _lexical_score(question: str, text: str) -> float:
    """Chinese 2/3-gram overlap scoring (TokBrain-style, works without tokenizers)."""
    q = re.sub(r"\s+", "", question.lower())
    t = re.sub(r"\s+", "", text.lower())
    if not q or not t:
        return 0.0
    terms: set[str] = set()
    for token in re.findall(r"[\w\u4e00-\u9fff]{2,}", q):
        terms.add(token)
        terms |= _grams(token)
    hits = sum(1.0 for term in terms if term in t)
    score = hits / max(1, len(terms))
    if len(q) >= 2 and q in t:
        score += 1.5
    return score


_OUTRO_RE = re.compile(r"三连|点赞|关注|收藏|下期|我们下期|下次见|拜拜|就到这里")


def search(question: str, top_k: int = 8, use_vector=True, use_lexical=True,
           conn: sqlite3.Connection | None = None, echo_prior=True,
           per_work_cap: int = 0) -> list[dict]:
    conn = conn or connect()
    rows = conn.execute(
        """SELECT c.*, w.title, w.source_ref, w.duration_s
           FROM chunks c JOIN works w ON w.id = c.work_id
           WHERE w.status IN ('chunked','done') AND c.text != ''"""
    ).fetchall()
    if not rows:
        return []

    # 回声降权：开场白/复述标题的段与问题"长得像"却不回答问题，压排名
    intro_cut: dict[int, float] = {}
    title_grams: dict[int, set[str]] = {}

    def penalty(r) -> float:
        if not echo_prior:
            return 1.0
        dur = r["duration_s"] or 0
        cut = intro_cut.setdefault(r["work_id"], max(30.0, min(90.0, 0.1 * dur)))
        p = 1.0
        if r["start_s"] <= cut:
            p *= 0.85  # 开场段
        if dur > 0 and r["end_s"] >= dur - min(30.0, 0.1 * dur):
            p *= 0.85  # 结尾段（求三连/下期预告，黑盒 QA：只降开头不够）
        tg = title_grams.setdefault(r["work_id"], _grams(r["title"] or ""))
        if tg and r["text"]:
            covered = sum(1 for g in tg if g in r["text"]) / len(tg)
            if covered >= 0.7:
                p *= 0.85  # 正文大量复读标题 = 回声段
        text = r["text"] or ""
        if "三连" in text or len(_OUTRO_RE.findall(text)) >= 2:
            p *= 0.7  # 求关注套话集中的段
        return p

    qvec = embedder.embed([question], is_query=True)[0] if use_vector else None
    scored = []
    for r in rows:
        cvec = embedder.from_blob(r["embedding"])
        cos = float(np.dot(qvec, cvec)) if qvec is not None and cvec is not None else -1.0
        lex = _lexical_score(question, f"{r['title']}\n{r['text']}") if use_lexical else 0.0
        if use_vector and use_lexical and cvec is not None:
            score = cos + min(2.0, lex) * 0.6
        elif use_vector:
            score = cos
        else:
            score = lex
        score *= penalty(r)
        if score <= 0:
            continue
        scored.append((score, r))
    scored.sort(key=lambda x: x[0], reverse=True)

    results: list[dict] = []
    per_work: dict[int, int] = {}
    for score, r in scored:
        wid = r["work_id"]
        if per_work_cap and per_work.get(wid, 0) >= per_work_cap:
            continue  # 同一视频的片段名额用完，让位给其他视频（问答上下文多样性）
        per_work[wid] = per_work.get(wid, 0) + 1
        results.append({
            "score": round(score, 4), "work_id": wid, "title": r["title"],
            "start_s": r["start_s"], "end_s": r["end_s"], "text": r["text"],
            "source_ref": r["source_ref"],
        })
        if len(results) >= top_k:
            break
    return results


def _fmt_t(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


def search_notes(question: str, top_k: int = 4,
                 conn: sqlite3.Connection | None = None) -> list[dict]:
    """知识卡片层检索（浓缩要点，两层架构的上层）。"""
    conn = conn or connect()
    rows = conn.execute(
        """SELECT n.work_id, n.t_s, n.point, n.detail, n.embedding, w.title
           FROM notes n JOIN works w ON w.id = n.work_id
           WHERE w.status = 'done'""").fetchall()
    if not rows:
        return []
    qvec = embedder.embed([question], is_query=True)[0]
    scored = []
    for r in rows:
        cvec = embedder.from_blob(r["embedding"])
        if cvec is None:
            continue
        cos = float(np.dot(qvec, cvec))
        if cos <= 0:
            continue
        scored.append((cos, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"work_id": r["work_id"], "title": r["title"], "t_s": r["t_s"],
             "point": r["point"], "detail": r["detail"], "score": round(s, 4)}
            for s, r in scored[:top_k]]


_PLACEHOLDER_RE = re.compile(
    r"\[(?:该[^】\n]{0,12}?标题|视频标题|视频名|真实标题[^\]\n]{0,20}?时间[:：]?[^\]\n]{0,8}?|标题)[^\]\n]{0,24}?\]")
_TRANSCRIPT_MARK_RE = re.compile(r"\[\d+(?:\.\d+)?-\d+(?:\.\d+)?秒\]\s*(?:语音[:：]?|画面文字[:：]?|画面[:：]?)?")


def _fix_placeholders(answer: str) -> str:
    """LLM 照抄提示词占位符/骨架的兜底清洗（两轮 QA 实测泄漏形态各不同）。"""
    answer = _PLACEHOLDER_RE.sub("", answer)
    # 材料前缀被抄进引用：[卡片｜标题 mm:ss] → [标题 mm:ss]
    answer = re.sub(r"\[(?:卡片|片段)[｜|]\s*", "[", answer)
    return answer


def _is_substantive(q: str) -> bool:
    """有实质内容：含中文或字母（纯标点/空格/零宽视为无效，防 LLM 自造问题）。"""
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z]", q))


def ask(question: str, top_k: int = 6, use_vector=True, use_lexical=True) -> dict:
    """两层问答：知识卡片优先作答，片段负责细节核对与时间戳引用。"""
    q = (question or "").strip()
    if len(q) < 2 or not _is_substantive(q):
        return {"answer": "问题太空了，换个具体一点的问法试试。", "cards": [], "hits": []}
    question = q
    conn = connect()
    # per_work_cap=3：回答上下文里单个视频最多 3 段，避免长视频刷屏挤掉别处证据
    hits = search(question, top_k=top_k, use_vector=use_vector,
                  use_lexical=use_lexical, conn=conn, per_work_cap=3)
    cards = search_notes(question, top_k=4, conn=conn)
    # 低分统一拒答：库外问题不该拿不相干内容硬凑（nitpick 一轮：问飞机原理拼拓扑学）。
    # 实测分数簇：应拒 0.47-0.58 / 应答 0.7+，拒答线 0.58，0.58-0.65 之间给弱相关警示
    top_hit = hits[0]["score"] if hits else 0.0
    top_card = cards[0]["score"] if cards else 0.0
    if top_hit < 0.58 and top_card < 0.45:
        conn.execute(
            "INSERT INTO queries (question, answer, hit_work_ids) VALUES (?,?,?)",
            (question, "库里没有能回答这个问题的内容（检索相关性过低）。", "[]"))
        conn.commit()
        return {"answer": "库里没有能回答这个问题的内容——现有馆藏都是 AI/编程/科普口播视频，"
                          "这个问题超出覆盖范围。可以换个问法，或把相关视频收录进来。",
                "cards": [], "hits": []}
    weak_hit = 0.58 <= top_hit < 0.65
    answer = ""
    client = get_client()
    if client and (hits or cards):
        card_ctx = "\n".join(
            f"【卡片｜{c['title']} {_fmt_t(c['t_s'] or 0)}】{c['point']}——{c['detail']}"
            for c in cards)
        chunk_ctx = "\n\n".join(
            f"【片段｜{h['title']} {_fmt_t(h['start_s'])}】{h['text']}" for h in hits)
        prompt = (
            "根据视频知识库回答问题。知识卡片是浓缩结论，优先采用；"
            "原文片段用于核对细节。要求：\n"
            "1. 只用给定材料，不编造；\n"
            "2. 关键结论后标注出处，写成 [标题 mm:ss]——标题和时间**原样复制材料【】里的**，"
            "其中时间必须取【片段｜…】头部的那个 mm:ss（卡片时间只是近似，禁止单独引用卡片时间）；"
            "禁止自创标题、禁止输出『真实标题』『时间：』这类说明词；\n"
            "3. 每个要点都要有出处引用，不要整段无引用；4. 材料不足以回答时明确说明。\n\n"
            f"问题：{question}\n\n知识卡片：\n{card_ctx or '（无）'}\n\n原文片段：\n{chunk_ctx or '（无）'}"
        )
        try:
            resp = client.chat.completions.create(
                model=TEXT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3, max_tokens=800, timeout=120,
            )
            answer = resp.choices[0].message.content.strip()
            answer = _fix_placeholders(answer)  # 兜底：漏改的占位符清成无引用
            if weak_hit:
                answer = "（提示：以下内容与问题的相关性一般，可能不是你想问的。）\n\n" + answer
        except Exception as e:  # noqa: BLE001
            answer = f"（生成回答失败：{e}）"

    conn.execute(
        "INSERT INTO queries (question, answer, hit_work_ids) VALUES (?,?,?)",
        (question, answer, json.dumps(sorted({h["work_id"] for h in hits} | {c["work_id"] for c in cards}))))
    conn.commit()
    return {"answer": answer, "cards": cards, "hits": hits}
