"""Hybrid retrieval (vector cosine + Chinese lexical) and grounded QA."""
from __future__ import annotations

import json
import logging
import re
import sqlite3

import numpy as np

from . import embedder, llm
from .db import connect

logger = logging.getLogger("videokb.retrieve")


def _grams(text: str) -> set[str]:
    """中文 2/3-gram 集合（词法匹配与标题回声共用）。"""
    grams: set[str] = set()
    for seq in re.findall(r"[\u4e00-\u9fff]+", text):
        for width in (2, 3):
            grams.update(seq[i:i + width] for i in range(len(seq) - width + 1))
    return grams


def _lexical_score(question: str, text: str) -> float:
    """Chinese 2/3-gram overlap scoring (works without external tokenizers)."""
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


def search(
    question: str,
    top_k: int = 8,
    use_vector: bool = True,
    use_lexical: bool = True,
    conn: sqlite3.Connection | None = None,
    echo_prior: bool = True,
    per_work_cap: int = 0,
) -> list[dict]:
    conn = conn or connect()
    rows = conn.execute(
        """SELECT c.*, w.title, w.source_ref, w.duration_s
           FROM chunks c JOIN works w ON w.id = c.work_id
           WHERE w.status IN ('chunked','done') AND c.text != ''"""
    ).fetchall()
    if not rows:
        return []

    intro_cut: dict[int, float] = {}
    title_grams: dict[int, set[str]] = {}

    def penalty(r) -> float:
        if not echo_prior:
            return 1.0
        dur = r["duration_s"] or 0
        cut = intro_cut.setdefault(r["work_id"], max(30.0, min(90.0, 0.1 * dur)))
        p = 1.0
        if r["start_s"] <= cut:
            p *= 0.85
        if dur > 0 and r["end_s"] >= dur - min(30.0, 0.1 * dur):
            p *= 0.85
        tg = title_grams.setdefault(r["work_id"], _grams(r["title"] or ""))
        if tg and r["text"]:
            covered = sum(1 for g in tg if g in r["text"]) / len(tg)
            if covered >= 0.7:
                p *= 0.85
        text = r["text"] or ""
        if "三连" in text or len(_OUTRO_RE.findall(text)) >= 2:
            p *= 0.7
        return p

    qvec = embedder.embed([question], is_query=True)[0] if use_vector else None
    scored = []
    warned_dim = False
    for r in rows:
        cvec = embedder.from_blob(r["embedding"])
        if qvec is not None and cvec is not None and cvec.shape != qvec.shape:
            if not warned_dim:
                logger.warning(
                    "跳过维度不匹配的 chunk 向量: stored=%s vs query=%s",
                    cvec.shape, qvec.shape,
                )
                warned_dim = True
            cvec = None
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
            continue
        per_work[wid] = per_work.get(wid, 0) + 1
        results.append({
            "score": round(score, 4),
            "work_id": wid,
            "title": r["title"],
            "start_s": r["start_s"],
            "end_s": r["end_s"],
            "text": r["text"],
            "source_ref": r["source_ref"],
        })
        if len(results) >= top_k:
            break
    return results


def _fmt_t(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


def search_notes(
    question: str,
    top_k: int = 4,
    conn: sqlite3.Connection | None = None,
) -> list[dict]:
    """知识卡片层检索（浓缩要点，两层架构的上层）。"""
    conn = conn or connect()
    rows = conn.execute(
        """SELECT n.work_id, n.t_s, n.point, n.detail, n.embedding, w.title
           FROM notes n JOIN works w ON w.id = n.work_id
           WHERE w.status = 'done'"""
    ).fetchall()
    if not rows:
        return []
    qvec = embedder.embed([question], is_query=True)[0]
    scored = []
    warned_dim = False
    for r in rows:
        cvec = embedder.from_blob(r["embedding"])
        if cvec is None:
            continue
        if cvec.shape != qvec.shape:
            if not warned_dim:
                logger.warning(
                    "跳过维度不匹配的 note 向量: stored=%s vs query=%s",
                    cvec.shape, qvec.shape,
                )
                warned_dim = True
            continue
        cos = float(np.dot(qvec, cvec))
        if cos <= 0:
            continue
        scored.append((cos, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "work_id": r["work_id"],
            "title": r["title"],
            "t_s": r["t_s"],
            "point": r["point"],
            "detail": r["detail"],
            "score": round(s, 4),
        }
        for s, r in scored[:top_k]
    ]


_PLACEHOLDER_RE = re.compile(
    r"\[(?:该[^】\n]{0,12}?标题|视频标题|视频名|真实标题[^\]\n]{0,20}?时间[:：]?[^\]\n]{0,8}?|标题)[^\]\n]{0,24}?\]"
)


def _fix_placeholders(answer: str) -> str:
    answer = _PLACEHOLDER_RE.sub("", answer)
    answer = re.sub(r"\[(?:卡片|片段)[｜|]\s*", "[", answer)
    return answer


def _is_substantive(q: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z]", q))


def _local_fallback_answer(cards: list[dict], hits: list[dict], weak_hit: bool) -> str:
    """Format a readable local retrieval summary when no text LLM is configured (Zero-Key mode)."""
    lines: list[str] = []
    if weak_hit:
        lines.append("（提示：以下内容与问题的相关性一般，可能不是你想问的。）")
    lines.append("当前处于纯本地检索模式（未配置文本大模型），已为你检索到以下最相关内容：")
    for c in cards[:3]:
        lines.append(f"- [{c['title']} {_fmt_t(c['t_s'] or 0)}] {c['point']}：{c['detail']}")
    for h in hits[:3]:
        snippet = re.sub(r"\s+", " ", h["text"]).strip()[:140]
        lines.append(f"- [{h['title']} {_fmt_t(h['start_s'])}] {snippet}")
    lines.append(
        "\n提示：如需生成综合归纳回答，请在设置或 .env 中配置 OpenAI 兼容端点 / 本地 Ollama / 智谱 API Key。"
    )
    return "\n".join(lines)


def ask(
    question: str,
    top_k: int = 6,
    use_vector: bool = True,
    use_lexical: bool = True,
) -> dict:
    """两层问答：知识卡片优先作答，片段负责细节核对与时间戳引用。"""
    q = (question or "").strip()
    if len(q) < 2 or not _is_substantive(q):
        return {"answer": "问题太空了，换个具体一点的问法试试。", "cards": [], "hits": []}
    question = q
    conn = connect()
    hits = search(
        question, top_k=top_k, use_vector=use_vector,
        use_lexical=use_lexical, conn=conn, per_work_cap=3,
    )
    cards = search_notes(question, top_k=4, conn=conn) if use_vector else []

    top_hit = hits[0]["score"] if hits else 0.0
    top_card = cards[0]["score"] if cards else 0.0
    if top_hit < 0.58 and top_card < 0.45:
        no_hit_msg = "库里没有与这个问题足够相关的内容，可以换个问法，或先收录相关视频。"
        conn.execute(
            "INSERT INTO queries (question, answer, hit_work_ids) VALUES (?,?,?)",
            (question, no_hit_msg, "[]"),
        )
        conn.commit()
        return {"answer": no_hit_msg, "cards": [], "hits": []}

    weak_hit = 0.58 <= top_hit < 0.65
    if llm.is_text_configured() and (hits or cards):
        card_ctx = "\n".join(
            f"【卡片｜{c['title']} {_fmt_t(c['t_s'] or 0)}】{c['point']}——{c['detail']}"
            for c in cards
        )
        chunk_ctx = "\n\n".join(
            f"【片段｜{h['title']} {_fmt_t(h['start_s'])}】{h['text']}" for h in hits
        )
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
            answer = llm.chat_text(
                [{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=800,
                timeout=120.0,
            ).strip()
            answer = _fix_placeholders(answer)
            if weak_hit:
                answer = "（提示：以下内容与问题的相关性一般，可能不是你想问的。）\n\n" + answer
        except Exception as e:  # noqa: BLE001
            answer = f"（生成回答失败：{e}）"
    else:
        answer = _local_fallback_answer(cards, hits, weak_hit)

    conn.execute(
        "INSERT INTO queries (question, answer, hit_work_ids) VALUES (?,?,?)",
        (
            question,
            answer,
            json.dumps(sorted({h["work_id"] for h in hits} | {c["work_id"] for c in cards})),
        ),
    )
    conn.commit()
    return {"answer": answer, "cards": cards, "hits": hits}
