"""Hybrid retrieval (vector cosine + Chinese lexical) and grounded QA."""
from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections.abc import Iterator

import numpy as np

from . import embedder, llm, media_links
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


def _works_columns(conn: sqlite3.Connection) -> set[str]:
    return {r[1] for r in conn.execute("PRAGMA table_info(works)").fetchall()}


def _resolve_scope_work_ids(
    conn: sqlite3.Connection,
    work_ids: list[int] | None,
    tags: list[str] | None,
    *,
    statuses: tuple[str, ...],
) -> set[int] | None:
    """Return allowed work_ids (None = unrestricted, empty set = no match)."""
    allowed: set[int] | None = None
    if work_ids is not None:
        allowed = {int(w) for w in work_ids if not isinstance(w, bool)}
        if not allowed:
            return set()

    if tags is not None:
        clean_tag_list = media_links.clean_tags(tags)
        if not clean_tag_list:
            return set()
        if "summary" not in _works_columns(conn):
            return set()
        wanted = set(clean_tag_list)
        placeholders = ",".join("?" for _ in statuses)
        rows = conn.execute(
            f"SELECT id, summary FROM works WHERE status IN ({placeholders})",
            statuses,
        ).fetchall()
        tag_matched: set[int] = set()
        for r in rows:
            parsed = media_links.parse_summary(r["summary"])
            if wanted.intersection(parsed["tags"]):
                tag_matched.add(r["id"])
        allowed = tag_matched if allowed is None else (allowed & tag_matched)
    return allowed


def _evidence_types(row: sqlite3.Row) -> list[str]:
    keys = row.keys()
    types: list[str] = []
    if "asr_text" in keys and (row["asr_text"] or "").strip():
        types.append("asr")
    if "ocr_text" in keys and (row["ocr_text"] or "").strip():
        types.append("ocr")
    if "visual_text" in keys and (row["visual_text"] or "").strip():
        types.append("visual")
    return types


def search(
    question: str,
    top_k: int = 8,
    use_vector: bool = True,
    use_lexical: bool = True,
    conn: sqlite3.Connection | None = None,
    echo_prior: bool = True,
    per_work_cap: int = 0,
    work_ids: list[int] | None = None,
    tags: list[str] | None = None,
) -> list[dict]:
    owns_conn = conn is None
    if owns_conn:
        conn = connect()
    try:
        allowed = _resolve_scope_work_ids(
            conn, work_ids, tags, statuses=("chunked", "done")
        )
        if allowed is not None and not allowed:
            return []

        wcols = _works_columns(conn)
        has_media_cols = {"source_type", "file_path"} <= wcols
        extra_cols = ", w.source_type, w.file_path" if has_media_cols else ""
        sql = (
            f"SELECT c.*, w.title, w.source_ref, w.duration_s{extra_cols} "
            "FROM chunks c JOIN works w ON w.id = c.work_id "
            "WHERE w.status IN ('chunked','done') AND c.text != ''"
        )
        params: list[int] = []
        if allowed is not None:
            sorted_ids = sorted(allowed)
            placeholders = ",".join("?" for _ in sorted_ids)
            sql += f" AND w.id IN ({placeholders})"
            params.extend(sorted_ids)

        rows = conn.execute(sql, params).fetchall()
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
                "evidence_types": _evidence_types(r),
                "external_url": media_links.timestamped_external_url(
                    r["source_ref"], r["start_s"]
                ),
                "has_local_media": (
                    media_links.has_local_media(r["source_type"], r["file_path"])
                    if has_media_cols
                    else False
                ),
            })
            if len(results) >= top_k:
                break
        return results
    finally:
        if owns_conn:
            conn.close()


def _fmt_t(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


def search_notes(
    question: str,
    top_k: int = 4,
    conn: sqlite3.Connection | None = None,
    work_ids: list[int] | None = None,
    tags: list[str] | None = None,
) -> list[dict]:
    """知识卡片层检索（浓缩要点，两层架构的上层）。"""
    owns_conn = conn is None
    if owns_conn:
        conn = connect()
    try:
        allowed = _resolve_scope_work_ids(conn, work_ids, tags, statuses=("done",))
        if allowed is not None and not allowed:
            return []

        wcols = _works_columns(conn)
        has_media_cols = {"source_type", "file_path"} <= wcols
        extra_cols = ", w.source_type, w.file_path" if has_media_cols else ""
        sql = (
            f"SELECT n.work_id, n.t_s, n.point, n.detail, n.embedding, w.title, "
            f"w.source_ref{extra_cols} "
            "FROM notes n JOIN works w ON w.id = n.work_id "
            "WHERE w.status = 'done'"
        )
        params: list[int] = []
        if allowed is not None:
            sorted_ids = sorted(allowed)
            placeholders = ",".join("?" for _ in sorted_ids)
            sql += f" AND w.id IN ({placeholders})"
            params.extend(sorted_ids)

        rows = conn.execute(sql, params).fetchall()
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
                "external_url": media_links.timestamped_external_url(
                    r["source_ref"], r["t_s"]
                ),
                "has_local_media": (
                    media_links.has_local_media(r["source_type"], r["file_path"])
                    if has_media_cols
                    else False
                ),
            }
            for s, r in scored[:top_k]
        ]
    finally:
        if owns_conn:
            conn.close()


_PLACEHOLDER_RE = re.compile(
    r"\[(?:该[^】\n]{0,12}?标题|视频标题|视频名|真实标题[^\]\n]{0,20}?时间[:：]?[^\]\n]{0,8}?|标题)[^\]\n]{0,24}?\]"
)


def _fix_placeholders(answer: str) -> str:
    answer = _PLACEHOLDER_RE.sub("", answer)
    answer = re.sub(r"\[(?:卡片|片段)[｜|]\s*", "[", answer)
    return answer


def _is_substantive(q: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z]", q))


def _normalize_history(
    history: list[dict[str, str]] | None,
    max_turns: int = 3,
) -> list[dict[str, str]]:
    """Keep up to the most recent `max_turns` valid user/assistant turns."""
    if not isinstance(history, list):
        return []
    cleaned: list[dict[str, str]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        text = content.strip()
        if not text:
            continue
        cleaned.append({"role": role, "content": text[:1200]})
    kept: list[dict[str, str]] = []
    user_turns = 0
    for msg in reversed(cleaned):
        if msg["role"] == "user":
            if user_turns >= max_turns:
                break
            user_turns += 1
        kept.append(msg)
        if len(kept) >= max_turns * 2:
            break
    kept.reverse()
    return kept


def _build_retrieval_query(question: str, recent_history: list[dict[str, str]]) -> str:
    """Gently concatenate the previous user question for short follow-ups (<= 15 chars)."""
    if len(question) <= 15 and recent_history:
        for msg in reversed(recent_history):
            if msg["role"] == "user" and msg["content"] != question:
                return f"{msg['content'][:80]} {question}"
    return question


def _build_qa_messages(
    question: str,
    cards: list[dict],
    hits: list[dict],
    recent_history: list[dict[str, str]],
) -> list[dict[str, str]]:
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
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "你是视频知识库问答助手。请严格基于给定视频材料回答问题，"
                "可参考对话历史理解指代与追问，每个要点后保持 [标题 mm:ss] 出处引用格式。"
            ),
        }
    ]
    messages.extend(recent_history)
    messages.append({"role": "user", "content": prompt})
    return messages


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


def _save_query_record(
    question: str,
    answer: str,
    hits: list[dict],
    cards: list[dict],
    *,
    conn: sqlite3.Connection | None = None,
) -> int:
    owns_conn = conn is None
    if owns_conn:
        conn = connect()
    try:
        hit_ids = sorted({h["work_id"] for h in hits} | {c["work_id"] for c in cards})
        cur = conn.execute(
            "INSERT INTO queries (question, answer, hit_work_ids) VALUES (?,?,?)",
            (question, answer, json.dumps(hit_ids)),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        if owns_conn:
            conn.close()


def _prepare_qa_context(
    question: str,
    *,
    top_k: int,
    use_vector: bool,
    use_lexical: bool,
    work_ids: list[int] | None,
    tags: list[str] | None,
    history: list[dict[str, str]] | None,
) -> dict:
    q = (question or "").strip()
    if len(q) < 2 or not _is_substantive(q):
        return {
            "status": "invalid",
            "question": q,
            "answer": "问题太空了，换个具体一点的问法试试。",
            "cards": [],
            "hits": [],
            "weak_hit": False,
            "recent_history": [],
        }

    recent_history = _normalize_history(history)
    retrieval_q = _build_retrieval_query(q, recent_history)
    conn = connect()
    try:
        hits = search(
            retrieval_q,
            top_k=top_k,
            use_vector=use_vector,
            use_lexical=use_lexical,
            conn=conn,
            per_work_cap=3,
            work_ids=work_ids,
            tags=tags,
        )
        cards = (
            search_notes(retrieval_q, top_k=4, conn=conn, work_ids=work_ids, tags=tags)
            if use_vector
            else []
        )
        top_hit = hits[0]["score"] if hits else 0.0
        top_card = cards[0]["score"] if cards else 0.0
        if top_hit < 0.58 and top_card < 0.45:
            scoped = work_ids is not None or tags is not None
            no_hit_msg = (
                "当前筛选范围内没有足够相关的内容，可以放宽筛选条件、换个问法，或先收录相关视频。"
                if scoped
                else "库里没有与这个问题足够相关的内容，可以换个问法，或先收录相关视频。"
            )
            qid = _save_query_record(q, no_hit_msg, [], [], conn=conn)
            return {
                "status": "rejected",
                "question": q,
                "answer": no_hit_msg,
                "cards": [],
                "hits": [],
                "weak_hit": False,
                "query_id": qid,
                "recent_history": recent_history,
            }
        weak_hit = 0.58 <= top_hit < 0.65
        return {
            "status": "ok",
            "question": q,
            "cards": cards,
            "hits": hits,
            "weak_hit": weak_hit,
            "recent_history": recent_history,
        }
    finally:
        conn.close()


def ask(
    question: str,
    top_k: int = 6,
    use_vector: bool = True,
    use_lexical: bool = True,
    work_ids: list[int] | None = None,
    tags: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict:
    """两层问答：知识卡片优先作答，片段负责细节核对与时间戳引用。"""
    ctx = _prepare_qa_context(
        question,
        top_k=top_k,
        use_vector=use_vector,
        use_lexical=use_lexical,
        work_ids=work_ids,
        tags=tags,
        history=history,
    )
    if ctx["status"] == "invalid":
        return {"answer": ctx["answer"], "cards": [], "hits": [], "query_id": None}
    if ctx["status"] == "rejected":
        return {
            "answer": ctx["answer"],
            "cards": [],
            "hits": [],
            "query_id": ctx["query_id"],
        }

    q = ctx["question"]
    cards = ctx["cards"]
    hits = ctx["hits"]
    weak_hit = ctx["weak_hit"]
    recent_history = ctx["recent_history"]

    if llm.is_text_configured() and (hits or cards):
        messages = _build_qa_messages(q, cards, hits, recent_history)
        try:
            answer = llm.chat_text(
                messages,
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

    qid = _save_query_record(q, answer, hits, cards)
    return {"answer": answer, "cards": cards, "hits": hits, "query_id": qid}


def ask_stream(
    question: str,
    top_k: int = 6,
    use_vector: bool = True,
    use_lexical: bool = True,
    work_ids: list[int] | None = None,
    tags: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
) -> Iterator[dict]:
    """Streaming two-layer QA generator yielding context/delta/done/error event dicts."""
    try:
        ctx = _prepare_qa_context(
            question,
            top_k=top_k,
            use_vector=use_vector,
            use_lexical=use_lexical,
            work_ids=work_ids,
            tags=tags,
            history=history,
        )
        if ctx["status"] in ("invalid", "rejected"):
            msg = ctx["answer"]
            qid = ctx.get("query_id")
            yield {
                "event": "context",
                "data": {"cards": [], "hits": [], "weak_hit": False, "mode": "rejected"},
            }
            yield {"event": "delta", "data": {"text": msg}}
            yield {
                "event": "done",
                "data": {
                    "query_id": qid,
                    "answer": msg,
                    "weak_hit": False,
                    "mode": "rejected",
                },
            }
            return

        q = ctx["question"]
        cards = ctx["cards"]
        hits = ctx["hits"]
        weak_hit = ctx["weak_hit"]
        recent_history = ctx["recent_history"]
        use_llm = llm.is_text_configured() and bool(hits or cards)
        mode = "llm" if use_llm else "zero_key"

        yield {
            "event": "context",
            "data": {"cards": cards, "hits": hits, "weak_hit": weak_hit, "mode": mode},
        }

        if not use_llm:
            answer = _local_fallback_answer(cards, hits, weak_hit)
            for piece in answer.splitlines(keepends=True) or [answer]:
                yield {"event": "delta", "data": {"text": piece}}
            qid = _save_query_record(q, answer, hits, cards)
            yield {
                "event": "done",
                "data": {
                    "query_id": qid,
                    "answer": answer,
                    "weak_hit": weak_hit,
                    "mode": "zero_key",
                },
            }
            return

        messages = _build_qa_messages(q, cards, hits, recent_history)
        weak_prefix = (
            "（提示：以下内容与问题的相关性一般，可能不是你想问的。）\n\n" if weak_hit else ""
        )
        if weak_prefix:
            yield {"event": "delta", "data": {"text": weak_prefix}}

        parts: list[str] = []
        for piece in llm.chat_stream(
            "text",
            messages,
            temperature=0.3,
            max_tokens=800,
            timeout=120.0,
        ):
            parts.append(piece)
            yield {"event": "delta", "data": {"text": piece}}

        cleaned_body = _fix_placeholders("".join(parts).strip())
        answer = (weak_prefix + cleaned_body) if cleaned_body else weak_prefix.strip()
        qid = _save_query_record(q, answer, hits, cards)
        yield {
            "event": "done",
            "data": {
                "query_id": qid,
                "answer": answer,
                "weak_hit": weak_hit,
                "mode": "llm",
            },
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("流式问答失败: %s", exc)
        yield {"event": "error", "data": {"message": str(exc)}}
