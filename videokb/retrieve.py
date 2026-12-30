"""Hybrid retrieval: in-memory NumPy matrix cache + SQLite FTS5 BM25 + RRF fusion."""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import embedder, fts, llm, media_links
from .db import connect, ensure_fts_populated

logger = logging.getLogger("videokb.retrieve")

_RRF_K = 60.0
_RRF_MAX = 2.0 / (_RRF_K + 1.0)
_OUTRO_RE = re.compile(r"三连|点赞|关注|收藏|下期|我们下期|下次见|拜拜|就到这里")


@dataclass(frozen=True)
class _MatrixBucket:
    rowids: np.ndarray
    work_ids: np.ndarray
    matrix: np.ndarray


@dataclass(frozen=True)
class _CachedTableMatrix:
    signature: tuple[Any, ...]
    buckets: dict[int, _MatrixBucket]


_cache_lock = threading.Lock()
_file_matrix_cache: dict[tuple[str, str], _CachedTableMatrix] = {}
_fts_ready_cache: dict[tuple[str, str], tuple[tuple[Any, ...], bool]] = {}


def invalidate_cache(db_path: Path | str | None = None) -> None:
    """Explicitly invalidate cached embedding matrices & FTS readiness (all or specific DB path)."""
    with _cache_lock:
        if db_path is None:
            _file_matrix_cache.clear()
            _fts_ready_cache.clear()
        else:
            key_path = str(Path(db_path).resolve())
            for k in [k for k in _file_matrix_cache if k[0] == key_path]:
                _file_matrix_cache.pop(k, None)
            for k in [k for k in _fts_ready_cache if k[0] == key_path]:
                _fts_ready_cache.pop(k, None)


def _db_file_path(conn: sqlite3.Connection) -> str:
    try:
        for row in conn.execute("PRAGMA database_list").fetchall():
            if row[1] == "main":
                return str(row[2] or "")
    except sqlite3.Error:
        pass
    return ""


def _stat_sig(path_str: str) -> tuple[int, int]:
    if not path_str:
        return (0, 0)
    try:
        st = Path(path_str).stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def _table_signature(conn: sqlite3.Connection, db_file: str, table_name: str) -> tuple[Any, ...]:
    data_ver = conn.execute("PRAGMA data_version").fetchone()[0]
    row_count, max_rid = conn.execute(
        f"SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM {table_name}"
    ).fetchone()
    if db_file:
        db_stat = _stat_sig(db_file)
        wal_stat = _stat_sig(db_file + "-wal")
        return (data_ver, db_stat, wal_stat, row_count, max_rid)
    return (data_ver, conn.total_changes, row_count, max_rid)


def _build_table_matrix(conn: sqlite3.Connection, table_name: str) -> dict[int, _MatrixBucket]:
    rows = conn.execute(
        f"SELECT rowid, work_id, embedding FROM {table_name} "
        "WHERE embedding IS NOT NULL ORDER BY rowid"
    ).fetchall()
    grouped: dict[int, tuple[list[int], list[int], list[np.ndarray]]] = {}
    for rid, wid, blob in rows:
        vec = embedder.from_blob(blob)
        if vec is None or vec.ndim != 1 or vec.size == 0:
            continue
        dim = int(vec.shape[0])
        bucket = grouped.get(dim)
        if bucket is None:
            bucket = ([], [], [])
            grouped[dim] = bucket
        bucket[0].append(int(rid))
        bucket[1].append(int(wid))
        bucket[2].append(np.array(vec, dtype=np.float32, copy=True))

    buckets: dict[int, _MatrixBucket] = {}
    for dim, (rids, wids, vecs) in grouped.items():
        buckets[dim] = _MatrixBucket(
            rowids=np.asarray(rids, dtype=np.int64),
            work_ids=np.asarray(wids, dtype=np.int64),
            matrix=np.vstack(vecs).astype(np.float32, copy=False),
        )
    return buckets


def _get_table_matrix(conn: sqlite3.Connection, table_name: str) -> dict[int, _MatrixBucket]:
    db_file = _db_file_path(conn)
    if not db_file:
        return _build_table_matrix(conn, table_name)
    sig = _table_signature(conn, db_file, table_name)

    with _cache_lock:
        cached = _file_matrix_cache.get((db_file, table_name))
        if cached is not None and cached.signature == sig:
            return cached.buckets

    buckets = _build_table_matrix(conn, table_name)
    entry = _CachedTableMatrix(signature=sig, buckets=buckets)
    with _cache_lock:
        _file_matrix_cache[(db_file, table_name)] = entry
    return buckets


def _score_matrix(
    buckets: dict[int, _MatrixBucket],
    qvec: np.ndarray,
    allowed_work_ids: set[int] | None,
    *,
    label: str,
) -> tuple[dict[int, float], bool]:
    """Batch matrix-vector dot product over matching-dimension vectors."""
    qdim = int(qvec.shape[0])
    mismatched = any(dim != qdim for dim in buckets)
    if mismatched:
        logger.warning(
            "跳过维度不匹配的 %s 向量: stored=%s vs query=%s",
            label,
            [dim for dim in buckets if dim != qdim],
            (qdim,),
        )
    bucket = buckets.get(qdim)
    if bucket is None or bucket.rowids.size == 0:
        return {}, mismatched

    if allowed_work_ids is not None:
        if not allowed_work_ids:
            return {}, mismatched
        mask = np.isin(bucket.work_ids, np.fromiter(allowed_work_ids, dtype=np.int64))
        if not np.any(mask):
            return {}, mismatched
        rids = bucket.rowids[mask]
        mat = bucket.matrix[mask]
    else:
        rids = bucket.rowids
        mat = bucket.matrix

    dots = mat @ qvec
    return dict(zip(rids.tolist(), dots.tolist())), mismatched


def _top_vec_rids(vec_scores: dict[int, float], limit: int) -> set[int]:
    if len(vec_scores) <= limit:
        return set(vec_scores.keys())
    items = sorted(vec_scores.items(), key=lambda x: x[1], reverse=True)
    return {rid for rid, _ in items[:limit]}


def _fetch_work_meta(
    conn: sqlite3.Connection,
    allowed: set[int] | None,
    statuses: tuple[str, ...],
) -> dict[int, sqlite3.Row]:
    wcols = _works_columns(conn)
    has_media_cols = {"source_type", "file_path"} <= wcols
    extra_cols = ", source_type, file_path" if has_media_cols else ""
    placeholders = ",".join("?" for _ in statuses)
    sql = f"SELECT id, title, source_ref, duration_s{extra_cols} FROM works WHERE status IN ({placeholders})"
    params: list[Any] = list(statuses)
    if allowed is not None:
        sorted_ids = sorted(allowed)
        id_ph = ",".join("?" for _ in sorted_ids)
        sql += f" AND id IN ({id_ph})"
        params.extend(sorted_ids)
    return {int(r["id"]): r for r in conn.execute(sql, params).fetchall()}


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name=? AND type IN ('table','view')",
            (name,),
        ).fetchone()
        is not None
    )


def _fts_is_ready(conn: sqlite3.Connection, src_table: str, fts_table: str) -> bool:
    """Return True only if FTS table exists and holds populated rows matching source table.

    Caches per (db_file, fts_table) keyed by file/wal stat + data_version + connection total_changes
    so warm queries avoid redundant sqlite_master and COUNT(*) scans.
    """
    db_file = _db_file_path(conn)
    if db_file:
        data_ver = conn.execute("PRAGMA data_version").fetchone()[0]
        sig = (data_ver, _stat_sig(db_file), _stat_sig(db_file + "-wal"), id(conn), conn.total_changes)
        with _cache_lock:
            cached = _fts_ready_cache.get((db_file, fts_table))
            if cached is not None and cached[0] == sig:
                return cached[1]
    else:
        sig = ()

    ready = False
    if _table_exists(conn, fts_table):
        ensure_fts_populated(conn)
        src_where = "WHERE text != ''" if src_table == "chunks" else ""
        src_cnt = conn.execute(f"SELECT COUNT(*) FROM {src_table} {src_where}").fetchone()[0]
        if src_cnt == 0:
            ready = True
        else:
            fts_cnt = conn.execute(f"SELECT COUNT(*) FROM {fts_table}").fetchone()[0]
            ready = fts_cnt >= src_cnt and fts_cnt > 0

    if db_file:
        # Re-read signature after ensure_fts_populated in case backfill mutated the DB
        data_ver2 = conn.execute("PRAGMA data_version").fetchone()[0]
        sig2 = (data_ver2, _stat_sig(db_file), _stat_sig(db_file + "-wal"), id(conn), conn.total_changes)
        with _cache_lock:
            _fts_ready_cache[(db_file, fts_table)] = (sig2, ready)
    return ready


def _grams(text: str) -> set[str]:
    """中文 2/3-gram 集合（词法匹配降级与标题回声共用）。"""
    grams: set[str] = set()
    for seq in re.findall(r"[\u4e00-\u9fff]+", text):
        for width in (2, 3):
            grams.update(seq[i:i + width] for i in range(len(seq) - width + 1))
    return grams


def _lexical_score(question: str, text: str) -> float:
    """Chinese 2/3-gram + word overlap fallback (used when FTS5 table is absent)."""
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


def _fts_bm25_scores(
    conn: sqlite3.Connection,
    fts_table: str,
    id_col: str,
    question: str,
    allowed_work_ids: set[int] | None,
    limit: int = 200,
) -> dict[int, float]:
    """Query SQLite FTS5 using BM25(title*1.5, body*1.0), returning {row_id: positive_bm25}."""
    match_expr = fts.build_fts_query(question)
    if not match_expr:
        return {}
    sql = (
        f"SELECT {id_col}, -bm25({fts_table}, 1.5, 1.0) AS score "
        f"FROM {fts_table} WHERE {fts_table} MATCH ?"
    )
    params: list[Any] = [match_expr]
    if allowed_work_ids is not None:
        if not allowed_work_ids:
            return {}
        sorted_ids = sorted(allowed_work_ids)
        placeholders = ",".join("?" for _ in sorted_ids)
        sql += f" AND work_id IN ({placeholders})"
        params.extend(sorted_ids)
    sql += " ORDER BY score DESC LIMIT ?"
    params.append(limit)
    try:
        rows = conn.execute(sql, params).fetchall()
        return {int(r[0]): max(0.0, float(r[1])) for r in rows}
    except sqlite3.OperationalError as exc:
        logger.warning("FTS5 查询降级 (%s): %s", fts_table, exc)
        return {}


def _rank_map(scores: dict[int, float], *, positive_only: bool = True) -> dict[int, int]:
    items = [(rid, s) for rid, s in scores.items() if (s > 0 if positive_only else True)]
    items.sort(key=lambda x: x[1], reverse=True)
    return {rid: rank for rank, (rid, _s) in enumerate(items, 1)}


def _rrf_hybrid_score(
    cos: float,
    vec_rank: int | None,
    lex_rank: int | None,
    lex_cov: float,
    *,
    vec_weight: float = 1.0,
    base_rrf: float = 0.25,
    cov_weight: float = 0.28,
) -> float:
    """Combine RRF rank signal with cosine similarity & query term coverage.

    Keeps score calibration compatible with existing OOC rejection thresholds
    (chunks < 0.58, notes < 0.45) while strongly promoting bilingual exact+semantic hits.
    """
    rrf_raw = (1.0 / (_RRF_K + vec_rank) if vec_rank else 0.0) + (
        1.0 / (_RRF_K + lex_rank) if lex_rank else 0.0
    )
    rrf_norm = rrf_raw / _RRF_MAX
    cov = max(0.0, min(1.0, lex_cov))
    rrf_gate = base_rrf + (1.0 - base_rrf) * cov
    return vec_weight * max(0.0, cos) + 0.16 * rrf_norm * rrf_gate + cov_weight * cov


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

        work_meta = _fetch_work_meta(conn, allowed, ("chunked", "done"))
        if not work_meta:
            return []

        eligible_wids = set(work_meta.keys())
        has_media_cols = {"source_type", "file_path"} <= _works_columns(conn)
        q_terms = fts.extract_query_terms(question)

        # 1. Vector scoring via in-memory NumPy matrix cache (zero blob deserialization)
        vec_scores: dict[int, float] = {}
        if use_vector:
            qvec = embedder.embed([question], is_query=True)[0]
            buckets = _get_table_matrix(conn, "chunks")
            vec_scores, _ = _score_matrix(buckets, qvec, eligible_wids, label="chunk")

        # 2. Lexical scoring via FTS5 BM25 (fallback to 2/3-gram if FTS table absent)
        lex_scores: dict[int, float] = {}
        use_fts = False
        rows: list[sqlite3.Row] | None = None
        if use_lexical:
            if _fts_is_ready(conn, "chunks", "chunks_fts"):
                raw_bm25 = _fts_bm25_scores(
                    conn, "chunks_fts", "chunk_id", question, eligible_wids, limit=250
                )
                lex_scores = {rid: s for rid, s in raw_bm25.items() if s > 0}
                use_fts = True
            else:
                sorted_wids = sorted(eligible_wids)
                w_ph = ",".join("?" for _ in sorted_wids)
                rows = conn.execute(
                    "SELECT rowid AS _rid, work_id, start_s, end_s, asr_text, ocr_text, "
                    "visual_text, text FROM chunks "
                    f"WHERE work_id IN ({w_ph}) AND text != ''",
                    sorted_wids,
                ).fetchall()
                for r in rows:
                    w = work_meta.get(int(r["work_id"]))
                    title = w["title"] if w else ""
                    s = _lexical_score(question, f"{title}\n{r['text']}")
                    if s > 0:
                        lex_scores[int(r["_rid"])] = s

        # Fetch chunk text columns ONLY for candidate rowids (never fetch embedding blobs)
        if rows is None:
            if use_vector:
                vec_limit = max(250, top_k * 30)
                cand_rids = _top_vec_rids(vec_scores, vec_limit) | set(lex_scores.keys())
            else:
                cand_rids = set(lex_scores.keys())
            if not cand_rids:
                return []
            sorted_cands = sorted(cand_rids)
            c_ph = ",".join("?" for _ in sorted_cands)
            rows = conn.execute(
                "SELECT rowid AS _rid, work_id, start_s, end_s, asr_text, ocr_text, "
                "visual_text, text FROM chunks "
                f"WHERE rowid IN ({c_ph}) AND text != ''",
                sorted_cands,
            ).fetchall()

        if not rows:
            return []

        row_by_rid = {int(r["_rid"]): r for r in rows}
        vec_scores = {rid: s for rid, s in vec_scores.items() if rid in row_by_rid}
        lex_scores = {rid: s for rid, s in lex_scores.items() if rid in row_by_rid}

        vec_ranks = _rank_map(vec_scores, positive_only=True) if use_vector else {}
        lex_ranks = _rank_map(lex_scores, positive_only=True) if use_lexical else {}

        intro_cut: dict[int, float] = {}
        title_grams: dict[int, set[str]] = {}

        def penalty(r: sqlite3.Row, w: sqlite3.Row) -> float:
            if not echo_prior:
                return 1.0
            wid = int(r["work_id"])
            dur = w["duration_s"] or 0
            cut = intro_cut.setdefault(wid, max(30.0, min(90.0, 0.1 * dur)))
            p = 1.0
            if r["start_s"] <= cut:
                p *= 0.85
            if dur > 0 and r["end_s"] >= dur - min(30.0, 0.1 * dur):
                p *= 0.85
            tg = title_grams.setdefault(wid, _grams(w["title"] or ""))
            if tg and r["text"]:
                covered = sum(1 for g in tg if g in r["text"]) / len(tg)
                if covered >= 0.7:
                    p *= 0.85
            text = r["text"] or ""
            if "三连" in text or len(_OUTRO_RE.findall(text)) >= 2:
                p *= 0.7
            return p

        scored: list[tuple[float, sqlite3.Row, sqlite3.Row]] = []
        max_bm25 = max(lex_scores.values(), default=0.0) if use_fts else 1.0

        for rid, r in row_by_rid.items():
            w = work_meta.get(int(r["work_id"]))
            if w is None:
                continue
            cos = vec_scores.get(rid)
            if use_vector and cos is None:
                # Skip rows without matching-dimension vector when vector retrieval is active
                continue

            if use_vector and use_lexical:
                assert cos is not None
                l_rank = lex_ranks.get(rid)
                cov = (
                    fts.lexical_coverage(q_terms, f"{w['title']}\n{r['text']}")
                    if l_rank is not None
                    else 0.0
                )
                score = _rrf_hybrid_score(
                    cos,
                    vec_ranks.get(rid),
                    l_rank,
                    cov,
                    vec_weight=1.0,
                    base_rrf=0.25,
                    cov_weight=0.28,
                )
            elif use_vector:
                assert cos is not None
                score = cos
            else:
                raw_lex = lex_scores.get(rid, 0.0)
                if raw_lex <= 0:
                    continue
                if use_fts:
                    cov = fts.lexical_coverage(q_terms, f"{w['title']}\n{r['text']}")
                    norm_bm25 = raw_lex / max(1.0, max_bm25)
                    score = 0.65 * norm_bm25 + 0.65 * cov
                else:
                    score = raw_lex

            score *= penalty(r, w)
            if score <= 0:
                continue
            scored.append((score, r, w))

        scored.sort(key=lambda x: x[0], reverse=True)

        results: list[dict] = []
        per_work: dict[int, int] = {}
        for score, r, w in scored:
            wid = r["work_id"]
            if per_work_cap and per_work.get(wid, 0) >= per_work_cap:
                continue
            per_work[wid] = per_work.get(wid, 0) + 1
            results.append({
                "score": round(score, 4),
                "work_id": wid,
                "title": w["title"],
                "start_s": r["start_s"],
                "end_s": r["end_s"],
                "text": r["text"],
                "source_ref": w["source_ref"],
                "evidence_types": _evidence_types(r),
                "external_url": media_links.timestamped_external_url(
                    w["source_ref"], r["start_s"]
                ),
                "has_local_media": (
                    media_links.has_local_media(w["source_type"], w["file_path"])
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
    """知识卡片层混合检索（矩阵余弦 + notes_fts BM25 + RRF），两层架构的上层。"""
    owns_conn = conn is None
    if owns_conn:
        conn = connect()
    try:
        allowed = _resolve_scope_work_ids(conn, work_ids, tags, statuses=("done",))
        if allowed is not None and not allowed:
            return []

        work_meta = _fetch_work_meta(conn, allowed, ("done",))
        if not work_meta:
            return []

        eligible_wids = set(work_meta.keys())
        has_media_cols = {"source_type", "file_path"} <= _works_columns(conn)
        q_terms = fts.extract_query_terms(question)

        qvec = embedder.embed([question], is_query=True)[0]
        buckets = _get_table_matrix(conn, "notes")
        vec_scores, _ = _score_matrix(buckets, qvec, eligible_wids, label="note")

        lex_scores: dict[int, float] = {}
        rows: list[sqlite3.Row] | None = None
        if _fts_is_ready(conn, "notes", "notes_fts"):
            raw_bm25 = _fts_bm25_scores(
                conn, "notes_fts", "note_id", question, eligible_wids, limit=150
            )
            lex_scores = {rid: s for rid, s in raw_bm25.items() if s > 0}
        else:
            sorted_wids = sorted(eligible_wids)
            w_ph = ",".join("?" for _ in sorted_wids)
            rows = conn.execute(
                "SELECT rowid AS _rid, work_id, t_s, point, detail, "
                "(embedding IS NOT NULL) AS has_emb "
                f"FROM notes WHERE work_id IN ({w_ph})",
                sorted_wids,
            ).fetchall()
            for r in rows:
                w = work_meta.get(int(r["work_id"]))
                title = w["title"] if w else ""
                s = _lexical_score(question, f"{title}\n{r['point']} {r['detail'] or ''}")
                if s > 0:
                    lex_scores[int(r["_rid"])] = s

        if rows is None:
            cand_rids = _top_vec_rids(vec_scores, max(150, top_k * 30)) | set(lex_scores.keys())
            if not cand_rids:
                return []
            sorted_cands = sorted(cand_rids)
            c_ph = ",".join("?" for _ in sorted_cands)
            rows = conn.execute(
                "SELECT rowid AS _rid, work_id, t_s, point, detail, "
                "(embedding IS NOT NULL) AS has_emb "
                f"FROM notes WHERE rowid IN ({c_ph})",
                sorted_cands,
            ).fetchall()

        if not rows:
            return []

        row_by_rid = {int(r["_rid"]): r for r in rows}
        vec_scores = {rid: s for rid, s in vec_scores.items() if rid in row_by_rid}
        lex_scores = {rid: s for rid, s in lex_scores.items() if rid in row_by_rid}

        vec_ranks = _rank_map(vec_scores, positive_only=True)
        lex_ranks = _rank_map(lex_scores, positive_only=True)

        scored: list[tuple[float, sqlite3.Row, sqlite3.Row]] = []
        for rid, r in row_by_rid.items():
            w = work_meta.get(int(r["work_id"]))
            if w is None:
                continue
            cos = vec_scores.get(rid)
            l_rank = lex_ranks.get(rid)
            if cos is None:
                # Skip rows with mismatched embedding dimension, but recall NULL-embedding notes via FTS
                if r["has_emb"] or l_rank is None:
                    continue
                cov = fts.lexical_coverage(
                    q_terms, f"{w['title']}\n{r['point']} {r['detail'] or ''}"
                )
                score = _rrf_hybrid_score(
                    0.0,
                    None,
                    l_rank,
                    cov,
                    vec_weight=0.85,
                    base_rrf=0.0,
                    cov_weight=0.45,
                )
            else:
                cov = (
                    fts.lexical_coverage(
                        q_terms, f"{w['title']}\n{r['point']} {r['detail'] or ''}"
                    )
                    if l_rank is not None
                    else 0.0
                )
                score = _rrf_hybrid_score(
                    cos,
                    vec_ranks.get(rid),
                    l_rank,
                    cov,
                    vec_weight=0.85,
                    base_rrf=0.0,
                    cov_weight=0.22,
                )
            if score <= 0:
                continue
            scored.append((score, r, w))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "work_id": r["work_id"],
                "title": w["title"],
                "t_s": r["t_s"],
                "point": r["point"],
                "detail": r["detail"],
                "score": round(s, 4),
                "external_url": media_links.timestamped_external_url(
                    w["source_ref"], r["t_s"]
                ),
                "has_local_media": (
                    media_links.has_local_media(w["source_type"], w["file_path"])
                    if has_media_cols
                    else False
                ),
            }
            for s, r, w in scored[:top_k]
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
