"""消融实验跑批：分块策略 × 检索配置 → 检索指标。

用法:
  python eval/run_eval.py                          # 全部策略×全部检索配置（含 pilot 数据时加 --include-pilot）
  python eval/run_eval.py --strategies full        # 只跑一个分块策略
  python eval/run_eval.py --retrieval both,vector  # 只跑部分检索配置
输出:
  data/eval/runs/<runid>.json（配置+逐 query 结果+聚合指标，可复现）

评测集格式 data/eval/queries.jsonl（标注页生成）:
  {"qid":"q001","query":"...","type":"single|cross|ooc","gold":[{"work_id":1,"start_s":12.0,"end_s":40.0}],"source":"human|pilot"}
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # eval/ 直跑时找回 videokb 包
from videokb import chunking, config, db, embedder, retrieve


def _main_db() -> Path:
    return config.get_path("DB_PATH")


def _eval_dir() -> Path:
    return config.get_path("DATA_DIR") / "eval"

STRATEGIES = ("full", "asr", "asr+ocr", "asr+visual", "asr+ts", "uniform")
RETRIEVALS = {"both": (True, True), "vector": (True, False), "lexical": (False, True)}
TOP_K = 10
RECALL_KS = (1, 5)


def _main_fingerprint():
    with closing(db.connect(_main_db())) as c:
        return (
            c.execute("SELECT COUNT(*) FROM works WHERE status='done'").fetchone()[0],
            c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
        )


def build_eval_db(strategy: str, force: bool = False) -> Path:
    """按策略重建一份独立分块库（不动主库）。带指纹校验：主库变了自动重建（P0-5 缓存污染教训）。"""
    eval_dir = _eval_dir()
    main_db = _main_db()
    out = eval_dir / f"chunks_{strategy}.sqlite"
    fp = _main_fingerprint()
    if out.exists() and not force:
        with closing(sqlite3.connect(out)) as check:
            try:
                row = check.execute("SELECT works, chunks FROM meta").fetchone()
            except sqlite3.OperationalError:
                row = None
        if row == fp:
            return out
        out.unlink()  # 指纹不匹配，强制重建
    eval_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(out)) as ev:
        ev.execute("ATTACH DATABASE ? AS m", (str(main_db),))
        ev.execute("CREATE TABLE works AS SELECT id,status,title,source_ref,duration_s FROM m.works")
        ev.execute("CREATE TABLE segments AS SELECT work_id,idx,start_s,end_s,text FROM m.segments")
        ev.execute(
            "CREATE TABLE keyframes AS SELECT work_id,t_s,path,ocr_text,visual_desc FROM m.keyframes"
        )
        ev.execute("""CREATE TABLE chunks (work_id INTEGER, idx INTEGER, start_s REAL, end_s REAL,
                      asr_text TEXT, ocr_text TEXT, visual_text TEXT, text TEXT, embedding BLOB)""")
        ev.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                      chunk_id UNINDEXED, work_id UNINDEXED, title_tokens, body_tokens)""")
        ev.execute("CREATE TABLE meta (works INTEGER, chunks INTEGER)")
        ev.execute("INSERT INTO meta VALUES (?,?)", fp)
        ev.commit()
        works = ev.execute("SELECT id, duration_s FROM works WHERE status='done' ORDER BY id").fetchall()
        t0 = time.time()
        for wid, dur in works:
            segs = [{"start": r[0], "end": r[1], "text": r[2]} for r in ev.execute(
                "SELECT start_s, end_s, text FROM segments WHERE work_id=? ORDER BY idx", (wid,))]
            kfs = [dict(zip(("t_s", "ocr_text", "visual_desc"), r)) for r in ev.execute(
                "SELECT t_s, ocr_text, visual_desc FROM keyframes WHERE work_id=? ORDER BY t_s", (wid,))]
            chunks = chunking.build_chunks(segs, kfs, dur, strategy)
            if not chunks:
                continue
            vecs = embedder.embed([c["text"] for c in chunks])
            for i, (c, v) in enumerate(zip(chunks, vecs)):
                ev.execute(
                    "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?)",
                    (wid, i, c["start_s"], c["end_s"], c["asr_text"], c["ocr_text"],
                     c["visual_text"], c["text"], embedder.to_blob(v)))
            ev.commit()
        db.ensure_fts_populated(ev)
        ev.execute("DETACH DATABASE m")
        n = ev.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(f"[{strategy}] 分块库就绪: {len(works)} 作品 / {n} 块 ({time.time() - t0:.0f}s)")
    return out


def load_queries(include_pilot: bool):
    queries_file = _eval_dir() / "queries.jsonl"
    if not queries_file.exists():
        raise SystemExit(f"评测集不存在: {queries_file}（先去 /static/annotate.html 标注）")
    items = [json.loads(l) for l in queries_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not include_pilot:
        items = [it for it in items if it.get("source") == "human"]
    if not items:
        raise SystemExit("评测集为空（--include-pilot 可先用 pilot 数据冒烟）")
    return items


def rank_metrics(hits: list[dict], gold: list[dict]) -> dict:
    """span 命中 = 同视频且时间段有重叠；work 命中 = 同视频即可。"""
    span_rank = work_rank = None
    span_hits = set()
    for i, h in enumerate(hits, 1):
        for j, g in enumerate(gold):
            overlap = h["start_s"] < g["end_s"] and h["end_s"] > g["start_s"]
            if h["work_id"] == g["work_id"] and overlap:
                if span_rank is None:
                    span_rank = i
                span_hits.add(j)
        if work_rank is None and any(h["work_id"] == g["work_id"] for g in gold):
            work_rank = i
    return {"span_rank": span_rank, "work_rank": work_rank,
            "gold_found_frac": len(span_hits) / max(1, len(gold)),
            "top_score": hits[0]["score"] if hits else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--retrieval", default="both,vector,lexical")
    ap.add_argument("--include-pilot", action="store_true")
    ap.add_argument("--force-rebuild", action="store_true")
    args = ap.parse_args()

    queries = load_queries(args.include_pilot)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip() in STRATEGIES]
    retrievals = {k: RETRIEVALS[k] for k in args.retrieval.split(",") if k.strip() in RETRIEVALS}
    n_human = sum(1 for q in queries if q.get("source") == "human")
    print(f"评测集: {len(queries)} 条（human {n_human} / pilot {len(queries) - n_human}）")

    with closing(db.connect(_main_db())) as conn:
        corpus = {
            "works": conn.execute("SELECT COUNT(*) FROM works WHERE status='done'").fetchone()[0],
            "chunks": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
        }

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    per_query, summary = [], {}

    for strategy in strategies:
        db_path = build_eval_db(strategy, force=args.force_rebuild)
        with closing(sqlite3.connect(db_path)) as ev:
            ev.row_factory = sqlite3.Row
            actual = ev.execute(
                "SELECT (SELECT COUNT(*) FROM works WHERE status='done'), (SELECT COUNT(*) FROM chunks)"
            ).fetchone()
            for rname, (use_vec, use_lex) in retrievals.items():
                key = f"{strategy}+{rname}"
                m = {"span_ranks": [], "work_ranks": [], "r1_span": 0, "r5_span": 0,
                     "r5_work": 0, "gold_frac": [], "ooc_scores": [], "pos_scores": []}
                for q in queries:
                    hits = retrieve.search(q["query"], top_k=TOP_K,
                                           use_vector=use_vec, use_lexical=use_lex, conn=ev)
                    rec = {"qid": q["qid"], "type": q["type"], "config": key,
                           "hits": [{"work_id": h["work_id"], "start_s": h["start_s"],
                                     "end_s": h["end_s"], "score": h["score"]} for h in hits]}
                    if q["type"] == "ooc":
                        rec["top_score"] = hits[0]["score"] if hits else 0.0
                        m["ooc_scores"].append(rec["top_score"])
                    else:
                        rm = rank_metrics(hits, q["gold"])
                        rec.update(rm)
                        m["pos_scores"].append(rm["top_score"])
                        if rm["span_rank"]:
                            m["span_ranks"].append(rm["span_rank"])
                        if rm["work_rank"]:
                            m["work_ranks"].append(rm["work_rank"])
                        m["r1_span"] += bool(rm["span_rank"] == 1)
                        m["r5_span"] += bool(rm["span_rank"] and rm["span_rank"] <= 5)
                        m["r5_work"] += bool(rm["work_rank"] and rm["work_rank"] <= 5)
                        m["gold_frac"].append(rm["gold_found_frac"])
                    per_query.append(rec)
                n_pos = len([q for q in queries if q["type"] != "ooc"])
                n_ooc = len(queries) - n_pos
                # 标准 MRR：未命中的 query 贡献 0，不许从分母里剔掉（P0-6 指标错误教训）
                mrr_span = sum((1.0 / r if r else 0.0) for r in m["span_ranks"]) / max(1, n_pos)
                mrr_work = sum((1.0 / r if r else 0.0) for r in m["work_ranks"]) / max(1, n_pos)
                agg = {
                    "n_pos": n_pos, "n_ooc": n_ooc,
                    "mrr_span": round(mrr_span, 4),
                    "mrr_work": round(mrr_work, 4),
                    "success@1_span": round(m["r1_span"] / max(1, n_pos), 4),
                    "success@5_span": round(m["r5_span"] / max(1, n_pos), 4),
                    "success@5_work": round(m["r5_work"] / max(1, n_pos), 4),
                    "gold_coverage@10": round(float(np.mean(m["gold_frac"])) if m["gold_frac"] else 0, 4),
                    "pos_top_score_mean": round(float(np.mean(m["pos_scores"])) if m["pos_scores"] else 0, 4),
                    "ooc_top_score_mean": round(float(np.mean(m["ooc_scores"])) if m["ooc_scores"] else 0, 4),
                }
                # 拒答率随阈值 tau 扫描（ooc 分数应低于有答案分数）
                taus = [0.35, 0.45, 0.55, 0.65]
                agg["ooc_reject_rate"] = {
                    str(tau): round(sum(1 for s in m["ooc_scores"] if s < tau) / max(1, n_ooc), 4)
                    for tau in taus}
                agg["corpus_actual"] = {"works": actual[0], "chunks": actual[1]}  # 实际检索语料口径（报告口径之外的真相）
                summary[key] = agg
                print(f"{key:28s} MRR(span)={agg['mrr_span']:.3f}  S@1={agg['success@1_span']:.3f}  "
                      f"S@5(span)={agg['success@5_span']:.3f}  S@5(work)={agg['success@5_work']:.3f}  "
                      f"goldCov@10={agg['gold_coverage@10']:.3f}")

    runs_dir = _eval_dir() / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out = runs_dir / f"run_{run_id}.json"
    out.write_text(json.dumps({
        "run_id": run_id, "timestamp": datetime.now().isoformat(),
        "corpus": corpus, "n_queries": len(queries),
        "n_human": n_human, "top_k": TOP_K,
        "summary": summary, "per_query": per_query,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已存: {out}")


if __name__ == "__main__":
    main()
