"""Comprehensive tests for VideoKB v0.3.0 consumption, editing, streaming QA, and static UI."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from videokb import config, db, embedder, llm, media_links, retrieve, server


def _fake_embed(texts: list[str], is_query: bool = False) -> np.ndarray:
    """Deterministic lightweight 512-d unit vectors based on character bigrams."""
    vecs = np.zeros((len(texts), 512), dtype=np.float32)
    for row_idx, txt in enumerate(texts):
        clean = txt.replace(embedder.QUERY_PREFIX, "")
        for i in range(max(1, len(clean) - 1)):
            bg = clean[i:i + 2]
            vecs[row_idx, hash(bg) % 512] += 1.0
        norm = np.linalg.norm(vecs[row_idx])
        if norm > 0:
            vecs[row_idx] /= norm
    return vecs


def _parse_sse_events(text: str) -> list[dict]:
    events = []
    for frame in re.split(r"\r?\n\r?\n", text.strip()):
        if not frame.strip():
            continue
        ev_name = "message"
        data_lines = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append({"event": ev_name, "data": json.loads("\n".join(data_lines))})
    return events


def _seed_sample_works(conn: sqlite3.Connection) -> tuple[int, int]:
    """Insert two completed works with chunks, notes, segments, and keyframes."""
    mp4_path = config.get_path("SOURCES_DIR") / "work1.mp4"
    mp4_path.write_bytes(b"fake-mp4-data")

    conn.execute(
        "INSERT INTO works (source_type, source_ref, file_path, title, author, duration_s, status, summary) "
        "VALUES ('url', ?, ?, ?, 'up1', 180.0, 'done', ?)",
        (
            "https://www.bilibili.com/video/BV1xx411c7mD?p=2",
            str(mp4_path),
            "Transformer注意力机制详解",
            json.dumps({
                "one_sentence": "拆解自注意力矩阵计算与缩放因子",
                "key_points": ["QKV点积缩放", "多头并行投影"],
                "tags": ["AI", "深度学习"],
            }, ensure_ascii=False),
        ),
    )
    w1 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

    conn.execute(
        "INSERT INTO works (source_type, source_ref, file_path, title, author, duration_s, status, summary) "
        "VALUES ('url', ?, '', ?, 'up2', 240.0, 'done', ?)",
        (
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "FastAPI异步流式接口实战",
            json.dumps({
                "one_sentence": "讲解SSE流式响应与协程并发",
                "key_points": ["StreamingResponse用法", "异步生成器"],
                "tags": ["Python", "后端"],
            }, ensure_ascii=False),
        ),
    )
    w2 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

    c1_text = "Transformer 使用 QKV 缩放点积注意力计算上下文相关性"
    c2_text = "FastAPI 通过 StreamingResponse 返回 text/event-stream 流式响应"
    v1 = _fake_embed([c1_text])[0]
    v2 = _fake_embed([c2_text])[0]

    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, ocr_text, visual_text, text, embedding) "
        "VALUES (?, 0, 25.0, 55.0, ?, 'Attention(Q,K,V)', '公式板书图', ?, ?)",
        (w1, c1_text, c1_text, embedder.to_blob(v1)),
    )
    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, ocr_text, visual_text, text, embedding) "
        "VALUES (?, 0, 40.0, 75.0, ?, '', '', ?, ?)",
        (w2, c2_text, c2_text, embedder.to_blob(v2)),
    )

    n1_vec = _fake_embed(["缩放点积注意力：除以根号dk防止梯度消失"])[0]
    n2_vec = _fake_embed(["SSE流式输出：使用StreamingResponse发送增量事件"])[0]
    conn.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?, 0, 28.0, ?, ?, ?)",
        (w1, "缩放点积注意力", "除以根号dk防止softmax饱和", embedder.to_blob(n1_vec)),
    )
    conn.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?, 0, 42.0, ?, ?, ?)",
        (w2, "SSE流式输出", "使用StreamingResponse发送增量事件", embedder.to_blob(n2_vec)),
    )

    conn.execute(
        "INSERT INTO segments (work_id, idx, start_s, end_s, text) VALUES (?, 0, 25.0, 55.0, ?)",
        (w1, c1_text),
    )

    kf_dir = config.get_path("ASSETS_DIR") / f"{w1:04d}"
    kf_dir.mkdir(parents=True, exist_ok=True)
    kf_path = kf_dir / "kf_001.jpg"
    kf_path.write_bytes(b"\xff\xd8\xff\xe0fake-jpg")
    conn.execute(
        "INSERT INTO keyframes (work_id, t_s, path, ocr_text, visual_desc) VALUES (?, 26.0, ?, 'QKV', '矩阵图')",
        (w1, str(kf_path)),
    )
    conn.execute(
        "INSERT INTO keyframes (work_id, t_s, path, ocr_text, visual_desc) VALUES (?, 60.0, ?, 'missing', '')",
        (w1, str(kf_dir / "missing.jpg")),
    )
    conn.commit()
    return w1, w2


def test_media_links_all_platforms_and_edge_cases():
    # Bilibili BV, av, b23.tv (keep query params, replace existing t, negative -> 0)
    assert (
        media_links.timestamped_external_url("https://www.bilibili.com/video/BV1xx411c7mD?p=2&t=99", 42.9)
        == "https://www.bilibili.com/video/BV1xx411c7mD?p=2&t=42"
    )
    assert (
        media_links.timestamped_external_url("https://www.bilibili.com/av170001", -5)
        == "https://www.bilibili.com/av170001?t=0"
    )
    assert (
        media_links.timestamped_external_url("https://b23.tv/abc123?from=share", 15.2)
        == "https://b23.tv/abc123?from=share&t=15"
    )

    # YouTube watch and youtu.be
    assert (
        media_links.timestamped_external_url("https://www.youtube.com/watch?v=abc123&list=PL1&t=5s", 88.7)
        == "https://www.youtube.com/watch?v=abc123&list=PL1&t=88s"
    )
    assert (
        media_links.timestamped_external_url("https://youtu.be/abc123?si=xyz", -10.5)
        == "https://youtu.be/abc123?si=xyz&t=0s"
    )

    # Other HTTP(S) unchanged, local files / invalid / special values
    assert media_links.timestamped_external_url("https://example.com/video.mp4?token=1", 30) == "https://example.com/video.mp4?token=1"
    assert media_links.timestamped_external_url("D:/videos/demo.mp4", 30) == ""
    assert media_links.timestamped_external_url("/tmp/demo.mp4", 30) == ""
    assert media_links.timestamped_external_url(None, 30) == ""
    assert media_links.timestamped_external_url("https://b23.tv/x", math.nan) == "https://b23.tv/x?t=0"
    assert media_links.timestamped_external_url("https://b23.tv/x", True) == "https://b23.tv/x?t=0"


def test_assets_endpoint_security_and_status_codes():
    assets_1 = config.get_path("ASSETS_DIR") / "0001"
    assets_1.mkdir(parents=True, exist_ok=True)
    (assets_1 / "kf_001.jpg").write_bytes(b"jpg-bytes")
    (assets_1 / "kf_002.webp").write_bytes(b"webp-bytes")
    (assets_1 / "secret.txt").write_text("no", encoding="utf-8")
    (config.get_path("ASSETS_DIR") / "outside.jpg").write_bytes(b"outside")

    with TestClient(server.app) as client:
        r_ok = client.get("/api/assets/1/kf_001.jpg")
        assert r_ok.status_code == 200
        assert r_ok.headers["content-type"] == "image/jpeg"
        assert r_ok.content == b"jpg-bytes"

        r_webp = client.get("/api/assets/1/kf_002.webp")
        assert r_webp.status_code == 200
        assert r_webp.headers["content-type"] == "image/webp"

        assert client.get("/api/assets/1/missing.jpg").status_code == 404

        for bad_path in (
            "/api/assets/1/secret.txt",
            "/api/assets/1/kf_001.json",
            "/api/assets/1/..%2Foutside.jpg",
            "/api/assets/1/..%5Coutside.jpg",
            "/api/assets/1/%2e%2e",
            "/api/assets/1/foo..bar.jpg",
            "/api/assets/1/sub/kf_001.jpg",
        ):
            r_bad = client.get(bad_path)
            assert r_bad.status_code == 403, f"Expected 403 for {bad_path}, got {r_bad.status_code}"


def test_works_detail_patch_and_notes_crud(monkeypatch):
    monkeypatch.setattr(embedder, "embed", _fake_embed)
    conn = db.connect()
    w1, w2 = _seed_sample_works(conn)
    # Also inject a keyframe pointing outside ASSETS_DIR to ensure url is ""
    outside_jpg = config.get_path("DATA_DIR") / "outside.jpg"
    outside_jpg.write_bytes(b"x")
    conn.execute(
        "INSERT INTO keyframes (work_id, t_s, path, ocr_text, visual_desc) VALUES (?, 90.0, ?, '', '')",
        (w1, str(outside_jpg)),
    )
    conn.commit()
    conn.close()

    with TestClient(server.app) as client:
        r_list = client.get("/api/works")
        assert r_list.status_code == 200
        by_id = {w["id"]: w for w in r_list.json()["works"]}
        assert by_id[w1]["tags"] == ["AI", "深度学习"]
        assert by_id[w1]["one_sentence"] == "拆解自注意力矩阵计算与缩放因子"
        assert by_id[w1]["has_local_media"] is True
        assert by_id[w1]["source_ref"].startswith("https://www.bilibili.com/")
        assert by_id[w1]["created_at"]
        assert by_id[w2]["has_local_media"] is False

        assert client.get("/api/works/99999").status_code == 404

        r_detail = client.get(f"/api/works/{w1}")
        assert r_detail.status_code == 200
        det = r_detail.json()
        assert det["work"]["id"] == w1
        assert det["work"]["has_local_media"] is True
        assert det["work"]["chunks"] == 1
        assert det["work"]["keyframes"] == 3
        assert det["work"]["notes"] == 1
        assert det["notes"][0]["external_url"] == "https://www.bilibili.com/video/BV1xx411c7mD?p=2&t=28"
        assert len(det["segments"]) == 1
        assert det["keyframes"][0]["url"] == f"/api/assets/{w1}/kf_001.jpg"
        assert det["keyframes"][1]["url"] == ""
        assert det["keyframes"][2]["url"] == ""

        # PATCH work title + tags (preserve one_sentence/key_points, dedup, max 20)
        too_many_tags = [f"t{i}" for i in range(25)] + ["t0", "  ", "t1"]
        r_patch = client.patch(f"/api/works/{w1}", json={"title": "  新标题：注意力机制  ", "tags": too_many_tags})
        assert r_patch.status_code == 200
        patched_w = r_patch.json()["work"]
        assert patched_w["title"] == "新标题：注意力机制"
        assert len(patched_w["summary"]["tags"]) == 20
        assert patched_w["summary"]["one_sentence"] == "拆解自注意力矩阵计算与缩放因子"
        assert patched_w["summary"]["key_points"] == ["QKV点积缩放", "多头并行投影"]

        assert client.patch(f"/api/works/{w1}", json={"title": "datetime('now')"}).status_code == 200
        c_lit = db.connect()
        assert c_lit.execute("SELECT title FROM works WHERE id=?", (w1,)).fetchone()[0] == "datetime('now')"
        with pytest.raises(ValueError, match="非法 works 更新字段"):
            db.touch(c_lit, w1, nonexistent_col="x")
        c_lit.close()

        # Restore original patched title and verify >300 chars rejected
        assert client.patch(f"/api/works/{w1}", json={"title": "新标题：注意力机制"}).status_code == 200
        assert client.patch("/api/works/99999", json={"title": "x"}).status_code == 404
        for bad_body in (
            {},
            {"title": "   "},
            {"title": "a" * 301},
            {"title": 123},
            {"tags": "not-a-list"},
            {"tags": [123]},
        ):
            assert client.patch(f"/api/works/{w1}", json=bad_body).status_code == 400

        # Notes CRUD
        assert client.post("/api/works/99999/notes", json={"point": "abc"}).status_code == 404
        for bad_note in (
            {"point": "   ", "t_s": 10},
            {"point": 123, "t_s": 10},
            {"point": "ok", "t_s": None},
            {"point": "ok", "t_s": -1},
            {"point": "ok", "t_s": True},
            {"point": "ok", "t_s": 999.0},
        ):
            assert client.post(f"/api/works/{w1}/notes", json=bad_note).status_code == 400

        r_add_default_t = client.post(f"/api/works/{w1}/notes", json={"point": "默认时间要点"})
        assert r_add_default_t.status_code == 200
        assert r_add_default_t.json()["note"]["t_s"] == 0.0
        assert client.delete(f"/api/notes/{r_add_default_t.json()['note']['id']}").status_code == 200

        r_add = client.post(f"/api/works/{w1}/notes", json={
            "point": "  手动笔记要点  ",
            "detail": "  手动细节说明  ",
            "t_s": 50.0,
        })
        assert r_add.status_code == 200
        note_obj = r_add.json()["note"]
        assert note_obj["point"] == "手动笔记要点"
        assert note_obj["external_url"] == "https://www.bilibili.com/video/BV1xx411c7mD?p=2&t=50"

        # Embedding failure degrades gracefully to NULL
        def fail_embed(*_a, **_kw):
            raise RuntimeError("embedder unavailable")

        monkeypatch.setattr(embedder, "embed", fail_embed)
        r_add_no_emb = client.post(f"/api/works/{w1}/notes", json={"point": "无向量笔记", "t_s": 12.0})
        assert r_add_no_emb.status_code == 200
        no_emb_id = r_add_no_emb.json()["note"]["id"]
        c_check = db.connect()
        assert c_check.execute("SELECT embedding FROM notes WHERE id=?", (no_emb_id,)).fetchone()[0] is None
        c_check.close()

        # Restore embedder and PATCH note
        monkeypatch.setattr(embedder, "embed", _fake_embed)
        r_npatch = client.patch(f"/api/notes/{no_emb_id}", json={"point": "刷新向量要点", "t_s": 15.0})
        assert r_npatch.status_code == 200
        assert r_npatch.json()["note"]["point"] == "刷新向量要点"
        c_check2 = db.connect()
        assert c_check2.execute("SELECT length(embedding) FROM notes WHERE id=?", (no_emb_id,)).fetchone()[0] == 2048
        c_check2.close()

        assert client.patch("/api/notes/99999", json={"point": "x"}).status_code == 404
        assert client.patch(f"/api/notes/{no_emb_id}", json={"point": ""}).status_code == 400
        assert client.patch(f"/api/notes/{no_emb_id}", json={"t_s": None}).status_code == 400
        assert client.patch(f"/api/notes/{no_emb_id}", json={"t_s": 999.0}).status_code == 400

        assert client.delete(f"/api/notes/{no_emb_id}").status_code == 200
        assert client.delete(f"/api/notes/{no_emb_id}").status_code == 404


def test_concurrent_create_notes_and_embedder_lock(monkeypatch):
    monkeypatch.setattr(embedder, "embed", _fake_embed)
    conn = db.connect()
    w1, _w2 = _seed_sample_works(conn)
    conn.close()

    with TestClient(server.app) as client:
        def create_one(i: int):
            return client.post(
                f"/api/works/{w1}/notes",
                json={"point": f"并发卡片 {i}", "detail": f"细节 {i}", "t_s": float(i)},
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            responses = list(pool.map(create_one, range(6)))

        assert all(r.status_code == 200 for r in responses), [r.text for r in responses]
        created = [r.json()["note"] for r in responses]
        assert len({n["id"] for n in created}) == 6
        assert len({n["idx"] for n in created}) == 6

    # Verify embedder.get_model() double-checked locking instantiates once
    init_calls = 0

    class FakeTextEmbedding:
        def __init__(self, model_name, cache_dir):
            nonlocal init_calls
            init_calls += 1

    fake_mod = types.ModuleType("fastembed")
    fake_mod.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_mod)
    monkeypatch.setattr(embedder, "_model", None)
    monkeypatch.setattr(embedder, "_model_key", None)

    with ThreadPoolExecutor(max_workers=6) as pool:
        models = list(pool.map(lambda _i: embedder.get_model(), range(6)))
    assert init_calls == 1
    assert len({id(m) for m in models}) == 1


def test_scoped_search_evidence_types_and_eval_db_compat(monkeypatch):
    monkeypatch.setattr(embedder, "embed", _fake_embed)
    conn = db.connect()
    w1, w2 = _seed_sample_works(conn)

    hits_all = retrieve.search("Transformer FastAPI 流式注意力", top_k=10, conn=conn)
    assert {h["work_id"] for h in hits_all} == {w1, w2}
    h1 = next(h for h in hits_all if h["work_id"] == w1)
    assert h1["evidence_types"] == ["asr", "ocr", "visual"]
    assert h1["external_url"] == "https://www.bilibili.com/video/BV1xx411c7mD?p=2&t=25"
    assert h1["has_local_media"] is True

    h2 = next(h for h in hits_all if h["work_id"] == w2)
    assert h2["evidence_types"] == ["asr"]
    assert h2["external_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=40s"
    assert h2["has_local_media"] is False

    # Filter by work_ids only
    hits_w2 = retrieve.search("Transformer FastAPI 流式注意力", work_ids=[w2], conn=conn)
    assert [h["work_id"] for h in hits_w2] == [w2]

    # Filter by tags only
    hits_ai = retrieve.search("Transformer FastAPI 流式注意力", tags=["AI"], conn=conn)
    assert [h["work_id"] for h in hits_ai] == [w1]

    # Intersection of work_ids & tags -> empty returns [] cleanly
    assert retrieve.search("Transformer", work_ids=[w2], tags=["AI"], conn=conn) == []
    assert retrieve.search("Transformer", work_ids=[], conn=conn) == []
    assert retrieve.search("Transformer", tags=[], conn=conn) == []
    assert retrieve.search("Transformer", tags=["  ", ""], conn=conn) == []
    assert retrieve.search("Transformer", tags=["不存在标签"], conn=conn) == []

    # search_notes scoping + external_url
    notes_py = retrieve.search_notes("SSE 流式", tags=["Python"], conn=conn)
    assert len(notes_py) == 1
    assert notes_py[0]["work_id"] == w2
    assert notes_py[0]["external_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s"
    assert notes_py[0]["has_local_media"] is False
    assert retrieve.search_notes("SSE 流式", work_ids=[w1], tags=["Python"], conn=conn) == []
    assert retrieve.search_notes("SSE 流式", tags=[], conn=conn) == []
    assert retrieve.search_notes("SSE 流式", tags=["  "], conn=conn) == []
    conn.close()

    # Minimal eval DB compatibility (works table has no summary/source_type/file_path)
    ev = sqlite3.connect(":memory:")
    ev.row_factory = sqlite3.Row
    ev.executescript("""
        CREATE TABLE works (id INTEGER PRIMARY KEY, status TEXT, title TEXT, source_ref TEXT, duration_s REAL);
        CREATE TABLE chunks (work_id INTEGER, idx INTEGER, start_s REAL, end_s REAL,
                             asr_text TEXT, ocr_text TEXT, visual_text TEXT, text TEXT, embedding BLOB);
    """)
    ev.execute("INSERT INTO works VALUES (1, 'done', 'EvalTitle', 'https://b23.tv/eval', 60.0)")
    vec = _fake_embed(["Eval chunk text"])[0]
    ev.execute(
        "INSERT INTO chunks VALUES (1, 0, 5.0, 20.0, 'Eval chunk text', '', '', 'Eval chunk text', ?)",
        (embedder.to_blob(vec),),
    )
    ev_hits = retrieve.search("Eval chunk text", conn=ev)
    assert len(ev_hits) == 1
    assert ev_hits[0]["has_local_media"] is False
    assert ev_hits[0]["evidence_types"] == ["asr"]
    ev.close()


def test_llm_chat_stream_and_error_handling(monkeypatch):
    recorded_trust_env: list[bool] = []
    recorded_bodies: list[dict] = []

    class FakeStreamResp:
        def __init__(self, status_code: int, lines: list[str], err_body: bytes = b"") -> None:
            self.status_code = status_code
            self._lines = lines
            self._err_body = err_body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return self._err_body

        def iter_lines(self):
            yield from self._lines

    class FakeStreamClient:
        def __init__(self, *, timeout, trust_env=True, resp: FakeStreamResp) -> None:
            recorded_trust_env.append(trust_env)
            self._resp = resp

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            recorded_bodies.append({"method": method, "url": url, "json": json})
            return self._resp

    local_cfg = {
        **config.load_settings(),
        "text_base_url": "http://127.0.0.1:11434/v1",
        "text_model": "qwen2.5",
    }
    ok_resp = FakeStreamResp(
        200,
        [
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            "",
            'data: {"choices":[{"delta":{"content":"第一段"}}]}',
            'data: {"choices":[{"delta":{"content":""}}]}',
            'data: {"choices":[{"delta":{"content":"第二段"}}]}',
            "data: [DONE]",
            'data: {"choices":[{"delta":{"content":"不应输出"}}]}',
        ],
    )
    monkeypatch.setattr(
        llm,
        "_make_client",
        lambda timeout, local: FakeStreamClient(timeout=timeout, trust_env=not local, resp=ok_resp),
    )

    chunks = list(llm.chat_stream("text", [{"role": "user", "content": "hi"}], settings=local_cfg))
    assert chunks == ["第一段", "第二段"]
    assert recorded_trust_env == [False]
    assert recorded_bodies[0]["json"]["stream"] is True

    bad_resp = FakeStreamResp(401, [], b"Unauthorized")
    monkeypatch.setattr(
        llm,
        "_make_client",
        lambda timeout, local: FakeStreamClient(timeout=timeout, trust_env=not local, resp=bad_resp),
    )
    with pytest.raises(RuntimeError, match="HTTP 401"):
        list(llm.chat_stream("text", [{"role": "user", "content": "hi"}], settings=local_cfg))

    # HTTP 200 SSE stream carrying embedded {"error": ...} must raise RuntimeError
    embedded_err_resp = FakeStreamResp(
        200,
        ['data: {"error":{"message":"rate limit exceeded","code":429}}'],
    )
    monkeypatch.setattr(
        llm,
        "_make_client",
        lambda timeout, local: FakeStreamClient(
            timeout=timeout, trust_env=not local, resp=embedded_err_resp
        ),
    )
    with pytest.raises(RuntimeError, match="rate limit exceeded"):
        list(llm.chat_stream("text", [{"role": "user", "content": "hi"}], settings=local_cfg))

    # HTTP 200 empty [DONE] stream must raise RuntimeError
    empty_done_resp = FakeStreamResp(
        200,
        ['data: {"choices":[{"delta":{"role":"assistant"}}]}', "data: [DONE]"],
    )
    monkeypatch.setattr(
        llm,
        "_make_client",
        lambda timeout, local: FakeStreamClient(
            timeout=timeout, trust_env=not local, resp=empty_done_resp
        ),
    )
    with pytest.raises(RuntimeError, match="未返回有效内容"):
        list(llm.chat_stream("text", [{"role": "user", "content": "hi"}], settings=local_cfg))

    # HTTP 200 truncated stream without [DONE] or finish_reason must raise RuntimeError
    truncated_resp = FakeStreamResp(
        200,
        ['data: {"choices":[{"delta":{"content":"半截内容"}}]}'],
    )
    monkeypatch.setattr(
        llm,
        "_make_client",
        lambda timeout, local: FakeStreamClient(
            timeout=timeout, trust_env=not local, resp=truncated_resp
        ),
    )
    with pytest.raises(RuntimeError, match="意外中断"):
        list(llm.chat_stream("text", [{"role": "user", "content": "hi"}], settings=local_cfg))

    # HTTP 200 stream with finish_reason="stop" (without [DONE]) succeeds
    finish_reason_resp = FakeStreamResp(
        200,
        [
            'data: {"choices":[{"delta":{"content":"完整回答"},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        ],
    )
    monkeypatch.setattr(
        llm,
        "_make_client",
        lambda timeout, local: FakeStreamClient(
            timeout=timeout, trust_env=not local, resp=finish_reason_resp
        ),
    )
    assert list(llm.chat_stream("text", [{"role": "user", "content": "hi"}], settings=local_cfg)) == ["完整回答"]


def test_ask_stream_zerokey_mocked_llm_history_and_queries(monkeypatch):
    monkeypatch.setattr(embedder, "embed", _fake_embed)
    conn = db.connect()
    w1, _w2 = _seed_sample_works(conn)
    conn.close()

    with TestClient(server.app) as client:
        # 1) Zero-Key streaming
        r_zk = client.post("/api/ask/stream", json={
            "question": "Transformer缩放点积注意力怎么计算",
            "work_ids": [w1],
        })
        assert r_zk.status_code == 200
        assert r_zk.headers["content-type"].startswith("text/event-stream")
        evs_zk = _parse_sse_events(r_zk.text)
        assert evs_zk[0]["event"] == "context"
        assert evs_zk[0]["data"]["mode"] == "zero_key"
        assert len(evs_zk[0]["data"]["hits"]) == 1
        assert evs_zk[0]["data"]["hits"][0]["evidence_types"] == ["asr", "ocr", "visual"]
        assert any(e["event"] == "delta" for e in evs_zk)
        assert evs_zk[-1]["event"] == "done"
        assert evs_zk[-1]["data"]["mode"] == "zero_key"
        q1_id = evs_zk[-1]["data"]["query_id"]
        assert isinstance(q1_id, int)

        # 2) Rejected / OOC streaming
        r_rej = client.post("/api/ask/stream", json={"question": "古罗马建筑排水系统设计"})
        assert r_rej.status_code == 200
        evs_rej = _parse_sse_events(r_rej.text)
        assert [e["event"] for e in evs_rej] == ["context", "delta", "done"]
        assert evs_rej[0]["data"]["mode"] == "rejected"

        # 3) Mocked LLM streaming + 3-turn history truncation + short follow-up query expansion
        monkeypatch.setenv("TEXT_BASE_URL", "http://127.0.0.1:11434/v1")
        monkeypatch.setenv("TEXT_MODEL", "qwen2.5")

        orig_chat_stream = llm.chat_stream
        captured_messages: list[list[dict]] = []

        def fake_chat_stream(kind, messages, **_kwargs):
            captured_messages.append(messages)
            yield "主要通过 "
            yield "QKV 缩放点积 [Transformer注意力机制详解 00:25]"

        monkeypatch.setattr(llm, "chat_stream", fake_chat_stream)

        long_history = [
            {"role": "user", "content": "第1轮问题"},
            {"role": "assistant", "content": "第1轮回答"},
            {"role": "user", "content": "第2轮问题"},
            {"role": "assistant", "content": "第2轮回答"},
            {"role": "user", "content": "第3轮问题"},
            {"role": "assistant", "content": "第3轮回答"},
            {"role": "user", "content": "Transformer 使用 QKV 缩放点积注意力计算上下文相关性"},
            {"role": "assistant", "content": "使用了 QKV 计算。"},
        ]
        # Short follow-up (<= 15 chars) joins with last user turn for recall
        r_llm = client.post("/api/ask/stream", json={
            "question": "具体怎么算？",
            "history": long_history,
        })
        assert r_llm.status_code == 200
        evs_llm = _parse_sse_events(r_llm.text)
        assert evs_llm[0]["event"] == "context"
        assert evs_llm[0]["data"]["mode"] == "llm"
        deltas = [e["data"]["text"] for e in evs_llm if e["event"] == "delta"]
        assert deltas == ["主要通过 ", "QKV 缩放点积 [Transformer注意力机制详解 00:25]"]
        assert evs_llm[-1]["event"] == "done"
        assert "[Transformer注意力机制详解 00:25]" in evs_llm[-1]["data"]["answer"]

        sent_contents = [m["content"] for m in captured_messages[0]]
        assert not any("第1轮问题" in c for c in sent_contents)
        assert any("第2轮问题" in c for c in sent_contents)
        assert any("Transformer 使用 QKV 缩放点积注意力计算上下文相关性" in c for c in sent_contents)

        # 4) Stream error (including HTTP 200 SSE embedded error) yields error event & does not save empty answer
        def broken_stream(*_a, **_kw):
            raise RuntimeError("upstream stream timeout")
            yield ""  # pragma: no cover

        monkeypatch.setattr(llm, "chat_stream", broken_stream)
        c_before = db.connect()
        q_count_before = c_before.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
        c_before.close()

        r_err = client.post("/api/ask/stream", json={"question": "Transformer缩放点积注意力"})
        assert r_err.status_code == 200
        evs_err = _parse_sse_events(r_err.text)
        assert evs_err[0]["event"] == "context"
        assert evs_err[-1]["event"] == "error"
        assert "upstream stream timeout" in evs_err[-1]["data"]["message"]

        c_after = db.connect()
        q_count_after = c_after.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
        c_after.close()
        assert q_count_after == q_count_before

        # 4b) Truncated / empty SSE via real llm.chat_stream path emits error & does not save to queries
        class _MiniStreamResp:
            def __init__(self, lines):
                self.status_code = 200
                self._lines = lines

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_lines(self):
                yield from self._lines

        class _MiniStreamClient:
            def __init__(self, lines):
                self._lines = lines

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, *_a, **_kw):
                return _MiniStreamResp(self._lines)

        monkeypatch.setattr(llm, "chat_stream", orig_chat_stream)

        for bad_sse_lines, expected_err in (
            (['data: {"choices":[{"delta":{"content":"半截"}}]}'], "意外中断"),
            (['data: {"choices":[{"delta":{"role":"assistant"}}]}', "data: [DONE]"], "未返回有效内容"),
        ):
            monkeypatch.setattr(
                llm,
                "_make_client",
                lambda timeout, local, _lines=bad_sse_lines: _MiniStreamClient(_lines),
            )
            r_sse_err = client.post("/api/ask/stream", json={"question": "Transformer缩放点积注意力"})
            assert r_sse_err.status_code == 200
            evs_sse_err = _parse_sse_events(r_sse_err.text)
            assert evs_sse_err[-1]["event"] == "error"
            assert expected_err in evs_sse_err[-1]["data"]["message"]
            c_chk = db.connect()
            assert c_chk.execute("SELECT COUNT(*) FROM queries").fetchone()[0] == q_count_after
            c_chk.close()

        # 5) Query history endpoints + empty tags=[] rejection
        r_empty_tags = client.post("/api/ask/stream", json={"question": "Transformer注意力", "tags": []})
        assert r_empty_tags.status_code == 200
        assert _parse_sse_events(r_empty_tags.text)[0]["data"]["mode"] == "rejected"

        assert client.get("/api/queries?limit=0").status_code == 400
        assert client.get("/api/queries?limit=101").status_code == 400

        r_q = client.get("/api/queries?limit=10")
        assert r_q.status_code == 200
        queries = r_q.json()["queries"]
        assert len(queries) >= 3
        assert queries[0]["id"] > queries[-1]["id"]

        assert client.delete(f"/api/queries/{q1_id}").status_code == 200
        assert client.delete(f"/api/queries/{q1_id}").status_code == 404


def test_ask_search_reject_boolean_work_ids_and_logs_bounds():
    with TestClient(server.app) as client:
        for ep in ("/api/ask", "/api/ask/stream", "/api/search"):
            r_true = client.post(ep, json={"question": "Transformer", "work_ids": [True]})
            assert r_true.status_code == 422, f"Expected 422 for {ep} with [True]"
            r_false = client.post(ep, json={"question": "Transformer", "work_ids": [False]})
            assert r_false.status_code == 422, f"Expected 422 for {ep} with [False]"

        assert client.get("/api/logs?n=0").status_code == 400
        assert client.get("/api/logs?n=2001").status_code == 400
        r_logs = client.get("/api/logs?n=10")
        assert r_logs.status_code == 200
        assert "log_name" in r_logs.json()


def _find_real_node() -> str | None:
    found_exe = shutil.which("node.exe")
    if found_exe:
        return found_exe
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidate = Path(local_app) / "nodejs" / "node.exe"
        if candidate.is_file():
            return str(candidate)
    prog_files = os.environ.get("ProgramFiles", "")
    if prog_files:
        candidate = Path(prog_files) / "nodejs" / "node.exe"
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("node")
    if found and (os.name != "nt" or found.lower().endswith(".exe")):
        return found
    return None


def test_media_mime_types_by_extension():
    sources = config.get_path("SOURCES_DIR")
    webm = sources / "clip.webm"
    webm.write_bytes(b"webm")
    mkv = sources / "clip.mkv"
    mkv.write_bytes(b"mkv")

    conn = db.connect()
    conn.execute(
        "INSERT INTO works (source_type, source_ref, file_path, status) VALUES ('url', 'w1', ?, 'done')",
        (str(webm),),
    )
    id_webm = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.execute(
        "INSERT INTO works (source_type, source_ref, file_path, status) VALUES ('url', 'w2', ?, 'done')",
        (str(mkv),),
    )
    id_mkv = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.commit()
    conn.close()

    with TestClient(server.app) as client:
        rw = client.get(f"/api/media/{id_webm}")
        assert rw.status_code == 200
        assert rw.headers["content-type"].startswith("video/webm")

        rm = client.get(f"/api/media/{id_mkv}")
        assert rm.status_code == 200
        assert rm.headers["content-type"].startswith("video/x-matroska")


def test_static_frontend_bundle_integrity(tmp_path):
    root = Path(__file__).resolve().parents[1]
    static_dir = root / "videokb" / "static"
    for fname in (
        "index.html",
        "app.js",
        "styles.css",
        "vue.esm-browser.prod.js",
        "tailwind.js",
        "annotate.html",
    ):
        p = static_dir / fname
        assert p.is_file(), f"Missing static file: {p}"
        assert p.stat().st_size > 0

    req_first = (root / "requirements.txt").read_text(encoding="utf-8").splitlines()[0]
    assert "v0.2.0" not in req_first

    index_text = (static_dir / "index.html").read_text(encoding="utf-8")
    app_text = (static_dir / "app.js").read_text(encoding="utf-8")
    styles_text = (static_dir / "styles.css").read_text(encoding="utf-8")
    ann_text = (static_dir / "annotate.html").read_text(encoding="utf-8")

    for combined in (index_text, app_text, styles_text):
        assert "v-html" not in combined
        assert "innerHTML" not in combined
        assert "\u2014" not in combined  # Zero em-dash in UI files

    for html_name, html_txt in (("index.html", index_text), ("annotate.html", ann_text)):
        for m in re.finditer(r"<button\b[^>]*>", html_txt, re.DOTALL):
            assert "active:" in m.group(0), f"Button missing active: in {html_name}: {m.group(0)}"

    assert "isComposing" in index_text
    assert "data/videokb.log" not in index_text
    assert "retryLocalPlayback" in index_text
    assert "retryLocalPlayback" in app_text
    assert "drawerReqSeq" in app_text
    assert "large-v3-turbo" in app_text
    assert "openExportModal" in index_text
    assert "parseHashTarget" in app_text
    assert "prompt(" not in app_text
    assert "/static/app.js" in index_text
    assert "/static/styles.css" in index_text
    assert "/static/vue.esm-browser.prod.js" in app_text
    assert "/api/ask/stream" in app_text

    node_exe = _find_real_node()
    if node_exe:
        for js_name in ("app.js", "vue.esm-browser.prod.js"):
            res = subprocess.run(
                [node_exe, "--check", str(static_dir / js_name)],
                check=False,
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, f"node --check failed on {js_name}: {res.stderr}"

        # Run real Node behavioral tests on app.js pure functions
        vue_uri = (static_dir / "vue.esm-browser.prod.js").resolve().as_uri()
        testable_app = tmp_path / "app_testable.mjs"
        testable_app.write_text(
            app_text.replace("'/static/vue.esm-browser.prod.js'", json.dumps(vue_uri)),
            encoding="utf-8",
        )
        runner = tmp_path / "run_app_checks.mjs"
        runner.write_text(
            f"""
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {{ compile }} from {json.dumps(vue_uri)};
import {{
  buildExternalUrl,
  matchCandidateWork,
  parseAnswerSegments,
  parseHashTarget,
  selectPairedHistory,
}} from {json.dumps(testable_app.resolve().as_uri())};

// 0) Real Vue 3 template compilation check on index.html #app (catches JS syntax errors in v-on/v-bind)
const htmlRaw = fs.readFileSync({json.dumps(str((static_dir / "index.html").resolve()))}, 'utf8');
const appStart = htmlRaw.indexOf('<div id="app"');
const scriptStart = htmlRaw.indexOf('<script type="module"', appStart);
assert.ok(appStart >= 0 && scriptStart > appStart, 'index.html #app block not found');
const appTemplate = htmlRaw.slice(appStart, scriptStart);
const decodeEntities = (raw) => raw
  .replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>')
  .replace(/&quot;/g, '"').replace(/&#10;/g, '\\n');
const renderFn = compile(appTemplate, {{ decodeEntities }});
assert.equal(typeof renderFn, 'function');

// 1) Balanced brackets & recalled title citation parsing
const seg1 = parseAnswerSegments(
  '结论 [【合集】Transformer [第1讲] 详解 00:40] 与 [[2025] Python 教程 00:15]',
  [{{ work_id: 10, title: '【合集】Transformer [第1讲] 详解', start_s: 40 }}],
  [{{ work_id: 11, title: '[2025] Python 教程', t_s: 15 }}],
);
const cites1 = seg1.filter((s) => s.type === 'cite');
assert.equal(cites1.length, 2);
assert.equal(cites1[0].title, '【合集】Transformer [第1讲] 详解');
assert.equal(cites1[0].t_s, 40);
assert.equal(cites1[0].workId, 10);
assert.equal(cites1[1].title, '[2025] Python 教程');
assert.equal(cites1[1].t_s, 15);
assert.equal(cites1[1].workId, 11);

// Without recalled hits/cards (pure balanced bracket fallback + unbalanced title with hits)
const segNoHint = parseAnswerSegments(
  '纯文本 [【合集】Transformer [第1讲] 详解 00:40] 和 [[2025] Python 教程 00:15]',
  [],
  [],
);
const citesNoHint = segNoHint.filter((s) => s.type === 'cite');
assert.equal(citesNoHint.length, 2);
assert.equal(citesNoHint[0].title, '【合集】Transformer [第1讲] 详解');
assert.equal(citesNoHint[0].t_s, 40);
assert.equal(citesNoHint[1].title, '[2025] Python 教程');
assert.equal(citesNoHint[1].t_s, 15);

const segUnbalancedTitle = parseAnswerSegments(
  '参见 [课程 [Part1 00:10]',
  [{{ work_id: 22, title: '课程 [Part1', start_s: 10 }}],
  [],
);
assert.equal(segUnbalancedTitle.filter((s) => s.type === 'cite')[0].workId, 22);

// Normal title + bare timestamp + unpaired bracket protection
const seg2 = parseAnswerSegments(
  '普通 [括号文本] 与 [未闭合说明 [普通标题 01:23] 以及 [01:23]',
  [{{ work_id: 5, title: '普通标题', start_s: 83 }}],
  [],
);
const cites2 = seg2.filter((s) => s.type === 'cite');
assert.equal(cites2.length, 2);
assert.equal(cites2[0].label, '[普通标题 01:23]');
assert.equal(cites2[0].t_s, 83);
assert.equal(cites2[0].workId, 5);
assert.equal(cites2[1].label, '[01:23]');
assert.equal(cites2[1].workId, 5);

// 2) Exact priority beats candidate prefix match (candidate 'Python进阶教程' vs worksList exact 'Python')
const matched = matchCandidateWork(
  'Python',
  10,
  [{{ work_id: 2, title: 'Python进阶教程', start_s: 10 }}],
  [],
  [{{ id: 2, title: 'Python进阶教程' }}, {{ id: 1, title: 'Python' }}],
);
assert.equal(matched.workId, 1);

// 2b) Cross-line citation must NOT match
const crossLine = parseAnswerSegments(
  '[Python\\n00:15]',
  [{{ work_id: 1, title: 'Python', start_s: 15 }}],
  [],
);
assert.equal(crossLine.filter((s) => s.type === 'cite').length, 0);

// 2c) Linear O(N) performance on 50,000 unpaired '[' before a valid citation (< 50ms)
const stressInput = '['.repeat(50000) + ' [Python 00:15]';
const t0 = performance.now();
const stressRes = parseAnswerSegments(
  stressInput,
  [{{ work_id: 1, title: 'Python', start_s: 15 }}],
  [],
);
const elapsedMs = performance.now() - t0;
assert.ok(elapsedMs < 50, `parseAnswerSegments took too long: ${{elapsedMs}}ms`);
const stressCites = stressRes.filter((s) => s.type === 'cite');
assert.equal(stressCites.length, 1);
assert.equal(stressCites[0].workId, 1);
assert.equal(stressCites[0].t_s, 15);

// 3) buildExternalUrl rejects Infinity/NaN/bool
assert.equal(buildExternalUrl('https://b23.tv/abc', Infinity), 'https://b23.tv/abc?t=0');
assert.equal(buildExternalUrl('https://b23.tv/abc', Number.NaN), 'https://b23.tv/abc?t=0');
assert.equal(buildExternalUrl('https://b23.tv/abc', -3), 'https://b23.tv/abc?t=0');
assert.equal(buildExternalUrl('https://youtu.be/xyz', true), 'https://youtu.be/xyz?t=0s');

// 4) selectPairedHistory excludes failed/aborted user turns
const hist = selectPairedHistory([
  {{ role: 'user', answer: '成功提问1', failed: false }},
  {{ role: 'assistant', answer: '成功回答1', streaming: false, error: '', aborted: false }},
  {{ role: 'user', answer: '失败提问2', failed: true }},
  {{ role: 'assistant', answer: '', streaming: false, error: 'HTTP 500', aborted: false }},
  {{ role: 'user', answer: '中断提问3', failed: true }},
  {{ role: 'assistant', answer: '半截', streaming: false, error: '', aborted: true }},
]);
assert.deepEqual(hist, [
  {{ role: 'user', content: '成功提问1' }},
  {{ role: 'assistant', content: '成功回答1' }},
]);

// 5) parseHashTarget (#work=<id>&t=<sec>) strict parsing & XSS/negative filtering
assert.deepEqual(parseHashTarget('#work=12&t=85'), {{ workId: 12, t_s: 85 }});
assert.deepEqual(parseHashTarget('#work=12&t=85.5'), {{ workId: 12, t_s: 85.5 }});
assert.deepEqual(parseHashTarget('#work=12'), {{ workId: 12, t_s: 0 }});
assert.deepEqual(parseHashTarget('#t=42&work=7'), {{ workId: 7, t_s: 42 }});
for (const badHash of [
  '',
  '#sec-ask',
  '#work=0&t=10',
  '#work=-5&t=10',
  '#work=12&t=-5',
  '#work=12&t=NaN',
  '#work=12&t=Infinity',
  '#work=12&t=1e500',
  '#work=12abc&t=10',
  '#work=12&t=10;alert(1)',
  '#work=12<script>alert(1)</script>',
  '#work=<img/onerror=alert(1)>',
  '#work=1&work=2&t=3',
  '#work=1&t=3&t=4',
]) {{
  assert.equal(parseHashTarget(badHash), null, `Expected null for ${{badHash}}`);
}}
console.log('NODE_APP_CHECKS_OK');
""",
            encoding="utf-8",
        )
        res_js = subprocess.run(
            [node_exe, str(runner)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res_js.returncode == 0, f"Node behavior test failed: {res_js.stderr}\n{res_js.stdout}"
        assert "NODE_APP_CHECKS_OK" in res_js.stdout
