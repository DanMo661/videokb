"""FastAPI endpoint, security boundary, HTTP Range, export, and UI tests."""
from __future__ import annotations

import json
import logging

import numpy as np
from fastapi.testclient import TestClient

from videokb import __version__, config, db, embedder, export_obsidian, retrieve, server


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


def test_health_and_settings_endpoints(monkeypatch):
    monkeypatch.setenv("WHISPER_MODEL", "small")
    with TestClient(server.app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["version"] == __version__
        assert body["mode"] == "zero_key"
        assert body["db"]["works"] == 0

        r_put = client.put("/api/settings", json={
            "text_base_url": "https://api.example.com/v1",
            "text_api_key": "sk-live-9876543210",
            "text_model": "gpt-4o-mini",
            "export_dir": "",
        })
        assert r_put.status_code == 200
        put_data = r_put.json()
        assert put_data["settings"]["text_api_key"] == "sk-****3210"
        assert put_data["settings"]["export_dir"] == str(config.get_path("EXPORT_DIR"))
        assert put_data["text_configured"] is True
        assert "whisper_model" in put_data["env_overridden"]

        r_get = client.get("/api/settings")
        assert r_get.status_code == 200
        assert r_get.json()["settings"]["text_api_key"] == "sk-****3210"
        assert "whisper_model" in r_get.json()["env_overridden"]

        r_put2 = client.put("/api/settings", json={
            "text_api_key": "sk-****3210",
            "whisper_model": "tiny",
        })
        assert r_put2.status_code == 200
        # env var still takes precedence over settings.json
        assert r_put2.json()["settings"]["whisper_model"] == "small"

        r_health2 = client.get("/api/health")
        assert r_health2.json()["mode"] == "hybrid"

        for bad_patch in (
            {"embed_mode": "bad"},
            {"whisper_model": "nonexistent_whisper"},
            {"text_model": ["bad"]},
            {"text_model": True},
        ):
            r_bad = client.put("/api/settings", json=bad_patch)
            assert r_bad.status_code == 400


def test_submit_url_validation_and_douyin_dedup():
    with TestClient(server.app) as client:
        for bad_url in (
            "http://:80/a.mp4",
            "https://[invalid/a.mp4",
            "http://example.com:99999/a.mp4",
        ):
            r = client.post("/api/submit", json={"text": bad_url})
            assert r.status_code == 400
            assert r.json()["ok"] is False

        conn = db.connect()
        assert conn.execute("SELECT COUNT(*) FROM works").fetchone()[0] == 0
        conn.close()

        dy_url = "https://www.douyin.com/video/7000000000000000001"
        r1 = client.post("/api/submit", json={"text": f"测试标题 {dy_url}"})
        assert r1.status_code == 200
        assert r1.json()["douyin"] == 1
        assert r1.json()["skipped"] == 0

        r2 = client.post("/api/submit", json={"text": f"测试标题 {dy_url}"})
        assert r2.status_code == 400
        assert r2.json()["skipped"] == 1


def test_media_security_and_http_range(tmp_path):
    outside_mp4 = tmp_path / "outside.mp4"
    outside_mp4.write_bytes(b"0123456789")
    bad_ext = tmp_path / "secret.json"
    bad_ext.write_text("{}", encoding="utf-8")
    managed_mp4 = config.get_path("SOURCES_DIR") / "demo.mp4"
    managed_mp4.write_bytes(b"0123456789")

    conn = db.connect()
    conn.execute(
        "INSERT INTO works (source_type, source_ref, file_path, status) VALUES ('url', 'u1', ?, 'done')",
        (str(outside_mp4),),
    )
    w_url_outside = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.execute(
        "INSERT INTO works (source_type, source_ref, file_path, status) VALUES ('file', 'f1', ?, 'done')",
        (str(bad_ext),),
    )
    w_bad_ext = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.execute(
        "INSERT INTO works (source_type, source_ref, file_path, status) VALUES ('url', 'u2', ?, 'done')",
        (str(managed_mp4),),
    )
    w_ok = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.commit()
    conn.close()

    with TestClient(server.app) as client:
        assert client.get(f"/api/media/{w_url_outside}").status_code == 403
        assert client.get(f"/api/media/{w_bad_ext}").status_code == 403
        assert client.get("/api/media/99999").status_code == 404

        r_full = client.get(f"/api/media/{w_ok}")
        assert r_full.status_code == 200
        assert r_full.content == b"0123456789"

        r_slice = client.get(f"/api/media/{w_ok}", headers={"Range": "bytes=0-3"})
        assert r_slice.status_code == 206
        assert r_slice.headers["Content-Range"] == "bytes 0-3/10"
        assert r_slice.content == b"0123"

        r_open = client.get(f"/api/media/{w_ok}", headers={"Range": "bytes=6-"})
        assert r_open.status_code == 206
        assert r_open.headers["Content-Range"] == "bytes 6-9/10"
        assert r_open.content == b"6789"

        r_suffix = client.get(f"/api/media/{w_ok}", headers={"Range": "bytes=-3"})
        assert r_suffix.status_code == 206
        assert r_suffix.headers["Content-Range"] == "bytes 7-9/10"
        assert r_suffix.content == b"789"

        for bad_rng in ("bytes=99-100", "bytes=5-2", "bytes=-0", "bytes=abc"):
            r_416 = client.get(f"/api/media/{w_ok}", headers={"Range": bad_rng})
            assert r_416.status_code == 416
            assert r_416.headers["Content-Range"] == "bytes */10"


def test_export_conflict_slugify_yaml_and_empty_out(tmp_path):
    assert export_obsidian._slugify("A" * 39 + ".B") == "A" * 39
    assert export_obsidian._slugify("...") == "untitled"
    assert export_obsidian._slugify("CON") == "_CON"
    assert export_obsidian._slugify("nul.txt") == "_nul.txt"
    assert export_obsidian._slugify("COM1") == "_COM1"

    conn = db.connect()
    special_title = 'Test "Quotes" \\ Slash\nLine'
    special_source = 'http://example.com/"a"\\b'
    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status) "
        "VALUES ('url', ?, ?, 15.0, 'done')",
        (special_source, special_title),
    )
    wid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.commit()
    conn.close()

    yaml_out = tmp_path / "yaml_export"
    exported = export_obsidian.export_all(yaml_out, work_id=wid)
    assert len(exported) == 1
    md_lines = exported[0].read_text(encoding="utf-8").splitlines()
    assert md_lines[0] == "---"
    assert md_lines[1].startswith("title: ")
    assert json.loads(md_lines[1].removeprefix("title: ")) == special_title
    assert json.loads(md_lines[2].removeprefix("source: ")) == special_source

    conflict_file = tmp_path / "occupied_file"
    conflict_file.write_text("x", encoding="utf-8")

    with TestClient(server.app) as client:
        r_conflict = client.post("/api/export", json={"out": str(conflict_file)})
        assert r_conflict.status_code == 400
        assert r_conflict.json()["ok"] is False

        r_empty = client.post("/api/export", json={"out": ""})
        assert r_empty.status_code == 200
        assert config.get_path("EXPORT_DIR").is_dir()


def test_dimension_mismatch_does_not_crash_search(monkeypatch, caplog):
    monkeypatch.setattr(embedder, "embed", _fake_embed)
    conn = db.connect()
    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status) "
        "VALUES ('file', 'dim.mp4', '维度测试', 30.0, 'done')"
    )
    wid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    bad_vec = np.ones(128, dtype=np.float32)
    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, text, embedding) "
        "VALUES (?, 0, 0.0, 10.0, '测试', '测试内容', ?)",
        (wid, embedder.to_blob(bad_vec)),
    )
    conn.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?, 0, 1.0, '要点', '详情', ?)",
        (wid, embedder.to_blob(bad_vec)),
    )
    conn.commit()

    with caplog.at_level(logging.WARNING, logger="videokb.retrieve"):
        hits = retrieve.search("测试内容", conn=conn)
        notes = retrieve.search_notes("要点", conn=conn)
    assert hits == []
    assert notes == []
    assert any("维度不匹配" in rec.message for rec in caplog.records)
    conn.close()


def test_works_search_ask_zerokey_and_static_ui(monkeypatch):
    monkeypatch.setattr(embedder, "embed", _fake_embed)

    conn = db.connect()
    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status) "
        "VALUES ('file', 'k8s.mp4', 'Kubernetes调度原理解析', 120.0, 'done')"
    )
    wid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    chunk_text = "[10-40秒] 语音：Kubernetes 调度器通过预选和优选两个阶段决定 Pod 落在哪个节点"
    cvec = _fake_embed([chunk_text])[0]
    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, text, embedding) "
        "VALUES (?, 0, 10.0, 40.0, ?, ?, ?)",
        (wid, "Kubernetes 调度器通过预选和优选两个阶段决定 Pod 落在哪个节点", chunk_text, embedder.to_blob(cvec)),
    )
    note_vec = _fake_embed(["调度器两阶段：先预选过滤节点再优选打分"])[0]
    conn.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?, 0, 10.0, ?, ?, ?)",
        (wid, "调度器两阶段", "先预选过滤节点再优选打分", embedder.to_blob(note_vec)),
    )
    conn.commit()
    conn.close()

    with TestClient(server.app) as client:
        rw = client.get("/api/works")
        assert rw.status_code == 200
        wdata = rw.json()
        assert len(wdata["works"]) == 1
        assert wdata["works"][0]["title"] == "Kubernetes调度原理解析"
        assert wdata["queue"]["backfilling"] == 0

        for empty_q in ("", "  ", "a", "！？。..."):
            rs_empty = client.post("/api/search", json={"question": empty_q})
            assert rs_empty.status_code == 200
            assert rs_empty.json()["hits"] == []

        rs = client.post("/api/search", json={"question": "Kubernetes调度器预选和优选"})
        assert rs.status_code == 200
        hits = rs.json()["hits"]
        assert len(hits) == 1
        assert hits[0]["work_id"] == wid

        ra = client.post("/api/ask", json={"question": "Kubernetes调度器预选和优选"})
        assert ra.status_code == 200
        adata = ra.json()
        assert adata["answer"]
        assert "纯本地检索模式" in adata["answer"]
        assert "Kubernetes" in adata["answer"]
        assert len(adata["hits"]) == 1

        rooc = client.post("/api/ask", json={"question": "中世纪欧洲城堡防御体系"})
        assert rooc.status_code == 200
        assert "现有馆藏都是" not in rooc.json()["answer"]

        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert r_idx.headers["content-type"].startswith("text/html")
        r_app = client.get("/static/app.js")
        assert r_app.status_code == 200
        assert "javascript" in r_app.headers["content-type"]
        r_css = client.get("/static/styles.css")
        assert r_css.status_code == 200
        assert "text/css" in r_css.headers["content-type"]
        r_vue = client.get("/static/vue.esm-browser.prod.js")
        assert r_vue.status_code == 200
        assert "javascript" in r_vue.headers["content-type"]
        r_tw = client.get("/static/tailwind.js")
        assert r_tw.status_code == 200
        assert "javascript" in r_tw.headers["content-type"]

        ui_bundle = r_idx.text + "\n" + r_app.text
        assert "openSettings" in ui_bundle
        assert "localStorage.setItem('vkExportDir'" in ui_bundle
        assert "env_overridden" in ui_bundle
        assert "window.location.host" in ui_bundle
        assert "v-html" not in ui_bundle
        assert "黄仁勋" not in ui_bundle
        assert "解析抖音队列" not in ui_bundle

        r_ann = client.get("/static/annotate.html")
        assert r_ann.status_code == 200
        assert "评测集标注" in r_ann.text

        r_test = client.post("/api/settings/test", json={"kind": "text"})
        assert r_test.status_code == 200
        assert r_test.json()["ok"] is False
        assert r_test.json()["configured"] is False
