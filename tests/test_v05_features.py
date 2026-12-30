"""Tests for VideoKB v0.5.0: native MCP Server & Obsidian two-way workflow."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

import numpy as np
import pytest
from fastapi.testclient import TestClient

from videokb import (
    __version__,
    cli,
    config,
    db,
    embedder,
    export_obsidian,
    ingest,
    mcp_server,
    server,
    transcribe,
)


def _fake_embed(texts: list[str], is_query: bool = False) -> np.ndarray:
    """Deterministic lightweight 512-d unit vectors based on character/ASCII bigrams."""
    vecs = np.zeros((len(texts), 512), dtype=np.float32)
    for row_idx, txt in enumerate(texts):
        clean = txt.replace(embedder.QUERY_PREFIX, "").lower()
        for i in range(max(1, len(clean) - 1)):
            bg = clean[i:i + 2]
            vecs[row_idx, hash(bg) % 512] += 1.0
        norm = np.linalg.norm(vecs[row_idx])
        if norm > 0:
            vecs[row_idx] /= norm
    return vecs


class _EmbedMockServer:
    """Tiny local OpenAI-compatible /v1/embeddings server for offline MCP subprocess tests."""

    def __init__(self) -> None:
        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self_h) -> None:
                length = int(self_h.headers.get("Content-Length", "0"))
                raw = self_h.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                inputs = payload.get("input") or []
                vecs = _fake_embed(list(inputs))
                body = json.dumps({
                    "data": [
                        {"index": idx, "embedding": vecs[idx].tolist()}
                        for idx in range(len(inputs))
                    ]
                }).encode("utf-8")
                self_h.send_response(200)
                self_h.send_header("Content-Type", "application/json")
                self_h.send_header("Content-Length", str(len(body)))
                self_h.end_headers()
                self_h.wfile.write(body)

            def log_message(self_h, format: str, *args: Any) -> None:
                return

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._srv.server_address[1]
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def _parse_mcp_json_result(call_res: Any) -> dict[str, Any]:
    is_err = getattr(call_res, "is_error", getattr(call_res, "isError", False))
    assert is_err is False
    texts = [getattr(c, "text", "") for c in call_res.content if getattr(c, "type", "") == "text"]
    assert texts, f"Missing text content in MCP result: {call_res}"
    return json.loads(texts[0])


def test_v05_version():
    parts = tuple(int(p) for p in __version__.split(".")[:3])
    assert parts >= (0, 5, 0)


def test_mcp_stdio_end_to_end(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    data_dir = tmp_path / "mcp_data"
    for sub in ("assets", "sources", "models", "export"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    conn = db.connect(data_dir / "videokb.db")
    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, author, duration_s, status, summary) "
        "VALUES ('url', ?, ?, 'up1', 210.0, 'done', ?)",
        (
            "https://www.bilibili.com/video/BV1xx411c7mD",
            "STM32 定时器与 PWM 原理精讲",
            json.dumps({
                "one_sentence": "详解 STM32 通用定时器 ARR 与 PSC 计算公式",
                "key_points": ["预分频器 PSC 分频时钟", "自动重装载寄存器 ARR 决定周期"],
                "tags": ["嵌入式", "STM32"],
            }, ensure_ascii=False),
        ),
    )
    w1 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, author, duration_s, status, summary) "
        "VALUES ('url', ?, ?, 'up2', 180.0, 'done', ?)",
        (
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "FastAPI 异步流式架构",
            json.dumps({
                "one_sentence": "基于 ASGI 与 SSE 实现低延迟流式响应",
                "key_points": ["StreamingResponse 用法"],
                "tags": ["Python", "后端"],
            }, ensure_ascii=False),
        ),
    )
    w2 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

    c1_txt = "STM32 通用定时器通过 PSC 预分频器和 ARR 自动重装载值精确控制 PWM 频率"
    c2_txt = "FastAPI 通过 StreamingResponse 持续向客户端推送 SSE 增量文本"
    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, ocr_text, visual_text, text, embedding) "
        "VALUES (?, 0, 35.0, 65.0, ?, 'TIM_ARR PSC', '寄存器框图', ?, ?)",
        (w1, c1_txt, c1_txt, embedder.to_blob(_fake_embed([c1_txt])[0])),
    )
    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, ocr_text, visual_text, text, embedding) "
        "VALUES (?, 0, 20.0, 50.0, ?, '', '', ?, ?)",
        (w2, c2_txt, c2_txt, embedder.to_blob(_fake_embed([c2_txt])[0])),
    )
    conn.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?, 0, 38.0, ?, ?, ?)",
        (
            w1,
            "STM32 PWM 频率公式",
            "fout = fclk / ((PSC + 1) * (ARR + 1))",
            embedder.to_blob(_fake_embed(["STM32 PWM 频率公式 ARR PSC"])[0]),
        ),
    )
    conn.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?, 0, 22.0, ?, ?, ?)",
        (
            w2,
            "FastAPI SSE 响应",
            "使用 text/event-stream 流式传输",
            embedder.to_blob(_fake_embed(["FastAPI SSE 流式响应"])[0]),
        ),
    )
    for seg_i in range(10):
        conn.execute(
            "INSERT INTO segments (work_id, idx, start_s, end_s, text) VALUES (?, ?, ?, ?, ?)",
            (w1, seg_i, float(seg_i * 10), float(seg_i * 10 + 8), f"第 {seg_i} 段 STM32 定时讲解"),
        )
    db.sync_fts_for_work(conn, w1, commit=False)
    db.sync_fts_for_work(conn, w2, commit=False)
    conn.commit()
    conn.close()

    local_sample = tmp_path / "local_clip.mp4"
    local_sample.write_bytes(b"fake-mp4-for-mcp-ingest")

    with _EmbedMockServer() as embed_srv:
        sub_env = dict(os.environ)
        for key in ("TEXT_BASE_URL", "TEXT_API_KEY", "TEXT_MODEL", "VISION_BASE_URL", "VISION_API_KEY", "VISION_MODEL", "ZHIPU_API_KEY"):
            sub_env.pop(key, None)
        sub_env["VIDEOKB_DATA_DIR"] = str(data_dir)
        sub_env["EMBED_MODE"] = "api"
        sub_env["EMBED_BASE_URL"] = f"http://127.0.0.1:{embed_srv.port}/v1"
        sub_env["EMBED_MODEL"] = "bge-test"
        sub_env["VIDEOKB_SERVER_URL"] = "http://127.0.0.1:1"  # unreachable port, never touches host 8765

        async def _exercise_mcp() -> None:
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "videokb", "mcp", "--transport", "stdio"],
                env=sub_env,
            )
            async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
                init = await session.initialize()
                server_info = init.server_info if hasattr(init, "server_info") else init.serverInfo
                assert server_info.name == "videokb"

                tools = await session.list_tools()
                tool_names = {t.name for t in tools.tools}
                assert tool_names == {
                    "search_video_knowledge",
                    "ask_videokb",
                    "list_videos",
                    "get_video_detail",
                    "ingest_video",
                }

                resources = await session.list_resources()
                uris = [str(r.uri) for r in resources.resources]
                assert "videokb://library/overview" in uris

                ov_res = await session.read_resource("videokb://library/overview")
                ov_data = json.loads(ov_res.contents[0].text)
                assert ov_data["stats"]["total_works"] == 2
                assert ov_data["stats"]["done_works"] == 2
                assert len(ov_data["recent_videos"]) == 2

                # 1. search_video_knowledge
                s_res = _parse_mcp_json_result(
                    await session.call_tool(
                        "search_video_knowledge",
                        {"query": "STM32 PWM ARR PSC", "top_k": 5},
                    )
                )
                assert s_res["ok"] is True
                assert len(s_res["cards"]) >= 1
                assert len(s_res["hits"]) >= 1
                assert s_res["hits"][0]["work_id"] == w1
                assert s_res["hits"][0]["timestamp"] == "00:35"
                assert "t=35" in s_res["hits"][0]["external_url"]
                assert "mm:ss" in s_res["citation_hint"]

                s_nocard = _parse_mcp_json_result(
                    await session.call_tool(
                        "search_video_knowledge",
                        {"query": "STM32", "include_cards": False},
                    )
                )
                assert s_nocard["cards"] == []

                s_empty = _parse_mcp_json_result(
                    await session.call_tool("search_video_knowledge", {"query": "   "})
                )
                assert s_empty["ok"] is False
                assert "error" in s_empty

                # #10 Empty tags=[] / work_ids=[] treated as unfiltered
                s_empty_scope = _parse_mcp_json_result(
                    await session.call_tool(
                        "search_video_knowledge",
                        {"query": "STM32 PWM", "tags": ["  "], "work_ids": []},
                    )
                )
                assert s_empty_scope["ok"] is True
                assert len(s_empty_scope["hits"]) >= 1

                # #5 StrictInt rejects boolean values on int parameters
                for bad_tool, bad_args in (
                    ("search_video_knowledge", {"query": "STM32", "top_k": True}),
                    ("search_video_knowledge", {"query": "STM32", "work_ids": [True]}),
                    ("ask_videokb", {"question": "STM32", "top_k": False}),
                    ("list_videos", {"limit": True}),
                    ("get_video_detail", {"work_id": True}),
                    ("get_video_detail", {"work_id": w1, "max_segments": False}),
                ):
                    bad_res = await session.call_tool(bad_tool, bad_args)
                    is_err = getattr(bad_res, "is_error", getattr(bad_res, "isError", False))
                    assert is_err is True, f"Expected error for {bad_tool} with {bad_args}"

                # 2. ask_videokb (Zero-Key mode + empty list scope)
                a_res = _parse_mcp_json_result(
                    await session.call_tool(
                        "ask_videokb",
                        {"question": "STM32 定时器 ARR 和 PSC 是怎么作用的", "tags": [], "work_ids": []},
                    )
                )
                assert a_res["ok"] is True
                assert a_res["mode"] == "zero_key"
                assert "STM32" in a_res["answer"]
                assert len(a_res["hits"]) >= 1

                # 3. list_videos
                l_all = _parse_mcp_json_result(await session.call_tool("list_videos", {}))
                assert l_all["ok"] is True
                assert l_all["total"] == 2
                assert {t["tag"] for t in l_all["all_tags"]} == {"嵌入式", "STM32", "Python", "后端"}

                l_tag = _parse_mcp_json_result(await session.call_tool("list_videos", {"tag": "STM32"}))
                assert l_tag["total"] == 1
                assert l_tag["videos"][0]["id"] == w1

                l_q = _parse_mcp_json_result(await session.call_tool("list_videos", {"query": "FastAPI"}))
                assert l_q["total"] == 1
                assert l_q["videos"][0]["id"] == w2

                # 4. get_video_detail (existing + transcript truncation + missing)
                d_res = _parse_mcp_json_result(
                    await session.call_tool(
                        "get_video_detail",
                        {"work_id": w1, "include_transcript": True, "max_segments": 4},
                    )
                )
                assert d_res["ok"] is True
                assert d_res["video"]["id"] == w1
                assert len(d_res["cards"]) == 1
                assert len(d_res["transcript"]) == 4
                assert d_res["transcript_truncated"] is True
                assert d_res["total_segments"] == 10

                d_miss = _parse_mcp_json_result(
                    await session.call_tool("get_video_detail", {"work_id": 99999})
                )
                assert d_miss["ok"] is False
                assert "不存在" in d_miss["error"]

                # 5. ingest_video (Douyin dedup, invalid URL, local file)
                dy_url = "https://www.douyin.com/video/7123456789012345678"
                in_dy1 = _parse_mcp_json_result(
                    await session.call_tool("ingest_video", {"target": dy_url, "title": "抖音测试"})
                )
                assert in_dy1["ok"] is True
                assert in_dy1["status"] == "pending_link"
                assert in_dy1["douyin"] is True
                assert in_dy1["skipped"] is False

                in_dy2 = _parse_mcp_json_result(
                    await session.call_tool("ingest_video", {"target": dy_url})
                )
                assert in_dy2["ok"] is True
                assert in_dy2["skipped"] is True

                in_bad = _parse_mcp_json_result(
                    await session.call_tool("ingest_video", {"target": "http://:80/bad.mp4"})
                )
                assert in_bad["ok"] is False

                in_loc = _parse_mcp_json_result(
                    await session.call_tool("ingest_video", {"target": str(local_sample), "process_now": False})
                )
                assert in_loc["ok"] is True
                assert in_loc["status"] == "new"
                assert in_loc["queued_in_server"] is False

        asyncio.run(_exercise_mcp())

    # Raw JSON-RPC frame check verifying zero non-JSON stdout lines
    env_raw = dict(os.environ)
    env_raw["VIDEOKB_DATA_DIR"] = str(data_dir)
    env_raw["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "videokb", "mcp", "--transport", "stdio"],
        input=(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "raw-check", "version": "1.0"},
            }}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n"
        ),
        env=env_raw,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    stdout_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(stdout_lines) >= 1
    for ln in stdout_lines:
        parsed = json.loads(ln)
        assert parsed["jsonrpc"] == "2.0"


def test_mcp_missing_optional_dependency_and_arg_validation(monkeypatch, capsys):
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args: Any, **kwargs: Any):
        if name == "mcp":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    # Direct mcp_server.main() exit 1 with clear pip install hint and zero stdout
    monkeypatch.setattr(sys, "argv", ["videokb-mcp"])
    with pytest.raises(SystemExit) as exc1:
        mcp_server.main()
    assert exc1.value.code == 1
    cap1 = capsys.readouterr()
    assert cap1.out == ""
    assert 'uv pip install -e ".[mcp]"' in cap1.err
    assert 'pip install "videokb[mcp]"' in cap1.err
    assert "Traceback" not in cap1.err

    # CLI `videokb mcp` exit 1 cleanly
    monkeypatch.setattr(sys, "argv", ["videokb", "mcp"])
    with pytest.raises(SystemExit) as exc2:
        cli.main()
    assert exc2.value.code == 1
    cap2 = capsys.readouterr()
    assert cap2.out == ""
    assert 'uv pip install -e ".[mcp]"' in cap2.err
    assert 'pip install "videokb[mcp]"' in cap2.err
    assert "Traceback" not in cap2.err

    # Invalid transport & port validation
    for bad_argv in (
        ["videokb-mcp", "--transport", "invalid"],
        ["videokb-mcp", "--port", "0"],
        ["videokb-mcp", "--port", "70000"],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit) as exc_bad:
            mcp_server.main()
        assert exc_bad.value.code == 1
        cap_bad = capsys.readouterr()
        assert cap_bad.out == ""
        assert "错误:" in cap_bad.err


def test_mcp_ingest_process_now_and_online_server_probe(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(embedder, "embed", _fake_embed)
    monkeypatch.setattr(
        transcribe,
        "transcribe",
        lambda _p: [{"start": 0.0, "end": 4.0, "text": "MCP 同步导入转写测试"}],
    )

    wav_a = tmp_path / "sync_a.wav"
    wav_a.write_bytes(b"RIFF-fake-wav-1")
    res_sync = mcp_server.ingest_video(str(wav_a), title="同步入库音频", process_now=True)
    assert res_sync["ok"] is True
    assert res_sync["status"] == "done"
    assert res_sync["processed"] is True
    # Confirm zero stdout leakage during process_now
    assert capsys.readouterr().out == ""

    # Online local Web server probe triggers /api/retry/{wid}
    called_urls: list[str] = []

    class _FakeWebClient:
        def __init__(self, *, timeout: float, trust_env: bool) -> None:
            assert trust_env is False
            assert timeout <= 1.0

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return

        def get(self, url: str):
            called_urls.append(f"GET {url}")
            return type("_R", (), {"status_code": 200, "json": staticmethod(lambda: {"ok": True})})()

        def post(self, url: str):
            called_urls.append(f"POST {url}")
            return type("_R", (), {"status_code": 200})()

    monkeypatch.setattr(mcp_server.httpx, "Client", _FakeWebClient)
    wav_b = tmp_path / "queue_b.wav"
    wav_b.write_bytes(b"RIFF-fake-wav-2")
    res_q = mcp_server.ingest_video(str(wav_b), title="在线入队音频", process_now=False)
    assert res_q["ok"] is True
    assert res_q["queued_in_server"] is True
    assert any(u.endswith("/api/health") for u in called_urls)
    assert any(f"/api/retry/{res_q['work_id']}" in u for u in called_urls)


def test_obsidian_deep_export_incremental_migration_and_mocs(tmp_path):
    conn = db.connect()

    # Construct unit vectors: w1 & w2 high similarity (>0.9), w3 orthogonal (0.0)
    vec_a = np.zeros(512, dtype=np.float32)
    vec_a[0] = 0.9
    vec_a[1] = 0.4358899
    vec_a /= np.linalg.norm(vec_a)

    vec_b = np.zeros(512, dtype=np.float32)
    vec_b[0] = 0.85
    vec_b[1] = 0.5267827
    vec_b /= np.linalg.norm(vec_b)

    vec_c = np.zeros(512, dtype=np.float32)
    vec_c[10] = 1.0

    kf_dir_1 = config.get_path("ASSETS_DIR") / "0001"
    kf_dir_1.mkdir(parents=True, exist_ok=True)
    kf_1 = kf_dir_1 / "kf_001.jpg"
    kf_1.write_bytes(b"\xff\xd8\xff\xe0kf1-bytes")

    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status, summary) "
        "VALUES ('url', ?, ?, 150.0, 'done', ?)",
        (
            "https://www.bilibili.com/video/BV1xx411c7mD",
            "注意力机制原理",
            json.dumps({
                "one_sentence": "介绍 QKV 点积计算",
                "key_points": ["缩放因子防止梯度消失"],
                "tags": ["AI", "旧标签"],
            }, ensure_ascii=False),
        ),
    )
    w1 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status, summary) "
        "VALUES ('url', ?, ?, 200.0, 'done', ?)",
        (
            "https://www.youtube.com/watch?v=abc123",
            "Transformer 多头实现",
            json.dumps({
                "one_sentence": "手写多头注意力代码",
                "key_points": ["线性映射切分多头"],
                "tags": ["AI", "深度学习"],
            }, ensure_ascii=False),
        ),
    )
    w2 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status, summary) "
        "VALUES ('file', ?, ?, 90.0, 'done', ?)",
        (
            "D:/local/cook.mp4",
            "番茄炒蛋教程",
            json.dumps({
                "one_sentence": "家常菜步骤演示",
                "key_points": ["先炒蛋后炒番茄"],
                "tags": ["生活"],
            }, ensure_ascii=False),
        ),
    )
    w3 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, ocr_text, text, embedding) "
        "VALUES (?, 0, 25.0, 50.0, 'QKV 计算说明', 'Q*K^T', 'QKV 计算说明', ?)",
        (w1, embedder.to_blob(vec_a)),
    )
    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, ocr_text, text, embedding) "
        "VALUES (?, 0, 40.0, 70.0, '多头并行计算', '', '多头并行计算', ?)",
        (w2, embedder.to_blob(vec_b)),
    )
    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, ocr_text, text, embedding) "
        "VALUES (?, 0, 10.0, 30.0, '热锅凉油', '', '热锅凉油', ?)",
        (w3, embedder.to_blob(vec_c)),
    )
    conn.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?, 0, 28.0, '点积缩放', '除以根号dk', ?)",
        (w1, embedder.to_blob(vec_a)),
    )
    conn.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?, 0, 45.0, '多头拼接', 'Concat 后投影', ?)",
        (w2, embedder.to_blob(vec_b)),
    )
    conn.execute(
        "INSERT INTO keyframes (work_id, t_s, path, ocr_text, visual_desc) VALUES (?, 26.0, ?, 'QKV', '公式板书')",
        (w1, str(kf_1)),
    )
    conn.commit()
    conn.close()

    vault = tmp_path / "obsidian_vault"

    # 1. First export (external link_mode + MOCs)
    res1 = export_obsidian.export_vault(vault, link_mode="external")
    assert res1["ok"] is True
    assert res1["written"] == 3
    assert res1["skipped"] == 0
    assert res1["total"] == 3
    assert len(res1["paths"]) == 3

    md1_path = vault / f"{w1:04d}_注意力机制原理" / f"{w1:04d}_注意力机制原理.md"
    md2_path = vault / f"{w2:04d}_Transformer 多头实现" / f"{w2:04d}_Transformer 多头实现.md"
    md3_path = vault / f"{w3:04d}_番茄炒蛋教程" / f"{w3:04d}_番茄炒蛋教程.md"

    md1_text = md1_path.read_text(encoding="utf-8")
    md2_text = md2_path.read_text(encoding="utf-8")
    md3_text = md3_path.read_text(encoding="utf-8")

    assert export_obsidian.AUTO_START in md1_text
    assert export_obsidian.AUTO_END in md1_text
    assert "## 我的批注" in md1_text
    assert "videokb_hash:" in md1_text
    assert "[00:28](https://www.bilibili.com/video/BV1xx411c7mD?t=28)" in md1_text
    assert "[00:45](https://www.youtube.com/watch?v=abc123&t=45s)" in md2_text
    assert "**[00:10]**" in md3_text
    assert f"[[{w2:04d}_Transformer 多头实现|Transformer 多头实现]]" in md1_text
    assert "#AI" in md1_text
    assert "## 相关视频" not in md3_text  # Orthogonal work has no related links
    assert (vault / f"{w1:04d}_注意力机制原理" / "keyframes" / "kf_001.jpg").is_file()

    # Check Total Index & Tag MOCs
    idx_file = vault / "_VideoKB_Index.md"
    assert idx_file.is_file()
    idx_text = idx_file.read_text(encoding="utf-8")
    assert f"[[{w1:04d}_注意力机制原理|注意力机制原理]]" in idx_text
    assert (vault / "Tags" / "AI.md").is_file()
    assert (vault / "Tags" / "旧标签.md").is_file()
    assert (vault / ".videokb_export_state.json").is_file()

    # 2. Inject custom frontmatter + handwritten user notes + user-created Tag MOC
    custom_md1 = md1_text.replace(
        "---\n\n<!-- videokb:auto-start -->",
        "aliases:\n  - 自注意力笔记\ncssclasses: wide-note\n---\n\n> 顶部手写导语\n\n<!-- videokb:auto-start -->",
    ) + "\n这里是我手写的思考，关联 [[自定义笔记]]。\n"
    md1_path.write_text(custom_md1, encoding="utf-8")

    user_tag_moc = vault / "Tags" / "MyCustomNotes.md"
    user_tag_moc.write_text("# 用户自建标签页\n绝不可被清理。\n", encoding="utf-8")

    # 3. Second incremental export skips all 3 & preserves user content
    res2 = export_obsidian.export_vault(vault, link_mode="external", incremental=True)
    assert res2["written"] == 0
    assert res2["skipped"] == 3
    assert md1_path.read_text(encoding="utf-8") == custom_md1
    assert user_tag_moc.is_file()

    # 4. Update w1 card & remove tag '旧标签' -> triggers incremental rewrite of w1 + stale MOC cleanup
    conn_upd = db.connect()
    conn_upd.execute(
        "INSERT INTO notes (work_id, idx, t_s, point, detail, embedding) VALUES (?, 1, 40.0, '新增卡片', '增量更新校验', ?)",
        (w1, embedder.to_blob(vec_a)),
    )
    conn_upd.execute(
        "UPDATE works SET summary=? WHERE id=?",
        (
            json.dumps({
                "one_sentence": "介绍 QKV 点积计算",
                "key_points": ["缩放因子防止梯度消失"],
                "tags": ["AI"],
            }, ensure_ascii=False),
            w1,
        ),
    )
    conn_upd.commit()
    conn_upd.close()

    res3 = export_obsidian.export_vault(vault, link_mode="external", incremental=True)
    assert res3["written"] == 1
    assert res3["skipped"] == 2
    md1_after = md1_path.read_text(encoding="utf-8")
    assert "新增卡片" in md1_after
    assert "aliases:\n  - 自注意力笔记" in md1_after
    assert "cssclasses: wide-note" in md1_after
    assert "> 顶部手写导语" in md1_after
    assert "这里是我手写的思考，关联 [[自定义笔记]]。" in md1_after
    assert not (vault / "Tags" / "旧标签.md").exists()
    assert user_tag_moc.is_file()  # User custom tag MOC preserved!

    # 5. Rename w1 title -> slug directory migration preserves handwritten notes & custom frontmatter!
    conn_ren = db.connect()
    db.touch(conn_ren, w1, title="注意力机制深度重命名")
    conn_ren.close()

    res4 = export_obsidian.export_vault(vault, link_mode="external", incremental=True)
    assert res4["written"] >= 1
    new_md1_path = vault / f"{w1:04d}_注意力机制深度重命名" / f"{w1:04d}_注意力机制深度重命名.md"
    assert new_md1_path.is_file()
    assert not (vault / f"{w1:04d}_注意力机制原理").exists()
    migrated_text = new_md1_path.read_text(encoding="utf-8")
    assert "aliases:\n  - 自注意力笔记" in migrated_text
    assert "cssclasses: wide-note" in migrated_text
    assert "> 顶部手写导语" in migrated_text
    assert "这里是我手写的思考，关联 [[自定义笔记]]。" in migrated_text

    # 6. Check local & plain link modes + backward-compatible export_all
    vault_local = tmp_path / "obsidian_local"
    res_loc = export_obsidian.export_vault(
        vault_local,
        link_mode="local",
        local_base_url="http://127.0.0.1:9900/",
        generate_moc=False,
    )
    assert res_loc["moc_files"] == []
    loc_md1 = (vault_local / f"{w1:04d}_注意力机制深度重命名" / f"{w1:04d}_注意力机制深度重命名.md").read_text(encoding="utf-8")
    assert f"[00:28](http://127.0.0.1:9900/#work={w1}&t=28)" in loc_md1

    compat_paths = export_obsidian.export_all(tmp_path / "obsidian_plain", work_id=w1, link_mode="plain")
    assert len(compat_paths) == 1
    assert "**[00:28]**" in compat_paths[0].read_text(encoding="utf-8")


def test_export_api_and_cli_options(tmp_path, monkeypatch):
    conn = db.connect()
    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status, summary) "
        "VALUES ('url', 'https://b23.tv/demo1', '导出接口测试', 60.0, 'done', ?)",
        (json.dumps({"one_sentence": "摘要", "key_points": [], "tags": ["测试"]}, ensure_ascii=False),),
    )
    wid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, text) VALUES (?, 0, 12.0, 20.0, '语音', '语音')",
        (wid,),
    )
    conn.commit()
    conn.close()

    out_api = tmp_path / "api_export"
    with TestClient(server.app) as client:
        r_bad_mode = client.post("/api/export", json={"out": str(out_api), "link_mode": "unknown"})
        assert r_bad_mode.status_code == 400
        assert r_bad_mode.json()["ok"] is False

        r_bad_url = client.post(
            "/api/export",
            json={"out": str(out_api), "link_mode": "local", "local_base_url": "not-a-url"},
        )
        assert r_bad_url.status_code == 400

        r1 = client.post(
            "/api/export",
            json={
                "out": str(out_api),
                "link_mode": "local",
                "incremental": True,
                "generate_moc": True,
                "local_base_url": "http://127.0.0.1:8765",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["ok"] is True
        assert d1["count"] == 1
        assert d1["written"] == 1
        assert d1["skipped"] == 0
        assert d1["moc_count"] == 2  # _VideoKB_Index.md + Tags/测试.md

        r2 = client.post(
            "/api/export",
            json={"out": str(out_api), "link_mode": "local", "incremental": True, "generate_moc": True},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["written"] == 0
        assert d2["skipped"] == 1

    out_cli = tmp_path / "cli_export"
    monkeypatch.setattr(
        sys,
        "argv",
        ["videokb", "export", "--out", str(out_cli), "--link-mode", "plain", "--no-moc"],
    )
    cli.main()
    assert (out_cli / f"{wid:04d}_导出接口测试" / f"{wid:04d}_导出接口测试.md").is_file()
    assert not (out_cli / "_VideoKB_Index.md").exists()


def test_nitpick_round1_obsidian_safety_and_mcp_guards(tmp_path, monkeypatch, capsys):
    # #1 Damaged/inverted markers & v0.4 markerless upgrade preserve handwritten content + write .bak.md
    conn = db.connect()
    vec_a = np.zeros(512, dtype=np.float32)
    vec_a[0] = 0.9
    vec_a[1] = 0.4358899
    vec_a /= np.linalg.norm(vec_a)

    vec_b = np.zeros(512, dtype=np.float32)
    vec_b[0] = 0.85
    vec_b[1] = 0.5267827
    vec_b /= np.linalg.norm(vec_b)

    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status, summary) "
        "VALUES ('url', 'https://b23.tv/n1', ?, 120.0, 'done', ?)",
        (
            "笔记保护测试",
            json.dumps({"one_sentence": "摘要1", "key_points": [], "tags": ["Python"]}, ensure_ascii=False),
        ),
    )
    w1 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

    # #9 Special title with newline, [[ ]], and |
    special_title = "多行\n标题 [第1讲] | 补充"
    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status, summary) "
        "VALUES ('url', 'https://b23.tv/n2', ?, 100.0, 'done', ?)",
        (
            special_title,
            json.dumps({"one_sentence": "摘要2", "key_points": [], "tags": ["python"]}, ensure_ascii=False),
        ),
    )
    w2 = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, text, embedding) "
        "VALUES (?, 0, 5.0, 20.0, '片段A', '片段A', ?)",
        (w1, embedder.to_blob(vec_a)),
    )
    conn.execute(
        "INSERT INTO chunks (work_id, idx, start_s, end_s, asr_text, text, embedding) "
        "VALUES (?, 0, 5.0, 20.0, '片段B', '片段B', ?)",
        (w2, embedder.to_blob(vec_b)),
    )
    conn.commit()
    conn.close()

    vault = tmp_path / "vault_r1"
    w1_slug = export_obsidian._work_slug(w1, "笔记保护测试")
    w1_dir = vault / w1_slug
    w1_dir.mkdir(parents=True, exist_ok=True)
    w1_md = w1_dir / f"{w1_slug}.md"

    # Case 1a: v0.4 markerless note with custom sections
    v04_legacy = (
        "---\ntitle: \"笔记保护测试\"\n我的字段: 重要自定义\n---\n\n"
        "# 笔记保护测试\n\n## 个人思考\n这是v0.4手写个人思考，不能丢失。\n"
    )
    w1_md.write_text(v04_legacy, encoding="utf-8")

    # #7 Create user-owned folder matching 0001_* prefix (must NEVER be deleted on migration)
    user_archive = vault / f"{w1:04d}_user_archive"
    user_archive.mkdir(parents=True, exist_ok=True)
    user_keep = user_archive / "keep.txt"
    user_keep.write_text("重要用户归档文件", encoding="utf-8")

    res1 = export_obsidian.export_vault(vault, link_mode="external")
    assert res1["written"] == 2
    assert (w1_dir / f"{w1_slug}.bak.md").read_text(encoding="utf-8") == v04_legacy

    upgraded_txt = w1_md.read_text(encoding="utf-8")
    assert export_obsidian.AUTO_START in upgraded_txt
    assert export_obsidian.AUTO_END in upgraded_txt
    # #8 Non-ASCII YAML frontmatter key preserved
    assert "我的字段: 重要自定义" in upgraded_txt
    assert "## 个人思考" in upgraded_txt
    assert "这是v0.4手写个人思考，不能丢失。" in upgraded_txt
    assert user_keep.read_text(encoding="utf-8") == "重要用户归档文件"

    # Case 1b: Damaged / inverted markers also back up (non-clobbering .bak.1.md) & preserve body
    broken_txt = (
        "---\ntitle: \"笔记保护测试\"\n我的字段: 重要自定义\n---\n\n"
        f"{export_obsidian.AUTO_END}\n损坏反转区域\n{export_obsidian.AUTO_START}\n"
        "## 我的个人心得\n单侧或反转标记下的手写心得。\n"
    )
    w1_md.write_text(broken_txt, encoding="utf-8")
    export_obsidian.export_vault(vault, link_mode="external")
    assert (w1_dir / f"{w1_slug}.bak.md").read_text(encoding="utf-8") == v04_legacy
    assert (w1_dir / f"{w1_slug}.bak.1.md").read_text(encoding="utf-8") == broken_txt
    repaired_txt = w1_md.read_text(encoding="utf-8")
    assert "## 我的个人心得" in repaired_txt
    assert "单侧或反转标记下的手写心得。" in repaired_txt
    assert "我的字段: 重要自定义" in repaired_txt

    # #4 Windows case-insensitive tag MOC collision: 'Python' vs 'python' both exist independently
    tag_files = sorted((vault / "Tags").glob("*.md"))
    assert len(tag_files) == 2
    idx_txt = (vault / "_VideoKB_Index.md").read_text(encoding="utf-8")
    assert "#Python" in idx_txt
    assert "#python" in idx_txt
    for tf in tag_files:
        assert f"[[Tags/{tf.stem}|#" in idx_txt

    # #9 Special title escaped cleanly in wikilinks & slugified without [] or \n
    w2_slug = export_obsidian._work_slug(w2, special_title)
    assert "[" not in w2_slug and "]" not in w2_slug and "\n" not in w2_slug
    assert f"[[{w2_slug}|多行 标题 【第1讲】 ｜ 补充]]" in repaired_txt
    assert f"[[{w2_slug}|多行 标题 【第1讲】 ｜ 补充]]" in idx_txt

    # Removing 'Python' tag while keeping 'python' preserves surviving case-alias file on disk
    conn_t = db.connect()
    db.touch(
        conn_t,
        w1,
        title="笔记保护重命名后",
        summary=json.dumps({"one_sentence": "摘要1", "key_points": [], "tags": []}, ensure_ascii=False),
    )
    conn_t.close()
    export_obsidian.export_vault(vault, link_mode="external")
    assert user_keep.read_text(encoding="utf-8") == "重要用户归档文件"
    assert not w1_dir.exists()
    surviving_tags = list((vault / "Tags").glob("*.md"))
    assert len(surviving_tags) == 1
    assert special_title[:2] in surviving_tags[0].read_text(encoding="utf-8")

    # #7 Legacy no-state fallback: remove .videokb_export_state.json, rename w1 again;
    # pure VideoKB dir migrates & cleans, while 0001_user_archive/keep.txt stays intact!
    (vault / export_obsidian.STATE_FILENAME).unlink()
    prev_renamed_dir = vault / export_obsidian._work_slug(w1, "笔记保护重命名后")
    assert prev_renamed_dir.is_dir()
    conn_t2 = db.connect()
    db.touch(conn_t2, w1, title="笔记无状态再改名")
    conn_t2.close()
    export_obsidian.export_vault(vault, link_mode="external")
    assert not prev_renamed_dir.exists()
    assert (vault / export_obsidian._work_slug(w1, "笔记无状态再改名")).is_dir()
    assert user_keep.read_text(encoding="utf-8") == "重要用户归档文件"

    # #2 Strict local_base_url validation (Markdown/XSS injection blocked in export_vault & /api/export)
    bad_urls = [
        "",
        "   ",
        "javascript:alert(1)",
        "http://127.0.0.1:8765) [click](javascript:alert(1)",
        "http://127.0.0.1:8765[bad]",
        'http://127.0.0.1:8765"onclick="x',
        "http://127.0.0.1:8765<script>",
        "http://127.0.0.1:8765/path?x=1",
        "http://127.0.0.1:8765/#work=1",
        "http://127.0.0.1:8765\n",
        "http://127.0.0.1:8765/\nfoo",
    ]
    with TestClient(server.app) as client:
        for bad_u in bad_urls:
            with pytest.raises(ValueError):
                export_obsidian.export_vault(vault, link_mode="local", local_base_url=bad_u)
            r_bad = client.post(
                "/api/export",
                json={"out": str(vault), "link_mode": "local", "local_base_url": bad_u},
            )
            assert r_bad.status_code == 400, f"Expected 400 for {bad_u!r}"

    # #6 Uppercase HTTP:// / HTTPS:// scheme accepted & normalized
    ids_upper = ingest.add("HTTP://example.com/demo_upper.mp4", title="大写协议")
    assert len(ids_upper) == 1
    conn_u = db.connect()
    row_u = conn_u.execute("SELECT source_type, source_ref FROM works WHERE id=?", (ids_upper[0],)).fetchone()
    conn_u.close()
    assert row_u["source_type"] == "url"
    assert row_u["source_ref"] == "http://example.com/demo_upper.mp4"

    monkeypatch.setenv("VIDEOKB_SERVER_URL", "http://127.0.0.1:1")
    res_mcp_upper = mcp_server.ingest_video("HTTPS://example.com/MCP_Upper.mp4", process_now=False)
    assert res_mcp_upper["ok"] is True
    assert res_mcp_upper["status"] == "new"

    # #5 Python-level bool rejection on MCP tool wrappers
    assert mcp_server.search_video_knowledge("test", top_k=True)["ok"] is False  # type: ignore[arg-type]
    assert mcp_server.ask_videokb("test", top_k=False)["ok"] is False  # type: ignore[arg-type]
    assert mcp_server.list_videos(limit=True)["ok"] is False  # type: ignore[arg-type]
    assert mcp_server.get_video_detail(True)["ok"] is False  # type: ignore[arg-type]
    assert mcp_server.get_video_detail(w1, max_segments=True)["ok"] is False  # type: ignore[arg-type]

    # #12 CLI --local-base-url option (valid + invalid exit 1)
    cli_local_out = tmp_path / "cli_local_base"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "videokb",
            "export",
            "--out",
            str(cli_local_out),
            "--link-mode",
            "local",
            "--local-base-url",
            "http://127.0.0.1:9123/",
        ],
    )
    cli.main()
    renamed_slug = export_obsidian._work_slug(w1, "笔记无状态再改名")
    cli_md = (cli_local_out / renamed_slug / f"{renamed_slug}.md").read_text(encoding="utf-8")
    assert f"http://127.0.0.1:9123/#work={w1}&t=" in cli_md

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "videokb",
            "export",
            "--out",
            str(cli_local_out),
            "--link-mode",
            "local",
            "--local-base-url",
            "http://127.0.0.1:9123)bad",
        ],
    )
    with pytest.raises(SystemExit) as exc_cli_bad:
        cli.main()
    assert exc_cli_bad.value.code == 1
    assert "错误:" in capsys.readouterr().err

    # Round 2 Part B regressions: IPv6 local_base_url, single-work MOC refresh & empty frontmatter
    assert export_obsidian.validate_local_base_url("http://[::1]:8765/") == "http://[::1]:8765"
    ipv6_vault = tmp_path / "ipv6_vault"
    res_ipv6 = export_obsidian.export_vault(
        ipv6_vault, link_mode="local", local_base_url="http://[::1]:18806"
    )
    assert res_ipv6["written"] == 2
    assert f"http://[::1]:18806/#work={w1}&t=" in (
        ipv6_vault / renamed_slug / f"{renamed_slug}.md"
    ).read_text(encoding="utf-8")

    # Single-work rename in existing vault refreshes _VideoKB_Index.md (no dead links)
    conn_r2 = db.connect()
    db.touch(conn_r2, w1, title="单篇改名同步总目录")
    conn_r2.close()
    res_single = export_obsidian.export_vault(ipv6_vault, work_id=w1, link_mode="external")
    assert len(res_single["moc_files"]) >= 1
    idx_after = (ipv6_vault / "_VideoKB_Index.md").read_text(encoding="utf-8")
    assert "单篇改名同步总目录" in idx_after
    assert renamed_slug not in idx_after

    # Empty frontmatter (---\n---\n) does not leak stray fences into preserved user body
    empty_fm_note = tmp_path / "empty_fm.md"
    empty_fm_note.write_text("---\n---\n\n纯正文手写内容\n", encoding="utf-8")
    parsed_empty = export_obsidian._parse_existing_note(empty_fm_note)
    assert "---" not in parsed_empty["suffix_raw"]
    assert "纯正文手写内容" in parsed_empty["suffix_raw"]

