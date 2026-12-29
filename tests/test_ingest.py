"""Tests for Zero-Key ingest pipeline, whisper pre-check, CLI errors, and port conflict."""
from __future__ import annotations

import builtins
import importlib.util
import inspect
import logging
import socket
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

from videokb import cli, config, db, embedder, ingest, llm, server, transcribe, vision


def test_ingest_default_strategy_is_full():
    sig = inspect.signature(ingest.process)
    assert sig.parameters["strategy"].default == "full"


def test_ingest_zero_key_completes_pipeline(tmp_path, monkeypatch):
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"fake-video")
    kf_file = tmp_path / "kf_001.jpg"
    kf_file.write_bytes(b"fake-jpg")

    monkeypatch.setattr(
        transcribe,
        "transcribe",
        lambda path: [
            {"start": 0.0, "end": 6.0, "text": "本地纯离线语音转写测试"},
            {"start": 7.0, "end": 12.0, "text": "无需云端密钥即可入库检索"},
        ],
    )
    monkeypatch.setattr(
        ingest,
        "extract_keyframes",
        lambda video, out_dir: [(3.0, kf_file)],
    )
    monkeypatch.setattr(
        embedder,
        "embed",
        lambda texts, is_query=False: np.ones((len(texts), 512), dtype=np.float32),
    )

    ids = ingest.add(str(video_file), title="纯本地测试视频")
    assert len(ids) == 1
    wid = ids[0]

    final_status = ingest.process(wid, log=lambda _msg: None)
    assert final_status == "done"

    conn = db.connect()
    work = conn.execute(
        "SELECT status, error, summary, duration_s FROM works WHERE id=?", (wid,)
    ).fetchone()
    assert work["status"] == "done"
    assert work["error"] is None
    assert work["summary"] is None
    assert work["duration_s"] == 12.0

    chunks = conn.execute(
        "SELECT text, length(embedding) AS blen FROM chunks WHERE work_id=?", (wid,)
    ).fetchall()
    assert len(chunks) >= 1
    assert chunks[0]["blen"] == 2048
    conn.close()


def test_transcribe_missing_whisper_checked_before_extract_audio(tmp_path, monkeypatch):
    extract_called = False

    def fail_extract(*_args, **_kwargs):
        nonlocal extract_called
        extract_called = True
        raise AssertionError("extract_audio must not run before whisper check")

    monkeypatch.setattr(transcribe, "extract_audio", fail_extract)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "faster_whisper" else object())

    with pytest.raises(RuntimeError, match=r"videokb\[whisper\]"):
        transcribe.transcribe(tmp_path / "demo.mp4")
    assert extract_called is False

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "faster_whisper":
            raise ImportError("No module named 'faster_whisper'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(transcribe, "_model", None)
    monkeypatch.setattr(transcribe, "_model_key", None)

    with pytest.raises(RuntimeError, match=r"videokb\[whisper\]"):
        transcribe.get_model()


def test_cli_runtime_value_os_errors_exit_cleanly(monkeypatch, capsys):
    for exc_cls in (RuntimeError, ValueError, OSError):
        def boom(_args, _cls=exc_cls):
            raise _cls(f"bad {_cls.__name__}")

        monkeypatch.setattr(cli, "cmd_status", boom)
        monkeypatch.setattr(sys, "argv", ["videokb", "status"])
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
        assert exc_info.value.code == 1
        err = capsys.readouterr().err
        assert f"错误: bad {exc_cls.__name__}" in err


def test_server_port_range_ipv6_and_conflict(monkeypatch):
    for bad_port in (0, -1, 65536, True):
        with pytest.raises(RuntimeError, match="端口号超出范围"):
            server.main(host="127.0.0.1", port=bad_port, open_browser=False)  # type: ignore[arg-type]

    assert server._format_url_host("::1") == "[::1]"
    assert server._format_url_host("::") == "[::1]"
    assert server._format_url_host("0.0.0.0") == "127.0.0.1"

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = sock.getsockname()[1]

        monkeypatch.setattr(server, "_probe_existing_videokb", lambda _h, _p: False)
        with pytest.raises(SystemExit) as exc_info:
            server.main(host="127.0.0.1", port=busy_port, open_browser=True)
        assert exc_info.value.code == 1

        monkeypatch.setattr(server, "_probe_existing_videokb", lambda _h, _p: True)
        with pytest.raises(SystemExit) as exc_info2:
            server.main(host="127.0.0.1", port=busy_port, open_browser=False)
        assert exc_info2.value.code == 1

        opened: list[str] = []
        monkeypatch.setattr(server.webbrowser, "open", lambda url: opened.append(url) or True)
        server.main(host="127.0.0.1", port=busy_port, open_browser=True)
        assert opened == [f"http://127.0.0.1:{busy_port}"]


def _load_eval_module(name: str):
    path = Path(__file__).resolve().parents[1] / "eval" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_eval_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_scripts_respect_videokb_data_dir(tmp_path, monkeypatch):
    harvest_bilibili = _load_eval_module("harvest_bilibili")
    run_eval = _load_eval_module("run_eval")

    custom_data = tmp_path / "custom_eval_data"
    monkeypatch.setenv("VIDEOKB_DATA_DIR", str(custom_data))
    monkeypatch.setattr(config, "DATA_DIR", config._ORIG_DATA_DIR)
    monkeypatch.setattr(config, "DB_PATH", config._ORIG_PATHS["DB_PATH"])

    assert run_eval._main_db() == (custom_data / "videokb.db").resolve()
    assert run_eval._eval_dir() == (custom_data / "eval").resolve()
    assert run_eval._main_fingerprint() == (0, 0)
    assert (custom_data / "videokb.db").is_file()

    src = inspect.getsource(harvest_bilibili)
    assert 'config.get_path("DB_PATH")' in src
    assert "trust_env=False" in src


def test_vision_logs_warning_and_fails_fast_on_connect_error(tmp_path, monkeypatch, caplog):
    from PIL import Image

    img_path = tmp_path / "kf.jpg"
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(img_path)

    monkeypatch.setenv("VISION_BASE_URL", "http://127.0.0.1:19999/v1")
    monkeypatch.setenv("VISION_MODEL", "qwen2.5vl")

    def raise_connect(*_args, **_kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(llm, "_make_client", lambda timeout, local: _RaisingClient(raise_connect))

    with caplog.at_level(logging.WARNING, logger="videokb.vision"):
        ocr, desc = vision.describe_frame(img_path)
    assert (ocr, desc) == ("", "")
    assert any("视觉理解失败" in rec.message for rec in caplog.records)


class _RaisingClient:
    def __init__(self, fn) -> None:
        self._fn = fn

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, *args, **kwargs):
        return self._fn(*args, **kwargs)
