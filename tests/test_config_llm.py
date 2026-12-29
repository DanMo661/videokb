"""Tests for 3-layer config, key masking, Zero-Key/Ollama, proxy bypass, and privacy scan."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from videokb import config, llm


def test_three_layer_priority(monkeypatch):
    cfg = config.load_settings()
    assert cfg["embed_mode"] == "local"
    assert cfg["embed_model"] == "BAAI/bge-small-zh-v1.5"
    assert cfg["whisper_model"] == "small"
    assert cfg["text_api_key"] == ""
    assert cfg["export_dir"] == str(config.get_path("EXPORT_DIR"))

    config.SETTINGS_PATH.write_text(
        json.dumps({"text_model": "from-file", "whisper_model": "base"}),
        encoding="utf-8",
    )
    cfg = config.load_settings()
    assert cfg["text_model"] == "from-file"
    assert cfg["whisper_model"] == "base"

    monkeypatch.setenv("TEXT_MODEL", "from-env")
    cfg = config.load_settings()
    assert cfg["text_model"] == "from-env"
    assert cfg["whisper_model"] == "base"


def test_api_key_masking_and_non_overwrite():
    pub = config.save_settings({
        "text_base_url": "https://api.example.com/v1",
        "text_api_key": "sk-secret-abcdef1234",
        "text_model": "model-a",
        "vision_api_key": "short",
    })
    assert pub["text_api_key"] == "sk-****1234"
    assert pub["vision_api_key"] == "****"
    assert "abcdef" not in pub["text_api_key"]

    pub2 = config.save_settings({
        "text_api_key": pub["text_api_key"],
        "text_model": "model-b",
    })
    assert pub2["text_api_key"] == "sk-****1234"
    assert pub2["text_model"] == "model-b"
    assert config.load_settings()["text_api_key"] == "sk-secret-abcdef1234"

    config.save_settings({"text_api_key": ""})
    assert config.load_settings()["text_api_key"] == ""

    with pytest.raises(TypeError):
        config.save_settings(["not-a-dict"])  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        config.save_settings({"embed_mode": "invalid_mode"})


def test_empty_export_dir_restores_default():
    config.save_settings({"export_dir": "D:/custom_export"})
    assert config.load_settings()["export_dir"] == "D:/custom_export"

    pub = config.save_settings({"export_dir": ""})
    assert pub["export_dir"] == str(config.get_path("EXPORT_DIR"))
    saved_raw = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert "export_dir" not in saved_raw


def test_corrupt_settings_json_warns_and_backs_up(caplog):
    config.SETTINGS_PATH.write_text("{corrupt json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="videokb.config"):
        cfg = config.load_settings()
    assert cfg["embed_mode"] == "local"
    assert any("损坏" in rec.message for rec in caplog.records)

    config.save_settings({"whisper_model": "tiny"})
    bak = config.SETTINGS_PATH.with_name("settings.json.bak")
    assert bak.is_file()
    assert bak.read_text(encoding="utf-8") == "{corrupt json"
    assert config.load_settings()["whisper_model"] == "tiny"


def test_videokb_data_dir_and_no_import_side_effects(tmp_path, monkeypatch):
    target_dir = tmp_path / "custom_data_root"
    monkeypatch.setenv("VIDEOKB_DATA_DIR", str(target_dir))
    assert config.resolve_data_dir() == target_dir.resolve()

    # Subprocess import with non-existent VIDEOKB_DATA_DIR must NOT create data/ eagerly
    env = dict(os.environ)
    env["VIDEOKB_DATA_DIR"] = str(tmp_path / "lazy_data_dir")
    res = subprocess.run(
        [sys.executable, "-c", "import videokb.config as c; print(c.DATA_DIR)"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert str((tmp_path / "lazy_data_dir").resolve()) in res.stdout
    assert not (tmp_path / "lazy_data_dir").exists()


def test_zero_key_and_local_ollama_detection(monkeypatch):
    assert llm.is_text_configured() is False
    assert llm.is_vision_configured() is False

    # URL + key without model -> False (R2-#1)
    monkeypatch.setenv("TEXT_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("TEXT_API_KEY", "sk-1234567890")
    assert llm.is_text_configured() is False

    # Adding model makes text configured
    monkeypatch.setenv("TEXT_MODEL", "gpt-4o-mini")
    assert llm.is_text_configured() is True
    assert llm.is_vision_configured() is False

    # Filling vision_model reuses same-origin text_base_url and text_api_key
    monkeypatch.setenv("VISION_MODEL", "gpt-4o-mini")
    assert llm.is_vision_configured() is True
    v_url, v_key, v_model = llm._endpoint_parts("vision", config.load_settings())
    assert v_url == "https://api.openai.com/v1"
    assert v_key == "sk-1234567890"
    assert v_model == "gpt-4o-mini"

    # Embed API requires model too
    embed_cfg = {
        **config.load_settings(),
        "embed_mode": "api",
        "embed_base_url": "https://api.openai.com/v1",
        "embed_api_key": "sk-123",
        "embed_model": "",
    }
    assert llm.is_embed_api_configured(embed_cfg) is False
    embed_cfg["embed_model"] = "text-embedding-3-small"
    assert llm.is_embed_api_configured(embed_cfg) is True

    monkeypatch.delenv("TEXT_API_KEY")
    for url in (
        "http://localhost:11434/v1",
        "http://127.0.0.1:11434/v1",
        "http://[::1]:11434/v1",
    ):
        monkeypatch.setenv("TEXT_BASE_URL", url)
        monkeypatch.setenv("VISION_BASE_URL", url)
        monkeypatch.delenv("TEXT_MODEL", raising=False)
        monkeypatch.delenv("VISION_MODEL", raising=False)
        assert llm.is_text_configured() is False
        assert llm.is_vision_configured() is False
        monkeypatch.setenv("TEXT_MODEL", "qwen2.5")
        monkeypatch.setenv("VISION_MODEL", "qwen2.5vl")
        assert llm.is_text_configured() is True
        assert llm.is_vision_configured() is True


def test_vision_cross_origin_does_not_leak_text_api_key(monkeypatch):
    monkeypatch.setenv("TEXT_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("TEXT_API_KEY", "sk-secret-text-only")
    monkeypatch.setenv("TEXT_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("VISION_BASE_URL", "https://third-party.example.com/v1")
    monkeypatch.setenv("VISION_MODEL", "gpt-4o")

    cfg = config.load_settings()
    v_url, v_key, v_model = llm._endpoint_parts("vision", cfg)
    assert v_url == "https://third-party.example.com/v1"
    assert v_key == ""
    assert v_model == "gpt-4o"
    assert llm.is_vision_configured(cfg) is False

    # Normalized same origin (default :443) still shares key when vision_api_key is blank
    monkeypatch.setenv("VISION_BASE_URL", "https://api.openai.com:443/v1")
    cfg_same = config.load_settings()
    _, v_key_same, _ = llm._endpoint_parts("vision", cfg_same)
    assert v_key_same == "sk-secret-text-only"
    assert llm.is_vision_configured(cfg_same) is True


def test_save_settings_strict_validation_and_defaults(tmp_path):
    with pytest.raises(TypeError):
        config.save_settings({"text_model": ["bad"]})
    with pytest.raises(TypeError):
        config.save_settings({"text_model": {"bad": 1}})
    with pytest.raises(TypeError):
        config.save_settings({"text_model": True})
    with pytest.raises(ValueError):
        config.save_settings({"whisper_model": "nonexistent_whisper"})

    local_whisper_dir = tmp_path / "custom_whisper"
    local_whisper_dir.mkdir()
    pub = config.save_settings({
        "whisper_model": str(local_whisper_dir),
        "embed_model": "custom/embed",
    })
    assert pub["whisper_model"] == str(local_whisper_dir)
    assert pub["embed_model"] == "custom/embed"

    pub_reset = config.save_settings({"whisper_model": "", "embed_model": ""})
    assert pub_reset["whisper_model"] == config.WHISPER_MODEL
    assert pub_reset["embed_model"] == config.EMBED_MODEL


def test_env_overridden_keys(monkeypatch):
    assert config.get_env_overridden_keys() == []
    monkeypatch.setenv("TEXT_MODEL", "from-env")
    assert "text_model" in config.get_env_overridden_keys()
    monkeypatch.setenv("ZHIPU_API_KEY", "zhipu-key-1234")
    overridden = config.get_env_overridden_keys()
    assert {"text_base_url", "text_api_key", "text_model"} <= set(overridden)


def test_loopback_bypasses_system_proxy(monkeypatch):
    recorded_trust_env: list[bool] = []

    class FakeResp:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": "ok"}}], "data": [{"index": 0, "embedding": [1.0]}]}

    class FakeClient:
        def __init__(self, *, timeout, trust_env=True):
            recorded_trust_env.append(trust_env)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            return FakeResp()

    monkeypatch.setattr(httpx, "Client", FakeClient)

    local_cfg = {
        **config.load_settings(),
        "text_base_url": "http://127.0.0.1:11434/v1",
        "text_model": "qwen2.5",
        "embed_mode": "api",
        "embed_base_url": "http://localhost:11434/v1",
        "embed_model": "bge",
    }
    assert llm.chat_text([{"role": "user", "content": "hi"}], settings=local_cfg) == "ok"
    assert llm.embed_api(["hi"], settings=local_cfg) == [[1.0]]
    assert recorded_trust_env == [False, False]

    cloud_cfg = {
        **config.load_settings(),
        "text_base_url": "https://api.example.com/v1",
        "text_api_key": "sk-123456",
        "text_model": "gpt-4o-mini",
    }
    assert llm.chat_text([{"role": "user", "content": "hi"}], settings=cloud_cfg) == "ok"
    assert recorded_trust_env[-1] is True


def test_legacy_zhipu_api_key_compat(monkeypatch):
    monkeypatch.setenv("ZHIPU_API_KEY", "zhipu-test-key-9999")
    cfg = config.load_settings()
    assert cfg["text_base_url"] == config.ZHIPU_BASE_URL
    assert cfg["text_api_key"] == "zhipu-test-key-9999"
    assert cfg["text_model"] == config.TEXT_MODEL
    assert cfg["vision_base_url"] == config.ZHIPU_BASE_URL
    assert cfg["vision_api_key"] == "zhipu-test-key-9999"
    assert cfg["vision_model"] == config.VISION_MODEL
    assert llm.is_text_configured(cfg) is True

    monkeypatch.setenv("TEXT_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("TEXT_MODEL", "qwen2.5")
    cfg2 = config.load_settings()
    assert cfg2["text_base_url"] == "http://localhost:11434/v1"
    assert cfg2["text_api_key"] == ""
    assert cfg2["text_model"] == "qwen2.5"


def test_no_hardcoded_private_paths_in_source():
    root = Path(__file__).resolve().parents[1]
    forbidden = re.compile(
        r"(?:\.claude|\.zcode|vision-support|D:\\Apps\\Obsidian|C:/Users/|C:\\Users\\|/Users/|Administrator)",
        re.IGNORECASE,
    )
    targets: list[Path] = []
    for folder in ("videokb", "eval"):
        for p in (root / folder).rglob("*"):
            if p.is_file() and p.suffix in {".py", ".html", ".js"} and p.name != "tailwind.js":
                targets.append(p)
    for fname in ("pyproject.toml", ".env.example", "requirements.txt", "CLAUDE.md", "README.md"):
        p = root / fname
        if p.exists():
            targets.append(p)

    offenders = []
    for path in targets:
        text = path.read_text(encoding="utf-8", errors="replace")
        m = forbidden.search(text)
        if m:
            offenders.append(f"{path.relative_to(root)}: {m.group(0)!r}")
    assert not offenders, f"Found private paths: {offenders}"
