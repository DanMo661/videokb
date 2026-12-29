"""Pytest isolation fixtures: all tests run in tmp_path without touching real data/."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from videokb import config, embedder, logging_setup

_CONFIG_ENV_KEYS = (
    "TEXT_BASE_URL",
    "TEXT_API_KEY",
    "TEXT_MODEL",
    "VISION_BASE_URL",
    "VISION_API_KEY",
    "VISION_MODEL",
    "EMBED_MODE",
    "EMBED_MODEL",
    "EMBED_BASE_URL",
    "EMBED_API_KEY",
    "WHISPER_MODEL",
    "EXPORT_DIR",
    "VIDEOKB_DATA_DIR",
    "ZHIPU_API_KEY",
)


def _system_temp_writable() -> bool:
    for env_key in ("TMPDIR", "TEMP", "TMP"):
        val = os.environ.get(env_key)
        if not val:
            continue
        p = Path(val)
        if not p.is_dir():
            continue
        try:
            probe = p / f".pytest_probe_{os.getpid()}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return True
        except OSError:
            continue
    return False


def pytest_configure(config) -> None:
    """Fallback basetemp when OS %TEMP% is read-only (e.g. sandboxed Windows runs)."""
    if config.option.basetemp:
        return
    if _system_temp_writable():
        return
    fallback = Path(__file__).resolve().parents[1] / ".pytest_cache" / "tmp"
    fallback.mkdir(parents=True, exist_ok=True)
    config.option.basetemp = str(fallback)


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path, monkeypatch):
    """Isolate config paths and env vars per test so real data/videokb.db is never touched."""
    for key in _CONFIG_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    data_dir = tmp_path / "data"
    for d in ("assets", "sources", "models", "export"):
        (data_dir / d).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "DB_PATH", data_dir / "videokb.db")
    monkeypatch.setattr(config, "ASSETS_DIR", data_dir / "assets")
    monkeypatch.setattr(config, "SOURCES_DIR", data_dir / "sources")
    monkeypatch.setattr(config, "MODELS_DIR", data_dir / "models")
    monkeypatch.setattr(config, "EXPORT_DIR", data_dir / "export")
    monkeypatch.setattr(config, "SETTINGS_PATH", data_dir / "settings.json")
    monkeypatch.setattr(logging_setup, "LOG_PATH", data_dir / "videokb.log")
    monkeypatch.setattr(embedder, "_model", None)
    monkeypatch.setattr(embedder, "_model_key", None)
    yield data_dir
