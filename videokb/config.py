"""Path and 3-layer settings configuration (env > data/settings.json > defaults).

Keys are never printed, logged, or returned unmasked via public endpoints.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger("videokb.config")

PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def is_source_mode() -> bool:
    """Return True when running from a source checkout / editable install."""
    if "site-packages" in PACKAGE_ROOT.parts:
        return False
    return (PACKAGE_ROOT / "pyproject.toml").is_file() or (PACKAGE_ROOT / "data").is_dir()


_SOURCE_MODE = is_source_mode()
BASE_DIR = PACKAGE_ROOT if _SOURCE_MODE else Path.cwd()


def _load_dotenv() -> None:
    candidates = [BASE_DIR / ".env"]
    cwd_env = Path.cwd() / ".env"
    if cwd_env != candidates[0]:
        candidates.append(cwd_env)
    for env_file in candidates:
        if not env_file.is_file():
            continue
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            if k and v:
                os.environ.setdefault(k, v)
        break


_load_dotenv()
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def resolve_data_dir() -> Path:
    """Resolve data directory: VIDEOKB_DATA_DIR > source_root/data > cwd/data."""
    env_dir = os.environ.get("VIDEOKB_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if _SOURCE_MODE:
        return PACKAGE_ROOT / "data"
    return Path.cwd() / "data"


DATA_DIR = resolve_data_dir()
DB_PATH = DATA_DIR / "videokb.db"
ASSETS_DIR = DATA_DIR / "assets"
SOURCES_DIR = DATA_DIR / "sources"
MODELS_DIR = DATA_DIR / "models"
EXPORT_DIR = DATA_DIR / "export"
SETTINGS_PATH = DATA_DIR / "settings.json"

ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
VISION_MODEL = "glm-4.6v-flash"
TEXT_MODEL = "glm-4-flash"
WHISPER_MODEL = "small"
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"

API_KEY_FIELDS = ("text_api_key", "vision_api_key", "embed_api_key")
VALID_EMBED_MODES = ("local", "api")
VALID_VISION_MODES = ("hybrid", "local_ocr", "vlm_all")
VALID_SUBTITLE_FIRST = ("true", "false")
VALID_MEDIA_RETENTION = ("keep", "compress_480p", "audio_only")
VALID_WHISPER_MODELS = frozenset({
    "tiny", "tiny.en",
    "base", "base.en",
    "small", "small.en",
    "medium", "medium.en",
    "large-v1", "large-v2", "large-v3", "large-v3-turbo", "turbo",
    "distil-small.en", "distil-medium.en", "distil-large-v2", "distil-large-v3",
})

ENV_MAP: dict[str, str] = {
    "text_base_url": "TEXT_BASE_URL",
    "text_api_key": "TEXT_API_KEY",
    "text_model": "TEXT_MODEL",
    "vision_base_url": "VISION_BASE_URL",
    "vision_api_key": "VISION_API_KEY",
    "vision_model": "VISION_MODEL",
    "embed_mode": "EMBED_MODE",
    "embed_model": "EMBED_MODEL",
    "embed_base_url": "EMBED_BASE_URL",
    "embed_api_key": "EMBED_API_KEY",
    "whisper_model": "WHISPER_MODEL",
    "vision_mode": "VISION_MODE",
    "subtitle_first": "SUBTITLE_FIRST",
    "media_retention": "MEDIA_RETENTION",
    "export_dir": "EXPORT_DIR",
}

_ORIG_DATA_DIR = DATA_DIR
_ORIG_PATHS: dict[str, Path] = {
    "DB_PATH": DB_PATH,
    "ASSETS_DIR": ASSETS_DIR,
    "SOURCES_DIR": SOURCES_DIR,
    "MODELS_DIR": MODELS_DIR,
    "EXPORT_DIR": EXPORT_DIR,
    "SETTINGS_PATH": SETTINGS_PATH,
}


def get_path(name: str) -> Path:
    """Resolve runtime path dynamically, honoring monkeypatches and VIDEOKB_DATA_DIR."""
    if name == "DATA_DIR":
        if DATA_DIR != _ORIG_DATA_DIR:
            return DATA_DIR
        return resolve_data_dir()

    cur = globals()[name]
    if cur != _ORIG_PATHS[name]:
        return cur
    base_data = get_path("DATA_DIR")
    if base_data != _ORIG_DATA_DIR:
        return base_data / _ORIG_PATHS[name].relative_to(_ORIG_DATA_DIR)
    return cur


def get_inbox_dir() -> Path:
    return (PACKAGE_ROOT if _SOURCE_MODE else Path.cwd()) / "inbox"


def _default_settings() -> dict[str, str]:
    return {
        "text_base_url": "",
        "text_api_key": "",
        "text_model": "",
        "vision_base_url": "",
        "vision_api_key": "",
        "vision_model": "",
        "embed_mode": "local",
        "embed_model": EMBED_MODEL,
        "embed_base_url": "",
        "embed_api_key": "",
        "whisper_model": WHISPER_MODEL,
        "vision_mode": "hybrid",
        "subtitle_first": "true",
        "media_retention": "keep",
        "export_dir": str(get_path("EXPORT_DIR")),
    }


def _read_settings_file() -> dict[str, Any]:
    path = get_path("SETTINGS_PATH")
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("配置文件 %s 损坏或不可读，已回退默认配置: %s", path, exc)
        return {}
    if not isinstance(data, dict):
        logger.warning("配置文件 %s 顶层格式不是 JSON 对象，已忽略", path)
        return {}
    return data


def load_settings() -> dict[str, str]:
    """Load merged configuration with priority: env > data/settings.json > defaults."""
    cfg = _default_settings()
    file_cfg = _read_settings_file()

    for key in cfg:
        if key in file_cfg and file_cfg[key] is not None:
            cfg[key] = str(file_cfg[key]).strip()

    for key, env_name in ENV_MAP.items():
        val = os.environ.get(env_name, "").strip()
        if val:
            cfg[key] = val

    # Backward compatibility: ZHIPU_API_KEY maps to Zhipu OpenAI-compatible endpoint
    # when explicit text/vision endpoint & key are not configured.
    zhipu_key = os.environ.get("ZHIPU_API_KEY", "").strip()
    if zhipu_key:
        if not cfg["text_api_key"] and not cfg["text_base_url"]:
            cfg["text_api_key"] = zhipu_key
            cfg["text_base_url"] = ZHIPU_BASE_URL
            if not cfg["text_model"]:
                cfg["text_model"] = TEXT_MODEL
        if not cfg["vision_api_key"] and not cfg["vision_base_url"]:
            cfg["vision_api_key"] = zhipu_key
            cfg["vision_base_url"] = ZHIPU_BASE_URL
            if not cfg["vision_model"]:
                cfg["vision_model"] = VISION_MODEL

    if cfg["embed_mode"] not in VALID_EMBED_MODES:
        cfg["embed_mode"] = "local"
    if not cfg["embed_model"]:
        cfg["embed_model"] = EMBED_MODEL
    if not cfg["whisper_model"]:
        cfg["whisper_model"] = WHISPER_MODEL
    if cfg["vision_mode"] not in VALID_VISION_MODES:
        cfg["vision_mode"] = "hybrid"
    sub_val = cfg["subtitle_first"].lower()
    cfg["subtitle_first"] = sub_val if sub_val in VALID_SUBTITLE_FIRST else "true"
    if cfg["media_retention"] not in VALID_MEDIA_RETENTION:
        cfg["media_retention"] = "keep"
    if not cfg["export_dir"]:
        cfg["export_dir"] = str(get_path("EXPORT_DIR"))
    return cfg


def get_env_overridden_keys() -> list[str]:
    """Return setting keys currently overridden by non-empty environment variables."""
    overridden = [key for key, env_name in ENV_MAP.items() if os.environ.get(env_name, "").strip()]
    if os.environ.get("ZHIPU_API_KEY", "").strip():
        file_cfg = _read_settings_file()
        if (
            not os.environ.get("TEXT_API_KEY", "").strip()
            and not os.environ.get("TEXT_BASE_URL", "").strip()
            and not str(file_cfg.get("text_api_key") or "").strip()
            and not str(file_cfg.get("text_base_url") or "").strip()
        ):
            for k in ("text_base_url", "text_api_key", "text_model"):
                if k not in overridden and (
                    k != "text_model" or not str(file_cfg.get("text_model") or "").strip()
                ):
                    overridden.append(k)
        if (
            not os.environ.get("VISION_API_KEY", "").strip()
            and not os.environ.get("VISION_BASE_URL", "").strip()
            and not str(file_cfg.get("vision_api_key") or "").strip()
            and not str(file_cfg.get("vision_base_url") or "").strip()
        ):
            for k in ("vision_base_url", "vision_api_key", "vision_model"):
                if k not in overridden and (
                    k != "vision_model" or not str(file_cfg.get("vision_model") or "").strip()
                ):
                    overridden.append(k)
    return overridden


def mask_api_key(key: str | None) -> str:
    """Mask an API key for safe display (e.g. sk-****1234)."""
    if not key:
        return ""
    s = str(key).strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "****"
    prefix = s[:3] if len(s) >= 10 else ""
    return f"{prefix}****{s[-4:]}"


def is_masked_value(value: Any) -> bool:
    return isinstance(value, str) and "****" in value


def get_public_settings() -> dict[str, str]:
    """Return effective settings with all *_api_key fields masked."""
    cfg = load_settings()
    for field in API_KEY_FIELDS:
        cfg[field] = mask_api_key(cfg.get(field, ""))
    return cfg


def _backup_if_corrupt(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        logger.warning("配置文件 %s 顶层非 JSON 对象，备份至 .bak 后覆盖", path)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("配置文件 %s 已损坏，备份至 .bak 后覆盖: %s", path, exc)
    bak_path = path.with_name(path.name + ".bak")
    try:
        shutil.copy2(path, bak_path)
    except OSError as exc:
        logger.warning("备份损坏配置 %s 失败: %s", path, exc)
    return {}


def save_settings(patch: dict[str, Any]) -> dict[str, str]:
    """Persist partial settings updates to data/settings.json.

    Masked key placeholders (containing '****') keep the existing secret untouched.
    Empty export_dir clears the override and restores the default export directory.
    """
    if not isinstance(patch, dict):
        raise TypeError("settings patch must be a JSON object")

    path = get_path("SETTINGS_PATH")
    updated = dict(_backup_if_corrupt(path))
    valid_keys = set(ENV_MAP.keys())

    for key, value in patch.items():
        if key not in valid_keys or value is None:
            continue
        if isinstance(value, (list, dict, tuple, set, bool)):
            raise TypeError(f"配置项 {key} 类型非法: 不支持 {type(value).__name__}")
        sval = str(value).strip()
        if key == "embed_mode":
            if not sval:
                updated.pop("embed_mode", None)
                continue
            if sval not in VALID_EMBED_MODES:
                raise ValueError(f"embed_mode must be one of {VALID_EMBED_MODES}")
        if key == "whisper_model":
            if not sval:
                updated.pop("whisper_model", None)
                continue
            if sval not in VALID_WHISPER_MODELS and not Path(sval).expanduser().is_dir():
                raise ValueError(f"不支持的 whisper_model: {sval}")
        if key == "vision_mode":
            if not sval:
                updated.pop("vision_mode", None)
                continue
            if sval not in VALID_VISION_MODES:
                raise ValueError(f"vision_mode must be one of {VALID_VISION_MODES}")
        if key == "subtitle_first":
            if not sval:
                updated.pop("subtitle_first", None)
                continue
            if sval not in VALID_SUBTITLE_FIRST:
                raise ValueError(f"subtitle_first must be one of {VALID_SUBTITLE_FIRST}")
        if key == "media_retention":
            if not sval:
                updated.pop("media_retention", None)
                continue
            if sval not in VALID_MEDIA_RETENTION:
                raise ValueError(f"media_retention must be one of {VALID_MEDIA_RETENTION}")
        if key == "embed_model" and not sval:
            updated.pop("embed_model", None)
            continue
        if key in API_KEY_FIELDS and is_masked_value(sval):
            continue
        if key == "export_dir" and not sval:
            updated.pop("export_dir", None)
            continue
        updated[key] = sval

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(updated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return get_public_settings()
