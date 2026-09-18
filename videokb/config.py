"""Path and credential configuration. Keys never get printed or logged."""
from __future__ import annotations

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "videokb.db"
ASSETS_DIR = DATA_DIR / "assets"
SOURCES_DIR = DATA_DIR / "sources"
MODELS_DIR = DATA_DIR / "models"
EXPORT_DIR = DATA_DIR / "export"

VISION_MODEL = "glm-4.6v-flash"
TEXT_MODEL = "glm-4-flash"
ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"

WHISPER_MODEL = "medium"
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"

for d in (DATA_DIR, ASSETS_DIR, SOURCES_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# HF 离线/镜像开关必须先于任何 huggingface_hub import 生效（常量在 import 时固化）。
# 模型已缓存 → 强制离线（被墙环境下在线检查会干等几分钟）；未缓存 → 走 hf-mirror 下载。
_bge_cached = (MODELS_DIR / "models--BAAI--bge-small-zh-v1.5").is_dir()
_whisper_cached = (MODELS_DIR / "models--Systran--faster-whisper-medium").is_dir()
if _bge_cached and _whisper_cached:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
else:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def _load_dotenv() -> None:
    env = BASE_DIR / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


def zhipu_api_key() -> str | None:
    key = os.environ.get("ZHIPU_API_KEY")
    if key:
        return key
    cfg_path = Path.home() / ".claude" / "skills" / "vision-support" / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            for m in cfg.get("models", []):
                if m.get("apiKey"):
                    return m["apiKey"]
        except (json.JSONDecodeError, OSError):
            pass
    return None
