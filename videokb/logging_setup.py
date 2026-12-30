"""Rotating file + console logging for VideoKB."""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import config

LOG_PATH = config.DATA_DIR / "videokb.log"

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def get_log_path() -> Path:
    return config.get_path("DATA_DIR") / "videokb.log"


def setup_logging(level: int = logging.INFO) -> str:
    log_path = get_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if root.handlers:  # 幂等：重复启动（uvicorn reload）不叠加 handler
        return str(log_path)
    root.setLevel(level)
    fh = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(fh)
    ch = logging.StreamHandler(sys.stderr)
    ch.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(ch)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    return str(log_path)
