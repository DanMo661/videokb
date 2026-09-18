"""Rotating file + console logging for VideoKB."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from .config import DATA_DIR

LOG_PATH = DATA_DIR / "videokb.log"

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(level: int = logging.INFO) -> str:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if root.handlers:  # 幂等：重复启动（uvicorn reload）不叠加 handler
        return str(LOG_PATH)
    root.setLevel(level)
    fh = RotatingFileHandler(LOG_PATH, maxBytes=5 * 1024 * 1024,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(ch)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    return str(LOG_PATH)
