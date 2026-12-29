"""Embeddings via fastembed (ONNXRuntime, zero PyTorch) or OpenAI-compatible API."""
from __future__ import annotations

import os
import sys
import threading
from typing import Any

import numpy as np

from . import config, llm

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

_model: Any = None
_model_key: tuple[str, str] | None = None
_model_lock = threading.Lock()


def _ensure_hf_endpoint() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    # Sync if huggingface_hub was imported before HF_ENDPOINT was set
    hfc = sys.modules.get("huggingface_hub.constants")
    if hfc is not None and os.environ.get("HF_ENDPOINT"):
        hfc.ENDPOINT = os.environ["HF_ENDPOINT"]


def get_model():
    global _model, _model_key
    settings = config.load_settings()
    model_name = settings["embed_model"] or config.EMBED_MODEL
    models_dir = config.get_path("MODELS_DIR")
    key = (model_name, str(models_dir))

    if _model is not None and _model_key == key:
        return _model

    with _model_lock:
        if _model is not None and _model_key == key:
            return _model
        models_dir.mkdir(parents=True, exist_ok=True)
        _ensure_hf_endpoint()
        from fastembed import TextEmbedding

        _model = TextEmbedding(model_name=model_name, cache_dir=str(models_dir))
        _model_key = key
        return _model


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    if vecs.size == 0:
        return vecs.astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return (vecs / np.maximum(norms, 1e-12)).astype(np.float32)


def embed(texts: list[str], is_query: bool = False) -> np.ndarray:
    """L2-normalized float32 embeddings, shape (n, dim)."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    inputs = [QUERY_PREFIX + t for t in texts] if is_query else list(texts)
    settings = config.load_settings()
    if settings.get("embed_mode") == "api":
        raw = llm.embed_api(inputs, settings=settings)
        return _l2_normalize(np.asarray(raw, dtype=np.float32))

    model = get_model()
    vecs = list(model.embed(inputs, batch_size=32))
    return _l2_normalize(np.asarray(vecs, dtype=np.float32))


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32)
