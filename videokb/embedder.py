"""Local Chinese embeddings via bge-small-zh-v1.5 (sentence-transformers)."""
from __future__ import annotations

import numpy as np

from .config import EMBED_MODEL, MODELS_DIR

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

_model = None


def get_model():
    global _model
    if _model is None:
        # 离线/镜像策略由 config.py 在所有 HF import 之前统一设定
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL, cache_folder=str(MODELS_DIR))
    return _model


def embed(texts: list[str], is_query: bool = False) -> np.ndarray:
    """L2-normalized float32 embeddings, shape (n, dim)."""
    if is_query:
        texts = [QUERY_PREFIX + t for t in texts]
    vecs = get_model().encode(texts, batch_size=32,
                              normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32)
