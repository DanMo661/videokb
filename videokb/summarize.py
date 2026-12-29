"""Structured per-video summary via OpenAI-compatible text LLM."""
from __future__ import annotations

import json

from . import llm

PROMPT = """你是视频知识库管理员。根据以下视频素材生成结构化总结，只输出 JSON：
{{"one_sentence": "一句话概括（<=50字）", "key_points": ["要点1", ...最多5条], "tags": ["标签", ...最多5个]}}

标题：{title}
语音转写：
{asr}
画面文字摘录：
{ocr}
"""


def summarize(title: str, asr_text: str, ocr_text: str) -> dict | None:
    if not llm.is_text_configured():
        return None
    asr_text = asr_text[:4000]
    ocr_text = ocr_text[:1200]
    try:
        content = llm.chat_text(
            [{"role": "user", "content": PROMPT.format(
                title=title,
                asr=asr_text or "（无语音）",
                ocr=ocr_text or "（无画面文字）",
            )}],
            temperature=0.2,
            max_tokens=600,
            timeout=90.0,
        ).strip()
        content = content[content.index("{"): content.rindex("}") + 1]
        return json.loads(content)
    except Exception:  # noqa: BLE001
        return None
