"""Tests for evidence-enriched chunking strategies, legacy aliases, and silent fallback."""
from __future__ import annotations

from videokb import chunking


def _sample_data():
    segments = [
        {"start": 0.0, "end": 8.0, "text": "大家好今天讲注意力机制"},
        {"start": 9.0, "end": 18.0, "text": "核心是 Query Key Value 点积"},
        {"start": 24.0, "end": 28.0, "text": "多头注意力可以并行计算"},
        {"start": 32.0, "end": 38.0, "text": "缩放因子避免点积过大"},
    ]
    keyframes = [
        {"t_s": 2.5, "ocr_text": "Attention(Q,K,V)", "visual_desc": "公式PPT"},
        {"t_s": 5.0, "ocr_text": "Attention(Q,K,V)", "visual_desc": "公式PPT"},
        {"t_s": 26.0, "ocr_text": "Multi-Head", "visual_desc": "架构图"},
    ]
    return segments, keyframes, 40.0


def test_six_strategies_and_evidence_factors():
    segs, kfs, dur = _sample_data()

    assert set(chunking.STRATEGIES) == {
        "full", "asr", "asr+ocr", "asr+visual", "asr+ts", "uniform"
    }

    full = chunking.build_chunks(segs, kfs, dur, "full")
    assert len(full) == 3  # split at 18->24s and 28->32s pauses (GAP_S=3.0)
    assert full[0]["text"].startswith("[0-18秒] ")
    assert "语音：" in full[0]["text"]
    assert "画面文字：Attention(Q,K,V)" in full[0]["text"]
    assert full[0]["ocr_text"] == "Attention(Q,K,V)"  # deduplicated
    assert full[0]["visual_text"] == "公式PPT"

    asr = chunking.build_chunks(segs, kfs, dur, "asr")
    assert len(asr) == 3
    assert asr[0]["ocr_text"] == ""
    assert asr[0]["visual_text"] == ""
    assert not asr[0]["text"].startswith("[")
    assert asr[0]["text"].startswith("语音：")

    asr_ocr = chunking.build_chunks(segs, kfs, dur, "asr+ocr")
    assert asr_ocr[0]["ocr_text"] == "Attention(Q,K,V)"
    assert asr_ocr[0]["visual_text"] == ""
    assert not asr_ocr[0]["text"].startswith("[")

    asr_vis = chunking.build_chunks(segs, kfs, dur, "asr+visual")
    assert asr_vis[0]["ocr_text"] == ""
    assert asr_vis[0]["visual_text"] == "公式PPT"
    assert not asr_vis[0]["text"].startswith("[")

    asr_ts = chunking.build_chunks(segs, kfs, dur, "asr+ts")
    assert asr_ts[0]["text"].startswith("[0-18秒] ")
    assert asr_ts[0]["ocr_text"] == ""
    assert asr_ts[0]["visual_text"] == ""

    uniform = chunking.build_chunks(segs, kfs, dur, "uniform")
    assert len(uniform) == 2  # [0, 30], [30, 40]
    assert uniform[0]["start_s"] == 0.0
    assert uniform[0]["end_s"] == 30.0
    assert uniform[1]["start_s"] == 30.0
    assert uniform[1]["end_s"] == 40.0
    assert not uniform[0]["text"].startswith("[")


def test_legacy_strategy_aliases():
    segs, kfs, dur = _sample_data()
    assert chunking.build_chunks(segs, kfs, dur, "aligned") == chunking.build_chunks(
        segs, kfs, dur, "full"
    )
    assert chunking.build_chunks(segs, kfs, dur, "asr_only") == chunking.build_chunks(
        segs, kfs, dur, "asr"
    )


def test_no_speech_fallback():
    kfs = [
        {"t_s": 4.0, "ocr_text": "实验结果对比", "visual_desc": "折线图"},
        {"t_s": 12.0, "ocr_text": "消融表", "visual_desc": "表格"},
    ]
    chunks = chunking.build_chunks([], kfs, 20.0, "full")
    assert len(chunks) == 1
    assert chunks[0]["start_s"] == 0.0
    assert chunks[0]["end_s"] == 20.0
    assert "画面文字：实验结果对比；消融表" in chunks[0]["text"]
    assert chunking.build_chunks([], [], 20.0, "full") == []
