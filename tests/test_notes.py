"""Tests for notes transcript interval attachment, anchor validation, and generation."""
from __future__ import annotations

import json

import numpy as np

from videokb import db, llm, notes


def test_build_transcript_interval_and_gap_attachment():
    segs = [
        {"start": 10.0, "end": 15.0, "text": "第一段讲解矩阵乘法"},
        {"start": 25.0, "end": 30.0, "text": "第二段讲解反向传播"},
    ]
    kfs = [
        # 11.4s is 1.4s away from segment start 10.0s (old round(t_s)==round(start) missed this!)
        {"t_s": 11.4, "ocr_text": "Y = W * X", "visual_desc": "公式PPT"},
        # Duplicate frame inside same segment should be deduplicated
        {"t_s": 13.8, "ocr_text": "Y = W * X", "visual_desc": "公式PPT"},
        # Frame in pause gap at 21.0s (4s before seg[1]=25s, 6s after seg[0]=15s -> snaps to seg[1])
        {"t_s": 21.0, "ocr_text": "dL/dW", "visual_desc": "推导代码"},
        # Frame 60s beyond last segment (>15s gap threshold -> must not attach)
        {"t_s": 90.0, "ocr_text": "END_CARD", "visual_desc": "片尾"},
    ]

    transcript = notes._build_transcript(segs, kfs)
    lines = transcript.splitlines()
    assert len(lines) == 2

    assert "Y = W * X ｜ 公式PPT" in lines[0]
    assert lines[0].count("Y = W * X") == 1
    assert "dL/dW ｜ 推导代码" in lines[1]
    assert "END_CARD" not in transcript


def test_validate_anchors_snap_and_drop():
    segs = [
        {"start": 5.0, "end": 12.0, "text": "卷积神经网络使用局部感受野提取图像特征"},
        {"start": 20.0, "end": 28.0, "text": "梯度裁剪可以防止训练过程中的梯度爆炸"},
    ]
    cards = [
        {"t_s": 10.0, "point": "局部感受野", "detail": "有效锚点保留"},
        # Out-of-bounds (> duration=30), overlaps seg[1] well -> snaps to 20.0
        {"t_s": 45.0, "point": "梯度裁剪防止梯度爆炸", "detail": "稳定训练"},
        # Out-of-bounds, unrelated gibberish (overlap < 0.15) -> dropped
        {"t_s": 99.0, "point": "量子纠缠超导材料", "detail": "完全无关内容"},
    ]

    valid = notes._validate_anchors(cards, segs, duration=30.0)
    assert len(valid) == 2
    assert valid[0]["t_s"] == 10.0
    assert valid[1]["t_s"] == 20.0


def test_generate_zero_key_and_mocked_llm(monkeypatch):
    conn = db.connect()
    conn.execute(
        "INSERT INTO works (source_type, source_ref, title, duration_s, status) "
        "VALUES ('file', 'demo.mp4', 'Demo', 30.0, 'chunked')"
    )
    wid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.commit()

    segs = [{"start": 2.0, "end": 10.0, "text": "学习率预热有助于训练稳定"}]
    kfs = [{"t_s": 3.4, "ocr_text": "Warmup LR", "visual_desc": "图表"}]

    # Zero-Key mode returns 0 cleanly
    assert notes.generate(conn, wid, "Demo", segs, kfs) == 0
    assert not notes.has_notes(conn, wid)

    # Mock configured LLM + embedder
    monkeypatch.setattr(llm, "is_text_configured", lambda settings=None: True)
    monkeypatch.setattr(
        llm,
        "chat_text",
        lambda *args, **kwargs: json.dumps([
            {"t": 2, "point": "学习率预热", "detail": "训练初期线性增大有助于稳定"},
            {"t": 120, "point": "无关越界卡片", "detail": "火星殖民基地"},
        ], ensure_ascii=False),
    )
    monkeypatch.setattr(
        "videokb.embedder.embed",
        lambda texts, is_query=False: np.ones((len(texts), 512), dtype=np.float32),
    )

    count = notes.generate(conn, wid, "Demo", segs, kfs)
    assert count == 1
    assert notes.has_notes(conn, wid)
    row = conn.execute("SELECT t_s, point, length(embedding) AS blen FROM notes WHERE work_id=?", (wid,)).fetchone()
    assert row["point"] == "学习率预热"
    assert row["blen"] == 2048
    conn.close()
