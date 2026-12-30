"""Platform subtitle parsing (VTT/SRT/YouTube json3) and yt-dlp subtitle-first fetcher."""
from __future__ import annotations

import html
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger("videokb.subtitles")

_TAG_RE = re.compile(r"<[^>]+>")
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_TS_RE = re.compile(
    r"(?:(\d{1,3}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,3}):)?(\d{2}):(\d{2})[.,](\d{3})"
)

SUBTITLE_LANG_PREF = ("zh-Hans", "zh-CN", "zh", "zh-Hant", "en")
SUBTITLE_EXT_PREF = (".json3", ".vtt", ".srt")
# Longest prefixes first so `zh-Hant` is not shadowed by `zh`
_LANG_MATCH_ORDER = sorted(
    enumerate(SUBTITLE_LANG_PREF),
    key=lambda item: len(item[1]),
    reverse=True,
)
_LANG_REGEXES = [
    (rank, lang.lower(), re.compile(rf"(?:^|[._-]){re.escape(lang.lower())}(?=[._-]|$)", re.IGNORECASE))
    for rank, lang in _LANG_MATCH_ORDER
]


def _parse_hms(h: str | None, m: str, s: str, ms: str) -> float:
    return (int(h) if h else 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _clean_cue_lines(raw_text: str) -> list[str]:
    text = html.unescape(raw_text or "")
    text = _TAG_RE.sub("", text)
    text = _ASS_TAG_RE.sub("", text)
    lines: list[str] = []
    for raw_ln in text.splitlines():
        ln = _WS_RE.sub(" ", raw_ln).strip()
        if ln:
            lines.append(ln)
    return lines


def _append_segment(
    out: list[dict],
    last_lines: list[str],
    start: float,
    end: float,
    lines: list[str],
) -> list[str]:
    if not lines:
        return last_lines
    # Deduplicate rolling overlap from VTT/auto-captions where cue repeats previous line(s)
    trimmed = list(lines)
    if last_lines and trimmed and trimmed[0] == last_lines[-1]:
        trimmed = trimmed[1:]
    if not trimmed:
        if out and start <= out[-1]["end"] + 1.5:
            out[-1]["end"] = max(out[-1]["end"], round(end, 3))
        return lines
    joined = " ".join(trimmed).strip()
    if not joined:
        return last_lines
    if out and out[-1]["text"] == joined and start <= out[-1]["end"] + 1.5:
        out[-1]["end"] = max(out[-1]["end"], round(end, 3))
        return lines
    s_val = max(0.0, round(start, 3))
    e_val = max(s_val + 0.1, round(end, 3))
    out.append({"start": s_val, "end": e_val, "text": joined})
    return lines


def _parse_vtt_or_srt(raw: str) -> list[dict]:
    blocks = re.split(r"\r?\n\s*\r?\n", raw.lstrip("\ufeff").strip())
    out: list[dict] = []
    last_lines: list[str] = []
    for block in blocks:
        lines = block.splitlines()
        ts_idx = -1
        ts_match = None
        for idx, ln in enumerate(lines):
            m = _TS_RE.search(ln)
            if m:
                ts_idx = idx
                ts_match = m
                break
        if ts_match is None:
            continue
        g = ts_match.groups()
        start = _parse_hms(g[0], g[1], g[2], g[3])
        end = _parse_hms(g[4], g[5], g[6], g[7])
        body = "\n".join(lines[ts_idx + 1:])
        cue_lines = _clean_cue_lines(body)
        last_lines = _append_segment(out, last_lines, start, end, cue_lines)
    return out


def _parse_json3(raw: str) -> list[dict]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    events = payload.get("events") if isinstance(payload, dict) else None
    if not isinstance(events, list):
        return []
    out: list[dict] = []
    last_lines: list[str] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        segs = ev.get("segs")
        if not isinstance(segs, list):
            continue
        piece = "".join(str(s.get("utf8") or "") for s in segs if isinstance(s, dict))
        cue_lines = _clean_cue_lines(piece)
        if not cue_lines:
            continue
        try:
            start_ms = float(ev.get("tStartMs", 0))
            dur_ms = float(ev.get("dDurationMs", 2000) or 2000)
        except (TypeError, ValueError):
            continue
        start = max(0.0, start_ms / 1000.0)
        end = max(start + 0.1, (start_ms + max(100.0, dur_ms)) / 1000.0)
        last_lines = _append_segment(out, last_lines, start, end, cue_lines)
    return out


def _decode_subtitle_bytes(raw_bytes: bytes) -> str:
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw_bytes[:64]:
        encodings = ("utf-16", "utf-8-sig", "gb18030")
    else:
        encodings = ("utf-8-sig", "utf-16", "gb18030")
    for enc in encodings:
        try:
            return raw_bytes.decode(enc, errors="strict")
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def parse_subtitle_file(path: str | Path) -> list[dict]:
    """Parse a VTT, SRT, or YouTube json3 subtitle file into [{start, end, text}]."""
    p = Path(path)
    if not p.is_file():
        return []
    try:
        raw = _decode_subtitle_bytes(p.read_bytes())
    except OSError as exc:
        logger.warning("读取字幕文件失败 %s: %s", p, exc)
        return []
    stripped = raw.lstrip("\ufeff").strip()
    if not stripped:
        return []
    if p.suffix.lower() == ".json3" or stripped.startswith("{"):
        return _parse_json3(stripped)
    return _parse_vtt_or_srt(stripped)


def _rank_subtitle_file(path: Path) -> tuple[int, int, int, str]:
    stem = path.stem.lower()
    lang_rank = len(SUBTITLE_LANG_PREF)
    exact_penalty = 1
    for rank, lang_low, pat in _LANG_REGEXES:
        if pat.search(stem):
            lang_rank = rank
            if stem.endswith(f".{lang_low}") or stem == lang_low:
                exact_penalty = 0
            break
    ext_rank = len(SUBTITLE_EXT_PREF)
    ext = path.suffix.lower()
    if ext in SUBTITLE_EXT_PREF:
        ext_rank = SUBTITLE_EXT_PREF.index(ext)
    return (lang_rank, exact_penalty, ext_rank, path.name.lower())


def fetch_platform_subtitles(url: str, work_dir: Path) -> tuple[list[dict], str | None]:
    """Fetch platform subtitles via yt-dlp --skip-download, returning (segments, title)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--no-playlist", "-q",
        "--skip-download",
        "--write-sub", "--write-auto-sub",
        "--sub-langs", ",".join(SUBTITLE_LANG_PREF),
        "--sub-format", "vtt/srt/json3",
        "--write-info-json",
        "-o", str(work_dir / "%(id)s.%(ext)s"),
        url,
    ]
    try:
        subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("拉取平台字幕异常 %s: %s", url, exc)
        return [], None

    real_title: str | None = None
    for jf in work_dir.glob("*.info.json"):
        try:
            info = json.loads(jf.read_text(encoding="utf-8", errors="replace"))
            t = str(info.get("title") or "").strip()
            if t:
                real_title = t
                break
        except (OSError, json.JSONDecodeError):
            continue

    sub_files = sorted(
        (
            f for f in work_dir.iterdir()
            if f.is_file() and f.suffix.lower() in SUBTITLE_EXT_PREF
        ),
        key=_rank_subtitle_file,
    )
    for sf in sub_files:
        segs = parse_subtitle_file(sf)
        if segs:
            return segs, real_title
    return [], real_title
