"""Media helpers: platform timestamp links, local media checks, and summary parsing."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from . import config
from .ffmpeg import VIDEO_EXTS

_BILI_VIDEO_RE = re.compile(r"/(?:video/|BV[\w]+|av\d+)", re.IGNORECASE)


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _safe_int_seconds(t_s: float | None) -> int:
    if t_s is None or isinstance(t_s, bool):
        return 0
    try:
        val = float(t_s)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(val):
        return 0
    return max(0, int(val))


def timestamped_external_url(source_ref: str | None, t_s: float | None = 0) -> str:
    """Build a platform-aware timestamp jump URL for supported HTTP(S) sources.

    - Bilibili (`bilibili.com/video/...`, `b23.tv`): sets/replaces `t=<int_s>`
    - YouTube (`youtube.com/watch...`, `youtu.be/...`): sets/replaces `t=<int_s>s`
    - Other HTTP(S) URLs: returned unchanged
    - Local files / invalid refs: returns ""
    """
    ref = (source_ref or "").strip()
    if not ref.lower().startswith(("http://", "https://")):
        return ""
    try:
        parts = urlsplit(ref)
    except ValueError:
        return ""
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return ""

    host = (parts.hostname or "").lower()
    sec = _safe_int_seconds(t_s)

    is_bili = _host_matches(host, "b23.tv") or (
        _host_matches(host, "bilibili.com") and bool(_BILI_VIDEO_RE.search(parts.path or ""))
    )
    if is_bili:
        pairs = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "t"]
        pairs.append(("t", str(sec)))
        return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(pairs), parts.fragment))

    is_yt = _host_matches(host, "youtu.be") or _host_matches(host, "youtube.com")
    if is_yt:
        pairs = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "t"]
        pairs.append(("t", f"{sec}s"))
        return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(pairs), parts.fragment))

    return ref


def has_local_media(source_type: str | None, file_path: str | None) -> bool:
    """Return True if the local playable media file exists and satisfies /api/media policy."""
    fp = (file_path or "").strip()
    if not fp:
        return False
    try:
        resolved = Path(fp).expanduser().resolve()
    except OSError:
        return False
    if not resolved.is_file() or resolved.suffix.lower() not in VIDEO_EXTS:
        return False
    if source_type != "file":
        try:
            sources_dir = config.get_path("SOURCES_DIR").resolve()
        except OSError:
            return False
        if not resolved.is_relative_to(sources_dir):
            return False
    return True


def clean_tags(raw_tags: Any, *, max_count: int | None = None) -> list[str]:
    """Normalize a tag sequence into deduplicated non-empty strings."""
    if not isinstance(raw_tags, list):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw_tags:
        if not isinstance(item, str):
            continue
        tag = item.strip()
        if not tag or tag in seen:
            continue
        seen.add(tag)
        out.append(tag)
        if max_count is not None and len(out) >= max_count:
            break
    return out


def parse_summary(raw: str | None) -> dict[str, Any]:
    """Safely parse works.summary JSON into {one_sentence, key_points, tags}."""
    empty: dict[str, Any] = {"one_sentence": "", "key_points": [], "tags": []}
    if not raw or not isinstance(raw, str):
        return empty
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return empty
    if not isinstance(data, dict):
        return empty
    one_sentence = str(data.get("one_sentence") or "").strip()
    raw_kps = data.get("key_points")
    key_points = (
        [str(x).strip() for x in raw_kps if str(x).strip()]
        if isinstance(raw_kps, list)
        else []
    )
    tags = clean_tags(data.get("tags"))
    return {
        "one_sentence": one_sentence,
        "key_points": key_points,
        "tags": tags,
    }
