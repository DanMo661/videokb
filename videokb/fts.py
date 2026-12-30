"""Lightweight bilingual (Chinese + English) tokenizer and safe FTS5 query builder."""
from __future__ import annotations

import re

_TOKEN_SEG_RE = re.compile(r"[a-z0-9]+(?:[-_.+/][a-z0-9]+)*|[\u4e00-\u9fff]+")
_ASCII_PART_RE = re.compile(r"[a-z0-9]+")
_CJK_STOP = frozenset("的了是在有和与及就也都很着过吧吗呢啊呀啦嘛把被让给从向对为以而并或")
_MAX_QUERY_TERMS = 32


def tokenize_for_fts(text: str) -> str:
    """Tokenize mixed Chinese/English text for SQLite FTS5 indexing (zero external deps).

    - English/numeric/connector tokens keep lowercase word forms (plus joined form for
      hyphenated/dotted identifiers like `bge-small` or `gpt-4o`).
    - Continuous CJK runs emit unigrams + bigrams so both single-character concepts and
      multi-character phrases match cleanly.
    """
    if not text:
        return ""
    low = text.lower()
    out: list[str] = []
    for seg in _TOKEN_SEG_RE.findall(low):
        if "\u4e00" <= seg[0] <= "\u9fff":
            n = len(seg)
            out.extend(seg)
            for i in range(n - 1):
                out.append(seg[i:i + 2])
        else:
            parts = _ASCII_PART_RE.findall(seg)
            if not parts:
                continue
            out.extend(parts)
            if len(parts) > 1:
                joined = "".join(parts)
                if joined not in parts:
                    out.append(joined)
    return " ".join(out)


def extract_query_terms(question: str) -> list[str]:
    """Extract normalized unique query terms for FTS5 MATCH and lexical coverage."""
    if not question:
        return []
    low = question.lower()
    terms: list[str] = []
    seen: set[str] = set()
    fallback_cjk: list[str] = []

    def _push(tok: str) -> None:
        if tok and tok not in seen:
            seen.add(tok)
            terms.append(tok)

    for seg in _TOKEN_SEG_RE.findall(low):
        if "\u4e00" <= seg[0] <= "\u9fff":
            n = len(seg)
            if n >= 2:
                for i in range(n - 1):
                    _push(seg[i:i + 2])
            else:
                fallback_cjk.append(seg)
                if seg not in _CJK_STOP:
                    _push(seg)
        else:
            parts = _ASCII_PART_RE.findall(seg)
            if not parts:
                continue
            if len(parts) > 1:
                _push("".join(parts))
            for p in parts:
                _push(p)
        if len(terms) >= _MAX_QUERY_TERMS:
            break

    if not terms and fallback_cjk:
        for ch in fallback_cjk:
            _push(ch)
    return terms[:_MAX_QUERY_TERMS]


def build_fts_query(question: str) -> str:
    """Build a syntax-safe SQLite FTS5 MATCH expression from arbitrary user input."""
    terms = extract_query_terms(question)
    if not terms:
        return ""
    return " OR ".join(f'"{t}"' for t in terms)


def lexical_coverage(terms: list[str], text: str) -> float:
    """Fraction of extracted query terms present in `text` (0.0 .. 1.0)."""
    if not terms or not text:
        return 0.0
    low = text.lower()
    hits = sum(1 for t in terms if t in low)
    return hits / len(terms)
