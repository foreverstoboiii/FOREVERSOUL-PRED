from __future__ import annotations

import re

_MARKUP_RE = re.compile(r"[\[\](){}]")
_EMPHASIS_RE = re.compile(r"\[[^\]]+\]|\([^)]+\)|\{[^}]+\}")
_NON_WORD_RE = re.compile(r"[^\w]+", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_HASHTAG_RE = re.compile(r"#\S+")
_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")
_LETTER_RE = re.compile(r"[^\W\d_]", flags=re.UNICODE)


def strip_markup(text: str) -> str:
    """Remove font-emphasis brackets ``[]``, ``()``, ``{}`` while keeping inner words."""
    if not text:
        return ""
    return _MARKUP_RE.sub("", text)


def emphasis_count(text: str) -> int:
    """Count inline emphasis spans ``[word]``, ``(word)``, ``{word}``."""
    if not text:
        return 0
    return len(_EMPHASIS_RE.findall(text))


def clean_whitespace(text: str) -> str:
    """Strip markup and collapse consecutive whitespace."""
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", strip_markup(text)).strip()


def norm_key(text: str) -> str:
    """Normalized key for exact and fuzzy deduplication."""
    if not text:
        return ""
    s = strip_markup(text.lower().replace("ё", "е"))
    s = _NON_WORD_RE.sub(" ", s)
    return _WHITESPACE_RE.sub(" ", s).strip()


def strip_hashtags(text: str) -> tuple[str, int]:
    """Return (text without hashtags and collapsed whitespace, hashtag count)."""
    if not text:
        return "", 0
    tags = _HASHTAG_RE.findall(text)
    cleaned = _HASHTAG_RE.sub("", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned, len(tags)


def is_junk(text: str) -> str | None:
    """Return a short rejection reason if text looks like noise/test input, else None."""
    cleaned = clean_whitespace(text)
    if len(cleaned) < 15:
        return "too_short"
    letters = _LETTER_RE.findall(cleaned)
    if not letters:
        return "no_letters"
    cyr = _CYRILLIC_RE.findall(cleaned)
    if len(cyr) / len(letters) < 0.5:
        return "low_cyrillic_share"
    if not any(ch.isspace() for ch in cleaned) and len(cleaned) < 20:
        return "single_token_short"
    return None
