from __future__ import annotations

import re

_MARKUP_RE = re.compile(r"[\[\](){}]")
_TAG_LINE_STRIP_RE = re.compile(r"(?m)^\s*\[(?:HOOK|FINAL|C|\d+)\]\s*")
_INLINE_TAG_WORD_RE = re.compile(r"(?:(?<=^)|(?<=[\s\n]))(?:HOOK|FINAL)(?=[\s\n]|$)")
_EMPHASIS_RE = re.compile(r"\[[^\]]+\]|\([^)]+\)|\{[^}]+\}")
_NON_WORD_RE = re.compile(r"[^\w]+", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_HASHTAG_RE = re.compile(r"#\S+")
_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")
_LETTER_RE = re.compile(r"[^\W\d_]", flags=re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_WEIRD_OCR_CHARS_RE = re.compile(r"[%~^`|<>{}\[\]\\@#*=]")

_BOILERPLATE_SUBSTRINGS = (
    "добро пожаловать в мир мотивации",
    "откройте новый источник вдохновения",
    "присоединяйся к нашему сообществу для больше мотивационного",
)
_WORD_ALNUM_RE = re.compile(r"[а-яА-ЯёЁa-zA-Z0-9]+")
_REPEAT_CHARS_RE = re.compile(r"(.)\1{3,}", flags=re.IGNORECASE)
_VOWELS_RE = re.compile(r"[аеёиоуыэюяaeiouy]", flags=re.IGNORECASE)


def detect_gibberish(text: str) -> str | None:
    """Return a concise Russian warning if input text looks anomalous/gibberish, else None."""
    cleaned = clean_whitespace(text)
    if not cleaned:
        return "Текст пустой — оценка ненадёжна."
    words = _WORD_ALNUM_RE.findall(cleaned)
    if len(words) < 2:
        return "Слишком мало слов для осмысленной оценки черновика."
    if any(len(w) > 22 for w in words):
        return "Обнаружен аномально длинный токен — проверь текст на опечатки или слипшиеся слова."
    if any(_REPEAT_CHARS_RE.search(w) for w in words):
        return "Обнаружены повторы символов — прогноз может быть искажён."
    mean_len = sum(len(w) for w in words) / len(words)
    if mean_len > 14.0 or mean_len < 2.0:
        return "Аномальная средняя длина слов — проверь входной текст."
    letters = _LETTER_RE.findall(cleaned.lower())
    if letters:
        vowel_ratio = len(_VOWELS_RE.findall("".join(letters))) / len(letters)
        if vowel_ratio < 0.18:
            return "Похоже на случайный набор символов (мало гласных) — прогноз ненадёжен."
        if 10 <= len(letters) <= 35 and len(set(letters)) / len(letters) < 0.25:
            return "Очень низкое разнообразие символов — похоже на тестовый или шаблонный ввод."
    return None


def strip_markup(text: str) -> str:
    """Remove font-emphasis brackets ``[]``, ``()``, ``{}`` while keeping inner words."""
    if not text:
        return ""
    return _MARKUP_RE.sub("", text)


def strip_narrative_tags(text: str) -> str:
    """Remove structural narrative tags ``[HOOK]``, ``[FINAL]``, ``[C]``, ``[1]`` before stripping emphasis brackets."""
    if not text:
        return ""
    s = _TAG_LINE_STRIP_RE.sub("", text)
    return s.strip()


def emphasis_count(text: str) -> int:
    """Count inline emphasis spans ``[word]``, ``(word)``, ``{word}`` after removing structural tags."""
    if not text:
        return 0
    s = _TAG_LINE_STRIP_RE.sub("", text)
    return len(_EMPHASIS_RE.findall(s))


def clean_whitespace(text: str) -> str:
    """Strip structural tags + markup and collapse consecutive whitespace."""
    if not text:
        return ""
    s = strip_narrative_tags(text)
    s = strip_markup(s)
    s = _INLINE_TAG_WORD_RE.sub(" ", s)
    return _WHITESPACE_RE.sub(" ", s).strip()


def clean_ocr_text(text: str) -> str:
    """Remove obvious OCR gibberish tokens containing weird symbols or high symbol noise."""
    if not text:
        return ""
    kept: list[str] = []
    for tok in text.split():
        if _WEIRD_OCR_CHARS_RE.search(tok):
            continue
        letters = _LETTER_RE.findall(tok)
        if len(tok) >= 4 and len(letters) / len(tok) < 0.6:
            continue
        kept.append(tok)
    return _WHITESPACE_RE.sub(" ", " ".join(kept)).strip()


def is_boilerplate_caption(text: str) -> bool:
    """Detect repeated copy-pasted template captions from early 2025 exports."""
    if not text:
        return False
    low = text.lower().replace("ё", "е")
    return any(sub in low for sub in _BOILERPLATE_SUBSTRINGS)


def split_hook_body(post_text: str, explicit_hook: str = "") -> tuple[str, str]:
    """Split a post into ``(hook_text, body_text)`` for every format."""
    cleaned_full = clean_whitespace(post_text)
    cleaned_hook = clean_whitespace(explicit_hook)

    if cleaned_hook:
        if cleaned_full.startswith(cleaned_hook):
            rest = cleaned_full[len(cleaned_hook) :].lstrip(" .—–-:\n").strip()
        else:
            rest = cleaned_full.replace(cleaned_hook, "", 1).lstrip(" .—–-:\n").strip()
        return cleaned_hook, rest if rest else cleaned_full

    if not post_text or not post_text.strip():
        return "", ""

    # First prefer splitting on the first non-empty line if there are multiple lines.
    raw_lines = [clean_whitespace(ln) for ln in post_text.splitlines() if clean_whitespace(ln)]
    if len(raw_lines) >= 2:
        hook = raw_lines[0][:220].strip()
        body = " ".join(raw_lines[1:]).strip()
        return hook, body

    # Single-line fallback: split on the first sentence boundary.
    parts = _SENTENCE_SPLIT_RE.split(cleaned_full, maxsplit=1)
    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
        return parts[0].strip(), parts[1].strip()

    # Short single sentence: hook is the whole text, body mirrors it so embeddings stay valid.
    return cleaned_full, cleaned_full


def norm_key(text: str) -> str:
    """Normalized key for exact and fuzzy deduplication."""
    if not text:
        return ""
    s = strip_markup(strip_narrative_tags(text.lower().replace("ё", "е")))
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
