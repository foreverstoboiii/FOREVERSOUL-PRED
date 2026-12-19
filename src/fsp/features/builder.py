from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from fsp.text_utils import emphasis_count

_SECOND_PERSON_RE = re.compile(
    r"\b(?:ты|тебе|тебя|тобой|твой|твоя|твоё|твое|твои|твоих|твоим|твоей|твою)\b",
    flags=re.IGNORECASE,
)
_FIRST_PERSON_RE = re.compile(
    r"\b(?:я|мне|меня|мной|мой|моя|моё|мое|мои|моих|моим|моей|мою)\b",
    flags=re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:не|нет|никогда|ничего|никто|никого|никому|ничем)\b",
    flags=re.IGNORECASE,
)
_LIST_RE = re.compile(r"(?:^|\n)\s*(?:\d+[.)]|\[\d+\]|[-•—])\s+", flags=re.MULTILINE)
_DIGIT_RE = re.compile(r"\d")
_LETTER_RE = re.compile(r"[^\W\d_]", flags=re.UNICODE)

CATEGORICAL_FEATURES = ["media_type", "text_source", "tg_kind"]

NUMERIC_FEATURES = [
    "hour_local",
    "hour_sin",
    "hour_cos",
    "dow",
    "is_weekend",
    "hours_since_prev_post",
    "posts_last_7d",
    "duration_s",
    "n_slides",
    "has_hook",
    "has_final",
    "has_author_quote",
    "text_len",
    "word_count",
    "avg_word_len",
    "line_count",
    "hook_len",
    "caption_len",
    "n_hashtags",
    "has_question",
    "has_exclamation",
    "has_ellipsis",
    "has_digits",
    "has_list_structure",
    "emphasis_count",
    "caps_ratio",
    "second_person_count",
    "first_person_count",
    "negation_count",
]

FEATURE_LABELS_RU: dict[str, str] = {
    "hour_local": "Час публикации",
    "hour_sin": "Время суток (синус)",
    "hour_cos": "Время суток (косинус)",
    "dow": "День недели (0=Пн)",
    "is_weekend": "Выходной день",
    "hours_since_prev_post": "Пауза с прошлого поста (ч)",
    "posts_last_7d": "Постов за последние 7 дней",
    "media_type": "Формат поста",
    "duration_s": "Длительность видео (с)",
    "n_slides": "Число слайдов",
    "text_source": "Источник текста",
    "tg_kind": "Тип шаблона",
    "has_hook": "Есть явный хук",
    "has_final": "Есть финал / вывод",
    "has_author_quote": "Цитата с автором",
    "text_len": "Длина текста (симв.)",
    "word_count": "Число слов",
    "avg_word_len": "Средняя длина слова",
    "line_count": "Число строк",
    "hook_len": "Длина хука (симв.)",
    "caption_len": "Длина подписи",
    "n_hashtags": "Число хэштегов",
    "has_question": "Есть вопрос (?)",
    "has_exclamation": "Есть восклицание (!)",
    "has_ellipsis": "Есть многоточие (...)",
    "has_digits": "Есть цифры",
    "has_list_structure": "Списочная структура",
    "emphasis_count": "Кол-во акцентов [ ]/( )/{ }",
    "caps_ratio": "Доля заглавных букв",
    "second_person_count": "Обращение на «ты»",
    "first_person_count": "От первого лица («я»)",
    "negation_count": "Число отрицаний",
}


def _caps_ratio(text: str) -> float:
    letters = _LETTER_RE.findall(text)
    if not letters:
        return 0.0
    upper = sum(1 for ch in letters if ch.isupper())
    return upper / len(letters)


def _compute_cadence(timestamps: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly past-only hours_since_prev_post and posts_last_7d."""
    ts = pd.to_datetime(timestamps).reset_index(drop=True)
    n = len(ts)
    gap = np.full(n, 24.0, dtype=float)
    last_7d = np.zeros(n, dtype=float)
    ts_ns = ts.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    seven_days_ns = int(7 * 86400 * 1_000_000_000)

    for i in range(n):
        if i > 0:
            diff_h = (ts_ns[i] - ts_ns[i - 1]) / (3600.0 * 1_000_000_000.0)
            gap[i] = float(np.clip(diff_h, 0.0, 168.0))
            cutoff = ts_ns[i] - seven_days_ns
            # strictly past: index j < i with ts[j] > ts[i] - 7d
            left = int(np.searchsorted(ts_ns[:i], cutoff, side="right"))
            last_7d[i] = float(i - left)
    return gap, last_7d


def extract_tabular_features(
    df: pd.DataFrame,
    is_inference: bool = False,
    default_gap_h: float = 24.0,
    default_posts_7d: float = 5.0,
) -> pd.DataFrame:
    """Extract identical tabular + text-style features for training and inference."""
    out = pd.DataFrame(index=df.index)

    ts = pd.to_datetime(df["published_at"])
    hour = ts.dt.hour + ts.dt.minute / 60.0
    out["hour_local"] = hour.astype(float)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["dow"] = ts.dt.day_of_week.astype(int)
    out["is_weekend"] = (out["dow"] >= 5).astype(int)

    if is_inference or len(df) <= 1:
        out["hours_since_prev_post"] = float(default_gap_h)
        out["posts_last_7d"] = float(default_posts_7d)
    else:
        gap, last_7d = _compute_cadence(ts)
        out["hours_since_prev_post"] = gap
        out["posts_last_7d"] = last_7d

    def _col(name: str, default: object) -> pd.Series:
        if name in df.columns:
            return df[name]
        return pd.Series(default, index=df.index)

    out["media_type"] = _col("media_type", "carousel").fillna("carousel").astype(str)
    out["duration_s"] = pd.to_numeric(_col("duration_s", 0.0), errors="coerce").fillna(0.0).astype(float)
    out["n_slides"] = pd.to_numeric(_col("n_slides", 0), errors="coerce").fillna(0).astype(float)
    out["text_source"] = _col("text_source", "caption_only").fillna("caption_only").astype(str)
    out["tg_kind"] = _col("tg_kind", "none").fillna("none").astype(str)

    out["has_hook"] = pd.to_numeric(_col("has_hook", 0), errors="coerce").fillna(0).astype(int)
    out["has_final"] = pd.to_numeric(_col("has_final", 0), errors="coerce").fillna(0).astype(int)
    out["has_author_quote"] = pd.to_numeric(_col("has_author_quote", 0), errors="coerce").fillna(0).astype(int)

    post_texts = _col("post_text", "").fillna("").astype(str)
    raw_texts = _col("post_text_raw", "").fillna("").astype(str)
    if "post_text_raw" not in df.columns:
        raw_texts = post_texts
    hook_texts = _col("hook_text", "").fillna("").astype(str)
    captions = _col("caption_clean", "").fillna("").astype(str)

    out["text_len"] = post_texts.str.len().astype(float)
    words = post_texts.str.split()
    out["word_count"] = words.map(len).astype(float)
    out["avg_word_len"] = words.map(lambda ws: float(np.mean([len(w) for w in ws])) if ws else 0.0)
    out["line_count"] = raw_texts.map(lambda s: max(1, len([ln for ln in s.splitlines() if ln.strip()])) if s.strip() else 0).astype(float)

    def _effective_hook_len(idx_text: str, explicit_hook: str) -> float:
        if explicit_hook.strip():
            return float(len(explicit_hook.strip()))
        first_line = idx_text.splitlines()[0].strip() if idx_text.strip() else ""
        return float(len(first_line[:120]))

    out["hook_len"] = [
        _effective_hook_len(t, h) for t, h in zip(post_texts.tolist(), hook_texts.tolist())
    ]
    out["caption_len"] = captions.str.len().astype(float)
    out["n_hashtags"] = pd.to_numeric(_col("n_hashtags", 0), errors="coerce").fillna(0).astype(float)

    out["has_question"] = post_texts.str.contains(r"\?", regex=True).astype(int)
    out["has_exclamation"] = post_texts.str.contains(r"!", regex=True).astype(int)
    out["has_ellipsis"] = post_texts.str.contains(r"\.\.\.|…", regex=True).astype(int)
    out["has_digits"] = post_texts.map(lambda s: int(bool(_DIGIT_RE.search(s))))
    out["has_list_structure"] = raw_texts.map(lambda s: int(bool(_LIST_RE.search(s))))

    if "emphasis_count_raw" in df.columns:
        out["emphasis_count"] = pd.to_numeric(df["emphasis_count_raw"], errors="coerce").fillna(0).astype(float)
    else:
        out["emphasis_count"] = raw_texts.map(emphasis_count).astype(float)

    out["caps_ratio"] = post_texts.map(_caps_ratio).astype(float)
    out["second_person_count"] = post_texts.map(lambda s: float(len(_SECOND_PERSON_RE.findall(s))))
    out["first_person_count"] = post_texts.map(lambda s: float(len(_FIRST_PERSON_RE.findall(s))))
    out["negation_count"] = post_texts.map(lambda s: float(len(_NEGATION_RE.findall(s))))

    return out[CATEGORICAL_FEATURES + NUMERIC_FEATURES]


class TextEmbeddingTransformer:
    """Leakage-free TF-IDF + TruncatedSVD text embedding transformer."""

    def __init__(self, n_components: int = 8, max_features: int = 1500, random_state: int = 42) -> None:
        self.n_components = n_components
        self.max_features = max_features
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )
        self.svd: TruncatedSVD | None = None
        self.actual_components_: int = 0

    def _clean(self, texts: pd.Series | list[str]) -> list[str]:
        return [str(t).lower().replace("ё", "е") for t in texts]

    def fit(self, texts: pd.Series | list[str]) -> "TextEmbeddingTransformer":
        cleaned = self._clean(texts)
        try:
            mat = self.vectorizer.fit_transform(cleaned)
        except ValueError:
            # Tiny fixture / empty vocab fallback
            self.svd = None
            self.actual_components_ = 0
            return self
        max_k = min(self.n_components, max(1, mat.shape[1] - 1), max(1, mat.shape[0] - 1))
        self.actual_components_ = max_k
        self.svd = TruncatedSVD(n_components=max_k, random_state=self.random_state)
        self.svd.fit(mat)
        return self

    def transform(self, texts: pd.Series | list[str], index: pd.Index | None = None) -> pd.DataFrame:
        cols = [f"svd_{i}" for i in range(self.n_components)]
        n = len(texts)
        arr = np.zeros((n, self.n_components), dtype=float)
        if self.svd is not None and self.actual_components_ > 0:
            mat = self.vectorizer.transform(self._clean(texts))
            reduced = self.svd.transform(mat)
            arr[:, : self.actual_components_] = reduced
        return pd.DataFrame(arr, index=index, columns=cols)

    def fit_transform(self, texts: pd.Series | list[str], index: pd.Index | None = None) -> pd.DataFrame:
        return self.fit(texts).transform(texts, index=index)
