from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from fsp.text_utils import clean_whitespace, emphasis_count, split_hook_body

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
_LETTER_RE = re.compile(r"[^\W\d_]", flags=re.UNICODE)
_WORD_TOKEN_RE = re.compile(r"[а-яА-ЯёЁa-zA-Z0-9]+")

# Legacy v1 feature schema (kept for clean v2.0 baseline comparison in experiment log)
V1_CATEGORICAL_FEATURES = ["media_type", "text_source", "tg_kind"]
V1_NUMERIC_FEATURES = [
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

# v2 pruned, low-overfitting, Hook-vs-Body feature schema
CATEGORICAL_FEATURES = ["media_type"]

NUMERIC_FEATURES = [
    # Smooth time & cadence (replaces jagged raw hour / sin / cos / hours_since_prev_post)
    "time_slot_ord",
    "is_prime_time",
    "posts_last_7d",
    # Format & structure
    "duration_s",
    "n_slides",
    "has_author_quote",
    # Hook-specific (Slide 1 / opening line)
    "hook_len",
    "hook_word_count",
    "hook_caps_ratio",
    "hook_has_question",
    "hook_has_ellipsis",
    "hook_has_negation",
    "hook_has_second_person",
    "hook_has_first_person",
    # Body & overall style
    "body_len",
    "word_count",
    "avg_word_len",
    "line_count",
    "caps_ratio",
    "emphasis_count",
    "has_ellipsis",
    "has_list_structure",
    "first_person_ratio",
    "second_person_ratio",
    "negation_ratio",
    # Caption
    "caption_len",
    "n_hashtags",
]

FEATURE_LABELS_RU: dict[str, str] = {
    "time_slot_ord": "Время суток (слот)",
    "is_prime_time": "Прайм-тайм (19:00–23:59)",
    "posts_last_7d": "Постов за последние 7 дней",
    "media_type": "Формат поста",
    "duration_s": "Длительность видео (с)",
    "n_slides": "Число слайдов",
    "has_author_quote": "Цитата с автором",
    "hook_len": "Длина хука (симв.)",
    "hook_word_count": "Слов в хуке",
    "hook_caps_ratio": "Доля КАПСА в хуке",
    "hook_has_question": "Вопрос в хуке",
    "hook_has_ellipsis": "Многоточие в хуке",
    "hook_has_negation": "Отрицание в хуке",
    "hook_has_second_person": "«Ты» в хуке",
    "hook_has_first_person": "«Я» в хуке",
    "body_len": "Длина основного текста",
    "word_count": "Число слов",
    "avg_word_len": "Средняя длина слова",
    "line_count": "Число строк",
    "caps_ratio": "Доля КАПСА в тексте",
    "emphasis_count": "Акценты [ ]/( )/{ }",
    "has_ellipsis": "Есть многоточие (...)",
    "has_list_structure": "Списочная структура",
    "first_person_ratio": "Доля «я» в тексте",
    "second_person_ratio": "Доля «ты» в тексте",
    "negation_ratio": "Доля отрицаний",
    "caption_len": "Длина подписи",
    "n_hashtags": "Число хэштегов",
    "hook_hit_sim": "Похожесть хука на хиты",
    "hook_contrast": "Сила хука (хиты vs слабые)",
    "body_hit_sim": "Похожесть тела на хиты",
    "body_contrast": "Сила тела (хиты vs слабые)",
    "novelty_distance": "Новизна темы (OOD)",
    "emb_ridge_oof": "Смысловая оценка текста",
    "hour_local": "Час публикации",
    "hour_sin": "Время суток (синус)",
    "hour_cos": "Время суток (косинус)",
    "dow": "День недели",
    "is_weekend": "Выходной день",
    "hours_since_prev_post": "Пауза с прошлого поста (ч)",
    "text_source": "Источник текста",
    "tg_kind": "Тип шаблона",
    "has_hook": "Есть явный хук",
    "has_final": "Есть финал",
    "text_len": "Длина текста (симв.)",
    "has_question": "Есть вопрос (?)",
    "has_exclamation": "Есть восклицание (!)",
    "has_digits": "Есть цифры",
    "second_person_count": "Обращение на «ты»",
    "first_person_count": "От первого лица («я»)",
    "negation_count": "Число отрицаний",
}


def _caps_ratio(text: str) -> float:
    letters = _LETTER_RE.findall(text)
    if not letters:
        return 0.0
    return sum(1 for ch in letters if ch.isupper()) / len(letters)


def _time_slot_ord(hour: int) -> int:
    if hour < 7:
        return 0  # night (0-6)
    if hour < 13:
        return 1  # morning (7-12)
    if hour < 18:
        return 2  # day (13-17)
    if hour < 22:
        return 3  # evening (18-21)
    return 4  # late (22-23)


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
            left = int(np.searchsorted(ts_ns[:i], cutoff, side="right"))
            last_7d[i] = float(i - left)
    return gap, last_7d


def _col(df: pd.DataFrame, name: str, default: object) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series(default, index=df.index)


def extract_tabular_features(
    df: pd.DataFrame,
    is_inference: bool = False,
    default_gap_h: float = 24.0,
    default_posts_7d: float = 5.0,
    feature_set: str = "v2",
) -> pd.DataFrame:
    """Extract identical tabular + Hook/Body style features for training and inference."""
    out = pd.DataFrame(index=df.index)
    ts = pd.to_datetime(df["published_at"])
    hour_float = ts.dt.hour + ts.dt.minute / 60.0
    hour_int = ts.dt.hour.astype(int)

    if is_inference or len(df) <= 1:
        gap = np.full(len(df), float(default_gap_h))
        last_7d = np.full(len(df), float(default_posts_7d))
    else:
        gap, last_7d = _compute_cadence(ts)

    post_texts = _col(df, "post_text", "").fillna("").astype(str).map(clean_whitespace)
    raw_texts = _col(df, "post_text_raw", "").fillna("").astype(str)
    if "post_text_raw" not in df.columns:
        raw_texts = post_texts
    explicit_hooks = _col(df, "hook_text", "").fillna("").astype(str)
    explicit_bodies = _col(df, "body_text", "").fillna("").astype(str)
    captions = _col(df, "caption_clean", "").fillna("").astype(str)

    hooks: list[str] = []
    bodies: list[str] = []
    for p_txt, r_txt, h_txt, b_txt in zip(
        post_texts.tolist(), raw_texts.tolist(), explicit_hooks.tolist(), explicit_bodies.tolist()
    ):
        if h_txt.strip() and b_txt.strip():
            hooks.append(clean_whitespace(h_txt))
            bodies.append(clean_whitespace(b_txt))
        else:
            hh, bb = split_hook_body(r_txt if r_txt.strip() else p_txt, explicit_hook=h_txt)
            hooks.append(hh)
            bodies.append(bb)

    hook_s = pd.Series(hooks, index=df.index, dtype=str)
    body_s = pd.Series(bodies, index=df.index, dtype=str)

    if feature_set == "v1":
        out["hour_local"] = hour_float.astype(float)
        out["hour_sin"] = np.sin(2.0 * np.pi * hour_float / 24.0)
        out["hour_cos"] = np.cos(2.0 * np.pi * hour_float / 24.0)
        out["dow"] = ts.dt.day_of_week.astype(int)
        out["is_weekend"] = (out["dow"] >= 5).astype(int)
        out["hours_since_prev_post"] = gap
        out["posts_last_7d"] = last_7d
        out["media_type"] = _col(df, "media_type", "carousel").fillna("carousel").astype(str)
        out["duration_s"] = pd.to_numeric(_col(df, "duration_s", 0.0), errors="coerce").fillna(0.0).astype(float)
        out["n_slides"] = pd.to_numeric(_col(df, "n_slides", 0), errors="coerce").fillna(0).astype(float)
        out["text_source"] = _col(df, "text_source", "caption_only").fillna("caption_only").astype(str)
        out["tg_kind"] = _col(df, "tg_kind", "none").fillna("none").astype(str)
        out["has_hook"] = pd.to_numeric(_col(df, "has_hook", 0), errors="coerce").fillna(0).astype(int)
        out["has_final"] = pd.to_numeric(_col(df, "has_final", 0), errors="coerce").fillna(0).astype(int)
        out["has_author_quote"] = pd.to_numeric(_col(df, "has_author_quote", 0), errors="coerce").fillna(0).astype(int)
        out["text_len"] = post_texts.str.len().astype(float)
        words = post_texts.str.split()
        out["word_count"] = words.map(len).astype(float)
        out["avg_word_len"] = words.map(lambda ws: float(np.mean([len(w) for w in ws])) if ws else 0.0)
        out["line_count"] = raw_texts.map(
            lambda s: max(1, len([ln for ln in s.splitlines() if ln.strip()])) if s.strip() else 0
        ).astype(float)
        out["hook_len"] = hook_s.str.len().astype(float)
        out["caption_len"] = captions.str.len().astype(float)
        out["n_hashtags"] = pd.to_numeric(_col(df, "n_hashtags", 0), errors="coerce").fillna(0).astype(float)
        out["has_question"] = post_texts.str.contains(r"\?", regex=True).astype(int)
        out["has_exclamation"] = post_texts.str.contains(r"!", regex=True).astype(int)
        out["has_ellipsis"] = post_texts.str.contains(r"\.\.\.|…", regex=True).astype(int)
        out["has_digits"] = post_texts.str.contains(r"\d", regex=True).astype(int)
        out["has_list_structure"] = raw_texts.map(lambda s: int(bool(_LIST_RE.search(s))))
        if "emphasis_count_raw" in df.columns:
            out["emphasis_count"] = pd.to_numeric(df["emphasis_count_raw"], errors="coerce").fillna(0).astype(float)
        else:
            out["emphasis_count"] = raw_texts.map(emphasis_count).astype(float)
        out["caps_ratio"] = post_texts.map(_caps_ratio).astype(float)
        out["second_person_count"] = post_texts.map(lambda s: float(len(_SECOND_PERSON_RE.findall(s))))
        out["first_person_count"] = post_texts.map(lambda s: float(len(_FIRST_PERSON_RE.findall(s))))
        out["negation_count"] = post_texts.map(lambda s: float(len(_NEGATION_RE.findall(s))))
        return out[V1_CATEGORICAL_FEATURES + V1_NUMERIC_FEATURES]

    # v2 clean Hook-vs-Body + smooth time slot features
    out["media_type"] = _col(df, "media_type", "carousel").fillna("carousel").astype(str)
    out["time_slot_ord"] = hour_int.map(_time_slot_ord).astype(int)
    out["is_prime_time"] = (hour_int >= 19).astype(int)
    out["posts_last_7d"] = np.clip(last_7d, 0.0, 20.0)

    out["duration_s"] = pd.to_numeric(_col(df, "duration_s", 0.0), errors="coerce").fillna(0.0).astype(float)
    out["n_slides"] = pd.to_numeric(_col(df, "n_slides", 0), errors="coerce").fillna(0).astype(float)
    out["has_author_quote"] = pd.to_numeric(_col(df, "has_author_quote", 0), errors="coerce").fillna(0).astype(int)

    # Hook features (alphanumeric words only + winsorization)
    out["hook_len"] = hook_s.str.len().astype(float)
    out["hook_word_count"] = np.clip(hook_s.map(lambda s: float(len(_WORD_TOKEN_RE.findall(s)))), 1.0, 60.0)
    out["hook_caps_ratio"] = hook_s.map(_caps_ratio).astype(float)
    out["hook_has_question"] = hook_s.str.contains(r"\?", regex=True).astype(int)
    out["hook_has_ellipsis"] = hook_s.str.contains(r"\.\.\.|…", regex=True).astype(int)
    out["hook_has_negation"] = hook_s.map(lambda s: int(bool(_NEGATION_RE.search(s))))
    out["hook_has_second_person"] = hook_s.map(lambda s: int(bool(_SECOND_PERSON_RE.search(s))))
    out["hook_has_first_person"] = hook_s.map(lambda s: int(bool(_FIRST_PERSON_RE.search(s))))

    # Body & overall style features (winsorized identically for train & inference)
    out["body_len"] = body_s.str.len().astype(float)
    words = post_texts.map(_WORD_TOKEN_RE.findall)
    wc_raw = words.map(len).astype(float)
    wc_safe = np.maximum(1.0, wc_raw)
    out["word_count"] = np.clip(wc_raw, 1.0, 400.0)
    out["avg_word_len"] = np.clip(
        words.map(lambda ws: float(np.mean([len(w) for w in ws])) if ws else 0.0),
        2.5,
        9.5,
    )
    out["line_count"] = raw_texts.map(
        lambda s: max(1, len([ln for ln in s.splitlines() if ln.strip()])) if s.strip() else 0
    ).astype(float)
    out["caps_ratio"] = post_texts.map(_caps_ratio).astype(float)
    if "emphasis_count_raw" in df.columns:
        out["emphasis_count"] = np.clip(pd.to_numeric(df["emphasis_count_raw"], errors="coerce").fillna(0).astype(float), 0.0, 20.0)
    else:
        out["emphasis_count"] = np.clip(raw_texts.map(emphasis_count).astype(float), 0.0, 20.0)
    out["has_ellipsis"] = post_texts.str.contains(r"\.\.\.|…", regex=True).astype(int)
    out["has_list_structure"] = raw_texts.map(lambda s: int(bool(_LIST_RE.search(s))))

    fp = post_texts.map(lambda s: float(len(_FIRST_PERSON_RE.findall(s))))
    sp = post_texts.map(lambda s: float(len(_SECOND_PERSON_RE.findall(s))))
    ng = post_texts.map(lambda s: float(len(_NEGATION_RE.findall(s))))
    out["first_person_ratio"] = fp / wc_safe
    out["second_person_ratio"] = sp / wc_safe
    out["negation_ratio"] = ng / wc_safe

    out["caption_len"] = captions.str.len().astype(float)
    out["n_hashtags"] = np.clip(pd.to_numeric(_col(df, "n_hashtags", 0), errors="coerce").fillna(0).astype(float), 0.0, 12.0)

    return out[CATEGORICAL_FEATURES + NUMERIC_FEATURES]


class TextEmbeddingTransformer:
    """Leakage-free TF-IDF + TruncatedSVD text embedding transformer (kept for v2.0 baseline)."""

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
