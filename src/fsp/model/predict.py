from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fsp.features.builder import CATEGORICAL_FEATURES, FEATURE_LABELS_RU, extract_tabular_features
from fsp.ingest.telegram import parse_narrative
from fsp.text_utils import clean_whitespace, emphasis_count, strip_hashtags

_WEEKDAYS_RU = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
_TIME_FEATURES = {"hour_local", "hour_sin", "hour_cos"}
_DAY_FEATURES = {"dow", "is_weekend"}
_INT_FEATURES = {
    "n_slides",
    "n_hashtags",
    "text_len",
    "hook_len",
    "caption_len",
    "word_count",
    "line_count",
    "emphasis_count",
    "second_person_count",
    "first_person_count",
    "negation_count",
    "posts_last_7d",
}
_BINARY_FEATURES = {
    "has_hook",
    "has_final",
    "has_author_quote",
    "has_question",
    "has_exclamation",
    "has_ellipsis",
    "has_digits",
    "has_list_structure",
}

_TIPS_BY_FEATURE: dict[str, str] = {
    "publish_time": "Попробуй сдвинуть время публикации на пару часов и сравни прогноз.",
    "publish_day": "Проверь, не даст ли другой день недели более высокий прогноз.",
    "caps_ratio": "Уменьши долю КАПСА — спокойный регистр читается легче и обычно заходит лучше.",
    "n_hashtags": "Скорректируй число хэштегов (обычно работает 3–6 релевантных тегов).",
    "hook_len": "Перепиши первый слайд/хук — сделай первую фразу короче или острее.",
    "caption_len": "Добавь короткую осмысленную подпись или, наоборот, убери лишнюю воду.",
    "text_svd_group": "Эта тема и формулировки похожи на посты с более низким охватом — попробуй другой угол подачи.",
    "avg_word_len": "Упрости формулировки: более короткие слова читаются быстрее.",
    "text_len": "Попробуй изменить объём текста (короче или чуть подробнее).",
    "hours_since_prev_post": "Обрати внимание на паузу с прошлого поста — иногда стоит дать аудитории передохнуть.",
    "negation_count": "Попробуй смягчить или переформулировать часть отрицаний («не / нет / никогда»).",
}


def _format_human_value(feature: str, raw_val: Any) -> str:
    if feature == "caps_ratio":
        return f"{int(round(float(raw_val) * 100))}%"
    if feature in _BINARY_FEATURES:
        return "да" if int(round(float(raw_val))) == 1 else "нет"
    if feature in _INT_FEATURES:
        return str(int(round(float(raw_val))))
    if isinstance(raw_val, (float, np.floating)):
        return f"{float(raw_val):.1f}"
    return str(raw_val)


def _prepare_draft_frame(
    text: str,
    media_type: str,
    publish_dt: str | pd.Timestamp,
    caption: str = "",
    duration_s: float = 0.0,
) -> pd.DataFrame:
    ts = pd.to_datetime(publish_dt)
    cap_clean, n_tags = strip_hashtags(caption)
    nar = parse_narrative(text)
    if nar is not None:
        tg_kind = "narrative"
        hook_text = nar["hook"]
        n_slides = int(nar["n_slides"])
        has_hook = int(bool(nar["hook"].strip()))
        has_final = int(bool(nar["final"].strip()))
    else:
        tg_kind = "quote" if media_type in ("image", "reel") else "plain"
        hook_text = ""
        n_slides = 1 if media_type != "carousel" else 0
        has_hook = 0
        has_final = 0

    return pd.DataFrame(
        [
            {
                "published_at": ts,
                "media_type": media_type,
                "duration_s": float(duration_s),
                "n_slides": n_slides,
                "text_source": "tg",
                "tg_kind": tg_kind,
                "has_hook": has_hook,
                "has_final": has_final,
                "has_author_quote": 0,
                "post_text": clean_whitespace(text),
                "post_text_raw": text,
                "hook_text": hook_text,
                "caption_clean": cap_clean,
                "n_hashtags": n_tags,
                "emphasis_count_raw": emphasis_count(text),
            }
        ]
    )


def _compute_verdict(multiplier: float) -> tuple[str, str]:
    if multiplier >= 1.15:
        return "Сильнее обычного", "strong"
    if multiplier <= 0.85:
        return "Слабее обычного", "weak"
    return "На уровне нормы", "neutral"


def predict_draft(
    text: str,
    media_type: str,
    publish_dt: str | pd.Timestamp,
    caption: str = "",
    duration_s: float = 0.0,
    bundle_path: str | Path = "models/model_bundle.joblib",
    top_k: int = 5,
) -> dict[str, Any]:
    """Predict relative reach multiplier, verdict, human-readable SHAP % impacts, and tips."""
    import shap

    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    model_name: str = bundle["model_name"]
    embed = bundle["embed"]

    ts = pd.to_datetime(publish_dt)
    draft_df = _prepare_draft_frame(
        text=text,
        media_type=media_type,
        publish_dt=ts,
        caption=caption,
        duration_s=duration_s,
    )
    tab = extract_tabular_features(
        draft_df,
        is_inference=True,
        default_gap_h=bundle.get("recent_gap_h", 24.0),
        default_posts_7d=bundle.get("recent_posts_7d", 5.0),
    )
    svd = embed.transform(draft_df["post_text"].fillna(""), index=draft_df.index)
    X = pd.concat([tab, svd], axis=1)[bundle["feature_columns"]]

    if model_name == "lightgbm":
        X_pred = X.copy()
        for col in CATEGORICAL_FEATURES:
            cats = bundle["lgb_categories"].get(col, [])
            X_pred[col] = pd.Categorical(X_pred[col].astype(str), categories=cats)
    else:
        X_pred = X

    y_hat = float(np.asarray(model.predict(X_pred))[0])
    mult = float(np.exp(y_hat))
    mult_low = float(np.exp(y_hat + bundle["res_q15"]))
    mult_high = float(np.exp(y_hat + bundle["res_q85"]))
    fmt_med = float(bundle["format_medians"].get(media_type, bundle["channel_median"]))
    est_reach = int(round(fmt_med * mult))
    verdict, verdict_level = _compute_verdict(mult)

    explainer = shap.TreeExplainer(model)
    sv_row = np.asarray(explainer.shap_values(X_pred)).reshape(-1)

    factors: list[dict[str, Any]] = []
    svd_sum = 0.0
    time_sum = 0.0
    day_sum = 0.0

    for col, sv_val in zip(X.columns, sv_row):
        sv_f = float(sv_val)
        if col.startswith("svd_"):
            svd_sum += sv_f
            continue
        if col in _TIME_FEATURES:
            time_sum += sv_f
            continue
        if col in _DAY_FEATURES:
            day_sum += sv_f
            continue

        raw_val = X.iloc[0][col]
        factors.append(
            {
                "feature": col,
                "label": FEATURE_LABELS_RU.get(col, col),
                "value": _format_human_value(col, raw_val),
                "shap": sv_f,
                "pct_impact": (math.exp(sv_f) - 1.0) * 100.0,
            }
        )

    factors.append(
        {
            "feature": "text_svd_group",
            "label": "Тема и лексика текста",
            "value": "текст",
            "shap": svd_sum,
            "pct_impact": (math.exp(svd_sum) - 1.0) * 100.0,
        }
    )
    factors.append(
        {
            "feature": "publish_time",
            "label": "Время публикации",
            "value": ts.strftime("%H:%M"),
            "shap": time_sum,
            "pct_impact": (math.exp(time_sum) - 1.0) * 100.0,
        }
    )
    factors.append(
        {
            "feature": "publish_day",
            "label": "День недели",
            "value": _WEEKDAYS_RU[int(ts.day_of_week)],
            "shap": day_sum,
            "pct_impact": (math.exp(day_sum) - 1.0) * 100.0,
        }
    )

    pos = sorted([f for f in factors if f["shap"] > 0], key=lambda x: x["shap"], reverse=True)[:top_k]
    neg = sorted([f for f in factors if f["shap"] < 0], key=lambda x: x["shap"])[:top_k]

    tips: list[str] = []
    for f in neg:
        tip = _TIPS_BY_FEATURE.get(f["feature"])
        if tip and tip not in tips:
            tips.append(tip)
        if len(tips) >= 3:
            break

    return {
        "model_name": model_name,
        "y_hat": y_hat,
        "multiplier": mult,
        "pct_vs_median": (mult - 1.0) * 100.0,
        "verdict": verdict,
        "verdict_level": verdict_level,
        "mult_low": mult_low,
        "mult_high": mult_high,
        "format_median_reach": fmt_med,
        "est_reach": est_reach,
        "top_positive": pos,
        "top_negative": neg,
        "tips": tips,
    }
