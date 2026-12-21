from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

from fsp.features.builder import CATEGORICAL_FEATURES, FEATURE_LABELS_RU, extract_tabular_features
from fsp.features.embeddings import DEFAULT_MODEL_NAME, embed_texts
from fsp.ingest.telegram import parse_narrative
from fsp.text_utils import clean_whitespace, detect_gibberish, emphasis_count, split_hook_body, strip_hashtags

_BINARY_DISPLAY = {
    "is_prime_time",
    "has_author_quote",
    "hook_has_question",
    "hook_has_ellipsis",
    "hook_has_negation",
    "hook_has_second_person",
    "hook_has_first_person",
    "has_ellipsis",
    "has_list_structure",
}
_RATIO_PCT_DISPLAY = {"caps_ratio", "hook_caps_ratio", "first_person_ratio", "second_person_ratio", "negation_ratio"}


def _fmt_subval(col: str, val: Any) -> str:
    if col in _BINARY_DISPLAY:
        return "да" if int(round(float(val))) == 1 else "нет"
    if col in _RATIO_PCT_DISPLAY:
        return f"{int(round(float(val) * 100))}%"
    if col == "time_slot_ord":
        return {0: "ночь 0–6", 1: "утро 7–12", 2: "день 13–17", 3: "вечер 18–21", 4: "поздний 22–23"}.get(
            int(round(float(val))), str(val)
        )
    if isinstance(val, (float, np.floating)):
        v = float(val)
        return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.2f}"
    return str(val)

_GROUP_META: dict[str, tuple[str, str]] = {
    "hook": ("hook_group", "Хук (1-й слайд)"),
    "semantic": ("semantic_group", "Тема и смысл текста"),
    "time": ("time_group", "Время публикации"),
    "style": ("style_group", "Оформление и стиль"),
    "caption": ("caption_group", "Подпись и хэштеги"),
    "format": ("format_group", "Формат и объём"),
    "cadence": ("cadence_group", "Частота постинга"),
}

_FEATURE_TO_GROUP: dict[str, str] = {
    # Hook
    "hook_len": "hook",
    "hook_word_count": "hook",
    "hook_caps_ratio": "hook",
    "hook_has_question": "hook",
    "hook_has_ellipsis": "hook",
    "hook_has_negation": "hook",
    "hook_has_second_person": "hook",
    "hook_has_first_person": "hook",
    # Semantic (100% unsupervised PCA + novelty)
    "novelty_distance": "semantic",
    # Time
    "time_slot_ord": "time",
    "is_prime_time": "time",
    # Style
    "caps_ratio": "style",
    "avg_word_len": "style",
    "emphasis_count": "style",
    "has_ellipsis": "style",
    "has_list_structure": "style",
    "first_person_ratio": "style",
    "second_person_ratio": "style",
    "negation_ratio": "style",
    "has_author_quote": "style",
    # Caption
    "caption_len": "caption",
    "n_hashtags": "caption",
    # Format
    "media_type": "format",
    "n_slides": "format",
    "duration_s": "format",
    "body_len": "format",
    "word_count": "format",
    "line_count": "format",
    # Cadence
    "posts_last_7d": "cadence",
}

_TIPS_BY_GROUP: dict[str, str] = {
    "hook_group": "Усиль первый слайд (хук): сделай короче, добавь конкретику, контраст или личное обращение.",
    "semantic_group": "Текущая тема/подача слабее заходила на канале — попробуй более острый или знакомый аудитории угол.",
    "time_group": "Сдвинь публикацию ближе к прайм-тайму (19:00–23:00 UTC+5) и сравни прогноз.",
    "style_group": "Уменьши долю КАПСА и упрости длинные слова — спокойный ритм обычно читается лучше.",
    "caption_group": "Проверь подпись и хэштеги (добавь короткую осмысленную подводку или убери лишний шум).",
    "format_group": "Попробуй скорректировать объём/число слайдов под выбранный формат.",
    "cadence_group": "Проверь частоту постинга — при плотном графике охват одного поста может размываться.",
}


def _prepare_draft_frame(
    text: str,
    media_type: str,
    publish_dt: str | pd.Timestamp,
    caption: str = "",
    duration_s: float = 0.0,
) -> tuple[pd.DataFrame, str, str]:
    ts = pd.to_datetime(publish_dt)
    cap_clean, n_tags = strip_hashtags(caption)
    nar = parse_narrative(text)
    if nar is not None:
        explicit_hook = nar["hook"]
        n_slides = int(nar["n_slides"])
    else:
        explicit_hook = ""
        n_slides = 1 if media_type != "carousel" else max(2, len([ln for ln in text.splitlines() if ln.strip()]))

    cleaned_post = clean_whitespace(text)
    hook_text, body_text = split_hook_body(text, explicit_hook=explicit_hook)

    df = pd.DataFrame(
        [
            {
                "published_at": ts,
                "media_type": media_type,
                "duration_s": float(duration_s),
                "n_slides": n_slides,
                "has_author_quote": 0,
                "post_text": cleaned_post,
                "post_text_raw": text,
                "hook_text": hook_text,
                "body_text": body_text,
                "caption_clean": cap_clean,
                "n_hashtags": n_tags,
                "emphasis_count_raw": emphasis_count(text),
            }
        ]
    )
    return df, hook_text, body_text


def _compute_verdict(multiplier: float) -> tuple[str, str]:
    if multiplier >= 1.15:
        return "Сильнее обычного", "strong"
    if multiplier <= 0.85:
        return "Слабее обычного", "weak"
    return "На уровне нормы", "neutral"


def _build_llm_brief(
    text: str,
    media_type: str,
    publish_dt: pd.Timestamp,
    verdict: str,
    pct_vs_median: float,
    hit_prob_pct: float,
    novelty: dict[str, Any],
    top_positive: list[dict[str, Any]],
    top_negative: list[dict[str, Any]],
    tips: list[str],
) -> str:
    pos_lines = "\n".join(f"  - {f['label']}: {f['pct_impact']:+.0f}%" for f in top_positive) or "  - нет"
    neg_lines = "\n".join(f"  - {f['label']}: {f['pct_impact']:+.0f}%" for f in top_negative) or "  - нет"
    tips_lines = "\n".join(f"  - {t}" for t in tips) or "  - критичных просадок нет"
    ood_note = f"\n⚠️ Внимание (OOD): {novelty['warning']}" if novelty.get("warning") else ""

    return (
        f"Ты — сильный редактор контента для Instagram. Пересобери черновик ниже, "
        f"чтобы усилить слабые стороны, сохранив авторский стиль (минимализм, тихая роскошь, без воды).\n\n"
        f"### Оценка ML-модели\n"
        f"- Формат: `{media_type}` | Время: `{publish_dt.strftime('%Y-%m-%d %H:%M')}`\n"
        f"- Вердикт: **{verdict}** (`{pct_vs_median:+.0f}%` к медиане формата)\n"
        f"- Шанс попасть в топ-33%: **{hit_prob_pct:.0f}%**\n"
        f"- Новизна (OOD): **{novelty['label_ru']}** (`dist={novelty['distance']:.3f}`){ood_note}\n\n"
        f"### Что тянет вверх\n{pos_lines}\n\n"
        f"### Что тянет вниз\n{neg_lines}\n\n"
        f"### Рекомендации\n{tips_lines}\n\n"
        f"### Исходный черновик\n{text.strip()}\n\n"
        f"### Задача\n"
        f"1. Предложи 3 более сильных варианта хука (1-й слайд).\n"
        f"2. Перепиши основной текст, убрав найденные слабые места.\n"
        f"3. Кратко объясни, что именно улучшил."
    )


def predict_draft(
    text: str,
    media_type: str,
    publish_dt: str | pd.Timestamp,
    caption: str = "",
    duration_s: float = 0.0,
    bundle_path: str | Path = "models/model_bundle.joblib",
    bundle: dict[str, Any] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Predict relative reach multiplier, Top-33% hit prob, OOD novelty, grouped SHAP % + sub-details, and LLM brief."""
    import shap

    b = bundle if bundle is not None else joblib.load(bundle_path)
    model = b["model"]
    model_name: str = b["model_name"]
    sem = b["semantic_extractor"]
    emb_model_name: str = b.get("emb_model_name", DEFAULT_MODEL_NAME)
    use_dense_emb: bool = bool(b.get("use_dense_emb", True))

    ts = pd.to_datetime(publish_dt)
    draft_df, hook_text, body_text = _prepare_draft_frame(
        text=text,
        media_type=media_type,
        publish_dt=ts,
        caption=caption,
        duration_s=duration_s,
    )
    tab = extract_tabular_features(
        draft_df,
        is_inference=True,
        default_posts_7d=b.get("recent_posts_7d", 5.0),
        feature_set="v2",
    )

    hook_emb = embed_texts([hook_text], model_name=emb_model_name)
    body_emb = embed_texts([body_text], model_name=emb_model_name)
    sem_feats = sem.transform(hook_emb, body_emb, index=draft_df.index)
    novelty_dist = float(sem_feats["novelty_distance"].iloc[0])
    novelty = sem.novelty_.classify(novelty_dist)

    if use_dense_emb:
        X = pd.concat([tab, sem_feats], axis=1)[b["feature_columns"]]
    else:
        X = tab[b["feature_columns"]]

    if model_name == "lightgbm":
        X_pred = X.copy()
        for col in CATEGORICAL_FEATURES:
            cats = b["lgb_categories"].get(col, [])
            X_pred[col] = pd.Categorical(X_pred[col].astype(str), categories=cats)
        y_hat = float(np.asarray(model.predict(X_pred))[0])
    elif model_name == "blend_lgb_ridge":
        X_pred = X.copy()
        for col in CATEGORICAL_FEATURES:
            cats = b["lgb_categories"].get(col, [])
            X_pred[col] = pd.Categorical(X_pred[col].astype(str), categories=cats)
        y_lgb = float(np.asarray(model["lgb"].predict(X_pred))[0])
        y_ridge = float(np.asarray(model["ridge"].predict(X))[0])
        y_hat = 0.5 * y_lgb + 0.5 * y_ridge
    else:
        X_pred = X
        y_hat = float(np.asarray(model.predict(X_pred))[0])

    input_warning = detect_gibberish(str(draft_df["post_text"].iloc[0]))
    mult = float(np.exp(y_hat))
    pct_vs_median = (mult - 1.0) * 100.0
    mult_low = float(np.exp(y_hat + b["res_q15"]))
    mult_high = float(np.exp(y_hat + b["res_q85"]))
    fmt_med = float(b["format_medians"].get(media_type, b["channel_median"]))
    est_reach = int(round(fmt_med * mult))
    verdict, verdict_level = _compute_verdict(mult)

    top33_thr = float(b.get("top33_threshold", 0.35))
    resid_std = float(b.get("resid_std", 0.85))
    hit_prob_top33 = float(np.clip(norm.sf((top33_thr - y_hat) / resid_std) * 100.0, 1.0, 99.0))

    # Grouped SHAP contributions + expandable sub-feature details
    group_sums: dict[str, float] = {key: 0.0 for key in _GROUP_META}
    group_details: dict[str, list[dict[str, Any]]] = {key: [] for key in _GROUP_META}
    shap_model = None
    shap_scale = 1.0
    if model_name.startswith("catboost") or model_name == "lightgbm":
        shap_model = model
    elif model_name == "blend_lgb_ridge":
        shap_model = model["lgb"]
        shap_scale = 0.5

    if shap_model is not None:
        explainer = shap.TreeExplainer(shap_model)
        sv_row = np.asarray(explainer.shap_values(X_pred)).reshape(-1) * shap_scale
        pca_sum = 0.0
        for col, sv_val in zip(X.columns, sv_row):
            sv_f = float(sv_val)
            if col.startswith("emb_pca_"):
                group_sums["semantic"] += sv_f
                pca_sum += sv_f
                continue
            grp = _FEATURE_TO_GROUP.get(col, "style")
            group_sums[grp] = group_sums.get(grp, 0.0) + sv_f
            if abs(sv_f) >= 0.002:
                group_details[grp].append(
                    {
                        "feature": col,
                        "label": FEATURE_LABELS_RU.get(col, col),
                        "value": _fmt_subval(col, X.iloc[0][col]),
                        "pct_impact": round((math.exp(sv_f) - 1.0) * 100.0, 1),
                    }
                )
        if abs(pca_sum) >= 0.002:
            group_details["semantic"].append(
                {
                    "feature": "emb_pca_group",
                    "label": "Смысловой вектор (PCA)",
                    "value": "4 оси",
                    "pct_impact": round((math.exp(pca_sum) - 1.0) * 100.0, 1),
                }
            )

    factors: list[dict[str, Any]] = []
    for grp_key, sv_sum in group_sums.items():
        if abs(sv_sum) < 1e-4:
            continue
        feat_id, label_ru = _GROUP_META[grp_key]
        disp_val = ts.strftime("%H:%M") if grp_key == "time" else (media_type if grp_key == "format" else "группа")
        details = sorted(group_details[grp_key], key=lambda d: abs(d["pct_impact"]), reverse=True)[:5]
        factors.append(
            {
                "feature": feat_id,
                "label": label_ru,
                "value": disp_val,
                "shap": sv_sum,
                "pct_impact": (math.exp(sv_sum) - 1.0) * 100.0,
                "details": details,
            }
        )

    pos = sorted([f for f in factors if f["shap"] > 0], key=lambda x: x["shap"], reverse=True)[:top_k]
    neg = sorted([f for f in factors if f["shap"] < 0], key=lambda x: x["shap"])[:top_k]

    tips: list[str] = []
    if novelty["level"] == "high" and novelty["warning"]:
        tips.append(novelty["warning"])
    for f in neg:
        tip = _TIPS_BY_GROUP.get(f["feature"])
        if tip and tip not in tips:
            tips.append(tip)
        if len(tips) >= 3:
            break

    llm_brief = _build_llm_brief(
        text=text,
        media_type=media_type,
        publish_dt=ts,
        verdict=verdict,
        pct_vs_median=pct_vs_median,
        hit_prob_pct=hit_prob_top33,
        novelty=novelty,
        top_positive=pos,
        top_negative=neg,
        tips=tips,
    )

    return {
        "exp_id": b.get("exp_id", "v2"),
        "model_name": model_name,
        "y_hat": y_hat,
        "multiplier": mult,
        "pct_vs_median": pct_vs_median,
        "hit_prob_top33": hit_prob_top33,
        "verdict": verdict,
        "verdict_level": verdict_level,
        "mult_low": mult_low,
        "mult_high": mult_high,
        "format_median_reach": fmt_med,
        "est_reach": est_reach,
        "novelty": novelty,
        "input_warning": input_warning,
        "top_positive": pos,
        "top_negative": neg,
        "tips": tips,
        "llm_brief": llm_brief,
    }
