from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fsp.config import Config
from fsp.features.builder import (
    CATEGORICAL_FEATURES,
    FEATURE_LABELS_RU,
    NUMERIC_FEATURES,
    TextEmbeddingTransformer,
    extract_tabular_features,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    if np.std(y_pred) < 1e-12 or np.std(y_true) < 1e-12:
        sp = 0.0
    else:
        r = spearmanr(y_true, y_pred).statistic
        sp = float(0.0 if np.isnan(r) else r)

    # Top-33% hit rate: fraction of top-tertile predicted posts in actual top tertile.
    if len(y_true) >= 6:
        k = max(1, int(round(len(y_true) / 3.0)))
        true_top = set(np.argsort(y_true)[-k:])
        pred_top = set(np.argsort(y_pred)[-k:])
        top33 = float(len(true_top & pred_top) / k)
    else:
        top33 = float("nan")
    return {"spearman": sp, "mae": mae, "top33_hit": top33}


def _build_fold_matrices(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    svd_components: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, TextEmbeddingTransformer]:
    X_tr_tab = extract_tabular_features(train_df)
    X_va_tab = extract_tabular_features(val_df)

    # Recompute cadence for val_df using the combined timeline so the first val post
    # sees its actual previous post (strictly past-only, no target leakage).
    combo_ts = pd.concat([train_df[["published_at"]], val_df[["published_at"]]], ignore_index=False)
    combo_df = pd.DataFrame({"published_at": combo_ts["published_at"], "media_type": "carousel", "post_text": ""})
    combo_feats = extract_tabular_features(combo_df)
    X_va_tab["hours_since_prev_post"] = combo_feats.loc[val_df.index, "hours_since_prev_post"]
    X_va_tab["posts_last_7d"] = combo_feats.loc[val_df.index, "posts_last_7d"]

    embed = TextEmbeddingTransformer(n_components=svd_components, random_state=random_seed)
    svd_tr = embed.fit_transform(train_df["post_text"].fillna(""), index=train_df.index)
    svd_va = embed.transform(val_df["post_text"].fillna(""), index=val_df.index)

    X_tr = pd.concat([X_tr_tab, svd_tr], axis=1)
    X_va = pd.concat([X_va_tab, svd_va], axis=1)
    return X_tr, X_va, embed


def _make_model(name: str, seed: int) -> Any:
    if name == "naive":
        return None
    if name == "ridge":
        pre = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
                ("num", StandardScaler(), NUMERIC_FEATURES + [f"svd_{i}" for i in range(8)]),
            ],
            remainder="drop",
        )
        return Pipeline([("pre", pre), ("reg", Ridge(alpha=50.0))])
    if name == "catboost_rmse":
        return CatBoostRegressor(
            loss_function="RMSE",
            depth=4,
            l2_leaf_reg=10.0,
            learning_rate=0.03,
            iterations=400,
            random_seed=seed,
            verbose=0,
        )
    if name == "catboost_huber":
        return CatBoostRegressor(
            loss_function="Huber:delta=1.0",
            depth=4,
            l2_leaf_reg=10.0,
            learning_rate=0.03,
            iterations=400,
            random_seed=seed,
            verbose=0,
        )
    if name == "lightgbm":
        return LGBMRegressor(
            max_depth=3,
            num_leaves=7,
            min_child_samples=20,
            learning_rate=0.03,
            n_estimators=250,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed,
            verbose=-1,
        )
    raise ValueError(f"Unknown model name: {name}")


def _fit_and_predict(name: str, model: Any, X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame) -> np.ndarray:
    if name == "naive":
        return np.zeros(len(X_va), dtype=float)
    if name.startswith("catboost"):
        model.fit(X_tr, y_tr, cat_features=CATEGORICAL_FEATURES)
        return np.asarray(model.predict(X_va), dtype=float)
    if name == "lightgbm":
        X_tr_lgb = X_tr.copy()
        X_va_lgb = X_va.copy()
        for col in CATEGORICAL_FEATURES:
            cats = sorted(set(X_tr_lgb[col].astype(str)) | set(X_va_lgb[col].astype(str)))
            X_tr_lgb[col] = pd.Categorical(X_tr_lgb[col].astype(str), categories=cats)
            X_va_lgb[col] = pd.Categorical(X_va_lgb[col].astype(str), categories=cats)
        model.fit(X_tr_lgb, y_tr)
        return np.asarray(model.predict(X_va_lgb), dtype=float)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_va), dtype=float)


def train_and_evaluate(dataset_df: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    """Run chronological CV, evaluate on held-out 20% future test set, refit best tree model, and save bundle."""
    df = (
        dataset_df[dataset_df["y"].notna() & dataset_df["is_mature"].astype(bool)]
        .sort_values(["published_at", "post_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    if len(df) < 40:
        raise ValueError(f"Not enough mature labeled rows for training: {len(df)}")

    n_total = len(df)
    split_idx = int(round(n_total * (1.0 - cfg.model.test_fraction)))
    train_val_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    tscv = TimeSeriesSplit(n_splits=cfg.model.cv_splits, gap=cfg.model.cv_gap)
    model_names = ["naive", "ridge", "catboost_rmse", "catboost_huber", "lightgbm"]

    cv_results: dict[str, dict[str, Any]] = {}
    test_results: dict[str, dict[str, float]] = {}

    for name in model_names:
        oof_true: list[np.ndarray] = []
        oof_pred: list[np.ndarray] = []
        fold_metrics: list[dict[str, float]] = []

        for tr_idx, va_idx in tscv.split(train_val_df):
            tr_f = train_val_df.iloc[tr_idx]
            va_f = train_val_df.iloc[va_idx]
            X_tr, X_va, _ = _build_fold_matrices(
                tr_f, va_f, svd_components=cfg.model.svd_components, random_seed=cfg.model.random_seed
            )
            y_tr = tr_f["y"].to_numpy(dtype=float)
            y_va = va_f["y"].to_numpy(dtype=float)
            model = _make_model(name, cfg.model.random_seed)
            if name == "ridge":
                # Keep SVD column names consistent with cfg.model.svd_components
                svd_cols = [f"svd_{i}" for i in range(cfg.model.svd_components)]
                model.named_steps["pre"].transformers = [
                    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
                    ("num", StandardScaler(), NUMERIC_FEATURES + svd_cols),
                ]
            pred = _fit_and_predict(name, model, X_tr, y_tr, X_va)
            oof_true.append(y_va)
            oof_pred.append(pred)
            fold_metrics.append(compute_metrics(y_va, pred))

        pooled_true = np.concatenate(oof_true)
        pooled_pred = np.concatenate(oof_pred)
        pooled_m = compute_metrics(pooled_true, pooled_pred)
        cv_results[name] = {
            "oof_spearman": pooled_m["spearman"],
            "oof_mae": pooled_m["mae"],
            "oof_top33": pooled_m["top33_hit"],
            "mean_spearman": float(np.mean([m["spearman"] for m in fold_metrics])),
            "mean_mae": float(np.mean([m["mae"] for m in fold_metrics])),
            "residuals": pooled_true - pooled_pred,
        }

        # Evaluate on strictly future held-out test set
        X_tr_all, X_te, _ = _build_fold_matrices(
            train_val_df, test_df, svd_components=cfg.model.svd_components, random_seed=cfg.model.random_seed
        )
        y_tr_all = train_val_df["y"].to_numpy(dtype=float)
        y_te = test_df["y"].to_numpy(dtype=float)
        te_model = _make_model(name, cfg.model.random_seed)
        if name == "ridge":
            svd_cols = [f"svd_{i}" for i in range(cfg.model.svd_components)]
            te_model.named_steps["pre"].transformers = [
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
                ("num", StandardScaler(), NUMERIC_FEATURES + svd_cols),
            ]
        te_pred = _fit_and_predict(name, te_model, X_tr_all, y_tr_all, X_te)
        test_results[name] = compute_metrics(y_te, te_pred)

    # Select best tree model by CV Spearman (tie-break by MAE)
    tree_candidates = ["catboost_rmse", "catboost_huber", "lightgbm"]
    best_name = max(
        tree_candidates,
        key=lambda k: (cv_results[k]["oof_spearman"], -cv_results[k]["oof_mae"]),
    )

    # Compute global SHAP importance on held-out test set using best model trained on train_val_df
    shap_top_features = _compute_test_shap(
        best_name, train_val_df, test_df, cfg.model.svd_components, cfg.model.random_seed
    )

    # Refit best model on ALL mature labeled posts for production draft prediction
    full_tab = extract_tabular_features(df)
    full_embed = TextEmbeddingTransformer(
        n_components=cfg.model.svd_components,
        random_state=cfg.model.random_seed,
    )
    full_svd = full_embed.fit_transform(df["post_text"].fillna(""), index=df.index)
    X_full = pd.concat([full_tab, full_svd], axis=1)
    y_full = df["y"].to_numpy(dtype=float)

    final_model = _make_model(best_name, cfg.model.random_seed)
    lgb_categories: dict[str, list[str]] = {}
    if best_name.startswith("catboost"):
        final_model.fit(X_full, y_full, cat_features=CATEGORICAL_FEATURES)
    elif best_name == "lightgbm":
        X_lgb = X_full.copy()
        for col in CATEGORICAL_FEATURES:
            cats = sorted(X_lgb[col].astype(str).unique().tolist())
            lgb_categories[col] = cats
            X_lgb[col] = pd.Categorical(X_lgb[col].astype(str), categories=cats)
        final_model.fit(X_lgb, y_full)

    resid = cv_results[best_name]["residuals"]
    res_q15 = float(np.quantile(resid, 0.15))
    res_q85 = float(np.quantile(resid, 0.85))

    # Recent format rolling medians for converting exp(y_hat) into approx reach
    format_medians: dict[str, float] = {}
    for mtype, grp in df.groupby("media_type"):
        win = cfg.target.windows.get(str(mtype), cfg.target.fallback_window)
        format_medians[str(mtype)] = float(grp["reach"].tail(win).median())
    channel_median = float(df["reach"].tail(cfg.target.fallback_window).median())

    # Default cadence stats from latest posts
    recent_gap = float(np.clip(full_tab["hours_since_prev_post"].tail(10).median(), 1.0, 168.0))
    recent_posts_7d = float(full_tab["posts_last_7d"].tail(10).median())

    bundle = {
        "model_name": best_name,
        "model": final_model,
        "embed": full_embed,
        "feature_columns": list(X_full.columns),
        "categorical_features": CATEGORICAL_FEATURES,
        "lgb_categories": lgb_categories,
        "res_q15": res_q15,
        "res_q85": res_q85,
        "format_medians": format_medians,
        "channel_median": channel_median,
        "recent_gap_h": recent_gap,
        "recent_posts_7d": recent_posts_7d,
        "n_train": n_total,
    }

    cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = cfg.paths.models_dir / "model_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    report_path = _write_model_report(
        cv_results=cv_results,
        test_results=test_results,
        best_name=best_name,
        shap_top=shap_top_features,
        n_train_val=len(train_val_df),
        n_test=len(test_df),
        train_range=(train_val_df["published_at"].min(), train_val_df["published_at"].max()),
        test_range=(test_df["published_at"].min(), test_df["published_at"].max()),
        reports_dir=cfg.paths.reports_dir,
    )

    return {
        "best_model": best_name,
        "bundle_path": bundle_path,
        "report_path": report_path,
        "cv_results": cv_results,
        "test_results": test_results,
        "shap_top": shap_top_features,
        "n_train_val": len(train_val_df),
        "n_test": len(test_df),
    }


def _compute_test_shap(
    model_name: str,
    train_val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    svd_components: int,
    random_seed: int,
) -> list[tuple[str, str, float]]:
    import shap

    X_tr, X_te, _ = _build_fold_matrices(train_val_df, test_df, svd_components, random_seed)
    y_tr = train_val_df["y"].to_numpy(dtype=float)
    model = _make_model(model_name, random_seed)

    if model_name.startswith("catboost"):
        model.fit(X_tr, y_tr, cat_features=CATEGORICAL_FEATURES)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_te)
    else:
        X_tr_lgb = X_tr.copy()
        X_te_lgb = X_te.copy()
        for col in CATEGORICAL_FEATURES:
            cats = sorted(set(X_tr_lgb[col].astype(str)) | set(X_te_lgb[col].astype(str)))
            X_tr_lgb[col] = pd.Categorical(X_tr_lgb[col].astype(str), categories=cats)
            X_te_lgb[col] = pd.Categorical(X_te_lgb[col].astype(str), categories=cats)
        model.fit(X_tr_lgb, y_tr)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_te_lgb)

    mean_abs = np.abs(np.asarray(sv)).mean(axis=0)
    items: list[tuple[str, str, float]] = []
    svd_total = 0.0
    for col, val in zip(X_te.columns, mean_abs):
        if col.startswith("svd_"):
            svd_total += float(val)
        else:
            items.append((col, FEATURE_LABELS_RU.get(col, col), float(val)))
    if svd_total > 0:
        items.append(("text_svd_group", "Тема и лексика текста (SVD)", svd_total))
    items.sort(key=lambda x: x[2], reverse=True)
    return items[:12]


def _write_model_report(
    cv_results: dict[str, dict[str, Any]],
    test_results: dict[str, dict[str, float]],
    best_name: str,
    shap_top: list[tuple[str, str, float]],
    n_train_val: int,
    n_test: int,
    train_range: tuple[pd.Timestamp, pd.Timestamp],
    test_range: tuple[pd.Timestamp, pd.Timestamp],
    reports_dir: Path,
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "model_report.md"

    lines = [
        "# Отчёт об обучении и валидации моделей",
        "",
        f"- **Обучение / CV (`TimeSeriesSplit`):** {n_train_val} зрелых постов (`{train_range[0].date()} .. {train_range[1].date()}`)",
        f"- **Отложенный тест (будущие 20%):** {n_test} зрелых постов (`{test_range[0].date()} .. {test_range[1].date()}`)",
        f"- **Выбранная модель:** `{best_name}` (по CV OOF Spearman)",
        "",
        "## Сравнение моделей",
        "",
        "| Модель | CV OOF Spearman | CV OOF MAE | CV Top-33% | Test Spearman | Test MAE | Test Top-33% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("naive", "ridge", "catboost_rmse", "catboost_huber", "lightgbm"):
        cv = cv_results[name]
        te = test_results[name]
        mark = " **" if name == best_name else ""
        end = "**" if name == best_name else ""
        lines.append(
            f"|{mark}`{name}`{end} | {cv['oof_spearman']:+.3f} | {cv['oof_mae']:.3f} | {cv['oof_top33']:.1%} | "
            f"{te['spearman']:+.3f} | {te['mae']:.3f} | {te['top33_hit']:.1%} |"
        )

    lines.extend([
        "",
        "## Топ факторов по SHAP (отложенный тест)",
        "",
        "| Признак | Описание | Средний |SHAP| |",
        "| --- | --- | ---: |",
    ])
    for col, label, val in shap_top:
        lines.append(f"| `{col}` | {label} | {val:.4f} |")

    lines.extend([
        "",
        "## Диагностические замечания",
        "",
        "- На выборке ~450 постов шум виральности Instagram высок: ориентироваться стоит на ранжирование (`Spearman`, `Top-33% Hit Rate`) и относительные сдвиги факторов SHAP, а не на точный абсолютный охват.",
        "- Все признаки (включая `TF-IDF + TruncatedSVD` и скользящую медиану таргета) считаются строго без заглядывания в будущее.",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
