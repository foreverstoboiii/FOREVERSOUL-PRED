from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import norm, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fsp.config import Config
from fsp.features.builder import (
    CATEGORICAL_FEATURES,
    FEATURE_LABELS_RU,
    NUMERIC_FEATURES,
    V1_CATEGORICAL_FEATURES,
    V1_NUMERIC_FEATURES,
    TextEmbeddingTransformer,
    extract_tabular_features,
)
from fsp.features.embeddings import (
    DEFAULT_MODEL_NAME,
    SemanticFeatureExtractor,
    embed_texts,
)

_TG_ERA_START = pd.Timestamp("2026-04-12")
_SOURCE_WEIGHTS = {"tg": 1.0, "canva_ocr": 0.8, "caption_only": 0.5}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    if np.std(y_pred) < 1e-12 or np.std(y_true) < 1e-12:
        sp = 0.0
    else:
        r = spearmanr(y_true, y_pred).statistic
        sp = float(0.0 if np.isnan(r) else r)

    if len(y_true) >= 6:
        k = max(1, int(round(len(y_true) / 3.0)))
        true_top = set(np.argsort(y_true)[-k:])
        pred_top = set(np.argsort(y_pred)[-k:])
        top33 = float(len(true_top & pred_top) / k)
    else:
        top33 = float("nan")
    return {"spearman": sp, "mae": mae, "top33_hit": top33}


def compute_sample_weights(
    df: pd.DataFrame,
    ref_date: pd.Timestamp,
    half_life_days: float | None = None,
    use_source_weights: bool = True,
) -> np.ndarray:
    n = len(df)
    w = np.ones(n, dtype=float)
    if half_life_days is not None and half_life_days > 0:
        age_days = np.maximum(0.0, (ref_date - pd.to_datetime(df["published_at"])).dt.total_seconds().to_numpy() / 86400.0)
        w *= np.exp(-np.log(2.0) * age_days / float(half_life_days))
    if use_source_weights:
        sw = df["text_source"].map(lambda s: _SOURCE_WEIGHTS.get(str(s), 0.3)).to_numpy(dtype=float)
        if "is_boilerplate" in df.columns:
            bp = df["is_boilerplate"].fillna(0).astype(int).to_numpy()
            sw = np.where(bp == 1, 0.2, sw)
        w *= sw
    # Normalize mean weight to 1.0 for stable regularization scale.
    mean_w = float(np.mean(w))
    return w / mean_w if mean_w > 1e-9 else np.ones(n, dtype=float)


def _make_model(name: str, seed: int, cat_cols: list[str], num_cols: list[str]) -> Any:
    if name == "naive":
        return None
    if name == "blend_lgb_ridge":
        return {
            "lgb": _make_model("lightgbm", seed, cat_cols, num_cols),
            "ridge": Pipeline(
                [
                    (
                        "pre",
                        ColumnTransformer(
                            transformers=[
                                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                                ("num", StandardScaler(), num_cols),
                            ],
                            remainder="drop",
                        ),
                    ),
                    ("reg", Ridge(alpha=100.0)),
                ]
            ),
        }
    if name == "ridge":
        pre = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                ("num", StandardScaler(), num_cols),
            ],
            remainder="drop",
        )
        return Pipeline([("pre", pre), ("reg", Ridge(alpha=50.0))])
    if name == "catboost_rmse":
        return CatBoostRegressor(
            loss_function="RMSE",
            depth=4,
            l2_leaf_reg=15.0,
            learning_rate=0.03,
            iterations=350,
            random_seed=seed,
            verbose=0,
        )
    if name == "catboost_huber":
        return CatBoostRegressor(
            loss_function="Huber:delta=0.8",
            depth=3,
            l2_leaf_reg=25.0,
            learning_rate=0.03,
            iterations=300,
            random_seed=seed,
            verbose=0,
        )
    if name == "blend_lgb_ridge":
        X_tr_lgb = X_tr.copy()
        X_va_lgb = X_va.copy()
        for col in cat_cols:
            cats = sorted(set(X_tr_lgb[col].astype(str)) | set(X_va_lgb[col].astype(str)))
            X_tr_lgb[col] = pd.Categorical(X_tr_lgb[col].astype(str), categories=cats)
            X_va_lgb[col] = pd.Categorical(X_va_lgb[col].astype(str), categories=cats)
        model["lgb"].fit(X_tr_lgb, y_tr, sample_weight=sample_weight)
        model["ridge"].fit(X_tr, y_tr, reg__sample_weight=sample_weight)
        p_lgb = np.asarray(model["lgb"].predict(X_va_lgb), dtype=float)
        p_ridge = np.asarray(model["ridge"].predict(X_va), dtype=float)
        return 0.5 * p_lgb + 0.5 * p_ridge
    if name == "lightgbm":
        return LGBMRegressor(
            max_depth=3,
            num_leaves=7,
            min_child_samples=20,
            learning_rate=0.03,
            n_estimators=220,
            reg_alpha=1.5,
            reg_lambda=8.0,
            random_state=seed,
            verbose=-1,
        )
    raise ValueError(f"Unknown model name: {name}")


def _fit_and_predict(
    name: str,
    model: Any,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    cat_cols: list[str],
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    if name == "naive":
        return np.zeros(len(X_va), dtype=float)
    if name.startswith("catboost"):
        model.fit(X_tr, y_tr, cat_features=cat_cols, sample_weight=sample_weight)
        return np.asarray(model.predict(X_va), dtype=float)
    if name == "blend_lgb_ridge":
        X_tr_lgb = X_tr.copy()
        X_va_lgb = X_va.copy()
        for col in cat_cols:
            cats = sorted(set(X_tr_lgb[col].astype(str)) | set(X_va_lgb[col].astype(str)))
            X_tr_lgb[col] = pd.Categorical(X_tr_lgb[col].astype(str), categories=cats)
            X_va_lgb[col] = pd.Categorical(X_va_lgb[col].astype(str), categories=cats)
        model["lgb"].fit(X_tr_lgb, y_tr, sample_weight=sample_weight)
        model["ridge"].fit(X_tr, y_tr, reg__sample_weight=sample_weight)
        p_lgb = np.asarray(model["lgb"].predict(X_va_lgb), dtype=float)
        p_ridge = np.asarray(model["ridge"].predict(X_va), dtype=float)
        return 0.5 * p_lgb + 0.5 * p_ridge
    if name == "lightgbm":
        X_tr_lgb = X_tr.copy()
        X_va_lgb = X_va.copy()
        for col in cat_cols:
            cats = sorted(set(X_tr_lgb[col].astype(str)) | set(X_va_lgb[col].astype(str)))
            X_tr_lgb[col] = pd.Categorical(X_tr_lgb[col].astype(str), categories=cats)
            X_va_lgb[col] = pd.Categorical(X_va_lgb[col].astype(str), categories=cats)
        model.fit(X_tr_lgb, y_tr, sample_weight=sample_weight)
        return np.asarray(model.predict(X_va_lgb), dtype=float)
    if name == "blend_lgb_ridge":
        return {
            "lgb": _make_model("lightgbm", seed, cat_cols, num_cols),
            "ridge": Pipeline(
                [
                    (
                        "pre",
                        ColumnTransformer(
                            transformers=[
                                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                                ("num", StandardScaler(), num_cols),
                            ],
                            remainder="drop",
                        ),
                    ),
                    ("reg", Ridge(alpha=100.0)),
                ]
            ),
        }
    if name == "ridge":
        model.fit(X_tr, y_tr, reg__sample_weight=sample_weight)
        return np.asarray(model.predict(X_va), dtype=float)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_va), dtype=float)


def _build_matrices(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feature_set: str,
    use_dense_emb: bool,
    hook_emb_all: np.ndarray | None,
    body_emb_all: np.ndarray | None,
    tr_pos: np.ndarray,
    va_pos: np.ndarray,
    svd_components: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    X_tr_tab = extract_tabular_features(tr_df, feature_set=feature_set)
    X_va_tab = extract_tabular_features(va_df, feature_set=feature_set)

    # Recompute cadence on combined timeline so first val row sees its real past post (zero target leakage).
    combo_df = pd.DataFrame(
        {
            "published_at": pd.concat([tr_df["published_at"], va_df["published_at"]]),
            "media_type": "carousel",
            "post_text": "",
        }
    )
    combo_feats = extract_tabular_features(combo_df, feature_set=feature_set)
    X_va_tab["posts_last_7d"] = combo_feats.loc[va_df.index, "posts_last_7d"]
    if feature_set == "v1":
        X_va_tab["hours_since_prev_post"] = combo_feats.loc[va_df.index, "hours_since_prev_post"]

    if feature_set == "v1":
        emb = TextEmbeddingTransformer(n_components=svd_components, random_state=random_seed)
        s_tr = emb.fit_transform(tr_df["post_text"].fillna(""), index=tr_df.index)
        s_va = emb.transform(va_df["post_text"].fillna(""), index=va_df.index)
        X_tr = pd.concat([X_tr_tab, s_tr], axis=1)
        X_va = pd.concat([X_va_tab, s_va], axis=1)
        cat_cols = list(V1_CATEGORICAL_FEATURES)
        num_cols = list(V1_NUMERIC_FEATURES) + list(s_tr.columns)
        return X_tr, X_va, cat_cols, num_cols

    if use_dense_emb and hook_emb_all is not None and body_emb_all is not None:
        sem = SemanticFeatureExtractor(n_pca=4, k_novelty=5, random_state=random_seed)
        bp = tr_df["is_boilerplate"].fillna(0).astype(int).to_numpy() if "is_boilerplate" in tr_df.columns else np.zeros(len(tr_df))
        valid_mask = bp == 0
        s_tr = sem.fit_transform(
            hook_emb_all[tr_pos],
            body_emb_all[tr_pos],
            valid_mask=valid_mask,
            index=tr_df.index,
        )
        s_va = sem.transform(hook_emb_all[va_pos], body_emb_all[va_pos], index=va_df.index)
        X_tr = pd.concat([X_tr_tab, s_tr], axis=1)
        X_va = pd.concat([X_va_tab, s_va], axis=1)
        cat_cols = list(CATEGORICAL_FEATURES)
        num_cols = list(NUMERIC_FEATURES) + list(s_tr.columns)
        return X_tr, X_va, cat_cols, num_cols

    cat_cols = list(CATEGORICAL_FEATURES)
    num_cols = list(NUMERIC_FEATURES)
    return X_tr_tab, X_va_tab, cat_cols, num_cols


def _eval_config(
    exp_id: str,
    train_val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_val_pos: np.ndarray,
    test_pos: np.ndarray,
    model_name: str,
    feature_set: str,
    use_dense_emb: bool,
    half_life_days: float | None,
    use_source_weights: bool,
    hook_emb_all: np.ndarray | None,
    body_emb_all: np.ndarray | None,
    cfg: Config,
    drop_cols: list[str] | None = None,
) -> dict[str, Any]:
    tscv = TimeSeriesSplit(n_splits=cfg.model.cv_splits, gap=cfg.model.cv_gap)
    oof_true: list[np.ndarray] = []
    oof_pred: list[np.ndarray] = []
    tg_true: list[np.ndarray] = []
    tg_pred: list[np.ndarray] = []
    dropped = set(drop_cols or [])

    for tr_idx, va_idx in tscv.split(train_val_df):
        tr_f = train_val_df.iloc[tr_idx]
        va_f = train_val_df.iloc[va_idx]
        tr_p = train_val_pos[tr_idx]
        va_p = train_val_pos[va_idx]

        X_tr, X_va, cat_cols, num_cols = _build_matrices(
            tr_f,
            va_f,
            feature_set=feature_set,
            use_dense_emb=use_dense_emb,
            hook_emb_all=hook_emb_all,
            body_emb_all=body_emb_all,
            tr_pos=tr_p,
            va_pos=va_p,
            svd_components=cfg.model.svd_components,
            random_seed=cfg.model.random_seed,
        )
        if dropped:
            keep = [c for c in X_tr.columns if c not in dropped]
            X_tr = X_tr[keep]
            X_va = X_va[keep]
            num_cols = [c for c in num_cols if c not in dropped]
        sw = None
        if half_life_days is not None or use_source_weights:
            ref = pd.Timestamp(va_f["published_at"].min())
            sw = compute_sample_weights(tr_f, ref_date=ref, half_life_days=half_life_days, use_source_weights=use_source_weights)

        model = _make_model(model_name, cfg.model.random_seed, cat_cols, num_cols)
        pred = _fit_and_predict(model_name, model, X_tr, tr_f["y"].to_numpy(dtype=float), X_va, cat_cols, sample_weight=sw)
        y_va = va_f["y"].to_numpy(dtype=float)
        oof_true.append(y_va)
        oof_pred.append(pred)
        if pd.Timestamp(va_f["published_at"].median()) >= _TG_ERA_START:
            tg_true.append(y_va)
            tg_pred.append(pred)

    all_t = np.concatenate(oof_true)
    all_p = np.concatenate(oof_pred)
    cv_m = compute_metrics(all_t, all_p)
    if tg_true:
        tg_m = compute_metrics(np.concatenate(tg_true), np.concatenate(tg_pred))
    else:
        tg_m = cv_m

    # Holdout test evaluation
    X_tr_all, X_te, cat_cols, num_cols = _build_matrices(
        train_val_df,
        test_df,
        feature_set=feature_set,
        use_dense_emb=use_dense_emb,
        hook_emb_all=hook_emb_all,
        body_emb_all=body_emb_all,
        tr_pos=train_val_pos,
        va_pos=test_pos,
        svd_components=cfg.model.svd_components,
        random_seed=cfg.model.random_seed,
    )
    if dropped:
        keep = [c for c in X_tr_all.columns if c not in dropped]
        X_tr_all = X_tr_all[keep]
        X_te = X_te[keep]
        num_cols = [c for c in num_cols if c not in dropped]
    sw_all = None
    if half_life_days is not None or use_source_weights:
        sw_all = compute_sample_weights(
            train_val_df,
            ref_date=pd.Timestamp(test_df["published_at"].min()),
            half_life_days=half_life_days,
            use_source_weights=use_source_weights,
        )
    te_model = _make_model(model_name, cfg.model.random_seed, cat_cols, num_cols)
    te_pred = _fit_and_predict(
        model_name, te_model, X_tr_all, train_val_df["y"].to_numpy(dtype=float), X_te, cat_cols, sample_weight=sw_all
    )
    y_te = test_df["y"].to_numpy(dtype=float)
    te_m = compute_metrics(y_te, te_pred)

    return {
        "exp_id": exp_id,
        "model": model_name,
        "feature_set": feature_set,
        "dense_emb": use_dense_emb,
        "half_life": half_life_days if half_life_days is not None else 0,
        "source_weights": use_source_weights,
        "cv_spearman": cv_m["spearman"],
        "cv_mae": cv_m["mae"],
        "cv_top33": cv_m["top33_hit"],
        "tg_cv_spearman": tg_m["spearman"],
        "tg_cv_mae": tg_m["mae"],
        "tg_cv_top33": tg_m["top33_hit"],
        "test_spearman": te_m["spearman"],
        "test_mae": te_m["mae"],
        "test_top33": te_m["top33_hit"],
        "_drop_cols": list(dropped),
        "_oof_resid": all_t - all_p,
        "_oof_pred": all_p,
        "_oof_true": all_t,
        "_test_pred": te_pred,
    }


def train_and_evaluate(dataset_df: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    """Run iterative v2 experiments, select best by TG-era CV Spearman, calibrate Top-33% prob, fit OOD, save bundle."""
    df = (
        dataset_df[dataset_df["y"].notna() & dataset_df["is_mature"].astype(bool)]
        .sort_values(["published_at", "post_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    if len(df) < 40:
        raise ValueError(f"Not enough mature labeled rows for training: {len(df)}")

    # Compute/load cached dense embeddings once (fast after first run)
    emb_cache = cfg.paths.interim_dir / "embeddings_cache.parquet"
    print(f"[train] loading dense embeddings ({DEFAULT_MODEL_NAME})...")
    hook_emb_all = embed_texts(df["hook_text"].fillna(df["post_text"]).fillna(""), cache_path=emb_cache)
    body_emb_all = embed_texts(df["body_text"].fillna(df["post_text"]).fillna(""), cache_path=emb_cache)

    n_total = len(df)
    split_idx = int(round(n_total * (1.0 - cfg.model.test_fraction)))
    train_val_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    train_val_pos = np.arange(0, split_idx)
    test_pos = np.arange(split_idx, n_total)

    # Compute CV-only feature pruning list using the last TG-era CV validation fold (NEVER touches test_df!)
    cv_drop_cols = _cv_prune_features(train_val_df, hook_emb_all, body_emb_all, train_val_pos, cfg)
    print(f"[train] CV-only pruned features ({len(cv_drop_cols)}): {cv_drop_cols}")

    specs: list[dict[str, Any]] = [
        # Naive baseline
        {"exp_id": "v2.0_naive", "model_name": "naive", "feature_set": "v1", "use_dense_emb": False, "half_life_days": None, "use_source_weights": False, "drop_cols": None},
        # v2.0 clean data + v1 features + TF-IDF SVD
        {"exp_id": "v2.0_clean_base_lgb", "model_name": "lightgbm", "feature_set": "v1", "use_dense_emb": False, "half_life_days": None, "use_source_weights": False, "drop_cols": None},
        # v2.1 pruned smooth time + Hook/Body features (uniform weights)
        {"exp_id": "v2.1_pruned_cb_huber", "model_name": "catboost_huber", "feature_set": "v2", "use_dense_emb": False, "half_life_days": None, "use_source_weights": False, "drop_cols": None},
        {"exp_id": "v2.1_pruned_lgb", "model_name": "lightgbm", "feature_set": "v2", "use_dense_emb": False, "half_life_days": None, "use_source_weights": False, "drop_cols": None},
        # v2.2 gentle drift + boilerplate downweighting
        {"exp_id": "v2.2_gentle_w_lgb", "model_name": "lightgbm", "feature_set": "v2", "use_dense_emb": False, "half_life_days": 365.0, "use_source_weights": True, "drop_cols": None},
        {"exp_id": "v2.2_gentle_w_cb", "model_name": "catboost_huber", "feature_set": "v2", "use_dense_emb": False, "half_life_days": 365.0, "use_source_weights": True, "drop_cols": None},
        # v2.3 unsupervised dense embeddings (PCA(4) + kNN novelty_distance — ZERO target leakage)
        {"exp_id": "v2.3_unsup_emb_lgb", "model_name": "lightgbm", "feature_set": "v2", "use_dense_emb": True, "half_life_days": None, "use_source_weights": False, "drop_cols": None},
        {"exp_id": "v2.3_unsup_emb_cb", "model_name": "catboost_huber", "feature_set": "v2", "use_dense_emb": True, "half_life_days": None, "use_source_weights": False, "drop_cols": None},
        # v2.4 CV-only pruned numeric features + unsupervised embeddings (never peeking at test_df)
        {"exp_id": "v2.4_cv_pruned_lgb", "model_name": "lightgbm", "feature_set": "v2", "use_dense_emb": True, "half_life_days": None, "use_source_weights": False, "drop_cols": cv_drop_cols},
        {"exp_id": "v2.4_cv_pruned_cb", "model_name": "catboost_huber", "feature_set": "v2", "use_dense_emb": True, "half_life_days": None, "use_source_weights": False, "drop_cols": cv_drop_cols},
        {"exp_id": "v2.4_cv_pruned_ridge", "model_name": "ridge", "feature_set": "v2", "use_dense_emb": True, "half_life_days": None, "use_source_weights": False, "drop_cols": cv_drop_cols},
        # v2.5 regularized blend (LightGBM + Ridge) on CV-pruned features
        {"exp_id": "v2.5_blend_lgb_ridge", "model_name": "blend_lgb_ridge", "feature_set": "v2", "use_dense_emb": True, "half_life_days": None, "use_source_weights": False, "drop_cols": cv_drop_cols},
    ]

    results: list[dict[str, Any]] = []
    for sp in specs:
        res = _eval_config(
            train_val_df=train_val_df,
            test_df=test_df,
            train_val_pos=train_val_pos,
            test_pos=test_pos,
            hook_emb_all=hook_emb_all,
            body_emb_all=body_emb_all,
            cfg=cfg,
            **sp,
        )
        results.append(res)
        print(
            f"  {res['exp_id']:22s} | TG-CV sp={res['tg_cv_spearman']:+.3f} mae={res['tg_cv_mae']:.3f} top33={res['tg_cv_top33']:.1%} "
            f"| TEST sp={res['test_spearman']:+.3f} mae={res['test_mae']:.3f} top33={res['test_top33']:.1%}"
        )

    # Save experiments CSV
    cfg.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    exp_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    exp_csv = cfg.paths.reports_dir / "experiments.csv"
    exp_df.to_csv(exp_csv, index=False, encoding="utf-8")

    # Select best non-naive v2 model by composite (TG-era CV Spearman - 0.5 * TG-CV MAE)
    # so calm, well-calibrated models win over noisy high-variance trees.
    candidates = [r for r in results if r["model"] != "naive" and r["feature_set"] == "v2"]
    best = max(candidates, key=lambda r: (r["tg_cv_spearman"] - 0.5 * r["tg_cv_mae"]))

    best_name: str = best["model"]
    use_emb: bool = bool(best["dense_emb"])
    hl: float | None = float(best["half_life"]) if best["half_life"] > 0 else None
    use_sw: bool = bool(best["source_weights"])
    best_drop_cols: list[str] = list(best.get("_drop_cols", []))

    # Calibration stats from OOF residuals for Top-33% hit probability
    resid = best["_oof_resid"]
    resid_std = float(max(0.25, np.std(resid)))
    res_q15 = float(np.quantile(resid, 0.15))
    res_q85 = float(np.quantile(resid, 0.85))
    top33_threshold = float(np.quantile(train_val_df["y"].to_numpy(dtype=float), 2.0 / 3.0))

    test_true_top = (test_df["y"].to_numpy(dtype=float) >= top33_threshold).astype(int)
    test_prob_top = norm.sf((top33_threshold - best["_test_pred"]) / resid_std)
    brier = float(brier_score_loss(test_true_top, np.clip(test_prob_top, 0.0, 1.0)))

    # Global SHAP + Holdout Permutation Importance on held-out test set
    shap_top, perm_audit = _compute_test_shap_and_perm(
        best_name, train_val_df, test_df, train_val_pos, test_pos,
        use_emb, hl, use_sw, hook_emb_all, body_emb_all, cfg,
        drop_cols=best_drop_cols,
    )

    # Fit final production bundle on ALL mature labeled posts (zero raw texts saved!)
    full_tab = extract_tabular_features(df, feature_set="v2")
    full_sem = SemanticFeatureExtractor(n_pca=4, k_novelty=5, random_state=cfg.model.random_seed)
    bp_all = df["is_boilerplate"].fillna(0).astype(int).to_numpy() if "is_boilerplate" in df.columns else np.zeros(len(df))
    valid_all = bp_all == 0
    full_s = full_sem.fit_transform(
        hook_emb_all,
        body_emb_all,
        valid_mask=valid_all,
        index=df.index,
    )

    if use_emb:
        X_full = pd.concat([full_tab, full_s], axis=1)
        num_cols = list(NUMERIC_FEATURES) + list(full_s.columns)
    else:
        X_full = full_tab
        num_cols = list(NUMERIC_FEATURES)
    if best_drop_cols:
        dropped_set = set(best_drop_cols)
        X_full = X_full[[c for c in X_full.columns if c not in dropped_set]]
        num_cols = [c for c in num_cols if c not in dropped_set]
    cat_cols = list(CATEGORICAL_FEATURES)
    y_full = df["y"].to_numpy(dtype=float)
    sw_full = compute_sample_weights(
        df,
        ref_date=pd.Timestamp(df["published_at"].max()),
        half_life_days=hl,
        use_source_weights=use_sw,
    ) if (hl is not None or use_sw) else None

    final_model = _make_model(best_name, cfg.model.random_seed, cat_cols, num_cols)
    lgb_categories: dict[str, list[str]] = {}
    if best_name.startswith("catboost"):
        final_model.fit(X_full, y_full, cat_features=cat_cols, sample_weight=sw_full)
    elif best_name == "lightgbm":
        X_lgb = X_full.copy()
        for col in cat_cols:
            cats = sorted(X_lgb[col].astype(str).unique().tolist())
            lgb_categories[col] = cats
            X_lgb[col] = pd.Categorical(X_lgb[col].astype(str), categories=cats)
        final_model.fit(X_lgb, y_full, sample_weight=sw_full)
    elif best_name == "blend_lgb_ridge":
        X_lgb = X_full.copy()
        for col in cat_cols:
            cats = sorted(X_lgb[col].astype(str).unique().tolist())
            lgb_categories[col] = cats
            X_lgb[col] = pd.Categorical(X_lgb[col].astype(str), categories=cats)
        final_model["lgb"].fit(X_lgb, y_full, sample_weight=sw_full)
        final_model["ridge"].fit(X_full, y_full, reg__sample_weight=sw_full)
    elif best_name == "ridge":
        final_model.fit(X_full, y_full, reg__sample_weight=sw_full)

    # Format recent medians for translating multiplier -> approximate reach
    format_medians: dict[str, float] = {}
    for mtype, grp in df.groupby("media_type"):
        win = cfg.target.windows.get(str(mtype), cfg.target.fallback_window)
        format_medians[str(mtype)] = float(grp["reach"].tail(win).median())
    channel_median = float(df["reach"].tail(cfg.target.fallback_window).median())
    recent_posts_7d = float(full_tab["posts_last_7d"].tail(10).median())

    # Anonymized analytics snapshot for UI Data Viz (ZERO raw texts, captions, post_ids, or links!)
    slot_labels = {
        0: "Ночь · 0–6",
        1: "Утро · 7–12",
        2: "День · 13–17",
        3: "Вечер · 18–21",
        4: "Поздний · 22–23",
    }
    tg_rows = df[df["published_at"] >= _TG_ERA_START].copy()
    tg_rows["_slot"] = full_tab.loc[tg_rows.index, "time_slot_ord"].astype(int)
    time_slots: list[dict[str, Any]] = []
    shrink_m = 10.0
    for slot_id in sorted(slot_labels):
        sub_y = tg_rows.loc[tg_rows["_slot"] == slot_id, "y"].to_numpy(dtype=float)
        if len(sub_y) == 0:
            continue
        n_s = len(sub_y)
        raw_med_y = float(np.median(sub_y))
        shrunk_y = (n_s * raw_med_y + shrink_m * 0.0) / (n_s + shrink_m)
        time_slots.append(
            {
                "slot": int(slot_id),
                "label": slot_labels[slot_id],
                "n": int(n_s),
                "median_mult": round(float(np.exp(shrunk_y)), 3),
                "raw_median_mult": round(float(np.exp(raw_med_y)), 3),
                "mean_mult": round(float(np.exp(np.mean(sub_y))), 3),
                "low_sample": bool(n_s < 5),
            }
        )

    target_dist = [
        {
            "media_type": str(mt),
            "y": round(float(yv), 3),
            "multiplier": round(float(np.exp(yv)), 3),
        }
        for mt, yv in zip(df["media_type"].tolist(), df["y"].tolist())
    ]

    analytics_snapshot = {
        "n_mature": int(n_total),
        "n_train_val": int(len(train_val_df)),
        "n_test": int(len(test_df)),
        "top33_threshold": round(top33_threshold, 3),
        "brier_test": round(brier, 3),
        "res_q15": round(res_q15, 3),
        "res_q85": round(res_q85, 3),
        "time_slots": time_slots,
        "target_dist": target_dist,
        "experiments": [
            {
                "exp_id": str(r["exp_id"]),
                "model": str(r["model"]),
                "tg_cv_spearman": round(float(r["tg_cv_spearman"]), 3),
                "test_spearman": round(float(r["test_spearman"]), 3),
                "test_mae": round(float(r["test_mae"]), 3),
                "test_top33": round(float(r["test_top33"]), 3),
            }
            for r in results
        ],
        "global_shap": [
            {"feature": str(col), "label": str(label), "mean_abs_shap": round(float(val), 4)}
            for col, label, val in shap_top[:10]
        ],
        "perm_importance": perm_audit,
        "oof_residuals": [round(float(x), 3) for x in resid.tolist()],
    }

    bundle = {
        "version": "2.0",
        "exp_id": best["exp_id"],
        "model_name": best_name,
        "model": final_model,
        "use_dense_emb": use_emb,
        "emb_model_name": DEFAULT_MODEL_NAME,
        "semantic_extractor": full_sem,  # stores ONLY centroids/PCA/Ridge/anonymized vectors
        "feature_columns": list(X_full.columns),
        "categorical_features": cat_cols,
        "lgb_categories": lgb_categories,
        "res_q15": res_q15,
        "res_q85": res_q85,
        "resid_std": resid_std,
        "top33_threshold": top33_threshold,
        "brier_test": brier,
        "format_medians": format_medians,
        "channel_median": channel_median,
        "recent_posts_7d": recent_posts_7d,
        "n_train": n_total,
        "analytics": analytics_snapshot,
    }

    cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = cfg.paths.models_dir / "model_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    report_path = _write_model_report(
        results=results,
        best=best,
        shap_top=shap_top,
        brier=brier,
        top33_threshold=top33_threshold,
        n_train_val=len(train_val_df),
        n_test=len(test_df),
        train_range=(train_val_df["published_at"].min(), train_val_df["published_at"].max()),
        test_range=(test_df["published_at"].min(), test_df["published_at"].max()),
        reports_dir=cfg.paths.reports_dir,
    )

    return {
        "best_exp": best["exp_id"],
        "best_model": best_name,
        "brier_test": brier,
        "bundle_path": bundle_path,
        "report_path": report_path,
        "experiments_csv": exp_csv,
        "results": results,
    }


def _cv_prune_features(
    train_val_df: pd.DataFrame,
    hook_emb_all: np.ndarray,
    body_emb_all: np.ndarray,
    train_val_pos: np.ndarray,
    cfg: Config,
    n_repeats: int = 6,
) -> list[str]:
    """Identify numeric features with negative mean Permutation Importance across all TG-era CV folds."""
    tscv = TimeSeriesSplit(n_splits=cfg.model.cv_splits, gap=cfg.model.cv_gap)
    splits = list(tscv.split(train_val_df))
    tg_splits = [
        (tr_idx, va_idx)
        for tr_idx, va_idx in splits
        if pd.Timestamp(train_val_df.iloc[va_idx]["published_at"].median()) >= _TG_ERA_START
    ]
    eval_splits = tg_splits if tg_splits else [splits[-1]]
    rng = np.random.default_rng(cfg.model.random_seed)
    deltas_by_col: dict[str, list[float]] = {}

    for tr_idx, va_idx in eval_splits:
        tr_f, va_f = train_val_df.iloc[tr_idx], train_val_df.iloc[va_idx]
        tr_p, va_p = train_val_pos[tr_idx], train_val_pos[va_idx]
        X_tr, X_va, cat_cols, num_cols = _build_matrices(
            tr_f, va_f, "v2", True, hook_emb_all, body_emb_all,
            tr_p, va_p, cfg.model.svd_components, cfg.model.random_seed,
        )
        y_tr = tr_f["y"].to_numpy(dtype=float)
        y_va = va_f["y"].to_numpy(dtype=float)
        X_tr_l, X_va_l = X_tr.copy(), X_va.copy()
        for col in cat_cols:
            cats = sorted(set(X_tr_l[col].astype(str)) | set(X_va_l[col].astype(str)))
            X_tr_l[col] = pd.Categorical(X_tr_l[col].astype(str), categories=cats)
            X_va_l[col] = pd.Categorical(X_va_l[col].astype(str), categories=cats)

        model = _make_model("lightgbm", cfg.model.random_seed, cat_cols, num_cols)
        model.fit(X_tr_l, y_tr)
        base_sp = compute_metrics(y_va, np.asarray(model.predict(X_va_l), dtype=float))["spearman"]

        for col in num_cols:
            if col.startswith("emb_pca_") or col == "novelty_distance":
                continue
            shuf_sps = []
            for _ in range(n_repeats):
                Xp = X_va_l.copy()
                Xp[col] = X_va_l[col].iloc[rng.permutation(len(Xp))].to_numpy()
                shuf_sps.append(compute_metrics(y_va, np.asarray(model.predict(Xp), dtype=float))["spearman"])
            deltas_by_col.setdefault(col, []).append(float(base_sp - np.mean(shuf_sps)))

    return [col for col, vals in deltas_by_col.items() if float(np.mean(vals)) <= -0.002]


def _compute_test_shap_and_perm(
    model_name: str,
    train_val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tr_pos: np.ndarray,
    te_pos: np.ndarray,
    use_emb: bool,
    hl: float | None,
    use_sw: bool,
    hook_emb_all: np.ndarray,
    body_emb_all: np.ndarray,
    cfg: Config,
    n_repeats: int = 10,
    drop_cols: list[str] | None = None,
) -> tuple[list[tuple[str, str, float]], list[dict[str, Any]]]:
    import shap

    X_tr, X_te, cat_cols, num_cols = _build_matrices(
        train_val_df, test_df, "v2", use_emb, hook_emb_all, body_emb_all,
        tr_pos, te_pos, cfg.model.svd_components, cfg.model.random_seed,
    )
    if drop_cols:
        dropped = set(drop_cols)
        keep = [c for c in X_tr.columns if c not in dropped]
        X_tr = X_tr[keep]
        X_te = X_te[keep]
        num_cols = [c for c in num_cols if c not in dropped]
    y_te = test_df["y"].to_numpy(dtype=float)
    sw = compute_sample_weights(
        train_val_df, pd.Timestamp(test_df["published_at"].min()), hl, use_sw
    ) if (hl is not None or use_sw) else None
    model = _make_model(model_name, cfg.model.random_seed, cat_cols, num_cols)

    if model_name.startswith("catboost"):
        model.fit(X_tr, train_val_df["y"].to_numpy(dtype=float), cat_features=cat_cols, sample_weight=sw)
        X_te_eval = X_te.copy()
        sv = shap.TreeExplainer(model).shap_values(X_te_eval)
    elif model_name == "lightgbm":
        X_tr_l, X_te_eval = X_tr.copy(), X_te.copy()
        for col in cat_cols:
            cats = sorted(set(X_tr_l[col].astype(str)) | set(X_te_eval[col].astype(str)))
            X_tr_l[col] = pd.Categorical(X_tr_l[col].astype(str), categories=cats)
            X_te_eval[col] = pd.Categorical(X_te_eval[col].astype(str), categories=cats)
        model.fit(X_tr_l, train_val_df["y"].to_numpy(dtype=float), sample_weight=sw)
        sv = shap.TreeExplainer(model).shap_values(X_te_eval)
    elif model_name == "blend_lgb_ridge":
        X_tr_l, X_te_eval = X_tr.copy(), X_te.copy()
        for col in cat_cols:
            cats = sorted(set(X_tr_l[col].astype(str)) | set(X_te_eval[col].astype(str)))
            X_tr_l[col] = pd.Categorical(X_tr_l[col].astype(str), categories=cats)
            X_te_eval[col] = pd.Categorical(X_te_eval[col].astype(str), categories=cats)
        model["lgb"].fit(X_tr_l, train_val_df["y"].to_numpy(dtype=float), sample_weight=sw)
        model["ridge"].fit(X_tr, train_val_df["y"].to_numpy(dtype=float), reg__sample_weight=sw)
        sv = np.asarray(shap.TreeExplainer(model["lgb"]).shap_values(X_te_eval)) * 0.5
        model = model["lgb"]  # used for permutation importance on the tree head
    else:
        return [], []

    mean_abs = np.abs(np.asarray(sv)).mean(axis=0)
    shap_map: dict[str, float] = {}
    pca_cols = [c for c in X_te_eval.columns if c.startswith("emb_pca_")]
    pca_sum = 0.0
    for col, val in zip(X_te_eval.columns, mean_abs):
        if col in pca_cols:
            pca_sum += float(val)
        else:
            shap_map[col] = float(val)
    if pca_cols and pca_sum > 0:
        shap_map["emb_pca_group"] = pca_sum

    items = [
        (col, "Семантика текста (PCA)" if col == "emb_pca_group" else FEATURE_LABELS_RU.get(col, col), val)
        for col, val in shap_map.items()
    ]
    items.sort(key=lambda x: x[2], reverse=True)

    # Permutation Importance on held-out test set (truth audit vs SHAP!)
    base_pred = np.asarray(model.predict(X_te_eval), dtype=float)
    base_sp = compute_metrics(y_te, base_pred)["spearman"]
    rng = np.random.default_rng(cfg.model.random_seed)

    perm_groups: list[tuple[str, str, list[str]]] = []
    if pca_cols:
        perm_groups.append(("emb_pca_group", "Семантика текста (PCA)", pca_cols))
    for col in X_te_eval.columns:
        if col not in pca_cols:
            perm_groups.append((col, FEATURE_LABELS_RU.get(col, col), [col]))

    perm_rows: list[dict[str, Any]] = []
    for key, label, cols in perm_groups:
        shuf_sps: list[float] = []
        for _ in range(n_repeats):
            X_perm = X_te_eval.copy()
            perm_idx = rng.permutation(len(X_perm))
            for c in cols:
                X_perm[c] = X_te_eval[c].iloc[perm_idx].to_numpy()
                if isinstance(X_te_eval[c].dtype, pd.CategoricalDtype):
                    X_perm[c] = pd.Categorical(X_perm[c], categories=X_te_eval[c].cat.categories)
            p_pred = np.asarray(model.predict(X_perm), dtype=float)
            shuf_sps.append(compute_metrics(y_te, p_pred)["spearman"])
        delta_sp = float(base_sp - np.mean(shuf_sps))
        perm_rows.append(
            {
                "feature": key,
                "label": label,
                "mean_abs_shap": round(shap_map.get(key, 0.0), 4),
                "delta_spearman": round(delta_sp, 4),
            }
        )

    perm_rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
    return items[:12], perm_rows[:12]


def _write_model_report(
    results: list[dict[str, Any]],
    best: dict[str, Any],
    shap_top: list[tuple[str, str, float]],
    brier: float,
    top33_threshold: float,
    n_train_val: int,
    n_test: int,
    train_range: tuple[pd.Timestamp, pd.Timestamp],
    test_range: tuple[pd.Timestamp, pd.Timestamp],
    reports_dir: Path,
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "model_report.md"

    lines = [
        "# Отчёт v2: эксперименты, валидация и SHAP",
        "",
        f"- **Обучение / CV (`TimeSeriesSplit`, 5 фолдов, `gap=5`):** {n_train_val} зрелых постов (`{train_range[0].date()} .. {train_range[1].date()}`)",
        f"- **Отложенный тест (будущие 20%):** {n_test} зрелых постов (`{test_range[0].date()} .. {test_range[1].date()}`)",
        f"- **Выбранная конфигурация:** `{best['exp_id']}` (модель `{best['model']}`, по TG-era CV Spearman)",
        f"- **Калибровка вероятности Top-33% (порог `y ≥ {top33_threshold:+.2f}`, Test Brier):** `{brier:.3f}`",
        "",
        "## Журнал экспериментов (v2.0 → v2.3)",
        "",
        "| Эксперимент | Модель | Emb | Half-life | TG-CV Sp | TG-CV MAE | Test Sp | Test MAE | Test Top-33% |",
        "| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        mark = "**" if r["exp_id"] == best["exp_id"] else ""
        emb_s = "✓" if r["dense_emb"] else "—"
        hl_s = f"{int(r['half_life'])}d" if r["half_life"] > 0 else "—"
        lines.append(
            f"| {mark}`{r['exp_id']}`{mark} | `{r['model']}` | {emb_s} | {hl_s} | "
            f"{r['tg_cv_spearman']:+.3f} | {r['tg_cv_mae']:.3f} | "
            f"{r['test_spearman']:+.3f} | {r['test_mae']:.3f} | {r['test_top33']:.1%} |"
        )

    if shap_top:
        lines.extend([
            "",
            "## Топ факторов по SHAP (отложенный тест)",
            "",
            "| Признак | Описание | Средний \\|SHAP\\| |",
            "| --- | --- | ---: |",
        ])
        for col, label, val in shap_top:
            lines.append(f"| `{col}` | {label} | {val:.4f} |")

    lines.extend([
        "",
        "## Ключевые улучшения относительно v1",
        "",
        "- Из `post_text` полностью вычищены буквальные теги `HOOK`/`FINAL`/`[1]` и OCR-мусор.",
        "- Шумные/переобучающиеся признаки (`hour_local`, `hour_sin/cos`, `hours_since_prev_post`, `dow`, `text_source`) заменены на гладкий слот времени (`time_slot_ord`, `is_prime_time`) и раздельные признаки **Хук / Тело**.",
        "- Добавлены веса свежести (Concept Drift) и качества источника текста.",
        "- Встроен детектор новизны (`NoveltyDetector`, k-NN косинусная дистанция) и калиброванный шанс попадания в Top-33%.",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
