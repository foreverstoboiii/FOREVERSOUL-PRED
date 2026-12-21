from __future__ import annotations

import pandas as pd

from fsp.features.builder import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    V1_CATEGORICAL_FEATURES,
    V1_NUMERIC_FEATURES,
    TextEmbeddingTransformer,
    extract_tabular_features,
)


def test_extract_tabular_features_v2_and_v1_parity() -> None:
    df = pd.DataFrame(
        [
            {
                "published_at": pd.Timestamp("2026-07-10 19:30:00"),
                "media_type": "carousel",
                "duration_s": 0.0,
                "n_slides": 5,
                "text_source": "tg",
                "tg_kind": "narrative",
                "has_hook": 1,
                "has_final": 1,
                "has_author_quote": 0,
                "post_text": "Ты не устал от людей? 3 причины\nПервый шаг",
                "post_text_raw": "[HOOK]\nТы [не] устал от людей? 3 причины\n[1]\nПервый шаг",
                "hook_text": "Ты не устал от людей?",
                "body_text": "3 причины. Первый шаг",
                "caption_clean": "Короткая подпись",
                "n_hashtags": 2,
                "emphasis_count_raw": 1,
            }
        ]
    )
    feats_tr = extract_tabular_features(df, is_inference=False, feature_set="v2")
    feats_in = extract_tabular_features(df, is_inference=True, feature_set="v2")
    assert list(feats_tr.columns) == CATEGORICAL_FEATURES + NUMERIC_FEATURES
    assert list(feats_in.columns) == CATEGORICAL_FEATURES + NUMERIC_FEATURES
    assert int(feats_tr["time_slot_ord"].iloc[0]) == 3  # evening 18-21
    assert int(feats_tr["is_prime_time"].iloc[0]) == 1  # >= 19
    assert int(feats_tr["hook_has_question"].iloc[0]) == 1
    assert int(feats_tr["hook_has_second_person"].iloc[0]) == 1
    assert int(feats_tr["hook_has_negation"].iloc[0]) == 1

    feats_v1 = extract_tabular_features(df, is_inference=False, feature_set="v1")
    assert list(feats_v1.columns) == V1_CATEGORICAL_FEATURES + V1_NUMERIC_FEATURES


def test_text_embedding_transformer_no_crash_and_shape() -> None:
    tr = ["первый текст про тишину", "второй текст про людей", "третий текст про тишину и людей"]
    te = ["новый текст про тишину"]
    emb = TextEmbeddingTransformer(n_components=4, random_state=42)
    X_tr = emb.fit_transform(tr)
    X_te = emb.transform(te)
    assert X_tr.shape == (3, 4)
    assert X_te.shape == (1, 4)
