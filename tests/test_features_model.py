from __future__ import annotations

import pandas as pd

from fsp.features.builder import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TextEmbeddingTransformer,
    extract_tabular_features,
)


def test_extract_tabular_features_parity() -> None:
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
                "post_text": "Ты не устал от людей? 3 причины\n[1] Первый шаг",
                "post_text_raw": "Ты [не] устал от людей? 3 причины\n[1] Первый шаг",
                "hook_text": "Ты не устал от людей?",
                "caption_clean": "Короткая подпись",
                "n_hashtags": 2,
                "emphasis_count_raw": 2,
            }
        ]
    )
    feats_tr = extract_tabular_features(df, is_inference=False)
    feats_in = extract_tabular_features(df, is_inference=True)
    assert list(feats_tr.columns) == CATEGORICAL_FEATURES + NUMERIC_FEATURES
    assert list(feats_in.columns) == CATEGORICAL_FEATURES + NUMERIC_FEATURES
    assert int(feats_tr["has_question"].iloc[0]) == 1
    assert int(feats_tr["has_digits"].iloc[0]) == 1
    assert int(feats_tr["has_list_structure"].iloc[0]) == 1
    assert float(feats_tr["second_person_count"].iloc[0]) == 1.0
    assert float(feats_tr["negation_count"].iloc[0]) == 1.0


def test_text_embedding_transformer_no_crash_and_shape() -> None:
    tr = ["первый текст про тишину", "второй текст про людей", "третий текст про тишину и людей"]
    te = ["новый текст про тишину"]
    emb = TextEmbeddingTransformer(n_components=4, random_state=42)
    X_tr = emb.fit_transform(tr)
    X_te = emb.transform(te)
    assert X_tr.shape == (3, 4)
    assert X_te.shape == (1, 4)
