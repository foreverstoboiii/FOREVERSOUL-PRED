from __future__ import annotations

import numpy as np
import pandas as pd

from fsp.features.embeddings import NoveltyDetector
from fsp.model.train import compute_sample_weights
from fsp.text_utils import (
    clean_ocr_text,
    clean_whitespace,
    detect_gibberish,
    is_boilerplate_caption,
    split_hook_body,
    strip_narrative_tags,
)


def test_strip_narrative_tags_no_literal_hook_final() -> None:
    raw = "[HOOK]\nТы не устал от людей.\n[1]\nПервый слайд.\n[FINAL]\nСними маску."
    stripped = strip_narrative_tags(raw)
    assert "HOOK" not in stripped
    assert "FINAL" not in stripped
    cleaned = clean_whitespace(raw)
    assert "HOOK" not in cleaned
    assert "FINAL" not in cleaned
    assert "Ты не устал от людей." in cleaned


def test_clean_ocr_text_removes_gibberish() -> None:
    raw = "Не будь наивным (ruui%иМ следуй тишине {жru-deч"
    cleaned = clean_ocr_text(raw)
    assert "ruui" not in cleaned
    assert "deч" not in cleaned
    assert "наивным" in cleaned
    assert "тишине" in cleaned


def test_is_boilerplate_caption() -> None:
    assert is_boilerplate_caption("Добро пожаловать в мир мотивации и достижения целей!") is True
    assert is_boilerplate_caption("Иногда тишина громче любых слов.") is False


def test_split_hook_body_variants() -> None:
    h, b = split_hook_body("[HOOK]\nПервая строка.\n[1]\nВторая строка.", explicit_hook="Первая строка.")
    assert h == "Первая строка."
    assert "Вторая строка." in b

    h2, b2 = split_hook_body("Первая фраза. Вторая фраза про тишину.")
    assert h2 == "Первая фраза."
    assert b2 == "Вторая фраза про тишину."


def test_novelty_detector_ood() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(loc=[1.0, 0.0, 0.0, 0.0], scale=0.05, size=(30, 4)).astype(np.float32)
    det = NoveltyDetector(k=5).fit(base)

    in_dom = np.array([[1.0, 0.02, -0.01, 0.0]], dtype=np.float32)
    out_dom = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)

    d_in = float(det.score_distances(in_dom)[0])
    d_out = float(det.score_distances(out_dom)[0])
    assert d_out > d_in
    assert det.classify(d_in)["level"] == "low"
    assert det.classify(d_out)["level"] == "high"


def test_compute_sample_weights_decay_and_boilerplate() -> None:
    df = pd.DataFrame(
        [
            {"published_at": pd.Timestamp("2025-01-01"), "text_source": "caption_only", "is_boilerplate": 1},
            {"published_at": pd.Timestamp("2026-12-01"), "text_source": "tg", "is_boilerplate": 0},
        ]
    )
    w = compute_sample_weights(df, ref_date=pd.Timestamp("2026-12-10"), half_life_days=180.0, use_source_weights=True)
    assert w[1] > w[0] * 10.0
    assert np.isclose(np.mean(w), 1.0)


def test_detect_gibberish_and_winsorization() -> None:
    from fsp.features.builder import extract_tabular_features

    assert detect_gibberish("аоаошоаушо") is not None
    assert detect_gibberish("фывапролдж фвпдлржкв") is not None
    assert detect_gibberish("ааааа ооооо") is not None
    assert detect_gibberish("Ты не устал от людей? Пора сказать нет.") is None

    df = pd.DataFrame(
        [
            {
                "published_at": pd.Timestamp("2026-12-22 21:00"),
                "media_type": "carousel",
                "post_text": "абвгдеёжзийклмнопрстуфхцчшщ",
                "n_hashtags": 99,
                "emphasis_count_raw": 50,
            }
        ]
    )
    f = extract_tabular_features(df, is_inference=True, feature_set="v2")
    assert float(f["avg_word_len"].iloc[0]) == 9.5
    assert float(f["n_hashtags"].iloc[0]) == 12.0
    assert float(f["emphasis_count"].iloc[0]) == 20.0
