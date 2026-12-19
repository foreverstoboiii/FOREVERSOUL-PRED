from __future__ import annotations

import pandas as pd

from fsp.config import MatchConfig
from fsp.match.matcher import match_posts


def test_match_draft_anchor_and_hungarian() -> None:
    cfg = MatchConfig(
        window_before_days=7,
        window_after_hours=4,
        min_score=0.35,
        draft_caption_threshold=80,
    )

    meta = pd.DataFrame(
        [
            {
                "post_id": "m1",
                "published_at": pd.Timestamp("2026-07-10 19:30:00"),
                "media_type": "carousel",
                "caption": "Очень длинная уникальная подпись для якоря",
                "caption_clean": "Очень длинная уникальная подпись для якоря",
            },
            {
                "post_id": "m2",
                "published_at": pd.Timestamp("2026-07-12 20:00:00"),
                "media_type": "carousel",
                "caption": "короткая",
                "caption_clean": "короткая",
            },
            {
                "post_id": "m3",
                "published_at": pd.Timestamp("2026-02-10 19:00:00"),
                "media_type": "image",
                "caption": "мысли о тишине вечером",
                "caption_clean": "мысли о тишине вечером",
            },
            {
                "post_id": "m4",
                "published_at": pd.Timestamp("2025-03-01 18:00:00"),
                "media_type": "reel",
                "caption": "старый рилс",
                "caption_clean": "старый рилс",
            },
        ]
    )

    tg_units = pd.DataFrame(
        [
            {
                "unit_id": "narrative_0001",
                "kind": "narrative",
                "text_raw": "[HOOK]\nЯкорь текст слайда",
                "text_clean": "Якорь текст слайда",
                "hook": "Якорь текст слайда",
                "final": "",
                "author": "",
                "n_slides": 4,
                "msg_id": 100,
                "msg_ids": "[100]",
                "first_seen": pd.Timestamp("2026-07-10 18:00:00"),
                "last_seen": pd.Timestamp("2026-07-10 18:00:00"),
                "emphasis_count": 0,
            },
            {
                "unit_id": "narrative_0002",
                "kind": "narrative",
                "text_raw": "[HOOK]\nВторой пост про время",
                "text_clean": "Второй пост про время",
                "hook": "Второй пост про время",
                "final": "Финал",
                "author": "",
                "n_slides": 6,
                "msg_id": 101,
                "msg_ids": "[101]",
                "first_seen": pd.Timestamp("2026-07-12 18:00:00"),
                "last_seen": pd.Timestamp("2026-07-12 18:00:00"),
                "emphasis_count": 0,
            },
        ]
    )

    drafts = pd.DataFrame(
        [
            {
                "msg_id": 200,
                "date": pd.Timestamp("2026-07-10 19:00:00"),
                "part": 1,
                "music": "",
                "caption": "Очень длинная уникальная подпись для якоря #тег",
                "caption_clean": "Очень длинная уникальная подпись для якоря",
                "prev_user_msg_id": 100,
            }
        ]
    )

    canva_ocr = pd.DataFrame(
        [
            {
                "group_id": "DIR:test1",
                "source_kind": "dir",
                "source_path": "data/raw/canva/test1",
                "n_slides": 1,
                "mtime": pd.Timestamp("2026-02-10 17:00:00"),
                "ocr_text": "Мысли о тишине вечером и покое",
                "ocr_len": 30,
            }
        ]
    )

    ds, summary = match_posts(meta, tg_units, drafts, canva_ocr, cfg)
    by_id = ds.set_index("post_id")

    assert by_id.loc["m1", "match_method"] == "tg_draft_anchor"
    assert by_id.loc["m1", "matched_id"] == "narrative_0001"
    assert by_id.loc["m2", "match_method"] == "tg_hybrid"
    assert by_id.loc["m2", "matched_id"] == "narrative_0002"
    assert by_id.loc["m3", "match_method"] == "canva_ocr_hybrid"
    assert by_id.loc["m3", "text_source"] == "canva_ocr"
    assert by_id.loc["m4", "match_method"] == "caption_fallback"
    assert by_id.loc["m4", "text_source"] == "caption_only"
    assert summary["tg_era_matched_tg"] == 2
    assert summary["canva_era_matched_ocr"] == 1
