from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fsp.ingest.meta import extract_shortcode, load_meta, parse_export_date

HEADER = (
    '"ID публикации","ID аккаунта","Имя пользователя аккаунта","Название аккаунта",'
    'Описание,"Длительность (с.)","Время публикации","Постоянная ссылка",'
    '"Тип публикации","Комментарий к данным",Дата,Просмотры,Охват,'
    '"Отметки ""Нравится""",Репосты,Подписки,Комментарии,Сохранения\n'
)


def _row(
    post_id: str,
    ts: str,
    permalink: str,
    media_type: str,
    reach: str,
    caption: str = "Привет мир #tag1 #tag2",
) -> str:
    return (
        f'{post_id},1,"demo_account","Demo Account","{caption}",0,'
        f'"{ts}","{permalink}","{media_type}","","За всё время",100,{reach},10,2,1,0,3\n'
    )


def test_parse_export_date_and_shortcode() -> None:
    assert parse_export_date("Jan-01-2026_Dec-18-2026_123.csv") == pd.Timestamp("2026-12-18")
    assert extract_shortcode("https://www.instagram.com/p/AbC123/") == "AbC123"
    assert extract_shortcode("https://www.instagram.com/reel/XyZ987/") == "XyZ987"
    assert extract_shortcode("https://www.instagram.com/other/") is None


def test_load_meta_mapping_dates_dedup(tmp_path: Path) -> None:
    f1 = tmp_path / "Jan-01-2025_Dec-31-2025_111.csv"
    f1.write_text(
        HEADER
        + _row("10", "01/05/2025 10:30", "https://www.instagram.com/p/AAA/", "Кольцевая галерея Instagram", "500")
        + _row("20", "02/01/2025 12:00", "https://www.instagram.com/reel/BBB/", "Reels в Instagram", "1000"),
        encoding="utf-8-sig",
    )
    f2 = tmp_path / "Jan-01-2026_Dec-18-2026_222.csv"
    f2.write_text(
        HEADER
        # duplicate post_id 20 with updated reach in later export
        + _row("20", "02/01/2025 12:00", "https://www.instagram.com/reel/BBB/", "Reels в Instagram", "1200")
        + _row("30", "12/15/2026 09:00", "https://www.instagram.com/p/CCC/", "Изображение в Instagram", "300"),
        encoding="utf-8-sig",
    )

    df = load_meta(tmp_path, min_age_days=7)
    assert len(df) == 3
    assert list(df["post_id"]) == ["10", "20", "30"]
    assert list(df["media_type"]) == ["carousel", "reel", "image"]
    assert list(df["shortcode"]) == ["AAA", "BBB", "CCC"]
    assert df.loc[df["post_id"] == "20", "reach"].iloc[0] == 1200.0
    assert df.loc[df["post_id"] == "10", "n_hashtags"].iloc[0] == 2
    assert df.loc[df["post_id"] == "10", "caption_clean"].iloc[0] == "Привет мир"
    assert bool(df.loc[df["post_id"] == "10", "is_mature"].iloc[0]) is True
    assert bool(df.loc[df["post_id"] == "30", "is_mature"].iloc[0]) is False


def test_load_meta_unknown_type_raises(tmp_path: Path) -> None:
    f = tmp_path / "Jan-01-2026_Dec-18-2026_222.csv"
    f.write_text(
        HEADER + _row("1", "01/01/2026 00:00", "https://www.instagram.com/p/A/", "Unknown Type", "10"),
        encoding="utf-8-sig",
    )
    with pytest.raises(ValueError, match="Unknown media_type"):
        load_meta(tmp_path)
