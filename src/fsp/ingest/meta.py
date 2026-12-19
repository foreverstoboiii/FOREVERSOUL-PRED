from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from fsp.text_utils import strip_hashtags

COLUMN_MAP: dict[str, str] = {
    "ID публикации": "post_id",
    "ID аккаунта": "account_id",
    "Имя пользователя аккаунта": "username",
    "Название аккаунта": "account_name",
    "Описание": "caption",
    "Длительность (с.)": "duration_s",
    "Время публикации": "published_at",
    "Постоянная ссылка": "permalink",
    "Тип публикации": "media_type",
    "Комментарий к данным": "data_comment",
    "Дата": "date_label",
    "Просмотры": "views",
    "Охват": "reach",
    'Отметки "Нравится"': "likes",
    "Репосты": "shares",
    "Подписки": "follows",
    "Комментарии": "comments",
    "Сохранения": "saves",
}

DROP_COLUMNS = [
    "account_id",
    "username",
    "account_name",
    "data_comment",
    "date_label",
]

MEDIA_TYPE_MAP: dict[str, str] = {
    "Кольцевая галерея Instagram": "carousel",
    "Reels в Instagram": "reel",
    "Изображение в Instagram": "image",
}

METRIC_COLUMNS = [
    "duration_s",
    "views",
    "reach",
    "likes",
    "shares",
    "follows",
    "comments",
    "saves",
]

_SHORTCODE_RE = re.compile(r"/(?:p|reel)/([^/]+)/")
_EXPORT_DATE_RE = re.compile(r"_([A-Za-z]{3}-\d{2}-\d{4})_")


def parse_export_date(filename: str) -> pd.Timestamp:
    """Parse export end date from Meta CSV filename, e.g. ``..._Dec-18-2026_...``."""
    match = _EXPORT_DATE_RE.search(filename)
    if not match:
        raise ValueError(f"Cannot parse export end date from filename: {filename}")
    return pd.to_datetime(match.group(1), format="%b-%d-%Y")


def extract_shortcode(permalink: str | float | None) -> str | None:
    if not isinstance(permalink, str):
        return None
    match = _SHORTCODE_RE.search(permalink)
    return match.group(1) if match else None


def convert_meta_tz(
    series: pd.Series,
    source_tz: str = "America/Los_Angeles",
    local_tz: str = "Etc/GMT-5",
) -> pd.Series:
    """Convert naive Meta export timestamps from source_tz to naive local_tz."""
    try:
        localized = series.dt.tz_localize(source_tz, ambiguous="infer", nonexistent="shift_forward")
    except Exception:
        localized = series.dt.tz_localize(source_tz, ambiguous=False, nonexistent="shift_forward")
    return localized.dt.tz_convert(local_tz).dt.tz_localize(None)


def load_meta(
    raw_meta_dir: str | Path,
    min_age_days: int = 7,
    source_tz: str = "America/Los_Angeles",
    local_tz: str = "Etc/GMT-5",
) -> pd.DataFrame:
    """Load, normalize, deduplicate, and sort all Meta Business Suite CSV exports."""
    meta_dir = Path(raw_meta_dir)
    csv_files = sorted(meta_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {meta_dir}")

    frames: list[pd.DataFrame] = []
    for path in csv_files:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype={"ID публикации": str})
        missing = [c for c in COLUMN_MAP if c not in df.columns]
        if missing:
            raise ValueError(f"Missing expected columns in {path.name}: {missing}")
        df = df.rename(columns=COLUMN_MAP)
        df["export_date"] = parse_export_date(path.name)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined["post_id"] = combined["post_id"].astype(str).str.strip()

    # Keep the row from the latest export if a post appears in multiple files.
    combined = combined.sort_values("export_date", kind="mergesort")
    combined = combined.drop_duplicates(subset=["post_id"], keep="last").reset_index(drop=True)

    # Map media types strictly.
    unknown_types = sorted(set(combined["media_type"].dropna().unique()) - set(MEDIA_TYPE_MAP))
    if unknown_types:
        raise ValueError(f"Unknown media_type values: {unknown_types}")
    if combined["media_type"].isna().any():
        raise ValueError("Found missing media_type values")
    combined["media_type"] = combined["media_type"].map(MEDIA_TYPE_MAP)

    combined["published_at_raw"] = pd.to_datetime(combined["published_at"], format="%m/%d/%Y %H:%M")
    combined["published_at"] = convert_meta_tz(
        combined["published_at_raw"],
        source_tz=source_tz,
        local_tz=local_tz,
    )
    combined["shortcode"] = combined["permalink"].map(extract_shortcode)

    for col in METRIC_COLUMNS:
        combined[col] = pd.to_numeric(combined[col], errors="coerce").astype(float)

    combined["caption"] = combined["caption"].fillna("").astype(str)
    cleaned_caps = combined["caption"].map(strip_hashtags)
    combined["caption_clean"] = cleaned_caps.map(lambda x: x[0])
    combined["n_hashtags"] = cleaned_caps.map(lambda x: x[1]).astype(int)

    combined["age_days"] = (combined["export_date"] - combined["published_at"]).dt.days
    combined["is_mature"] = combined["age_days"] >= min_age_days

    existing_drops = [c for c in DROP_COLUMNS if c in combined.columns]
    combined = combined.drop(columns=existing_drops)

    combined = combined.sort_values(["published_at", "post_id"], kind="mergesort").reset_index(drop=True)
    return combined


def save_meta(df: pd.DataFrame, interim_dir: str | Path) -> Path:
    out_dir = Path(interim_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "meta_posts.parquet"
    df.to_parquet(out_path, index=False)
    return out_path
