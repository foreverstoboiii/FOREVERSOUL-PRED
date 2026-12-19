from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
EXAMPLE_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.example.yaml"


@dataclass(frozen=True)
class PathsConfig:
    raw_meta_dir: Path
    raw_tg: Path
    interim_dir: Path
    processed_dir: Path
    verst_results_dir: Path = Path("data/raw/verst_results")
    canva_dir: Path = Path("data/raw/canva")
    models_dir: Path = Path("models")
    reports_dir: Path = Path("reports")


@dataclass(frozen=True)
class MetaConfig:
    source_tz: str = "America/Los_Angeles"
    local_tz: str = "Etc/GMT-5"


@dataclass(frozen=True)
class TgConfig:
    bot_name: str = "archive_bot"


@dataclass(frozen=True)
class DedupConfig:
    fuzzy_threshold: int = 92


@dataclass(frozen=True)
class MatchConfig:
    window_before_days: int = 7
    window_after_hours: int = 4
    min_score: float = 0.35
    draft_caption_threshold: int = 80


@dataclass(frozen=True)
class OcrConfig:
    max_slides_per_group: int = 3
    max_width: int = 1024


@dataclass(frozen=True)
class TargetConfig:
    metric: str
    windows: dict[str, int]
    fallback_window: int
    min_periods: int
    clip: float
    min_age_days: int


@dataclass(frozen=True)
class ModelConfig:
    cv_splits: int = 5
    cv_gap: int = 5
    test_fraction: float = 0.2
    svd_components: int = 8
    random_seed: int = 42


@dataclass(frozen=True)
class Config:
    root: Path
    paths: PathsConfig
    meta: MetaConfig
    tg: TgConfig
    dedup: DedupConfig
    match: MatchConfig
    ocr: OcrConfig
    target: TargetConfig
    model: ModelConfig = field(default_factory=ModelConfig)


def _resolve(root: Path, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p).resolve()


def load_config(config_path: str | Path | None = None, root: str | Path | None = None) -> Config:
    if config_path is not None:
        cfg_file = Path(config_path)
    elif DEFAULT_CONFIG_PATH.exists():
        cfg_file = DEFAULT_CONFIG_PATH
    else:
        cfg_file = EXAMPLE_CONFIG_PATH
    with cfg_file.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    project_root = Path(root).resolve() if root is not None else PROJECT_ROOT
    p = raw["paths"]
    t = raw["target"]
    m = raw.get("meta", {})
    mt = raw.get("match", {})
    oc = raw.get("ocr", {})
    md = raw.get("model", {})

    return Config(
        root=project_root,
        paths=PathsConfig(
            raw_meta_dir=_resolve(project_root, p["raw_meta_dir"]),
            raw_tg=_resolve(project_root, p["raw_tg"]),
            interim_dir=_resolve(project_root, p["interim_dir"]),
            processed_dir=_resolve(project_root, p.get("processed_dir", "data/processed")),
            verst_results_dir=_resolve(project_root, p.get("verst_results_dir", "data/raw/verst_results")),
            canva_dir=_resolve(project_root, p.get("canva_dir", "data/raw/canva")),
            models_dir=_resolve(project_root, p.get("models_dir", "models")),
            reports_dir=_resolve(project_root, p.get("reports_dir", "reports")),
        ),
        meta=MetaConfig(
            source_tz=str(m.get("source_tz", "America/Los_Angeles")),
            local_tz=str(m.get("local_tz", "Etc/GMT-5")),
        ),
        tg=TgConfig(bot_name=str(raw["tg"]["bot_name"])),
        dedup=DedupConfig(fuzzy_threshold=int(raw["dedup"]["fuzzy_threshold"])),
        match=MatchConfig(
            window_before_days=int(mt.get("window_before_days", 7)),
            window_after_hours=int(mt.get("window_after_hours", 4)),
            min_score=float(mt.get("min_score", 0.35)),
            draft_caption_threshold=int(mt.get("draft_caption_threshold", 80)),
        ),
        ocr=OcrConfig(
            max_slides_per_group=int(oc.get("max_slides_per_group", 3)),
            max_width=int(oc.get("max_width", 1024)),
        ),
        target=TargetConfig(
            metric=str(t["metric"]),
            windows={str(k): int(v) for k, v in t["windows"].items()},
            fallback_window=int(t["fallback_window"]),
            min_periods=int(t["min_periods"]),
            clip=float(t["clip"]),
            min_age_days=int(t["min_age_days"]),
        ),
        model=ModelConfig(
            cv_splits=int(md.get("cv_splits", 5)),
            cv_gap=int(md.get("cv_gap", 5)),
            test_fraction=float(md.get("test_fraction", 0.2)),
            svd_components=int(md.get("svd_components", 8)),
            random_seed=int(md.get("random_seed", 42)),
        ),
    )
