from __future__ import annotations

import numpy as np
import pandas as pd

from fsp.config import TargetConfig


def add_relative_target(df: pd.DataFrame, cfg: TargetConfig) -> pd.DataFrame:
    """Add strictly past-only rolling-median relative log target.

    For each post ``i``, the baseline is the median of the previous ``N`` posts
    of the same ``media_type`` (via ``shift(1)``). When that is NaN, falls back
    to the channel-wide rolling median over the previous ``fallback_window`` posts.
    """
    metric = cfg.metric
    if metric not in df.columns:
        raise ValueError(f"Metric column '{metric}' not found in dataframe")

    out = df.sort_values(["published_at", "post_id"], kind="mergesort").reset_index(drop=True).copy()

    # Channel-wide strictly past-only baseline.
    fallback_baseline = (
        out[metric]
        .shift(1)
        .rolling(window=cfg.fallback_window, min_periods=cfg.min_periods)
        .median()
    )

    fmt_baseline = pd.Series(np.nan, index=out.index, dtype=float)
    for mtype, group in out.groupby("media_type", sort=False):
        window = cfg.windows.get(str(mtype), cfg.fallback_window)
        vals = (
            group[metric]
            .shift(1)
            .rolling(window=window, min_periods=cfg.min_periods)
            .median()
        )
        fmt_baseline.loc[group.index] = vals

    baseline = fmt_baseline.copy()
    source = pd.Series("missing", index=out.index, dtype=object)

    has_fmt = fmt_baseline.notna()
    source.loc[has_fmt] = "format"

    use_fallback = (~has_fmt) & fallback_baseline.notna()
    baseline.loc[use_fallback] = fallback_baseline.loc[use_fallback]
    source.loc[use_fallback] = "channel_fallback"

    out["baseline"] = baseline
    out["baseline_source"] = source

    valid = out[metric].notna() & (out[metric] > 0) & out["baseline"].notna() & (out["baseline"] > 0)
    y_raw = pd.Series(np.nan, index=out.index, dtype=float)
    y_raw.loc[valid] = np.log(out.loc[valid, metric] / out.loc[valid, "baseline"])

    out["y_raw"] = y_raw
    out["y"] = y_raw.clip(lower=-cfg.clip, upper=cfg.clip)
    return out
