from __future__ import annotations

import numpy as np
import pandas as pd

from fsp.config import TargetConfig
from fsp.target import add_relative_target


def test_target_no_leakage_per_format_fallback_and_clip() -> None:
    cfg = TargetConfig(
        metric="reach",
        windows={"carousel": 3, "reel": 3},
        fallback_window=3,
        min_periods=2,
        clip=2.0,
        min_age_days=7,
    )
    rows = [
        ("1", "2026-01-01", "carousel", 100.0),
        ("2", "2026-01-02", "carousel", 100.0),
        ("3", "2026-01-03", "carousel", 10000.0),  # huge viral post; must NOT affect its own baseline
        ("4", "2026-01-04", "reel", 200.0),        # should use channel_fallback
        ("5", "2026-01-05", "carousel", 100.0),
    ]
    df = pd.DataFrame(rows, columns=["post_id", "published_at", "media_type", "reach"])
    df["published_at"] = pd.to_datetime(df["published_at"])

    out = add_relative_target(df, cfg)

    # First two posts have < min_periods past posts
    assert np.isnan(out.loc[0, "baseline"])
    assert np.isnan(out.loc[1, "baseline"])

    # Post 3 baseline uses only posts 1 & 2 (both 100), not post 3 itself (10000)
    assert out.loc[2, "baseline"] == 100.0
    assert out.loc[2, "baseline_source"] == "format"
    assert out.loc[2, "y_raw"] > 2.0
    assert out.loc[2, "y"] == 2.0  # clipped

    # Post 4 is first reel -> falls back to channel rolling median of posts 1, 2, 3 = median(100, 100, 10000) = 100
    assert out.loc[3, "baseline"] == 100.0
    assert out.loc[3, "baseline_source"] == "channel_fallback"
    assert np.isclose(out.loc[3, "y"], np.log(2.0))
