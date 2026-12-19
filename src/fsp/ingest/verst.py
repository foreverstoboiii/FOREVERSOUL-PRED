from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import pandas as pd

_NARR_RE = re.compile(r"^S(\d+)_N(\d+)_(\d+)_(INTRO|BODY|OUTRO)_NARR_(.+)\.png$", flags=re.IGNORECASE)
_BATCH_RE = re.compile(r"^S(\d+)_(\d+)_(.+)\.png$", flags=re.IGNORECASE)
_PREFIX_CLEAN_RE = re.compile(r"[\[\](){}_.]+")


def _clean_prefix(raw: str) -> str:
    return _PREFIX_CLEAN_RE.sub(" ", raw).strip()


def index_verst_sessions(verst_results_dir: str | Path) -> pd.DataFrame:
    """Scan top-level PNG renders in VERST results directory and aggregate by session_id."""
    results_dir = Path(verst_results_dir)
    if not results_dir.exists():
        return pd.DataFrame(
            columns=["session_id", "kind", "n_slides", "render_time", "text_prefix", "first_file"]
        )

    sessions: dict[int, list[dict[str, object]]] = {}
    for path in results_dir.glob("*.png"):
        if not path.is_file():
            continue
        name = path.name
        mn = _NARR_RE.match(name)
        mb = _BATCH_RE.match(name) if not mn else None
        if mn:
            sid = int(mn.group(1))
            slide_num = int(mn.group(3))
            prefix = _clean_prefix(mn.group(5))
            kind = "narrative"
        elif mb:
            sid = int(mb.group(1))
            slide_num = int(mb.group(2))
            prefix = _clean_prefix(mb.group(3))
            kind = "batch"
        else:
            continue

        mtime = datetime.fromtimestamp(path.stat().st_mtime)
        sessions.setdefault(sid, []).append(
            {
                "kind": kind,
                "slide_num": slide_num,
                "mtime": mtime,
                "text_prefix": prefix,
                "filename": name,
            }
        )

    rows: list[dict[str, object]] = []
    for sid, items in sorted(sessions.items()):
        items_sorted = sorted(items, key=lambda x: (int(x["slide_num"]), str(x["filename"])))
        first = items_sorted[0]
        rows.append(
            {
                "session_id": sid,
                "kind": str(first["kind"]),
                "n_slides": len(items_sorted),
                "render_time": pd.Timestamp(min(x["mtime"] for x in items_sorted)),
                "text_prefix": str(first["text_prefix"]),
                "first_file": str(first["filename"]),
            }
        )

    return pd.DataFrame(rows)


def save_verst_sessions(df: pd.DataFrame, interim_dir: str | Path) -> Path:
    out_dir = Path(interim_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "verst_sessions.parquet"
    df.to_parquet(out_path, index=False)
    return out_path
