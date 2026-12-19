from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
_NAT_SPLIT_RE = re.compile(r"(\d+)")


def _natural_key(s: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in _NAT_SPLIT_RE.split(s)]


def scan_canva_groups(
    canva_dir: str | Path,
    max_slides_per_group: int = 3,
) -> tuple[pd.DataFrame, list[str]]:
    """Scan Canva export directory into post candidate groups (dir / zip / root file)."""
    root = Path(canva_dir)
    if not root.exists():
        return pd.DataFrame(), []

    dir_files: dict[str, list[tuple[str, float]]] = {}
    root_files: list[tuple[Path, float]] = []
    zip_groups: list[dict[str, Any]] = []
    skipped_zips: list[str] = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in _IMAGE_EXTS:
            rel_parent = path.parent.relative_to(root)
            mtime = path.stat().st_mtime
            if str(rel_parent) == ".":
                root_files.append((path, mtime))
            else:
                dir_files.setdefault(str(rel_parent), []).append((str(path), mtime))
        elif ext == ".zip":
            try:
                with zipfile.ZipFile(path) as zf:
                    imgs = sorted(
                        [
                            n
                            for n in zf.namelist()
                            if not n.endswith("/") and Path(n).suffix.lower() in _IMAGE_EXTS
                        ],
                        key=_natural_key,
                    )
                    if imgs:
                        rel_zip = str(path.relative_to(root))
                        zip_groups.append(
                            {
                                "group_id": f"ZIP:{rel_zip}",
                                "source_kind": "zip",
                                "source_path": str(path),
                                "n_slides": len(imgs),
                                "mtime": pd.Timestamp(datetime.fromtimestamp(path.stat().st_mtime)),
                                "image_refs": json.dumps(imgs[:max_slides_per_group], ensure_ascii=False),
                            }
                        )
            except (zipfile.BadZipFile, OSError):
                skipped_zips.append(str(path.relative_to(root)))

    rows: list[dict[str, Any]] = []
    for rel_dir, items in sorted(dir_files.items()):
        items_sorted = sorted(items, key=lambda x: _natural_key(Path(x[0]).name))
        rows.append(
            {
                "group_id": f"DIR:{rel_dir}",
                "source_kind": "dir",
                "source_path": str(root / rel_dir),
                "n_slides": len(items_sorted),
                "mtime": pd.Timestamp(datetime.fromtimestamp(min(x[1] for x in items_sorted))),
                "image_refs": json.dumps(
                    [x[0] for x in items_sorted[:max_slides_per_group]],
                    ensure_ascii=False,
                ),
            }
        )

    for path, mtime in sorted(root_files, key=lambda x: _natural_key(x[0].name)):
        rows.append(
            {
                "group_id": f"FILE:{path.name}",
                "source_kind": "file",
                "source_path": str(path),
                "n_slides": 1,
                "mtime": pd.Timestamp(datetime.fromtimestamp(mtime)),
                "image_refs": json.dumps([str(path)], ensure_ascii=False),
            }
        )

    rows.extend(zip_groups)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("mtime", kind="mergesort").reset_index(drop=True)
    return df, skipped_zips


def _filter_relevant_groups(
    groups_df: pd.DataFrame,
    meta_dates: pd.Series | None = None,
) -> pd.DataFrame:
    if groups_df.empty:
        return groups_df
    in_era = (groups_df["mtime"] >= pd.Timestamp("2025-11-20")) & (
        groups_df["mtime"] <= pd.Timestamp("2026-04-20")
    )
    if meta_dates is None or meta_dates.empty:
        return groups_df.loc[in_era].reset_index(drop=True)

    meta_arr = meta_dates.sort_values().to_numpy(dtype="datetime64[ns]")
    g_arr = groups_df["mtime"].to_numpy(dtype="datetime64[ns]")
    seven_days = np.timedelta64(7, "D")
    near_post = np.zeros(len(groups_df), dtype=bool)
    for i, gt in enumerate(g_arr):
        if np.any(np.abs(meta_arr - gt) <= seven_days):
            near_post[i] = True
    return groups_df.loc[in_era | near_post].reset_index(drop=True)


def _load_image_array(source_kind: str, source_path: str, ref: str, max_width: int) -> np.ndarray | None:
    from PIL import Image

    try:
        if source_kind == "zip":
            with zipfile.ZipFile(source_path) as zf:
                data = zf.read(ref)
            img = Image.open(io.BytesIO(data)).convert("RGB")
        else:
            img = Image.open(ref).convert("RGB")
    except Exception:
        return None

    w, h = img.size
    if w > max_width and w > 0:
        new_h = max(1, int(round(h * (max_width / w))))
        img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
    return np.asarray(img)


def run_canva_ocr(
    canva_dir: str | Path,
    interim_dir: str | Path,
    meta_dates: pd.Series | None = None,
    max_slides_per_group: int = 3,
    max_width: int = 1024,
    force_ocr: bool = False,
) -> pd.DataFrame:
    """Scan Canva candidates, run cached EasyOCR (CPU, ru+en), and save canva_ocr.parquet."""
    out_dir = Path(interim_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "canva_ocr.parquet"

    if cache_path.exists() and not force_ocr:
        print(f"[canva_ocr] reusing cached OCR results from {cache_path}")
        return pd.read_parquet(cache_path)

    groups_df, skipped_zips = scan_canva_groups(canva_dir, max_slides_per_group=max_slides_per_group)
    if skipped_zips:
        print(f"[canva_ocr] skipped {len(skipped_zips)} corrupt zip(s): {skipped_zips}")

    candidates = _filter_relevant_groups(groups_df, meta_dates=meta_dates)
    print(f"[canva_ocr] scanned {len(groups_df)} groups -> {len(candidates)} relevant candidates for OCR")
    if candidates.empty:
        empty = pd.DataFrame(
            columns=["group_id", "source_kind", "source_path", "n_slides", "mtime", "ocr_text", "ocr_len"]
        )
        empty.to_parquet(cache_path, index=False)
        return empty

    import easyocr

    reader = easyocr.Reader(["ru", "en"], gpu=False, verbose=False)
    ocr_texts: list[str] = []

    for idx, row in enumerate(candidates.itertuples(), start=1):
        refs = json.loads(row.image_refs)
        slide_texts: list[str] = []
        for ref in refs:
            arr = _load_image_array(row.source_kind, row.source_path, ref, max_width=max_width)
            if arr is None:
                continue
            try:
                lines = reader.readtext(arr, detail=0, paragraph=True)
                joined = " ".join(str(x).strip() for x in lines if str(x).strip())
                if joined:
                    slide_texts.append(joined)
            except Exception:
                continue
        full_text = "\n".join(slide_texts).strip()
        ocr_texts.append(full_text)
        if idx % 10 == 0 or idx == len(candidates):
            print(f"[canva_ocr] processed {idx}/{len(candidates)} groups")

    out = candidates.drop(columns=["image_refs"]).copy()
    out["ocr_text"] = ocr_texts
    out["ocr_len"] = out["ocr_text"].str.len().astype(int)
    out.to_parquet(cache_path, index=False)
    print(f"[canva_ocr] saved {len(out)} rows -> {cache_path}")
    return out
