from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from fsp.text_utils import clean_whitespace, emphasis_count, is_junk, norm_key, strip_hashtags

_TAG_LINE_RE = re.compile(r"^\[(HOOK|FINAL|C|\d+)\]\s*(.*)$", flags=re.MULTILINE)
_LINK_SUBSTRINGS = ("pin.it", "pinterest", "@topsaverbot")
_DRAFT_PART_RE = re.compile(r"INSTAGRAM DRAFT\s*\(Part\s*(\d+)\)", flags=re.IGNORECASE)
_DRAFT_MUSIC_RE = re.compile(r"Music:\s*(.+)")
_DRAFT_CAPTION_RE = re.compile(
    r"Caption\s*\(tap to copy\):\s*\n(.*?)(?:\n\s*Review the images|\Z)",
    flags=re.DOTALL | re.IGNORECASE,
)


def flatten_text(msg: dict[str, Any]) -> str:
    """Flatten Telegram message ``text`` (str or list of str/entity dicts) into plain string."""
    raw = msg.get("text", "")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return ""


def _reject_reason(msg: dict[str, Any], text: str) -> str | None:
    if msg.get("forwarded_from"):
        return "forwarded"
    stripped = text.strip()
    if not stripped:
        return "empty"
    if stripped.startswith("/"):
        return "command"
    low = stripped.lower()
    if any(sub in low for sub in _LINK_SUBSTRINGS):
        return "link"
    return None


def _is_jsonl_message(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    json_like = sum(1 for ln in lines if ln.startswith("{"))
    return json_like > 0 and (json_like / len(lines)) >= 0.5


def _is_compilation_title(text: str) -> bool:
    s = clean_whitespace(text)
    if not s:
        return False
    if s.endswith("...") or s.endswith("…"):
        return True
    letters = [ch for ch in s if ch.isalpha()]
    return bool(letters) and all(ch.isupper() for ch in letters)


def parse_narrative(text: str) -> dict[str, Any] | None:
    """Parse ``[HOOK]`` / ``[1]`` / ``[C]`` / ``[FINAL]`` narrative format."""
    matches = list(_TAG_LINE_RE.finditer(text))
    if not matches:
        return None

    sections: list[tuple[str, str]] = []
    for idx, m in enumerate(matches):
        tag = m.group(1)
        inline = m.group(2).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        rest = text[start:end].strip()
        body = f"{inline}\n{rest}".strip() if inline and rest else (inline or rest)
        sections.append((tag, body))

    hook_parts: list[str] = []
    final_parts: list[str] = []
    slides: list[str] = []

    for tag, body in sections:
        if tag == "HOOK":
            if body:
                hook_parts.append(body)
        elif tag == "FINAL":
            if body:
                final_parts.append(body)
        else:
            if body:
                slides.append(body)

    return {
        "hook": "\n".join(hook_parts).strip(),
        "slides": slides,
        "final": "\n".join(final_parts).strip(),
        "n_slides": len(slides),
    }


def _parse_draft(msg: dict[str, Any], text: str) -> dict[str, Any]:
    part_match = _DRAFT_PART_RE.search(text)
    music_match = _DRAFT_MUSIC_RE.search(text)
    cap_match = _DRAFT_CAPTION_RE.search(text)
    caption = cap_match.group(1).strip() if cap_match else ""
    caption_clean, _ = strip_hashtags(caption)
    return {
        "msg_id": msg.get("id"),
        "date": pd.to_datetime(msg.get("date")),
        "part": int(part_match.group(1)) if part_match else None,
        "music": music_match.group(1).strip() if music_match else "",
        "caption": caption,
        "caption_clean": caption_clean,
    }


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[ri] = rj


def deduplicate_units(units_df: pd.DataFrame, fuzzy_threshold: int = 92) -> pd.DataFrame:
    """Group duplicate units within the same kind by exact norm_key and fuzzy ratio.

    Canonical row is the latest occurrence (by msg_date, msg_id) in each cluster.
    """
    if units_df.empty:
        return units_df.copy()

    df = units_df.sort_values(["msg_date", "msg_id"], kind="mergesort").reset_index(drop=True)
    df["_norm_key"] = df["text_raw"].map(norm_key)

    dedup_rows: list[dict[str, Any]] = []
    for kind, group in df.groupby("kind", sort=False):
        g = group.reset_index(drop=True)
        unique_keys = g["_norm_key"].unique().tolist()
        key_to_idx = {k: i for i, k in enumerate(unique_keys)}

        uf = _UnionFind(len(unique_keys))
        if len(unique_keys) > 1 and fuzzy_threshold <= 100:
            sim = process.cdist(
                unique_keys,
                unique_keys,
                scorer=fuzz.ratio,
                workers=-1,
                dtype=np.float32,
            )
            ii, jj = np.where(np.triu(sim >= fuzzy_threshold, k=1))
            for i, j in zip(ii.tolist(), jj.tolist()):
                uf.union(i, j)

        roots = [uf.find(key_to_idx[k]) for k in g["_norm_key"].tolist()]
        g["_cluster"] = roots

        for _, cluster in g.groupby("_cluster", sort=False):
            canonical = cluster.iloc[-1].to_dict()
            canonical["first_seen"] = cluster["msg_date"].min()
            canonical["last_seen"] = cluster["msg_date"].max()
            canonical["n_occurrences"] = int(len(cluster))
            msg_ids = [int(x) for x in cluster["msg_id"].tolist()]
            canonical["msg_ids"] = json.dumps(msg_ids)
            canonical.pop("_norm_key", None)
            canonical.pop("_cluster", None)
            dedup_rows.append(canonical)

    out = pd.DataFrame(dedup_rows)
    out = out.sort_values(["first_seen", "msg_id"], kind="mergesort").reset_index(drop=True)
    out["unit_id"] = [f"{row.kind}_{idx:04d}" for idx, row in enumerate(out.itertuples(), start=1)]
    for col in ("msg_id", "n_slides", "emphasis_count", "n_occurrences"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    for col in ("batch_msg_id", "batch_pos"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    col_order = [
        "unit_id",
        "kind",
        "text_raw",
        "text_clean",
        "hook",
        "slides",
        "final",
        "author",
        "n_slides",
        "msg_id",
        "msg_date",
        "edited",
        "batch_msg_id",
        "batch_pos",
        "batch_has_title",
        "emphasis_count",
        "first_seen",
        "last_seen",
        "n_occurrences",
        "msg_ids",
    ]
    return out[col_order]


def parse_telegram(
    raw_tg_path: str | Path,
    bot_name: str,
    fuzzy_threshold: int = 92,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Parse Telegram export JSON into (units_df, rejected_df, drafts_df, stats)."""
    with Path(raw_tg_path).open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    messages: list[dict[str, Any]] = payload.get("messages", [])
    units: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    drafts: list[dict[str, Any]] = []
    user_content_msgs: list[tuple[pd.Timestamp, int]] = []

    n_user_msgs = 0
    n_bot_msgs = 0
    n_user_content_msgs = 0

    for msg in messages:
        if msg.get("type") != "message":
            continue
        text = flatten_text(msg)
        msg_id = int(msg.get("id", -1))
        msg_date = pd.to_datetime(msg.get("date"))
        edited = "edited" in msg
        sender = msg.get("from")

        if sender == bot_name:
            n_bot_msgs += 1
            if text.lstrip().startswith("INSTAGRAM DRAFT"):
                drafts.append(_parse_draft(msg, text))
            continue

        n_user_msgs += 1
        reason = _reject_reason(msg, text)
        if reason is not None:
            rejected.append(
                {
                    "msg_id": msg_id,
                    "msg_date": msg_date,
                    "reason": reason,
                    "text_preview": text[:200],
                }
            )
            continue

        n_user_content_msgs += 1
        user_content_msgs.append((msg_date, msg_id))

        if _is_jsonl_message(text):
            batch_items: list[dict[str, Any]] = []
            batch_has_title = False
            pos = 0
            for raw_line in text.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                obj: dict[str, Any] | None = None
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    try:
                        obj = json.loads(line.rstrip(","))
                    except json.JSONDecodeError:
                        rejected.append(
                            {
                                "msg_id": msg_id,
                                "msg_date": msg_date,
                                "reason": "bad_jsonl_line",
                                "text_preview": line[:200],
                            }
                        )
                        continue

                if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
                    rejected.append(
                        {
                            "msg_id": msg_id,
                            "msg_date": msg_date,
                            "reason": "bad_jsonl_line",
                            "text_preview": line[:200],
                        }
                    )
                    continue

                item_text = obj["text"].strip()
                author = str(obj.get("author", "")).strip() if obj.get("author") else ""
                is_title = (not author) and _is_compilation_title(item_text)
                if is_title:
                    batch_has_title = True

                junk_reason = is_junk(item_text)
                if junk_reason is not None and not is_title:
                    rejected.append(
                        {
                            "msg_id": msg_id,
                            "msg_date": msg_date,
                            "reason": f"junk_{junk_reason}",
                            "text_preview": item_text[:200],
                        }
                    )
                    continue

                batch_items.append(
                    {
                        "kind": "batch_title" if is_title else "quote",
                        "text_raw": item_text,
                        "text_clean": clean_whitespace(item_text),
                        "hook": "",
                        "slides": "[]",
                        "final": "",
                        "author": author,
                        "n_slides": 0,
                        "msg_id": msg_id,
                        "msg_date": msg_date,
                        "edited": edited,
                        "batch_msg_id": msg_id,
                        "batch_pos": pos,
                        "batch_has_title": False,
                        "emphasis_count": emphasis_count(item_text),
                    }
                )
                pos += 1

            for item in batch_items:
                item["batch_has_title"] = batch_has_title
                units.append(item)

            if batch_items:
                concat_raw = "\n".join(x["text_raw"] for x in batch_items)
                units.append(
                    {
                        "kind": "batch",
                        "text_raw": concat_raw,
                        "text_clean": clean_whitespace(concat_raw),
                        "hook": "",
                        "slides": "[]",
                        "final": "",
                        "author": "",
                        "n_slides": len(batch_items),
                        "msg_id": msg_id,
                        "msg_date": msg_date,
                        "edited": edited,
                        "batch_msg_id": msg_id,
                        "batch_pos": -1,
                        "batch_has_title": batch_has_title,
                        "emphasis_count": emphasis_count(concat_raw),
                    }
                )
            continue

        nar = parse_narrative(text)
        if nar is not None:
            cleaned = clean_whitespace(text)
            junk_reason = is_junk(cleaned)
            if junk_reason is not None:
                rejected.append(
                    {
                        "msg_id": msg_id,
                        "msg_date": msg_date,
                        "reason": f"junk_{junk_reason}",
                        "text_preview": text[:200],
                    }
                )
                continue
            units.append(
                {
                    "kind": "narrative",
                    "text_raw": text.strip(),
                    "text_clean": cleaned,
                    "hook": nar["hook"],
                    "slides": json.dumps(nar["slides"], ensure_ascii=False),
                    "final": nar["final"],
                    "author": "",
                    "n_slides": int(nar["n_slides"]),
                    "msg_id": msg_id,
                    "msg_date": msg_date,
                    "edited": edited,
                    "batch_msg_id": pd.NA,
                    "batch_pos": pd.NA,
                    "batch_has_title": False,
                    "emphasis_count": emphasis_count(text),
                }
            )
            continue

        junk_reason = is_junk(text)
        if junk_reason is not None:
            rejected.append(
                {
                    "msg_id": msg_id,
                    "msg_date": msg_date,
                    "reason": f"junk_{junk_reason}",
                    "text_preview": text[:200],
                }
            )
            continue

        plain_clean = clean_whitespace(text)
        if len(plain_clean) < 25:
            rejected.append(
                {
                    "msg_id": msg_id,
                    "msg_date": msg_date,
                    "reason": "junk_plain_short",
                    "text_preview": text[:200],
                }
            )
            continue

        units.append(
            {
                "kind": "plain",
                "text_raw": text.strip(),
                "text_clean": plain_clean,
                "hook": "",
                "slides": "[]",
                "final": "",
                "author": "",
                "n_slides": 0,
                "msg_id": msg_id,
                "msg_date": msg_date,
                "edited": edited,
                "batch_msg_id": pd.NA,
                "batch_pos": pd.NA,
                "batch_has_title": False,
                "emphasis_count": emphasis_count(text),
            }
        )

    raw_units_df = pd.DataFrame(units)
    units_df = deduplicate_units(raw_units_df, fuzzy_threshold=fuzzy_threshold)
    rejected_df = pd.DataFrame(rejected)

    # Link each draft to the latest user content message before it within 24h.
    user_content_msgs.sort(key=lambda x: (x[0], x[1]))
    for d in drafts:
        d_date = d["date"]
        cutoff = d_date - pd.Timedelta(hours=24)
        prev_id: int | None = None
        for u_date, u_id in reversed(user_content_msgs):
            if u_date <= d_date:
                if u_date >= cutoff:
                    prev_id = u_id
                break
        d["prev_user_msg_id"] = prev_id

    drafts_df = pd.DataFrame(drafts)
    if not drafts_df.empty:
        drafts_df["prev_user_msg_id"] = pd.to_numeric(drafts_df["prev_user_msg_id"], errors="coerce").astype("Int64")

    stats = {
        "total_messages": len(messages),
        "bot_messages": n_bot_msgs,
        "user_messages": n_user_msgs,
        "user_content_messages": n_user_content_msgs,
        "raw_units": len(raw_units_df),
        "unique_units": len(units_df),
        "rejected": len(rejected_df),
        "drafts": len(drafts_df),
    }
    return units_df, rejected_df, drafts_df, stats


def save_telegram(
    units_df: pd.DataFrame,
    rejected_df: pd.DataFrame,
    drafts_df: pd.DataFrame,
    interim_dir: str | Path,
) -> tuple[Path, Path, Path]:
    out_dir = Path(interim_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_units = out_dir / "tg_units.parquet"
    p_rej = out_dir / "tg_rejected.parquet"
    p_drafts = out_dir / "tg_drafts.parquet"
    units_df.to_parquet(p_units, index=False)
    rejected_df.to_parquet(p_rej, index=False)
    drafts_df.to_parquet(p_drafts, index=False)
    return p_units, p_rej, p_drafts
