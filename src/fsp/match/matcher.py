from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment

from fsp.config import MatchConfig
from fsp.text_utils import clean_ocr_text, clean_whitespace, is_boilerplate_caption, split_hook_body

_INELIGIBLE_COST = 1e6
_TG_ERA_START = pd.Timestamp("2026-04-12")
_CANVA_ERA_START = pd.Timestamp("2025-11-20")


def _time_score(delta_h: float, window_after_hours: float = 4.0) -> float:
    if -window_after_hours <= delta_h < 0:
        return 0.7
    if 0 <= delta_h <= 6:
        return 1.0
    if delta_h > 6:
        return math.exp(-max(0.0, delta_h - 6.0) / 36.0)
    return 0.0


def _tg_format_score(media_type: str, tg_kind: str) -> float:
    if media_type == "carousel" and tg_kind in ("narrative", "batch"):
        return 1.0
    if media_type in ("image", "reel") and tg_kind in ("quote", "plain"):
        return 1.0
    return 0.5


def _canva_format_score(media_type: str, n_slides: int) -> float:
    if media_type == "carousel" and n_slides >= 2:
        return 1.0
    if media_type in ("image", "reel") and n_slides == 1:
        return 1.0
    return 0.5


def _unit_contains_msg(unit_row: pd.Series, msg_id: int) -> bool:
    if int(unit_row["msg_id"]) == msg_id:
        return True
    raw_ids = unit_row.get("msg_ids")
    if isinstance(raw_ids, str) and raw_ids.startswith("["):
        try:
            return msg_id in json.loads(raw_ids)
        except Exception:
            return False
    return False


def _choose_preferred_unit(candidates: pd.DataFrame, media_type: str) -> pd.Series:
    if len(candidates) == 1:
        return candidates.iloc[0]
    if media_type == "carousel":
        # Avoid short standalone plain title lines when a full batch or narrative exists.
        substantial = candidates[
            candidates["kind"].isin(["narrative", "batch"])
            | (candidates["text_clean"].fillna("").str.len() >= 60)
        ]
        if not substantial.empty:
            candidates = substantial
        order = {"narrative": 0, "batch": 1, "plain": 2, "quote": 3}
    else:
        order = {"quote": 0, "plain": 1, "narrative": 2, "batch": 3}
    ranked = candidates.copy()
    ranked["_prio"] = ranked["kind"].map(lambda k: order.get(str(k), 9))
    return ranked.sort_values("_prio", kind="mergesort").iloc[0]


def match_posts(
    meta_df: pd.DataFrame,
    tg_units_df: pd.DataFrame,
    tg_drafts_df: pd.DataFrame,
    canva_ocr_df: pd.DataFrame,
    cfg: MatchConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run 4-stage matching: draft anchors -> TG Hungarian -> Canva OCR Hungarian -> caption fallback."""
    out = meta_df.sort_values(["published_at", "post_id"], kind="mergesort").reset_index(drop=True).copy()
    n = len(out)

    out["post_text"] = out["caption_clean"].fillna("").astype(str)
    out["post_text_raw"] = out["caption"].fillna("").astype(str)
    out["text_source"] = "caption_only"
    out["match_method"] = "caption_fallback"
    out["match_score"] = np.nan
    out["match_delta_h"] = np.nan
    out["matched_id"] = ""
    out["tg_kind"] = "none"
    out["n_slides"] = 0
    out["has_hook"] = 0
    out["has_final"] = 0
    out["has_author_quote"] = 0
    out["hook_text"] = ""
    out["body_text"] = ""
    out["is_boilerplate"] = 0
    out["emphasis_count_raw"] = 0

    matched_meta_idx: set[int] = set()
    used_tg_idx: set[int] = set()

    tg_pool = pd.DataFrame()
    if not tg_units_df.empty:
        tg_pool = tg_units_df[tg_units_df["kind"] != "batch_title"].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Stage A: High-confidence INSTAGRAM DRAFT caption anchors
    # ------------------------------------------------------------------
    if not tg_drafts_df.empty and not tg_pool.empty:
        nonempty_drafts = tg_drafts_df[
            tg_drafts_df["caption_clean"].fillna("").str.len() >= 15
        ].copy()
        candidate_pairs: list[tuple[float, float, int, int]] = []  # (score, abs_dh, meta_idx, draft_pos)
        for d_pos, dr in nonempty_drafts.iterrows():
            d_cap = str(dr["caption_clean"])
            d_date = pd.Timestamp(dr["date"])
            for m_idx, mr in out.iterrows():
                m_cap = str(mr["caption_clean"])
                if len(m_cap) < 15:
                    continue
                delta_h = (pd.Timestamp(mr["published_at"]) - d_date).total_seconds() / 3600.0
                if not (-2.0 <= delta_h <= 72.0):
                    continue
                sc = fuzz.token_set_ratio(d_cap, m_cap)
                if sc >= cfg.draft_caption_threshold:
                    candidate_pairs.append((float(sc), abs(delta_h), int(m_idx), int(d_pos)))

        candidate_pairs.sort(key=lambda x: (-x[0], x[1]))
        used_drafts: set[int] = set()
        for sc, _, m_idx, d_pos in candidate_pairs:
            if m_idx in matched_meta_idx or d_pos in used_drafts:
                continue
            dr = nonempty_drafts.loc[d_pos]
            prev_id = dr.get("prev_user_msg_id")
            if pd.isna(prev_id):
                continue
            prev_id_int = int(prev_id)
            mask = tg_pool.apply(lambda r: _unit_contains_msg(r, prev_id_int), axis=1)
            unit_cands = tg_pool.loc[mask]
            if unit_cands.empty:
                continue
            chosen = _choose_preferred_unit(unit_cands, str(out.at[m_idx, "media_type"]))
            chosen_idx = int(chosen.name)
            delta_h = (
                pd.Timestamp(out.at[m_idx, "published_at"]) - pd.Timestamp(dr["date"])
            ).total_seconds() / 3600.0

            _assign_tg_row(out, m_idx, chosen, "tg_draft_anchor", sc / 100.0, delta_h)
            matched_meta_idx.add(m_idx)
            used_drafts.add(d_pos)
            used_tg_idx.add(chosen_idx)

    # ------------------------------------------------------------------
    # Stage B: TG era temporal + lexical + format Hungarian matching
    # ------------------------------------------------------------------
    if not tg_pool.empty:
        tg_meta_indices = [
            i for i in range(n)
            if i not in matched_meta_idx and pd.Timestamp(out.at[i, "published_at"]) >= _TG_ERA_START
        ]
        avail_tg_indices = [i for i in range(len(tg_pool)) if i not in used_tg_idx]

        if tg_meta_indices and avail_tg_indices:
            cost = np.full((len(tg_meta_indices), len(avail_tg_indices)), _INELIGIBLE_COST, dtype=np.float64)
            deltas = np.zeros_like(cost)
            scores = np.zeros_like(cost)
            max_before_h = cfg.window_before_days * 24.0

            for r_i, m_idx in enumerate(tg_meta_indices):
                m_ts = pd.Timestamp(out.at[m_idx, "published_at"])
                m_cap = str(out.at[m_idx, "caption_clean"])
                m_type = str(out.at[m_idx, "media_type"])

                for c_j, u_idx in enumerate(avail_tg_indices):
                    ur = tg_pool.iloc[u_idx]
                    dh_last = (m_ts - pd.Timestamp(ur["last_seen"])).total_seconds() / 3600.0
                    dh_first = (m_ts - pd.Timestamp(ur["first_seen"])).total_seconds() / 3600.0
                    # Choose the occurrence timestamp within the eligible window closest to 0.
                    valid_dhs = [
                        d for d in (dh_last, dh_first)
                        if -cfg.window_after_hours <= d <= max_before_h
                    ]
                    if not valid_dhs:
                        continue
                    delta_h = min(valid_dhs, key=abs)
                    t_sc = _time_score(delta_h, cfg.window_after_hours)
                    f_sc = _tg_format_score(m_type, str(ur["kind"]))
                    if len(m_cap) >= 10:
                        l_sc = fuzz.token_set_ratio(m_cap, str(ur["text_clean"])) / 100.0
                    else:
                        l_sc = 0.3
                    comb = 0.45 * t_sc + 0.35 * l_sc + 0.20 * f_sc
                    deltas[r_i, c_j] = delta_h
                    scores[r_i, c_j] = comb
                    if comb >= cfg.min_score:
                        cost[r_i, c_j] = -comb

            row_ind, col_ind = linear_sum_assignment(cost)
            for r_i, c_j in zip(row_ind.tolist(), col_ind.tolist()):
                if cost[r_i, c_j] >= _INELIGIBLE_COST * 0.5:
                    continue
                m_idx = tg_meta_indices[r_i]
                u_idx = avail_tg_indices[c_j]
                _assign_tg_row(
                    out,
                    m_idx,
                    tg_pool.iloc[u_idx],
                    "tg_hybrid",
                    float(scores[r_i, c_j]),
                    float(deltas[r_i, c_j]),
                )
                matched_meta_idx.add(m_idx)
                used_tg_idx.add(u_idx)

    # ------------------------------------------------------------------
    # Stage C: Canva OCR era Hungarian matching
    # ------------------------------------------------------------------
    if not canva_ocr_df.empty:
        canva_pool = canva_ocr_df[
            canva_ocr_df["ocr_text"].fillna("").str.len() >= 10
        ].reset_index(drop=True)
        canva_meta_indices = [
            i for i in range(n)
            if i not in matched_meta_idx
            and _CANVA_ERA_START <= pd.Timestamp(out.at[i, "published_at"]) < _TG_ERA_START
        ]

        if canva_meta_indices and not canva_pool.empty:
            cost = np.full((len(canva_meta_indices), len(canva_pool)), _INELIGIBLE_COST, dtype=np.float64)
            deltas = np.zeros_like(cost)
            scores = np.zeros_like(cost)
            max_before_h = cfg.window_before_days * 24.0

            for r_i, m_idx in enumerate(canva_meta_indices):
                m_ts = pd.Timestamp(out.at[m_idx, "published_at"])
                m_cap = str(out.at[m_idx, "caption_clean"])
                m_type = str(out.at[m_idx, "media_type"])

                for c_j in range(len(canva_pool)):
                    cr = canva_pool.iloc[c_j]
                    delta_h = (m_ts - pd.Timestamp(cr["mtime"])).total_seconds() / 3600.0
                    if not (-cfg.window_after_hours <= delta_h <= max_before_h):
                        continue
                    t_sc = _time_score(delta_h, cfg.window_after_hours)
                    f_sc = _canva_format_score(m_type, int(cr["n_slides"]))
                    ocr_txt = str(cr["ocr_text"])
                    if len(m_cap) >= 10:
                        l_sc = fuzz.token_set_ratio(m_cap, ocr_txt) / 100.0
                    else:
                        l_sc = 0.3
                    comb = 0.50 * t_sc + 0.30 * l_sc + 0.20 * f_sc
                    deltas[r_i, c_j] = delta_h
                    scores[r_i, c_j] = comb
                    if comb >= cfg.min_score:
                        cost[r_i, c_j] = -comb

            row_ind, col_ind = linear_sum_assignment(cost)
            for r_i, c_j in zip(row_ind.tolist(), col_ind.tolist()):
                if cost[r_i, c_j] >= _INELIGIBLE_COST * 0.5:
                    continue
                m_idx = canva_meta_indices[r_i]
                cr = canva_pool.iloc[c_j]
                ocr_txt = clean_ocr_text(str(cr["ocr_text"]))
                out.at[m_idx, "post_text"] = ocr_txt
                out.at[m_idx, "post_text_raw"] = ocr_txt
                out.at[m_idx, "text_source"] = "canva_ocr"
                out.at[m_idx, "match_method"] = "canva_ocr_hybrid"
                out.at[m_idx, "match_score"] = float(scores[r_i, c_j])
                out.at[m_idx, "match_delta_h"] = float(deltas[r_i, c_j])
                out.at[m_idx, "matched_id"] = str(cr["group_id"])
                out.at[m_idx, "n_slides"] = int(cr["n_slides"])
                matched_meta_idx.add(m_idx)

    # Populate clean hook_text, body_text, and boilerplate flag for every row.
    hooks: list[str] = []
    bodies: list[str] = []
    boilers: list[int] = []
    for _, row in out.iterrows():
        raw_for_split = str(row["post_text_raw"]) if row["text_source"] == "tg" else str(row["post_text"])
        h_txt, b_txt = split_hook_body(raw_for_split, explicit_hook=str(row["hook_text"]))
        hooks.append(h_txt)
        bodies.append(b_txt)
        is_bp = row["text_source"] == "caption_only" and is_boilerplate_caption(str(row["post_text"]))
        boilers.append(int(is_bp))
    out["hook_text"] = hooks
    out["body_text"] = bodies
    out["is_boilerplate"] = boilers

    summary = {
        "total_posts": int(n),
        "by_text_source": out["text_source"].value_counts().to_dict(),
        "by_match_method": out["match_method"].value_counts().to_dict(),
        "tg_era_total": int((out["published_at"] >= _TG_ERA_START).sum()),
        "tg_era_matched_tg": int(((out["published_at"] >= _TG_ERA_START) & (out["text_source"] == "tg")).sum()),
        "canva_era_total": int(
            ((out["published_at"] >= _CANVA_ERA_START) & (out["published_at"] < _TG_ERA_START)).sum()
        ),
        "canva_era_matched_ocr": int(
            ((out["published_at"] >= _CANVA_ERA_START) & (out["published_at"] < _TG_ERA_START) & (out["text_source"] == "canva_ocr")).sum()
        ),
    }
    return out, summary


def _assign_tg_row(
    out: pd.DataFrame,
    m_idx: int,
    ur: pd.Series,
    method: str,
    score: float,
    delta_h: float,
) -> None:
    out.at[m_idx, "post_text"] = clean_whitespace(str(ur["text_raw"]))
    out.at[m_idx, "post_text_raw"] = str(ur["text_raw"])
    out.at[m_idx, "text_source"] = "tg"
    out.at[m_idx, "match_method"] = method
    out.at[m_idx, "match_score"] = score
    out.at[m_idx, "match_delta_h"] = delta_h
    out.at[m_idx, "matched_id"] = str(ur["unit_id"])
    out.at[m_idx, "tg_kind"] = str(ur["kind"])
    out.at[m_idx, "n_slides"] = int(ur["n_slides"]) if pd.notna(ur["n_slides"]) else 0
    hook = str(ur["hook"]) if pd.notna(ur["hook"]) else ""
    final = str(ur["final"]) if pd.notna(ur["final"]) else ""
    author = str(ur["author"]) if pd.notna(ur["author"]) else ""
    out.at[m_idx, "hook_text"] = hook
    out.at[m_idx, "has_hook"] = int(bool(hook.strip()))
    out.at[m_idx, "has_final"] = int(bool(final.strip()))
    out.at[m_idx, "has_author_quote"] = int(bool(author.strip()))
    out.at[m_idx, "emphasis_count_raw"] = int(ur["emphasis_count"]) if pd.notna(ur["emphasis_count"]) else 0


def write_match_report(dataset_df: pd.DataFrame, summary: dict[str, Any], reports_dir: str | Path) -> Path:
    rdir = Path(reports_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    report_path = rdir / "match_report.md"

    lines = [
        "# Отчёт о сматчивании постов",
        "",
        f"Всего постов: **{summary['total_posts']}**",
        "",
        "## Распределение по источнику текста",
        "",
        "| Источник | Кол-во | Доля |",
        "| --- | ---: | ---: |",
    ]
    total = max(1, summary["total_posts"])
    for k, v in summary["by_text_source"].items():
        lines.append(f"| `{k}` | {v} | {v / total:.1%} |")

    lines.extend([
        "",
        "## Распределение по методу матчинга",
        "",
        "| Метод | Кол-во |",
        "| --- | ---: |",
    ])
    for k, v in summary["by_match_method"].items():
        lines.append(f"| `{k}` | {v} |")

    lines.extend([
        "",
        "## Покрытие по эпохам",
        "",
        f"- **Эпоха движка/TG (`>= 2026-04-12`):** {summary['tg_era_matched_tg']} / {summary['tg_era_total']} сматчено с TG",
        f"- **Эпоха Canva (`2025-11-20 .. 2026-04-11`):** {summary['canva_era_matched_ocr']} / {summary['canva_era_total']} сматчено с Canva OCR",
        "",
        "## Квантили score и временного лага (`delta_h`, часы)",
        "",
    ])

    for method in ("tg_draft_anchor", "tg_hybrid", "canva_ocr_hybrid"):
        sub = dataset_df[dataset_df["match_method"] == method]
        if sub.empty:
            continue
        sq = sub["match_score"].quantile([0.1, 0.5, 0.9]).round(3).to_dict()
        dq = sub["match_delta_h"].quantile([0.1, 0.5, 0.9]).round(2).to_dict()
        lines.append(f"- **`{method}`** (n={len(sub)}): score q10/q50/q90 = `{sq}`, delta_h q10/q50/q90 = `{dq}`")

    lines.extend(["", "## Примеры сматченных пар (по 5 на метод)", ""])
    for method in ("tg_draft_anchor", "tg_hybrid", "canva_ocr_hybrid"):
        sub = dataset_df[dataset_df["match_method"] == method].head(5)
        if sub.empty:
            continue
        lines.append(f"### `{method}`")
        lines.append("")
        for _, r in sub.iterrows():
            cap = str(r["caption_clean"]).replace("\n", " ")[:90]
            txt = str(r["post_text"]).replace("\n", " ")[:120]
            lines.append(
                f"- `{r['published_at']}` | `{r['media_type']}` | score `{r['match_score']:.2f}` | "
                f"lag `{r['match_delta_h']:.1f}h` | ID `{r['matched_id']}`"
            )
            lines.append(f"  - Caption: {cap}")
            lines.append(f"  - Text: {txt}")
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
