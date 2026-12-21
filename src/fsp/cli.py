from __future__ import annotations

import argparse
import json

import pandas as pd

from fsp.config import load_config
from fsp.ingest.canva import run_canva_ocr
from fsp.ingest.meta import load_meta, save_meta
from fsp.ingest.telegram import parse_telegram, save_telegram
from fsp.ingest.verst import index_verst_sessions, save_verst_sessions
from fsp.match.matcher import match_posts, write_match_report
from fsp.model.predict import predict_draft
from fsp.model.train import train_and_evaluate
from fsp.target import add_relative_target


def cmd_ingest(config_path: str | None) -> int:
    cfg = load_config(config_path)

    meta_df = load_meta(
        cfg.paths.raw_meta_dir,
        min_age_days=cfg.target.min_age_days,
        source_tz=cfg.meta.source_tz,
        local_tz=cfg.meta.local_tz,
    )
    meta_path = save_meta(meta_df, cfg.paths.interim_dir)
    print(f"[meta] saved {len(meta_df)} rows -> {meta_path}")
    print(f"       unique post_id: {meta_df['post_id'].nunique()}")
    print(f"       media_type: {meta_df['media_type'].value_counts().to_dict()}")
    print(f"       range ({cfg.meta.local_tz}): {meta_df['published_at'].min()} .. {meta_df['published_at'].max()}")
    print(
        f"       reach NaN: {int(meta_df['reach'].isna().sum())}, "
        f"immature (<{cfg.target.min_age_days}d): {int((~meta_df['is_mature']).sum())}"
    )

    units_df, rejected_df, drafts_df, stats = parse_telegram(
        cfg.paths.raw_tg,
        bot_name=cfg.tg.bot_name,
        fuzzy_threshold=cfg.dedup.fuzzy_threshold,
    )
    p_units, p_rej, p_drafts = save_telegram(units_df, rejected_df, drafts_df, cfg.paths.interim_dir)
    print(f"[tg]   saved units={len(units_df)} ({p_units.name}), rejected={len(rejected_df)} ({p_rej.name}), drafts={len(drafts_df)} ({p_drafts.name})")
    print(f"       stats: {stats}")
    if not units_df.empty:
        print(f"       units by kind: {units_df['kind'].value_counts().to_dict()}")

    verst_df = index_verst_sessions(cfg.paths.verst_results_dir)
    p_verst = save_verst_sessions(verst_df, cfg.paths.interim_dir)
    print(f"[verst] saved {len(verst_df)} sessions -> {p_verst}")
    return 0


def cmd_target(config_path: str | None) -> int:
    cfg = load_config(config_path)
    meta_path = cfg.paths.interim_dir / "meta_posts.parquet"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found. Run `python -m fsp ingest` first.")

    df = pd.read_parquet(meta_path)
    out = add_relative_target(df, cfg.target)
    out_path = cfg.paths.interim_dir / "meta_with_target.parquet"
    out.to_parquet(out_path, index=False)

    non_nan = int(out["y"].notna().sum())
    immature = int((~out["is_mature"]).sum())
    print(f"[target] saved {len(out)} rows -> {out_path}")
    print(f"         non-NaN y: {non_nan} / {len(out)}, NaN y: {len(out) - non_nan}, immature: {immature}")
    print(f"         baseline_source: {out['baseline_source'].value_counts().to_dict()}")
    for mtype, grp in out.groupby("media_type"):
        ys = grp["y"].dropna()
        print(
            f"         {mtype}: n={len(ys)}, median={ys.median():.3f}, "
            f"mean={ys.mean():.3f}, std={ys.std():.3f}, min={ys.min():.3f}, max={ys.max():.3f}"
        )
    return 0


def cmd_match(config_path: str | None, force_ocr: bool = False) -> int:
    cfg = load_config(config_path)
    meta_path = cfg.paths.interim_dir / "meta_with_target.parquet"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found. Run `python -m fsp target` first.")

    meta_df = pd.read_parquet(meta_path)
    tg_units_df = pd.read_parquet(cfg.paths.interim_dir / "tg_units.parquet")
    tg_drafts_df = pd.read_parquet(cfg.paths.interim_dir / "tg_drafts.parquet")

    canva_ocr_df = run_canva_ocr(
        cfg.paths.canva_dir,
        cfg.paths.interim_dir,
        meta_dates=meta_df["published_at"],
        max_slides_per_group=cfg.ocr.max_slides_per_group,
        max_width=cfg.ocr.max_width,
        force_ocr=force_ocr,
    )

    dataset_df, summary = match_posts(meta_df, tg_units_df, tg_drafts_df, canva_ocr_df, cfg.match)
    cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    pq_path = cfg.paths.processed_dir / "dataset.parquet"
    csv_path = cfg.paths.processed_dir / "dataset.csv"
    dataset_df.to_parquet(pq_path, index=False)
    dataset_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    report_path = write_match_report(dataset_df, summary, cfg.paths.reports_dir)
    print(f"[match] saved dataset -> {pq_path} and {csv_path}")
    print(f"        summary: {summary}")
    print(f"        report -> {report_path}")
    return 0


def cmd_train(config_path: str | None) -> int:
    cfg = load_config(config_path)
    ds_path = cfg.paths.processed_dir / "dataset.parquet"
    if not ds_path.exists():
        raise FileNotFoundError(f"{ds_path} not found. Run `python -m fsp match` first.")

    dataset_df = pd.read_parquet(ds_path)
    res = train_and_evaluate(dataset_df, cfg)
    print(f"[train] best: {res['best_exp']} ({res['best_model']}), Test Brier={res['brier_test']:.3f}")
    print(f"        bundle -> {res['bundle_path']}")
    print(f"        report -> {res['report_path']}")
    print(f"        experiments -> {res['experiments_csv']}")
    return 0


def cmd_predict(
    config_path: str | None,
    text: str,
    media_type: str,
    publish_dt: str,
    caption: str,
    duration_s: float,
    as_json: bool = False,
) -> int:
    cfg = load_config(config_path)
    bundle_path = cfg.paths.models_dir / "model_bundle.joblib"
    text = text.replace("\\n", "\n")
    caption = caption.replace("\\n", "\n")

    res = predict_draft(
        text=text,
        media_type=media_type,
        publish_dt=publish_dt,
        caption=caption,
        duration_s=duration_s,
        bundle_path=bundle_path,
    )
    if as_json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    nov = res["novelty"]
    print(f"Вердикт: {res['verdict']} ({res['pct_vs_median']:+.0f}% к обычному охвату формата)")
    print(f"Прогноз к норме: ×{res['multiplier']:.2f} (коридор 70%: ×{res['mult_low']:.2f} – ×{res['mult_high']:.2f})")
    print(f"Шанс попасть в топ-33%: {res['hit_prob_top33']:.0f}% | Ожидаемый охват: ~{res['est_reach']}")
    print(f"Новизна (OOD): {nov['label_ru']} (dist={nov['distance']:.3f})")
    if nov.get("warning"):
        print(f"  ! {nov['warning']}")
    print("\nЧто тянет вверх:")
    for f in res["top_positive"]:
        print(f"  {f['pct_impact']:+.1f}%  {f['label']}")
    print("\nЧто тянет вниз:")
    for f in res["top_negative"]:
        print(f"  {f['pct_impact']:+.1f}%  {f['label']}")
    if res["tips"]:
        print("\nЧто попробовать улучшить:")
        for tip in res["tips"]:
            print(f"  - {tip}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fsp", description="Instagram post reach prediction CLI")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Ingest Meta CSVs, Telegram JSON, and VERST sessions")
    sub.add_parser("target", help="Compute relative rolling-median target")

    p_match = sub.add_parser("match", help="Run Canva OCR and hybrid matching")
    p_match.add_argument("--force-ocr", action="store_true", help="Re-run EasyOCR ignoring cache")

    sub.add_parser("train", help="Train models with chronological CV and holdout evaluation")

    p_pred = sub.add_parser("predict", help="Predict reach multiplier and SHAP explanations for a draft")
    p_pred.add_argument("--text", required=True, help="Draft slide text")
    p_pred.add_argument("--format", dest="media_type", choices=["carousel", "reel", "image"], default="carousel")
    p_pred.add_argument("--datetime", dest="publish_dt", default="2026-12-20 19:00", help="Publish datetime (UTC+5)")
    p_pred.add_argument("--caption", default="", help="Optional caption")
    p_pred.add_argument("--duration", dest="duration_s", type=float, default=0.0, help="Reel duration in seconds")
    p_pred.add_argument("--json", dest="as_json", action="store_true", help="Output JSON for LLM/scripts")

    p_serve = sub.add_parser("serve", help="Run Reach Studio FastAPI web UI locally")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7860)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ingest":
        return cmd_ingest(args.config)
    if args.command == "target":
        return cmd_target(args.config)
    if args.command == "match":
        return cmd_match(args.config, force_ocr=args.force_ocr)
    if args.command == "train":
        return cmd_train(args.config)
    if args.command == "predict":
        return cmd_predict(
            args.config,
            text=args.text,
            media_type=args.media_type,
            publish_dt=args.publish_dt,
            caption=args.caption,
            duration_s=args.duration_s,
            as_json=args.as_json,
        )
    if args.command == "serve":
        import uvicorn

        uvicorn.run("fsp.web.server:app", host=args.host, port=args.port, reload=False)
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2
