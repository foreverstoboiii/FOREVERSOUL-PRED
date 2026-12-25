# Reach Studio — Instagram Post Reach Predictor

A **personal end-to-end ML case study and internal workflow tool** built for a single Instagram channel (~454 mature posts, 2025–2026) to estimate relative post reach before publication, inspect feature attributions (`SHAP` + `Permutation Importance`), flag out-of-distribution drafts (`OOD`), and export editing briefs.

> **Scope note:** This repository is **not a plug-and-play universal predictor**. Raw channel exports (`data/`), local config (`configs/config.yaml`), and the trained model bundle (`models/model_bundle.joblib`) are intentionally excluded for privacy. The codebase is published as a complete, testable reference of the data pipeline, validation methodology, inference API, and desktop shell.

---

## Context & Engineering Decisions

- **Real, messy multi-source data:** instead of a static benchmark CSV, the dataset is assembled from four personal sources — Meta Insights CSV exports, a Telegram draft archive, Canva slide exports (OCR), and VERST session metadata — reconciled via a hybrid post-to-draft matcher.
- **Why the metric is modest by design:** on ~454 real posts subject to audience shifts and Instagram algorithm changes (concept drift), high CV scores usually indicate target leakage. The pipeline enforces a strict `shift(1)` relative log-target and chronological `TimeSeriesSplit(gap=5)` so offline validation reflects actual pre-publish behavior.
- **Why a regularized blend + OOD detector:** with small, noisy tabular + text data, a lightweight `LightGBM + Ridge` blend outperforms heavier models on CV Spearman (`+0.111`), and a k-NN cosine distance `NoveltyDetector` warns when a draft lies outside historical channel topics.

---

## Architecture

```text
├── configs/
│   └── config.example.yaml   # Pipeline configuration template
├── docs/
│   └── DEPLOY_HF_SPACES.md   # Docker deployment guide (Hugging Face Spaces)
├── reports/
│   ├── experiments.csv       # Full experiment metrics log
│   └── model_report.md       # Validation summary and SHAP breakdown
├── src/fsp/
│   ├── ingest/               # Meta CSV, Telegram JSON, Canva OCR, VERST parsers
│   ├── match/                # Hybrid post-to-draft matcher
│   ├── features/             # Tabular Hook/Body features & ONNX embeddings
│   ├── model/                # Training, CV, calibration, inference & SHAP brief
│   ├── web/                  # FastAPI server & native HTML/CSS/SVG studio UI
│   ├── desktop/              # Single-instance WebView2 shell, icon, splash, shortcut
│   ├── target.py             # Leakage-free rolling median relative log-target
│   ├── text_utils.py         # Text normalization and slide parsing
│   ├── config.py             # Typed YAML config loader
│   └── cli.py                # Command-line entrypoint (`python -m fsp ...`)
├── tests/                    # Unit and API integration tests (pytest)
├── Dockerfile                # Minimal inference container (port 7860)
├── reach_studio.pyw          # Windowless Windows desktop launcher
├── pyproject.toml            # Package metadata & optional `desktop` extras
├── requirements.txt          # Minimal inference dependencies
└── requirements-dev.txt      # Local development, ingestion, OCR & test dependencies
```

---

## ML Pipeline & Validation

- **Leakage-free evaluation:** chronological `TimeSeriesSplit(n_splits=5, gap=5)` on 363 mature posts (`2025-01-06 .. 2026-10-04`) plus a 20% future holdout set of 91 mature posts (`2026-10-10 .. 2026-12-10`).
- **Relative target:** `log(reach / rolling_median_N)` computed per media format strictly with `shift(1)` so no future post statistics leak into training.
- **Feature engineering:** separated **Hook / Body** structural signals, smooth time-of-day features (`time_slot_ord`, `is_prime_time`), unsupervised multilingual ONNX embeddings (`paraphrase-multilingual-MiniLM-L12-v2` via `fastembed`) reduced with `PCA(4)`, and k-NN cosine distance OOD detection (`NoveltyDetector`).
- **Model selection & calibration:** `v2.5_blend_lgb_ridge` (LightGBM + Ridge blend) selected by CV Spearman, paired with calibrated Top-33% hit probability (`y ≥ +0.28`, `Test Brier = 0.212`).

---

## Experiment Results

Selected milestones from [reports/model_report.md](reports/model_report.md) (full log in [reports/experiments.csv](reports/experiments.csv)):

| Experiment | Model | Emb | TG-CV Spearman | TG-CV MAE | Test Spearman | Test MAE | Test Top-33% |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `v2.0_naive` | `naive` | — | +0.000 | 0.719 | +0.000 | 0.645 | 43.3% |
| `v2.0_clean_base_lgb` | `lightgbm` | — | +0.047 | 0.767 | +0.096 | 0.681 | 43.3% |
| `v2.1_pruned_lgb` | `lightgbm` | — | +0.087 | 0.735 | +0.214 | 0.627 | 53.3% |
| `v2.3_unsup_emb_lgb` | `lightgbm` | ✓ | +0.086 | 0.743 | +0.160 | 0.638 | 43.3% |
| `v2.4_cv_pruned_lgb` | `lightgbm` | ✓ | +0.109 | 0.728 | +0.240 | 0.627 | 50.0% |
| **`v2.5_blend_lgb_ridge`** | `blend_lgb_ridge` | ✓ | **+0.111** | **0.715** | +0.168 | 0.659 | **53.3%** |

---

## Quick Start

### 1. Verification (runs out of the box)

All 24 unit and API tests run on synthetic fixtures with no private data or model bundle required:

```bash
pip install -r requirements-dev.txt
pip install -e .
pytest -q
```

### 2. Full Pipeline & UI (requires your own exports)

The web UI, desktop app, CLI predictions, and Docker image expect a locally trained `models/model_bundle.joblib`. To adapt the pipeline to your own channel, copy `configs/config.example.yaml` to `configs/config.yaml`, point it at your Meta + Telegram exports, and train:

```bash
python -m fsp ingest
python -m fsp target
python -m fsp match
python -m fsp train
```

#### Web UI (FastAPI)

```bash
pip install -r requirements.txt
pip install -e .
python -m fsp serve --port 7860
```

Open `http://127.0.0.1:7860`.

#### Windows Desktop App

Native single-instance shell powered by Edge WebView2 (`pywebview`) that owns an embedded `uvicorn` server on an ephemeral loopback port: starts together with a skeleton warm-up screen, focuses the existing window on repeat launch, and shuts down the server cleanly on close.

```bash
pip install -e ".[desktop]"
python -m fsp.desktop --install-shortcut
```

This generates `reach_studio.ico` and creates a silent `Reach Studio.lnk` shortcut on the Desktop launching `reach_studio.pyw` via `pythonw.exe`.

#### CLI (including JSON output)

```bash
python -m fsp predict \
  --text "[HOOK]\nFirst slide text.\n[FINAL]\nClosing line." \
  --format carousel \
  --datetime "2026-12-22 21:00" \
  --json
```

#### Docker

```bash
docker build -t reach-studio .
docker run --rm -p 7860:7860 reach-studio
```

For hosted deployment on Hugging Face Spaces, see [docs/DEPLOY_HF_SPACES.md](docs/DEPLOY_HF_SPACES.md).

---

## Privacy & Local Artifacts

Raw exports (`data/`), local configuration (`configs/config.yaml`), trained model binaries (`models/`), generated match audits (`reports/match_report.md`), desktop logs (`logs/`), and window geometry state (`.desktop_state.json`) are excluded via `.gitignore`.
