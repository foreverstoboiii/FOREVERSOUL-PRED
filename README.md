# Reach Studio — Instagram Post Reach Predictor

End-to-end ML pipeline, explainability layer (`SHAP` + `Permutation Importance`), OOD novelty detection, FastAPI web interface, and native Windows desktop shell for predicting relative Instagram post reach before publication.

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

### Web UI (FastAPI)

```bash
pip install -r requirements.txt
pip install -e .
python -m fsp serve --port 7860
```

Open `http://127.0.0.1:7860`.

### Windows Desktop App

Native single-instance shell powered by Edge WebView2 (`pywebview`) that owns an embedded `uvicorn` server on an ephemeral loopback port: starts together with a skeleton warm-up screen, focuses the existing window on repeat launch, and shuts down the server cleanly on close.

```bash
pip install -e ".[desktop]"
python -m fsp.desktop --install-shortcut
```

This generates `reach_studio.ico` and creates a silent `Reach Studio.lnk` shortcut on the Desktop launching `reach_studio.pyw` via `pythonw.exe`.

### CLI (including JSON output)

```bash
python -m fsp predict \
  --text "[HOOK]\nFirst slide text.\n[FINAL]\nClosing line." \
  --format carousel \
  --datetime "2026-12-22 21:00" \
  --json
```

### Training Pipeline & Tests

```bash
pip install -r requirements-dev.txt
pytest -q

python -m fsp ingest
python -m fsp target
python -m fsp match
python -m fsp train
```

### Docker

```bash
docker build -t reach-studio .
docker run --rm -p 7860:7860 reach-studio
```

For hosted deployment on Hugging Face Spaces, see [docs/DEPLOY_HF_SPACES.md](docs/DEPLOY_HF_SPACES.md).

---

## Privacy & Local Artifacts

Raw exports (`data/`), local configuration (`configs/config.yaml`), trained model binaries (`models/`), generated match audits (`reports/match_report.md`), desktop logs (`logs/`), and window geometry state (`.desktop_state.json`) are excluded via `.gitignore`.
