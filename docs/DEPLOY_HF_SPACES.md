# Deploying Reach Studio to Hugging Face Spaces (Docker)

Minimal inference-only deployment exposing the FastAPI web UI on port `7860`.

## 1. Create a Space

1. Open [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose a Space name (for example, `reach-studio`).
3. Select **SDK: Docker** with the **Blank** template.
4. Keep hardware on **CPU basic · Free** and click **Create Space**.

## 2. Upload Required Files

In the Space repository (**Files → Add file → Upload files**), add only the inference artifacts:

- `Dockerfile`
- `requirements.txt`
- `src/`
- `configs/config.example.yaml` (do **not** upload `configs/config.yaml`)
- `models/model_bundle.joblib` (model bundle without raw post text or exports)

Commit the changes to `main`.

## 3. Build & Access

Wait for the Space status to transition from `Building` to `Running` (typically 2–3 minutes). The application will be available at:

```text
https://<username>-reach-studio.hf.space
```

On mobile browsers, use **Share → Add to Home Screen** to open Reach Studio as a standalone web app.

## Excluded for Privacy

Do not upload the following local files:

- `data/` (raw CSV exports and Telegram `result.json`)
- `configs/config.yaml` (local filesystem paths)
- `reports/match_report.md` (matched post text samples)
