from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from fsp.config import PROJECT_ROOT
from fsp.features.embeddings import DEFAULT_MODEL_NAME, _get_embedder
from fsp.model.predict import predict_draft

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_DEFAULT_BUNDLE_PATH = PROJECT_ROOT / "models" / "model_bundle.joblib"

app = FastAPI(title="Reach Studio", version="2.5.0")

_BUNDLE_CACHE: dict[str, Any] | None = None


def _get_bundle() -> dict[str, Any]:
    global _BUNDLE_CACHE
    if _BUNDLE_CACHE is None:
        if not _DEFAULT_BUNDLE_PATH.exists():
            raise FileNotFoundError(f"Model bundle not found at {_DEFAULT_BUNDLE_PATH}")
        _BUNDLE_CACHE = joblib.load(_DEFAULT_BUNDLE_PATH)
    return _BUNDLE_CACHE


def warmup_embedder(bundle: dict[str, Any] | None = None) -> str:
    """Preload the ONNX embedding model and run a tiny pass so first prediction is instant."""
    b = bundle if bundle is not None else _get_bundle()
    emb_model_name = str(b.get("emb_model_name", DEFAULT_MODEL_NAME))
    embedder = _get_embedder(emb_model_name)
    next(iter(embedder.embed(["passage: ok"])))
    return emb_model_name


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=12000)
    media_type: Literal["carousel", "reel", "image"] = "carousel"
    publish_dt: str = "2026-12-22 21:00"
    caption: str = ""
    duration_s: float = Field(0.0, ge=0.0, le=600.0)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    html_path = _STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="Frontend assets missing")
    return FileResponse(html_path, media_type="text/html; charset=utf-8")


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        b = _get_bundle()
        return {
            "status": "ok",
            "version": b.get("version", "2.5"),
            "exp_id": b.get("exp_id", "unknown"),
            "model": b.get("model_name", "unknown"),
        }
    except FileNotFoundError as exc:
        return {"status": "missing_bundle", "detail": str(exc)}


@app.get("/api/analytics")
def api_analytics() -> dict[str, Any]:
    try:
        b = _get_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    analytics = b.get("analytics")
    if not analytics:
        raise HTTPException(status_code=404, detail="Analytics snapshot not available in bundle")
    return {**analytics, "selected_exp_id": b.get("exp_id")}


@app.post("/api/predict")
def api_predict(req: PredictRequest) -> dict[str, Any]:
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="Текст черновика пуст.")
    try:
        b = _get_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        return predict_draft(
            text=req.text,
            media_type=req.media_type,
            publish_dt=req.publish_dt,
            caption=req.caption,
            duration_s=req.duration_s,
            bundle=b,
            top_k=5,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Ошибка оценки: {exc}") from exc
