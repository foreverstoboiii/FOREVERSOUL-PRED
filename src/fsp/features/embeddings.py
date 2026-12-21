from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_EMBEDDER_CACHE: dict[str, Any] = {}


def _get_embedder(model_name: str = DEFAULT_MODEL_NAME) -> Any:
    if model_name not in _EMBEDDER_CACHE:
        from fastembed import TextEmbedding

        _EMBEDDER_CACHE[model_name] = TextEmbedding(model_name=model_name)
    return _EMBEDDER_CACHE[model_name]


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:24]


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (mat / norms).astype(np.float32)


def embed_texts(
    texts: list[str] | pd.Series,
    model_name: str = DEFAULT_MODEL_NAME,
    cache_path: str | Path | None = None,
    prefix: str = "passage: ",
) -> np.ndarray:
    """Embed texts with fastembed ONNX model, using an optional sha256 parquet cache."""
    raw_list = [f"{prefix}{str(t).strip()}" if str(t).strip() else f"{prefix}." for t in texts]
    hashes = [_text_hash(f"{model_name}::{t}") for t in raw_list]

    cache_map: dict[str, np.ndarray] = {}
    c_path = Path(cache_path) if cache_path is not None else None
    if c_path is not None and c_path.exists():
        cdf = pd.read_parquet(c_path)
        for h, vec in zip(cdf["hash"].tolist(), cdf["vector"].tolist()):
            cache_map[str(h)] = np.asarray(vec, dtype=np.float32)

    missing_hashes: list[str] = []
    missing_texts: list[str] = []
    seen_missing: set[str] = set()
    for h, txt in zip(hashes, raw_list):
        if h not in cache_map and h not in seen_missing:
            missing_hashes.append(h)
            missing_texts.append(txt)
            seen_missing.add(h)

    if missing_texts:
        model = _get_embedder(model_name)
        new_vecs = [np.asarray(v, dtype=np.float32) for v in model.embed(missing_texts)]
        for h, vec in zip(missing_hashes, new_vecs):
            cache_map[h] = vec

        if c_path is not None:
            c_path.parent.mkdir(parents=True, exist_ok=True)
            out_df = pd.DataFrame(
                {
                    "hash": list(cache_map.keys()),
                    "vector": [v.tolist() for v in cache_map.values()],
                }
            )
            out_df.to_parquet(c_path, index=False)

    mat = np.vstack([cache_map[h] for h in hashes])
    return _l2_normalize(mat)


class NoveltyDetector:
    """k-NN cosine distance OOD detector storing only anonymized L2-normalized vectors."""

    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.ref_matrix_: np.ndarray | None = None
        self.p85_: float = 0.25
        self.p95_: float = 0.35

    def fit(self, embeddings: np.ndarray) -> "NoveltyDetector":
        emb = _l2_normalize(np.asarray(embeddings, dtype=np.float32))
        self.ref_matrix_ = emb
        n = len(emb)
        if n <= 2:
            self.p85_ = 0.25
            self.p95_ = 0.35
            return self
        k_eff = min(self.k, n - 1)
        sim = emb @ emb.T
        np.fill_diagonal(sim, -2.0)
        topk = np.partition(sim, -k_eff, axis=1)[:, -k_eff:]
        dists = 1.0 - topk.mean(axis=1)
        self.p85_ = float(np.quantile(dists, 0.85))
        self.p95_ = float(np.quantile(dists, 0.95))
        return self

    def score_distances(self, embeddings: np.ndarray) -> np.ndarray:
        if self.ref_matrix_ is None or len(self.ref_matrix_) == 0:
            return np.zeros(len(embeddings), dtype=float)
        emb = _l2_normalize(np.asarray(embeddings, dtype=np.float32))
        sim = emb @ self.ref_matrix_.T
        k_eff = min(self.k, sim.shape[1])
        topk = np.partition(sim, -k_eff, axis=1)[:, -k_eff:]
        return (1.0 - topk.mean(axis=1)).astype(float)

    def classify(self, distance: float) -> dict[str, Any]:
        if distance >= self.p95_:
            return {
                "distance": round(float(distance), 4),
                "level": "high",
                "label_ru": "Высокая новизна",
                "warning": "Черновик сильно отличается от прошлых постов канала — прогноз ориентировочный и может ошибаться.",
            }
        if distance >= self.p85_:
            return {
                "distance": round(float(distance), 4),
                "level": "medium",
                "label_ru": "Средняя новизна",
                "warning": "Свежий угол подачи — таких постов было немного, оценивай прогноз с запасом.",
            }
        return {
            "distance": round(float(distance), 4),
            "level": "low",
            "label_ru": "Знакомый формат",
            "warning": None,
        }


class SemanticFeatureExtractor:
    """100% unsupervised dense semantic features fit strictly on the training fold.

    Uses NO target labels (zero target-encoding leakage). Stores ONLY PCA weights
    and anonymized L2-normalized k-NN matrix — zero raw post texts are persisted.
    """

    def __init__(self, n_pca: int = 4, k_novelty: int = 5, random_state: int = 42) -> None:
        self.n_pca = n_pca
        self.k_novelty = k_novelty
        self.random_state = random_state
        self.pca_: PCA | None = None
        self.novelty_: NoveltyDetector = NoveltyDetector(k=k_novelty)

    def fit_transform(
        self,
        hook_emb: np.ndarray,
        body_emb: np.ndarray,
        valid_mask: np.ndarray | None = None,
        index: pd.Index | None = None,
    ) -> pd.DataFrame:
        hook_emb = _l2_normalize(hook_emb)
        body_emb = _l2_normalize(body_emb)
        combo_all = _l2_normalize(np.concatenate([hook_emb, body_emb], axis=1))

        mask = np.ones(len(combo_all), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
        if mask.sum() < 12:
            mask = np.ones(len(combo_all), dtype=bool)
        combo_sub = combo_all[mask]

        k_pca = min(self.n_pca, max(1, combo_sub.shape[0] - 1), combo_sub.shape[1])
        self.pca_ = PCA(n_components=k_pca, random_state=self.random_state)
        self.pca_.fit(combo_sub)

        self.novelty_ = NoveltyDetector(k=self.k_novelty).fit(combo_sub)
        return self.transform(hook_emb, body_emb, index=index)

    def transform(
        self,
        hook_emb: np.ndarray,
        body_emb: np.ndarray,
        index: pd.Index | None = None,
    ) -> pd.DataFrame:
        hook_emb = _l2_normalize(hook_emb)
        body_emb = _l2_normalize(body_emb)
        combo = _l2_normalize(np.concatenate([hook_emb, body_emb], axis=1))

        data: dict[str, np.ndarray] = {
            "novelty_distance": self.novelty_.score_distances(combo),
        }

        if self.pca_ is not None:
            reduced = self.pca_.transform(combo)
            for i in range(self.n_pca):
                if i < reduced.shape[1]:
                    data[f"emb_pca_{i}"] = reduced[:, i].astype(float)
                else:
                    data[f"emb_pca_{i}"] = np.zeros(len(hook_emb), dtype=float)
        else:
            for i in range(self.n_pca):
                data[f"emb_pca_{i}"] = np.zeros(len(hook_emb), dtype=float)

        return pd.DataFrame(data, index=index)
