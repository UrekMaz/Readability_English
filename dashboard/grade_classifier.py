"""Local RandomForest grade classifier (replaces the remote API call).

Loads the artifact written by ``dashboard/training/train_grade_classifier.py`` and
exposes a single ``predict(features)`` entry point that mirrors the
remote ``/classify`` endpoint's response shape so the webapp doesn't
need any changes downstream.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


from .config import CLASSIFIER_PATH as ARTIFACT_PATH


class GradeClassifier:
    """Thread-safe wrapper around the persisted sklearn pipeline.

    Loading the artifact is cheap (~5 MB joblib); the first prediction
    initialises numpy / sklearn internals.  Subsequent calls are <1 ms.
    """

    def __init__(self, artifact_path: Path = ARTIFACT_PATH) -> None:
        import joblib
        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Grade classifier artifact not found at {artifact_path}. "
                f"Run `python -m dashboard.training.train_grade_classifier` first."
            )
        bundle = joblib.load(artifact_path)
        self.model         = bundle["model"]
        self.scaler        = bundle["scaler"]
        self.feature_order = list(bundle["feature_order"])
        self.classes       = list(bundle["classes"])
        self.cv_accuracy   = float(bundle.get("cv_accuracy",   0.0))
        self.cv_near1      = float(bundle.get("cv_near1",      0.0))
        self.cv_mae        = float(bundle.get("cv_mae",        0.0))
        self.trained_at    = bundle.get("trained_at", "")
        self.n_train       = int(bundle.get("n_train", 0))
        # Pre-cache importances + scaler means for fast top-feature attribution.
        self._importances = self.model.feature_importances_
        self._means       = self.scaler.mean_
        self._scales      = self.scaler.scale_

    # ── inference ───────────────────────────────────────────────────────────

    def _vectorise(self, features: dict[str, float]) -> np.ndarray:
        """Project the input feature dict onto the model's feature order;
        missing entries fall back to the scaler's training mean (i.e.
        z = 0)."""
        row = np.empty(len(self.feature_order), dtype=float)
        for i, name in enumerate(self.feature_order):
            v = features.get(name)
            if v is None or not np.isfinite(v):
                row[i] = self._means[i]
            else:
                row[i] = float(v)
        return row.reshape(1, -1)

    def predict(self, features: dict[str, float]) -> dict:
        """Return ``{grade, confidence, grade_probs, top_features}``.

        Shape mirrors the previous remote API exactly so the webapp /
        frontend don't need any changes.

        ``top_features`` lists the 8 features with the largest
        ``|z-score| × global_importance`` for this particular input — a
        cheap per-prediction explainer that aligns with what a teacher
        sees on the radar (large per-feature deviations from NCERT).
        """
        Xrow = self._vectorise(features)
        Xs   = self.scaler.transform(Xrow)
        probs = self.model.predict_proba(Xs)[0]
        grade_idx = int(np.argmax(probs))
        grade     = int(self.classes[grade_idx])
        confidence = float(probs[grade_idx])
        grade_probs = {str(int(g)): float(p)
                       for g, p in zip(self.classes, probs)}

        # Per-prediction attribution: |z| × importance, descending.
        z = (Xrow[0] - self._means) / np.where(self._scales > 0, self._scales, 1.0)
        contrib = np.abs(z) * self._importances
        top_idx = np.argsort(-contrib)[:8]
        top_features = []
        for idx in top_idx:
            top_features.append({
                "feature":      self.feature_order[idx],
                "contribution": float(contrib[idx]),
                "z":            float(z[idx]),
                "raw_value":    float(Xrow[0, idx]),
                "importance":   float(self._importances[idx]),
            })

        return {
            "grade":         grade,
            "confidence":    confidence,
            "grade_probs":   grade_probs,
            "top_features":  top_features,
            "source":        "local-rf",
            "cv_accuracy":   self.cv_accuracy,
            "cv_near1":      self.cv_near1,
        }


# ── singleton ────────────────────────────────────────────────────────────────


_SINGLETON: Optional[GradeClassifier] = None


def get_classifier() -> GradeClassifier:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = GradeClassifier()
    return _SINGLETON
