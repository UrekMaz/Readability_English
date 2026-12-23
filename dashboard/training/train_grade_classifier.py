"""Train a local grade classifier on the NCERT extended xlsx.

Uses the same 64-feature taxonomy as the radar pipeline
(``dashboard.feature_extractor.FEATURE_TAXONOMY``), so feature extraction
is identical between training and inference and the radar bands /
predicted grade are computed from a consistent feature set.

Pipeline:
    1. Load ``data/dashboard/ncert_dashboard_features.xlsx``
    2. Build X (n_stories x 64), y = grade
    3. ``StandardScaler → RandomForestClassifier``
    4. 5-fold stratified CV — report accuracy + ±1-grade accuracy + MAE
    5. Re-fit on the full set
    6. Save ``dashboard/models/grade_classifier.joblib`` (model + scaler + feature
       order + per-feature mean/sd for fast lookup at inference time)

Run (after ``dashboard.training.build_dataset`` if the features changed):
    uv run python -m dashboard.training.train_grade_classifier
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dashboard.config import CLASSIFIER_PATH as ARTIFACT_PATH, NCERT_XLSX as XLSX_PATH
from dashboard.feature_extractor import FEATURE_TAXONOMY


def _all_features() -> list[str]:
    # num_morphemes_per_cw is extracted but was never part of the classifier.
    return [f for feats in FEATURE_TAXONOMY.values() for f in feats
            if f != "num_morphemes_per_cw"]


def main() -> None:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import (accuracy_score, classification_report,
                                  confusion_matrix, mean_absolute_error)
    import joblib

    print(f"[train] reading {XLSX_PATH}")
    df = pd.read_excel(XLSX_PATH)
    feats = _all_features()
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise RuntimeError(f"NCERT xlsx is missing {len(missing)} features: "
                           f"{missing[:5]}...")

    X = df[feats].astype(float)
    # Replace ±inf / NaN with column medians so a stray bad row doesn't
    # poison the model.
    for col in X.columns:
        col_vals = X[col].replace([np.inf, -np.inf], np.nan)
        median = float(col_vals.median())
        X[col] = col_vals.fillna(median).to_numpy(dtype=float)
    y = df["grade"].astype(int).to_numpy()

    print(f"[train] n_stories={len(df)}  n_features={X.shape[1]}  "
          f"grade range={sorted(set(y))}")

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.to_numpy(dtype=float))

    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=1,
        min_samples_split=3,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )

    # ── 5-fold stratified cross-validation ──────────────────────────────────
    print("\n[train] 5-fold stratified cross-validation")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(clf, Xs, y, cv=cv, n_jobs=-1)
    acc = accuracy_score(y, y_pred)
    near1 = float(np.mean(np.abs(y_pred - y) <= 1))
    mae = mean_absolute_error(y, y_pred)
    print(f"  accuracy:       {acc:.3f}")
    print(f"  ±1-grade acc:   {near1:.3f}")
    print(f"  MAE (grades):   {mae:.2f}")
    print("\n  classification report:")
    print(classification_report(y, y_pred, digits=3))
    print("  confusion matrix (rows=true, cols=predicted):")
    cm = confusion_matrix(y, y_pred, labels=sorted(set(y)))
    print("       " + "  ".join(f"g{g:>1d}" for g in sorted(set(y))))
    for i, g in enumerate(sorted(set(y))):
        print(f"  g{g}   " + "  ".join(f"{n:>2d}" for n in cm[i]))

    # ── Final fit on the full dataset ───────────────────────────────────────
    clf.fit(Xs, y)

    importances = sorted(
        zip(feats, clf.feature_importances_),
        key=lambda x: -x[1],
    )
    print("\n[train] top 15 features by importance:")
    for name, imp in importances[:15]:
        print(f"  {name:50s} {imp:.4f}")

    # ── Persist ─────────────────────────────────────────────────────────────
    bundle = {
        "model":           clf,
        "scaler":          scaler,
        "feature_order":   feats,
        "classes":         clf.classes_.tolist(),
        "cv_accuracy":     float(acc),
        "cv_near1":        float(near1),
        "cv_mae":          float(mae),
        "n_train":         int(len(df)),
        "trained_at":      pd.Timestamp.utcnow().isoformat() + "Z",
    }
    joblib.dump(bundle, ARTIFACT_PATH)
    print(f"\n[train] wrote {ARTIFACT_PATH} "
          f"({ARTIFACT_PATH.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
