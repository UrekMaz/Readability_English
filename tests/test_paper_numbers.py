"""Recompute the paper's headline numbers from the saved predictions and data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"


@pytest.mark.parametrize("model, acc, within1, qwk", [
    ("RF_Classifier", 0.48, 0.91, 0.90),
    ("ElasticNet_Regressor", 0.47, 0.95, 0.92),
])
def test_main_results(model, acc, within1, qwk):
    df = pd.read_csv(TABLES / f"errana_{model}_story_predictions.csv")
    y, p = df.true_grade, df.predicted_grade
    assert len(df) == 172
    assert (y == p).mean() == pytest.approx(acc, abs=0.01)
    assert ((y - p).abs() <= 1).mean() == pytest.approx(within1, abs=0.01)
    assert cohen_kappa_score(y, p, weights="quadratic") == pytest.approx(qwk, abs=0.01)


def test_telangana_transfer():
    df = pd.read_csv(TABLES / "telangana_cross_corpus_RF_mapping.csv").set_index("Method")
    naive, linear = df.iloc[0], df.loc["Linear regression"]
    assert [round(naive[c], 2) for c in ("Acc", "W1", "QWK")] == [0.42, 0.82, 0.81]
    assert [round(linear[c], 2) for c in ("Acc", "W1", "QWK")] == [0.56, 0.90, 0.89]


def test_corpus_sizes():
    ncert = pd.read_excel(ROOT / "data/corpora/ncert_features.xlsx")
    ncert.columns = ncert.columns.str.strip()
    assert ncert.grade.value_counts().sort_index().tolist() == [26, 19, 21, 27, 27, 26, 26]
    assert len(pd.read_excel(ROOT / "data/corpora/telangana_features.xlsx")) == 71


def test_saved_folds_cover_every_story_once():
    folds = [json.loads((ROOT / f"results/checkpoints/RF_Classifier/fold_features_RF_Classifier_fold{k}.json").read_text())
             for k in range(5)]
    assert sorted(np.concatenate([f["test_idx"] for f in folds])) == list(range(172))
