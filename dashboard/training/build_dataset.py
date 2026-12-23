"""Build the interface's dataset by running the live extractor over the NCERT stories.

Grade bands and the classifier are fitted on this file. Building it with the same
code that scores a teacher's text keeps both on one scale. Rebuild it, then retrain,
after any change to a feature:

    uv run python -m dashboard.training.build_dataset
    uv run python -m dashboard.training.train_grade_classifier
"""
from __future__ import annotations

import argparse

import pandas as pd
from joblib import Parallel, delayed

from dashboard.config import DATA_DIR, NCERT_XLSX
from dashboard.feature_extractor import all_features, get_extractor
from dashboard.feature_scoring import RADAR_FEATURES

# Column names expected by the readability-formula bands in web/app.py and json_export.py.
FORMULAS = {
    "fkre": "flesch_reading_ease", "fkgl": "flesch_kincaid_grade", "smog": "smog_index",
    "auto": "automated_readability_index", "cole": "coleman_liau_index",
    "fogi": "gunning_fog", "LinseaW_S": "linsear_write_formula",
}


def extract_rows(texts: list[str]) -> list[dict[str, float]]:
    import textstat
    extractor = get_extractor()
    columns = dict.fromkeys(["t_word", *all_features(), *(code for code, _, _ in RADAR_FEATURES)])
    rows = []
    for text in texts:
        values = extractor.extract(text)
        if extractor.warnings:
            raise RuntimeError(f"feature extraction failed: {extractor.warnings}")
        rows.append({c: values[c] for c in columns}
                    | {c: getattr(textstat, name)(text) for c, name in FORMULAS.items()})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=2, help="parallel processes, about 2 GB of memory each")
    args = parser.parse_args()
    stories = pd.read_excel(DATA_DIR / "corpora" / "ncert_features.xlsx").rename(columns=str.strip)
    stories = stories[["index", "grade", "content"]]
    texts = stories["content"].tolist()
    size = 8
    parts = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(extract_rows)(texts[i:i + size]) for i in range(0, len(texts), size))
    features = pd.DataFrame([row for part in parts for row in part])
    pd.concat([stories, features], axis=1).to_excel(NCERT_XLSX, index=False)
    print(f"Wrote {NCERT_XLSX}: {len(stories)} stories, {features.shape[1]} features")


if __name__ == "__main__":
    main()
