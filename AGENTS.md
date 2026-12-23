# Guide for coding agents

Read [README.md](README.md) for setup and [HANDOVER.md](HANDOVER.md) for the pitfalls. This file is the quick map.

## Commands

```
uv sync                                             # install everything
uv run python -m dashboard download                 # fetch models, verify setup
uv run python -m dashboard                          # web app on 127.0.0.1:5050
uv run python -m dashboard features --text "..."    # JSON on stdout; also: analyze, render
uv run pytest tests/test_paper_numbers.py           # seconds, no models
uv run pytest tests/test_features.py                # under a minute
uv run pytest tests/test_dashboard.py               # about a minute, needs the models
```

## Where to make a change

| Task | File |
|---|---|
| Any path or model name used by the interface | `dashboard/config.py` |
| UI switches and age-of-acquisition thresholds | `dashboard/web/ui_config.py` |
| How a live feature is computed | `dashboard/feature_extractor.py`, `features/` |
| Radar axes, grade bands, default axes per grade | `dashboard/feature_scoring.py` |
| Annotated text panels | `dashboard/dimensions/` |
| Edit-suggestion prompts and sentence flagging | `dashboard/suggest/` |
| HTTP routes | `dashboard/web/app.py` |
| Interface dataset and classifier (rebuild both after any feature change) | `dashboard/training/build_dataset.py`, `train_grade_classifier.py` |
| Paper models and results | `notebooks/01_final_methodology.ipynb` |
| Origin of any feature code | `docs/feature_provenance.csv` |

## Dependencies between folders

`dashboard` imports `features` and reads `data/`. `features` reads `data/wordlists` and imports nothing else from the repository. Notebooks read `data/` and `results/checkpoints`, and write only to `notebooks/output/` (ignored by Git). Nothing imports from `docs/archive/`.

## Rules

- The interface's model and the paper's model are different. See HANDOVER.md.
- Don't edit `dashboard/vendor/` without recording the change in THIRD_PARTY.md.
- Don't edit files in `results/` by hand. They record the paper's runs.
- Don't change the fold seed (42) or fit anything on test folds.
- Don't upgrade pinned packages without running the full test suite.
- Dataset spreadsheets are wide (about 700 columns). Read only the columns you need.
- `ncert_features.xlsx` has a trailing space in the header `"grade "`. Strip column names after loading.
