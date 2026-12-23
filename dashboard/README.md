# Levelling interface

A teacher pastes a story and picks a target grade. The app shows a predicted grade, a radar chart of 11 aspects against the NCERT range for that grade, and the text with hard spots highlighted. It can suggest edits, and re-scores the story after each one.

## Use it

```
uv run python -m dashboard                                          # web app, http://127.0.0.1:5050
uv run python -m dashboard serve --port 8000                        # another port
uv run python -m dashboard features --file story.txt --grade 4      # scores as JSON
uv run python -m dashboard analyze --file story.txt --grade 4 --out story.json
uv run python -m dashboard render --file story.txt --out story.html # highlighted text
```

From Python:

```python
from dashboard.api import features, analyze, render
result = features("Tara walked to the river.", target_grade=3)
result["predicted_grade"], result["warnings"]
```

Over HTTP: see the [API reference](docs/api_reference.md), or http://127.0.0.1:5050/docs/ while the app is running.

**Edit suggestions** need a free key. Copy `.env.example` to `.env` in the repository root and fill in `GROQ_API_KEY` or `GEMINI_API_KEY`. **The full story is sent to that provider**, so don't use private or unpublished text. Without a key, nothing leaves your computer. How it works: [docs/llm_suggestions.md](docs/llm_suggestions.md).

## How a story is scored

1. `feature_extractor.py` computes features with LFTK, LingFeat and our own code.
2. `grade_classifier.py` predicts the grade with a Random Forest on 64 features. **This is not the paper's model**; see [HANDOVER.md](../HANDOVER.md).
3. `feature_scoring.py` turns 11 features into grade equivalents and compares them with the average, plus or minus one standard deviation, for NCERT stories of the target grade.
4. `dimensions/` highlights the text for D1, D2, D3, D4 and D7.

Indian words such as *panchayat* are recognised from a lexicon and are not marked as hard.

## Code map

| Path | What it does |
|---|---|
| `config.py` | Every path and model name |
| `api.py`, `__main__.py` | Python API and command line |
| `web/` | Flask app, page and scripts. `ui_config.py` holds the UI switches. |
| `dimensions/` | One module per annotated panel, each with `analyze` and `render` |
| `suggest/` | Picks sentences and builds prompts for edit suggestions |
| `json_export.py` | The full word-level JSON |
| `training/` | Rebuilds the dataset behind the grade bands and retrains the classifier |
| `models/` | Saved classifier |
| `vendor/lingfeat/` | LingFeat library, slightly modified |
| `case_study/` | One Grade 4 passage levelled to Grade 2 by an expert, with the interface, and by two chatbots |
| `examples/` | Sample stories and sample API output |

## Common changes

- **Add a radar axis:** add the feature to `RADAR_FEATURES` in `feature_scoring.py`. Then rebuild the dataset.
- **Change a feature:** edit it, then rebuild and retrain. The first command takes 10 to 20 minutes.
  ```
  uv run python -m dashboard.training.build_dataset
  uv run python -m dashboard.training.train_grade_classifier
  ```
- **Use another set of stories:** point `build_dataset.py` at a spreadsheet with `index`, `grade` and `content` columns, then run the same two commands.
- **Rerun the case study:** start the app, then `uv run python dashboard/case_study/releveling_study.py` for the scores and plots, and `make_case_study_docx.py` in the same folder for the document. Its findings text is written by hand, so check it against new numbers.

## If something goes wrong

| Problem | Try |
|---|---|
| The first page takes a minute | Models are loading. Watch for `[warmup] complete`. |
| An axis is 0, or `warnings` isn't empty | Rerun `uv run python -m dashboard download` |
| Port in use | `--port 8000` |
| Suggestions fail with "model not found" | The provider retired the model. Set a current one as `LLM_MODEL` in `.env`. |
| "GROQ_API_KEY not set" | Add a key to `.env`, or set `ENABLE_LLM_SUGGESTIONS=0` to hide the panel |
| Behind a proxy or offline | Run `download` once while online. Then set `HF_HUB_OFFLINE=1`. |
