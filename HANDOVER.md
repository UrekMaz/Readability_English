# Handover

For whoever picks this up in January 2027. Written December 2026.

## Where the project stands

- **Research:** complete for the version submitted to ARR in August 2026. Reviews came back in September 2026 and the authors responded. The outcome isn't recorded here, so ask the authors.
- **Interface:** works end to end. Teachers and curriculum experts have commented on it, but no controlled study has been run.
- **Reproducibility:** the main results rerun on a laptop from this repository. What can't be rerun is listed below.

## Read this before you change anything

1. **The interface and the paper use different models.** This is the most common source of confusion.

   | | Paper | Interface |
   |---|---|---|
   | Model | Random Forest and ElasticNet, one per fold | One Random Forest trained on all 172 stories |
   | Features | Chosen per fold from about 500 candidates (55 to 131 for Random Forest) | A fixed set of 64 that can be computed live |
   | Data | `data/corpora/ncert_features.xlsx` | `data/dashboard/ncert_dashboard_features.xlsx`, computed from the same 172 stories |
   | Words | LFTK counts, which include punctuation marks | Punctuation left out |
   | Exact / within one grade | 0.48 / 0.91 | 0.48 / 0.93 in simple cross-validation |

   The interface can't use the paper's model as it is, because that model needs Coh-Metrix and TAALES values that can't be computed live. Don't quote one model's accuracy for the other.

2. **LingFeat's topic features don't measure topics.** This is a bug in the published library. It affects the "Topic breadth" axis and part of the paper's dimension D8. See [known issue 1](docs/known_issues.md).

3. **Some stories and word lists aren't cleared for public release.** See [THIRD_PARTY.md](THIRD_PARTY.md).

## What you can and can't rerun

| Works from a fresh clone | Needs something extra |
|---|---|
| The interface, its API and command line | Edit suggestions: a free Groq or Gemini key in `.env` |
| Random Forest, ElasticNet, Telangana, OneStopEnglish and per-dimension results | Transformer baselines B3 and B5 to B8: a CUDA GPU |
| Baselines B1, B2 and B4 | Gemma baseline B9: a GPU and access to the gated model |
| Feature selection from scratch, which takes hours | Coh-Metrix features: a licence from the University of Memphis and Windows |
| D1, D2, D3, LFTK and textstat features for new text | TAALES features: the free desktop app |
| Re-levelling case study plots | D8 and D9 notebooks: internet, and time to rebuild their caches |

`data/corpora/lingfeat_baseline.xlsx`, the original input to B4, B5 and B8, is still with a co-author. Drop it in when it arrives and the notebooks will use it. Until then they take the same 255 features from the NCERT dataset, which gives B4 a QWK of 0.863 instead of 0.862.

## Suggested first month

**Week 1: get it running.** Follow the README, run the tests, and level a story in the interface. Read the paper PDF alongside [docs/methodology.md](docs/methodology.md).

**Week 2: follow one feature all the way through.** Take `a_word_ps` (sentence length). Find it in [docs/feature_provenance.csv](docs/feature_provenance.csv), then in `dashboard/feature_extractor.py`, `dashboard/feature_scoring.py`, and on the radar chart. Then run notebook 01 and match its numbers to the paper.

**Week 3: fix something small.** Good first tasks:
- Rerun the Telangana results without the four overlapping texts ([issue 3](docs/known_issues.md)).
- Recompute the word counts in the paper's Table 1 ([issue 4](docs/known_issues.md)).

**Week 4: choose a direction** from [FUTURE_WORK.md](FUTURE_WORK.md) and agree it with the supervisors.

## Working rules

- **Protect the test folds.** Feature selection, scaling, tuning and thresholds must only see the training fold. The five folds are fixed by `random_state=42`; keep them so results stay comparable.
- **After changing a feature in the interface,** rebuild its dataset and retrain: `uv run python -m dashboard.training.build_dataset`, then `uv run python -m dashboard.training.train_grade_classifier`. If you skip this, scores go wrong without any error.
- **Check `warnings`.** When a feature fails, the extractor returns 0 and adds a warning. `dashboard.api.features()` returns those warnings, and the tests fail on any.
- **Don't upgrade packages casually.** Pinned versions in `pyproject.toml` affect feature values. After an upgrade, run `uv run pytest`.
- **Keep secrets in `.env`**, which Git ignores.
- **Don't add a feature without its source.** Record it in `docs/feature_provenance.csv`.

## People and earlier repositories

- GitHub: [UrekMaz](https://github.com/UrekMaz) (modelling, baselines, feature extraction) and [Yash-Bhake](https://github.com/Yash-Bhake) (interface, D1 to D3 features).
- `Yash-Bhake/teachers-dashboard` (private): full history of the interface. This repository holds a snapshot of its `condensed` branch and replaces it.
- `Yash-Bhake/NCERT-story-readability-adaptation` (private): a separate experiment in rewriting whole stories to a target grade with retrieval. It isn't part of the paper.
- This repository's own Git history up to November 2026 holds the older experiment archive and the reference PDFs that were removed.
