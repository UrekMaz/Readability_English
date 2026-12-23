# Feature code

Our own extractors. Other tools' features are run from `dashboard/feature_extractor.py`.

| File | Dimension | Use it |
|---|---|---|
| `d1_surface.py` | D1 | `compute_d1(text)`, 12 features |
| `d2_morphology.py` | D2 | `compute_all(text)`, 60 features, including TAMMI |
| `tammi_features.py` | D2 | `compute_tammi(text)`, 42 features |
| `d3_lexical.py` | D3 | `compute_d3(text)`, 12 features |
| `d8_topic_features.ipynb` | D8 | Topic models trained on Indian Wikipedia |
| `d9_semantics_pragmatics.ipynb` | D9 | Figurative language, tense, cultural entities |
| `d9_affective_readability.ipynb` | D3, D9 | Valence, arousal, Dale-Chall |

```python
from features.d1_surface import compute_d1
compute_d1("Tara walked to the river.")
```

Run Python from the repository root so that `features` can be imported. The first call loads reference data and takes a few seconds.

The three notebooks were written for Google Colab. Their first cells install packages, and their paths (`/content/...`) must point at your files. They build large caches from the internet, so plan for an hour or more. They were not rerun for this handover.
