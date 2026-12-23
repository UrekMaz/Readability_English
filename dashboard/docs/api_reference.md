# API and JSON reference

Start the server with `uv run python -m dashboard`. The same data is available without a server through `dashboard/api.py`.

## API Reference

All endpoints are CORS-enabled (`Access-Control-Allow-Origin: *`).  
Interactive docs at `http://127.0.0.1:5050/docs/`.

---

### `POST /api/v1/features`

**Fastest endpoint (~1 s).** Returns radar scores, predicted grade, and readability formulae. Use this when you only need the numeric scores.

```bash
curl -s -X POST http://127.0.0.1:5050/api/v1/features \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Once upon a time, a clever rabbit outsmarted a hungry lion.",
    "target_grade": 4
  }' | python3 -m json.tool
```

**Request body:**

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | ✓ | Story text to analyse |
| `target_grade` | int (2–8) | ✓ | Grade the teacher is aiming for |

**Response fields:**

| Field | Description |
|---|---|
| `predicted_grade` | Classifier output: int 2–8 |
| `target_grade` | Echo of input |
| `word_count` | Token count |
| `features` | 11-feature radar dict: `{code: {label, heading, raw_value, z, grade_continuous, ncert_band}}` |
| `readability` | Flesch, Flesch-Kincaid, Fog, Linsear, Dale-Chall, SMOG, ARI |
| `classifier` | `{grade, confidence, grade_probs, top_features}` |
| `grade_default_features` | `{2:[...], 3:[...], ..., 8:[...]}` — default radar axes per grade |

---

### `POST /api/v1/panels`

Returns rendered HTML annotation panels for selected dimensions. Powers the right-hand annotated view in the dashboard. Request only the dimensions you need.

```bash
curl -s -X POST http://127.0.0.1:5050/api/v1/panels \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Once upon a time, a clever rabbit outsmarted a hungry lion.",
    "target_grade": 4,
    "dimensions": ["D1", "D3", "D4"]
  }' | python3 -m json.tool
```

**Dimension IDs:**

| ID | Name | What it shows |
|---|---|---|
| `D1` | Surface | Syllable count, phoneme difficulty, polysyllabic words highlighted |
| `D2` | Morphology | Morpheme decomposition, prefix/root/suffix breakdown |
| `D3` | Lexical | CEFR level, Oxford band, concreteness, Indic words flagged |
| `D4` | Syntactic | Parse-tree depth, clause nesting, long-sentence outliers |
| `D7` | Coherence | Sentence-to-sentence similarity (SBERT), connective usage |
| `D10` | Readability formulae | Flesch, Flesch-Kincaid, Fog, etc. |

---

### `POST /api/v1/analyze`

**Full nested JSON.** Story → sentences → words, with every numeric value documented by the top-level `schema` block.

```bash
curl -s -X POST http://127.0.0.1:5050/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Once upon a time, a clever rabbit outsmarted a hungry lion near the river.",
    "target_grade": 5
  }' | python3 -m json.tool
```

---

## JSON Response Guide

`/api/v1/analyze` returns this structure:

```
{
  "meta":      { ... }          ← request metadata
  "schema":    { ... }          ← self-documenting constants (read this first)
  "story":     { ... }          ← story-level scores and features
  "sentences": [ ... ]          ← per-sentence → per-word breakdown
}
```

### `meta`

```json
"meta": {
  "word_count": 14,
  "sentence_count": 1,
  "target_grade": 5,
  "generated_at": "2026-06-07T12:00:00.000Z"
}
```

### `schema`

The schema block is self-contained documentation of every constant used in this response. You do not need to read source code to interpret any numeric value — the schema explains it all.

Key sub-sections:

| Key | Documents |
|---|---|
| `corpus` | NCERT corpus: 172 stories, grades 2–8, distribution |
| `radar` | Radar scale (1.5–8.5), z-clamp, how grade-continuous is computed |
| `grade_default_features` | Which radar axes are shown by default per target grade |
| `aoa` | Age-of-acquisition table sources (retained for reference) |
| `readability_formulae` | Each formula name, scale, and interpretation |
| `word_attributes` | Every per-word field: scale, source, how to interpret |
| `sentence_attributes` | Per-sentence fields |
| `story_attributes` | Story-level fields |

### `story`

```json
"story": {
  "grade": {
    "predicted": 4,
    "classifier_output": {
      "grade": 4,
      "confidence": 0.623,
      "grade_probs": { "2": 0.04, "3": 0.15, "4": 0.62, "5": 0.12, ... },
      "top_features": [
        {
          "feature": "ra_NNTo_C",
          "contribution": 1.44,
          "z": -12.3,
          "raw_value": 0.67,
          "importance": 0.046
        }
      ]
    }
  },

  "radar": {
    "word_difficulty": {
      "label": "Word difficulty",
      "heading": "Lexical",
      "raw_value": 2.31,
      "z": 0.84,
      "grade_continuous": 5.2,
      "ncert_band": { "lo": 4.1, "mean": 5.0, "hi": 5.9,
                      "z_lo": -0.8, "z_mean": 0.0, "z_hi": 0.8 }
    },
    "a_syll_pw": { ... },
    ...
    (11 features total — see "Radar Features" below)
  },

  "readability": {
    "flesch_reading_ease": 72.1,
    "flesch_kincaid_grade": 5.2,
    "gunning_fog": 7.8,
    "smog_index": 6.1,
    "automated_readability_index": 5.4,
    "linsear_write_formula": 5.0,
    "dale_chall_readability_score": 6.9
  },

  "raw_features": {
    "a_syll_pw": 1.57,
    "t_word": 14,
    "as_TreeH_C": 3.2,
    ... (all 64 features)
  }
}
```

**`radar.ncert_band`** — for the target grade, the NCERT grade-equivalent range:
- `lo` / `hi`: lower/upper bound of the 1-SD range for that grade
- `mean`: NCERT mean for that grade
- Values are on the 1.5–8.5 grade-equivalent scale, so you can compare directly to `grade_continuous`

### `sentences`

```json
"sentences": [
  {
    "index": 0,
    "text": "Once upon a time, a clever rabbit outsmarted a hungry lion.",
    "char_start": 0,
    "char_end": 59,

    "surface": {
      "word_count": 11,
      "avg_syllables_per_word": 1.73,
      "polysyllabic_word_count": 2
    },

    "syntactic": {
      "word_count": 11,
      "tree_height": 5,
      "clause_count": 1,
      "is_long_outlier": false
    },

    "coherence": {
      "cosine_sim_to_prev": null,
      "cosine_sim_to_next": 0.72,
      "content_word_overlap_to_prev": null,
      "content_word_overlap_to_next": 0.15,
      "connectives": [
        { "text": "once", "category": "temporal", "char_offset": 0 }
      ]
    },

    "words": [ ... ]
  }
]
```

### `words` (per word)

```json
{
  "word_index": 5,
  "sent_word_index": 5,
  "text": "clever",
  "lemma": "clever",
  "pos": "ADJ",
  "tag": "JJ",
  "dep_relation": "amod",
  "head_text": "rabbit",
  "is_content_word": true,

  "surface": {
    "syllable_count": 2,
    "n_phonemes": 6,
    "n_chars": 6,
    "ppc": 1.0,
    "spc": 0.33,
    "orthographic_depth": 0.62,
    "is_polysyllabic": true,
    "syllable_chunks": ["clev", "er"]
  },

  "morphology": {
    "morpheme_count": 2,
    "morphemes": ["clever", "-er"],
    "is_compound": false
  },

  "lexical": {
    "cefr_level": "B1",
    "oxford_band": "3000",
    "word_difficulty": 2.85,
    "concreteness": 2.15,
    "dale_chall_easy": false,
    "warriner_valence": 6.4,
    "zipf_frequency": 4.2,
    "is_indic_word": false
  },

  "syntactic": {
    "clause_depth": 1,
    "dep_relation": "amod",
    "head_text": "rabbit"
  },

  "ner": null,

  "synonyms": [
    { "word": "smart",      "pos": "adj", "definition": "showing mental alertness" },
    { "word": "intelligent","pos": "adj", "definition": "having the capacity for thought" }
  ]
}
```

**Key `lexical` fields:**

| Field | Scale | Source | Notes |
|---|---|---|---|
| `cefr_level` | A1–C2 | cefrpy | null if not in CEFR list |
| `oxford_band` | `"3000"`, `"5000"`, `"uwl"`, null | Oxford wordlists | null = not in any list |
| `word_difficulty` | 0–5 (higher = harder) | Brysbaert 2014 concreteness | `5.0 - concreteness`; Indic words excluded; null if not in table |
| `concreteness` | 1–5 (1=concrete, 5=abstract) | Brysbaert 2014 (40k words) | null if not in table |
| `dale_chall_easy` | bool | Dale-Chall 3000 list | true = "easy" word for a 4th-grader |
| `warriner_valence` | 1–9 (1=negative, 9=positive) | Warriner et al. 2013 | null if not in table |
| `zipf_frequency` | 0–7 (higher = more common) | wordfreq | approx. log10(freq per billion) |
| `is_indic_word` | bool | Bhasha-Wiki-Indic list | flags culturally familiar Indian words |

---

## Radar Features (11 axes)

Each axis is z-scored against the NCERT corpus, sign-corrected so positive z always means "harder", then mapped to a grade-equivalent (1.5–8.5) via a per-feature linear regression fitted on the corpus.

| Code | Label | Group | Source | Pearson r with grade |
|---|---|---|---|---|
| `a_syll_pw` | Word length | Surface | LFTK | +0.26 |
| `perc_more_freq_words_morpho_family_affix_per_cw` | Morpho. familiarity | Morphology | MorphoLex | +0.55 |
| `dale_chall_3000_coverage` | Easy-word coverage | Lexical | Dale-Chall | -0.17 |
| `word_difficulty` | Word difficulty | Lexical | Brysbaert 2014 concreteness (inverted) | +0.55 |
| `as_TreeH_C` | Sentence depth | Syntactic | LingFeat | +0.68 |
| `a_word_ps` | Sentence length | Syntactic | LFTK | +0.66 |
| `a_adp_ps` | Preposition use | Syntactic | LFTK | +0.61 |
| `as_UEnti_C` | Entity richness | Cohesion | LingFeat | +0.30 |
| `ra_NNTo_C` | Topic persistence | Cohesion | LingFeat | +0.72 |
| `BTopc10_S` | Topic breadth | Cohesion | LingFeat | +0.86 |
| `simp_ttr` | Vocabulary diversity | Coherence | LFTK | -0.54 |

**`word_difficulty` note:** `word_difficulty = 5.0 − mean_concreteness` (Brysbaert 2014, 40k-word table). Concrete words (animals, objects) score low; abstract words (justice, democracy) score high. The inversion makes it increase with grade (r = +0.55). Indic-origin words (identified via `dashboard/utils/indic_lexicon.py`) are excluded before computing the story mean — this prevents culturally familiar Indian words from inflating the score.

---

## Grade-Based Default Features

When a teacher selects a target grade, the radar defaults to a grade-appropriate feature subset. Teachers can add/remove features via the Features selector.

| Grade | Default axes (6–11) |
|---|---|
| 2–3 | Word length · Morpho. familiarity · Easy-word coverage · Word difficulty · Sentence depth · Sentence length |
| 4–5 | Above + Preposition use · Vocabulary diversity |
| 6–8 | Above + Entity richness · Topic persistence · Topic breadth |

Defined in `dashboard/feature_scoring.py` → `GRADE_DEFAULT_FEATURES`.  
Injected into the frontend as `window.GRADE_DEFAULT_FEATURES` via the template.

---

## Feature Computation — Where Each Number Comes From

### Pipeline entry point

```
dashboard/feature_extractor.py  →  FeatureExtractor.extract(text)
```

Steps (in order):

#### Step 1 — LFTK (~30 features)
```python
lftk.Extractor(docs=spacy_doc).extract()
```
Surface + morphology + syntax features: syllable counts, TTR, ADP counts, tree height, word counts, etc.

#### Step 2 — LingFeat (~30 features)
```python
lingfeat.pipeline(text)
```
Cohesion + discourse features: entity density, topic persistence (`ra_NNTo_C`), topic breadth (`BTopc10_S`), SBERT-based coherence, etc. Source: vendored at `dashboard/vendor/lingfeat/`.

#### Step 3 — Backfill (4 features, run last, overwrites)
Computed directly in `FeatureExtractor._extract_backfill()`:

| Feature | Computation | Source file |
|---|---|---|
| `n_phonemes_pw` | Avg phoneme count per word via `phonemizer` + `espeak-ng` | `dashboard/dimensions/d1_surface.py` |
| `dale_chall_3000_coverage` | Fraction of content words in Dale-Chall 3000 list | `dashboard/utils/wordlists.py` |
| `mean_concreteness` | Mean Brysbaert 2014 concreteness of content words (Indic excluded) | `dashboard/utils/concreteness.py` |
| `word_difficulty` | `5.0 − mean_concreteness` | Derived inline in `_extract_backfill()` |

#### Words exclude punctuation
LFTK counts punctuation marks as words. We remove them from every per-word and per-sentence average, so "sentence length" means real words. The paper used LFTK's own counts, so these values differ from the paper's dataset.

#### Length normalisation (5 features)
Before classifier inference, 5 raw-count features are divided by `word_count / 100` to prevent length confounding:

```python
# dashboard/feature_extractor.py
_LENGTH_DEPENDENT_FEATURES = ["t_uword", "t_stopword", "t_syll3",
                    "to_TreeH_C", "to_FTree_C"]
```

### Per-word computation

Per-word data (surface, morphology, lexical) is assembled in `dashboard/json_export.py` → `_analyse_words()`:

| Category | Computed by |
|---|---|
| Surface (syllables, phonemes) | `dashboard/dimensions/d1_surface.py` |
| Morphology (morphemes, compounds) | `dashboard/utils/morph_parser.py` (MorphoLex) |
| Lexical (CEFR, Oxford, concreteness) | `dashboard/dimensions/d3_lexical.py` |
| NER labels | spaCy `en_core_web_trf` |
| Synonyms | `dashboard/utils/synonyms.py` (WordNet + Lesk WSD) |

### Scoring

```
dashboard/feature_scoring.py  →  FeatureScorer
```

For each of the 11 radar features:
1. **z-score:** `z = (raw − μ_NCERT) / σ_NCERT`, clamped to ±3
2. **Sign-correct:** if `corr(feature, grade) < 0`, flip sign so positive z = harder
3. **Grade-equivalent:** `grade = a + b × z̃` (linear regression on NCERT), clamped to 1.5–8.5
4. **NCERT band:** for the target grade, `mean ± 1 SD` of sign-corrected z across all stories in that grade, mapped through the same regression

All calibration stats (μ, σ, sign, regression coefficients, per-grade band) are computed at startup from `data/dashboard/ncert_dashboard_features.xlsx` — 172 NCERT stories, grades 2–8.
