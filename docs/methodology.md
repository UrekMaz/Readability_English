# How the paper's pipeline works

Code: [notebooks/01_final_methodology.ipynb](../notebooks/01_final_methodology.ipynb). Section numbers below refer to it.

## Ten dimensions

Every feature belongs to one dimension.

| | Dimension | Examples |
|---|---|---|
| D1 | Surface and sound | word length, syllables, how regular the spelling is |
| D2 | Word structure | prefixes, suffixes, size of word families |
| D3 | Vocabulary | frequency, age of acquisition, concreteness |
| D4 | Sentence structure | sentence length, parse-tree depth |
| D5 | Grammar | parts of speech, variety of verb and noun forms |
| D6 | Cohesion | connectives, repeated references |
| D7 | Coherence | similarity between neighbouring sentences |
| D8 | Discourse | entity patterns, topic features ([see issue 1](known_issues.md)) |
| D9 | Meaning | figurative language, tense, cultural entities |
| D10 | Readability formulas | Flesch-Kincaid, SMOG and similar |

## Steps

1. **Load and clean (sections 2 to 4).** Drop features that are constant, duplicated, or missing in more than 20% of stories. Turn raw counts into rates per 100 words so that long stories don't look hard only because they're long.

2. **Split (section 5).** Five outer folds, stratified by grade, seed 42. Everything below happens inside the training part of each fold.

3. **Select features (section 6),** separately for each model:
   - *Stage 1, filter within each dimension.* Keep features with Spearman correlation to grade of at least 0.15 and p of at most 0.005. If two features correlate above 0.90, keep the better one.
   - *Stage 2, eliminate within each dimension.* Recursive feature elimination with 4-fold inner cross-validation, scored by QWK. This guarantees that every dimension reaches the next stage.
   - *Stage 3, eliminate across dimensions.* Pool the survivors and repeat.

4. **Tune and fit (section 7).** Grid search on inner folds. Among settings within one standard error of the best, take the most regularised. ElasticNet predicts a number, which fitted cut-offs turn into a grade.

5. **Score.** Exact accuracy, accuracy within one grade, and QWK.

## Other experiments

| Experiment | What it does | Result |
|---|---|---|
| Telangana transfer | Turns predictions into an expected grade, then maps it to Telangana grades with a straight line | QWK 0.81 with no Telangana labels, 0.89 with the mapping |
| OneStopEnglish | Trains on three reader levels, then checks whether scores rank another corpus correctly | Spearman 0.77 |
| Per-dimension models | One Random Forest per dimension | QWK 0.69 (D2) to 0.88 (D1, D8) |
| Grade transitions | Cohen's d between neighbouring grades for each dimension | D4 and D5 change most in the early grades |
| Oversampling (notebook 03) | SMOTE-style balancing inside the inner folds | No gain |

## How the interface scores a story

It doesn't use the models above. See [dashboard/README.md](../dashboard/README.md).
