# Known issues

Ordered by how much they matter. Each one says what is wrong, how we know, and what to do.

## 1. LingFeat's topic features don't measure topics

**What is wrong.** LingFeat has 48 features named after topic models (codes starting `B`, `W` and `O`, such as `BTopc10_S`). For every text it builds a new word-to-number dictionary and passes those numbers to a model trained with a different dictionary. The model therefore sees arbitrary words. This is in the published package (1.0.0b19), not only in our copy.

**How we know.** Replacing every word of a story with a made-up word leaves all the WeeBit and Wikipedia topic features unchanged. `BTopc10_S` mostly tracks how many different words a story has (Spearman 0.95). Once that is accounted for, its link to grade is close to zero (0.04).

**What it affects.**
- The paper: dimension D8, and the final Random Forest, which picked some of these features in every fold. The scores themselves are valid, because the features are computed the same way in training and testing. Their *interpretation* as topic structure is not.
- The interface: the "Topic breadth" axis, and four of the classifier's 64 features.
- Not affected: our own Indian-Wikipedia topic features (`BWiki...`), which use the right dictionary.

**What to do.** Pass the original dictionary to the model, or drop these features. Then rerun D8 and the main results. The original dictionaries are not in the LingFeat package.

## 2. Fixed: the interface compared scores with bands on a different scale

Until December 2026 the grade bands counted words only, while live scores also counted punctuation marks as words. NCERT stories looked 0.9 grades too easy on word length, 0.7 too hard on sentence length and 0.75 too hard on vocabulary diversity when compared with their own grade. The readability-formula bands had a similar mismatch.

Live scores now leave punctuation out, and the bands are built by the same code that scores a new text (`dashboard/training/build_dataset.py`). A test compares the two. The average offset is now zero on those three axes, and stories inside their own word-length band rose from 19% to 71%.

- Screenshots and interface scores from before this date, including those in the paper, use the old scale. The case study was recomputed.
- The paper's models and results were never affected.

## 3. Four Telangana stories also appear in NCERT

Telangana is described as a held-out test, but these texts overlap. Rows are zero-based in `telangana_features.xlsx` and `ncert_features.xlsx`. Overlap is the share of five-word sequences in common.

| Telangana row | NCERT row | Story | Overlap | Grade in NCERT / Telangana |
|---|---|---|---|---|
| 27 | 50 | Rip Van Winkle | 96% | 5 / 6 |
| 28 | 51 | Gulliver's Travels (excerpt) | 99% | 5 / 6 |
| 9 | 55 | "Hari" story, abridged | 60% | 5 / 5 |
| 5 | 37 | "Chinna", a different episode | 28% | 4 / 4 |

At most 4 of 71 predictions can change. **What to do:** drop these rows and report the transfer results again.

## 4. Word counts in the paper's Table 1 don't match the data

The NCERT word counts in Table 1 don't match the 172 modelled texts under any counting method we tried. The Telangana table does match the `t_word` column. **What to do:** recompute Table 1 from `t_word`.

## 5. Two stories are split across folds

*The Great Stone Face* (rows 124 and 150) and the *Comet* story (rows 106 and 113) are each stored as two Grade 8 chapters, which can land in training and test at once. At most 2 of 172 predictions are affected. **What to do:** use `StratifiedGroupKFold` with the story as the group.

## 6. Two different "three-level" results exist

The paper's 0.85 comes from a model trained on three reader levels (notebook 01, section OSE-B1). `results/tables/3level_classification_results.csv` holds 0.843, which comes from merging the seven-grade predictions. Both are correct, but they are different experiments.

## 7. Some stored LingFeat values can't be reproduced exactly

LFTK, TAMMI and our own D1 and D3 features reproduce exactly from the text. LingFeat values match for some stories and differ slightly for others. The cause isn't confirmed; a different spaCy version at the time is the likely one. Use stored values to reproduce the paper, and don't mix stored and newly computed LingFeat values in one experiment.

## 8. Wording to correct in the next version of the paper

- `cultural_entity_density` is a proportion between 0 and 1, not a rate per 100 words.
- English is not a low-resource language. What is scarce is texts with Indian curriculum grades.
- Lee et al. (2021) found that hybrid models did best on small corpora too. The paper's related-work section says otherwise.
