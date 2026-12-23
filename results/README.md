# Results

Records of the runs behind the paper. Don't edit them by hand; new runs go to `notebooks/output/`.

| Folder | What is in it |
|---|---|
| `tables/paper_results.csv` | The paper's main table, with the notebook behind each row and whether you can rerun it |
| `tables/` | Per-story predictions (`errana_*`), per-dimension scores (`dim_*`), grade transitions (`cohens_d_*`), Telangana and OneStopEnglish results |
| `figures/` | Plots from the same runs |
| `checkpoints/` | Features selected in each fold for each model, and tuned settings. The notebooks load these. |
| `significance_may2026/` | Bootstrap, McNemar and Wilcoxon tests, and ablation plots from an earlier run in May 2026, before the baselines were finalised. Not the paper's final numbers. |

`tables/3level_classification_results.csv` is not the paper's three-level result. See [known issue 6](../docs/known_issues.md).
