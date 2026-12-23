# Data

One row per story. The first columns are `index`, `grade` and `content` (the text); the rest are precomputed features. Look up any feature code in [docs/feature_provenance.csv](../docs/feature_provenance.csv).

| File | Rows | What it is | Used by |
|---|---|---|---|
| `corpora/ncert_features.xlsx` | 172 | NCERT stories, Grades 2 to 8. Header `"grade "` has a trailing space. | Paper, notebooks |
| `corpora/telangana_features.xlsx` | 71 | Telangana state textbook stories, Grades 2 to 8 | Transfer experiment |
| `corpora/onestop_features.csv` | 567 | OneStopEnglish features and levels, without the text | Ranking experiment |
| `corpora/lingfeat_t1_columns.txt` | 255 names | LingFeat columns for baselines B4, B5 and B8 | Notebooks 01 and 02 |
| `corpora/lingfeat_baseline.xlsx` | | **Not included yet.** Original LingFeat file, expected from a co-author. Same rows as NCERT, with columns `index`, `grade` and 255 features. Optional. | Notebooks 01 and 02 |
| `dashboard/ncert_dashboard_features.xlsx` | 172 | The same 172 stories with the features the interface uses. Built by `dashboard/training/build_dataset.py`. | Interface |
| `wordlists/` | | Oxford 3000 and 5000, academic words (`UWL.json`), concreteness and valence norms | `features/`, interface |
| `lexicons/indian_entities.json.gz` | 146,493 | Names and terms from India-related Wikipedia articles | Interface, D9 |
| `lexicons/indian_wikipedia_word_freq.parquet` | | Word frequencies in the same articles | Not used at present |

Stories per grade, 2 to 8: NCERT 26, 19, 21, 27, 27, 26, 26. Telangana 8, 7, 9, 8, 15, 12, 12.

The text comes from published textbooks and isn't cleared for redistribution. See [THIRD_PARTY.md](../THIRD_PARTY.md).

To keep data elsewhere, set `READABILITY_DATA_DIR` to a folder with the same layout. The interface and `features/` follow it.
