# Where every feature came from

[feature_provenance.csv](feature_provenance.csv) has one row for each of the 533 feature entries, so any number in the datasets can be traced to its source, including those we can no longer compute.

## How to look one up

Search the CSV for the feature code. The columns that matter:

| Column | Meaning |
|---|---|
| `source` | Tool that produced it |
| `how` | Function call or procedure |
| `can_recompute` | Whether this repository can compute it for new text |
| `where` | File to open |
| `recompute_check` | We recomputed it on 4 stories: how many matched the stored value |
| `rf_folds_selected`, `elasticnet_folds_selected` | How many of the 5 folds kept it in the final model |
| `in_dashboard_classifier`, `on_dashboard_radar` | Used by the interface |
| `note` | Anything unusual |

## The sources

| Source | Entries | How it was run | Can you rerun it? |
|---|---|---|---|
| **LFTK** 1.0.9 | 185 | Python, on spaCy `en_core_web_sm` | Yes |
| **LingFeat** 1.0.0b19 | 130 | Python, bundled in `dashboard/vendor/lingfeat` | Yes, except 16 OneStopEnglish topic features. See [issues 1 and 7](known_issues.md). |
| **Coh-Metrix** | 93 | Windows program `CohMetrixCoreCLI.exe` from the University of Memphis | No. Ask Memphis for a licence. |
| **Our own code** | 71 | Python and notebooks in `features/` | Yes |
| **TAMMI** 2.0 | 42 | Our Python port, with three bug fixes listed at the top of the file | Yes |
| **TAALES** 2.0 | 8 | [Desktop app](https://www.linguisticanalysistools.org/taales.html), exported to a spreadsheet | Yes, with the app |
| **textstat** 0.7.13 | 4 | Python, computed inside the notebooks | Yes |

One more entry, `word_difficulty`, is ours and exists only in the interface.

### LFTK

LFTK counts punctuation marks as words. The datasets in `data/corpora/` and the paper keep LFTK's values. The interface removes punctuation from the word count, so its per-word and per-sentence values differ.

### Coh-Metrix

Each story was saved as a text file and passed to the program: `CohMetrixCoreCLI.exe input.txt output_folder`. It writes a CSV with one line per index. The script we used is [run_cohmetrix_cli.py](archive/coh_metrix/run_cohmetrix_cli.py). The program doesn't output every index; [fs5_extractor.py](archive/coh_metrix/fs5_extractor.py) shows how an earlier model filled some gaps in Python. The program itself is not in this repository.

Five features have Coh-Metrix-style codes but are ours: `WRDVALm`, `WRDVALmc`, `WRDTRNm`, `WRDTRNmc` and `READNDC`. They come from `features/d9_affective_readability.ipynb`.

The interface can't run Coh-Metrix, so it uses its own Python versions of eight indices: `DESSLd`, `WRDADV`, `CRFCWOad`, `SMINTEp`, `CNCAll`, `CNCCaus`, `CNCLogic` and `CNCADC`. Their values differ from the originals.

### Lexicons and background corpora

| Resource | Used for | Origin |
|---|---|---|
| MorphoLex-en | Morphology (D2) | `features/resources/morpholex_en.csv`, distributed with TAMMI |
| NLTK Gutenberg | Letter and word surprisal (D1, D3) | Downloaded by `dashboard download` |
| Oxford 3000 and 5000 | Vocabulary bands (D3) | `data/wordlists/` |
| Dale-Chall list | Easy-word coverage (D3) | Bundled with textstat |
| Kuperman and Brysbaert age of acquisition | Word difficulty (D3) | Bundled with LFTK |
| Brysbaert concreteness, Warriner valence | D3, D9 | `data/wordlists/` |
| Indian entity lexicon, 146,493 entries | Cultural entities (D9); exempting Indian words in the interface | `data/lexicons/`; built in `features/d9_semantics_pragmatics.ipynb`, Cache 3 |
| Indian Wikipedia word frequencies | `bwi_*` columns, not used in the paper's models | `data/lexicons/`; built by [build_bwi_frequency.py](archive/dashboard_panels/build_bwi_frequency.py) |
| Indian Wikipedia topic models | `BWiki*` features (D8) | Retrained by `features/d8_topic_features.ipynb`; not saved |
| Metaphor model `lwachowiak/Metaphor-Detection-XLMR` | `metaphor_density` (D9) | Hugging Face |

## Columns in the datasets but not in this table

`ncert_features.xlsx` has about 180 more columns: LingFeat and Coh-Metrix features left out because LFTK already provides the same measure, plus raw counts. The rule was LFTK first, then textstat, LingFeat and Coh-Metrix. The full list of exclusions is at the top of the taxonomy cell in notebook 01, section 3.
