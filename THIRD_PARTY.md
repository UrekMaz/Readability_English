# Third-party material

The MIT licence in [LICENSE](LICENSE) covers the code written for this project. The items below keep their own terms. **Check each one before making this repository public or shipping a product.**

| Item | Where | Source | Terms |
|---|---|---|---|
| LingFeat 1.0.0b19, modified | `dashboard/vendor/lingfeat/` | [PyPI](https://pypi.org/project/lingfeat/), Lee et al. 2021 | CC BY-SA 4.0, see its `LICENSE.txt`. Our changes are listed below. |
| NCERT story text | `data/corpora/ncert_features.xlsx`, `data/dashboard/` | NCERT English textbooks, Grades 2-8 | Publisher's copyright. Redistribution not confirmed. |
| Telangana story text | `data/corpora/telangana_features.xlsx` | Telangana state textbooks | Publisher's copyright. Redistribution not confirmed. |
| OneStopEnglish features | `data/corpora/onestop_features.csv` | Vajjala and Lucic 2018 | Derived numbers only, no text. See the original corpus for its licence. |
| MorphoLex-en | `features/resources/morpholex_en.csv` | Sánchez-Gutiérrez et al. 2018 | Not checked |
| Oxford 3000 and 5000 lists | `data/wordlists/oxford_*.xlsx` | Oxford University Press | Publisher's copyright. Redistribution not confirmed. |
| Concreteness ratings | `data/wordlists/brysbaert_concreteness.txt` | Brysbaert et al. 2014 | Published research data; terms not checked |
| Affective norms | `data/wordlists/warriner_valence.csv` | Warriner et al. 2013 | Published research data; terms not checked |
| Indian lexicon and word frequencies | `data/lexicons/` | Built by us from `soketlabs/bhasha-wiki-indic` (Wikipedia) | Follows the source dataset's terms |
| Plotly.js | `dashboard/web/static/plotly.min.js` | [plotly.com](https://plotly.com/javascript/) | MIT |

## Changes made to LingFeat

- `extractor.py`: removed a line that replaced `tqdm` for the whole process, which broke newer libraries.
- `_AdvancedSemantic/model/`: the WeeBit and Wikipedia topic models keep only the first 5,000 word columns and no training state. LingFeat never reads the rest (see [known issue 1](docs/known_issues.md)), and results are identical for any text with fewer than 5,000 distinct words.
- Left out because we don't use them: the OneStopEnglish topic models, the AoA and SUBTLEX tables, images and packaging files.
