# Readability Assistant for Indian school English

This project predicts the school grade (2 to 8) of an English story and shows a teacher what makes it easy or hard. It is calibrated on NCERT textbooks. There are two parts:

1. **Research code** behind the paper *Readability Assistant: A Tool for Automated Analysis and Leveling of Primary-Grade English Texts for Indian School Curricula*.
2. **A levelling interface**, a web app where a teacher pastes a story, picks a target grade, sees which aspects are too hard or too easy, and edits it with suggestions.

New here? Set up below, then read [HANDOVER.md](HANDOVER.md).

![The levelling interface](paper/plots/dashboard_UI.png)

## Setup

You need [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/), about 6 GB of free disk and 8 GB of memory. uv installs the right Python and every package. The same commands work on macOS 14 or later (Apple silicon), Linux and Windows.

```
git clone https://github.com/UrekMaz/Readability_English.git
cd Readability_English
uv sync
uv run python -m dashboard download
```

The last command fetches the language models and checks that everything works. It ends with `Setup complete`.

**Start the interface**, then open http://127.0.0.1:5050:

```
uv run python -m dashboard
```

**Check that everything works:**

```
uv run pytest
```

**Rerun the paper's main analysis** (about 5 minutes on a laptop, no GPU):

```
uv run jupyter nbconvert --to notebook --execute --output-dir notebooks/output notebooks/01_final_methodology.ipynb
```

<details>
<summary>Other ways to install</summary>

- **Interface only**, without the notebook packages: `uv sync --no-default-groups`
- **pip instead of uv**, on Python 3.10 to 3.12, for the interface only: create a virtual environment, run `pip install -r requirements.txt` (on Linux and Windows add `--extra-index-url https://download.pytorch.org/whl/cpu`), and drop `uv run` from the commands
- **Docker**: see the top of [Dockerfile](Dockerfile)
- **Intel Mac**: PyTorch no longer ships builds for it, so use Docker

</details>

## Where things are

| Folder | What is in it |
|---|---|
| [dashboard/](dashboard/) | Levelling interface, its Python API and command line, and the case study |
| [features/](features/) | Code that computes our own features (D1, D2, D3, D8, D9) |
| [notebooks/](notebooks/) | The three notebooks behind the paper's results |
| [data/](data/) | Story datasets with features, word lists and lexicons |
| [results/](results/) | Tables, figures and saved models from the paper |
| [paper/](paper/) | Submitted PDF, LaTeX source and figures |
| [docs/](docs/) | Method, where every feature came from, known issues, Hindi roadmap |
| [tests/](tests/) | Checks for the setup, the features and the paper's numbers |

## Main results

Five-fold nested cross-validation on 172 NCERT stories, seven grades. The full table is in [paper_results.csv](results/tables/paper_results.csv).

| Model | Exact grade | Within one grade | QWK |
|---|---|---|---|
| Random Forest | 0.48 | 0.91 | 0.90 |
| ElasticNet | 0.47 | 0.95 | 0.92 |
| Best baseline (RoBERTa + features) | 0.40 | 0.92 | 0.90 |
| Majority class | 0.14 | 0.45 | 0.00 |

QWK (quadratic weighted kappa) measures agreement with the true grade and penalises big misses more. 1 is perfect and 0 is chance.

With 172 stories, the small gaps between the top systems are not meaningful. Read the table as a tie.

## Licence

The code is MIT, see [LICENSE](LICENSE). Bundled data and libraries keep their own terms, and some story text and word lists are **not cleared for redistribution**. Read [THIRD_PARTY.md](THIRD_PARTY.md) before sharing this repository.
