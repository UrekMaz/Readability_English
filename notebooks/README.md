# Notebooks

| Notebook | Produces | Laptop time |
|---|---|---|
| `01_final_methodology.ipynb` | Random Forest and ElasticNet, per-dimension results, Telangana, OneStopEnglish, most figures | about 5 minutes |
| `02_baselines.ipynb` | Baselines B1 to B9 | under a minute without a GPU, which runs B1, B2 and B4 |
| `03_upsampling.ipynb` | Oversampling comparison (paper appendix) | about 25 minutes |

The outputs saved in these files are from the original runs. To rerun one without overwriting it:

```
uv run jupyter nbconvert --to notebook --execute --output-dir notebooks/output notebooks/02_baselines.ipynb
```

Or work interactively with `uv run jupyter lab`. Everything a notebook writes goes to `notebooks/output/`.

## Settings

| Variable | Effect |
|---|---|
| `READABILITY_FRESH=1` | Redo feature selection from scratch. By default the notebooks load the paper's selections from `results/checkpoints/`. Takes hours. |
| `READABILITY_ROOT` | Folder that holds `data/` and `results/`, for Kaggle or Colab |
| `HF_TOKEN` | Needed for the Gemma baseline |

## Using a GPU

Cells marked `%%needs_gpu` are skipped when there is no CUDA GPU. On Linux and Windows we install the CPU build of PyTorch, so after `uv sync` replace it with a CUDA build that suits your driver, for example:

```
uv pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu126
```

Then use `uv run --no-sync ...` so that uv doesn't switch it back. Kaggle and Colab already have a CUDA build. The original runs used Kaggle.

## Baseline names

Notebook 01 has an earlier numbering of the baselines. The paper uses the numbering in notebook 02.

## Checked in December 2026

All three were rerun from this repository on a laptop without a GPU. Random Forest, ElasticNet, Telangana, OneStopEnglish and the four samplers in the paper came out within 0.01 of the reported values. The GPU baselines were not rerun.

In notebook 03, the ADASYN, ProWSyn and polynom-fit rows fall back to "no resampling" in every fold, so they say nothing about those methods. The paper doesn't report them.
