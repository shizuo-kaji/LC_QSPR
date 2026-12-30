# Notebook Guide

Notebooks `00`–`04` run from top to bottom with the bundled files; notebooks `05` and `06` additionally require locally held evaluation data. Training and tuning in notebooks `02`–`04` are disabled by default (`RUN_CATBOOST_TRAINING`, `RUN_LIGHTGBM_TRAINING`, `RUN_OPTUNA_TUNING` and `RUN_GNN_TRAINING` are set to `False`); enable them explicitly when running on a full dataset. Each code cell is preceded by a **Caution** note highlighting chemical or statistical pitfalls and an **Extension** note explaining how to adapt the step to your own dataset.

## Running the notebooks

Install the notebook and training extras (add `gnn` to include PyTorch Geometric), then launch JupyterLab:

```bash
python -m pip install -e ".[notebook,training,gnn]"
jupyter lab notebooks/00_predict.ipynb
```

Generated artefacts are written to `results/`, which is created automatically at runtime and ignored by Git.

## Available notebooks

| Notebook | Purpose |
|---|---|
| [00_predict.ipynb](../notebooks/00_predict.ipynb) | **Start here:** Side-by-side CatBoost and GATv2 GNN inference from SMILES, molecular structure visualisation and CSV export using the bundled models. |
| [01_prepare_data.ipynb](../notebooks/01_prepare_data.ipynb) | Parse raw LiqCryst-style `Phases` strings, calculate 2D Mordred descriptors, separate chiral (`*`) phases and apply quality filters on `examples/data/sample.csv` (adaptable to custom datasets). |
| [02_train_catboost.ipynb](../notebooks/02_train_catboost.ipynb) | 5-fold cross-validated CatBoost phase classification and multi-output temperature regression, feature importance and SHAP analysis. |
| [03_train_lightgbm.ipynb](../notebooks/03_train_lightgbm.ipynb) | Per-target LightGBM cross-validation, descriptor-family ablations (`Shape`, `Electric`, `Flexible`), learning curves and Optuna hyperparameter tuning. |
| [04_train_gnn.ipynb](../notebooks/04_train_gnn.ipynb) | Molecular graph construction, `GATv2Conv` / `NNConv` / `GPSConv` architectures, optional Laplacian positional encoding and joint training. |
| [05_verify_dataset_filtering_and_paper_summary.ipynb](../notebooks/05_verify_dataset_filtering_and_paper_summary.ipynb) | Step-by-step verification of dataset quality filtering, summary reproduction, class-frequency vs F1 plotting and matched `cv0` benchmarking of the bundled CatBoost and GNN models (expects full licensed data placed locally outside version control). |
| [06_evaluate_and_interpret.ipynb](../notebooks/06_evaluate_and_interpret.ipynb) | Detailed classification reports, confusion matrices, hybrid phase/temperature model combination and Mann–Whitney U descriptor screening (expects evaluation tables placed locally outside version control). |

For a mapping from the historical monolithic notebook to package functions and notebooks, see [feature-map.md](feature-map.md).
