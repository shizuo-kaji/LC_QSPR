# LC-QSPR

**LC-QSPR** predicts liquid-crystal mesophases and transition temperatures (°C) directly from molecular structures represented as SMILES strings.

**[Open the interactive phase explorer](https://lc-qspr.streamlit.app/)**

Start with 5CB or paste your own SMILES, choose **GATv2 GNN** or **CatBoost**, and edit an atom or side chain—or pick from **Guided structural edits** ranked by your target property—to compare diff-highlighted structures, predicted phase sequences, temperature bars and phase probabilities against the reference molecule. To screen a file, switch to **Batch predictions** and download the results as a CSV.

![An editable cyanobiphenyl structure feeds either GATv2 GNN or CatBoost. The explorer compares the predicted phase sequence and temperature shifts with the reference molecule.](docs/phase-explorer.svg)

## What LC-QSPR predicts

Given one or more SMILES strings, LC-QSPR outputs:

- **Phase sequence (`predicted_phase_sequence`)** on heating in a LiqCryst-style notation (e.g. `Cr 28.29 29.64 N 43.23 43.24 is`): melting, then lower bound, phase and upper bound for each mesophase, then clearing.
- **17 phase targets:** 12 unstarred (`N`, `A`, `B`, `C`, `E`, `F`, `G`, `H`, `I`, `J`, `Dh`, `BP`) and 5 starred chiral (`N*`, `C*`, `E*`, `F*`, `I*`) mesophases.
- **26 transition temperatures (°C):** `Melting`, `Clearing` and lower/upper (`<Phase>m`, `<Phase>p`) bounds for each of the 12 unstarred phase symbols; starred phases share those bounds.

Two pre-trained model families are bundled in `models/`:

| Model family | Bundled files | Input representation | Best suited for |
|---|---|---|---|
| **CatBoost** | `CatBoost_phase.cbm`<br>`CatBoost_temperature_7000epochs.cbm` | 1,613 2D Mordred descriptors | Fast CPU screening, SHAP interpretation and descriptor-family analysis (`Shape`, `Electric`, `Flexible`) |
| **GNN (GATv2Conv)** | `GATv2Conv_phase_temp_cv0.pt` | Molecular graph (atom & bond attributes) | End-to-end joint phase and temperature prediction from molecular topology |

## Installation

The core package requires Python 3.10 or later (the local web editor uses Python 3.14):

```bash
# Minimal CPU inference with the bundled CatBoost models
python -m pip install -e .

# Notebooks and tree-model (CatBoost / LightGBM) training
python -m pip install -e ".[notebook,training]"

# Add PyTorch Geometric for GNN inference and training
python -m pip install -e ".[notebook,training,gnn]"

# Local interactive molecular editor (Python 3.14)
python -m pip install -e ".[demo,gnn]"
```

No GPU is required for inference with either CatBoost or the GNN.

## Quick start

- **Web editor:** open [lc-qspr.streamlit.app](https://lc-qspr.streamlit.app/), or run `python -m streamlit run demo/streamlit_app.py` locally.
- **Command line:**
  ```bash
  lcqspr --input examples/data/sample.csv --output results/predictions.csv
  lcqspr --input examples/data/sample.csv --gnn-model models/GATv2Conv_phase_temp_cv0.pt --output results/gnn_predictions.csv
  ```
- **Python:**
  ```python
  from lc_qspr import predict_smiles
  from lc_qspr.gnn import predict_gnn_smiles

  smiles = ["CCCCCCCCCC1=CC=C(C=C1)C2=CC=CC=C2"]
  cb_pred = predict_smiles(smiles)
  gnn_pred = predict_gnn_smiles(smiles, "models/GATv2Conv_phase_temp_cv0.pt")
  ```

## Documentation

| Guide | Contents |
|---|---|
| [Interactive phase explorer](docs/web-app.md) | Single-molecule editor, tooltips, temperature bars, probability breakdown, batch uploads, model cautions and deployment |
| [CLI and output reference](docs/cli-and-outputs.md) | `lcqspr` options, output CSV column schema and phase/temperature vocabulary |
| [Python interface](docs/python-api.md) | Inference with bundled/custom checkpoints, dataset preparation, CV training and descriptor catalogue |
| [Notebook guide](docs/notebooks.md) | Workflow notebooks (`00_predict.ipynb` to `06_evaluate_and_interpret.ipynb`) |
| [Feature migration map](docs/feature-map.md) | Mapping from the historical monolithic notebook to package modules and notebooks |

## Repository structure

```text
LC_QSPR/
├── .streamlit/         # Streamlit theme and server settings
├── demo/               # Interactive Streamlit phase explorer and deployment requirements
├── docs/               # Documentation guides and workflow schematic
├── examples/data/      # Small repository-safe demonstration tables
├── models/             # Bundled pre-trained CatBoost and GATv2Conv checkpoints
├── notebooks/          # Executable workflow notebooks (00 to 06)
├── src/lc_qspr/        # Reusable Python package and descriptor catalogue (data/)
├── tests/              # Automated unit, web app and notebook tests
└── pyproject.toml      # Package metadata and optional dependency groups
```

Output directories such as `results/` are created automatically at runtime and ignored by Git.

## Citation

- **Yoshiaki Uchida, Shizuo Kaji and Naoto Nakano**, *Extracting the Physics of Liquid Crystalline Phase Transitions from a Predictive Machine-Learning Model: How Single-Molecule Structure Constrains Collective Phase Behavior*, **The Journal of Physical Chemistry B**, 2026 (in press).
- **Yoshiaki Uchida, Shizuo Kaji and Naoto Nakano**, *Systematic Error Detection in the Database of Liquid Crystals (LiqCryst) Using Predictive Models*, **Soft Matter**, Vol. 22, Issue 23, pp. 3989–3995, 2026 (Outside Front Cover). https://doi.org/10.1039/D6SM00257A
- **Shizuo Kaji, Yoshiaki Uchida and Naoto Nakano**, *Extracting Knowledge from Predictive Machine Learning Models* (予測モデルが液晶相転移について教えること), **液晶 (Ekisho)**, Vol. 28, No. 4, pp. 234–241, 2024 (2025 Japanese Liquid Crystal Society Paper Award, Division B). https://iap-jp.org/jlcs/paper/Paper/detail?pdf=28-4_234.pdf&year=2024&month=10

```bibtex
@article{uchida2026extracting,
  title   = {Extracting the Physics of Liquid Crystalline Phase Transitions from a Predictive Machine-Learning Model: How Single-Molecule Structure Constrains Collective Phase Behavior},
  author  = {Yoshiaki Uchida and Shizuo Kaji and Naoto Nakano},
  journal = {The Journal of Physical Chemistry B},
  year    = {2026},
  note    = {In press},
}

@article{uchida2026systematic,
  title   = {Systematic Error Detection in the Database of Liquid Crystals ({LiqCryst}) Using Predictive Models},
  author  = {Yoshiaki Uchida and Shizuo Kaji and Naoto Nakano},
  journal = {Soft Matter},
  volume  = {22},
  number  = {23},
  pages   = {3989--3995},
  year    = {2026},
  doi     = {10.1039/D6SM00257A},
  url     = {https://doi.org/10.1039/D6SM00257A},
}

@article{kaji2024extracting,
  title   = {Extracting Knowledge from Predictive Machine Learning Models},
  author  = {Shizuo Kaji and Yoshiaki Uchida and Naoto Nakano},
  journal = {液晶 (Ekisho)},
  volume  = {28},
  number  = {4},
  pages   = {234--241},
  year    = {2024},
  url     = {https://iap-jp.org/jlcs/paper/Paper/detail?pdf=28-4_234.pdf&year=2024&month=10},
}
```

## Licence

MIT Licence — see [LICENSE](LICENSE).
