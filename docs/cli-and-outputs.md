# Command-Line Interface and Output Reference

The `lcqspr` command-line entry point runs routine CatBoost or GATv2 GNN predictions from SMILES strings or a CSV file without writing Python.

## CLI usage

```bash
# Default bundled CatBoost models on a CSV file
lcqspr --input examples/data/sample.csv --output results/predictions.csv

# Bundled GATv2Conv GNN model instead of CatBoost
lcqspr --input examples/data/sample.csv \
  --gnn-model models/GATv2Conv_phase_temp_cv0.pt \
  --output results/gnn_predictions.csv

# One or more SMILES strings directly (repeat --smiles for multiple molecules)
lcqspr --smiles "CCCCCCCC1C=CC(=CC=1)C2C=CC(=CC=2)C(=O)CCCCC" \
  --output results/single_prediction.csv
```

Parent directories for `--output` (such as `results/`) are created automatically if they do not exist.

### Options

| Option | Purpose |
|---|---|
| `--smiles <SMILES>` | Input SMILES string; repeat the flag for multiple molecules (mutually exclusive with `--input`). |
| `--input <path>` | CSV file containing a `SMILES` column (mutually exclusive with `--smiles`). |
| `--output <path>` | Destination CSV path (default: `results/predictions.csv`). |
| `--model-dir <path>` | Directory containing CatBoost models with the distributed filenames (default: `models`). |
| `--phase-model <path>` | User-trained CatBoost phase-model `.cbm` file; must be supplied together with `--temperature-model`. |
| `--temperature-model <path>` | User-trained CatBoost temperature-model `.cbm` file; must be supplied together with `--phase-model`. |
| `--gnn-model <path>` | Joint GNN checkpoint `.pt` file; selects GNN inference instead of CatBoost. Cannot be combined with `--phase-model` or `--temperature-model`. |
| `--threshold <float>` | Probability threshold for CatBoost phase decisions (default: `0.5`). |

## Output CSV columns

The exported CSV opens directly in Excel, pandas or R:

| Column pattern | Meaning |
|---|---|
| `ID` | Zero-based row position in the input, **not** the input file's `ID` column; other input columns are not copied (use the web app's Batch predictions tab to preserve input IDs) |
| `SMILES` | Input molecular structure in SMILES format |
| `predicted_phase_sequence` | Reconstructed transition sequence on heating in °C (e.g. `Cr 28.29 29.64 N 43.23 43.24 is`). Order: melting, then lower bound, phase and upper bound for each mesophase, then clearing. Boundaries are predicted separately and may not coincide. |
| `pred_<Phase>type` | Binary prediction (`True`/`False` or `1`/`0`) indicating whether `<Phase>` is predicted to occur (legacy checkpoints may use class `2` for chiral phases) |
| `prob_<Phase>type` | CatBoost predicted probability (`0.0`–`1.0`) that the molecule exhibits `<Phase>` |
| `pos_conf_<Phase>type` | GNN positive-class probability (`0.0`–`1.0`) summed over positive classes |
| `conf_<Phase>type` | GNN softmax confidence (`0.0`–`1.0`) in the winning class |
| `pred_Melting`, `pred_Clearing` | Predicted melting (`Cr` → mesophase or isotropic liquid) and clearing (mesophase → `is`) temperatures in °C |
| `pred_<Phase>m`, `pred_<Phase>p` | Predicted lower (`m`) and upper (`p`) transition temperatures in °C for `<Phase>` |

When both the achiral (`X`) and chiral (`X*`) targets are predicted positive for the same phase family, `format_phase_sequence` keeps the label with the higher positive probability (breaking exact ties in favour of the achiral label).

## Phase and temperature target vocabulary

LC-QSPR predicts **17 liquid-crystal phase targets** and **26 transition-temperature targets**:

- **Unstarred mesophases (12):** `N` (nematic), `A` (smectic A), `B`, `C`, `E`, `F`, `G`, `H`, `I`, `J`, `Dh` (hexagonal discotic) and `BP` (blue phase, which occurs in chiral systems).
- **Starred chiral mesophases (5):** `N*`, `C*`, `E*`, `F*` and `I*`.
- **Bounding thermodynamic states:** `Cr` (crystal) and `is` (isotropic liquid).
- **Temperature targets (26):** `Melting`, `Clearing`, plus lower (`<Phase>m`) and upper (`<Phase>p`) bounds for each of the 12 unstarred phase symbols. Chiral (`*`) phase intervals displayed in reconstructed sequences use the corresponding achiral phase temperature target.
