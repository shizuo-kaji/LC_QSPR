# Python Interface

All reusable inference, preprocessing, training, evaluation and descriptor utilities live in `src/lc_qspr/`.

## 1. Inference with bundled or custom models

```python
from lc_qspr import predict_smiles
from lc_qspr.gnn import predict_gnn_smiles

smiles_list = [
    "CCCCCCCCCC1=CC=C(C=C1)C2=CC=CC=C2",
]

# CatBoost prediction (uses bundled models in models/ by default)
cb_pred = predict_smiles(smiles_list)
print(cb_pred[["SMILES", "predicted_phase_sequence"]])

# GNN prediction (explicitly pass the bundled GATv2Conv checkpoint)
gnn_pred = predict_gnn_smiles(smiles_list, "models/GATv2Conv_phase_temp_cv0.pt")
print(gnn_pred[["SMILES", "predicted_phase_sequence"]])
```

To run checkpoints from your own training run without overwriting `models/`:

```python
custom_cb = predict_smiles(
    smiles_list,
    phase_model="results/my_run/phase.cbm",
    temperature_model="results/my_run/temperature.cbm",
)

custom_gnn = predict_gnn_smiles(
    smiles_list,
    checkpoint="results/my_run/GNN_joint_cv0.pt",
)
```

For repeated inference (such as interactive apps or chunked batch screening), load a GNN once with `load_gnn(path, map_location="cpu").eval()` and pass the loaded `GNN` instance directly as the `checkpoint` argument to `predict_gnn_smiles`. For CatBoost, instantiate `CatBoostPredictor(phase_model, temperature_model)` once and call `.predict(smiles_list)`.

## 2. Preparing a dataset from SMILES and phase strings

```python
from lc_qspr.preprocessing import (
    add_mordred_descriptors,
    filter_training_table,
    parse_phase_table,
    read_table,
    separate_chiral_phases,
    write_table,
)

raw = read_table("examples/data/sample.csv")
parsed, report = parse_phase_table(raw)
described = add_mordred_descriptors(parsed)
separated, chiral_phases = separate_chiral_phases(described)
training_table = filter_training_table(
    separated,
    minimum_nitrogen_and_carbon=12,
)
write_table(training_table, "results/prepared_sample.csv")  # .parquet requires pyarrow (notebook extra)
```

## 3. Cross-validated model training

Training helpers take explicit feature lists, target names and fold splits rather than relying on global notebook state:

```python
from lc_qspr import PHASE_TARGETS, model_descriptor_names
from lc_qspr.catboost_training import CatBoostConfig, train_catboost_phases
from lc_qspr.evaluation import cross_validation_splits

feature_names = model_descriptor_names()
phase_targets = [target for target in PHASE_TARGETS if target in training_table.columns]

splits = cross_validation_splits(
    training_table,
    phase_targets,
    mode="classification",
    n_splits=5,
)
result = train_catboost_phases(
    training_table,
    feature_names,
    phase_targets,
    splits,
    config=CatBoostConfig(iterations=5000),
)
```

Five-fold cross-validation requires a full dataset rather than the five-row demonstration table in `examples/data/sample.csv`.

Equivalent APIs are provided in `lc_qspr.lightgbm_training` and `lc_qspr.gnn` (`train_gnn_cross_validation`, supporting `classification`, `regression` and joint `both` modes). See [notebooks.md](notebooks.md) for complete worked examples.

## 4. Descriptor catalogue and physical families

`mordred_descriptors.csv` (grouping descriptors into `Shape`, `Electric` and `Flexible` physical families) and `varnames.csv` (the exact 1,613 descriptors expected by the bundled CatBoost models) are packaged under `src/lc_qspr/data/`:

```python
from lc_qspr import descriptor_catalogue, model_descriptor_names
from lc_qspr.descriptors import descriptor_families

catalogue = descriptor_catalogue()
families = descriptor_families()          # "All", "Shape", "Electric", "Flexible", etc.
descriptor_names = model_descriptor_names()
```

## 5. Helper utilities used by the web app

- `lc_qspr.phases`: `PHASE_INFO`, `extract_phase_probabilities`, `extract_phase_bounds`, `extract_phase_transitions`, `find_dual_positive_phases`, `prediction_warnings`, `format_phase_sequence`.
- `lc_qspr.structures`: `molecule_from_smiles`, `molecule_summary`, `carbon_and_nitrogen_count`, `differs_only_in_stereochemistry`, `changed_substructure`, `structure_svg`.
- `lc_qspr.analogues`: `DESIGN_GOALS`, `EDIT_CATEGORIES`, `StructuralEdit`, `RankedEdit`, `propose_structural_edits`, `evaluate_and_rank_edits`, `summarise_goal_insight`.
- `lc_qspr.batch`: `read_smiles_list`, `predict_smiles_list`.
