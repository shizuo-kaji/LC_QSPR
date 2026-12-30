# Migration map from `LC_QSPR.ipynb`

| Historical section | Package implementation | Reader-facing notebook |
|---|---|---|
| Environment and shared settings | `pyproject.toml`, `lc_qspr.constants` | All notebooks |
| Cross-validation splitting | `lc_qspr.evaluation.cross_validation_splits` | 02, 03, 04 and 05 |
| Classification and temperature summaries | `lc_qspr.evaluation` | 02, 03, 04, 05 and 06 |
| Phase-sequence reconstruction | `lc_qspr.phases.format_phase_sequence` | 00 |
| Descriptor catalogue and physical families | `lc_qspr.descriptors.descriptor_families` | 01, 02, 03 and 06 |
| Mordred calculation | `lc_qspr.descriptors.calculate_descriptors`; `lc_qspr.preprocessing.add_mordred_descriptors` | 00 and 01 |
| Raw `Phases` parser | `lc_qspr.preprocessing.parse_phase_table` | 01 |
| Chiral-phase separation | `lc_qspr.preprocessing.separate_chiral_phases` | 01–05 |
| Duplicate, size, flag and temperature filters | `lc_qspr.preprocessing.filter_training_table` | 01 and 05 |
| CSV and Parquet input/output | `lc_qspr.preprocessing.read_table`, `write_table` | 01–05 |
| Distributed or user-trained CatBoost inference | `lc_qspr.prediction.CatBoostPredictor`; `predict_smiles` with explicit model paths | 00 and 05 |
| CatBoost phase CV training | `lc_qspr.catboost_training.train_catboost_phases` | 02 |
| CatBoost temperature CV training | `lc_qspr.catboost_training.train_catboost_temperatures` | 02 |
| CatBoost model persistence and OOF tables | `lc_qspr.catboost_training` result objects and model paths | 02 |
| CatBoost feature importance | `lc_qspr.catboost_training.catboost_feature_importance` | 02 |
| SHAP interpretation | `lc_qspr.catboost_training.catboost_shap_values` | 02 |
| LightGBM progress and custom metrics | `lc_qspr.lightgbm_training` | 03 |
| LightGBM phase CV training | `lc_qspr.lightgbm_training.train_lightgbm_phases` | 03 |
| LightGBM temperature CV training | `lc_qspr.lightgbm_training.train_lightgbm_temperatures` | 03 |
| LightGBM fold-wise importance and learning curves | `lc_qspr.lightgbm_training`; `lc_qspr.plotting.plot_lightgbm_histories` | 03 |
| Optuna LightGBM tuning | `lc_qspr.tuning` | 03 |
| Atom and bond featurisation | `lc_qspr.gnn.atom_features`, `bond_features`, `smiles_to_graph` | 00, 04 and 05 |
| PyG in-memory dataset | `lc_qspr.gnn.LiquidCrystalGraphDataset` | 04 and 05 |
| GATv2Conv, NNConv and edge-aware GPSConv models, with optional simple-graph Laplacian PE, size-aware/sum pooling and residual connections | `lc_qspr.gnn.GNN` | 04 |
| Focal loss and epoch loops | `lc_qspr.gnn.FocalLoss`, `run_gnn_epoch` | 04 |
| Joint, classification-only and regression-only GNN training | `lc_qspr.gnn.train_gnn_cross_validation` with `mode` | 04 |
| GNN metrics, OOF prediction and learning curves | `lc_qspr.gnn.predict_gnn_loader`; `lc_qspr.plotting.plot_gnn_histories` | 04 and 05 |
| Portable and legacy GNN checkpoints | `lc_qspr.gnn.save_gnn`, `load_gnn` | 00, 04 and 05 |
| Distributed or user-trained GNN inference | `lc_qspr.gnn.predict_gnn_smiles` with an explicit checkpoint path | 00 |
| Combining phase and temperature models | `lc_qspr.evaluation.combine_phase_and_temperature_results` | 06 |
| Mann–Whitney descriptor screening | `lc_qspr.statistics.mann_whitney_descriptors` | 06 |
| Descriptor boxplots | `lc_qspr.statistics.plot_descriptor_boxplots` | 06 |

The historical `ProgressParallel` helper is represented by the `n_jobs` and
`show_progress` controls on the bounded descriptor API. The historical GNN loops depended on global
model, optimiser and scheduler variables; their behaviour is preserved by
explicit function arguments. The unused third GNN output head has been removed
for newly trained models, whilst the loader continues to accept the distributed
three-head checkpoint.
