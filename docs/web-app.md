# Interactive Phase Explorer

The LC-QSPR phase explorer is a Streamlit web application for editing molecular structures interactively, inspecting predicted liquid-crystal mesophases and transition temperatures, and screening SMILES lists without writing Python.

- **Hosted application:** [https://lc-qspr.streamlit.app/](https://lc-qspr.streamlit.app/)
- **Source files:** `demo/streamlit_app.py`, `demo/style.css`, `demo/requirements.txt`

## Running locally

The web application uses Python 3.14 for the Ketcher molecular editor. From the repository root:

```bash
python -m pip install -e ".[demo,gnn]"
python -m streamlit run demo/streamlit_app.py
```

By default, the app loads the bundled checkpoints in `models/`. To point to compatible custom checkpoints, set `LC_QSPR_MODEL_DIR` or override individual files with `LC_QSPR_GNN_MODEL`, `LC_QSPR_PHASE_MODEL` and `LC_QSPR_TEMPERATURE_MODEL`.

## Single-molecule workflow

1. **Set a reference baseline:** Paste a valid SMILES string into **Reference SMILES** and select **Load reference**, or start with the supplied 5CB structure ([5CB in PubChem](https://pubchem.ncbi.nlm.nih.gov/compound/92319)).
2. **Edit the structure:** Choose an element and click an atom to replace it, or drag a bond from a chain end to extend it. Predictions update automatically for the last valid structure exported by the editor.
3. **Load presets:** Use the **5CB–8CB** buttons to step along the cyanobiphenyl homologous series one methylene group at a time, or open **More examples** to load other families (Schiff base, chiral cyanobiphenyl dopant, alkoxybiphenyl, aromatic ester and 3,4-difluoroterphenyl).
4. **Compare models:** Switch between **GATv2 GNN** (default; molecular atom-and-bond graph) and **CatBoost** (1,613 2D Mordred descriptors). **Use edited structure as reference** pins the depicted structure as the baseline for subsequent `ΔT = edited − reference` comparisons. **Restore reference** discards edits in the sketcher.

### Reading the prediction cards

- **Grouped phase sequence:** Each sequence is displayed as `Cr → [lower Phase upper] → is` in °C. Hover over or focus any phase badge to view its physical description, exact predicted bounds and model probability. Open **Phase guide** in the header for the glossary covering `Cr`, `is` and all 17 liquid-crystal phase symbols.
- **Shared-axis temperature bar:** The edited and reference bars share the same °C axis so melting (`Tm`), clearing (`Tc`) and mesophase intervals can be compared directly. When predicted clearing falls below melting, the crystal and isotropic zones do not overlap and a `Clearing < melting` badge is shown.
- **Temperature span (`Clearing − Melting`):** The span is labelled as a **Mesophase range** only when at least one mesophase is predicted and `Clearing > Melting`; otherwise it is labelled `Clearing − Melting` with a qualifier (`no mesophase predicted`, `clearing below melting` or `undefined`).
- **Phase probabilities across all 17 targets:** Expand the full-width table beneath the editor and results columns to inspect per-target probabilities, horizontal bars and percentage-point shifts (`pp`). Both models mark a phase as **Active** at a 50% threshold; targets are scored independently and do not sum to 100%. When both the achiral (`X`) and chiral (`X*`) targets reach 50% for the same phase family, the label with the higher probability appears in the sequence and the secondary target is marked **Also ≥ 50%**.
- **Molecular properties and model cautions:**
  - *Training-size domain:* Molecules with fewer than 12 carbon plus nitrogen atoms fall outside the training size range; a caution is shown under the editor and in the batch summary.
  - *Stereochemistry:* CatBoost's 2D Mordred descriptors do not encode stereochemistry, so wedge/hash and `E`/`Z` edits do not change its predictions. GATv2 GNN reads RDKit's CW/CCW tags rather than `R`/`S` labels, so differences between enantiomers are not physically meaningful. Chiral (`*`) phase temperature bounds are estimated from the corresponding achiral phase temperature target. Enhanced stereochemistry groups (`AND`/`OR` mixtures) are rejected with an explicit error message.
  - *Physical consistency:* Non-finite values, temperatures below absolute zero (`−273.15 °C`), `Clearing < Melting` and reversed phase intervals (`lower > upper`) are flagged directly on the prediction card.

## Batch predictions workflow

Open the **Batch predictions** tab to screen multiple molecules at once, or click **Load sample batch** to test five example molecules without uploading a file (replaces any active upload).

Accepted UTF-8 file formats (maximum size 2 MB):

| Format | Structure | Notes |
|---|---|---|
| `.csv` | Comma-separated table with one `SMILES` column and an optional `ID` column (case-insensitive headers), or a single headerless column of SMILES | Blank CSV lines are ignored as separators. Semicolon- or tab-separated files with a `SMILES` header and duplicate `ID`/`SMILES` headers are rejected with a clear message. |
| `.smi` | One SMILES per line with an optional whitespace-separated identifier | Complete CXSMILES `\|...\|` blocks are preserved as part of the structure; malformed blocks remain in `SMILES` and are flagged as row errors. |
| `.txt` | One SMILES per line | Blank lines are ignored. |

Select **Predict list** to run inference and **Download results (CSV)** to export a UTF-8 CSV (with BOM for spreadsheet compatibility). Duplicate canonical structures are predicted once for speed while every input row, identifier and row order is preserved. The summary strip reports the model, valid prediction count, number of predicted mesogens (valid rows with finite melting/clearing temperatures and at least one mesophase) and input errors.

## Deployment on Streamlit Community Cloud

Streamlit Community Cloud deploys `demo/streamlit_app.py` directly from the `main` branch using Python 3.14 and `demo/requirements.txt` (which installs CPU PyTorch on Linux and LC-QSPR in editable mode).

- Pushing changes to `main` updates the hosted checkout automatically on Streamlit Community Cloud (reboots are only needed if dependencies in `demo/requirements.txt` or `pyproject.toml` change, or if a cached process needs clearing manually in the Cloud dashboard).
- Internally, `prediction_revision` tracks the modification times of `demo/streamlit_app.py`, `src/lc_qspr/*.py`, `src/lc_qspr/data/*.csv` and the configured model files, so both cached CatBoost/GNN model resources and session prediction caches refresh automatically whenever code, descriptor tables or weights change.
