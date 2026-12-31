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
2. **Edit the structure:** Choose an element and click an atom to replace it, or drag a bond from a chain end to extend it. Predictions update automatically for the last valid structure exported by the editor. Toggle **Live update** off during multi-step ring drawing to apply edits manually inside the editor.
3. **Load presets, paste candidates or step back:** Use the **5CB–8CB** buttons to step along the cyanobiphenyl homologous series one methylene group at a time, open **More examples** to load other families (Schiff base, chiral cyanobiphenyl dopant, alkoxybiphenyl, aromatic ester and 3,4-difluoroterphenyl), or use **Paste SMILES** to compare a candidate molecule without overwriting your pinned reference. Use **Step back** or the **Trail** chips below the editor to revisit recent structures.
4. **Compare models:** Switch between **GATv2 GNN** (default; molecular atom-and-bond graph) and **CatBoost** (1,613 2D Mordred descriptors). When a structure is edited and an approximate unmatched region is found by maximum common substructure (MCS), the **Edited** 2D thumbnail highlights that region softly (note that pure deletions and mid-molecule insertions may leave it unhighlighted or include adjacent retained atoms). **Use edited structure as reference** pins the depicted structure as the baseline for subsequent `ΔT = edited − reference` comparisons. **Restore reference** discards edits in the sketcher.

### Guided structural edits (forward and goal-directed design)

Directly beneath the compact **Predicted transitions** card in the right-hand column, the **Guided structural edits** panel automatically proposes chemically realistic one-step analogues of single-component molecules across four regions (**Side chain**, **Substituents**, **Ring core** and **Linker**), scores all candidates in a single batched pass with the active model, and shows approximate diff highlights on each mini 2D depiction. Multi-component inputs (such as salts or mixtures) disable suggestions so counterions and co-components are never silently dropped:

- **Forward exploration (`All edits`):** Browse proposed edits by molecular region to see how each modification shifts `Tm`, `Tc`, `Clearing − Melting` and the predicted phase sequence. Hover over any region badge for a physical-organic rationale.
- **Inverse / goal-directed ranking:** Choose **Widen range**, **Lower Tm ↓**, **Raise Tc ↑**, **Nematic ↑** or **Smectic ↑** to rank edits that move the prediction toward that target and read the concise insight banner above the cards.
- **Iterative design loop:** Click **Apply edit** on any card to load that analogue directly into the editor (keeping your original reference pinned) and immediately generate the next round of one-step edits.

### Reading the prediction card

- **Unified baseline and comparison view:** On initial load (matching the pinned reference), the card avoids duplicating the 2D depiction and shows a single phase sequence, temperature bar, three-column metric strip (**Melting**, **Clearing** and **Mesophase range** / **Clearing − Melting**) and compact notable-phase chips displaying probability and predicted `low–high °C` bounds. Once the structure is edited, compact side-by-side thumbnails (**Edited** — with approximate MCS diff highlighting when non-empty — and **Reference**) and aligned **Edited**/**Ref** bars appear on one shared °C axis.
- **Grouped phase sequence:** Each sequence is displayed as `Cr → [lower Phase upper] → is` in °C. Hover over or focus any phase badge to view its physical description, exact predicted bounds and model probability. Open **Phase guide** in the header for the glossary covering `Cr`, `is` and all 17 liquid-crystal phase symbols.
- **Shared-axis temperature bar:** The edited and reference bars share the same °C axis and single tick scale so melting (`Tm`), clearing (`Tc`) and mesophase intervals can be compared directly. When predicted clearing falls below melting, the crystal and isotropic zones do not overlap and a `Clearing < melting` badge is shown.
- **Temperature span (`Clearing − Melting`):** The span is labelled as a **Mesophase range** only when at least one mesophase is predicted and `Clearing > Melting`; otherwise it is labelled `Clearing − Melting` with a qualifier (`no mesophase predicted`, `clearing below melting` or `undefined`).
- **All 17 phases (inline breakdown):** Click **All 17 phases ▾** at the bottom of the **Predicted transitions** card to expand a compact table sorted by probability descending, with horizontal bars (including a 50% threshold tick), percentage-point shifts (`pp`) when edited, and predicted **Low °C** (`Xm`) and **High °C** (`Xp`) bounds for every target. Both models mark a phase as **Active** at a 50% threshold; targets are scored independently and do not sum to 100%. Chiral (`*`) targets share their achiral family's temperature bounds (marked `*`), and reversed predicted intervals (`low > high`) are flagged with `⇄` and explanatory tooltips. When both the achiral (`X`) and chiral (`X*`) targets reach 50% for the same phase family, the label with the higher probability appears in the sequence and the secondary target is marked **Also ≥ 50%**.
- **Molecular properties and model cautions:**
  - *Training-size domain:* Molecules with fewer than 12 carbon plus nitrogen atoms fall outside the training size range; a caution is shown under the editor and in the batch summary.
  - *Stereochemistry:* CatBoost's 2D Mordred descriptors do not encode stereochemistry, so wedge/hash and `E`/`Z` edits do not change its predictions. GATv2 GNN reads RDKit's CW/CCW tags rather than `R`/`S` labels, so differences between enantiomers are not physically meaningful. Chiral (`*`) phase temperature bounds are estimated from the corresponding achiral phase temperature target. Enhanced stereochemistry groups (`AND`/`OR` mixtures) are rejected with an explicit error message.
  - *Physical consistency:* Non-finite values, temperatures below absolute zero (`−273.15 °C`), `Clearing < Melting` and reversed phase intervals (`lower > upper`) are flagged directly on the prediction card, labelled separately as **Edited** and **Reference** when comparing two structures.

## Batch predictions workflow

Open the **Batch predictions** tab to screen multiple molecules at once, or click **Load sample batch** to test five example molecules without uploading a file (replaces any active upload).

Accepted UTF-8 file formats (maximum size 2 MB):

| Format | Structure | Notes |
|---|---|---|
| `.csv` | Comma-separated table with one `SMILES` column and an optional `ID` column (case-insensitive headers), or a single headerless column of SMILES | Blank CSV lines are ignored as separators. Semicolon- or tab-separated files with a `SMILES` header and duplicate `ID`/`SMILES` headers are rejected with a clear message. |
| `.smi` | One SMILES per line with an optional whitespace-separated identifier | Complete CXSMILES `\|...\|` blocks are preserved as part of the structure; malformed blocks remain in `SMILES` and are flagged as row errors. |
| `.txt` | One SMILES per line | Blank lines are ignored. |

Select **Predict list** to run inference and **Download results (CSV)** to export a UTF-8 CSV (with BOM for spreadsheet compatibility). Duplicate canonical structures are predicted once for speed while every input row, identifier and row order is preserved. The summary strip reports the model, valid prediction count, number of predicted mesogens (valid rows with finite melting/clearing temperatures and at least one mesophase) and input errors.

## Citation and acknowledgments

A discreet footer at the bottom of the application lists the primary references (expandable via **Citations & BibTeX ▾** with copyable BibTeX entries) alongside the licence and a brief acknowledgment.

## Deployment on Streamlit Community Cloud

Streamlit Community Cloud deploys `demo/streamlit_app.py` directly from the `main` branch using Python 3.14 and `demo/requirements.txt` (which installs CPU PyTorch on Linux and LC-QSPR in editable mode).

- Pushing changes to `main` updates the hosted checkout automatically on Streamlit Community Cloud (reboots are only needed if dependencies in `demo/requirements.txt` or `pyproject.toml` change, or if a cached process needs clearing manually in the Cloud dashboard).
- Internally, `prediction_revision` tracks the modification times of `demo/streamlit_app.py`, `src/lc_qspr/*.py`, `src/lc_qspr/data/*.csv` and the configured model files, so both cached CatBoost/GNN model resources and session prediction caches refresh automatically whenever code, descriptor tables or weights change.
