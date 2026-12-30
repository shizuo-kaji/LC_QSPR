"""Interactive liquid-crystal structure editing and phase prediction."""

import math
import os
from functools import partial
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from rdkit import Chem
from streamlit_ketcher_editor import st_ketcher

from lc_qspr.batch import predict_smiles_list, read_smiles_list
from lc_qspr.constants import CHIRAL_PHASE_TYPES
from lc_qspr.phases import (
    PHASE_INFO,
    extract_phase_probabilities,
    extract_phase_transitions,
    find_dual_positive_phases,
    prediction_warnings,
)
from lc_qspr.prediction import CatBoostPredictor
from lc_qspr.structures import (
    carbon_and_nitrogen_count,
    differs_only_in_stereochemistry,
    molecule_from_smiles,
    molecule_summary,
    structure_svg,
)


APP_DIR = Path(__file__).resolve().parent
SOURCE_DIR = APP_DIR.parent / "src"
# Streamlit watches imported modules outside the entry point's directory via PYTHONPATH.
python_path = os.environ.get("PYTHONPATH", "")
if str(SOURCE_DIR) not in python_path.split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(SOURCE_DIR), python_path)))

MODEL_DIR = Path(os.environ.get("LC_QSPR_MODEL_DIR", APP_DIR.parent / "models"))
MIN_TRAINING_CN = 12
MODELS = {
    "GATv2 GNN": (
        Path(os.environ.get(
            "LC_QSPR_GNN_MODEL", MODEL_DIR / "GATv2Conv_phase_temp_cv0.pt"
        )),
    ),
    "CatBoost": (
        Path(os.environ.get("LC_QSPR_PHASE_MODEL", MODEL_DIR / "CatBoost_phase.cbm")),
        Path(os.environ.get(
            "LC_QSPR_TEMPERATURE_MODEL", MODEL_DIR / "CatBoost_temperature_7000epochs.cbm"
        )),
    ),
}
MODEL_DESCRIPTIONS = {
    "GATv2 GNN": "Graph attention network · atom & bond topology",
    "CatBoost": "Gradient-boosted trees · 1,613 2D Mordred descriptors",
}
HOMOLOGUES = {
    f"{length}CB": "C" * length + "c1ccc(-c2ccc(C#N)cc2)cc1" for length in range(5, 9)
}
HOMOLOGUE_HELP = {
    "5CB": "4-Pentyl-4'-cyanobiphenyl — room-temperature nematic reference mesogen.",
    "6CB": "4-Hexyl-4'-cyanobiphenyl — nematic cyanobiphenyl homologue (+1 CH₂).",
    "7CB": "4-Heptyl-4'-cyanobiphenyl — nematic cyanobiphenyl homologue (+2 CH₂).",
    "8CB": "4-Octyl-4'-cyanobiphenyl — exhibits both smectic A and nematic phases (+3 CH₂).",
}
CURATED_EXAMPLES = (
    (
        "MBBA — Schiff-base nematic",
        "CCCCc1ccc(/N=C/c2ccc(OC)cc2)cc1",
        "Classic room-temperature nematic Schiff base (N-(4-methoxybenzylidene)-4-butylaniline).",
    ),
    (
        "CB15 — chiral cyanobiphenyl dopant",
        "CC[C@H](C)Cc1ccc(-c2ccc(C#N)cc2)cc1",
        "(S)-2-Methylbutyl cyanobiphenyl chiral dopant with an assigned stereocentre (isotropic liquid at room temperature).",
    ),
    (
        "Alkoxybiphenyl — smectic biphenyl",
        "CCCCCCc1ccc(-c2ccc(OCCCC)cc2)cc1",
        "Hexyl-butoxybiphenyl example favouring layered smectic order.",
    ),
    (
        "Phenyl benzoate — aromatic ester",
        "CCCCCCc1ccc(C(=O)Oc2ccc(OC)cc2)cc1",
        "Rod-like aromatic ester core linked by a central carboxylate group.",
    ),
    (
        "Fluoro-terphenyl — 3,4-difluoroterphenyl",
        "CCCCCc1ccc(-c2ccc(-c3ccc(F)c(F)c3)cc2)cc1",
        "Three-ring terphenyl bearing one terminal and one lateral fluorine substituent.",
    ),
)
SAMPLE_BATCH_NAME = "lc-qspr-sample.csv"
SAMPLE_BATCH_BYTES = (
    "ID,SMILES\n"
    f"5CB,{HOMOLOGUES['5CB']}\n"
    f"8CB,{HOMOLOGUES['8CB']}\n"
    "CB15,CC[C@H](C)Cc1ccc(-c2ccc(C#N)cc2)cc1\n"
    "Acetylfluorene_1,CCCCCCCCCC1C=C3C(=CC=1)C2C(=CC(=CC=2)C(=O)C)C3\n"
    "Alkoxybiphenyl_1,CCCCCC1C=CC(=CC=1)C2C=CC(OCCCC)=CC=2\n"
).encode("utf-8")


def _attr(text: str) -> str:
    return escape(text, quote=True)


def _fmt_temp(value: float, digits: int = 1, unit: bool = True) -> str:
    if not math.isfinite(value):
        return "N/A"
    suffix = " °C" if unit else ""
    return f"{value:.{digits}f}{suffix}"


def _stereochemistry_note(model: str) -> str:
    if model == "CatBoost":
        return (
            "CatBoost 2D descriptors do not encode stereochemistry; "
            "wedge/hash and E/Z changes do not alter its predictions."
        )
    return (
        "GATv2 uses RDKit stereochemical tags (CW/CCW, not R/S labels) as input; "
        "differences between enantiomers are not physically meaningful."
    )


def prediction_revision(paths):
    # Streamlit's function cache does not track imported code, package data or weights.
    package = SOURCE_DIR / "lc_qspr"
    files = [
        Path(__file__), *sorted(package.rglob("*.py")),
        *sorted((package / "data").glob("*.csv")), *paths,
    ]
    return tuple((str(path), path.stat().st_mtime_ns if path.is_file() else None) for path in files)


@st.cache_resource(show_spinner=False, max_entries=2)
def catboost_models(phase_path, temperature_path, revision):
    return CatBoostPredictor(phase_path, temperature_path)


@st.cache_resource(show_spinner=False, max_entries=2)
def gnn_model(checkpoint_path, revision):
    from lc_qspr.gnn import load_gnn

    return load_gnn(checkpoint_path, map_location="cpu").eval()


def predict_molecules(smiles, model, paths, revision):
    if model == "GATv2 GNN":
        from lc_qspr.gnn import predict_gnn_smiles

        return predict_gnn_smiles(smiles, gnn_model(paths[0], revision), device="cpu")
    return catboost_models(*paths, revision).predict(smiles)


@st.cache_data(scope="session", max_entries=64, show_spinner=False)
def prediction(smiles, model, paths, revision):
    row = predict_molecules([smiles], model, paths, revision).iloc[0]
    row_dict = row.to_dict()
    melting = float(row["pred_Melting"])
    clearing = float(row["pred_Clearing"])
    transitions = tuple(extract_phase_transitions(row_dict))
    window = clearing - melting if math.isfinite(melting) and math.isfinite(clearing) else float("nan")
    return {
        "sequence": str(row["predicted_phase_sequence"]),
        "Melting": melting,
        "Clearing": clearing,
        "window": window,
        "transitions": transitions,
        "probabilities": extract_phase_probabilities(row_dict),
        "active_phases": tuple(label for _, label, _ in transitions),
        "dual_positives": tuple(find_dual_positive_phases(row_dict)),
        "warnings": tuple(prediction_warnings(melting, clearing, transitions)),
    }


def open_sketch(smiles):
    # Ketcher reads its initial molecule on mount. Preserve its undo history
    # on model switches and replace the editor only when loading a structure.
    st.session_state.editor_seed = smiles
    st.session_state.editor_revision += 1


def pin_reference(smiles):
    st.session_state.reference = smiles
    st.session_state.reference_input = smiles
    st.session_state.input_error = ""


def load_reference():
    try:
        molecule = molecule_from_smiles(st.session_state.reference_input)
    except ValueError as error:
        st.session_state.input_error = str(error)
        return
    smiles = Chem.MolToSmiles(molecule)
    pin_reference(smiles)
    open_sketch(smiles)


def temperature_axis(*summaries) -> tuple[float, float]:
    """Compute a shared, padded temperature range in °C across one or more predictions."""
    values: list[float] = []
    for summary in summaries:
        if summary is None:
            continue
        for candidate in (summary["Melting"], summary["Clearing"]):
            if math.isfinite(candidate):
                values.append(candidate)
        for lower, _, upper in summary["transitions"]:
            for candidate in (lower, upper):
                if math.isfinite(candidate):
                    values.append(candidate)
    if not values:
        return 0.0, 100.0
    low = min(values)
    high = max(values)
    span = max(high - low, 25.0)
    pad = max(8.0, 0.12 * span)
    centre = 0.5 * (low + high)
    half = 0.5 * span + pad
    return centre - half, centre + half


def _window_display(summary: dict) -> tuple[str, str]:
    """Return ``(label, qualifier)`` for the Clearing − Melting temperature span."""
    window = summary["window"]
    if not math.isfinite(window):
        return "Clearing − Melting", " (undefined)"
    if not summary["active_phases"]:
        return "Clearing − Melting", " (no mesophase predicted)"
    if window <= 0:
        return "Clearing − Melting", " (clearing below melting)"
    return "Mesophase range (Clearing − Melting)", ""


def phase_sequence_html(summary: dict) -> str:
    """Render grouped, tooltip-annotated phase transitions in heating order."""
    melting = summary["Melting"]
    clearing = summary["Clearing"]
    probabilities = summary["probabilities"]
    cr_info = PHASE_INFO["Cr"]
    is_info = PHASE_INFO["is"]

    groups = []
    cr_tip = (
        f"{cr_info.name} (Cr) — {cr_info.description} "
        f"Predicted melting point: {_fmt_temp(melting, digits=2)}."
    )
    groups.append(
        f'<span class="phase-group" role="note" tabindex="0" '
        f'aria-label="{_attr(cr_tip)}" data-tooltip="{_attr(cr_tip)}" '
        f'data-tooltip-align="left">'
        f'<b class="phase phase-solid">Cr</b>'
        f'<span class="temp">{_fmt_temp(melting)}</span>'
        f"</span>"
    )

    for lower, code, upper in summary["transitions"]:
        info = PHASE_INFO.get(code)
        name = info.name if info else code
        category = info.category if info else "smectic"
        description = info.description if info else "Predicted liquid-crystal mesophase."
        prob = probabilities.get(code)
        prob_note = f" Predicted probability: {prob:.0%}." if prob is not None and math.isfinite(prob) else ""
        chiral_bound_note = (
            " Range estimated from the corresponding achiral phase temperature target."
            if code.endswith("*")
            else ""
        )
        tip = (
            f"{name} ({code}) — {description} "
            f"Predicted range: {_fmt_temp(lower, digits=2, unit=False)} to "
            f"{_fmt_temp(upper, digits=2)}.{prob_note}{chiral_bound_note}"
        )
        groups.append(
            f'<span class="phase-group" role="note" tabindex="0" '
            f'aria-label="{_attr(tip)}" data-tooltip="{_attr(tip)}">'
            f'<span class="temp">{_fmt_temp(lower, unit=False)}</span>'
            f'<b class="phase phase-{_attr(category)}">{escape(code)}</b>'
            f'<span class="temp">{_fmt_temp(upper)}</span>'
            f"</span>"
        )

    is_tip = (
        f"{is_info.name} (is) — {is_info.description} "
        f"Predicted clearing point: {_fmt_temp(clearing, digits=2)}."
    )
    groups.append(
        f'<span class="phase-group" role="note" tabindex="0" '
        f'aria-label="{_attr(is_tip)}" data-tooltip="{_attr(is_tip)}" '
        f'data-tooltip-align="right">'
        f'<span class="temp">{_fmt_temp(clearing)}</span>'
        f'<b class="phase phase-isotropic">is</b>'
        f"</span>"
    )

    arrow = '<span class="phase-arrow" aria-hidden="true">→</span>'
    return f'<div class="phase-sequence">{arrow.join(groups)}</div>'


def temperature_bar_html(summary: dict, axis_min: float, axis_max: float) -> str:
    """Render a horizontal phase bar aligned to a shared temperature axis in °C."""
    span = max(axis_max - axis_min, 1e-6)

    def position(temp: float) -> float:
        return max(0.0, min(100.0, (temp - axis_min) / span * 100.0))

    melting = summary["Melting"]
    clearing = summary["Clearing"]
    has_tm = math.isfinite(melting)
    has_tc = math.isfinite(clearing)
    tm_pct = position(melting) if has_tm else None
    tc_pct = position(clearing) if has_tc else None

    segments = []
    if tm_pct is not None and tm_pct > 0.2:
        cr_tip = f"Crystal (Cr): below predicted melting point ({melting:.2f} °C)."
        segments.append(
            f'<div class="temp-zone zone-solid" '
            f'style="left:0%;width:{tm_pct:.2f}%;" '
            f'data-tooltip="{_attr(cr_tip)}" data-tooltip-align="left"></div>'
        )
    if tc_pct is not None:
        # When clearing < melting, start the isotropic zone at max(Tm, Tc)
        # so the interval below melting stays coloured as crystal.
        is_start = max(tm_pct, tc_pct) if tm_pct is not None else tc_pct
        if is_start < 99.8:
            is_tip = f"Isotropic liquid (is): above predicted clearing point ({clearing:.2f} °C)."
            segments.append(
                f'<div class="temp-zone zone-isotropic" '
                f'style="left:{is_start:.2f}%;width:{100.0 - is_start:.2f}%;" '
                f'data-tooltip="{_attr(is_tip)}" data-tooltip-align="right"></div>'
            )

    aria_parts = [f"Melting {_fmt_temp(melting)}"]
    for lower, code, upper in summary["transitions"]:
        aria_parts.append(
            f"{code} {_fmt_temp(lower, unit=False)} to {_fmt_temp(upper)}"
        )
        if not (math.isfinite(lower) and math.isfinite(upper)):
            continue
        info = PHASE_INFO.get(code)
        name = info.name if info else code
        category = info.category if info else "smectic"
        start = position(min(lower, upper))
        end = position(max(lower, upper))
        width = max(end - start, 2.5)
        if start + width > 100.0:
            start = 100.0 - width
        reversed_note = " (reversed interval)" if lower > upper else ""
        tip = f"{name} ({code}): {lower:.2f} to {upper:.2f} °C{reversed_note}."
        segments.append(
            f'<div class="temp-zone zone-{_attr(category)} zone-mesophase" '
            f'style="left:{start:.2f}%;width:{width:.2f}%;" '
            f'data-tooltip="{_attr(tip)}"></div>'
        )
    aria_parts.append(f"clearing {_fmt_temp(clearing)}")

    markers = []
    if tm_pct is not None:
        tm_tip = f"Predicted melting point (Tm): {melting:.2f} °C"
        markers.append(
            f'<div class="temp-marker marker-melting" style="left:{tm_pct:.2f}%;" '
            f'data-tooltip="{_attr(tm_tip)}" data-tooltip-align="left"></div>'
        )
    if tc_pct is not None:
        tc_tip = f"Predicted clearing point (Tc): {clearing:.2f} °C"
        markers.append(
            f'<div class="temp-marker marker-clearing" style="left:{tc_pct:.2f}%;" '
            f'data-tooltip="{_attr(tc_tip)}" data-tooltip-align="right"></div>'
        )

    mid = 0.5 * (axis_min + axis_max)
    note_html = ""
    if has_tm and has_tc and clearing < melting:
        note_tip = (
            "Predicted clearing temperature is below melting "
            "(typical of non-mesogenic or monotropic behaviour)."
        )
        note_html = (
            f'<span class="temp-note" role="note" tabindex="0" '
            f'aria-label="{_attr(note_tip)}" data-tooltip="{_attr(note_tip)}" '
            f'data-tooltip-align="right">Clearing &lt; melting</span>'
        )
    elif not (has_tm and has_tc):
        note_html = '<span class="temp-note">Non-finite temperature</span>'

    return (
        '<div class="temp-bar-wrap">'
        f'<div class="temp-track" role="img" aria-label="{_attr("; ".join(aria_parts))}">'
        f'{"".join(segments)}{"".join(markers)}</div>'
        '<div class="temp-ticks">'
        f'<span>{axis_min:.0f} °C</span>'
        f'<span>{mid:.0f} °C</span>'
        f'<span>{axis_max:.0f} °C</span>'
        "</div>"
        '<div class="temp-bar-footer">'
        '<span class="temp-legend">'
        '<span class="legend-dot marker-dot-m"></span>Tm '
        '<span class="legend-dot marker-dot-c"></span>Tc'
        "</span>"
        f"{note_html}"
        "</div>"
        "</div>"
    )


def molecule_properties_html(
    edited_info: dict[str, object],
    reference_info: dict[str, object],
    is_modified: bool,
    model: str,
) -> str:
    """Render a compact molecular properties strip with hover tooltips."""
    mw = float(edited_info["molecular_weight"])
    mw_delta = mw - float(reference_info["molecular_weight"])
    mw_delta_html = (
        f' <span class="prop-delta">({mw_delta:+.1f})</span>'
        if is_modified and abs(mw_delta) >= 0.05
        else ""
    )
    chiral_count = int(edited_info["chiral_centres"])
    chiral_label = "stereocentre" if chiral_count == 1 else "stereocentres"
    chiral_cls = "prop-pill prop-chiral" if chiral_count > 0 else "prop-pill"
    chiral_tip = (
        f"Assigned tetrahedral stereocentres (from wedge/hash bonds or @/@@ in SMILES). "
        f"{_stereochemistry_note(model)}"
    )
    heavy = int(edited_info["heavy_atoms"])
    rings = int(edited_info["rings"])
    ring_label = "ring" if rings == 1 else "rings"

    return (
        '<div class="mol-props">'
        f'<span class="prop-pill" tabindex="0" data-tooltip="Molecular formula calculated from the sketch." '
        f'data-tooltip-align="left"><strong>{edited_info["formula_html"]}</strong></span>'
        f'<span class="prop-pill" tabindex="0" '
        f'data-tooltip="Average molecular weight in g/mol (signed difference vs reference when modified).">'
        f'MW <strong>{mw:.1f}</strong> g/mol{mw_delta_html}</span>'
        f'<span class="prop-pill" tabindex="0" '
        f'data-tooltip="Number of non-hydrogen atoms in the structure.">'
        f'<strong>{heavy}</strong> heavy atoms</span>'
        f'<span class="prop-pill" tabindex="0" '
        f'data-tooltip="Smallest set of smallest rings (SSSR) in the molecular graph.">'
        f'<strong>{rings}</strong> {ring_label}</span>'
        f'<span class="{chiral_cls}" tabindex="0" '
        f'data-tooltip="{_attr(chiral_tip)}" data-tooltip-align="right">'
        f'<strong>{chiral_count}</strong> {chiral_label}</span>'
        "</div>"
    )


def phase_probability_table_html(
    original: dict,
    modified: dict | None,
    is_modified: bool,
) -> str:
    """Render all 17 LC phase target probabilities with inline horizontal bars."""
    ref_probs = original["probabilities"]
    mod_probs = modified["probabilities"] if modified is not None else None
    ref_active = set(original["active_phases"])
    mod_active = set(modified["active_phases"]) if modified is not None else set()
    active_duals = set(
        modified.get("dual_positives", ()) if modified is not None else original.get("dual_positives", ())
    )

    ordered = sorted(
        CHIRAL_PHASE_TYPES,
        key=lambda code: (
            max(ref_probs.get(code, 0.0), mod_probs.get(code, 0.0) if mod_probs else 0.0),
            ref_probs.get(code, 0.0),
        ),
        reverse=True,
    )

    rows = []
    total_rows = len(ordered)
    for index, code in enumerate(ordered):
        info = PHASE_INFO[code]
        ref_val = max(0.0, min(1.0, float(ref_probs.get(code, 0.0)))) if math.isfinite(ref_probs.get(code, 0.0)) else 0.0
        if mod_probs is not None:
            raw_mod = mod_probs.get(code, 0.0)
            mod_val = max(0.0, min(1.0, float(raw_mod))) if math.isfinite(raw_mod) else 0.0
        else:
            mod_val = None
        primary_val = mod_val if mod_val is not None else ref_val
        active_set = mod_active if modified is not None else ref_active
        is_active = code in active_set
        base_code = code.rstrip("*")
        is_secondary_positive = (not is_active) and (base_code in active_duals)

        tip = f"{info.name} ({code}) — {info.description}"
        if is_active:
            status_html = '<span class="status-badge status-active">Active</span>'
        elif is_secondary_positive:
            dual_tip = (
                "Both the achiral and chiral targets for this phase family reached 50%; "
                "the label with the higher probability is shown in the sequence."
            )
            status_html = (
                f'<span class="status-badge status-secondary" role="note" tabindex="0" '
                f'data-tooltip="{_attr(dual_tip)}" data-tooltip-align="right">Also ≥ 50%</span>'
            )
        else:
            status_html = '<span class="status-muted">—</span>'

        if mod_val is not None and is_modified:
            delta_pp = (mod_val - ref_val) * 100.0
            delta_cls = "delta-pos" if delta_pp >= 1.0 else ("delta-neg" if delta_pp <= -1.0 else "delta-flat")
            delta_html = f'<span class="{delta_cls}">{delta_pp:+.1f} pp</span>'
            compare_cell = (
                f'<td class="num-col">{ref_val * 100:.1f}%</td>'
                f'<td class="num-col">{delta_html}</td>'
            )
        elif mod_val is not None:
            compare_cell = f'<td class="num-col">{ref_val * 100:.1f}%</td>'
        else:
            compare_cell = ""

        row_classes = []
        if is_active:
            row_classes.append("prob-row-active")
        if index >= total_rows - 3:
            row_classes.append("prob-row-last")
        row_class_attr = f' class="{" ".join(row_classes)}"' if row_classes else ""

        rows.append(
            f"<tr{row_class_attr}>"
            f'<td class="phase-col"><span class="phase phase-{_attr(info.category)}" '
            f'role="note" tabindex="0" aria-label="{_attr(tip)}" '
            f'data-tooltip="{_attr(tip)}" data-tooltip-align="left">'
            f"{escape(code)}</span></td>"
            f'<td class="name-col">{escape(info.name)}</td>'
            '<td class="bar-col">'
            '<div class="prob-track">'
            f'<div class="prob-fill fill-{_attr(info.category)}" style="width:{primary_val * 100:.1f}%;"></div>'
            "</div></td>"
            f'<td class="num-col"><strong>{primary_val * 100:.1f}%</strong></td>'
            f"{compare_cell}"
            f'<td class="status-col">{status_html}</td>'
            "</tr>"
        )

    if modified is not None and is_modified:
        headers = (
            '<th>Phase</th><th>Name</th><th>Probability</th>'
            '<th class="num-col">Edited</th><th class="num-col">Reference</th>'
            '<th class="num-col">Δ</th><th class="status-col">Status</th>'
        )
    elif modified is not None:
        headers = (
            '<th>Phase</th><th>Name</th><th>Probability</th>'
            '<th class="num-col">Edited</th><th class="num-col">Reference</th>'
            '<th class="status-col">Status</th>'
        )
    else:
        headers = (
            '<th>Phase</th><th>Name</th><th>Probability</th>'
            '<th class="num-col">Reference</th><th class="status-col">Status</th>'
        )

    caption = (
        "A phase is marked Active when its predicted probability reaches 50%. "
        "Each phase is scored independently, so values do not sum to 100%."
    )
    return (
        '<div class="prob-table-wrap">'
        f'<table class="prob-table"><thead><tr>{headers}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
        f'<p class="prob-caption">{escape(caption)}</p>'
        "</div>"
    )


def phase_guide_html() -> str:
    """Render the full phase-symbol glossary inside the header Phase guide popover."""
    rows = []
    for code, info in PHASE_INFO.items():
        rows.append(
            "<tr>"
            f'<td><span class="phase phase-{_attr(info.category)}">{escape(code)}</span></td>'
            f'<td><strong>{escape(info.name)}</strong></td>'
            f"<td>{escape(info.description)}</td>"
            "</tr>"
        )
    return (
        '<div class="guide-body">'
        "<p><strong>Reading a phase sequence</strong></p>"
        '<p class="guide-note">'
        "Each sequence lists phases on heating: <code>Cr → [lower Phase upper] → is</code>. "
        "Melting, clearing and each mesophase lower/upper boundary are predicted separately in °C."
        "</p>"
        '<p class="guide-note">'
        "<strong>Chiral (*) phases:</strong> <code>N*</code>, <code>C*</code>, <code>E*</code>, "
        "<code>F*</code> and <code>I*</code> correspond to chiral molecules. Their temperature "
        "bounds are estimated from the corresponding achiral phase target."
        "</p>"
        '<table class="guide-table">'
        "<thead><tr><th>Symbol</th><th>Phase</th><th>Description</th></tr></thead>"
        f'<tbody>{"".join(rows)}</tbody></table>'
        "</div>"
    )


def batch_summary_html(table: pd.DataFrame, model: str) -> str:
    """Render a compact batch-prediction summary strip without extra st.metric widgets."""
    total = len(table)
    valid_mask = table["error"].eq("")
    valid_count = int(valid_mask.sum())
    error_count = total - valid_count
    valid_rows = table.loc[valid_mask]
    finite_temp_mask = (
        valid_rows["pred_Melting"].map(lambda value: pd.notna(value) and math.isfinite(float(value)))
        & valid_rows["pred_Clearing"].map(lambda value: pd.notna(value) and math.isfinite(float(value)))
    )
    mesogen_count = int(
        valid_rows.loc[finite_temp_mask, "predicted_phase_sequence"]
        .fillna("")
        .map(lambda seq: len(str(seq).split()) > 4)
        .sum()
    )
    small_count = 0
    for smiles in valid_rows["SMILES"]:
        try:
            if carbon_and_nitrogen_count(molecule_from_smiles(str(smiles))) < MIN_TRAINING_CN:
                small_count += 1
        except ValueError:
            pass
    non_finite_count = int((~finite_temp_mask).sum())

    error_cls = "batch-stat batch-stat-error" if error_count > 0 else "batch-stat"
    notes = []
    if small_count:
        notes.append(
            f"{small_count} row(s) have fewer than {MIN_TRAINING_CN} C + N atoms "
            "(outside the training size range)."
        )
    if non_finite_count:
        notes.append(f"{non_finite_count} row(s) returned non-finite temperature predictions.")
    notes_html = (
        f'<p class="batch-note">{escape(" ".join(notes))}</p>' if notes else ""
    )
    return (
        '<div class="batch-summary">'
        '<div class="batch-stat" tabindex="0" '
        'data-tooltip="Model used to generate this batch table." data-tooltip-align="left">'
        f'<span class="stat-label">Model</span><span class="stat-value">{escape(model)}</span></div>'
        '<div class="batch-stat" tabindex="0" '
        'data-tooltip="Rows with valid SMILES that returned a prediction. Duplicate structures are deduplicated during inference.">'
        f'<span class="stat-label">Valid predictions</span>'
        f'<span class="stat-value">{valid_count} / {total}</span></div>'
        '<div class="batch-stat" tabindex="0" '
        'data-tooltip="Valid molecules with finite melting/clearing points and at least one predicted mesophase between crystal (Cr) and isotropic liquid (is).">'
        f'<span class="stat-label">Predicted mesogens</span>'
        f'<span class="stat-value">{mesogen_count}</span></div>'
        f'<div class="{error_cls}" tabindex="0" '
        'data-tooltip="Rows skipped because the SMILES was empty, invalid, had wildcard atoms or unsupported enhanced stereochemistry." '
        'data-tooltip-align="right">'
        f'<span class="stat-label">Input errors</span>'
        f'<span class="stat-value">{error_count}</span></div>'
        "</div>"
        f"{notes_html}"
    )


def show_card_header(title: str, badge: str, secondary: str, accent: bool = False):
    badge_cls = "card-badge card-badge-accent" if accent else "card-badge"
    st.html(
        '<div class="card-header">'
        f'<span class="card-title">{escape(title)}</span>'
        '<span class="card-badges">'
        f'<span class="{badge_cls}">{escape(badge)}</span>'
        f'<span class="card-meta">{secondary}</span>'
        "</span></div>"
    )


def show_reference_summary(original: dict):
    melting = original["Melting"]
    clearing = original["Clearing"]
    window = original["window"]
    _, qualifier = _window_display(original)
    range_label = "Mesophase range" if not qualifier else "Clearing − Melting"
    st.html(
        '<div class="summary-grid">'
        '<div class="summary-item" tabindex="0" '
        'data-tooltip="Predicted crystal-to-mesophase (or liquid) melting temperature." '
        'data-tooltip-align="left">'
        '<span class="summary-label">Melting</span>'
        f'<span class="summary-value">{_fmt_temp(melting)}</span></div>'
        '<div class="summary-item" tabindex="0" '
        'data-tooltip="Predicted mesophase-to-isotropic-liquid clearing temperature.">'
        '<span class="summary-label">Clearing</span>'
        f'<span class="summary-value">{_fmt_temp(clearing)}</span></div>'
        '<div class="summary-item" tabindex="0" '
        'data-tooltip="Difference between predicted clearing and melting temperatures for the reference molecule." '
        'data-tooltip-align="right">'
        f'<span class="summary-label">{escape(range_label)}</span>'
        f'<span class="summary-value">{_fmt_temp(window)}</span></div>'
        "</div>"
    )


def show_predictions(model, edited, revision):
    reference = st.session_state.reference
    reference_mol = molecule_from_smiles(reference)
    reference_info = molecule_summary(reference_mol)
    current = Chem.MolToSmiles(edited) if edited is not None else None
    is_modified = current is not None and current != reference
    with st.spinner("Predicting transitions…"):
        try:
            original = prediction(reference, model, MODELS[model], revision)
            modified = prediction(current, model, MODELS[model], revision) if current else None
        except FileNotFoundError as error:
            st.error(f"Could not load the {model} weights. Check the configured model paths. {error}")
            return None
        except (ImportError, RuntimeError, ValueError, OSError) as error:
            st.error(f"{model} prediction could not be completed. {error}")
            return None

    axis_min, axis_max = temperature_axis(original, modified)

    if modified is not None:
        n_phases = len(modified["active_phases"])
        phase_count_label = (
            "No mesophase predicted"
            if n_phases == 0
            else "1 predicted mesophase"
            if n_phases == 1
            else f"{n_phases} predicted mesophases"
        )
        with st.container(border=True, key="edited_prediction"):
            show_card_header(
                "Edited structure",
                "Modified" if is_modified else "Matches reference",
                escape(phase_count_label),
                accent=is_modified,
            )
            st.image(structure_svg(edited), width="stretch")
            st.html(
                phase_sequence_html(modified)
                + temperature_bar_html(modified, axis_min, axis_max)
            )
            metric_help = {
                "Melting": (
                    "Predicted melting temperature (Cr → mesophase or isotropic liquid). "
                    "The delta is Edited − Reference."
                ),
                "Clearing": (
                    "Predicted clearing temperature (mesophase → isotropic liquid). "
                    "The delta is Edited − Reference."
                ),
            }
            for column, target in zip(st.columns(2), ("Melting", "Clearing")):
                delta = None
                if (
                    is_modified
                    and math.isfinite(modified[target])
                    and math.isfinite(original[target])
                ):
                    delta = f"{modified[target] - original[target]:+.1f} °C"
                column.metric(
                    target,
                    _fmt_temp(modified[target]),
                    delta,
                    delta_color="off",
                    help=metric_help[target],
                )
            window_label, window_qualifier = _window_display(modified)
            window_delta_html = ""
            if (
                is_modified
                and math.isfinite(modified["window"])
                and math.isfinite(original["window"])
            ):
                window_delta_html = (
                    f' <span class="window-delta">'
                    f'({modified["window"] - original["window"]:+.1f} °C vs reference)</span>'
                )
            st.html(
                '<div class="window-row" role="note" tabindex="0" '
                'data-tooltip="Predicted Clearing minus Melting temperature (°C). '
                'Represents a mesophase range only when at least one mesophase is predicted and Clearing > Melting." '
                'data-tooltip-align="left">'
                f'<span class="window-label">{escape(window_label)}{escape(window_qualifier)}</span>'
                f'<span class="window-value">{_fmt_temp(modified["window"])}{window_delta_html}</span>'
                "</div>"
            )
            if modified["warnings"]:
                st.caption("⚠ " + " ".join(modified["warnings"]))

    with st.container(border=True, key="reference_prediction"):
        show_card_header(
            "Reference",
            "Pinned baseline",
            str(reference_info["formula_html"]),
            accent=False,
        )
        st.image(structure_svg(reference_mol), width="stretch")
        st.html(
            phase_sequence_html(original)
            + temperature_bar_html(original, axis_min, axis_max)
        )
        show_reference_summary(original)
        if original["warnings"]:
            st.caption("⚠ " + " ".join(original["warnings"]))

    st.caption(
        "Hover over or focus any phase badge for details. Both bars share the same °C axis "
        "and show the last valid structure received from the editor."
    )
    return original, modified, is_modified


def show_editor(model, revision):
    state = st.session_state
    if "reference" not in state:
        pin_reference(HOMOLOGUES["5CB"])
        state.editor_seed = state.reference
        state.editor_revision = 0

    with st.form("smiles_form", border=False):
        field, submit = st.columns([4, 1], vertical_alignment="bottom")
        field.text_input(
            "Reference SMILES",
            key="reference_input",
            placeholder="e.g. CCCCCc1ccc(-c2ccc(C#N)cc2)cc1 (5CB)",
            help=(
                "Paste any valid SMILES string (including @/@@ stereocentres and E/Z double bonds) "
                "and press Enter or Load reference to set the comparison baseline."
            ),
        )
        submit.form_submit_button(
            "Load reference",
            on_click=load_reference,
            width="stretch",
            help="Canonicalise the SMILES, pin it as the reference baseline and open it in the molecular editor.",
        )
    if state.input_error:
        st.error(state.input_error)

    sketch, results = st.columns([1.35, 1.05], gap="large")
    with sketch:
        st.subheader("Molecule editor")
        st.caption(
            "Choose an element and click an atom to replace it, or drag a bond from a chain end "
            "to extend it. Predictions update automatically for the last valid structure exported "
            "by the editor."
        )
        with st.container(horizontal=True, vertical_alignment="center", key="homologues"):
            st.markdown(
                "**Try a homologue**",
                width="content",
                help="Each cyanobiphenyl in this series adds one CH₂ to the alkyl chain.",
            )
            for name, smiles in HOMOLOGUES.items():
                st.button(
                    name,
                    on_click=open_sketch,
                    args=(smiles,),
                    help=HOMOLOGUE_HELP[name],
                )
            with st.popover(
                "More examples",
                help=(
                    "Load diverse liquid-crystal families (Schiff base, chiral dopant, "
                    "alkoxybiphenyl, aromatic ester, difluoroterphenyl) into the sketcher."
                ),
            ):
                for label, smiles, description in CURATED_EXAMPLES:
                    st.button(
                        label,
                        on_click=open_sketch,
                        args=(smiles,),
                        help=description,
                        width="stretch",
                    )

        raw = st_ketcher(state.editor_seed, height=390, key=f"sketch_{state.editor_revision}")
        try:
            edited = molecule_from_smiles(raw or "")
        except ValueError as error:
            edited = None
            st.warning(str(error))

        reference_mol = molecule_from_smiles(state.reference)
        current = Chem.MolToSmiles(edited) if edited is not None else None
        is_modified = current is not None and current != state.reference

        with st.container(horizontal=True):
            st.button(
                "Restore reference",
                on_click=open_sketch,
                args=(state.reference,),
                help="Discard edits in the sketcher and reload the pinned reference structure.",
            )
            st.button(
                "Use edited structure as reference",
                on_click=pin_reference,
                args=(current,),
                disabled=current is None or current == state.reference,
                help="Pin the depicted edited molecule as the new baseline for ΔT temperature-shift comparisons.",
            )
        if edited is not None:
            edited_summary = molecule_summary(edited)
            st.html(
                molecule_properties_html(
                    edited_summary,
                    molecule_summary(reference_mol),
                    is_modified,
                    model,
                )
            )
            if int(edited_summary["carbon_and_nitrogen"]) < MIN_TRAINING_CN:
                st.caption(
                    f"Outside the size range used for training (at least {MIN_TRAINING_CN} C + N atoms); "
                    "treat this prediction as unreliable."
                )
            if is_modified and differs_only_in_stereochemistry(edited, reference_mol):
                st.caption(_stereochemistry_note(model))
        if current:
            with st.expander("SMILES strings"):
                st.caption("Edited SMILES")
                st.code(current, language=None, wrap_lines=True)
                if is_modified:
                    st.caption("Reference SMILES")
                    st.code(state.reference, language=None, wrap_lines=True)

    with results:
        st.subheader("Predicted transitions")
        probability_context = show_predictions(model, edited, revision)

    if probability_context is not None:
        original, modified, is_modified = probability_context
        with st.expander("Phase probabilities across all 17 targets"):
            st.html(phase_probability_table_html(original, modified, is_modified))


def clear_sample_batch():
    st.session_state.pop("sample_batch", None)
    st.session_state.pop("batch_result", None)


def load_sample_batch():
    state = st.session_state
    state["sample_batch"] = (SAMPLE_BATCH_NAME, SAMPLE_BATCH_BYTES)
    state["upload_revision"] = state.get("upload_revision", 0) + 1
    state.pop("batch_result", None)


def show_batch(model, revision):
    state = st.session_state
    if "upload_revision" not in state:
        state["upload_revision"] = 0

    st.write(
        "Use a UTF-8 CSV with a SMILES column and an optional ID, "
        "or a `.smi` / `.txt` file with one SMILES per line."
    )
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(
            "Load sample batch",
            on_click=load_sample_batch,
            help="Load five example molecules to try batch prediction and CSV export (replaces any uploaded file).",
        )
        with st.expander("Accepted file formats & examples (CSV, SMI, TXT)"):
            st.markdown(
                "**CSV** (`SMILES` column required; `ID` optional, header case-insensitive; blank CSV lines are ignored):\n"
                "```text\nID,SMILES\n5CB,CCCCCc1ccc(-c2ccc(C#N)cc2)cc1\n8CB,CCCCCCCCc1ccc(-c2ccc(C#N)cc2)cc1\n```\n"
                "**Named SMILES (`.smi`)** (optional name after whitespace; CXSMILES `|...|` blocks are kept):\n"
                "```text\nCCCCCc1ccc(-c2ccc(C#N)cc2)cc1 5CB\nCCCCCCCCc1ccc(-c2ccc(C#N)cc2)cc1\t8CB\n```\n"
                "**Plain text (`.txt`)** (one SMILES per line):\n"
                "```text\nCCCCCc1ccc(-c2ccc(C#N)cc2)cc1\nCCCCCCCCc1ccc(-c2ccc(C#N)cc2)cc1\n```"
            )
            st.caption(
                "Maximum file size: 2 MB. Duplicate canonical structures are predicted once "
                "for speed while preserving every input row, identifier and row order."
            )

    upload = st.file_uploader(
        "Upload a SMILES list",
        type=["csv", "smi", "txt"],
        max_upload_size=2,
        key=f"batch_upload_{state['upload_revision']}",
        help=(
            "Upload a comma-separated UTF-8 CSV (with a SMILES column and optional ID), "
            "a named .smi file, or a .txt file with one SMILES per line."
        ),
    )
    if upload is not None:
        state.pop("sample_batch", None)
        source_id = upload.file_id
        source_name = upload.name
        source_bytes = upload.getvalue()
    elif "sample_batch" in state:
        source_name, source_bytes = state["sample_batch"]
        source_id = f"sample:{source_name}"
        with st.container(horizontal=True, vertical_alignment="center"):
            st.info(
                f"Using built-in sample batch (`{source_name}`, 5 molecules). Upload a file to replace it.",
                width="stretch",
            )
            st.button(
                "Clear sample batch",
                on_click=clear_sample_batch,
                help="Remove the built-in sample batch.",
            )
    else:
        state.pop("batch_result", None)
        return

    request = (source_id, model, revision)
    saved_request, table = state.get("batch_result", (None, None))
    if saved_request != request:
        state.pop("batch_result", None)
        table = None

    preview_error = ""
    if table is None:
        try:
            preview = read_smiles_list(source_name, source_bytes)
            st.caption(
                f"Ready: {source_name} · {len(preview)} rows detected · "
                f"click **Predict list** to run {model}."
            )
        except UnicodeDecodeError:
            preview_error = "The file could not be read as UTF-8. Save it as UTF-8 and upload it again."
            st.warning(preview_error)
        except ValueError as error:
            preview_error = str(error)
            st.warning(preview_error)

    if st.button(
        "Predict list",
        type="primary",
        help="Validate every row, deduplicate identical structures and run the selected model.",
    ):
        state.pop("batch_result", None)
        try:
            inputs = read_smiles_list(source_name, source_bytes)
            predict = partial(predict_molecules, model=model, paths=MODELS[model], revision=revision)
            with st.spinner(f"Predicting {len(inputs)} rows with {model}…"):
                table = predict_smiles_list(inputs, predict, model)
        except UnicodeDecodeError:
            st.error("The file could not be read as UTF-8. Save it as UTF-8 and upload it again.")
            return
        except (ValueError, ImportError, RuntimeError, OSError) as error:
            st.error(str(error))
            return
        state.batch_result = (request, table)

    if table is not None:
        count = table["error"].eq("").sum()
        st.html(batch_summary_html(table, model))
        st.caption(f"{model} · {count} of {len(table)} rows predicted")
        column_config = {
            "model": None,
            "SMILES": st.column_config.TextColumn(
                "SMILES",
                help="Input molecular structure as provided in the uploaded file.",
            ),
            "predicted_phase_sequence": st.column_config.TextColumn(
                "Predicted phase sequence",
                help="Predicted transition sequence on heating in °C (Cr … is).",
            ),
            "pred_Melting": st.column_config.NumberColumn(
                "Melting (°C)",
                format="%.2f",
                help="Predicted melting temperature in °C.",
            ),
            "pred_Clearing": st.column_config.NumberColumn(
                "Clearing (°C)",
                format="%.2f",
                help="Predicted isotropic clearing temperature in °C.",
            ),
            "error": st.column_config.TextColumn(
                "Input error",
                help="Reason why an input row could not be parsed or predicted, if any.",
            ),
        }
        if "ID" in table.columns:
            column_config["ID"] = st.column_config.TextColumn(
                "ID",
                help="Original row identifier preserved verbatim as text.",
            )
        st.dataframe(table, hide_index=True, width="stretch", column_config=column_config)
        st.download_button(
            "Download results (CSV)",
            table.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{Path(source_name).stem}-{model.split()[0].lower()}-predictions.csv",
            mime="text/csv",
            on_click="ignore",
            help="Download UTF-8 CSV (with Excel-compatible BOM) preserving all input rows, IDs and validation messages.",
        )


def main():
    st.set_page_config(page_title="LC-QSPR phase explorer", layout="wide")
    st.html(APP_DIR / "style.css")
    title_col, switch_col, actions_col = st.columns([2.2, 1.25, 0.95], vertical_alignment="bottom")
    with title_col:
        st.title("LC-QSPR phase explorer")
        st.caption(
            "Sketch or paste a molecule to predict liquid-crystal mesophases and transition "
            "temperatures, and compare structural edits against a reference."
        )
    with switch_col:
        model = st.segmented_control(
            "Prediction model",
            list(MODELS),
            default="GATv2 GNN",
            required=True,
            key="model",
            help=(
                "GATv2 GNN predicts phases and temperatures jointly from the molecular "
                "atom-and-bond graph (recommended default). CatBoost predicts phases "
                "(probability ≥ 50%) and temperatures from 1,613 2D Mordred descriptors."
            ),
        )
        st.caption(MODEL_DESCRIPTIONS[model])
    with actions_col:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="bottom"):
            with st.popover(
                "Phase guide",
                help="How to read phase sequences, transition temperatures and all 17 liquid-crystal phase symbols.",
            ):
                st.html(phase_guide_html())
            st.link_button(
                "GitHub repository",
                "https://github.com/shizuo-kaji/LC_QSPR",
                icon=":material/open_in_new:",
            )

    revision = prediction_revision(MODELS[model])
    editor, batch = st.tabs(["Single molecule", "Batch predictions"])
    with editor:
        show_editor(model, revision)
    with batch:
        show_batch(model, revision)


if __name__ == "__main__":
    main()
