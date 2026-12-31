"""Interactive liquid-crystal structure editing and phase prediction."""

import importlib
import math
import os
import re
import sys
import threading
import types
from functools import partial
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from rdkit import Chem
from streamlit_ketcher_editor import st_ketcher

APP_DIR = Path(__file__).resolve().parent
SOURCE_DIR = APP_DIR.parent / "src"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))
# Streamlit watches imported modules outside the entry point's directory via PYTHONPATH.
python_path = os.environ.get("PYTHONPATH", "")
if str(SOURCE_DIR) not in python_path.split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(SOURCE_DIR), python_path)))

_RELOAD_STATE = sys.modules.setdefault(
    "_lc_qspr_reload_state",
    types.SimpleNamespace(lock=threading.Lock(), signature=None),
)
_REQUIRED_SUBMODULES = (
    "lc_qspr",
    "lc_qspr.constants",
    "lc_qspr.structures",
    "lc_qspr.phases",
    "lc_qspr.resources",
    "lc_qspr.descriptors",
    "lc_qspr.prediction",
    "lc_qspr.batch",
    "lc_qspr.analogues",
)


def _sync_local_package() -> None:
    """Reload local ``lc_qspr`` modules when on-disk sources change across pulls."""
    package_dir = SOURCE_DIR / "lc_qspr"
    if not package_dir.is_dir():
        return
    signature = tuple(
        (str(path), path.stat().st_mtime_ns)
        for path in sorted(package_dir.rglob("*.py"))
    )
    if (
        _RELOAD_STATE.signature == signature
        and all(name in sys.modules for name in _REQUIRED_SUBMODULES)
    ):
        return
    with _RELOAD_STATE.lock:
        if (
            _RELOAD_STATE.signature == signature
            and all(name in sys.modules for name in _REQUIRED_SUBMODULES)
        ):
            return
        for name in [
            key
            for key in list(sys.modules)
            if key == "lc_qspr" or key.startswith("lc_qspr.")
        ]:
            sys.modules.pop(name, None)
        importlib.invalidate_caches()
        for name in _REQUIRED_SUBMODULES:
            importlib.import_module(name)
        _RELOAD_STATE.signature = signature


_sync_local_package()

from lc_qspr.analogues import (
    DESIGN_GOALS,
    EDIT_CATEGORIES,
    RankedEdit,
    StructuralEdit,
    evaluate_and_rank_edits,
    propose_structural_edits,
    summarise_goal_insight,
)
from lc_qspr.batch import predict_smiles_list, read_smiles_list
from lc_qspr.constants import CHIRAL_PHASE_TYPES
from lc_qspr.phases import (
    PHASE_INFO,
    extract_phase_bounds,
    extract_phase_probabilities,
    extract_phase_transitions,
    find_dual_positive_phases,
    prediction_warnings,
)
from lc_qspr.prediction import CatBoostPredictor
from lc_qspr.structures import (
    carbon_and_nitrogen_count,
    changed_substructure,
    differs_only_in_stereochemistry,
    molecule_from_smiles,
    molecule_summary,
    structure_svg,
)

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


_SHORT_PHASE_NAMES: dict[str, str] = {
    "N": "Nematic",
    "N*": "Chiral nematic",
    "A": "Smectic A",
    "B": "Smectic B",
    "C": "Smectic C",
    "C*": "Chiral SmC*",
    "E": "Smectic E",
    "E*": "Chiral SmE*",
    "F": "Smectic F",
    "F*": "Chiral SmF*",
    "G": "Smectic G",
    "H": "Smectic H",
    "I": "Smectic I",
    "I*": "Chiral SmI*",
    "J": "Smectic J",
    "Dh": "Hex. discotic",
    "BP": "Blue phase",
}


def _summary_from_row(row_dict: dict) -> dict:
    melting = float(row_dict["pred_Melting"])
    clearing = float(row_dict["pred_Clearing"])
    transitions = tuple(extract_phase_transitions(row_dict))
    window = (
        clearing - melting
        if math.isfinite(melting) and math.isfinite(clearing)
        else float("nan")
    )
    return {
        "sequence": str(row_dict["predicted_phase_sequence"]),
        "Melting": melting,
        "Clearing": clearing,
        "window": window,
        "transitions": transitions,
        "probabilities": extract_phase_probabilities(row_dict),
        "phase_bounds": extract_phase_bounds(row_dict),
        "active_phases": tuple(label for _, label, _ in transitions),
        "dual_positives": tuple(find_dual_positive_phases(row_dict)),
        "warnings": tuple(prediction_warnings(melting, clearing, transitions)),
    }


def _lookup_phase_bounds(summary: dict | None, code: str) -> tuple[float, float]:
    """Look up predicted ``(lower, upper)`` bounds for a phase with safe fallback."""
    if summary is None:
        return (float("nan"), float("nan"))
    base = code.rstrip("*")
    phase_bounds = summary.get("phase_bounds")
    if isinstance(phase_bounds, dict):
        if code in phase_bounds:
            low, high = phase_bounds[code]
            return float(low), float(high)
        if base in phase_bounds:
            low, high = phase_bounds[base]
            return float(low), float(high)
    for lower, label, upper in summary.get("transitions", ()):
        if label == code or label.rstrip("*") == base:
            return float(lower), float(upper)
    return (float("nan"), float("nan"))


@st.cache_data(scope="session", max_entries=64, show_spinner=False)
def prediction(smiles, model, paths, revision):
    row = predict_molecules([smiles], model, paths, revision).iloc[0]
    return _summary_from_row(row.to_dict())


@st.cache_data(scope="session", max_entries=48, show_spinner=False)
def score_structural_edits(base_smiles, model, paths, revision):
    molecule = molecule_from_smiles(base_smiles)
    edits = propose_structural_edits(molecule, max_edits=14)
    if not edits:
        return ()
    table = predict_molecules([edit.smiles for edit in edits], model, paths, revision)
    return tuple(
        (edit, _summary_from_row(row.to_dict()))
        for edit, (_, row) in zip(edits, table.iterrows(), strict=True)
    )


def _record_history(smiles: str, label: str | None = None):
    history = list(st.session_state.get("sketch_history", []))
    if history and history[-1][0] == smiles:
        return
    if label is None:
        try:
            label = str(molecule_summary(molecule_from_smiles(smiles))["formula"])
        except ValueError:
            label = "Edited"
    history.append((smiles, label))
    st.session_state.sketch_history = history[-8:]


def open_sketch(smiles, label=None):
    # Ketcher reads its initial molecule on mount. Preserve its undo history
    # on model switches and replace the editor only when loading a structure.
    st.session_state.editor_seed = smiles
    st.session_state.editor_revision += 1
    _record_history(smiles, label)


def jump_to_history(index: int):
    history = list(st.session_state.get("sketch_history", []))
    if 0 <= index < len(history):
        smiles, label = history[index]
        st.session_state.sketch_history = history[: index + 1]
        st.session_state.editor_seed = smiles
        st.session_state.editor_revision += 1
        st.session_state.pop("candidate_error", None)


def step_back_sketch():
    history = list(st.session_state.get("sketch_history", []))
    if len(history) >= 2:
        jump_to_history(len(history) - 2)


def load_candidate_smiles():
    raw = st.session_state.get("candidate_smiles_input", "")
    try:
        molecule = molecule_from_smiles(raw)
    except ValueError as error:
        st.session_state.candidate_error = str(error)
        return
    st.session_state.candidate_error = ""
    canonical = Chem.MolToSmiles(molecule)
    open_sketch(canonical, "Pasted SMILES")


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
    open_sketch(smiles, "Reference")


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


def temperature_bar_html(
    summary: dict, axis_min: float, axis_max: float, *, show_scale: bool = True
) -> str:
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

    scale_html = ""
    if show_scale:
        scale_html = (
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
        )
    elif note_html:
        scale_html = f'<div class="temp-bar-note-row">{note_html}</div>'

    return (
        f'<div class="temp-bar-wrap{"" if show_scale else " temp-bar-compact"}">'
        f'<div class="temp-track" role="img" aria-label="{_attr("; ".join(aria_parts))}">'
        f'{"".join(segments)}{"".join(markers)}</div>'
        f"{scale_html}"
        "</div>"
    )


def _finite_prob(value: object) -> float | None:
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return max(0.0, min(1.0, numeric))


def _fmt_signed(value: float, unit: str) -> str:
    if not math.isfinite(value):
        return "N/A"
    return f"{value:+.1f} {unit}"


def top_probabilities_html(
    original: dict, modified: dict | None, is_modified: bool
) -> str:
    """Render notable predicted mesophases with probability and temperature bounds."""
    ref_probs = original["probabilities"]
    mod_probs = modified["probabilities"] if modified is not None else None
    primary_summary = modified if modified is not None else original
    active_set = set(primary_summary["active_phases"])

    def _sort_prob(code: str) -> tuple[float, float]:
        r = _finite_prob(ref_probs.get(code))
        m = _finite_prob(mod_probs.get(code)) if mod_probs is not None else None
        vals = [v for v in (r, m) if v is not None]
        joint = max(vals) if vals else -1.0
        return (joint, r if r is not None else -1.0)

    ordered = sorted(CHIRAL_PHASE_TYPES, key=_sort_prob, reverse=True)

    limit = 3 if is_modified else 4
    notable = [code for code in ordered if _sort_prob(code)[0] >= 0.01][:limit]
    if len(notable) < 2:
        notable = ordered[:2]

    chips = []
    for index, code in enumerate(notable):
        info = PHASE_INFO[code]
        ref_val = _finite_prob(ref_probs.get(code))
        val = _finite_prob(mod_probs.get(code)) if mod_probs is not None else ref_val
        val_txt = f"{val * 100:.0f}%" if val is not None else "N/A"
        low, high = _lookup_phase_bounds(primary_summary, code)
        has_bounds = math.isfinite(low) and math.isfinite(high)
        inverted = has_bounds and low > high
        bounds_html = ""
        if has_bounds:
            if inverted:
                bounds_html = (
                    f' <span class="top-prob-bounds">{low:.1f}→{high:.1f} °C ⇄</span>'
                )
            else:
                bounds_html = (
                    f' <span class="top-prob-bounds">{low:.1f}–{high:.1f} °C</span>'
                )

        delta_html = ""
        tip = (
            f"{info.name} ({code}): {val * 100:.1f}%"
            if val is not None
            else f"{info.name} ({code}): N/A"
        )
        if is_modified and mod_probs is not None:
            if val is not None and ref_val is not None:
                delta_pp = (val - ref_val) * 100.0
                delta_cls = (
                    "delta-pos" if delta_pp >= 1.0 else ("delta-neg" if delta_pp <= -1.0 else "delta-flat")
                )
                delta_html = f' <span class="top-prob-delta {delta_cls}">{delta_pp:+.1f}</span>'
                tip = (
                    f"{info.name} ({code}): {val * 100:.1f}% "
                    f"(ref {ref_val * 100:.1f}%, {delta_pp:+.1f} pp)."
                )
            else:
                ref_note = f"{ref_val * 100:.1f}%" if ref_val is not None else "N/A"
                tip = f"{info.name} ({code}): {val_txt} (ref {ref_note}, Δ N/A)."
        else:
            tip += " (≥ 50% is marked Active)."
        if has_bounds:
            tip += f" Predicted bounds: {low:.1f} to {high:.1f} °C"
            if code.endswith("*"):
                tip += " (shared with achiral pair)"
            if inverted:
                tip += " — lower bound exceeds upper bound"
            tip += "."
        active_cls = " top-prob-active" if code in active_set else ""
        align = ' data-tooltip-align="right"' if index == len(notable) - 1 else ""
        chips.append(
            f'<span class="top-prob-chip{active_cls}" role="note" tabindex="0" '
            f'data-tooltip="{_attr(tip)}"{align}>'
            f'<span class="phase phase-{_attr(info.category)}">{escape(code)}</span> '
            f'<strong>{escape(val_txt)}</strong>{delta_html}{bounds_html}</span>'
        )
    return (
        '<div class="top-probs-strip">'
        f'{"".join(chips)}'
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
    """Render all 17 LC phase target probabilities and predicted lower/upper °C bounds."""
    ref_probs = original["probabilities"]
    mod_probs = modified["probabilities"] if modified is not None else None
    primary_summary = modified if modified is not None else original
    ref_active = set(original["active_phases"])
    mod_active = set(modified["active_phases"]) if modified is not None else set()
    active_duals = set(
        modified.get("dual_positives", ()) if modified is not None else original.get("dual_positives", ())
    )

    def _sort_key(code: str) -> tuple[float, float]:
        r = _finite_prob(ref_probs.get(code))
        m = _finite_prob(mod_probs.get(code)) if mod_probs is not None else None
        vals = [v for v in (r, m) if v is not None]
        joint = max(vals) if vals else -1.0
        return (joint, r if r is not None else -1.0)

    ordered = sorted(CHIRAL_PHASE_TYPES, key=_sort_key, reverse=True)

    rows = []
    total_rows = len(ordered)
    for index, code in enumerate(ordered):
        info = PHASE_INFO[code]
        short_name = _SHORT_PHASE_NAMES.get(code, info.name)
        ref_val = _finite_prob(ref_probs.get(code))
        mod_val = _finite_prob(mod_probs.get(code)) if mod_probs is not None else None
        primary_val = mod_val if mod_probs is not None else ref_val
        bar_width = (primary_val * 100.0) if primary_val is not None else 0.0
        primary_txt = f"{primary_val * 100:.1f}%" if primary_val is not None else "N/A"
        ref_txt = f"{ref_val * 100:.1f}%" if ref_val is not None else "N/A"
        finite_vals = [v for v in (ref_val, mod_val) if v is not None]
        max_prob = max(finite_vals) if finite_vals else 0.0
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

        if modified is not None and is_modified:
            if mod_val is not None and ref_val is not None:
                delta_pp = (mod_val - ref_val) * 100.0
                delta_cls = "delta-pos" if delta_pp >= 1.0 else ("delta-neg" if delta_pp <= -1.0 else "delta-flat")
                delta_html = f'<span class="{delta_cls}">{delta_pp:+.1f} pp</span>'
            else:
                delta_html = '<span class="delta-flat">N/A</span>'
            prob_cells = (
                f'<td class="num-col"><strong>{escape(primary_txt)}</strong></td>'
                f'<td class="num-col">{escape(ref_txt)}</td>'
                f'<td class="num-col">{delta_html}</td>'
            )
        else:
            prob_cells = f'<td class="num-col"><strong>{escape(primary_txt)}</strong></td>'

        low, high = _lookup_phase_bounds(primary_summary, code)
        ref_low, ref_high = _lookup_phase_bounds(original, code)
        has_bounds = math.isfinite(low) and math.isfinite(high)
        inverted = has_bounds and low > high
        low_txt = _fmt_temp(low, unit=False)
        high_txt = _fmt_temp(high, unit=False)
        high_flags = ""
        if code.endswith("*") and math.isfinite(high):
            high_flags += '<span class="bound-flag">*</span>'
        if inverted:
            high_flags += '<span class="bound-flag"> ⇄</span>'

        bound_tip_parts = [
            f"{info.name} ({code}) predicted bounds: {_fmt_temp(low, digits=1)} → {_fmt_temp(high, digits=1)}."
        ]
        if is_modified and modified is not None and math.isfinite(ref_low) and math.isfinite(ref_high):
            d_low = f" ({low - ref_low:+.1f})" if math.isfinite(low) else ""
            d_high = f" ({high - ref_high:+.1f})" if math.isfinite(high) else ""
            bound_tip_parts.append(
                f"Ref: {ref_low:.1f}{d_low} → {ref_high:.1f}{d_high} °C."
            )
        if code.endswith("*"):
            bound_tip_parts.append(f"Shares temperature targets with achiral {base_code}.")
        if inverted:
            bound_tip_parts.append("Predicted lower bound exceeds upper bound.")
        if primary_val is not None and primary_val < 0.05:
            bound_tip_parts.append(
                "Low-probability phase: bounds come from unconditional regression."
            )
        bound_tip = " ".join(bound_tip_parts)

        row_classes = []
        if is_active:
            row_classes.append("prob-row-active")
        elif is_secondary_positive or max_prob >= 0.05:
            row_classes.append("prob-row-candidate")
        else:
            row_classes.append("prob-row-muted")
        if index >= total_rows - 3:
            row_classes.append("prob-row-last")
        row_class_attr = f' class="{" ".join(row_classes)}"'

        rows.append(
            f"<tr{row_class_attr}>"
            f'<td class="phase-col"><span class="phase phase-{_attr(info.category)}" '
            f'role="note" tabindex="0" aria-label="{_attr(tip)}" '
            f'data-tooltip="{_attr(tip)}" data-tooltip-align="left">'
            f"{escape(code)}</span>"
            f'<span class="phase-short-name">{escape(short_name)}</span></td>'
            '<td class="bar-col">'
            '<div class="prob-track">'
            '<span class="prob-threshold" aria-hidden="true"></span>'
            f'<div class="prob-fill fill-{_attr(info.category)}" style="width:{bar_width:.1f}%;"></div>'
            "</div></td>"
            f"{prob_cells}"
            f'<td class="num-col bound-col" tabindex="0" data-tooltip="{_attr(bound_tip)}">{escape(low_txt)}</td>'
            f'<td class="num-col bound-col" tabindex="0" data-tooltip="{_attr(bound_tip)}" data-tooltip-align="right">'
            f"{escape(high_txt)}{high_flags}</td>"
            f'<td class="status-col">{status_html}</td>'
            "</tr>"
        )

    low_header = (
        '<th class="num-col" tabindex="0" '
        'data-tooltip="Predicted lower temperature bound (Xm, melting-side onset) in °C.">Low °C</th>'
    )
    high_header = (
        '<th class="num-col" tabindex="0" '
        'data-tooltip="Predicted upper temperature bound (Xp, clearing-side limit) in °C. '
        'Chiral (*) phases share their achiral family\'s temperature targets." '
        'data-tooltip-align="right">High °C</th>'
    )
    if modified is not None and is_modified:
        headers = (
            '<th>Phase</th><th></th>'
            '<th class="num-col">Edited</th><th class="num-col">Ref</th>'
            f'<th class="num-col">Δ</th>{low_header}{high_header}'
            '<th class="status-col">Status</th>'
        )
    else:
        headers = (
            '<th>Phase</th><th></th>'
            f'<th class="num-col">Prob.</th>{low_header}{high_header}'
            '<th class="status-col">Status</th>'
        )

    caption = (
        "Active ≥ 50% (vertical tick on bar; targets are scored independently). "
        "Low/High °C show predicted lower (Xm) and upper (Xp) bounds "
        "(* shared with achiral pair; ⇄ lower > upper)."
    )
    return (
        '<div class="prob-table-wrap">'
        f'<table class="prob-table"><thead><tr>{headers}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
        f'<p class="prob-caption">{escape(caption)}</p>'
        "</div>"
    )


def phase_breakdown_html(
    original: dict, modified: dict | None, is_modified: bool
) -> str:
    """Render an inline collapsible 17-phase probability and temperature breakdown."""
    return (
        '<details class="phase-breakdown">'
        '<summary class="phase-breakdown-summary">'
        f"{top_probabilities_html(original, modified, is_modified)}"
        '<span class="phase-toggle-pill">'
        '<span class="toggle-closed">All 17 phases ▾</span>'
        '<span class="toggle-open">Hide 17 phases ▴</span>'
        "</span>"
        "</summary>"
        f"{phase_probability_table_html(original, modified, is_modified)}"
        "</details>"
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
            "No mesophase"
            if n_phases == 0
            else "1 mesophase"
            if n_phases == 1
            else f"{n_phases} mesophases"
        )
        hl_atoms, hl_bonds = (
            changed_substructure(edited, reference_mol) if is_modified else ([], [])
        )
        has_highlight = bool(hl_atoms or hl_bonds)
        with st.container(border=True, key="edited_prediction"):
            show_card_header(
                "Predicted transitions",
                "Modified" if is_modified else "Matches reference",
                (
                    escape(
                        f"{phase_count_label} · approx. diff highlighted"
                        if has_highlight
                        else phase_count_label
                    )
                    if is_modified
                    else f'{escape(phase_count_label)} · {reference_info["formula_html"]}'
                ),
                accent=is_modified,
            )
            if is_modified:
                left_thumb, right_thumb = st.columns(2, gap="small")
                with left_thumb:
                    thumb_label = (
                        "Edited (approx. diff highlighted)" if has_highlight else "Edited"
                    )
                    st.html(f'<div class="diff-thumb-label">{escape(thumb_label)}</div>')
                    st.image(
                        structure_svg(
                            edited,
                            width=300,
                            height=82,
                            highlight_atoms=hl_atoms,
                            highlight_bonds=hl_bonds,
                        ),
                        width="stretch",
                    )
                with right_thumb:
                    st.html(
                        '<div class="diff-thumb-label">Reference '
                        f'<span class="thumb-formula">{reference_info["formula_html"]}</span></div>'
                    )
                    st.image(
                        structure_svg(reference_mol, width=300, height=82),
                        width="stretch",
                    )
                st.html(
                    '<div class="dual-tracks">'
                    '<div class="dual-row">'
                    '<span class="track-tag tag-edited">Edited</span>'
                    '<div class="dual-body">'
                    f'{phase_sequence_html(modified)}'
                    f'{temperature_bar_html(modified, axis_min, axis_max, show_scale=False)}'
                    "</div></div>"
                    '<div class="dual-row">'
                    '<span class="track-tag tag-ref">Ref</span>'
                    '<div class="dual-body">'
                    f'{phase_sequence_html(original)}'
                    f'{temperature_bar_html(original, axis_min, axis_max, show_scale=True)}'
                    "</div></div>"
                    "</div>"
                )
            else:
                st.html(
                    phase_sequence_html(modified)
                    + temperature_bar_html(modified, axis_min, axis_max, show_scale=True)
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
            m_col1, m_col2, m_col3 = st.columns(3, gap="small")
            for column, target in zip((m_col1, m_col2), ("Melting", "Clearing")):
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
                    f'<div class="range-delta">'
                    f'{modified["window"] - original["window"]:+.1f} °C</div>'
                )
            range_title = (
                "Mesophase range"
                if window_label.startswith("Mesophase range")
                else window_label
            )
            range_tip = (
                "Predicted Clearing minus Melting temperature (°C). "
                "Represents a mesophase range only when at least one mesophase is predicted "
                f"and Clearing > Melting.{window_qualifier}"
            )
            m_col3.html(
                '<div class="range-tile" role="note" tabindex="0" '
                f'data-tooltip="{_attr(range_tip)}" data-tooltip-align="right">'
                f'<div class="range-label">{escape(range_title)}</div>'
                f'<div class="range-value">{_fmt_temp(modified["window"])}</div>'
                f"{window_delta_html}"
                "</div>"
            )
            st.html(phase_breakdown_html(original, modified, is_modified))
            if is_modified:
                if modified["warnings"]:
                    st.caption("⚠ Edited: " + " ".join(modified["warnings"]))
                if original["warnings"]:
                    st.caption("⚠ Reference: " + " ".join(original["warnings"]))
            elif modified["warnings"]:
                st.caption("⚠ " + " ".join(modified["warnings"]))
    else:
        with st.container(border=True, key="reference_prediction"):
            show_card_header(
                "Reference",
                "Pinned baseline",
                str(reference_info["formula_html"]),
                accent=False,
            )
            st.image(structure_svg(reference_mol, width=420, height=88), width="stretch")
            st.html(
                phase_sequence_html(original)
                + temperature_bar_html(original, axis_min, axis_max, show_scale=True)
            )
            show_reference_summary(original)
            st.html(phase_breakdown_html(original, None, False))
            if original["warnings"]:
                st.caption("⚠ " + " ".join(original["warnings"]))

    return original, modified, is_modified


def _insight_html(text: str) -> str:
    escaped = escape(text)
    formatted = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    return f'<div class="design-insight">{formatted}</div>'


def _region_class(category: str) -> str:
    return {
        "Side chain": "region-chain",
        "Substituents": "region-sub",
        "Ring core": "region-core",
        "Linker": "region-linker",
    }.get(category, "region-chain")


def _fmt_delta_chip(label: str, value: float, unit: str, tip: str, align: str = "") -> str:
    if not math.isfinite(value):
        rendered = "N/A"
        cls = "delta-chip"
    else:
        rendered = f"{value:+.1f} {unit}"
        cls = "delta-chip chip-pos" if value >= 0.5 else ("delta-chip chip-neg" if value <= -0.5 else "delta-chip")
    align_attr = f' data-tooltip-align="{align}"' if align else ""
    return (
        f'<span class="{cls}" tabindex="0" data-tooltip="{_attr(tip)}"{align_attr}>'
        f'<span class="chip-label">{escape(label)}</span> '
        f'<strong>{escape(rendered)}</strong></span>'
    )


def _edit_card_html(item: RankedEdit, goal: str) -> str:
    edit = item.edit
    summary = item.summary
    region_cls = _region_class(edit.category)
    shift_cls = f"phase-shift-pill shift-{item.phase_change_kind}"
    seq_tip = f"Predicted sequence: {summary['sequence']}"

    if goal == "Nematic ↑":
        p_txt = f"{item.nematic_prob:.0%}" if math.isfinite(item.nematic_prob) else "N/A"
        third_chip = _fmt_delta_chip(
            f"P({item.top_nematic_phase})",
            item.delta_nematic_pp,
            "pp",
            f"Predicted {item.top_nematic_phase} probability: {p_txt} ({_fmt_signed(item.delta_nematic_pp, 'pp')} vs current).",
            align="right",
        )
    elif goal == "Smectic ↑":
        p_txt = f"{item.smectic_prob:.0%}" if math.isfinite(item.smectic_prob) else "N/A"
        third_chip = _fmt_delta_chip(
            f"P({item.top_smectic_phase})",
            item.delta_smectic_pp,
            "pp",
            f"Predicted {item.top_smectic_phase} probability: {p_txt} ({_fmt_signed(item.delta_smectic_pp, 'pp')} vs current).",
            align="right",
        )
    else:
        third_chip = _fmt_delta_chip(
            "Span",
            item.delta_window,
            "°C",
            f"Predicted Clearing − Melting: {_fmt_temp(float(summary['window']))} ({_fmt_signed(item.delta_window, '°C')} vs current).",
            align="right",
        )

    tm_chip = _fmt_delta_chip(
        "Tm",
        item.delta_melting,
        "°C",
        f"Predicted melting point: {_fmt_temp(float(summary['Melting']))} ({_fmt_signed(item.delta_melting, '°C')} vs current).",
        align="left",
    )
    tc_chip = _fmt_delta_chip(
        "Tc",
        item.delta_clearing,
        "°C",
        f"Predicted clearing point: {_fmt_temp(float(summary['Clearing']))} ({_fmt_signed(item.delta_clearing, '°C')} vs current).",
    )
    return (
        '<div class="edit-card-head">'
        f'<span class="edit-title">{escape(edit.title)}</span>'
        f'<span class="region-pill {region_cls}" tabindex="0" '
        f'data-tooltip="{_attr(edit.rationale)}" data-tooltip-align="right">'
        f"{escape(edit.category)}</span></div>"
        '<div class="edit-meta-row">'
        f'<span class="{shift_cls}" tabindex="0" data-tooltip="{_attr(seq_tip)}" '
        f'data-tooltip-align="left">{escape(item.phase_change)}</span></div>'
        f'<div class="edit-deltas">{tm_chip}{tc_chip}{third_chip}</div>'
    )


def show_design_explorer(model: str, edited: Chem.Mol, current_summary: dict, revision: tuple):
    base_smiles = Chem.MolToSmiles(edited)
    st.html(
        '<div class="explorer-head">'
        '<span class="explorer-title">Guided structural edits</span>'
        '<span class="explorer-sub">One-step analogues · pick a goal to rank shifts</span>'
        "</div>"
    )

    goal = st.segmented_control(
        "Target shift",
        list(DESIGN_GOALS),
        default="All edits",
        required=True,
        key="design_goal",
        label_visibility="collapsed",
        help=(
            "Forward mode ('All edits') groups edits by molecular region. "
            "Goal modes rank the same candidates by predicted shift toward your target."
        ),
    )
    region = st.pills(
        "Molecular region",
        list(EDIT_CATEGORIES),
        default="All regions",
        required=True,
        key="design_category",
        label_visibility="collapsed",
        help="Filter proposed edits to a specific part of the molecule.",
    )

    with st.spinner("Scoring one-step structural edits…"):
        try:
            scored = score_structural_edits(base_smiles, model, MODELS[model], revision)
        except (FileNotFoundError, ImportError, RuntimeError, ValueError, OSError) as error:
            st.warning(f"Could not score structural edit suggestions: {error}")
            return

    if not scored:
        if len(Chem.GetMolFrags(edited)) > 1:
            st.caption(
                "Guided structural edits are disabled for multi-component inputs "
                "(salts or mixtures) so counterions and co-components are not dropped."
            )
        else:
            st.html(_insight_html(summarise_goal_insight(current_summary, (), goal, model)))
        return

    ranked = evaluate_and_rank_edits(current_summary, scored, goal)
    filtered = [item for item in ranked if region == "All regions" or item.edit.category == region]

    if not filtered:
        st.caption(
            f"No proposed edits matched **{region}**. Choose **All regions** to see "
            f"all {len(ranked)} suggestions."
        )
        return

    st.html(_insight_html(summarise_goal_insight(current_summary, filtered, goal, model)))

    default_limit = 4
    show_all = st.session_state.get("show_all_edits", False)
    visible = filtered if (show_all and len(filtered) > default_limit) else filtered[:default_limit]

    for start in range(0, len(visible), 2):
        cols = st.columns(2, gap="small")
        for col, item in zip(cols, visible[start : start + 2]):
            with col:
                with st.container(border=True, key=f"edit_card_{item.edit.smiles}"):
                    st.html(_edit_card_html(item, goal))
                    cand_mol = molecule_from_smiles(item.edit.smiles)
                    st.image(
                        structure_svg(cand_mol, width=280, height=70, reference=edited),
                        width="stretch",
                    )
                    st.button(
                        "Apply edit",
                        key=f"apply_edit_{item.edit.smiles}",
                        on_click=open_sketch,
                        args=(item.edit.smiles, item.edit.short_label),
                        width="stretch",
                        help="Load this suggested structure into the molecular editor while keeping your Reference molecule pinned.",
                    )

    if len(filtered) > default_limit:
        st.toggle(
            f"Show all {len(filtered)} suggested edits",
            value=False,
            key="show_all_edits",
        )


def show_editor(model, revision):
    state = st.session_state
    if "reference" not in state:
        pin_reference(HOMOLOGUES["5CB"])
        state.editor_seed = state.reference
        state.editor_revision = 0
        state.sketch_history = [(state.reference, "5CB")]
    elif "sketch_history" not in state:
        state.sketch_history = [(state.reference, "Reference")]

    sketch, results = st.columns([1.12, 1.08], gap="medium")
    with sketch:
        with st.form("smiles_form", border=False):
            field, submit = st.columns([3.2, 1.1], vertical_alignment="bottom")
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

        with st.container(horizontal=True, vertical_alignment="center", key="homologues"):
            for name, smiles in HOMOLOGUES.items():
                st.button(
                    name,
                    on_click=open_sketch,
                    args=(smiles, name),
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
                    short_name = label.split(" — ", 1)[0]
                    st.button(
                        label,
                        on_click=open_sketch,
                        args=(smiles, short_name),
                        help=description,
                        width="stretch",
                    )
            with st.popover(
                "Paste SMILES",
                help="Load a candidate SMILES directly into the editor without replacing your pinned Reference molecule.",
            ):
                st.text_input(
                    "Candidate SMILES",
                    key="candidate_smiles_input",
                    placeholder="Paste SMILES to compare against reference…",
                )
                st.button(
                    "Load into editor",
                    on_click=load_candidate_smiles,
                    width="stretch",
                )
                if state.get("candidate_error"):
                    st.error(state["candidate_error"])

        ed_title, ed_toggle = st.columns([1.4, 1.0], vertical_alignment="center")
        ed_title.markdown(
            "**Molecule editor**",
            help=(
                "Choose an element and click an atom to replace it, or drag a bond from a chain end "
                "to extend it. Predictions update for the last valid structure exported by the editor."
            ),
        )
        with ed_toggle:
            with st.container(horizontal=True, horizontal_alignment="right"):
                live_update = st.toggle(
                    "Live update",
                    value=True,
                    key="ketcher_live_update",
                    help=(
                        "Update predictions automatically 300 ms after each edit. Switch off during "
                        "multi-step ring drawing to apply changes manually inside the editor."
                    ),
                )
        raw = st_ketcher(
            state.editor_seed,
            height=370,
            live_update=live_update,
            key=f"sketch_{state.editor_revision}",
        )
        try:
            edited = molecule_from_smiles(raw or "")
        except ValueError as error:
            edited = None
            st.warning(str(error))

        reference_mol = molecule_from_smiles(state.reference)
        current = Chem.MolToSmiles(edited) if edited is not None else None
        is_modified = current is not None and current != state.reference
        if current:
            _record_history(current, "Hand sketch")

        with st.container(horizontal=True):
            st.button(
                "Restore reference",
                on_click=open_sketch,
                args=(state.reference, "Reference"),
                help="Discard edits in the sketcher and reload the pinned reference structure.",
            )
            st.button(
                "Step back",
                on_click=step_back_sketch,
                disabled=len(state.get("sketch_history", [])) < 2,
                help="Return to the previous structure in your editing trail.",
            )
            st.button(
                "Use edited structure as reference",
                on_click=pin_reference,
                args=(current,),
                disabled=current is None or current == state.reference,
                help="Pin the depicted edited molecule as the new baseline for ΔT temperature-shift comparisons.",
            )
        history = state.get("sketch_history", [])
        if len(history) > 1:
            with st.container(horizontal=True, vertical_alignment="center", key="history_trail"):
                st.caption("Trail:", width="content")
                for idx, (_, label) in enumerate(history):
                    is_current = idx == len(history) - 1
                    st.button(
                        label,
                        key=f"history_{idx}",
                        on_click=jump_to_history,
                        args=(idx,),
                        disabled=is_current,
                        type="primary" if is_current else "secondary",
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
        probability_context = show_predictions(model, edited, revision)
        if probability_context is not None:
            original, modified, is_modified = probability_context
            if edited is not None and modified is not None:
                show_design_explorer(model, edited, modified, revision)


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


def app_footer_html() -> str:
    """Render a discreet academic citation and acknowledgment footer."""
    bibtex = (
        "@article{uchida2026extracting,\n"
        "  title   = {Extracting the Physics of Liquid Crystalline Phase Transitions from a Predictive Machine-Learning Model: How Single-Molecule Structure Constrains Collective Phase Behavior},\n"
        "  author  = {Yoshiaki Uchida and Shizuo Kaji and Naoto Nakano},\n"
        "  journal = {The Journal of Physical Chemistry B},\n"
        "  year    = {2026},\n"
        "  note    = {In press},\n"
        "}\n\n"
        "@article{uchida2026systematic,\n"
        "  title   = {Systematic Error Detection in the Database of Liquid Crystals ({LiqCryst}) Using Predictive Models},\n"
        "  author  = {Yoshiaki Uchida and Shizuo Kaji and Naoto Nakano},\n"
        "  journal = {Soft Matter},\n"
        "  volume  = {22},\n"
        "  number  = {23},\n"
        "  pages   = {3989--3995},\n"
        "  year    = {2026},\n"
        "  doi     = {10.1039/D6SM00257A},\n"
        "  url     = {https://doi.org/10.1039/D6SM00257A},\n"
        "}\n\n"
        "@article{kaji2024extracting,\n"
        "  title   = {Extracting Knowledge from Predictive Machine Learning Models},\n"
        "  author  = {Shizuo Kaji and Yoshiaki Uchida and Naoto Nakano},\n"
        "  journal = {液晶 (Ekisho)},\n"
        "  volume  = {28},\n"
        "  number  = {4},\n"
        "  pages   = {234--241},\n"
        "  year    = {2024},\n"
        "  url     = {https://iap-jp.org/jlcs/paper/Paper/detail?pdf=28-4_234.pdf&year=2024&month=10},\n"
        "}"
    )
    return (
        '<details class="app-footer">'
        '<summary class="app-footer-bar">'
        '<span class="app-footer-cite">'
        "Cite: Uchida, Kaji &amp; Nakano, <em>J. Phys. Chem. B</em> (2026, in press) · "
        "<em>Soft Matter</em> 22, 3989–3995 (2026)"
        '<span class="footer-cite-toggle">'
        '<span class="cite-closed">Citations &amp; BibTeX ▾</span>'
        '<span class="cite-open">Hide citations ▴</span>'
        "</span>"
        "</span>"
        '<span class="app-footer-meta">MIT Licence · Created with Gemini &amp; Codex</span>'
        "</summary>"
        '<div class="app-footer-body">'
        '<ol class="app-footer-list">'
        "<li><strong>Yoshiaki Uchida, Shizuo Kaji and Naoto Nakano</strong>, "
        "<em>Extracting the Physics of Liquid Crystalline Phase Transitions from a Predictive "
        "Machine-Learning Model: How Single-Molecule Structure Constrains Collective Phase Behavior</em>, "
        "<strong>The Journal of Physical Chemistry B</strong>, 2026 (in press).</li>"
        "<li><strong>Yoshiaki Uchida, Shizuo Kaji and Naoto Nakano</strong>, "
        "<em>Systematic Error Detection in the Database of Liquid Crystals (LiqCryst) Using Predictive Models</em>, "
        "<strong>Soft Matter</strong>, Vol. 22, Issue 23, pp. 3989–3995, 2026 "
        '(<a href="https://doi.org/10.1039/D6SM00257A" target="_blank">doi:10.1039/D6SM00257A</a>).</li>'
        "<li><strong>Shizuo Kaji, Yoshiaki Uchida and Naoto Nakano</strong>, "
        "<em>Extracting Knowledge from Predictive Machine Learning Models</em> "
        "(予測モデルが液晶相転移について教えること), "
        "<strong>液晶 (Ekisho)</strong>, Vol. 28, No. 4, pp. 234–241, 2024 "
        '(<a href="https://iap-jp.org/jlcs/paper/Paper/detail?pdf=28-4_234.pdf&amp;year=2024&amp;month=10" '
        'target="_blank">JLCS Paper Award, Div. B</a>).</li>'
        "</ol>"
        f'<pre class="app-footer-bibtex"><code>{escape(bibtex)}</code></pre>'
        "</div>"
        "</details>"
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
    st.html(app_footer_html())


if __name__ == "__main__":
    main()
