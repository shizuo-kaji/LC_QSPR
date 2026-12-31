"""Vocabulary and formatting helpers for liquid-crystal phase sequences."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

from .constants import ABSOLUTE_ZERO_C, CHIRAL_PHASE_TYPES, PHASE_TYPES, TEMPERATURE_TARGETS


@dataclass(frozen=True)
class PhaseInfo:
    """Display metadata for a liquid-crystal or bounding thermodynamic phase."""

    code: str
    name: str
    category: str
    description: str


PHASE_INFO: dict[str, PhaseInfo] = {
    "Cr": PhaseInfo(
        "Cr",
        "Crystal",
        "solid",
        "Three-dimensionally ordered crystalline solid below the melting point.",
    ),
    "N": PhaseInfo(
        "N",
        "Nematic",
        "nematic",
        "Orientational molecular order without positional layering.",
    ),
    "N*": PhaseInfo(
        "N*",
        "Chiral nematic (cholesteric)",
        "nematic",
        "Helical chiral nematic mesophase formed by chiral molecules.",
    ),
    "A": PhaseInfo(
        "A",
        "Smectic A",
        "smectic",
        "Layered fluid mesophase with the director perpendicular to the layer planes.",
    ),
    "B": PhaseInfo(
        "B",
        "Smectic B",
        "smectic",
        "Layered mesophase with molecules normal to the layers and hexagonal in-plane order.",
    ),
    "C": PhaseInfo(
        "C",
        "Smectic C",
        "smectic",
        "Layered fluid mesophase with molecules tilted relative to the layer normal.",
    ),
    "C*": PhaseInfo(
        "C*",
        "Chiral smectic C",
        "smectic",
        "Tilted chiral layered mesophase with a helical twist from layer to layer.",
    ),
    "E": PhaseInfo(
        "E",
        "Smectic E",
        "smectic",
        "Highly ordered orthogonal layered mesophase with herringbone in-plane packing.",
    ),
    "E*": PhaseInfo(
        "E*",
        "Chiral smectic E",
        "smectic",
        "Chiral counterpart of the ordered orthogonal herringbone smectic E phase.",
    ),
    "F": PhaseInfo(
        "F",
        "Smectic F",
        "smectic",
        "Tilted hexatic layered mesophase tilted towards the edge of the hexagonal net.",
    ),
    "F*": PhaseInfo(
        "F*",
        "Chiral smectic F",
        "smectic",
        "Chiral counterpart of the tilted hexatic smectic F mesophase.",
    ),
    "G": PhaseInfo(
        "G",
        "Smectic G",
        "smectic",
        "Soft-crystal tilted layered mesophase with long-range hexagonal positional order.",
    ),
    "H": PhaseInfo(
        "H",
        "Smectic H",
        "smectic",
        "Soft-crystal tilted layered mesophase with herringbone in-plane packing.",
    ),
    "I": PhaseInfo(
        "I",
        "Smectic I",
        "smectic",
        "Tilted hexatic layered mesophase tilted towards a vertex of the hexagonal net.",
    ),
    "I*": PhaseInfo(
        "I*",
        "Chiral smectic I",
        "smectic",
        "Chiral counterpart of the tilted hexatic smectic I mesophase.",
    ),
    "J": PhaseInfo(
        "J",
        "Smectic J",
        "smectic",
        "Soft-crystal tilted layered mesophase with vertex-directed hexagonal order.",
    ),
    "Dh": PhaseInfo(
        "Dh",
        "Hexagonal discotic",
        "discotic",
        "Columnar mesophase of disc-like molecules stacked on a hexagonal lattice.",
    ),
    "BP": PhaseInfo(
        "BP",
        "Blue phase",
        "blue",
        "Cubic network of double-twist cylinders appearing over a narrow chiral temperature window.",
    ),
    "is": PhaseInfo(
        "is",
        "Isotropic liquid",
        "isotropic",
        "Disordered liquid with neither positional nor orientational order above the clearing point.",
    ),
}


def extract_phase_probabilities(row: Mapping[str, object]) -> dict[str, float]:
    """Return per-phase positive probability for all 17 phase targets."""
    probabilities: dict[str, float] = {}
    for phase in CHIRAL_PHASE_TYPES:
        prob_key = f"prob_{phase}type"
        conf_key = f"pos_conf_{phase}type"
        if prob_key in row:
            value = float(row[prob_key])
        elif conf_key in row:
            value = float(row[conf_key])
        else:
            value = float(bool(row.get(f"pred_{phase}type", 0)))
        probabilities[phase] = value
    return probabilities


def extract_phase_bounds(row: Mapping[str, object]) -> dict[str, tuple[float, float]]:
    """Return predicted ``(lower, upper)`` temperature bounds in °C for all 17 phase targets.

    Chiral targets (``N*``, ``C*``, ``E*``, ``F*``, ``I*``) share the temperature
    bounds of their corresponding achiral base phase target.
    """
    bounds: dict[str, tuple[float, float]] = {}
    for phase in CHIRAL_PHASE_TYPES:
        base = phase.rstrip("*")
        lower_raw = row.get(f"pred_{base}m")
        upper_raw = row.get(f"pred_{base}p")
        lower = float(lower_raw) if lower_raw is not None else float("nan")
        upper = float(upper_raw) if upper_raw is not None else float("nan")
        bounds[phase] = (lower, upper)
    return bounds


def extract_phase_transitions(row: Mapping[str, object]) -> list[tuple[float, str, float]]:
    """Return predicted ``(lower, label, upper)`` mesophase tuples sorted by upper bound.

    When both the achiral (``X``) and chiral (``X*``) targets are predicted positive
    for the same phase family, the label with the higher positive probability is kept
    (breaking exact ties in favour of the achiral label).
    """
    probabilities = extract_phase_probabilities(row)
    transitions: list[tuple[float, str, float]] = []

    for phase in PHASE_TYPES:
        phase_class = int(row.get(f"pred_{phase}type", 0))
        chiral_class = int(row.get(f"pred_{phase}*type", 0))
        if phase_class == 2:
            label = phase + "*"
        elif phase_class > 0 and chiral_class > 0:
            label = phase + "*" if probabilities[f"{phase}*"] > probabilities[phase] else phase
        elif phase_class > 0:
            label = phase
        elif chiral_class > 0:
            label = phase + "*"
        else:
            continue
        lower = float(row[f"pred_{phase}m"])
        upper = float(row[f"pred_{phase}p"])
        transitions.append((lower, label, upper))

    return sorted(
        transitions,
        key=lambda item: (not math.isfinite(item[2]), item[2]),
    )


def find_dual_positive_phases(row: Mapping[str, object]) -> list[str]:
    """Return base phase codes where both achiral and chiral targets are positive."""
    return [
        phase
        for phase in PHASE_TYPES
        if int(row.get(f"pred_{phase}type", 0)) == 1
        and int(row.get(f"pred_{phase}*type", 0)) > 0
    ]


def prediction_warnings(
    melting: float,
    clearing: float,
    transitions: list[tuple[float, str, float]] | tuple[tuple[float, str, float], ...],
) -> list[str]:
    """Return concise physical-consistency warnings without altering predicted values."""
    warnings: list[str] = []
    temperatures = [melting, clearing]
    for lower, _, upper in transitions:
        temperatures.extend((lower, upper))

    if any(not math.isfinite(value) for value in temperatures):
        warnings.append("Contains non-finite predicted temperature values.")
    if any(math.isfinite(value) and value < ABSOLUTE_ZERO_C for value in temperatures):
        warnings.append(f"Contains a temperature below absolute zero ({ABSOLUTE_ZERO_C:.2f} °C).")
    if math.isfinite(melting) and math.isfinite(clearing) and clearing < melting:
        warnings.append("Predicted clearing temperature is below melting.")
    for lower, label, upper in transitions:
        if math.isfinite(lower) and math.isfinite(upper) and lower > upper:
            warnings.append(f"Reversed predicted interval for {label} ({lower:.2f} > {upper:.2f} °C).")
    return warnings


def format_phase_sequence(row: Mapping[str, object]) -> str:
    """Build a compact ``Cr ... is`` sequence from one prediction row."""
    melting = float(row["pred_Melting"])
    clearing = float(row["pred_Clearing"])
    transitions = extract_phase_transitions(row)

    parts = ["Cr", f"{melting:.2f}"]
    for lower, label, upper in transitions:
        parts.extend((f"{lower:.2f}", label, f"{upper:.2f}"))
    parts.extend((f"{clearing:.2f}", "is"))
    return " ".join(parts)
