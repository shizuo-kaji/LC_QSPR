"""Rule-based liquid-crystal analogue generation and goal-directed ranking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from .structures import molecule_from_smiles


EDIT_CATEGORIES: tuple[str, ...] = (
    "All regions",
    "Side chain",
    "Substituents",
    "Ring core",
    "Linker",
)

DESIGN_GOALS: dict[str, str] = {
    "All edits": "Browse all proposed one-step edits grouped by molecular region.",
    "Widen range": (
        "Rank edits that maximise the predicted mesophase temperature window "
        "(Clearing − Melting) with at least one active mesophase."
    ),
    "Lower Tm ↓": (
        "Rank edits that lower the predicted crystal melting point while preferring "
        "structures that retain liquid-crystal phases."
    ),
    "Raise Tc ↑": (
        "Rank edits that raise the predicted clearing temperature into the isotropic liquid."
    ),
    "Nematic ↑": (
        "Rank edits that increase nematic (N / N*) probability and suppress competing "
        "smectic order."
    ),
    "Smectic ↑": (
        "Rank edits that increase layered smectic phase probability "
        "(A, B, C, E, F, G, H, I, J and chiral counterparts)."
    ),
}

SMECTIC_CODES: tuple[str, ...] = (
    "A", "B", "C", "E", "F", "G", "H", "I", "J", "C*", "E*", "F*", "I*",
)


@dataclass(frozen=True)
class StructuralEdit:
    """One proposed single-step structural modification."""

    title: str
    short_label: str
    category: str
    rationale: str
    smiles: str


@dataclass(frozen=True)
class RankedEdit:
    """One evaluated structural edit annotated with deltas against the base molecule."""

    edit: StructuralEdit
    summary: dict[str, object]
    delta_melting: float
    delta_clearing: float
    delta_window: float
    top_nematic_phase: str
    nematic_prob: float
    delta_nematic_pp: float
    top_smectic_phase: str
    smectic_prob: float
    delta_smectic_pp: float
    has_lc: bool
    phase_change: str
    phase_change_kind: str


@dataclass(frozen=True)
class _EditRule:
    title: str
    short_label: str
    category: str
    smarts: str
    rationale: str
    max_variants: int = 1
    fallback_only: bool = False


_RULES: tuple[_EditRule, ...] = (
    # Side chain
    _EditRule(
        "Extend alkyl chain (+CH₂)",
        "+CH₂",
        "Side chain",
        "[C;H2;!R:1]-[C;H3:2]>>[C:1]-C-[C:2]",
        "Homologates the flexible tail by one methylene; shifts clearing temperature with "
        "odd–even parity and promotes smectic layering at longer lengths.",
    ),
    _EditRule(
        "Extend alkyl chain (+C₂H₄)",
        "+C₂H₄",
        "Side chain",
        "[C;H2;!R:1]-[C;H3:2]>>[C:1]-C-C-[C:2]",
        "Adds two methylenes while preserving odd/even chain-end orientation along the molecular axis.",
    ),
    _EditRule(
        "Shorten alkyl chain (−CH₂)",
        "−CH₂",
        "Side chain",
        "[*;!#1:1]-[C;H2;!R]-[C;H3:2]>>[*:1]-[C:2]",
        "Shortens the flexible tail, reducing conformational entropy and smectic tendency.",
    ),
    _EditRule(
        "Alkyl → alkoxy ether (Ar–O–R)",
        "Ar–O–R",
        "Side chain",
        "[c:1]-[C;H2;!R:2]-[C;!R:3]>>[c:1]-O-[C:2]-[C:3]",
        "Inserts an ether oxygen between the aromatic ring and the alkyl chain (extending the "
        "chain by one atom), increasing conjugation and longitudinal polarisability (typically raising Tc).",
    ),
    _EditRule(
        "Alkoxy → alkyl chain (Ar–CH₂–R)",
        "Ar–CH₂–R",
        "Side chain",
        "[c:1]-[O;X2;!R]-[C;H2;!R:2]>>[c:1]-C-[C:2]",
        "Replaces the aryl ether oxygen with a methylene unit, lowering polarity, viscosity and "
        "transition temperatures.",
    ),
    _EditRule(
        "Branch tail (chiral 2-methylbutyl)",
        "Chiral branch",
        "Side chain",
        "[c,O:1]-[C;H2;!R]-[C;H2;!R]-[C;H2;!R]-[C;H2;!R]-[C;H3]>>[*:1]-C[C@@H](C)CC",
        "Isomerises a linear pentyl tail into a chiral 2-methylbutyl branch; steric bulk "
        "depresses packing while introducing molecular chirality.",
    ),
    _EditRule(
        "Add para-butyl tail (+C₄H₉)",
        "+C₄H₉",
        "Side chain",
        "[c;H1:1]1[cH:2][cH:3][c:4](-[*;!#1:5])[cH:6][cH:7]1>>CCCC-[c:1]1[cH:2][cH:3][c:4](-[*:5])[cH:6][cH:7]1",
        "Attaches a flexible butyl tail to a bare aromatic ring to induce calamitic mesogenic character.",
        fallback_only=True,
    ),
    # Substituents
    _EditRule(
        "Add lateral F",
        "+Lat F",
        "Substituents",
        "[c;H1:1](:[c:2]):[c:3]>>[c:1](F)(:[c:2]):[c:3]",
        "Lateral fluorination broadens molecular width and frustrates crystal and smectic "
        "packing, often lowering melting points on multi-ring cores.",
        max_variants=2,
    ),
    _EditRule(
        "Remove aryl F (−F)",
        "−F",
        "Substituents",
        "[c:1]-F>>[c;H1:1]",
        "Removes an aromatic fluorine substituent, narrowing molecular breadth and restoring "
        "tighter core packing.",
    ),
    _EditRule(
        "Terminal –CN → –NCS",
        "–CN → –NCS",
        "Substituents",
        "[c:1]-C#N>>[c:1]-N=C=S",
        "Replaces nitrile with linear conjugated isothiocyanate, extending polarisability "
        "and often elevating clearing temperature.",
    ),
    _EditRule(
        "Terminal –CN → –F",
        "–CN → –F",
        "Substituents",
        "[c:1]-C#N>>[c:1]-F",
        "Replaces strongly dipolar nitrile with compact fluoro, reducing anti-parallel "
        "dimerisation and rotational viscosity.",
    ),
    _EditRule(
        "Terminal –CN → –OCF₃",
        "–CN → –OCF₃",
        "Substituents",
        "[c:1]-C#N>>[c:1]-OC(F)(F)F",
        "Replaces nitrile with a fluorinated alkoxy terminal group of moderate dipole and "
        "low rotational viscosity.",
    ),
    _EditRule(
        "Terminal –F → –CN",
        "–F → –CN",
        "Substituents",
        "[c:1](-F)1:[c:2]:[c:3]:[c:4](-[*;!#1:5]):[c:6]:[c:7]:1>>"
        "[c:1](-C#N)1:[c:2]:[c:3]:[c:4](-[*:5]):[c:6]:[c:7]:1",
        "Introduces a strongly polar longitudinal nitrile group in place of a para-fluoro "
        "substituent, promoting anti-parallel dipolar association and nematic stability.",
    ),
    _EditRule(
        "Terminal –OCH₃ → –CN",
        "–OCH₃ → –CN",
        "Substituents",
        "[c:1](-[O;X2]-[C;H3])1:[c:2]:[c:3]:[c:4](-[*;!#1:5]):[c:6]:[c:7]:1>>"
        "[c:1](-C#N)1:[c:2]:[c:3]:[c:4](-[*:5]):[c:6]:[c:7]:1",
        "Introduces a strongly polar longitudinal nitrile group in place of a para-methoxy "
        "group, promoting nematic order.",
    ),
    # Ring core
    _EditRule(
        "1,4-Phenylene → trans-cyclohexyl",
        "trans-Cy",
        "Ring core",
        "[*:1]-[c:2]1[cH:3][cH:4][c:5](-[*:6])[cH:7][cH:8]1>>"
        "[*:1]-[C@H:2]1[CH2:3][CH2:4][C@H:5](-[*:6])[CH2:7][CH2:8]1",
        "Replaces a benzene ring with a rod-like diequatorial trans-cyclohexane ring "
        "(as in PCH mesogens); effect depends strongly on whether π-conjugation with a "
        "polar head is preserved.",
        max_variants=2,
    ),
    _EditRule(
        "1,4-Cyclohexyl → 1,4-phenylene",
        "Cy → Ph",
        "Ring core",
        "[*:1]-[CH1;R:2]1[CH2;R:3][CH2;R:4][CH1;R:5](-[*:6])[CH2;R:7][CH2;R:8]1>>"
        "[*:1]-[c:2]1[cH:3][cH:4][c:5](-[*:6])[cH:7][cH:8]1",
        "Restores an aromatic 1,4-phenylene ring, increasing π-conjugation and birefringence.",
    ),
    _EditRule(
        "1,4-Phenylene → 2,5-pyrimidine",
        "Pyrimidine",
        "Ring core",
        "[#6:1]-[c:2]1[cH:3][cH:4][c:5](-[#6:6])[cH:7][cH:8]1>>"
        "[#6:1]-[c:2]1[n:3][cH:4][c:5](-[#6:6])[cH:7][n:8]1",
        "Replaces phenylene with a heteroaromatic 2,5-pyrimidine ring, introducing ring "
        "dipoles without adding lateral steric bulk.",
    ),
    _EditRule(
        "Extend core (+1,4-phenylene)",
        "+Phenylene",
        "Ring core",
        "[c:1]!@-[c:2]>>[c:1]-c1ccc(-[c:2])cc1",
        "Extends the rigid rod-like core by one para-phenylene ring (e.g. biphenyl → "
        "terphenyl), strongly raising clearing and melting points.",
    ),
    # Linker
    _EditRule(
        "Insert –COO– ester linker",
        "+ –COO–",
        "Linker",
        "[c:1]!@-[c:2]>>[c:1]-C(=O)O-[c:2]",
        "Inserts a carboxylate ester linkage between aromatic rings, adding a "
        "longitudinal/transverse dipole and semi-flexible step.",
    ),
    _EditRule(
        "Insert –C≡C– tolane linker",
        "+ –C≡C–",
        "Linker",
        "[c:1]!@-[c:2]>>[c:1]-C#C-[c:2]",
        "Inserts a rigid, linear ethynylene (tolane) bridge, extending conjugation length "
        "along the molecular axis.",
    ),
    _EditRule(
        "Ester → direct ring–ring bond",
        "−COO–",
        "Linker",
        "[c:1]-C(=O)O-[c:2]>>[c:1]-[c:2]",
        "Contracts the ester bridge to a direct biaryl bond, increasing core rigidity.",
    ),
    _EditRule(
        "Tolane → direct ring–ring bond",
        "−C≡C–",
        "Linker",
        "[c:1]-C#C-[c:2]>>[c:1]-[c:2]",
        "Contracts the ethynylene bridge to a direct biaryl bond.",
    ),
    _EditRule(
        "Imine (–CH=N–) → –COO– ester",
        "–CH=N– → –COO–",
        "Linker",
        "[c:1]-[CH1]=[N]-[c:2]>>[c:1]-C(=O)O-[c:2]",
        "Replaces a hydrolytically sensitive Schiff-base imine with a chemically stable ester linkage.",
    ),
)

with rdBase.BlockLogs():
    _COMPILED_RULES = tuple(
        (rule, AllChem.ReactionFromSmarts(rule.smarts)) for rule in _RULES
    )
    _ALKYL_TAIL_PATTERN = Chem.MolFromSmarts("[C;H2;!R]-[C;H3]")
    _POLAR_GROUP_PATTERNS = tuple(
        Chem.MolFromSmarts(smarts)
        for smarts in ("[c,C]-C#N", "[c,C]-N=C=S", "[c,C]-OC(F)(F)F", "[c]-F")
    )


def _is_polar_substituent(atom: Chem.Atom) -> bool:
    """Return True when an exocyclic atom represents a classic polar terminal group."""
    num = atom.GetAtomicNum()
    if num == 9:
        return True
    if num == 6 and any(n.GetAtomicNum() == 7 for n in atom.GetNeighbors()):
        return True  # -C#N
    if num == 7 and any(
        n.GetAtomicNum() == 6 and any(x.GetAtomicNum() == 16 for x in n.GetNeighbors())
        for n in atom.GetNeighbors()
    ):
        return True  # -N=C=S
    if num == 8 and any(
        n.GetAtomicNum() == 6 and any(x.GetAtomicNum() == 9 for x in n.GetNeighbors())
        for n in atom.GetNeighbors()
    ):
        return True  # -OCF3 / fluorinated alkoxy
    return False


def _qualify_lateral_f_label(product: Chem.Mol, base_title: str) -> str:
    """Describe the regioisomer site of the newly added aromatic fluorine atom."""
    candidates = [
        atom
        for atom in product.GetAtoms()
        if atom.GetAtomicNum() == 9 and not atom.HasProp("react_atom_idx")
    ]
    if not candidates:
        return base_title
    atom = candidates[0]
    neighbours = atom.GetNeighbors()
    if not neighbours or not neighbours[0].GetIsAromatic():
        return base_title
    ring_carbon = neighbours[0]
    for ortho in ring_carbon.GetNeighbors():
        if not ortho.GetIsAromatic():
            continue
        for sub in ortho.GetNeighbors():
            if sub.GetIdx() == ring_carbon.GetIdx() or sub.GetIsAromatic():
                continue
            if _is_polar_substituent(sub):
                return f"{base_title} (ortho to polar group)"
            if sub.GetAtomicNum() in {6, 8}:
                return f"{base_title} (ortho to tail)"
        if any(
            other.GetIsAromatic()
            and other.GetIdx() != ring_carbon.GetIdx()
            and not product.GetBondBetweenAtoms(ortho.GetIdx(), other.GetIdx()).IsInRing()
            for other in ortho.GetNeighbors()
        ):
            return f"{base_title} (inter-ring ortho)"
    return base_title


def _qualify_cyclohexyl_label(product: Chem.Mol, base_title: str) -> str:
    """Identify whether the newly saturated ring sits on the polar head or tail side."""
    mapped_ring = [
        atom
        for atom in product.GetAtoms()
        if atom.HasProp("old_mapno") and int(atom.GetProp("old_mapno")) in {2, 3, 4, 5, 7, 8}
    ]
    if len(mapped_ring) != 6:
        return base_title
    ring_set = {atom.GetIdx() for atom in mapped_ring}
    substituents = [
        nb
        for atom in mapped_ring
        for nb in atom.GetNeighbors()
        if nb.GetIdx() not in ring_set
    ]
    if any(_is_polar_substituent(nb) for nb in substituents):
        return f"{base_title} (polar ring)"
    if any(
        (nb.GetAtomicNum() == 6 and not nb.GetIsAromatic() and not _is_polar_substituent(nb))
        or (nb.GetAtomicNum() == 8 and any(x.GetAtomicNum() == 6 and not x.GetIsAromatic() for x in nb.GetNeighbors()))
        for nb in substituents
    ):
        return f"{base_title} (tail ring)"
    return f"{base_title} (core ring)"


def _normalise_aromatised_ring(rule: _EditRule, product: Chem.Mol) -> None:
    """Clear inherited tetrahedral state on ring atoms converted from saturated to aromatic."""
    if rule.title != "1,4-Cyclohexyl → 1,4-phenylene":
        return
    for atom in product.GetAtoms():
        if atom.HasProp("old_mapno") and int(atom.GetProp("old_mapno")) in {2, 3, 4, 5, 7, 8}:
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
            atom.SetIsAromatic(True)


def _qualify_title(rule: _EditRule, product: Chem.Mol, variant_index: int) -> str:
    if rule.title == "Add lateral F":
        return _qualify_lateral_f_label(product, rule.title)
    if rule.title == "1,4-Phenylene → trans-cyclohexyl":
        return _qualify_cyclohexyl_label(product, rule.title)
    if rule.max_variants > 1 and variant_index > 1:
        return f"{rule.title} #{variant_index}"
    return rule.title


def propose_structural_edits(
    molecule: Chem.Mol, *, max_edits: int = 14
) -> list[StructuralEdit]:
    """Propose deduplicated one-step liquid-crystal structural edits for ``molecule``.

    Returns an empty list for multi-component inputs (such as salts or mixtures)
    so counterions and co-components are never silently dropped by reaction rules.
    """
    if len(Chem.GetMolFrags(molecule)) > 1:
        return []
    base_smiles = Chem.MolToSmiles(molecule)
    has_alkyl_tail = molecule.HasSubstructMatch(_ALKYL_TAIL_PATTERN)
    seen_smiles: set[str] = {base_smiles}
    by_category: dict[str, list[StructuralEdit]] = {
        cat: [] for cat in EDIT_CATEGORIES if cat != "All regions"
    }

    with rdBase.BlockLogs():
        for rule, reaction in _COMPILED_RULES:
            if rule.fallback_only and has_alkyl_tail:
                continue
            variants = 0
            used_titles: set[str] = set()
            for products in reaction.RunReactants((molecule,)):
                if not products:
                    continue
                product = products[0]
                try:
                    _normalise_aromatised_ring(rule, product)
                    Chem.SanitizeMol(product)
                    raw_title = _qualify_title(rule, product, variants + 1)
                    candidate_smiles = Chem.MolToSmiles(product)
                    canonical_mol = molecule_from_smiles(candidate_smiles)
                    candidate_smiles = Chem.MolToSmiles(canonical_mol)
                except Exception:
                    continue
                if candidate_smiles in seen_smiles:
                    continue
                seen_smiles.add(candidate_smiles)
                variants += 1
                title = raw_title
                if title in used_titles:
                    title = f"{title} #{variants}"
                used_titles.add(title)
                by_category[rule.category].append(
                    StructuralEdit(
                        title=title,
                        short_label=rule.short_label,
                        category=rule.category,
                        rationale=rule.rationale,
                        smiles=candidate_smiles,
                    )
                )
                if variants >= rule.max_variants:
                    break

    # Round-robin across categories first so every applicable molecular region is represented.
    selected: list[StructuralEdit] = []
    buckets = [list(by_category[cat]) for cat in EDIT_CATEGORIES if cat != "All regions"]
    while len(selected) < max_edits and any(buckets):
        for bucket in buckets:
            if bucket and len(selected) < max_edits:
                selected.append(bucket.pop(0))

    # Restore natural category order for "All edits" browsing.
    category_rank = {cat: idx for idx, cat in enumerate(EDIT_CATEGORIES)}
    selected.sort(key=lambda item: category_rank[item.category])
    return selected


def _describe_phase_change(
    base_phases: Sequence[str], cand_phases: Sequence[str]
) -> tuple[str, str]:
    base_set = set(base_phases)
    cand_set = set(cand_phases)
    if not cand_phases:
        if base_phases:
            return f"Loses {'/'.join(base_phases)}", "loss"
        return "Non-mesogenic", "neutral"
    if not base_phases:
        return f"Induces {' → '.join(cand_phases)}", "gain"
    if cand_set == base_set:
        return f"Retains {' → '.join(cand_phases)}", "keep"
    added = [phase for phase in cand_phases if phase not in base_set]
    removed = [phase for phase in base_phases if phase not in cand_set]
    if added and not removed:
        return f"Adds {'/'.join(added)} ({' → '.join(cand_phases)})", "gain"
    return f"{'/'.join(base_phases)} → {' → '.join(cand_phases)}", "shift"


def _finite_prob(value: object) -> float | None:
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return max(0.0, min(1.0, numeric))


def _fmt_value(value: float, fmt: str = ".1f", unit: str = "", signed: bool = False) -> str:
    if not math.isfinite(value):
        return "N/A"
    spec = f"+{fmt}" if signed else fmt
    suffix = f" {unit}" if unit else ""
    return f"{format(value, spec)}{suffix}"


def _finite_diff(after: float, before: float) -> float:
    if math.isfinite(after) and math.isfinite(before):
        return after - before
    return float("nan")


def _prob_delta_pp(after: float | None, before: float | None) -> float:
    if after is not None and before is not None:
        return (after - before) * 100.0
    return float("nan")


def evaluate_and_rank_edits(
    base_summary: Mapping[str, object],
    scored_edits: Sequence[tuple[StructuralEdit, dict[str, object]]],
    goal: str,
) -> list[RankedEdit]:
    """Compute prediction deltas and rank edits according to the selected design goal."""
    base_tm = float(base_summary["Melting"])
    base_tc = float(base_summary["Clearing"])
    base_win = float(base_summary["window"])
    base_probs: Mapping[str, float] = base_summary["probabilities"]  # type: ignore[assignment]
    base_phases: Sequence[str] = base_summary["active_phases"]  # type: ignore[assignment]

    items: list[RankedEdit] = []
    for edit, summary in scored_edits:
        cand_tm = float(summary["Melting"])
        cand_tc = float(summary["Clearing"])
        cand_win = float(summary["window"])
        cand_probs: Mapping[str, float] = summary["probabilities"]  # type: ignore[assignment]
        cand_phases: Sequence[str] = summary["active_phases"]  # type: ignore[assignment]

        top_n_phase, cand_n_opt = max(
            ((code, _finite_prob(cand_probs.get(code))) for code in ("N", "N*")),
            key=lambda pair: pair[1] if pair[1] is not None else -1.0,
        )
        base_n_same = _finite_prob(base_probs.get(top_n_phase))

        top_sm_phase, cand_sm_opt = max(
            ((code, _finite_prob(cand_probs.get(code))) for code in SMECTIC_CODES),
            key=lambda pair: pair[1] if pair[1] is not None else -1.0,
        )
        base_sm_same = _finite_prob(base_probs.get(top_sm_phase))

        cand_n = cand_n_opt if cand_n_opt is not None else float("nan")
        cand_sm = cand_sm_opt if cand_sm_opt is not None else float("nan")
        has_lc = len(cand_phases) > 0 and math.isfinite(cand_win) and cand_win > 0
        change_label, change_kind = _describe_phase_change(base_phases, cand_phases)
        items.append(
            RankedEdit(
                edit=edit,
                summary=summary,
                delta_melting=_finite_diff(cand_tm, base_tm),
                delta_clearing=_finite_diff(cand_tc, base_tc),
                delta_window=_finite_diff(cand_win, base_win),
                top_nematic_phase=top_n_phase,
                nematic_prob=cand_n,
                delta_nematic_pp=_prob_delta_pp(cand_n_opt, base_n_same),
                top_smectic_phase=top_sm_phase,
                smectic_prob=cand_sm,
                delta_smectic_pp=_prob_delta_pp(cand_sm_opt, base_sm_same),
                has_lc=has_lc,
                phase_change=change_label,
                phase_change_kind=change_kind,
            )
        )

    def _safe(value: float, fallback: float = -1e9) -> float:
        return value if math.isfinite(value) else fallback

    if goal == "Widen range":
        items.sort(
            key=lambda r: (
                r.has_lc,
                _safe(float(r.summary["window"])),
                max(_safe(r.nematic_prob, -1.0), _safe(r.smectic_prob, -1.0)),
            ),
            reverse=True,
        )
    elif goal == "Lower Tm ↓":
        items.sort(
            key=lambda r: (
                r.has_lc and math.isfinite(r.delta_melting) and r.delta_melting < 0,
                r.has_lc,
                -_safe(float(r.summary["Melting"]), 1e9),
            ),
            reverse=True,
        )
    elif goal == "Raise Tc ↑":
        items.sort(
            key=lambda r: (r.has_lc, _safe(float(r.summary["Clearing"]))),
            reverse=True,
        )
    elif goal == "Nematic ↑":
        items.sort(
            key=lambda r: (
                _safe(r.nematic_prob, -1.0) - 0.35 * _safe(r.smectic_prob, 0.0),
                _safe(r.nematic_prob, -1.0),
            ),
            reverse=True,
        )
    elif goal == "Smectic ↑":
        items.sort(
            key=lambda r: (_safe(r.smectic_prob, -1.0), _safe(r.delta_smectic_pp, -1e9)),
            reverse=True,
        )
    return items


def summarise_goal_insight(
    base_summary: Mapping[str, object],
    ranked: Sequence[RankedEdit],
    goal: str,
    model: str,
) -> str:
    """Build a concise chemist-facing takeaway matching the actual ranking criterion."""
    if not ranked:
        return (
            "No single-step rule matched this structure yet. Try adding an aromatic ring, "
            "a terminal substituent or an alkyl tail in the editor."
        )
    top = ranked[0]
    title = top.edit.title
    tm = float(top.summary["Melting"])
    tc = float(top.summary["Clearing"])
    win = float(top.summary["window"])
    base_has_lc = len(base_summary.get("active_phases", ())) > 0  # type: ignore[arg-type]

    if goal == "All edits":
        lc_count = sum(1 for item in ranked if item.has_lc)
        return (
            f"{len(ranked)} one-step edits proposed ({lc_count} LC-active under {model}). "
            "Pick a goal above to rank shifts."
        )
    if goal == "Widen range":
        if top.has_lc and math.isfinite(top.delta_window) and top.delta_window > 0:
            return (
                f"Widest LC-active range ({model}): **{title}** — "
                f"**{_fmt_value(win, unit='°C')}** ({_fmt_value(top.delta_window, signed=True)}), "
                f"Tm {_fmt_value(tm)} ({_fmt_value(top.delta_melting, signed=True)}), "
                f"Tc {_fmt_value(tc)} ({_fmt_value(top.delta_clearing, signed=True)})."
            )
        return (
            f"No single step widened a positive LC window; **{title}** ranks first "
            f"({top.phase_change}, {_fmt_value(win, unit='°C')})."
        )
    if goal == "Lower Tm ↓":
        finite_tms = [r for r in ranked if math.isfinite(r.delta_melting)]
        any_lower_all = any(r.delta_melting < 0 for r in finite_tms)
        scope = "among LC-active edits" if top.has_lc else "among shown edits"
        if math.isfinite(top.delta_melting) and top.delta_melting < 0:
            lc_note = "retaining LC" if top.has_lc else ("LC lost" if base_has_lc else "no LC phase predicted")
            return (
                f"Lowest Tm {scope} ({model}): **{title}** — "
                f"**{_fmt_value(tm, unit='°C')}** ({_fmt_value(top.delta_melting, unit='°C', signed=True)}, {lc_note})."
            )
        if finite_tms and not any_lower_all:
            return (
                f"Every edit with a finite prediction raised Tm; **{title}** is lowest {scope} at "
                f"**{_fmt_value(tm, unit='°C')}** ({_fmt_value(top.delta_melting, unit='°C', signed=True)}, {top.phase_change})."
            )
        return (
            f"Lowest Tm {scope} ({model}): **{title}** at "
            f"**{_fmt_value(tm, unit='°C')}** ({_fmt_value(top.delta_melting, unit='°C', signed=True)}, {top.phase_change})."
        )
    if goal == "Raise Tc ↑":
        scope = "among LC-active edits" if top.has_lc else "among shown edits"
        return (
            f"Highest Tc {scope} ({model}): **{title}** — "
            f"**{_fmt_value(tc, unit='°C')}** ({_fmt_value(top.delta_clearing, unit='°C', signed=True)}), "
            f"Tm {_fmt_value(top.delta_melting, unit='°C', signed=True)}."
        )
    if goal == "Nematic ↑":
        p_txt = f"{top.nematic_prob:.0%}" if math.isfinite(top.nematic_prob) else "N/A"
        d_txt = _fmt_value(top.delta_nematic_pp, unit="pp", signed=True)
        return (
            f"Best nematic–smectic balance ({model}): **{title}** — "
            f"**P({top.top_nematic_phase}) {p_txt}** ({d_txt}; {top.phase_change})."
        )
    if goal == "Smectic ↑":
        p_txt = f"{top.smectic_prob:.0%}" if math.isfinite(top.smectic_prob) else "N/A"
        d_txt = _fmt_value(top.delta_smectic_pp, unit="pp", signed=True)
        return (
            f"Strongest smectic probability ({model}): **{title}** — "
            f"**P({top.top_smectic_phase}) {p_txt}** ({d_txt}; {top.phase_change})."
        )
    return f"Top candidate under {model}: **{title}** ({top.phase_change})."
