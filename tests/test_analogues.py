import pytest
from rdkit import Chem

from lc_qspr.analogues import (
    DESIGN_GOALS,
    EDIT_CATEGORIES,
    StructuralEdit,
    evaluate_and_rank_edits,
    propose_structural_edits,
    summarise_goal_insight,
)
from lc_qspr.constants import CHIRAL_PHASE_TYPES
from lc_qspr.structures import (
    changed_substructure,
    molecule_from_smiles,
    structure_svg,
)


def _mock_summary(melting, clearing, phases=(), n_prob=0.1, sm_probs=None):
    probs = {code: 0.01 for code in CHIRAL_PHASE_TYPES}
    probs["N"] = n_prob
    for code, value in (sm_probs or {}).items():
        probs[code] = value
    return {
        "sequence": f"Cr {melting:.2f} {clearing:.2f} is",
        "Melting": melting,
        "Clearing": clearing,
        "window": clearing - melting,
        "transitions": tuple((melting, p, clearing) for p in phases),
        "probabilities": probs,
        "active_phases": tuple(phases),
        "dual_positives": (),
        "warnings": (),
    }


def test_propose_structural_edits_covers_lc_levers_and_avoids_duplicates():
    five_cb = molecule_from_smiles("CCCCCc1ccc(-c2ccc(C#N)cc2)cc1")
    edits = propose_structural_edits(five_cb, max_edits=14)
    assert len(edits) == 14
    smiles_list = [edit.smiles for edit in edits]
    assert len(smiles_list) == len(set(smiles_list))
    assert Chem.MolToSmiles(five_cb) not in smiles_list

    categories = {edit.category for edit in edits}
    assert categories == set(EDIT_CATEGORIES) - {"All regions"}

    for edit in edits:
        parsed = molecule_from_smiles(edit.smiles)
        assert parsed.GetNumAtoms() > 0
        assert edit.rationale

    # Verify true canonical trans-1,4-cyclohexylene isomers (and exclude cis) for both rings.
    cy_edits = [edit for edit in edits if "trans-cyclohexyl" in edit.title]
    assert len(cy_edits) == 2
    cy_smiles = {edit.smiles for edit in cy_edits}
    expected_trans = {
        Chem.MolToSmiles(molecule_from_smiles("CCCCC[C@H]1CC[C@H](c2ccc(C#N)cc2)CC1")),
        Chem.MolToSmiles(molecule_from_smiles("CCCCCc1ccc([C@H]2CC[C@H](C#N)CC2)cc1")),
    }
    forbidden_cis = {
        Chem.MolToSmiles(molecule_from_smiles("CCCCC[C@H]1CC[C@@H](c2ccc(C#N)cc2)CC1")),
        Chem.MolToSmiles(molecule_from_smiles("CCCCCc1ccc([C@H]2CC[C@@H](C#N)CC2)cc1")),
    }
    assert cy_smiles == expected_trans
    assert cy_smiles.isdisjoint(forbidden_cis)
    assert any("polar ring" in edit.title for edit in cy_edits)
    assert any("tail ring" in edit.title for edit in cy_edits)

    # Verify 5CB proposes its chiral 2-methylbutyl isomer CB15 (within full edit list).
    cb15_smiles = Chem.MolToSmiles(molecule_from_smiles("CC[C@H](C)Cc1ccc(-c2ccc(C#N)cc2)cc1"))
    all_5cb_edits = propose_structural_edits(five_cb, max_edits=24)
    assert any(edit.smiles == cb15_smiles for edit in all_5cb_edits)

    # Verify forward -> reverse cyclohexyl -> aromatic round-trip preserves aromaticity.
    for cy_input in (
        "C[C@H]1CC[C@H](C)CC1",
        "C[C@H]1CC[C@@H](C)CC1",
        "CC1CCC(C)CC1",
    ):
        rev = propose_structural_edits(molecule_from_smiles(cy_input), max_edits=20)
        assert any(e.smiles == "Cc1ccc(C)cc1" for e in rev)

    # Verify para-restricted Terminal -F -> -CN does not turn lateral F into ortho-dinitrile.
    lat_f_5cb = molecule_from_smiles("CCCCCc1ccc(-c2ccc(C#N)c(F)c2)cc1")
    lat_f_edits = propose_structural_edits(lat_f_5cb, max_edits=20)
    assert not any(e.short_label == "–F → –CN" for e in lat_f_edits)

    # Verify pre-fluorinated molecules qualify the newly added F site (not existing F).
    terph = molecule_from_smiles("CCCCCc1ccc(-c2ccc(-c3ccc(F)c(F)c3)cc2)cc1")
    terph_lat_f = [e for e in propose_structural_edits(terph, max_edits=20) if e.title.startswith("Add lateral F")]
    assert terph_lat_f
    assert all("ortho to polar group" not in e.title for e in terph_lat_f)

    # Verify -OCF3 ring is classified as polar ring (not tail ring).
    ocf3 = molecule_from_smiles("CCCCCc1ccc(-c2ccc(OC(F)(F)F)cc2)cc1")
    ocf3_cy = {e.title for e in propose_structural_edits(ocf3, max_edits=20) if "trans-cyclohexyl" in e.title}
    assert any("polar ring" in t for t in ocf3_cy)
    assert any("tail ring" in t for t in ocf3_cy)

    # Verify disconnected multi-component inputs (e.g. salts) return no auto-edits.
    salt = Chem.MolFromSmiles("CCCCCc1ccc(C(=O)[O-])cc1.[Na+]")
    assert propose_structural_edits(salt) == []

    # Verify other presets and tiny molecules behave cleanly.
    for smi in (
        "CCCCc1ccc(/N=C/c2ccc(OC)cc2)cc1",
        "CCCCCCc1ccc(C(=O)Oc2ccc(OC)cc2)cc1",
        "CCCCCc1ccc(-c2ccc(-c3ccc(F)c(F)c3)cc2)cc1",
        "CCO",
    ):
        proposed = propose_structural_edits(molecule_from_smiles(smi))
        assert proposed
        for edit in proposed:
            molecule_from_smiles(edit.smiles)

    assert propose_structural_edits(molecule_from_smiles("C")) == []


def test_changed_substructure_and_diff_highlighted_svg():
    five_cb = molecule_from_smiles("CCCCCc1ccc(-c2ccc(C#N)cc2)cc1")
    eight_cb = molecule_from_smiles("CCCCCCCCc1ccc(-c2ccc(C#N)cc2)cc1")
    ethanol = molecule_from_smiles("CCO")

    assert changed_substructure(five_cb, five_cb) == ([], [])
    atoms, bonds = changed_substructure(eight_cb, five_cb)
    assert len(atoms) == 3
    assert len(bonds) >= 3
    # Unrelated tiny molecules should not produce noisy full-molecule highlights.
    assert changed_substructure(ethanol, five_cb) == ([], [])

    plain_svg = structure_svg(eight_cb)
    diff_svg = structure_svg(eight_cb, reference=five_cb)
    assert plain_svg != diff_svg
    assert "<ellipse" in diff_svg or "stroke:#" in diff_svg


def test_evaluate_and_rank_edits_across_all_design_goals():
    base = _mock_summary(30.0, 45.0, phases=("N",), n_prob=0.80, sm_probs={"A": 0.05})
    candidates = [
        (
            StructuralEdit("Wider core", "+Ph", "Ring core", "r1", "c1ccc(-c2ccc(-c3ccccc3)cc2)cc1"),
            _mock_summary(110.0, 190.0, phases=("N",), n_prob=0.95, sm_probs={"A": 0.10}),
        ),
        (
            StructuralEdit("Lower Tm edit", "trans-Cy", "Ring core", "r2", "C1CCC(c2ccccc2)CC1"),
            _mock_summary(20.0, 55.0, phases=("N",), n_prob=0.99, sm_probs={"A": 0.02}),
        ),
        (
            StructuralEdit("Smectic edit", "–CN → –NCS", "Substituents", "r3", "N=C=Sc1ccccc1"),
            _mock_summary(50.0, 75.0, phases=("E",), n_prob=0.05, sm_probs={"E": 0.88}),
        ),
        (
            StructuralEdit("Non-LC edit", "+Lat F", "Substituents", "r4", "Fc1ccccc1"),
            _mock_summary(15.0, 18.0, phases=(), n_prob=0.02, sm_probs={"A": 0.01}),
        ),
    ]

    for goal in DESIGN_GOALS:
        ranked = evaluate_and_rank_edits(base, candidates, goal)
        assert len(ranked) == 4
        insight = summarise_goal_insight(base, ranked, goal, "GATv2 GNN")
        assert insight

    assert evaluate_and_rank_edits(base, candidates, "Widen range")[0].edit.title == "Wider core"
    assert evaluate_and_rank_edits(base, candidates, "Raise Tc ↑")[0].edit.title == "Wider core"
    assert evaluate_and_rank_edits(base, candidates, "Lower Tm ↓")[0].edit.title == "Lower Tm edit"
    assert evaluate_and_rank_edits(base, candidates, "Nematic ↑")[0].edit.title == "Lower Tm edit"
    smectic_top = evaluate_and_rank_edits(base, candidates, "Smectic ↑")[0]
    assert smectic_top.edit.title == "Smectic edit"
    assert smectic_top.top_smectic_phase == "E"
    # Same-phase delta: candidate E (88%) minus base E (1%) = +87.0 pp.
    assert smectic_top.delta_smectic_pp == pytest.approx(87.0)

    # Insight banner must not claim every edit raised Tm when a non-LC edit lowered Tm.
    base_hi_tm = _mock_summary(30.0, 45.0, phases=("N",), n_prob=0.80)
    mixed = [
        (
            StructuralEdit("LC higher Tm", "+Ph", "Ring core", "r1", "c1ccccc1"),
            _mock_summary(35.0, 60.0, phases=("N",), n_prob=0.90),
        ),
        (
            StructuralEdit("Non-LC lower Tm", "–CN → –F", "Substituents", "r2", "Fc1ccccc1"),
            _mock_summary(10.0, 12.0, phases=(), n_prob=0.01),
        ),
    ]
    ranked_tm = evaluate_and_rank_edits(base_hi_tm, mixed, "Lower Tm ↓")
    insight_tm = summarise_goal_insight(base_hi_tm, ranked_tm, "Lower Tm ↓", "GATv2 GNN")
    assert "Every edit" not in insight_tm
    assert "among LC-active edits" in insight_tm

    # Non-finite values must not produce literal nan/inf in insight messages.
    nan_cand = [
        (
            StructuralEdit("Missing values edit", "+X", "Side chain", "r3", "CC"),
            _mock_summary(float("nan"), float("nan"), phases=(), n_prob=float("nan")),
        ),
    ]
    for goal in DESIGN_GOALS:
        r_nan = evaluate_and_rank_edits(base, nan_cand, goal)
        msg = summarise_goal_insight(base, r_nan, goal, "GATv2 GNN")
        assert "nan" not in msg.lower() and "inf" not in msg.lower()
