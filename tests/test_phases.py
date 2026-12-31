from lc_qspr.constants import CHIRAL_PHASE_TYPES
from lc_qspr.phases import (
    PHASE_INFO,
    extract_phase_bounds,
    extract_phase_probabilities,
    extract_phase_transitions,
    find_dual_positive_phases,
    format_phase_sequence,
    prediction_warnings,
)


def test_format_phase_sequence_orders_transitions():
    row = {
        "pred_Melting": 76.8,
        "pred_Clearing": 119.8,
        "pred_Atype": 1,
        "pred_Am": 76.8,
        "pred_Ap": 112.5,
        "pred_Ntype": 0,
        "pred_N*type": 1,
        "pred_Nm": 112.5,
        "pred_Np": 119.8,
    }

    assert extract_phase_transitions(row) == [
        (76.8, "A", 112.5),
        (112.5, "N*", 119.8),
    ]
    assert format_phase_sequence(row) == "Cr 76.80 76.80 A 112.50 112.50 N* 119.80 119.80 is"


def test_dual_positive_phase_selects_higher_probability_and_reports_conflict():
    row = {
        "pred_Melting": 20.0,
        "pred_Clearing": 55.0,
        "pred_Ntype": 1,
        "prob_Ntype": 0.55,
        "pred_N*type": 1,
        "prob_N*type": 0.91,
        "pred_Nm": 25.0,
        "pred_Np": 50.0,
    }
    assert find_dual_positive_phases(row) == ["N"]
    assert extract_phase_transitions(row) == [(25.0, "N*", 50.0)]
    assert format_phase_sequence(row) == "Cr 20.00 25.00 N* 50.00 55.00 is"

    # Legacy class 2 on the base target maps directly to the starred label.
    legacy = {
        "pred_Melting": 20.0,
        "pred_Clearing": 55.0,
        "pred_Ntype": 2,
        "pred_Nm": 25.0,
        "pred_Np": 50.0,
    }
    assert find_dual_positive_phases(legacy) == []
    assert extract_phase_transitions(legacy) == [(25.0, "N*", 50.0)]


def test_prediction_warnings_flag_non_finite_and_inconsistent_temperatures():
    assert prediction_warnings(-15.0, 20.0, [(-10.0, "N", 18.0)]) == []
    assert any("below absolute zero" in msg for msg in prediction_warnings(-300.0, 20.0, []))
    assert any("non-finite" in msg for msg in prediction_warnings(float("nan"), 20.0, []))
    assert any("below melting" in msg for msg in prediction_warnings(40.0, 20.0, []))
    assert any("Reversed" in msg for msg in prediction_warnings(10.0, 50.0, [(45.0, "N", 30.0)]))


def test_phase_info_covers_bounds_and_all_chiral_phase_targets():
    expected = {"Cr", "is", *CHIRAL_PHASE_TYPES}
    assert expected.issubset(PHASE_INFO)
    for code in expected:
        info = PHASE_INFO[code]
        assert info.code == code
        assert info.name
        assert info.description
        assert info.category in {"solid", "nematic", "smectic", "discotic", "blue", "isotropic"}


def test_extract_phase_probabilities_supports_catboost_and_gnn_columns():
    catboost_row = {f"prob_{phase}type": 0.1 for phase in CHIRAL_PHASE_TYPES}
    catboost_row["prob_Ntype"] = 0.87
    catboost_row["prob_Atype"] = 0.42
    cb_probs = extract_phase_probabilities(catboost_row)
    assert set(cb_probs) == set(CHIRAL_PHASE_TYPES)
    assert cb_probs["N"] == 0.87
    assert cb_probs["A"] == 0.42

    gnn_row = {f"pos_conf_{phase}type": 0.05 for phase in CHIRAL_PHASE_TYPES}
    gnn_row["pos_conf_N*type"] = 0.73
    gnn_probs = extract_phase_probabilities(gnn_row)
    assert set(gnn_probs) == set(CHIRAL_PHASE_TYPES)
    assert gnn_probs["N*"] == 0.73
    assert gnn_probs["BP"] == 0.05

    fallback_row = {"pred_Ntype": 1, "pred_Atype": 0}
    fallback_probs = extract_phase_probabilities(fallback_row)
    assert fallback_probs["N"] == 1.0
    assert fallback_probs["A"] == 0.0


def test_extract_phase_bounds_covers_all_targets_and_chiral_sharing():
    import math

    row = {
        "pred_Nm": 29.6,
        "pred_Np": 43.2,
        "pred_Am": 25.7,
        "pred_Ap": 37.4,
        "pred_Fm": 32.6,
        "pred_Fp": 32.3,
    }
    bounds = extract_phase_bounds(row)
    assert set(bounds) == set(CHIRAL_PHASE_TYPES)
    assert bounds["N"] == (29.6, 43.2)
    assert bounds["N*"] == (29.6, 43.2)
    assert bounds["A"] == (25.7, 37.4)
    assert bounds["F"] == (32.6, 32.3)
    assert bounds["F*"] == (32.6, 32.3)
    assert all(math.isnan(value) for value in bounds["BP"])

