from io import BytesIO
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from rdkit import Chem

from lc_qspr.batch import SUMMARY_COLUMNS, predict_smiles_list, read_smiles_list
from lc_qspr.constants import CHIRAL_PHASE_TYPES
from lc_qspr.structures import (
    carbon_and_nitrogen_count,
    differs_only_in_stereochemistry,
    molecule_from_smiles,
    molecule_summary,
    structure_svg,
)


def test_sketch_input_keeps_stereochemistry_and_rejects_incomplete_structures():
    smiles = "C[C@H](O)F"
    assert Chem.MolToSmiles(molecule_from_smiles(smiles)) == smiles
    for invalid in (
        "",
        "C1CC",
        "CCO trailing text",
        "*C",
        "C[C@H](F)C[C@H](O)Cl |a:4,&1:1|",
        "C[C@H](F)C[C@H](O)Cl |o1:1,4|",
    ):
        with pytest.raises(ValueError):
            molecule_from_smiles(invalid)


def test_editor_reference_and_model_switch_use_matching_predictions():
    pytest.importorskip("streamlit_ketcher_editor")
    pytest.importorskip("torch_geometric")
    from streamlit.testing.v1 import AppTest

    from lc_qspr.gnn import predict_gnn_smiles
    from lc_qspr.prediction import predict_smiles

    app_path = Path(__file__).resolve().parents[1] / "demo" / "streamlit_app.py"
    app = AppTest.from_file(app_path, default_timeout=60).run()

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception

    app.text_input[0].set_value("OCC")
    click("Load reference")
    assert app.session_state["reference"] == "CCO"
    click("6CB")
    edited = app.session_state["editor_seed"]
    molecules = ["CCO", edited]
    for model, expected in (
        ("GATv2 GNN", predict_gnn_smiles(molecules, "models/GATv2Conv_phase_temp_cv0.pt", device="cpu")),
        ("CatBoost", predict_smiles(molecules)),
    ):
        app.get("button_group")[0].set_value(model).run()
        assert not app.error
        assert app.session_state["editor_seed"] == edited
        for target, metric in zip(("Melting", "Clearing"), app.metric, strict=True):
            original, modified = expected[f"pred_{target}"]
            assert metric.value == f"{modified:.1f} °C"
            assert metric.delta == f"{modified - original:+.1f} °C"

    click("Use edited structure as reference")
    assert app.session_state["reference"] == edited
    assert all(not metric.delta for metric in app.metric)
    click("8CB")
    click("Restore reference")
    assert app.session_state["editor_seed"] == edited
    app.text_input[0].set_value("C1(")
    click("Load reference")
    assert app.error
    assert app.session_state["reference"] == edited


def test_batch_inputs_and_alignment():
    raw = 'ID,smiles\r\n001,OCC\r\n"two, β",C1CC\r\n003,CCO\r\n004,\r\n'
    inputs = read_smiles_list("list.csv", raw.encode("utf-8-sig"))
    assert inputs["ID"].tolist() == ["001", "two, β", "003", "004"]
    assert read_smiles_list("list.txt", b"CCO\n\nCC\r\n")["SMILES"].tolist() == ["CCO", "CC"]
    assert read_smiles_list("list.csv", b"CCO\nCC\n")["SMILES"].tolist() == ["CCO", "CC"]
    for invalid in (
        b"",
        b"SMILES\n",
        b"name,value\nx,y\n",
        b"ID,SMILES, id \n1,CCO,2\n",
        b"ID;SMILES\n5CB;CCCCCc1ccc(-c2ccc(C#N)cc2)cc1\n",
        b"ID\tSMILES\n5CB\tCCCCCc1ccc(-c2ccc(C#N)cc2)cc1\n",
    ):
        with pytest.raises(ValueError):
            read_smiles_list("list.csv", invalid)

    def predict(smiles):
        assert smiles == ["CCO"]
        return pd.DataFrame(
            [["CCO", "Cr 10.00 is", 10.0, 20.0]], columns=["SMILES", *SUMMARY_COLUMNS]
        )

    result = predict_smiles_list(inputs, predict, "CatBoost")
    assert result["SMILES"].tolist() == ["OCC", "C1CC", "CCO", ""]
    assert result["ID"].tolist() == inputs["ID"].tolist()
    assert result["error"].ne("").tolist() == [False, True, False, True]
    assert result.loc[[0, 2], "pred_Melting"].tolist() == [10.0, 10.0]
    assert result.loc[[1, 3], SUMMARY_COLUMNS].isna().all().all()
    invalid_only = predict_smiles_list(inputs.iloc[[1, 3]], predict, "CatBoost")
    assert invalid_only["error"].ne("").all()
    assert invalid_only[SUMMARY_COLUMNS].isna().all().all()


def test_smi_preserves_names_and_extended_smiles():
    contents = "CCO\t001\nCC\nOCC Éthanol sample\nCC |$C1;C2$| atoms 1 and 2\n"
    inputs = read_smiles_list("named.smi", contents.encode())
    assert inputs["SMILES"].tolist() == ["CCO", "CC", "OCC", "CC |$C1;C2$|"]
    assert inputs["ID"].tolist() == ["001", "", "Éthanol sample", "atoms 1 and 2"]
    assert read_smiles_list("unnamed.smi", b"CCO\nCC\n").columns.tolist() == ["SMILES"]

    malformed = read_smiles_list(
        "malformed.smi",
        b"CC |$C1;C2$ atoms 1 and 2\nCC |$C1;C2$|extra\n",
    )
    assert malformed["SMILES"].tolist() == [
        "CC |$C1;C2$ atoms 1 and 2",
        "CC |$C1;C2$|extra",
    ]
    assert "ID" not in malformed.columns


def test_batch_upload_model_switch_and_download(monkeypatch):
    pytest.importorskip("streamlit_ketcher_editor")
    pytest.importorskip("torch_geometric")
    from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
    from streamlit.testing.v1 import AppTest

    from lc_qspr.gnn import predict_gnn_smiles
    from lc_qspr.prediction import predict_smiles

    media = MemoryMediaFileStorage("/mock/media")
    monkeypatch.setattr("streamlit.testing.v1.app_test.MemoryMediaFileStorage", lambda endpoint: media)
    app_path = Path(__file__).resolve().parents[1] / "demo" / "streamlit_app.py"
    app = AppTest.from_file(app_path, default_timeout=60).run()
    uploaded = ("list.csv", b"ID,SMILES\n001,CCO\n002,C1CC\n003,OCC\n", "text/csv")
    app.file_uploader[0].set_value(uploaded).run()
    for model, expected in (
        ("GATv2 GNN", predict_gnn_smiles(["CCO"], "models/GATv2Conv_phase_temp_cv0.pt", device="cpu")),
        ("CatBoost", predict_smiles(["CCO"])),
    ):
        app.get("button_group")[0].set_value(model).run()
        assert not app.get("download_button")
        next(button for button in app.button if button.label == "Predict list").click().run()
        assert not app.exception and not app.error
        result = app.dataframe[0].value
        assert result["model"].tolist() == [model] * 3
        assert result["ID"].tolist() == ["001", "002", "003"]
        assert result["error"].ne("").tolist() == [False, True, False]
        assert result.loc[[0, 2], "pred_Clearing"].tolist() == pytest.approx([expected.at[0, "pred_Clearing"]] * 2)
        download = app.get("download_button")[0]
        assert download.label == "Download results (CSV)"
        saved = media.get_file(Path(download.proto.url).name)
        assert saved.mimetype == "text/csv"
        assert saved.filename == f"list-{model.split()[0].lower()}-predictions.csv"
        exported = pd.read_csv(
            BytesIO(saved.content), dtype={"ID": str}, keep_default_na=False,
            na_values={column: [""] for column in SUMMARY_COLUMNS},
        )
        pd.testing.assert_frame_equal(exported, result, check_dtype=False)
    app.file_uploader[0].set_value(("list.csv", b"SMILES\nCC\n", "text/csv")).run()
    assert not app.get("download_button")
    assert not app.dataframe


def test_molecule_summary_and_transparent_svg():
    five_cb = molecule_from_smiles("CCCCCc1ccc(-c2ccc(C#N)cc2)cc1")
    five_summary = molecule_summary(five_cb)
    assert five_summary["formula"] == "C18H19N"
    assert five_summary["formula_html"] == "C<sub>18</sub>H<sub>19</sub>N"
    assert five_summary["heavy_atoms"] == 19
    assert five_summary["rings"] == 2
    assert five_summary["chiral_centres"] == 0
    assert five_summary["molecular_weight"] == pytest.approx(249.36, abs=0.1)

    cb15 = molecule_from_smiles("CC[C@H](C)Cc1ccc(-c2ccc(C#N)cc2)cc1")
    assert molecule_summary(cb15)["chiral_centres"] == 1

    svg = structure_svg(five_cb)
    assert "<svg" in svg
    assert "rect style='opacity:1.0;fill:#FFFFFF" not in svg


def test_html_helpers_escape_tooltips_clamp_bars_and_order_probabilities():
    pytest.importorskip("streamlit_ketcher_editor")
    app_path = Path(__file__).resolve().parents[1] / "demo" / "streamlit_app.py"
    spec = importlib.util.spec_from_file_location("lc_qspr_demo_app", app_path)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    probs = {phase: 0.02 for phase in CHIRAL_PHASE_TYPES}
    probs["N"] = 0.85
    probs["A"] = 0.48
    original = {
        "sequence": "Cr 30.00 is",
        "Melting": 30.0,
        "Clearing": 12.0,
        "window": -18.0,
        "transitions": ((20.0, 'N"<x>', 28.0),),
        "probabilities": probs,
        "active_phases": ('N"<x>',),
    }
    axis_min, axis_max = demo.temperature_axis(original)
    assert axis_min < 12.0 and axis_max > 30.0
    assert axis_max - axis_min >= 25.0

    seq_html = demo.phase_sequence_html(original)
    assert "N&quot;&lt;x&gt;" in seq_html
    assert 'data-tooltip-align="left"' in seq_html
    assert 'data-tooltip-align="right"' in seq_html

    bar_html = demo.temperature_bar_html(original, axis_min, axis_max)
    assert "Clearing &lt; melting" in bar_html
    assert "zone-mesophase" in bar_html
    # Isotropic zone must start at max(Tm, Tc), not at Tc when clearing < melting.
    assert "left:0%;width:" in bar_html
    tm_width = float(bar_html.split('zone-solid" style="left:0%;width:')[1].split("%")[0])
    is_left = float(bar_html.split('zone-isotropic" style="left:')[1].split("%")[0])
    assert is_left >= tm_width

    # Non-finite prediction values must not crash or format as phase badges.
    nan_summary = {
        **original,
        "Melting": float("nan"),
        "Clearing": 20.0,
        "window": float("nan"),
        "transitions": (),
        "active_phases": (),
    }
    assert "N/A" in demo.phase_sequence_html(nan_summary)
    assert demo._window_display(nan_summary) == ("Clearing − Melting", " (undefined)")

    no_meso = {**original, "Melting": 20.0, "Clearing": 25.0, "window": 5.0, "transitions": (), "active_phases": ()}
    assert demo._window_display(no_meso) == ("Clearing − Melting", " (no mesophase predicted)")

    modified_probs = dict(probs)
    modified_probs["C"] = 0.92
    modified_probs["N*"] = 0.62
    modified = {
        **original,
        "probabilities": modified_probs,
        "transitions": ((18.0, "C", 29.0), (20.0, "N", 28.0)),
        "active_phases": ("C", "N"),
        "dual_positives": ("N",),
    }
    table_html = demo.phase_probability_table_html(original, modified, True)
    assert table_html.index(">C<") < table_html.index(">N<") < table_html.index(">A<")
    assert "pp<" in table_html
    assert "Also ≥ 50%" in table_html
    assert '<th class="num-col">Edited</th>' in table_html
    assert "prob-row-last" in table_html

    batch_df = pd.DataFrame([
        {"ID": "M1", "SMILES": "CCCCCc1ccc(-c2ccc(C#N)cc2)cc1", "predicted_phase_sequence": "Cr 28.29 29.64 N 43.23 43.24 is", "pred_Melting": 28.29, "pred_Clearing": 43.24, "model": "GATv2 GNN", "error": ""},
        {"ID": "N1", "SMILES": "CCO", "predicted_phase_sequence": "Cr 40.75 41.55 is", "pred_Melting": 40.75, "pred_Clearing": 41.55, "model": "GATv2 GNN", "error": ""},
        {"ID": "E1", "SMILES": "C1(", "predicted_phase_sequence": pd.NA, "pred_Melting": float("nan"), "pred_Clearing": float("nan"), "model": "GATv2 GNN", "error": "Invalid SMILES"},
    ])
    summary_html = demo.batch_summary_html(batch_df, "GATv2 GNN")
    assert "2 / 3" in summary_html
    assert '>Predicted mesogens</span><span class="stat-value">1</span>' in summary_html
    assert '>Input errors</span><span class="stat-value">1</span>' in summary_html
    assert "fewer than 12 C + N atoms" in summary_html


def test_stereochemistry_detection_and_catboost_invariance():
    from lc_qspr.prediction import predict_smiles

    flat = molecule_from_smiles("CCC(C)Cc1ccc(-c2ccc(C#N)cc2)cc1")
    enantiomer_s = molecule_from_smiles("CC[C@H](C)Cc1ccc(-c2ccc(C#N)cc2)cc1")
    enantiomer_r = molecule_from_smiles("CC[C@@H](C)Cc1ccc(-c2ccc(C#N)cc2)cc1")
    assert differs_only_in_stereochemistry(enantiomer_s, enantiomer_r)
    assert differs_only_in_stereochemistry(enantiomer_s, flat)
    assert not differs_only_in_stereochemistry(flat, flat)
    assert carbon_and_nitrogen_count(molecule_from_smiles("CCO")) == 2

    predictions = predict_smiles([Chem.MolToSmiles(m) for m in (flat, enantiomer_s, enantiomer_r)])
    assert predictions["pred_Melting"].nunique() == 1
    assert predictions["pred_Clearing"].nunique() == 1
    assert predictions["prob_Ntype"].nunique() == 1


def test_sample_batch_workflow_and_upload_override():
    pytest.importorskip("streamlit_ketcher_editor")
    pytest.importorskip("torch_geometric")
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "demo" / "streamlit_app.py"
    app = AppTest.from_file(app_path, default_timeout=60).run()
    assert not app.dataframe
    assert not app.get("download_button")

    next(button for button in app.button if button.label == "Load sample batch").click().run()
    assert not app.exception
    assert not app.dataframe
    assert not app.get("download_button")

    next(button for button in app.button if button.label == "Predict list").click().run()
    assert not app.exception and not app.error
    sample_table = app.dataframe[0].value
    assert len(sample_table) == 5
    assert sample_table["ID"].tolist()[:3] == ["5CB", "8CB", "CB15"]
    assert sample_table["error"].eq("").all()
    assert len(app.get("download_button")) == 1

    # Uploading a real file replaces the built-in sample batch and clears old outputs.
    app.file_uploader[0].set_value(("override.csv", b"ID,SMILES\nX1,CCO\n", "text/csv")).run()
    assert "sample_batch" not in app.session_state
    assert not app.dataframe
    assert not app.get("download_button")

    # Loading the sample batch while a file is uploaded clears the uploader and shows the sample.
    next(button for button in app.button if button.label == "Load sample batch").click().run()
    assert "sample_batch" in app.session_state
    assert any("lc-qspr-sample.csv" in info.value for info in app.info)

    # Preview warnings appear immediately before clicking Predict list.
    app.file_uploader[0].set_value(("bad.csv", b"ID;SMILES\n1;CCO\n", "text/csv")).run()
    assert any("not comma-separated" in warn.value for warn in app.warning)
    app.file_uploader[0].set_value(("enc.csv", b"\xff\xfe", "text/csv")).run()
    assert any("UTF-8" in warn.value for warn in app.warning)
