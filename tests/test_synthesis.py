"""Checks for the fourteenth batch: one synthesis table from one fit, with each component's own orientations.

Run with:  python tests/test_synthesis.py
Each component's orientations from its own areas (per-area ACOM results) or its own mask pixels (whole-scan
results of the scan's shape); the labels with margins in the synthesis (a cell per candidate when undecided) and
in texture pooling; the refusal of inputs from different fits; the report and run record; the ACOM helper that
saves each per-area dataset's sources and fit ID; and the q factor in the first-place test. Each check builds
small synthetic data in a temporary folder.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from sendepsic import guarantees, synthetic, texture
from sendepsic.acom import area_result_entries
from sendepsic.labels import scale_to_peaks, NO_PHASE
from sendepsic.synthesis import (synthesis_table, comprehensive_scientific_synthesis, phase_info, component_labels,
                                 check_one_fit as one_fit)
import test_phase_margins as tpm

SCANS = guarantees.SYNTHESIS_SCANS
_INFOS = {}


def quiet(fn, *args, **kwargs):
    import matplotlib.pyplot as plt
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(*args, **kwargs)
    plt.close("all")
    return out


def infos(tmp):
    """Symmetry of a simple cubic crystal (both planted phases A and B are simple cubic)."""
    if not _INFOS:
        import py4DSTEM
        for name, a in (("A", 4.0), ("B", 5.0)):
            path = os.path.join(tmp, name + ".cif")
            synthetic.write_cubic_cif(path, a)
            crystal = quiet(py4DSTEM.process.diffraction.Crystal.from_CIF, path)
            _INFOS[name] = phase_info(crystal)
    return _INFOS


def table(tmp, rpa, pa, acom, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, info = synthesis_table(rpa, pa, acom, infos=infos(tmp), **kwargs)
    return {(r["Scan"], r["Component"]): r for _, r in t.iterrows()}, t, info


def check_own_areas_per_area(tmp):
    """Per-area ACOM: each component's cell in a scan pools only its own areas there, weighted by pixel count.
    LV1 in scan 1 has 300 px along <001> and 100 px along <011>: <001> 75%; LV2 is <111> everywhere."""
    rpa, pa, per_area, _ = guarantees.planted_synthesis_inputs()
    rows, _, _ = table(tmp, rpa, pa, per_area)
    assert rows[(SCANS[0], "LV1")]["Beam (Out-of-Plane)"].startswith("⟨001⟩ 75%"), rows[(SCANS[0], "LV1")]
    assert rows[(SCANS[0], "LV1")]["Orientation From"] == "2 areas (400 px)"
    assert rows[(SCANS[1], "LV1")]["Beam (Out-of-Plane)"].startswith("⟨001⟩ 100%")
    assert rows[(SCANS[1], "LV1")]["Orientation From"] == "1 area (200 px)"
    for sc in SCANS:
        assert rows[(sc, "LV2")]["Beam (Out-of-Plane)"].startswith("⟨111⟩ 100%"), rows[(sc, "LV2")]
    # pattern sources by file index when the scan names are not saved
    no_names = dict(per_area)
    for k in [k for k in per_area if k.endswith("_source")]:
        no_names[k] = dict(per_area[k], scan=[])
    rows2, _, _ = table(tmp, rpa, pa, no_names)
    assert rows2[(SCANS[0], "LV1")]["Beam (Out-of-Plane)"] == rows[(SCANS[0], "LV1")]["Beam (Out-of-Plane)"]
    # without sources the cell says why it is empty
    bare = {k: v for k, v in per_area.items() if not k.endswith("_source")}
    rows3, _, _ = table(tmp, rpa, pa, bare)
    assert rows3[(SCANS[0], "LV1")]["Beam (Out-of-Plane)"] == "N/A"
    assert "does not record which scan" in rows3[(SCANS[0], "LV1")]["Orientation From"]


def check_own_pixels_whole_scan(tmp):
    """Whole-scan ACOM: only the component's mask pixels count, and only when the map has the scan's shape."""
    rpa, pa, _, whole = guarantees.planted_synthesis_inputs()
    rows, _, _ = table(tmp, rpa, pa, whole)
    assert rows[(SCANS[0], "LV1")]["Beam (Out-of-Plane)"].startswith("⟨001⟩ 100%")
    assert rows[(SCANS[0], "LV2")]["Beam (Out-of-Plane)"].startswith("⟨111⟩ 100%")
    assert rows[(SCANS[0], "LV1")]["Orientation From"] == "8 scan pixels in the mask"
    assert rows[(SCANS[1], "LV1")]["Beam (Out-of-Plane)"] == "N/A"      # no whole-scan result for scan 2
    small = {SCANS[0] + "_orientation_maps": {"A": guarantees._orientation_map(np.tile([0.0, 0.0, 1.0], (2, 2, 1)))}}
    rows2, _, _ = table(tmp, rpa, pa, small)
    assert rows2[(SCANS[0], "LV1")]["Beam (Out-of-Plane)"] == "N/A"
    assert "cannot be picked" in rows2[(SCANS[0], "LV1")]["Orientation From"]


def check_labels_with_margins(tmp):
    """The synthesis takes the labels with margins: an undecided component gets a cell per candidate, "no
    crystalline phase" none; today's rules stay selectable; the chosen labels must have been made."""
    rpa, pa, per_area, _ = guarantees.planted_synthesis_inputs()
    t = pa.margin_labels.copy()
    t.loc[1, ["status", "label", "candidates"]] = ["undecided", "undecided between A and B", "A, B"]
    per_area["run_2D_DP_sub_index_1_LV2_clustering_orientation_maps"]["B"] = \
        guarantees._orientation_map([(0, 0, 1)] * 2)
    pa.margin_labels = t
    rows, _, _ = table(tmp, rpa, pa, per_area, label_rule="margins")
    cell = rows[(SCANS[0], "LV2")]["Beam (Out-of-Plane)"]
    assert cell.startswith("A: ⟨111⟩ 100%") and "; B: ⟨001⟩ 100%" in cell, cell
    assert rows[(SCANS[0], "LV2")]["Label From"] == "labels with margins"
    t.loc[0, ["status", "label", "candidates"]] = ["no crystalline phase", NO_PHASE, ""]
    rows, _, _ = table(tmp, rpa, pa, per_area, label_rule="margins")
    assert rows[(SCANS[0], "LV1")]["Beam (Out-of-Plane)"] == "-"
    assert rows[(SCANS[0], "LV1")]["Orientation From"] == "no phase to match"
    # today's rules
    pa.frequency_winners = {"SI1": {"LV1": "A", "LV2": "B"}}
    rows, _, _ = table(tmp, rpa, pa, per_area, label_rule="frequency")
    assert rows[(SCANS[0], "LV2")]["Label"] == "B" and rows[(SCANS[0], "LV2")]["Label From"] == "Frequency rule"
    assert rows[(SCANS[0], "LV2")]["Beam (Out-of-Plane)"].startswith("⟨001⟩ 100%")
    del pa.margin_labels, pa.together_labels
    for bad in (dict(), dict(label_rule="margins"), dict(label_rule="best")):
        try:
            table(tmp, rpa, pa, per_area, **bad)
            raise AssertionError("accepted %s" % bad)
        except ValueError:
            pass
    # texture pooling with the labels with margins: labeled components only
    datasets = ["run_2D_DP_sub_index_1_LV1_clustering", "run_2D_DP_sub_index_1_LV2_clustering",
                "run_2D_DP_sub_index_2_LV1_clustering"]
    margins = pd.DataFrame([dict(sample="SI1", component="LV1", status="labeled", label="A"),
                            dict(sample="SI1", component="LV2", status="undecided", label="undecided between A and B"),
                            dict(sample="SI2", component="LV1", status="no crystalline phase", label=NO_PHASE)])
    assert texture.labels_from_margins(margins, datasets) == {datasets[0]: "A"}
    path = os.path.join(tmp, "labels_with_margins.csv")
    margins.to_csv(path, index=False)
    assert texture.labels_from_margins(path, datasets) == {datasets[0]: "A"}


def check_refuses_other_fits(tmp):
    """Inputs from different fits are refused, naming the IDs, unless allow_mixed with a reason; inputs without a
    fit ID give a warning."""
    rpa, pa, per_area, _ = guarantees.planted_synthesis_inputs()
    pa.fit_id = "otherfit"
    try:
        table(tmp, rpa, pa, per_area)
        raise AssertionError("joined different fits")
    except ValueError as err:
        assert "planted" in str(err) and "otherfit" in str(err), err
    try:
        table(tmp, rpa, pa, per_area, allow_mixed=True)
        raise AssertionError("joined without a reason")
    except ValueError as err:
        assert "reason" in str(err)
    _, t, info = table(tmp, rpa, pa, per_area, allow_mixed=True, reason="test")
    assert info["fit"]["mixed"] and info["fit"]["reason"] == "test" and len(t) == 4
    pa.fit_id = "planted"
    per_area["run_2D_DP_sub_index_1_LV2_clustering_fit_id"] = "acomfit"
    try:
        table(tmp, rpa, pa, per_area)
        raise AssertionError("joined ACOM patterns of another fit")
    except ValueError as err:
        assert "acomfit" in str(err) and "LV2" in str(err), err
    per_area["run_2D_DP_sub_index_1_LV2_clustering_fit_id"] = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info = one_fit(rpa, pa, per_area, {(1, 2): "run_2D_DP_sub_index_1_LV2_clustering"})
    assert info["missing"] == ["run_2D_DP_sub_index_1_LV2_clustering"] and not info["mixed"]
    assert any("No fit ID recorded" in str(w.message) for w in caught)


def check_report_and_record(tmp):
    """The report names the fit, the mask rule, the label rule, the CIF library and the ACOM settings; the run
    folder holds the table, the report and the run record."""
    rpa, pa, per_area, _ = guarantees.planted_synthesis_inputs()
    acom_path = os.path.join(tmp, "ACOM_result.pkl")
    import pickle
    with open(acom_path, "wb") as f:
        pickle.dump(per_area, f)
    out = os.path.join(tmp, "synthesis_runs")
    from sendepsic import synthesis
    synthesis_infos = synthesis.phase_infos
    synthesis.phase_infos = lambda cif_paths, min_correlation=0.0: infos(tmp)
    try:
        report = quiet(comprehensive_scientific_synthesis, rpa, pa, acom_path, cif_paths=["A.cif"], output_dir=out)
    finally:
        synthesis.phase_infos = synthesis_infos
    for text in ("`planted`", "planted masks", "read from all components of a sample together", "planted-library", "disk_threshold 0.1",
                 "beam_energy_kv 300", "⟨001⟩ 75%", "| Sample | Scan | Component | Label | Label From |"):
        assert text in report, text
    run = os.path.join(out, os.listdir(out)[0])
    assert sorted(os.listdir(run)) == ["run_record.json", "synthesis_report.md", "synthesis_table.csv"]
    with open(os.path.join(run, "run_record.json")) as f:
        record = json.load(f)
    assert record["kind"] == "synthesis" and record["inputs"]["label_rule"] == "together"
    step = record["steps"][-1]
    assert step["settings"]["fit"]["ids"] and step["resolved"]["rows"] == 4
    assert len(pd.read_csv(os.path.join(run, "synthesis_table.csv"))) == 4


def check_area_result_entries(tmp):
    """The ACOM helper keeps each pattern's pixel count and source, and the fit that made the patterns."""
    import hyperspy.api as hs
    s = hs.signals.Signal2D(np.zeros((3, 4, 4)))
    s.metadata.set_item("Signal.fit_id", "abc123")
    s.metadata.set_item("Signal.num_pixel", np.array([10, 20, 30]))
    s.metadata.set_item("Signal.source_scan", ",".join(SCANS[:1] * 2 + SCANS[1:]))
    s.metadata.set_item("Signal.source_file_index", np.array([0, 0, 1]))
    s.metadata.set_item("Signal.source_area", np.array([0, 1, 0]))
    res = {"orientation_maps": {"A": None}, "image_orientations": {}, "settings": {"disk_threshold": 0.1}}
    e = area_result_entries("run_2D_DP_sub_index_1_LV1_clustering", s, res)
    name = "run_2D_DP_sub_index_1_LV1_clustering"
    assert e[name + "_fit_id"] == "abc123" and list(e[name + "_num_pixel"]) == [10, 20, 30]
    assert e[name + "_source"]["scan"] == [SCANS[0], SCANS[0], SCANS[1]]
    assert list(e[name + "_source"]["file_index"]) == [0, 0, 1] and list(e[name + "_source"]["area"]) == [0, 1, 0]
    old = hs.signals.Signal2D(np.zeros((1, 4, 4)))
    e = area_result_entries(name, old, res)
    assert e[name + "_fit_id"] is None and name + "_source" not in e and name + "_num_pixel" not in e


def check_today_labels_kept(tmp):
    """label_rule="today" gives the order the synthesis used before (Median, else Frequency, else Diff)."""
    from types import SimpleNamespace
    pa = SimpleNamespace(match_results=[[None]], frequency_winners={"SI1": {"LV1": "A"}})
    labels = component_labels(pa, 1, 2, "today")
    assert labels[(0, "LV1")] == ("A", ["A"], "Frequency rule")
    assert labels[(0, "LV2")] == ("Unknown", [], "Frequency rule")
    pa.median_winners = {"SI1": {"LV1": "B", "LV2": "A"}}
    assert component_labels(pa, 1, 2, "today")[(0, "LV1")] == ("B", ["B"], "Median rule")


def check_scaled_first_place(tmp):
    """The first-place test with each structure's own q factor: a CIF 3% off the data keeps its label; with
    scaled_first_place=False it is undecided between A_offset and B, as in the thirteenth batch."""
    peaks = np.array([0.25, 0.3536, 0.433]) * 1.03
    refl = {"A": np.array([0.25, 0.3536, 0.433, 0.5]), "B": np.array([0.2, 0.2828, 0.3464, 0.4, 0.4472])}
    scaled, f = scale_to_peaks(peaks, refl, 0.05)
    assert abs(f["A"] - 1.03) < 1e-6 and np.allclose(scaled["A"], refl["A"] * f["A"])
    assert scale_to_peaks(peaks, refl, 0.0)[1] == {"A": 1.0, "B": 1.0}
    assert scale_to_peaks(peaks, {"C": np.array([])}, 0.05)[1] == {"C": 1.0}
    phases_expect = {"A": "A_offset", "B": "B", "none": NO_PHASE}
    pa, t, phases = tpm._planted_phase(tmp, candidates=("A_offset", "B"), ring_width=guarantees.PLANTED_RING_WIDTH)
    assert pa.margin_settings["scaled_first_place"] is True
    for _, r in t.iterrows():
        if r["status"] != "no profile":
            assert r["label"] == phases_expect[phases[int(r["component"][2:]) - 1]], (r["component"], r["label"])
    _, t, phases = tpm._planted_phase(tmp, candidates=("A_offset", "B"), ring_width=guarantees.PLANTED_RING_WIDTH,
                                      scaled_first_place=False)
    a_rows = t[[phases[int(c[2:]) - 1] == "A" for c in t["component"]]]
    assert set(a_rows["label"]) == {"undecided between A_offset and B"}, a_rows["label"].tolist()
    pa, _, _ = tpm._planted_phase(tmp, ring_width=guarantees.PLANTED_RING_WIDTH, peaks="matching",
                                  broadening="screened")
    assert pa.margin_settings["scaled_first_place"] is False


CHECKS = [check_own_areas_per_area, check_own_pixels_whole_scan, check_labels_with_margins, check_refuses_other_fits,
          check_report_and_record, check_area_result_entries, check_today_labels_kept, check_scaled_first_place]


if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    cwd = os.getcwd()
    os.chdir(tmp)     # run folders of objects made without output_dir land here, not in the repository
    failures = 0
    try:
        for check in CHECKS:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    check(tmp)
                print("PASS", check.__name__)
            except Exception as err:
                failures += 1
                print("FAIL", check.__name__, type(err).__name__, err)
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)
    print("%d of %d checks passed" % (len(CHECKS) - failures, len(CHECKS)))
    sys.exit(1 if failures else 0)
