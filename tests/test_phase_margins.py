"""Checks for the twelfth batch: phase labels with margins.

Run with:  python tests/test_phase_margins.py
Peak positions between channels, the first-place test under uncertainty, the look-alike check, the CIF
library ID, the Au ring width, and label_with_margins / control_report on planted scans. Each check
builds small synthetic data in a temporary folder.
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
from sendepsic import guarantees, synthetic
from sendepsic.compare import combine_runs
from sendepsic.labels import (cif_library_id, first_place, fit_peaks, is_lookalike, label_text, own_reflections, score,
                              seen, NO_PHASE)
from sendepsic.phase import phase_analysis, read_profile_info
from sendepsic.reference import au_ring_positions, au_ring_width


def quiet(fn, *args, **kwargs):
    import matplotlib.pyplot as plt
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(*args, **kwargs)
    plt.close("all")
    return out


def check_fit_peaks(tmp):
    """Peaks between channels: positions within a tenth of a bin of planted Gaussians, errors that cover
    the true offsets on a noisy profile, widths near the planted full width, significance over the noise."""
    step = 0.01
    q = np.arange(80) * step
    rng = np.random.default_rng(1)
    centres = [0.2537, 0.3561, 0.4412]
    clean = sum(h * np.exp(-0.5 * ((q - c) / 0.008) ** 2) for h, c in zip((1.0, 0.7, 0.5), centres)) + 0.05
    fp = fit_peaks(clean, step, [10, 70], 1e-6, 3)
    assert np.allclose(np.sort(fp["q"]), centres, atol=0.1 * step), fp["q"]
    assert np.allclose(fp["width"], 2.3548 * 0.008, rtol=0.25), fp["width"]
    misses = 0
    for k in range(40):
        noisy = clean + 0.01 * rng.normal(size=q.size)
        fp = fit_peaks(noisy, step, [10, 70], 1e-6, 3)
        found = np.sort(fp["q"])
        err = fp["q_error"][np.argsort(fp["q"])]
        misses += int(np.sum(np.abs(found - centres) > 3 * err + 0.1 * step))
    assert misses <= 6, misses          # 3-error intervals (plus the parabola's own bias) cover nearly every offset
    assert np.all(fp["significance"] > 5)
    empty = fit_peaks(np.zeros(80), step, [10, 70], 1e-6, 3)
    assert len(empty["q"]) == 0


def check_first_place(tmp):
    """The nominal winner, the set that can come first within the uncertainty, and the margin."""
    peaks = np.array([0.25, 0.354])
    refs = {"A": np.array([0.25, 0.3536, 0.433]), "B": np.array([0.2, 0.283, 0.346]), "C": np.array([0.252, 0.356])}
    possible, winners, margin = first_place(peaks, [0.0001, 0.0001], refs, 0.0)
    assert winners == {"A"} and possible == {"A"} and margin > 0
    possible, winners, margin = first_place(peaks, [0.003, 0.003], refs, 0.0)
    assert possible == {"A", "C"} and margin < 0           # C can overtake A within 3e-3
    possible, _, _ = first_place(peaks, [0.0001, 0.0001], refs, 0.01)
    assert "C" in possible                                   # a 1% stretch also lets C come first
    tie = {"A": np.array([0.25, 0.354]), "A2": np.array([0.125, 0.25, 0.354])}
    possible, winners, margin = first_place(peaks, [0.0001, 0.0001], tie, 0.0)
    assert winners == {"A", "A2"} and possible == {"A", "A2"} and np.isnan(margin)
    assert score(peaks, []) == np.inf and np.isclose(score(peaks, refs["A"]), 0.0004)


def check_lookalike(tmp):
    """A look-alike explains every peak about as well; the label needs one of its own reflections seen."""
    x = np.array([0.25, 0.354, 0.433, 0.5, 0.559])
    near = x * 0.98
    big = np.sort(np.concatenate([x, [0.125, 0.177, 0.217]]))
    far = np.array([0.2, 0.283, 0.346])
    peaks = np.array([0.25, 0.354, 0.433])
    tol = 0.0099       # 0.5 and 0.49 are 0.01 apart: just outside
    assert is_lookalike(peaks, x, near, tol) and is_lookalike(peaks, x, big, tol) and not is_lookalike(peaks, x, far, tol)
    assert len(own_reflections(x, big, tol)) == 0
    own = own_reflections(x, near, tol)
    assert np.allclose(own, [0.5, 0.559]), own
    assert seen(own, [0.25, 0.56], tol) == [0.559] and seen(own, [0.25], tol) == []
    assert label_text("undecided", {"B", "A"}, "") == "undecided between A and B"
    assert label_text(NO_PHASE, set(), "") == NO_PHASE and label_text("labeled", {"A"}, "A") == "A"


def check_library_id(tmp):
    """The same CIF contents give the same ID in any order; a changed file gives a new one."""
    d = os.path.join(tmp, "lib")
    os.makedirs(d)
    a = synthetic.write_cubic_cif(os.path.join(d, "A.cif"), 4.0)
    b = synthetic.write_cubic_cif(os.path.join(d, "B.cif"), 5.0)
    first = cif_library_id([a, b])
    assert first == cif_library_id([b, a]) and len(first) == 12
    synthetic.write_cubic_cif(b, 5.01)
    assert cif_library_id([a, b]) != first


def check_au_ring_width(tmp):
    """Gold's ring positions; the width read from a planted Au scan, also where (111) and (200) overlap;
    an ellipse read with its axes swapped gives a wider ring."""
    rings = au_ring_positions(1.0, 0.3)
    assert np.allclose(rings[:3], [np.sqrt(3) / 4.0782, 2 / 4.0782, np.sqrt(8) / 4.0782], atol=1e-5)
    for k, width in enumerate((0.02, 0.05)):
        js = synthetic.write_au_scan(os.path.join(tmp, "au"), "20260101_00000%d" % k, 0.008, width)
        r = au_ring_width(js, q_range=(0.3, 0.6))
        assert abs(r["width"] - width) <= 0.1 * width, (width, r["width"])
        assert np.allclose(r["rings"][0]["q_found"], r["rings"][0]["q_expected"], atol=0.004)
    meta = json.load(open(js))
    x0, y0, a, b, th = meta["p_ellipse"]
    json.dump(dict(meta, p_ellipse=[y0, x0, a, b, th]), open(js, "w"))
    assert au_ring_width(js, q_range=(0.3, 0.6))["width"] > r["width"]
    try:
        au_ring_width(synthetic.write_au_reference(os.path.join(tmp, "au_json_only"), "20260101_000009", 0.008))
        raise AssertionError("a json without p_ellipse was measured")
    except ValueError:
        pass


def _planted_phase(tmp, candidates=("A", "B"), **label_kwargs):
    if "run" not in _PLANTED:
        root = os.path.join(tmp, "planted")
        guarantees.write_planted_data(root)
        _PLANTED["root"] = root
        _PLANTED["run"] = guarantees._analyse(root, ["x", "c"], os.path.join(tmp, "runs"), seed=7)
    run, root = _PLANTED["run"], _PLANTED["root"]
    profiles = np.array([np.asarray(run.lv_line_sub[lv][si], dtype=float) for si in range(2) for lv in range(run.num_comp)])
    pa = quiet(phase_analysis, output_dir=os.path.join(tmp, "phase"))
    cifs = [os.path.join(root, "cif", n + ".cif") for n in candidates]
    quiet(pa.phase_matching_initialization, str_path=cifs, target_structures=list(candidates), profile=profiles,
          num_comp=run.num_comp, num_sub=2, crop_q=[0.15, guarantees.Q_RANGE[1]], profile_step=guarantees.STEP,
          sample_names=["x", "c"], fit_id=run.fit_id)
    quiet(pa.MMAD_matching, profile_step_list=None, profile_step_sig_figs=[3], profile_prominence=1e-6, max_num_peaks=3,
          xrd_step_list=[0.0005], xrd_broadening_list=[0.006], xrd_prominence_list=[0.005], num_good_match=2)
    quiet(pa.best_match_frequency)
    table = quiet(pa.label_with_margins, **label_kwargs)
    return pa, table, guarantees._component_phase(run)


_PLANTED = {}


def check_labels_on_planted_scans(tmp):
    """With the planted ring width: A and B components labeled, the diffuse one no crystalline phase, and
    the control's diffuse component not labeled B (today's Frequency rule labels it B); the table carries
    the fit ID, the library and the samples' names; the report has the section; without a ring width the
    no-crystalline-phase test is not applied."""
    pa, t, phases = _planted_phase(tmp, ring_width=guarantees.PLANTED_RING_WIDTH)
    expect = {"A": "A", "B": "B", "none": NO_PHASE}
    for _, r in t.iterrows():
        if r["status"] == "no profile":       # the control has no B pixels, so that component has no profile there
            assert r["sample_name"] == "c" and phases[int(r["component"][2:]) - 1] == "B"
            continue
        assert r["label"] == expect[phases[int(r["component"][2:]) - 1]], (r["sample_name"], r["component"], r["label"])
    control = t[t["sample_name"] == "c"]
    assert not ((control["label"] == "B") & (control["status"] == "labeled")).any()
    assert (control["frequency_label"] == "B").any()
    assert set(t["fit_id"]) == {_PLANTED["run"].fit_id} and set(t["cif_library"]) == {pa.cif_library_id}
    assert set(t["sample_name"]) == {"x", "c"}
    assert os.path.exists(pa.run_path("labels_with_margins.csv"))
    report = quiet(pa.summary_report)
    assert "## Labels with Margins" in report and "no crystalline phase" in report
    with open(pa.run_path("run_record.json")) as f:
        steps = json.load(f)["steps"]
    step = [s for s in steps if s["step"] == "label_with_margins"][-1]
    assert step["resolved"]["ring_width_source"] == "declared" and step["settings"]["position_error"] == "fitted"
    _, t2, _ = _planted_phase(tmp)
    assert NO_PHASE not in set(t2["label"]) and set(t2["ring_width"].isna()) == {True}


def check_lookalikes_on_planted_scans(tmp):
    """A_big (its rings include all of A's) leaves the A components undecided; A_2pct (a cell 2% larger,
    whose rings part from A's where the A profile shows rings) does not; half-bin errors are wider.
    That is the twelfth batch's mode (peaks="matching", broadening="screened": the matching's three peaks, all
    below 0.45 1/Å, and A's own reflections seen). With the defaults each structure first takes its own q factor
    within 5%, so A_2pct (A's rings at a factor 1.02) leaves A undecided, while A_10pct (outside the bound)
    does not. Since the fourteenth batch the first-place test takes the q factors too, so A and A_2pct already tie
    there; with scaled_first_place=False the look-alike check decides, as in the thirteenth batch."""
    _, t, phases = _planted_phase(tmp, candidates=("A", "B", "A_big"), ring_width=guarantees.PLANTED_RING_WIDTH)
    a_rows = t[[phases[int(c[2:]) - 1] == "A" for c in t["component"]]]
    assert set(a_rows["label"]) == {"undecided between A and A_big"}, a_rows["label"].tolist()
    _, t, _ = _planted_phase(tmp, candidates=("A", "B", "A_2pct"), ring_width=guarantees.PLANTED_RING_WIDTH)
    a_rows = t[[phases[int(c[2:]) - 1] == "A" for c in t["component"]]]
    assert set(a_rows["label"]) == {"undecided between A and A_2pct"}, a_rows[["label", "lookalikes"]]
    assert all("each at its own q factor within 5%" in v for v in a_rows["reason"]), a_rows["reason"].tolist()
    _, t, _ = _planted_phase(tmp, candidates=("A", "B", "A_2pct"), ring_width=guarantees.PLANTED_RING_WIDTH,
                             scaled_first_place=False)
    a_rows = t[[phases[int(c[2:]) - 1] == "A" for c in t["component"]]]
    assert set(a_rows["label"]) == {"undecided between A and A_2pct"}, a_rows[["label", "lookalikes"]]
    assert all(v.startswith("A_2pct (q factor 1.020; A 1.000)") for v in a_rows["lookalikes"]), a_rows["lookalikes"]
    _, t, _ = _planted_phase(tmp, candidates=("A", "B", "A_10pct"), ring_width=guarantees.PLANTED_RING_WIDTH)
    a_rows = t[[phases[int(c[2:]) - 1] == "A" for c in t["component"]]]
    assert set(a_rows["label"]) == {"A"} and not any(a_rows["lookalikes"]), a_rows[["label", "lookalikes"]]
    _, t, _ = _planted_phase(tmp, candidates=("A", "B", "A_2pct"), ring_width=guarantees.PLANTED_RING_WIDTH,
                             peaks="matching", broadening="screened")
    a_rows = t[[phases[int(c[2:]) - 1] == "A" for c in t["component"]]]
    assert set(a_rows["label"]) == {"A"} and all("A_2pct" in v for v in a_rows["lookalikes"])
    assert all("0.559" in v or "0.500" in v for v in a_rows["own_reflections_seen"])
    _, t, _ = _planted_phase(tmp, candidates=("A", "B", "A_2pct"), ring_width=guarantees.PLANTED_RING_WIDTH,
                             position_error="half_bin", peaks="matching", broadening="screened")
    a_rows = t[[phases[int(c[2:]) - 1] == "A" for c in t["component"]]]
    assert set(a_rows["label"]) == {"undecided between A and A_2pct"}, a_rows["label"].tolist()


def check_control_report_and_combining(tmp):
    """The control report lists the control's components where an absent structure is today's label or can
    come first; label tables of different CIF libraries are not combined."""
    pa, t, _ = _planted_phase(tmp, ring_width=guarantees.PLANTED_RING_WIDTH)
    c = quiet(pa.control_report, control="c", absent="B")
    assert len(c) >= 1 and c["today_label_absent"].any() and not c["label_absent"].any()
    assert "### Control: c (declared absent: B)" in quiet(pa.summary_report)
    try:
        quiet(pa.control_report, control="z", absent="B")
        raise AssertionError("an unknown control was accepted")
    except ValueError:
        pass
    pa2, _, _ = _planted_phase(tmp, candidates=("A", "B", "A_2pct"), ring_width=guarantees.PLANTED_RING_WIDTH)
    assert pa2.cif_library_id != pa.cif_library_id
    try:
        combine_runs([pa.run_dir, pa2.run_dir], table="labels_with_margins.csv")
        raise AssertionError("label tables of two CIF libraries were combined")
    except ValueError as err:
        assert "CIF libraries" in str(err)


def check_profile_info(tmp):
    """read_profile_info gives the sample names and fit ID a profile file recorded, None for older files."""
    import hyperspy.api as hs
    s = hs.signals.Signal1D(np.zeros((4, 10)))
    s.metadata.set_item("Signal.num_sub", 2)
    s.metadata.set_item("Signal.num_comp", 2)
    s.metadata.set_item("Signal.subfolders", "ctrl,BA")
    s.metadata.set_item("Signal.fit_id", "abc123def456")
    info = read_profile_info(s)
    assert info == {"num_sub": 2, "num_comp": 2, "sample_names": ["ctrl", "BA"], "fit_id": "abc123def456",
                    "averaged_over": None}
    old = hs.signals.Signal1D(np.zeros((4, 10)))
    old.axes_manager[0].name, old.axes_manager[0].units = "2", "2"
    assert read_profile_info(old)["fit_id"] is None and read_profile_info(old)["sample_names"] is None


CHECKS = [check_fit_peaks, check_first_place, check_lookalike, check_library_id, check_au_ring_width,
          check_labels_on_planted_scans, check_lookalikes_on_planted_scans, check_control_report_and_combining,
          check_profile_info]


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
