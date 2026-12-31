"""Checks for the seventeenth batch: labels read from all components of a sample together, and four fixes; and for
the eighteenth: the leading phase beside each label.

Run with:  python tests/test_labels_together.py
The rule (sendepsic.labels.read_together, phase_analysis.label_together) on planted rings and planted scans, its use in
the synthesis and the report; contrasts with one sample; very large areas left out; the symmetry read from the heavy
atoms; area files with the old entry names. Each check builds small synthetic data in a temporary folder.
"""
import contextlib
import io
import json
import os
import pickle
import shutil
import sys
import tempfile
import warnings
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from sendepsic import acom, guarantees, labels, synthetic, texture
from sendepsic.compare import sample_contrasts
from sendepsic.phase import phase_analysis
from sendepsic.synthesis import component_labels, component_leaders

STEP, RANGE = 0.01, (0.16, 0.73)
A = np.sqrt([1, 2, 3, 4, 5, 6, 8, 9]) / 4.0        # simple cubic, a = 4 Å
B = np.sqrt([1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]) / 5.0


def quiet(fn, *args, **kwargs):
    import matplotlib.pyplot as plt
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(*args, **kwargs)
    plt.close("all")
    return out


def comp(*q, clear=2, weak_error=0.005):
    n = len(q)
    mark = np.arange(n) < clear
    return {"q": np.array(q, dtype=float), "q_error": np.where(mark, 0.0005, weak_error),
            "significance": np.where(mark, 100.0 - np.arange(n), 1.5), "clear": mark}


def read(comps, refl, **kw):
    return labels.read_together(comps, refl, RANGE, STEP, draws=kw.pop("draws", 500), **kw)


def check_three_peaks(tmp):
    """Every component gives its three most prominent peaks, weak ones included and marked; further clear peaks are
    kept; further weak ones are not."""
    q = np.arange(80) * STEP
    ring = lambda c, h: h * np.exp(-0.5 * ((q - c) / 0.008) ** 2)
    rng = np.random.default_rng(1)
    line = ring(0.25, 1) + ring(0.40, 0.5) + ring(0.55, 0.02) + 0.1 + 0.005 * rng.normal(size=q.size)
    p = labels.component_peaks(line, STEP, [10, 75])
    assert len(p["q"]) == 3 and list(p["clear"]) == [True, True, False], p
    line = line + ring(0.32, 0.4) + ring(0.47, 0.3)
    p = labels.component_peaks(line, STEP, [10, 75])
    assert p["clear"].sum() == 4 and len(p["q"]) == 4, p
    assert len(labels.component_peaks(line, STEP, [10, 75], num_peaks=2)["q"]) == 4


def check_distinct_rings(tmp):
    """The same ring in several components counts once, at the position of its strongest sighting."""
    k = labels.distinct_rings([0.251, 0.250, 0.40, 0.4095, 0.30], [0] * 5, [10, 50, 30, 2, 5], STEP)
    assert sorted(k) == [1, 2, 4], k


def check_few_rings_labeled(tmp):
    """Components with two clear rings each, 3% off the CIF: labeled together with the planted factor; rings of
    neither structure are "not explained" (no structure named)."""
    f = 1.03
    comps = {"LV1": comp(A[0] * f, A[3] * f, A[1] * f), "LV2": comp(A[1] * f, A[4] * f, A[2] * f), "LV3": comp(A[2] * f, A[5] * f),
             "LV4": comp(A[4] * f, A[0] * f, A[6] * f), "LV5": comp(0.300, 0.475)}
    rows, rounds, accepted = read(comps, {"A": A, "B": B})
    assert [rows["LV%d" % k]["structure"] for k in range(1, 5)] == ["A"] * 4 and rows["LV5"]["structure"] is None, rows
    assert abs(rows["LV1"]["factor"] - f) <= 0.002 and not rows["LV1"]["rivals"]
    assert accepted[0][0] == "A" and rounds[0]["tests"]["A"]["chance_all"] <= 0.01
    assert 0 < rows["LV1"]["own_chance"] < 0.01


def check_weak_and_clear_peaks_off(tmp):
    """A weak peak off the rings does not take the label away; a clear one does."""
    base = {"LV1": comp(A[0], A[3], A[1]), "LV2": comp(A[1], A[4], A[2]), "LV3": comp(A[2], A[5]), "LV4": comp(A[4], A[6])}
    rows, _, _ = read(dict(base, LV5=comp(A[0], A[3], 0.317, clear=2, weak_error=0.002)), {"A": A, "B": B})
    assert rows["LV5"]["structure"] == "A"
    far = comp(A[0], A[3], A[5], 0.317, clear=4)        # a further clear peak, the fourth by prominence
    far["decides"] = np.arange(4) < 3
    rows, _, _ = read(dict(base, LV5=far), {"A": A, "B": B})
    assert rows["LV5"]["structure"] == "A"
    rows, _, _ = read(dict(base, LV5=comp(A[0], 0.317)), {"A": A, "B": B})
    assert rows["LV5"]["structure"] is None and rows["LV1"]["structure"] == "A"


def check_rivals(tmp):
    """A cell 2% larger has the same rings at another factor: undecided between the two. A cell twice as large has
    all of A's rings and many more, which a random ring would hit far more often: A keeps the label."""
    comps = {"LV%d" % (k + 1): comp(A[k], A[(k + 3) % 8], A[(k + 1) % 8]) for k in range(6)}
    rows, _, _ = read(comps, {"A": A, "A_2pct": A / 1.02, "B": B})
    r = rows["LV1"]
    assert {r["structure"], *r["rivals"]} == {"A", "A_2pct"}, r
    big = np.sqrt(sorted({h * h + k * k + l * l for h in range(7) for k in range(7) for l in range(7)} - {0})) / 8.0
    rows, rounds, _ = read(comps, {"A": A, "A_big": big[big < 0.8], "B": B})
    assert rows["LV1"]["structure"] == "A" and not rows["LV1"]["rivals"], rows["LV1"]
    assert rounds[0]["tests"]["A_big"]["ratio"] <= 0.05


def check_two_phases(tmp):
    """Components of two structures in one sample: each gets its own, in two rounds."""
    comps = {"LV1": comp(A[0], A[3]), "LV2": comp(A[2], A[4]), "LV3": comp(A[5], A[7]), "LV4": comp(A[6], A[0]),
             "LV5": comp(B[1], B[3]), "LV6": comp(B[4], B[0]), "LV7": comp(B[6], B[8]), "LV8": comp(B[9], B[1])}
    rows, rounds, accepted = read(comps, {"A": A, "B": B})
    got = [rows["LV%d" % k]["structure"] for k in range(1, 9)]
    assert got == ["A"] * 4 + ["B"] * 4, (got, [(r["accepted"], r["reason"]) for r in rounds])
    assert sorted(a for a, _ in accepted) == ["A", "B"]


def check_two_rings_are_too_few(tmp):
    """One component with two rings names nothing, however well they fit; min_rings sets the limit."""
    rows, rounds, _ = read({"LV1": comp(A[0], A[3])}, {"A": A})
    assert rows["LV1"]["structure"] is None and "at least 3 needed" in rounds[-1]["reason"], rounds
    rows, rounds, _ = read({"LV1": comp(A[0], A[3], clear=0)}, {"A": A})
    assert rows == {} and rounds == []


def check_passes_but_fits_no_component(tmp):
    """The film's rings are A's, but every component also has a clear peak off them: no label, as before, and the
    text names A instead of saying that no structure beats chance. The status, and with it the synthesis, is unchanged."""
    off = 0.317
    comps = {"LV%d" % (k + 1): comp(A[k], A[k + 4], off, clear=3) for k in range(4)}
    rows, rounds, accepted = read(comps, {"A": A, "B": B})
    assert accepted == [] and all(r["structure"] is None for r in rows.values()) and rounds[-1]["passed"] == ["A"], rounds
    assert rounds[-1]["tests"]["A"]["chance_all"] <= 0.05
    assert rounds[-1]["reason"].startswith("A beats chance (explains 8 of 9") and "no component has all" in rounds[-1]["reason"]
    assert labels.no_structure_text(rounds) == "undecided: A beats chance but fits no single component"
    assert labels.no_structure_text([{"passed": ["A", "B"]}]) == "undecided: A and B beat chance but fit no single component"
    rows, rounds, _ = read({"LV1": comp(0.21, 0.38), "LV2": comp(0.30, 0.475), "LV3": comp(0.65, 0.33)}, {"A": A})     # A does not pass
    assert "passed" not in rounds[-1] and labels.no_structure_text(rounds) == "undecided: no structure beats chance", rounds
    assert rounds[-1]["reason"].startswith("no structure explains the rings better than chance: the best, A, explains")
    # an accepted structure first, then one that passes but fits no component left: "not explained", with the reason
    two = {"LV1": comp(A[0], A[3]), "LV2": comp(A[2], A[4]), "LV3": comp(A[5], A[7]), "LV4": comp(A[6], A[1])}
    two.update({"LV%d" % (k + 5): comp(B[a], B[b], 0.317, clear=3) for k, (a, b) in enumerate([(1, 3), (4, 0), (6, 8), (9, 11)])})
    rows, rounds, accepted = read(two, {"A": A, "B": B})
    assert [n for n, _ in accepted] == ["A"] and rows["LV5"]["structure"] is None and rounds[-1].get("passed") == ["B"], rounds
    # through label_together: label, reason, table, synthesis
    data = os.path.join(tmp, "data_no_component")
    guarantees.write_planted_data(data)
    q, ring = np.arange(guarantees.LENGTH) * STEP, lambda n2: np.sqrt(n2) / guarantees.PHASES["A"]
    rng = np.random.default_rng(0)
    profiles = np.array([guarantees._ring_profile(q, [ring(a), ring(b), 0.305], (1.0, 0.5, 0.3), rng=rng)
                         for a, b in ((1, 4), (2, 6), (3, 8), (5, 2))])
    pa = quiet(phase_analysis, output_dir=os.path.join(tmp, "no_component"))
    quiet(pa.phase_matching_initialization, str_path=[os.path.join(data, "cif", n + ".cif") for n in ("A", "B")],
          target_structures=["A", "B"], profile=profiles, num_comp=4, num_sub=1,
          crop_q=[0.15, guarantees.Q_RANGE[1]], profile_step=STEP, sample_names=["film"], fit_id="fit1")
    t = quiet(pa.label_together, ring_width=guarantees.PLANTED_RING_WIDTH)
    assert set(t["label"]) == {"undecided: A beats chance but fits no single component"} and set(t["status"]) == {"undecided"}, \
        t[["label", "reason"]].to_string()
    assert all(r.startswith("A beats chance (") for r in t["reason"])
    assert all(v[1] == [] for v in component_labels(pa, 1, 4).values())
    assert "A beats chance but fits no single component" in quiet(pa.summary_report)


def check_random_rings(tmp):
    """Random rings: a structure is accepted in about the chance limit's share of samples, not more (200 samples; the
    5% limit plus three times its counting scatter)."""
    cif = os.path.join(tmp, "cif_random")
    os.makedirs(cif)
    for name, a in dict(guarantees.PHASES, A_big=8.0).items():
        synthetic.write_cubic_cif(os.path.join(cif, name + ".cif"), a)
    share = guarantees.random_ring_samples(cif, samples=200, draws=400, seed=3)
    assert share <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 200), share


def check_planted_profiles(tmp):
    """label_together on planted profiles: the few-ring components, the files it writes, the run record, the report,
    the control report, and the refusal of wrong settings."""
    data = os.path.join(tmp, "data")
    guarantees.write_planted_data(data)
    cif_dir = os.path.join(data, "cif")
    alone, t, truth = guarantees.few_ring_labels(tmp, cif_dir)
    for (_, r), w in zip(t.iterrows(), truth):
        assert (r["label"] == "A") if w == "A" else (r["status"] == labels.NOT_EXPLAINED), (r["component"], w, r["label"], r["reason"])
    q = t[t["label"] == "A"]["q_factor"]
    assert np.allclose(q, guarantees.FEW_RINGS_FACTOR, atol=0.003) and (alone["label"] == "A").sum() < 5
    profiles, _ = guarantees.few_ring_profiles()
    pa = quiet(phase_analysis, output_dir=os.path.join(tmp, "together"))
    quiet(pa.phase_matching_initialization, str_path=[os.path.join(cif_dir, n + ".cif") for n in ("A", "B")],
          target_structures=["A", "B"], profile=np.vstack([profiles, 0 * profiles[:1]]), num_comp=8, num_sub=1,
          crop_q=[0.15, guarantees.Q_RANGE[1]], profile_step=STEP, sample_names=["film"], fit_id="fit1")
    t = quiet(pa.label_together, ring_width=guarantees.PLANTED_RING_WIDTH)     # without MMAD_matching
    assert list(t["status"]) == ["labeled"] * 5 + ["not explained"] * 2 + ["no profile"], t[["label", "reason"]]
    assert set(t["fit_id"]) == {"fit1"}
    for name in ("labels_together.csv", "labels_together_tests.csv"):
        assert os.path.exists(pa.run_path(name)), name
    with open(pa.run_path("run_record.json"), encoding="utf-8") as f:
        step = [s for s in json.load(f)["steps"] if s["step"] == "label_together"][-1]
    assert step["resolved"]["status_counts"]["labeled"] == 5 and step["resolved"]["min_rings"] == 3
    c = quiet(pa.control_report, "film", "A", label_rule="together")
    assert len(c) == 5 and c["label_absent"].all()
    text = quiet(pa.summary_report)
    assert "Labels from All Components Together" in text
    for bad in (dict(num_peaks=0), dict(min_rings=0)):
        try:
            quiet(pa.label_together, **bad)
            raise AssertionError("accepted %s" % bad)
        except ValueError:
            pass
    # the same table feeds the synthesis and the texture code
    rows = component_labels(pa, 1, 8)
    assert rows[(0, "LV1")] == ("A", ["A"], "labels read together") and rows[(0, "LV6")][1] == []
    names = ["run_2D_DP_sub_index_1_LV%d_clustering" % k for k in (1, 6)]
    assert texture.labels_from_margins(pa.run_path("labels_together.csv"), names) == {names[0]: "A"}


def _test(chance, ratio=np.nan, explained=5, factor=1.0):
    return {"chance_all": chance, "chance": chance, "explained": explained, "factor": factor, "ratio": ratio}


def check_leader_by_evidence(tmp):
    """Among candidates the leader has the most ring evidence, which need not be the structure accepted first; the
    lead is its evidence over the runner-up's; a structure that does not hold the deciding peaks is not counted."""
    peaks = comp(A[0], A[3], A[5])
    refl = {"X": A, "Y": A, "Z": A, "W": B}
    tests = {"X": _test(0.01), "Y": _test(0.02, ratio=2.0), "Z": _test(0.03, ratio=0.01), "W": _test(0.04, ratio=5.0)}
    lp = labels.leading_phase(peaks, {"structure": "X", "rivals": ["Y"], "round": 1}, [{"tests": tests}], refl)
    assert (lp["leading_phase"], lp["runner_up"], lp["lead"], lp["leading_chance"]) == ("Y", "X", 2.0, 0.02), lp
    lp = labels.leading_phase(peaks, {"structure": "X", "rivals": [], "round": 1}, [{"tests": dict(tests, Y=_test(0.02, 0.04))}], refl)
    assert (lp["leading_phase"], lp["runner_up"]) == ("X", "Y") and np.isclose(lp["lead"], 25.0), lp     # W holds no peak
    lp = labels.leading_phase(peaks, {"structure": "X", "rivals": [], "round": 1}, [{"tests": {"X": _test(0.01), "W": _test(0.2, 5.0)}}], refl)
    assert lp["leading_phase"] == "X" and lp["runner_up"] == "" and np.isinf(lp["lead"]), lp


def check_leader_without_label(tmp):
    """Not explained, or no structure beats chance: the structure random rings match least often among those that
    hold the deciding peaks, from the last round with a test; none holds them: no leader."""
    peaks = comp(A[0], A[3], A[5])
    refl = {"X": A, "Y": A, "W": B}
    rounds = [{"tests": {"X": _test(0.3), "Y": _test(0.2), "W": _test(0.01)}}, {"tests": {}}]
    lp = labels.leading_phase(peaks, {"structure": None, "rivals": [], "round": None}, rounds, refl)
    assert (lp["leading_phase"], lp["runner_up"], lp["leading_chance"]) == ("Y", "X", 0.2) and np.isnan(lp["lead"]), lp
    lp = labels.leading_phase(peaks, {"structure": None, "rivals": [], "round": None}, [{"tests": {"W": _test(0.01)}}], refl)
    assert lp["leading_phase"] == "" and np.isnan(lp["leading_chance"]), lp
    assert labels.lead_text("Y", "X", np.nan, 0.2, "undecided") == "Y; random rings do as well in 20% of the draws"
    assert labels.lead_text("X", "Y", 25.0, 0.01, "labeled") == "X (25× ahead of Y)"
    assert labels.lead_text("Y", "X", 2.0, 0.02, "undecided") == "Y, 2.0× ahead of X"
    assert labels.lead_text(np.nan, "", np.nan, np.nan, "undecided") == "-"


def check_lookalike_lead(tmp):
    """A look-alike (the same rings 2% off) leaves the label undecided, and the lead says it is a coin flip."""
    comps = {"LV%d" % (k + 1): comp(A[k], A[(k + 3) % 8], A[(k + 1) % 8]) for k in range(6)}
    refl = {"A": A, "A_2pct": A / 1.02, "B": B}
    rows, rounds, _ = read(comps, refl)
    for c, p in comps.items():
        lp = labels.leading_phase(p, rows[c], rounds, refl)
        assert rows[c]["rivals"] and lp["leading_phase"] in ("A", "A_2pct") and lp["lead"] < 1.5, (c, lp)


def check_leader_in_tables(tmp):
    """label_together's table, report and the synthesis carry the leader; the labels do not change."""
    data = os.path.join(tmp, "data_lead")
    guarantees.write_planted_data(data)
    cif_dir = os.path.join(data, "cif")
    profiles, truth = guarantees.few_ring_profiles()
    pa = quiet(phase_analysis, output_dir=os.path.join(tmp, "lead"))
    quiet(pa.phase_matching_initialization, str_path=[os.path.join(cif_dir, n + ".cif") for n in ("A", "B", "A_2pct")],
          target_structures=["A", "B", "A_2pct"], profile=profiles, num_comp=len(profiles), num_sub=1,
          crop_q=[0.15, guarantees.Q_RANGE[1]], profile_step=STEP, sample_names=["film"], fit_id="fit1")
    t = quiet(pa.label_together, ring_width=guarantees.PLANTED_RING_WIDTH)
    for col in ("leading_phase", "runner_up", "lead", "leading_chance"):
        assert col in t.columns, col
    saved = pd.read_csv(pa.run_path("labels_together.csv"))
    assert list(saved["label"]) == list(t["label"])
    undecided = t[t["status"] == "undecided"]
    assert len(undecided) == 5 and set(undecided["leading_phase"]) <= {"A", "A_2pct"}, t[["label", "leading_phase", "lead"]]
    assert (undecided["label"] == "undecided between A and A_2pct").all() and (undecided["lead"] < 1.5).all()
    for _, r in t[t["status"] == "not explained"].iterrows():
        assert r["leading_phase"] or "no leading phase" in r["reason"], r["reason"]
    text = quiet(pa.summary_report)
    assert "Leading Phase" in text and "53%" in text and "ahead of" in text, text[-3000:]
    leaders = component_leaders(pa)
    assert leaders[(0, "LV1")][0] in ("A", "A_2pct") and "ahead of" in leaders[(0, "LV1")][1], leaders
    assert component_leaders(pa, "margins") == {}


def check_one_sample_contrasts(tmp):
    """With one sample the contrasts table is empty but has its columns, so the notebooks' next line runs."""
    t = pd.DataFrame([dict(sample="x", scan="s%d" % k, component="LV1", main_ring_q=0.3, fit_id="f", fraction=0.1 * k) for k in range(3)])
    c = sample_contrasts(t)
    assert len(c) == 0 and len(c[c["excludes_zero"] == True]) == 0
    two = pd.concat([t, t.assign(sample="y")])
    assert list(sample_contrasts(two).columns) == list(c.columns)


def check_too_large_areas(tmp):
    """An area covering more than the limit of its scan is left out of the averages and listed; None keeps it."""
    root = os.path.join(tmp, "large")
    q = np.arange(guarantees.LENGTH) * guarantees.STEP
    maps = synthetic.write_sample(root, "x", ["20260101_000001", "20260101_000002"], [{"A": 0.85, "B": 0.10}, {"A": 0.45, "B": 0.45}],
                                  guarantees.PHASES, q, seed=1)
    run = guarantees._analyse(root, ["x"], os.path.join(tmp, "large_runs"), seed=7, num_comp=2, percentile=35)
    quiet(run.effective_small_area, data_key="20260101_000001", threshold_map="NMF", eps=2.0, min_sample=5)
    kw = dict(visual=False, virtual_4D=False, average_over="areas", eps=2.0, min_sample=5, boundary_method="custom", fill_method="path")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run.single_phase_investigation(**kw)
    cut, listed = dict(run.num_pixel), list(run.too_large_areas)
    quiet(run.single_phase_investigation, cut_too_large=None, **kw)
    assert not run.too_large_areas and len(listed) >= 1, listed
    size = next(iter(maps.values())).size
    for scan, lv, number, pixels, share in listed:
        assert share > 2 / 3 and abs(pixels / size - share) < 0.001 and "%s: %s area %d" % (scan, lv, number) in out.getvalue()
    for key, n in run.num_pixel.items():
        assert n - cut[key] == sum(p for _, lv, _, p, _ in listed if key.endswith(lv)), key


def check_old_area_names(tmp):
    """The neighbor analysis reads area files with the old entry names ('nominal_LV1')."""
    pos = [[{"nominal_LV1": [[(0, 0), (0, 1)]], "nominal_LV2": [[(5, 5)], [(8, 8), (8, 9), (9, 9)]]}]]
    path = os.path.join(tmp, "old.pkl")
    with open(path, "wb") as f:
        pickle.dump({"pos_lv_pixel_split": pos, "centroid_lv_split": [[[[(0, 0.5)], [(5, 5), (8.3, 8.7)]]]]}, f)
    pa = quiet(phase_analysis, output_dir=os.path.join(tmp, "old"))
    quiet(pa.neighbor_phase_initialization, pkl_adr=path)
    assert list(pa.df_summary["Area"]) == [2, 1, 3] and list(pa.df_summary["LV"]) == [1, 2, 2]


def _hybrid(path, axis):
    """A tetragonal framework (Pb, I) whose four-fold axis lies along `axis`, with a CN pair in one orientation."""
    from pymatgen.core import Lattice, Structure
    lengths = [6.3, 6.3, 6.3]
    lengths[axis] = 6.9
    apical = [0.5, 0.5, 0.5]
    apical[axis] = 0.0
    equatorial = []
    for k in range(3):
        if k != axis:
            p = [0.5, 0.5, 0.5]
            p[k] = 0.0
            equatorial.append(p)
    s = Structure(Lattice.orthorhombic(*lengths), ["Pb", "I", "I", "I", "C", "N"],
                  [[0.5, 0.5, 0.5], apical] + equatorial + [[0.05, 0.11, 0.02], [0.13, 0.04, 0.17]])
    s.to(filename=path, fmt="cif")


def check_heavy_atom_symmetry(tmp):
    """The symmetry comes from the heavy atoms when the organic cation hides it, whichever axis is the main one; the
    search then reaches every direction with few of them; the orientation statistics use the same symmetry; a CIF
    without a usable symmetry is named."""
    counts = {}
    for axis in (0, 2):
        path = os.path.join(tmp, "hybrid_%d.cif" % axis)
        _hybrid(path, axis)
        cr = texture.read_crystal(path)
        assert texture.crystal_symmetry(cr, heavy=False)[0].get_point_group_symbol() == "1"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            entry = quiet(acom.plan_crystals, [path], 300, "auto", k_max=0.4, angle_step_zone_axis=3.0, angle_step_in_plane=30.0)
        entry = entry["hybrid_%d" % axis]
        assert entry["point_group"] == "4/mmm" and entry["symmetry_from"] == "heavy atoms", entry["point_group"]
        assert acom.largest_gap(entry["crystal"]) < 3.0, acom.largest_gap(entry["crystal"])
        assert len(texture.laue_group(entry["crystal"])[0]) == 16 and not any("slow" in str(w.message) for w in caught)
        counts[axis] = entry["directions"]
    assert max(counts.values()) < 1000, counts
    # a framework without carbon and nitrogen keeps the symmetry of all atoms
    cubic = os.path.join(tmp, "cubic.cif")
    synthetic.write_cubic_cif(cubic, 4.0)
    entry = quiet(acom.plan_crystals, [cubic], 300, "auto", k_max=0.6, angle_step_zone_axis=3.0, angle_step_in_plane=30.0)["cubic"]
    assert entry["point_group"] == "m-3m" and entry["symmetry_from"] == "all atoms"
    original = texture.crystal_symmetry
    texture.crystal_symmetry = lambda *a, **k: (_ for _ in ()).throw(ValueError("no symmetry found"))
    try:
        quiet(acom.plan_crystals, [cubic], 300)
        raise AssertionError("planned without a symmetry")
    except ValueError as err:
        assert "cubic.cif" in str(err), err
    finally:
        texture.crystal_symmetry = original


CHECKS = [check_three_peaks, check_distinct_rings, check_few_rings_labeled, check_weak_and_clear_peaks_off, check_rivals,
          check_two_phases, check_two_rings_are_too_few, check_passes_but_fits_no_component, check_random_rings, check_planted_profiles, check_one_sample_contrasts,
          check_too_large_areas, check_old_area_names, check_heavy_atom_symmetry, check_leader_by_evidence,
          check_leader_without_label, check_lookalike_lead, check_leader_in_tables]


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
