"""Checks for the BA/ctrl batch: area patterns kept on disk, and structures a sample cannot hold.

Run with:  python tests/test_ba_ctrl.py
PatternList must read like the list it replaced; a radial analysis must give the same patterns, tables and files with
a small state file. A declared-absent structure must not be a label in any rule, must not change other samples' labels,
and what the label would be without the declaration must be reported. Each check uses small synthetic data.
"""
import os
import pickle
import sys
import shutil
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from sendepsic import guarantees
from sendepsic.patterns import PatternList, flush_all, relocate
from sendepsic.phase import phase_analysis
from sendepsic.synthesis import component_labels
import test_clear_faults as base
import test_clear_faults_2 as batch2
from test_labels_together import quiet


def _raises(kind, fn, *args, **kwargs):
    try:
        quiet(fn, *args, **kwargs)
    except kind as err:
        return str(err)
    raise AssertionError("no %s" % kind.__name__)


def check_pattern_list(tmp):
    """Length, index, slice, loop, np.asarray and pickle give what a list of the same arrays gives."""
    rng = np.random.default_rng(0)
    ref = [rng.random((9, 7)) * 1e5 for _ in range(12)]
    path = os.path.join(tmp, "p.h5")
    a, b, empty = PatternList(path, "a"), PatternList(path, "b"), PatternList(path, "c")
    for k, r in enumerate(ref):
        a.append(r)
        if k % 5 == 4:
            b.append(-r)
            flush_all({"a": a, "b": b, "c": empty})
            assert not a._waiting and not b._waiting
    assert len(a) == 12 and len(b) == 2 and len(empty) == 0 and list(empty) == [] and np.asarray(empty).size == 0
    assert np.array_equal(np.asarray(a), np.array(ref)) and np.asarray(a).dtype == float
    assert np.array_equal(a[-1], ref[-1]) and np.array_equal(a[3], ref[3]) and np.array_equal(np.array(a[2:9:3]), np.array(ref[2:9:3]))
    assert all(np.array_equal(x, y) for x, y in zip(a, ref)) and np.array_equal(np.array(a[::-1]), np.array(ref[::-1]))
    _raises(IndexError, a.__getitem__, 12)
    c = pickle.loads(pickle.dumps(a))
    assert len(pickle.dumps(a)) < 1000 and np.array_equal(np.asarray(c), np.array(ref))
    r = ref[0].copy()
    b.append(r)
    r[:] = 0                                     # the list keeps the pattern as it was when appended
    assert np.array_equal(b[2], ref[0])
    os.rename(path, path + ".moved")
    assert "area_patterns" in _raises(FileNotFoundError, lambda: np.asarray(c)) or "not there" in _raises(FileNotFoundError, lambda: np.asarray(c))


def check_area_step(tmp):
    """The area step fills area_patterns.h5: every area's pattern is the sum of the raw data over its outline; the state
    file holds none of them; a second call starts the file again; a moved run folder can be pointed at."""
    root, rng = os.path.join(tmp, "areas"), np.random.default_rng(0)
    for dt in base.DTS[:2]:
        batch2.scan_with_holes(os.path.join(root, "a", dt), dt, rng)
    run = quiet(base.load, root, ["a"], 10)
    quiet(run.basic_setup, [], 0.0, base.PROFILE_LENGTH * base.STEP, visual=False)
    np.random.seed(0)
    quiet(run.NMF_decompose, 2, verbose=False)
    quiet(run.NMF_comparison, percentile_threshold=50, visual_individual=False)
    kw = dict(visual=False, eps=1.5, min_sample=4, virtual_4D=True, dp_shape=[6, 6], crop_ind=[0, 6, 0, 6],
              boundary_method="custom", fill_method="path")
    quiet(run.single_phase_investigation, **kw)
    file = run.run_path("area_patterns.h5")
    n = {k: len(v) for k, v in run.dp_storage.items()}
    assert os.path.exists(file) and sum(n.values()) >= 3 and not any(p._waiting for p in run.dp_storage.values())
    checked = 0
    for key, patterns in run.dp_storage.items():
        assert len(patterns) == len(run.dp_num_pixel[key]) == len(run.dp_mask_pixel[key]), key
        if len(patterns):
            stack = np.asarray(patterns)
            means = stack / np.asarray(run.dp_num_pixel[key], dtype=float)[:, None, None]   # as the notebooks do
            assert means.shape == stack.shape and np.isfinite(means).all() and stack.dtype == float and stack.sum() > 0
            checked += len(patterns)
    first = {k: np.asarray(v) for k, v in run.dp_storage.items()}
    state = os.path.join(tmp, "state.pkl")
    quiet(run.save_state, state)
    with open(state, "rb") as f:
        back = pickle.load(f)
    assert all(np.array_equal(np.asarray(back.dp_storage[k]), first[k]) for k in first)
    assert b"area_patterns.h5" in open(state, "rb").read() and all(p._waiting == [] for p in back.dp_storage.values())
    quiet(run.single_phase_investigation, **kw)
    assert {k: len(v) for k, v in run.dp_storage.items()} == n
    assert all(np.array_equal(np.asarray(run.dp_storage[k]), first[k]) for k in first)
    moved = os.path.join(tmp, "moved")
    shutil.copytree(run.run_dir, moved)
    relocate(back, moved)
    assert all(p.path == os.path.join(moved, "area_patterns.h5") for p in back.dp_storage.values())
    assert all(np.array_equal(np.asarray(back.dp_storage[k]), first[k]) for k in first) and checked == sum(n.values())


def _phase(tmp, absent=None, samples=("x", "c"), candidates=("A", "B", "A_2pct")):
    """The planted scans of samples x (holds A and B) and c (holds no B), matched with a declaration."""
    if "run" not in _RUN:
        _RUN["root"] = os.path.join(tmp, "planted")
        guarantees.write_planted_data(_RUN["root"])
        _RUN["run"] = guarantees._analyse(_RUN["root"], list(samples), os.path.join(tmp, "runs"), seed=7)
    run = _RUN["run"]
    profiles = np.array([np.asarray(run.lv_line_sub[lv][si], dtype=float) for si in range(2) for lv in range(run.num_comp)])
    pa = quiet(phase_analysis, output_dir=os.path.join(tmp, "phase"))
    quiet(pa.phase_matching_initialization, str_path=[os.path.join(_RUN["root"], "cif", n + ".cif") for n in candidates],
          target_structures=list(candidates), profile=profiles, num_comp=run.num_comp, num_sub=2,
          crop_q=[0.15, guarantees.Q_RANGE[1]], profile_step=guarantees.STEP, sample_names=list(samples), fit_id=run.fit_id,
          absent=absent)
    quiet(pa.MMAD_matching, profile_step_list=None, profile_step_sig_figs=[2, 3], profile_prominence=1e-6, max_num_peaks=3,
          xrd_step_list=[0.0005], xrd_broadening_list=[0.006, 0.009], xrd_prominence_list=[0.005], num_good_match=3)
    for rule in (pa.best_match_diff, pa.best_match_frequency, pa.best_match_median, pa.compare_all_methods):
        quiet(rule)
    quiet(pa.label_with_margins, ring_width=guarantees.PLANTED_RING_WIDTH)
    quiet(pa.label_together, ring_width=guarantees.PLANTED_RING_WIDTH)
    return pa


_RUN = {}
KEYS = ["sample", "component", "status", "label", "candidates"]


def _rule_labels(pa):
    return {rule: {k: v[0] for k, v in component_labels(pa, 2, pa.num_comp, rule).items()}
            for rule in ("diff", "frequency", "median", "margins", "together")}


def check_absent_structure(tmp):
    """B declared absent in c: no rule names it there, nothing changes in x, and the labels without the declaration are
    exactly the labels of an analysis without one."""
    free, held = _phase(tmp), _phase(tmp, absent={"c": "B"})
    before, after = _rule_labels(free), _rule_labels(held)
    named = {rule: sum("B" == v for (i, _), v in labels.items() if i == 1) for rule, labels in before.items()}
    assert max(named.values()) >= 1, "B is named nowhere in c, so the check shows nothing: %s" % named
    for rule in before:
        assert all(after[rule][k] == before[rule][k] for k in before[rule] if k[0] == 0), rule
        assert not any("B" in str(v).replace("undecided between ", "").split(" and ") for (i, _), v in after[rule].items() if i == 1), (rule, after[rule])
    assert held.cif_library_id == free.cif_library_id and held.diff_best_index == free.diff_best_index
    for name in ("margin_labels", "together_labels"):
        a, b = getattr(free, name), getattr(held, name)
        c = b[b["sample"] == "SI2"]
        want = a[a["sample"] == "SI2"]
        assert list(c["label_if_allowed"]) == list(want["label"]) and list(c["status_if_allowed"]) == list(want["status"])
        assert list(c["candidates_if_allowed"].fillna("")) == list(want["candidates"].fillna(""))
        assert set(c["declared_absent"]) == {"B"} and set(b.loc[b["sample"] == "SI1", "declared_absent"]) == {""}
        assert not any("if_allowed" in col or col == "declared_absent" for col in a.columns), "a run without a declaration changed"
        assert not any("B" in str(v).split(", ") for v in c["candidates"])
    assert "B" not in set(held.together_labels.loc[held.together_labels["sample"] == "SI2", "leading_phase"])
    undeclared = held.winners_if_allowed()["SI2"]
    for rule in ("diff", "frequency", "median"):
        assert {lv: w[rule] for lv, w in undeclared.items()} == {"LV%d" % (lv + 1): before[rule][(1, "LV%d" % (lv + 1))] for lv in range(free.num_comp)}, rule


def check_absent_reported(tmp):
    """The control report, the phase report and the score files say what the declaration changed."""
    free, held = _phase(tmp), _phase(tmp, absent={"SI2": ["B"]})
    for rule in ("margins", "together"):
        a = quiet(free.control_report, control="c", absent="B", label_rule=rule)
        b = quiet(held.control_report, label_rule=rule)
        same = ["component", "today_label", "today_label_absent", "label", "label_absent", "candidates"]
        pd.testing.assert_frame_equal(a[same], b[same])
        assert not (b["label_now"] == "B").any() and list(a["label_now"]) == list(a["label"])
        assert list(quiet(held.control_report, control="c", absent="B", label_rule=rule)["label"]) == list(b["label"])
    text = quiet(held.summary_report)
    assert "Declared Absences" in text and "c: declared absent B" in text and "Label Without the Declaration" in text
    assert "Declared Absences" not in quiet(free.summary_report)
    # x has no declaration: the report warns that its labels and c's come from different lists, and counts the cases
    changed = [lv for lv, w in held.winners_if_allowed()["SI2"].items() if w["frequency"] == "B"]
    kept = sum(held.frequency_winners["SI1"][lv] == "B" for lv in changed)
    assert changed and "x may still get these labels" in text and "%d of the %d labels the declaration changed" % (kept, len(changed)) in text
    both = quiet(_phase(tmp, absent={"x": "A_2pct", "c": "B"}).summary_report)
    assert "Declared Absences" in both and "may still get these labels" not in both
    scores, every = pd.read_csv(held.run_path("mmad_scores.csv")), pd.read_csv(held.run_path("mmad_scores_if_allowed.csv"))
    assert not ((scores["Sub Index"] == "SI2") & (scores["Structure"] == "B")).any() and "B" in set(every["Structure"])
    assert set(every["Sub Index"]) == {"SI2"} and not os.path.exists(free.run_path("mmad_scores_if_allowed.csv"))
    whole = pd.read_csv(free.run_path("mmad_scores.csv"))
    pd.testing.assert_frame_equal(whole[whole["Sub Index"] == "SI2"].reset_index(drop=True), every)
    _raises(ValueError, free.control_report)


def check_absent_checked(tmp):
    """Names that do not exist, and a sample left with no candidate, stop the analysis."""
    assert "'z'" in _raises(ValueError, _phase, tmp, absent={"z": "B"})
    assert "not among the candidate" in _raises(ValueError, _phase, tmp, absent={"c": "BA"})
    assert "every candidate" in _raises(ValueError, _phase, tmp, absent={"c": ["A", "B", "A_2pct"]})


CHECKS = [check_pattern_list, check_area_step, check_absent_structure, check_absent_reported, check_absent_checked]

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
