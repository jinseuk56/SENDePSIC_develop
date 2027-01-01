"""Checks for the eleventh batch: the joint fit and one ruler.

Run with:  python tests/test_joint_fit.py
Fit IDs, intervals that allow for few scans, differences between samples, the guard against combining
runs from different fits, components named by their main ring, and the declared component count beside
the sweep's suggestion. Each check builds small synthetic data in a temporary folder.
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
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sendepsic import guarantees
from sendepsic.compare import (combine_runs, component_name, fit_identity, input_identity, main_ring, sample_contrasts,
                               t_interval, welch_interval)


def quiet(fn, *args, **kwargs):
    import matplotlib.pyplot as plt
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(*args, **kwargs)
    plt.close("all")
    return out


_PLANTED = {}


def planted_run(tmp):
    """Samples x and y of the guarantee scorecard, fitted once (seed 7, 3 components)."""
    if "run" not in _PLANTED:
        root = os.path.join(tmp, "planted")
        _PLANTED["root"] = root
        _PLANTED["maps"] = guarantees.write_planted_data(root)
        _PLANTED["run"] = guarantees._analyse(root, ["x", "y"], os.path.join(tmp, "runs"), seed=7)
    return _PLANTED["run"], _PLANTED["root"]


def check_identities(tmp):
    """The IDs repeat for the same input and settings and change with any of them."""
    rng = np.random.default_rng(0)
    data = rng.random((50, 20))
    q = np.arange(20) * 0.01
    scans = [("x", "a.hspy", 5, 5), ("y", "b.hspy", 5, 5)]
    base = input_identity(data, q, scans, "variance")
    assert base == input_identity(data.copy(), q.copy(), [tuple(s) for s in scans], "variance")
    changed = data.copy()
    changed[3, 4] += 1e-9
    others = [input_identity(changed, q, scans, "variance"), input_identity(data, q * 1.02, scans, "variance"),
              input_identity(data, q, scans[::-1], "variance"), input_identity(data, q, scans, "mean"),
              input_identity(data, None, scans, "variance")]
    assert len(set(others + [base])) == len(others) + 1
    settings = {"num_comp": 3, "seed": 7, "tolerance": 1e-4}
    fit = fit_identity(base, settings)
    assert fit == fit_identity(base, dict(settings)) and len(fit) == 12
    assert fit != fit_identity(base, dict(settings, seed=8)) and fit != fit_identity(base, dict(settings, num_comp=4))
    assert fit != fit_identity(others[0], settings)


def check_intervals(tmp):
    """The t interval matches the textbook formula and widens with few scans; the Welch interval matches
    scipy's; the edge cases give NaN or a zero-width interval."""
    f = np.array([0.10, 0.13, 0.12])
    lo, hi = t_interval(f)
    half = stats.t.ppf(0.975, 2) * f.std(ddof=1) / np.sqrt(3)
    assert np.isclose(lo, f.mean() - half) and np.isclose(hi, f.mean() + half)
    # a bootstrap over 3 scans is about half as wide
    boots = np.random.default_rng(0).choice(f, size=(4000, 3)).mean(axis=1)
    b_lo, b_hi = np.percentile(boots, [2.5, 97.5])
    assert (hi - lo) > 1.8 * (b_hi - b_lo)
    assert all(np.isnan(t_interval([0.2])))
    a, b = np.array([0.30, 0.35, 0.33, 0.31]), np.array([0.20, 0.26, 0.22])
    diff, lo, hi, df = welch_interval(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    assert np.isclose(diff, a.mean() - b.mean()) and np.isclose(lo, ref.low) and np.isclose(hi, ref.high)
    assert np.isfinite(df) and 2 < df < 5
    assert np.allclose(welch_interval([0.2, 0.2], [0.1, 0.1])[1:3], [0.1, 0.1])   # neither side varies
    assert np.isnan(welch_interval([0.2], [0.1, 0.12])[1])
    d, lo, hi, _ = welch_interval([0.2, 0.2, 0.2], [0.1, 0.15, 0.12])
    assert lo < d < hi


def check_sample_contrasts(tmp):
    """Every pair (or every sample against a reference), first minus second in loading order; a sample
    with one scan gets no interval; an unknown reference is refused."""
    rows = []
    for sample, base, spread in (("a", 0.30, 0.01), ("b", 0.10, 0.01), ("c", 0.30, 0.02)):
        for k, d in enumerate((-1, 0, 1)):
            for comp, shift in (("LV1", 0.0), ("LV2", 0.05)):
                rows.append(dict(fit_id="f1", sample=sample, scan="s%d" % k, component=comp, main_ring_q=0.2,
                                 fraction=base + shift + d * spread, mask_rule="share"))
    rows.append(dict(fit_id="f1", sample="d", scan="s0", component="LV1", main_ring_q=0.2, fraction=0.5, mask_rule="share"))
    table = pd.DataFrame(rows)
    c = sample_contrasts(table)
    lv1 = c[c["component"] == "LV1"].set_index(["sample_a", "sample_b"])
    assert len(lv1) == 6 and len(c[c["component"] == "LV2"]) == 3     # sample d has no LV2 rows
    assert lv1.loc[("a", "b"), "excludes_zero"] == True and np.isclose(lv1.loc[("a", "b"), "difference"], 0.2)
    assert lv1.loc[("a", "c"), "excludes_zero"] == False
    assert lv1.loc[("a", "d"), "excludes_zero"] is None and np.isnan(lv1.loc[("a", "d"), "ci_low"])
    assert set(c["fit_id"]) == {"f1"} and set(c["mask_rule"]) == {"share"} and "main_ring_q" in c.columns
    r = sample_contrasts(table, reference="b")
    assert set(zip(r["sample_a"], r["sample_b"])) == {("a", "b"), ("c", "b"), ("d", "b")}
    assert (r.loc[r["sample_a"] == "a", "difference"] > 0).all()
    try:
        sample_contrasts(table, reference="z")
        raise AssertionError("an unknown reference was accepted")
    except ValueError:
        pass


def _fake_run(root, name, fit_id, samples, rule="percentile", weak="none", commit="abc"):
    d = os.path.join(root, name)
    os.makedirs(d)
    rows = [dict(fit_id=fit_id, sample=s, scan="s%d" % k, component="LV1", fraction=0.1 * k, mask_rule=rule,
                 weak_check=weak) for s in samples for k in range(2)]
    t = pd.DataFrame(rows)
    if fit_id is None:
        t = t.drop(columns="fit_id")
    t.to_csv(os.path.join(d, "per_scan_table.csv"), index=False)
    with open(os.path.join(d, "run_record.json"), "w") as f:
        json.dump({"inputs": {"subfolders": samples}, "environment": {"git_commit": commit}}, f)
    return d


def check_combine_runs(tmp):
    """Same fit: joined, repeated rows kept once. Different fit, rule, weak-pattern check, or no fit ID:
    refused, with the samples of each fit named; allow_mixed joins with a warning and a record."""
    root = os.path.join(tmp, "combine")
    a = _fake_run(root, "run_a", "f1", ["x", "y"])
    a2 = _fake_run(root, "run_a2", "f1", ["x", "y"])
    b = _fake_run(root, "run_b", "f2", ["x"])
    r = _fake_run(root, "run_rule", "f1", ["x", "y"], rule="share")
    w = _fake_run(root, "run_weak", "f1", ["x", "y"], weak="fit > 0.45")
    old = _fake_run(root, "run_old", None, ["x", "y"])
    joined = combine_runs([a, a2])
    assert len(joined) == 4 and joined.attrs["combine_record"]["repeated_rows_dropped"] == 4
    assert not joined.attrs["combine_record"]["mixed"]
    for other, words in ((b, ["different fits", "f2 of x", "f1 of x, y"]), (r, ["different mask rules"]),
                         (w, ["different weak-pattern checks"]), (old, ["no fit ID"])):
        try:
            combine_runs([a, other])
            raise AssertionError("combined %s" % other)
        except ValueError as err:
            for word in words:
                assert word in str(err), (word, str(err))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mixed = combine_runs([a, b], allow_mixed=True, reason="test", save_to=os.path.join(root, "out"))
    assert any("do not compare" in str(x.message) for x in caught)
    assert len(mixed) == 6 and set(mixed["fit_id"]) == {"f1", "f2"} and set(mixed["run"]) == {"run_a", "run_b"}
    assert mixed.attrs["combine_record"]["mixed"] and mixed.attrs["combine_record"]["reason"] == "test"
    assert os.path.exists(os.path.join(root, "out", "combined_per_scan_table.csv"))
    assert os.path.exists(os.path.join(root, "out", "combine_record.json"))
    c = _fake_run(root, "run_c", "f1", ["x", "y"], commit="def")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        combine_runs([a, c])
    assert any("package versions" in str(x.message) for x in caught)


def check_main_ring(tmp):
    """The strongest interior peak names a component; no q axis gives a bare LV name."""
    q = np.arange(40) * 0.01
    v = np.exp(-0.5 * ((q - 0.25) / 0.01) ** 2) + 0.6 * np.exp(-0.5 * ((q - 0.1) / 0.01) ** 2) + 2.0 * (q > 0.385)
    assert np.isclose(main_ring(q, v), 0.25)                    # the edge rise is not a peak
    assert np.isclose(main_ring(q, np.linspace(0, 1, 40)), 0.39)  # no peak: the highest point
    assert component_name(2, 0.2764) == "LV3 (0.276 Å⁻¹)" and component_name(0, np.nan) == "LV1"
    assert np.isnan(main_ring(None, v))


def check_planted_run(tmp):
    """On the planted scans: the fit ID is on every table and in the run record, repeats with the same
    scans and seed, and changes with the seed; components are named by their planted rings; a table from
    an earlier fit is refused; the report shows the fit, the names, t intervals and the differences."""
    run, root = planted_run(tmp)
    assert len(run.fit_id) == 12 and len(run.input_id) == 12
    assert run.component_names[:2] == ["LV1 (0.200 Å⁻¹)", "LV2 (0.250 Å⁻¹)"], run.component_names  # B and A rings
    assert set(run.scan_table["fit_id"]) == {run.fit_id} and set(run.scan_summary["fit_id"]) == {run.fit_id}
    assert {"main_ring_q", "weak_check", "t95_low", "t95_high"} <= set(run.scan_table.columns) | set(run.scan_summary.columns)
    contrasts = quiet(run.sample_contrasts)
    assert set(contrasts["fit_id"]) == {run.fit_id} and len(contrasts) == 3
    assert os.path.exists(run.run_path("sample_contrasts.csv"))
    quiet(run.mask_rule_comparison, n_boot=100)
    all_rules = quiet(run.sample_contrasts, all_rules=True)
    assert set(all_rules["mask_rule"]) == {"percentile", "share", "assign"} and len(all_rules) == 9
    text = quiet(run.summary_report)
    for words in ("**Fit**: `%s`" % run.fit_id, "LV2 (0.250 Å⁻¹)", "95% Interval (t)", "## Differences Between Samples",
                  "3 differences tested"):
        assert words in text, words
    with open(run.run_path("run_record.json"), encoding="utf-8") as f:
        record = json.load(f)
    fit_step = [s for s in record["steps"] if s["step"] == "NMF_decompose"][-1]
    assert fit_step["resolved"]["fit_id"] == run.fit_id and fit_step["resolved"]["fit_samples"] == ["x", "y"]
    assert [s for s in record["steps"] if s["step"] == "sample_contrasts"]
    again = guarantees._analyse(root, ["x", "y"], os.path.join(tmp, "runs"), seed=7)
    assert again.fit_id == run.fit_id and again.input_id == run.input_id
    quiet(again.NMF_decompose, 3, verbose=False, seed=8)
    assert again.fit_id != run.fit_id and again.input_id == run.input_id
    try:
        quiet(again.sample_contrasts)   # its per-scan table is from the seed-7 fit
        raise AssertionError("a per-scan table from an earlier fit was used")
    except ValueError as err:
        assert "run per_scan_table again" in str(err)


def check_component_count(tmp):
    """The declared count stands beside the sweep's suggestion; the sweep restores the fit (and its ID); a
    sweep on a different NMF input is said not to compare."""
    run, root = planted_run(tmp)
    run2 = guarantees._analyse(root, ["x", "y"], os.path.join(tmp, "runs"), seed=7)
    fit_id, names = run2.fit_id, list(run2.component_names)
    quiet(run2.component_sweep, num_comp_list=range(2, 6), seeds=(0, 1), rescale_0to1=True)
    assert run2.fit_id == fit_id and run2.component_names == names and run2.num_comp == 3
    check = run2._count_check()
    assert check["declared"] == 3 and check["same_input"] and check["suggest_threshold"] == 0.05
    assert check["differs"] == (3 not in check["suggested"])
    text = quiet(run2.summary_report)
    assert "Declared count 3; the sweep suggests" in text
    assert "5.0 |" not in text.split("## Component Count")[1]          # counts are whole numbers
    quiet(run2.component_sweep, num_comp_list=range(2, 5), seeds=(0,), rescale_0to1=False)
    assert not run2._count_check()["same_input"]
    assert "different NMF input" in quiet(run2.summary_report)
    with open(run2.run_path("run_record.json"), encoding="utf-8") as f:
        record = json.load(f)
    sweep = [s for s in record["steps"] if s["step"] == "component_sweep"][-1]
    assert sweep["resolved"]["component_count"]["same_input"] is False and sweep["resolved"]["input_id"]


CHECKS = [check_identities, check_intervals, check_sample_contrasts, check_combine_runs, check_main_ring,
          check_planted_run, check_component_count]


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
