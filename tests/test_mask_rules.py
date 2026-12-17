"""Checks for the ninth batch: the three mask rules (percentile, share, assign).

Run with:  python tests/test_mask_rules.py
Each check builds small synthetic data in a temporary folder.
"""
import contextlib
import io
import json
import os
import sys
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sendepsic import guarantees
from sendepsic.masks import component_masks, signal_shares


def quiet(fn, *args, **kwargs):
    import matplotlib.pyplot as plt
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(*args, **kwargs)
    plt.close("all")
    return out


_PLANTED = {}


def planted_run(tmp):
    """Samples x and y of the guarantee scorecard (overlaps and vacuum included), fitted once."""
    if "run" not in _PLANTED:
        root = os.path.join(tmp, "planted")
        _PLANTED["maps"] = guarantees.write_planted_data(root)
        _PLANTED["run"] = guarantees._analyse(root, ["x", "y"], os.path.join(tmp, "runs"), seed=7)
    return _PLANTED["run"], _PLANTED["maps"]


def check_percentile_unchanged(tmp):
    """The default rule gives exactly the masks the old code gave (pooled percentile, strict >)."""
    run, _ = planted_run(tmp)
    quiet(run.NMF_comparison, percentile_threshold=85, visual_individual=False)
    k = 0
    for i in range(len(run.subfolders)):
        for j in range(len(run.loaded_data_path[i])):
            for lv in range(run.num_comp):
                thresh = np.percentile(run.run_SI.DR_coeffs[:, lv], 85)
                old = run.run_SI.coeffs_reshape[k][:, :, lv].copy()
                old[old <= thresh] = 0
                old[old > thresh] = 1
                new = run.thresh_coeff_split[lv][i][j]
                assert new.dtype == old.dtype and np.array_equal(new, old), (i, j, lv)
            k += 1
    assert run.mask_rule == "percentile" and run.percentile_threshold == 85
    assert not any(w.any() for sub in run.weak_split for w in sub)


def check_share_is_scale_free(tmp):
    """Share and assign do not change when NMF moves scale between a loading vector and its coefficients,
    nor when a pixel's coefficients all grow (a brighter pixel)."""
    rng = np.random.default_rng(1)
    coeffs = [rng.random((6, 5, 3)) for _ in range(2)]
    vectors = rng.random((3, 20))
    s = np.array([5.0, 0.2, 1.0])
    for rule in ("share", "assign"):
        a, _, _ = component_masks(coeffs, vectors, rule=rule, share_threshold=0.3)
        b, _, _ = component_masks([c / s for c in coeffs], vectors * s[:, None], rule=rule, share_threshold=0.3)
        brighter = [c.copy() for c in coeffs]
        brighter[0][2, 3] *= 7.0
        c, _, _ = component_masks(brighter, vectors, rule=rule, share_threshold=0.3)
        assert all(np.array_equal(x, y) for x, y in zip(a, b)), rule
        assert all(np.array_equal(x, y) for x, y in zip(a, c)), rule
    shares, total = signal_shares(coeffs[0], vectors)
    assert np.allclose(shares.sum(axis=-1), 1.0) and np.all(total > 0)


def check_assign_and_weak(tmp):
    """Assign gives each pixel to one component; weak-pattern pixels count for none; bad settings stop."""
    rng = np.random.default_rng(2)
    coeffs = [rng.random((8, 8, 3))]
    coeffs[0][0, 0] = 0.0                                   # no reconstructed signal: left out
    vectors = rng.random((3, 10))
    values = [np.full((8, 8), 0.1)]
    values[0][1, :] = 0.9                                   # a row of poorly fitted patterns: weak above the limit
    masks, weak, info = component_masks(coeffs, vectors, rule="assign", weak_measure="fit", weak_limit=0.5,
                                        weak_values=values)
    m, w = masks[0], weak[0]
    assert w[0, 0] and w[1].all() and w.sum() == 1 + 8
    assert np.array_equal(m.sum(axis=-1), (~w).astype(int))
    assert info["weak_measure"] == "fit" and info["weak_limit"] == 0.5 and "weak patterns" in info["description"]
    for kwargs in (dict(rule="nearest"), dict(rule="share", share_threshold=0.0), dict(rule="share", weak_measure="fit"),
                   dict(rule="share", weak_measure="fit", weak_limit=0.5), dict(rule="share", weak_limit=0.5),
                   dict(rule="share", weak_measure="brightness", weak_limit=0.5, weak_values=values),
                   dict(rule="percentile", percentile_threshold=100)):
        try:
            component_masks(coeffs, vectors, **kwargs)
        except ValueError:
            continue
        raise AssertionError("no error for %s" % kwargs)


def check_rules_on_planted_scans(tmp):
    """On planted scans, share and assign with the weak-pattern check get every pixel outside the overlap regions
    right and leave vacuum out; the percentile rule takes a fixed share of the other pixels."""
    run, maps = planted_run(tmp)
    for rule in ("share", "assign"):
        m, _ = guarantees._measured(run, maps, rule)
        assert np.allclose(m["measured_outside_overlap"], m["planted_outside_overlap"], atol=0.005), rule
        masks = guarantees._rule_masks(run, rule)
        k = 0
        for i, sub in enumerate(run.subfolders):
            for path in run.loaded_data_path[i]:
                vacuum = maps[sub][os.path.basename(path)[:15]] == "vacuum"
                assert not masks[k][vacuum].any(), (rule, sub)
                k += 1
    m, _ = guarantees._measured(run, maps, "percentile")
    assert (m["planted"] - m["measured"]).max() > 0.3     # the known failure the batch is about


def check_comparison_and_record(tmp):
    """mask_rule_comparison tables every rule from one fit without touching the masks in use; NMF_comparison
    with another rule records it, and the per-scan table and report say which rule made the numbers."""
    run, _ = planted_run(tmp)
    quiet(run.NMF_comparison, percentile_threshold=90, visual_individual=False)
    table, _ = quiet(run.per_scan_table, n_boot=100)
    before = [np.array(m) for lv in run.thresh_coeff_split for sub in lv for m in sub]
    rules, summary = quiet(run.mask_rule_comparison, weak_measure="fit", weak_limit=0.45, n_boot=100)
    after = [np.array(m) for lv in run.thresh_coeff_split for sub in lv for m in sub]
    assert all(np.array_equal(a, b) for a, b in zip(before, after))
    n_scans = sum(len(p) for p in run.loaded_data_path)
    assert len(rules) == 3 * n_scans * run.num_comp and set(rules["mask_rule"]) == {"percentile", "share", "assign"}
    plain, _ = quiet(run.mask_rule_comparison, n_boot=100, save=False)
    pct = plain[plain["mask_rule"] == "percentile"].reset_index(drop=True)
    assert np.allclose(pct["fraction"], table["fraction"])
    assert (rules[rules["mask_rule"] == "assign"]["weak_pixels"] > 0).all()
    assert {"mask_rule", "sample", "component", "ci95_low"} <= set(summary.columns)
    for name in ("mask_rule_comparison.csv", "mask_rule_summary.csv"):
        assert os.path.exists(run.run_path(name)), name

    quiet(run.NMF_comparison, visual_individual=False, mask_rule="assign", weak_measure="fit", weak_limit=0.45)
    table, _ = quiet(run.per_scan_table, n_boot=100)
    assert set(table["mask_rule"]) == {"assign"} and run.percentile_threshold is None
    assert "assign" in run.scan_table_settings["mask_rule"]
    for i in range(len(run.subfolders)):
        for j in range(len(run.loaded_data_path[i])):
            total = sum(np.asarray(run.thresh_coeff_split[lv][i][j]) for lv in range(run.num_comp))
            assert total.max() <= 1
    text = quiet(run.summary_report)
    assert "Mask Rule" in text and "dominates" in text
    record = json.load(open(run.run_path("run_record.json")))
    steps = [s for s in record["steps"] if s["step"] == "NMF_comparison"]
    assert steps and steps[-1]["settings"]["mask_rule"] == "assign" and steps[-1]["settings"]["weak_measure"] == "fit"
    assert steps[-1]["settings"]["weak_limit"] == 0.45
    assert any(s["step"] == "mask_rule_comparison" for s in record["steps"])


CHECKS = [check_percentile_unchanged, check_share_is_scale_free, check_assign_and_weak, check_rules_on_planted_scans,
          check_comparison_and_record]


if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    cwd = os.getcwd()
    os.chdir(tmp)     # run folders of objects made without output_dir land here, not in the repository
    failures = 0
    try:
        for check in CHECKS:
            try:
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
