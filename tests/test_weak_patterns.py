"""Checks for the tenth batch: the weak-pattern check without intensity units, and the Au reference.

Run with:  python tests/test_weak_patterns.py
Each check builds small synthetic data in a temporary folder.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sendepsic import guarantees, synthetic
from sendepsic.masks import component_masks, fit_misfit, profile_noise
from sendepsic.reference import match_reference, read_au_references, reference_spread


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


def check_measures_have_no_units(tmp):
    """Both measures stay the same when a profile is scaled (and its coefficients with it); an all-zero
    profile gets 1; noise scores a noisy profile above a smooth one."""
    rng = np.random.default_rng(3)
    q = np.linspace(0, 1, 60)
    smooth = np.exp(-0.5 * ((q - 0.5) / 0.1) ** 2)
    noisy = smooth + 0.3 * rng.normal(size=q.size)
    profiles = np.vstack([smooth, noisy, np.zeros_like(q)])
    vectors = np.vstack([smooth, np.ones_like(q)])
    coeffs = np.array([[1.0, 0.0], [0.9, 0.05], [0.0, 0.0]])
    fit1, noise1 = fit_misfit(profiles, coeffs, vectors), profile_noise(profiles)
    fit2, noise2 = fit_misfit(7.0 * profiles, 7.0 * coeffs, vectors), profile_noise(7.0 * profiles)
    assert np.allclose(fit1, fit2) and np.allclose(noise1, noise2)
    assert fit1[0] < 1e-9 and fit1[1] > 0.3 and fit1[2] == 1.0 and noise1[2] == 1.0
    assert noise1[1] > 5 * noise1[0]


def check_check_off_and_on(tmp):
    """Off: every rule gives the masks it gave without the check. On: weak pixels count for no component under
    every rule, the percentile thresholds come from the other pixels, and NaN values count as weak."""
    rng = np.random.default_rng(4)
    coeffs = [rng.random((10, 10, 3)).astype(np.float32) for _ in range(2)]
    vectors = rng.random((3, 12))
    for rule in ("percentile", "share", "assign"):
        a, wa, _ = component_masks(coeffs, vectors, rule=rule)
        b, wb, _ = component_masks(coeffs, vectors, rule=rule, weak_measure=None, weak_limit=None, weak_values=None)
        assert all(np.array_equal(x, y) for x, y in zip(a, b)) and not any(w.any() for w in wa), rule
    values = [rng.random((10, 10)) for _ in range(2)]
    values[1][0, 0] = np.nan
    for rule in ("percentile", "share", "assign"):
        masks, weak, info = component_masks(coeffs, vectors, rule=rule, weak_measure="noise", weak_limit=0.7,
                                            weak_values=values)
        for m, w, v in zip(masks, weak, values):
            assert np.array_equal(w, ~(v <= 0.7)) and not m[w].any(), rule
        assert weak[1][0, 0]
        if rule == "percentile":
            pooled = np.concatenate([c[~w] for c, w in zip(coeffs, weak)])
            assert np.allclose(info["thresholds"], [np.percentile(pooled[:, lv], 90) for lv in range(3)])


def check_vacuum_on_planted_scans(tmp):
    """Fit misfit above 0.45 flags every planted vacuum pixel and no other pixel; weak_pattern_maps gives one map
    per scan; the percentile rule with the check leaves vacuum out of every mask."""
    run, maps = planted_run(tmp)
    fit = run.weak_pattern_maps("fit")
    assert [len(s) for s in fit] == [len(p) for p in run.loaded_data_path]
    k = 0
    for i, sub in enumerate(run.subfolders):
        for j, path in enumerate(run.loaded_data_path[i]):
            vacuum = maps[sub][os.path.basename(path)[:15]] == "vacuum"
            assert fit[i][j].shape == vacuum.shape
            assert (fit[i][j][vacuum] > 0.45).all() and (fit[i][j][~vacuum] <= 0.45).all(), (sub, j)
            k += 1
    masks, weak, _ = run._component_masks("percentile", 90, 0.3, "fit", 0.45)
    labels = guarantees._scan_labels(run, maps)
    for m, w, lab in zip(masks, weak, labels):
        assert np.array_equal(w, lab == "vacuum") and not m[lab == "vacuum"].any()


def check_au_reference_files(tmp):
    """The Au files are read from a folder (other .json files skipped), their spread is per camera length, and a
    step is matched to the nearest Au scan."""
    root = os.path.join(tmp, "au")
    a = synthetic.write_au_reference(root, "20250912_152928", 0.009525649003917832, 0.2)
    synthetic.write_au_reference(root, "20250912_153027", 0.009545552734631802, 0.2)
    synthetic.write_au_reference(root, "20250912_155744", 0.005130747461516552, 0.4)
    with open(os.path.join(root, "notes.json"), "w") as f:
        json.dump({"comment": "not a calibration"}, f)
    refs = read_au_references(root)
    assert len(refs) == 3 and read_au_references(a)[0]["step"] == refs[0]["step"]
    spread = reference_spread(refs)
    assert spread[0.2]["scans"] == 2 and abs(spread[0.2]["spread"] - 0.0020873) < 1e-5 and spread[0.4]["spread"] is None
    ref, diff = match_reference(0.00952565, refs)
    assert ref["file"] == a and abs(diff) < 1e-6
    ref, diff = match_reference(0.0051, refs)
    assert ref["camera_length"] == 0.4 and diff < 0
    for bad in (os.path.join(tmp, "missing"), os.path.join(root, "notes.json")):
        try:
            read_au_references(bad)
        except (FileNotFoundError, ValueError):
            continue
        raise AssertionError("no error for %s" % bad)


def check_au_reference_in_a_run(tmp):
    """A scan 2% off its Au scan is named in a warning (and only it); with au_correct its step becomes the Au
    step and its rings move back; the run record and the report carry the match; a subfolder left out of a
    dict reference has none."""
    from sendepsic.radial_profile import radial_profile_analysis
    root = os.path.join(tmp, "calibration")
    _, wrong, au = guarantees.write_calibration_data(root)
    out = os.path.join(tmp, "runs")
    named, messages = guarantees._calibration_run(root, out, au_reference=au)
    au_warn = [m for m in messages if "Au cross-grating" in m]
    assert len(au_warn) == 1 and wrong in au_warn[0] and "au_correct=True" in au_warn[0]
    assert not any(d in au_warn[0] for d in guarantees.DATETIMES["x"] if d != wrong)
    fixed, _ = guarantees._calibration_run(root, out, au_reference=au, au_correct=True)
    j = [os.path.basename(p)[:15] for p in fixed.loaded_data_path[0]].index(wrong)
    match = fixed.au_matches[0][j]
    assert match["corrected"] and abs(match["au_difference"] - 0.02) < 1e-9
    assert fixed.pixel_size_split[0][j] == guarantees.STEP and not fixed.q_resampled
    assert guarantees._ring_offset(fixed, wrong) <= guarantees.STEP / 2 < guarantees._ring_offset(named, wrong)
    record = json.load(open(fixed.run_path("run_record.json")))
    files = record["inputs"]["files"]
    assert record["inputs"]["au_correct"] is True and record["inputs"]["au_tolerance"] == 0.005
    entry = [f for f in files if wrong in f["file"]][0]
    assert entry["corrected"] and entry["q_step_in_file"] != entry["q_step"] and entry["au_reference"].endswith("cm.json")
    quiet(fixed.basic_setup, [], guarantees.Q_RANGE[0], guarantees.Q_RANGE[1], visual=False)
    text = quiet(fixed.summary_report)
    assert "Au Reference" in text and "corrected" in text and "1 outside the tolerance" in text
    plain = quiet(radial_profile_analysis, root, ["x"], guarantees.LENGTH, 10, None, [], [], verbose=False, output_dir=out,
                  au_reference={})
    assert all(m is None for m in plain.au_matches[0])
    try:
        quiet(radial_profile_analysis, root, ["x"], guarantees.LENGTH, 10, None, [], [], verbose=False, output_dir=out,
              au_reference={"z": au})
    except ValueError:
        pass
    else:
        raise AssertionError("no error for a reference to a subfolder that is not loaded")


def check_record_and_report(tmp):
    """NMF_comparison with the check records its measure and limit, the per-scan table counts the weak pixels and
    the report states the check."""
    run, maps = planted_run(tmp)
    quiet(run.NMF_comparison, visual_individual=False, mask_rule="share", weak_measure="fit", weak_limit=0.45)
    table, _ = quiet(run.per_scan_table, n_boot=100)
    vacuum = sum(int((lab == "vacuum").sum()) for lab in guarantees._scan_labels(run, maps))
    assert table.groupby("scan")["weak_pixels"].first().sum() == vacuum
    assert "fit misfit is above 0.45" in run.scan_table_settings["mask_rule"]
    record = json.load(open(run.run_path("run_record.json")))
    step = [s for s in record["steps"] if s["step"] == "NMF_comparison"][-1]
    assert step["settings"]["weak_measure"] == "fit" and step["settings"]["weak_limit"] == 0.45
    text = quiet(run.summary_report)
    assert "weak patterns" in text and "Au Reference**: none given" in text


CHECKS = [check_measures_have_no_units, check_check_off_and_on, check_vacuum_on_planted_scans, check_au_reference_files,
          check_au_reference_in_a_run, check_record_and_report]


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
