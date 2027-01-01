"""Checks for the run record: one folder per run, the record's contents, the NMF seed, outputs
kept in the run folder, and settings stored as metadata fields.

Run with:  python tests/test_run_record.py
Each check builds small synthetic data in a temporary folder.
"""
import os
import sys
import json
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import hyperspy.api as hs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import test_clear_faults as base
from sendepsic.radial_profile import radial_profile_analysis
from sendepsic.phase import phase_analysis, read_profile_counts


def two_phase_run(tmp, name, output_dir):
    root = os.path.join(tmp, name)
    rng = np.random.default_rng(0)
    for dt in base.DTS[:2]:
        base.two_phase_scan(os.path.join(root, "a", dt), dt, rng)
    return radial_profile_analysis(root, ["a"], base.PROFILE_LENGTH, 10, None, [], [], verbose=False, output_dir=output_dir)


def load_record(run):
    with open(os.path.join(run.run_dir, "run_record.json"), encoding="utf-8") as f:
        return json.load(f)


def check_run_folders(tmp):
    out = os.path.join(tmp, "runs")
    first = two_phase_run(tmp, "folders", out)
    second = two_phase_run(tmp, "folders", out)          # most likely within the same second
    assert first.run_dir != second.run_dir, (first.run_dir, second.run_dir)
    for run in (first, second):
        assert os.path.dirname(run.run_dir) == os.path.abspath(out)
        assert os.path.exists(os.path.join(run.run_dir, "run_record.json"))
        assert run.run_path("x.hspy") == os.path.join(run.run_dir, "x.hspy")


def check_record_contents(tmp):
    run = two_phase_run(tmp, "record", os.path.join(tmp, "runs"))
    run.basic_setup([], 0.0, base.PROFILE_LENGTH * base.STEP, visual=False)
    run.NMF_decompose(2, verbose=False, seed=7)
    run.NMF_comparison(percentile_threshold=50, visual_individual=False)
    run.single_phase_investigation(visual=False, eps=1.5, min_sample=4, virtual_4D=False,
                                   boundary_method="custom", fill_method="path")
    plt.close("all")
    rec = load_record(run)
    assert rec["kind"] == "radial_profile_analysis" and rec["run"] == run.formatted
    env = rec["environment"]
    assert "git_commit" in env and env["versions"]["numpy"] == np.__version__ and env["versions"]["py4DSTEM"]
    files = rec["inputs"]["files"]
    assert len(files) == 2 and all("q_step" in f and "scan_step" in f for f in files)
    steps = [s["step"] for s in rec["steps"]]
    # steps called inside single_phase_investigation are not recorded again
    assert steps == ["basic_setup", "NMF_decompose", "NMF_comparison", "single_phase_investigation"], steps
    nmf = rec["steps"][1]
    assert nmf["settings"]["seed"] == 7 and nmf["resolved"]["seed"] == 7 and nmf["settings"]["num_comp"] == 2
    spi = rec["steps"][3]
    assert spi["settings"]["eps"] == 1.5 and len(spi["resolved"]["cluster_settings_per_scan"]) == 2
    report = run.summary_report()
    assert run.run_dir in report and "NMF Seed" in report


def check_nmf_seed(tmp):
    coeffs = []
    for k in range(2):
        run = two_phase_run(tmp, "seed%d" % k, os.path.join(tmp, "runs"))
        run.basic_setup([], 0.0, base.PROFILE_LENGTH * base.STEP, visual=False)
        run.NMF_decompose(2, verbose=False, seed=123)
        coeffs.append(run.run_SI.DR_coeffs.copy())
    # the same seed gives the same fit up to rounding: multithreaded BLAS may sum in another order
    assert np.allclose(coeffs[0], coeffs[1], rtol=1e-4, atol=1e-5), np.abs(coeffs[0] - coeffs[1]).max()
    # an unset seed is drawn, printed, recorded and repeats the fit when passed back
    run.NMF_decompose(2, verbose=False)
    drawn, first = run.nmf_seed, run.run_SI.DR_coeffs.copy()
    assert load_record(run)["steps"][-1]["resolved"]["seed"] == drawn
    run.NMF_decompose(2, verbose=False, seed=drawn)
    assert np.allclose(first, run.run_SI.DR_coeffs, rtol=1e-4, atol=1e-5)
    # seed 0 gives the input order the old code drew after np.random.seed(0)
    run.NMF_decompose(2, verbose=False, seed=0)
    np.random.seed(0)
    assert np.array_equal(run.run_SI.ri, np.random.choice(run.run_SI.total_num, run.run_SI.total_num, replace=False))


def check_outputs_in_run_folder(tmp):
    run = two_phase_run(tmp, "outputs", os.path.join(tmp, "runs"))
    run.basic_setup([], 0.0, base.PROFILE_LENGTH * base.STEP, visual=False)
    run.NMF_decompose(2, verbose=False, seed=1)
    run.NMF_comparison(percentile_threshold=50, visual_individual=False)
    run.set_figure_save_path(global_save=True)
    run.NMF_summary_save(save=True, also_dp=False)
    plt.close("all")
    written = os.listdir(run.run_dir)
    assert any(name.endswith("_summary.png") for name in written), written
    assert any(name.startswith("NMF_summary_save") for name in written), written


def check_phase_record_and_fields(tmp):
    pa = phase_analysis(output_dir=os.path.join(tmp, "runs"))
    pa.phase_matching_initialization(["/x/A.cif", "/x/B.cif"], [], profile=np.zeros((2, 10)), num_comp=2)
    good = [["SI1", "LV1", "A", "0.010000"], ["SI1", "LV1", "B", "0.020000"]]
    table = base.match_table("SI1", [("LV1", 1, "A", "0.010000"), ("LV1", 2, "B", "0.020000")])
    pa.match_results = [[[[0.01, 0.0001, 0.01, 0.01], good, table]]]
    pa.best_match_frequency()
    with open(os.path.join(pa.run_dir, "run_record.json"), encoding="utf-8") as f:
        rec = json.load(f)
    steps = [s["step"] for s in rec["steps"]]
    assert steps == ["phase_matching_initialization", "best_match_frequency"], steps
    assert rec["steps"][0]["settings"]["str_path"] == ["/x/A.cif", "/x/B.cif"]
    # counts from metadata fields, and from the axis of older files
    new = hs.signals.Signal1D(np.zeros((6, 10)))
    new.metadata.set_item("Signal.num_sub", 2)
    new.metadata.set_item("Signal.num_comp", 3)
    old = hs.signals.Signal1D(np.zeros((6, 10)))
    old.axes_manager[0].name, old.axes_manager[0].units = "2", "3"
    assert read_profile_counts(new) == (2, 3) and read_profile_counts(old) == (2, 3)


CHECKS = [check_run_folders, check_record_contents, check_nmf_seed, check_outputs_in_run_folder,
          check_phase_record_and_fields]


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
