"""Checks for the calibration batch: one q-grid for files with different reciprocal steps,
and scan steps read, compared and recorded.

Run with:  python tests/test_calibration.py
Each check builds small synthetic files in a temporary folder.
"""
import os
import sys
import shutil
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import hyperspy.api as hs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import test_clear_faults as base  # helpers of the first batch
from sendepsic.radial_profile import radial_profile_analysis

N = 60
DTS = base.DTS


def peak_scan(folder, datetime, q_step, scan_step=1.0, scan_units="nm", center=0.30, shape=(8, 8)):
    """A scan whose every pixel holds the same Gaussian ring at q = center (1/Å)."""
    os.makedirs(folder, exist_ok=True)
    q = np.arange(N) * q_step
    profile = np.exp(-0.5 * ((q - center) / 0.02) ** 2).astype(np.float32)
    data = np.tile(profile, shape + (1,))
    for name in ("var", "mean"):
        sig = hs.signals.Signal1D(data.copy())
        sig.axes_manager[-1].scale = q_step
        for ax in sig.axes_manager.navigation_axes:
            ax.scale, ax.units = scan_step, scan_units
        sig.save(os.path.join(folder, "%s_azimuthal_%s.hspy" % (datetime, name)), overwrite=True)
    plt.imsave(os.path.join(folder, "%s_azimuthal_data_centre.png" % datetime), np.zeros((4, 4)))
    return profile


def load(root, subs, **kw):
    kw.setdefault("verbose", False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = radial_profile_analysis(root, subs, N, 10, None, [], [], **kw)
    return run, [str(w.message) for w in caught]


def check_common_grid(tmp):
    root = os.path.join(tmp, "grid")
    fine = peak_scan(os.path.join(root, "a", DTS[0]), DTS[0], 0.0100)
    coarse = peak_scan(os.path.join(root, "b", DTS[1]), DTS[1], 0.0125)
    run, messages = load(root, ["a", "b"])
    resampled = [m for m in messages if "Reciprocal pixel sizes differ" in m]
    assert resampled and DTS[0] in resampled[0] and "resampled" in resampled[0], messages
    n_grid = int(np.floor((N - 0.5) * 0.0100 / 0.0125 + 0.5))
    assert np.isclose(run.pixel_size_inv_Ang, 0.0125) and run.profile_length == n_grid
    for split in (run.radial_var_split, run.radial_avg_split):
        for sub in split:
            for sig in sub:
                assert np.isclose(sig.axes_manager[-1].scale, 0.0125) and sig.data.shape[-1] == n_grid
                # the ring stays at q = 0.30 within half a bin
                assert abs(np.argmax(sig.data[0, 0]) * 0.0125 - 0.30) <= 0.0125 / 2
    # the file already on the grid keeps its values; the other keeps its integral over q
    assert np.array_equal(run.radial_var_split[1][0].data[0, 0], coarse[:n_grid])
    assert np.isclose(run.radial_var_split[0][0].data[0, 0].sum() * 0.0125, fine.sum() * 0.0100, rtol=1e-3)
    assert run.radial_var_sum_split[0].shape[-1] == n_grid
    # the NMF input builds, one row per scan pixel
    run.basic_setup([], 0.0, (n_grid - 1) * 0.0125, visual=False)
    np.random.seed(0)
    run.NMF_decompose(2, verbose=False)
    plt.close("all")
    assert run.run_SI.dataset_flat.shape == (2 * 8 * 8, run.run_SI.num_dim), run.run_SI.dataset_flat.shape
    assert "Common q-Grid" in run.summary_report()


def check_declared_and_same_step(tmp):
    root = os.path.join(tmp, "same")
    raw = peak_scan(os.path.join(root, "a", DTS[0]), DTS[0], 0.0100)
    peak_scan(os.path.join(root, "a", DTS[1]), DTS[1], 0.0100)
    # one calibration: nothing is resampled and nothing is warned
    run, messages = load(root, ["a"])
    assert not run.q_resampled and not [m for m in messages if "Reciprocal pixel sizes differ" in m]
    assert np.array_equal(run.radial_var_split[0][0].data[0, 0], raw)
    # a declared step equal to the files' step changes nothing
    run, _ = load(root, ["a"], q_step=0.0100)
    assert not run.q_resampled and np.array_equal(run.radial_var_split[0][0].data[0, 0], raw)
    # a declared coarser step resamples every file, with a printed note rather than a warning
    run, messages = load(root, ["a"], q_step=0.02)
    assert run.q_resampled and np.isclose(run.pixel_size_inv_Ang, 0.02)
    assert not [m for m in messages if "Reciprocal pixel sizes differ" in m]
    assert all(np.isclose(sig.axes_manager[-1].scale, 0.02) for sig in run.radial_avg_split[0])


def check_scan_step(tmp):
    root = os.path.join(tmp, "scanstep")
    peak_scan(os.path.join(root, "a", DTS[0]), DTS[0], 0.0100, scan_step=6.25)
    peak_scan(os.path.join(root, "a", DTS[1]), DTS[1], 0.0100, scan_step=3.125)
    run, messages = load(root, ["a"])
    differ = [m for m in messages if "Scan steps differ" in m]
    assert differ and DTS[1] in differ[0] and "3.125 nm" in differ[0], messages
    report = run.summary_report()
    assert "scan step 6.25 nm x 6.25 nm" in report and "scan step 3.125 nm x 3.125 nm" in report

    root = os.path.join(tmp, "scanstep_same")
    peak_scan(os.path.join(root, "a", DTS[0]), DTS[0], 0.0100, scan_step=6.25)
    peak_scan(os.path.join(root, "a", DTS[1]), DTS[1], 0.0100, scan_step=6.25)
    run, messages = load(root, ["a"])
    assert not [m for m in messages if "Scan steps differ" in m], messages

    # the clustering settings used for each scan are recorded
    root = os.path.join(tmp, "minsample")
    rng = np.random.default_rng(0)
    for dt in DTS[:2]:
        base.two_phase_scan(os.path.join(root, "a", dt), dt, rng)
    run = base.load(root, ["a"], 10)
    run.basic_setup([], 0.0, base.PROFILE_LENGTH * base.STEP, visual=False)
    np.random.seed(0)
    run.NMF_decompose(2, verbose=False)
    run.NMF_comparison(percentile_threshold=50, visual_individual=False)
    run.single_phase_investigation(visual=False, eps=1.5, min_sample=4, virtual_4D=False, average_over="areas",
                                   boundary_method="custom", fill_method="path")
    plt.close("all")
    assert [e["min_sample"] for e in run.cluster_settings_per_scan] == [4, 4]
    assert [e["file"][:15] for e in run.cluster_settings_per_scan] == DTS[:2]


CHECKS = [check_common_grid, check_declared_and_same_step, check_scan_step]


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
