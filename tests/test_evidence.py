"""Checks for the seventh batch: a fully seeded NMF fit, the per-scan table, the component sweep,
the full score table, the look-alike report, the EDX energy check and the synthesis label column.

Run with:  python tests/test_evidence.py
Each check builds small synthetic data in a temporary folder.
"""
import os
import sys
import shutil
import tempfile
import warnings
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import hyperspy.api as hs
from sklearn.decomposition import NMF

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import test_clear_faults as base
from sendepsic.radial_profile import radial_profile_analysis
from sendepsic.phase import phase_analysis
from sendepsic.synthesis import comprehensive_scientific_synthesis


def run_two_samples(tmp, name):
    root = os.path.join(tmp, name)
    rng = np.random.default_rng(0)
    for sub, dts in (("a", base.DTS[:2]), ("b", base.DTS[2:4])):
        for dt in dts:
            base.two_phase_scan(os.path.join(root, sub, dt), dt, rng)
    run = radial_profile_analysis(root, ["a", "b"], base.PROFILE_LENGTH, 10, None, [], [], verbose=False,
                                  output_dir=os.path.join(tmp, "runs"))
    run.basic_setup([], 0.0, base.PROFILE_LENGTH * base.STEP, visual=False)
    return run


def check_nmf_fully_seeded(tmp):
    run = run_two_samples(tmp, "seeded")
    run.NMF_decompose(3, verbose=False, seed=11)
    first = run.run_SI.DR_coeffs.copy()
    run.NMF_decompose(3, verbose=False, seed=11)
    assert np.array_equal(first, run.run_SI.DR_coeffs), "the same seed gave a different fit"
    # seed 0 equals the old code after np.random.seed(0): input order and randomized-SVD start from one stream
    run.NMF_decompose(3, verbose=False, seed=0)
    np.random.seed(0)
    ri = np.random.choice(run.run_SI.total_num, run.run_SI.total_num, replace=False)
    w = NMF(n_components=3, init="nndsvda", solver="mu", max_iter=2000, tol=1e-4).fit_transform(
        run.run_SI.dataset_flat[ri].astype(np.float32))
    old = np.zeros_like(w)
    old[ri] = w
    assert np.array_equal(old, run.run_SI.DR_coeffs), np.abs(old - run.run_SI.DR_coeffs).max()


def check_per_scan_table(tmp):
    run = run_two_samples(tmp, "table")
    run.NMF_decompose(2, verbose=False, seed=1)
    run.NMF_comparison(percentile_threshold=80, visual_individual=False)
    plt.close("all")
    table, summary = run.per_scan_table(n_boot=500)
    assert len(table) == 2 * 4 and len(summary) == 2 * 2
    for _, r in table.iterrows():
        assert np.isclose(r["fraction"], r["mask_pixels"] / r["scan_pixels"])
    for _, r in summary.iterrows():
        g = table[(table["sample"] == r["sample"]) & (table["component"] == r["component"])]
        assert np.isclose(r["mean_fraction"], g["fraction"].mean())
        assert r["ci95_low"] <= r["mean_fraction"] <= r["ci95_high"]
    # pooled percentile mask: over all files each component averages 20% by construction
    assert np.allclose(table.groupby("component")["fraction"].mean(), 0.2, atol=0.01)
    for name in ("per_scan_table.csv", "per_sample_summary.csv"):
        assert os.path.exists(run.run_path(name))
    report = run.summary_report()
    assert "by construction" in report and "Scan-to-Scan Spread" in report


def check_component_sweep(tmp):
    run = run_two_samples(tmp, "sweep")
    run.NMF_decompose(2, verbose=False, seed=5)
    before = run.run_SI.DR_coeffs.copy()
    sweep, plateau = run.component_sweep(num_comp_list=(2, 3, 4), seeds=(0, 1), plateau_thresholds=(0.01, 0.5))
    assert len(sweep) == 6 and list(plateau.columns) == ["threshold", "seed 0", "seed 1"]
    assert np.array_equal(before, run.run_SI.DR_coeffs) and run.num_comp == 2 and run.nmf_seed == 5
    # a loose threshold stops at least as early as a strict one
    assert all(plateau.iloc[1][c] <= plateau.iloc[0][c] for c in ("seed 0", "seed 1"))
    for name in ("component_sweep.csv", "component_plateau.csv", "component_sweep.png"):
        assert os.path.exists(run.run_path(name))
    plt.close("all")


def cubic_cif(tmp, name, a):
    path = os.path.join(tmp, name + ".cif")
    with open(path, "w") as f:
        f.write("\n".join(["data_%s" % name, "_symmetry_space_group_name_H-M   'P m -3 m'", "_symmetry_Int_Tables_number   221",
                           "_cell_length_a   %.3f" % a, "_cell_length_b   %.3f" % a, "_cell_length_c   %.3f" % a,
                           "_cell_angle_alpha   90", "_cell_angle_beta   90", "_cell_angle_gamma   90",
                           "loop_", "_symmetry_equiv_pos_as_xyz", "  'x, y, z'", "loop_", "_atom_site_label",
                           "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
                           "_atom_site_occupancy", "  Pb1  Pb  0.0  0.0  0.0  1"]) + "\n")
    return path


def check_scores_and_lookalike(tmp):
    a, b = cubic_cif(tmp, "A", 4.0), cubic_cif(tmp, "B", 5.0)
    step = 0.005
    q = np.arange(130) * step
    # a component whose profile shows the reflections of A (a = 4.0 Å): |g| = sqrt(h2+k2+l2)/a
    profile = sum(np.exp(-0.5 * ((q - np.sqrt(n) / 4.0) / 0.004) ** 2) for n in (1, 2, 3, 4, 5, 6))
    pa = phase_analysis(output_dir=os.path.join(tmp, "runs"))
    pa.phase_matching_initialization([a, b], ["A", "B"], profile=profile[None, :], num_comp=1, crop_q=[0.15, 0.60],
                                     profile_step=step)
    pa.MMAD_matching(profile_step_list=None, profile_step_sig_figs=[3], profile_prominence=1e-4, max_num_peaks=3,
                     xrd_step_list=[0.0005], xrd_broadening_list=[0.004], xrd_prominence_list=[0.005], num_good_match=2)
    assert os.path.exists(pa.run_path("mmad_scores.csv")) and len(pa.score_table) == 2
    assert {"Parameter Set", "Broadening", "Structure", "SAD Score"} <= set(pa.score_table.columns)
    table = pa.lookalike_report(profile_prominence=0.05)
    only_a = table[table["only_in"] == "A"]
    only_b = table[table["only_in"] == "B"]
    assert len(only_a) and len(only_b)
    assert only_a["SI1 LV1"].all() and not only_b["SI1 LV1"].any(), table
    summary = pa.lookalike_summary({"SI1 LV1": "A"})
    assert summary.iloc[0]["seen"] == summary.iloc[0]["reflections_only_in_label"] == len(only_a)
    assert os.path.exists(pa.run_path("lookalike_reflections.csv"))


def check_edx_energy(tmp):
    root = os.path.join(tmp, "edx")
    energy = -0.2 + np.arange(600) * 0.01
    rng = np.random.default_rng(4)
    for k, dt in enumerate(base.DTS[:2]):
        base.make_scan(os.path.join(root, "a", dt), dt, k + 1)
        shift = 0.0 if k == 0 else 0.06                      # the second scan's lines sit 60 eV high
        spectrum = 20 + 400 * np.exp(-0.5 * ((energy - 2.3423 - shift) / 0.05) ** 2) \
            + 300 * np.exp(-0.5 * ((energy - 3.9377 - shift) / 0.05) ** 2)
        data = rng.poisson(np.tile(spectrum / 64, (8, 8, 1))).astype(np.uint16)
        os.makedirs(os.path.join(root, "a", "EDX"), exist_ok=True)
        hs.signals.Signal1D(data).save(os.path.join(root, "a", "EDX", "%s.rpl" % dt), overwrite=True)
    run = radial_profile_analysis(root, ["a"], base.PROFILE_LENGTH, 10, None, [], [], verbose=False, simult_edx=True,
                                  roll_axis=False, output_dir=os.path.join(tmp, "runs"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = run.check_edx_energy()
    shifted = [str(w.message) for w in caught if "away from the run's energy axis" in str(w.message)]
    assert shifted and base.DTS[1] in shifted[0] and base.DTS[0] not in shifted[0], shifted
    assert (table["scan"] == "all scans of a").any()      # the summed spectrum of the subfolder is checked too
    first = table[table["scan"].str.startswith(base.DTS[0])].set_index("line")
    assert first.loc["Pb Ma", "found"] and abs(first.loc["Pb Ma", "shift_keV"]) < 0.01
    assert not first.loc["Br La", "found"]                    # no bromine in these spectra
    # sum_edx uses the run's axis; other values give a warning
    run.sum_edx(edx_from=0.5, edx_to=5.0, visual=False)
    assert np.isclose(run.edx_offset, 0.2) and np.isclose(run.edx_scale, 0.01)
    assert np.isclose(run.edx_range[1] - run.edx_range[0], 0.01)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run.sum_edx(edx_from=0.5, edx_to=5.0, offset=0.3, visual=False)
    assert any("energy axis" in str(w.message) for w in caught)
    plt.close("all")


def check_synthesis_label_column(tmp):
    rpa = SimpleNamespace(subfolders=["a"], loaded_data_path=[["/x/20250101_000001_azimuthal_var.hspy"]],
                          radial_var_split=[[None]], num_comp=1, thresh_coeff_split=[[[np.ones((2, 2))]]])
    pa = SimpleNamespace(match_results=[[None]], frequency_winners={"SI1": {"LV1": "A"}})
    report = comprehensive_scientific_synthesis(rpa, pa, None, label_rule="today", save=False)
    assert "| Label From |" in report and "| A | Frequency rule |" in report, report


CHECKS = [check_nmf_fully_seeded, check_per_scan_table, check_component_sweep, check_scores_and_lookalike,
          check_edx_energy, check_synthesis_label_column]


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
