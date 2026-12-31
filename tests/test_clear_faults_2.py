"""Checks for the second batch of fixes (shared peak windows, one pixel set per area,
one Diff parameter set, Median "inf", neighbor shares, steps by significant figures,
rebin_256, cross-correlation shift, summary functions that write only when asked).

Run with:  python tests/test_clear_faults_2.py
Each check builds small synthetic data in a temporary folder.
"""
import os
import sys
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import hyperspy.api as hs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import test_clear_faults as base  # helpers of the first batch
from sendepsic.feature_extract import feature_extract
from sendepsic.phase import phase_analysis
from sendepsic import phase as phase_module
from sendepsic.utils import rebin_scan_to_256

PROFILE_LENGTH = base.PROFILE_LENGTH
STEP = base.STEP
DTS = base.DTS
q = np.arange(PROFILE_LENGTH)


def gauss(center, width=1.5):
    return np.exp(-0.5 * ((q - center) / width) ** 2)


def write_scan(folder, datetime, data, step=STEP):
    os.makedirs(folder, exist_ok=True)
    for name in ("var", "mean"):
        sig = hs.signals.Signal1D(data.astype(np.float32))
        sig.axes_manager[-1].scale = step
        sig.save(os.path.join(folder, "%s_azimuthal_%s.hspy" % (datetime, name)), overwrite=True)
    plt.imsave(os.path.join(folder, "%s_azimuthal_data_centre.png" % datetime), np.zeros((4, 4)))


def check_rebin_256(tmp):
    # the helper: 512 -> 256, 256 stays 256, applying it twice changes nothing
    sig = hs.signals.Signal1D(np.ones((512, 512, 3), dtype=np.float32))
    once = rebin_scan_to_256(sig)
    assert once.data.shape == (256, 256, 3) and np.all(once.data == 4)
    assert rebin_scan_to_256(once).data.shape == (256, 256, 3)
    try:
        rebin_scan_to_256(hs.signals.Signal1D(np.ones((300, 300, 3))))
    except ValueError:
        pass
    else:
        raise AssertionError("a 300-pixel scan was rebinned")

    # loading: the EDX map is cropped to the scan before both are rebinned, so they match
    folder = os.path.join(tmp, "rebin", "a", DTS[0])
    rng = np.random.default_rng(3)
    write_scan(folder, DTS[0], rng.random((512, 512, PROFILE_LENGTH)))
    os.makedirs(os.path.join(tmp, "rebin", "a", "EDX"), exist_ok=True)
    edx_raw = rng.integers(0, 50, size=(20, 520, 512)).astype(np.uint16)   # energy first, 8 extra rows
    hs.signals.Signal1D(edx_raw).save(os.path.join(tmp, "rebin", "a", "EDX", "%s.rpl" % DTS[0]), overwrite=True)
    run = base.load(os.path.join(tmp, "rebin"), ["a"], 10, simult_edx=True, roll_axis=True, rebin_256=True)
    scan, edx = run.radial_var_split[0][0], run.edx_split[0][0]
    assert scan.data.shape[:2] == (256, 256) and edx.data.shape[:2] == (256, 256), (scan.data.shape, edx.data.shape)
    cropped = np.rollaxis(edx_raw, 0, 3)[:512, :512].astype(float)
    block = cropped[0:2, 0:2].sum(axis=(0, 1))
    assert np.allclose(edx.data[0, 0], block)

    # the NMF input is not rebinned a second time
    fe = feature_extract(["x"], dat_dim=3, dat_unit="1/Å", cr_range=[0, PROFILE_LENGTH, 1], dat_scale=1,
                         rescale=False, rebin_256=True, data_storage=[scan], verbose=False)
    assert fe.data_storage[0].shape[:2] == (256, 256)


def check_xcorrel_shift(tmp):
    folder = os.path.join(tmp, "xcor", "a")
    # scan 1: every pixel equals the reference; scan 2: every pixel 3 bins higher in q
    write_scan(os.path.join(folder, DTS[0]), DTS[0], np.tile(gauss(30), (4, 4, 1)))
    write_scan(os.path.join(folder, DTS[1]), DTS[1], np.tile(gauss(33), (4, 4, 1)))
    run = base.load(os.path.join(tmp, "xcor"), ["a"], 10)
    run.basic_setup([], 0.0, PROFILE_LENGTH * STEP, visual=False)
    run.int_sf = {"ref": gauss(30)[run.range_ind[0]:run.range_ind[1]]}
    run.Xcorrel(str_name="ref", profile_type="mean")
    plt.close("all")
    same, shifted = run.xcor_sh_split[0]
    assert np.allclose(same, 0.0), same[0, 0]
    assert np.allclose(shifted, 3 * STEP), shifted[0, 0]


def check_shared_windows(tmp):
    root = os.path.join(tmp, "windows")
    # subfolder a has peaks at bins 20 and 40; subfolder b at 20 and 48
    write_scan(os.path.join(root, "a", DTS[0]), DTS[0], np.tile(gauss(20) + gauss(40), (4, 4, 1)))
    write_scan(os.path.join(root, "b", DTS[1]), DTS[1], np.tile(gauss(20) + gauss(48), (4, 4, 1)))
    run = base.load(root, ["a", "b"], 10)
    run.basic_setup([], 0.0, PROFILE_LENGTH * STEP, visual=False)
    run.scattering_range_of_interest(fill_width=0.005, profile_type="variance", prominence=0.01)
    plt.close("all")
    found = np.round(np.asarray(run.peak_all) / STEP).astype(int).tolist()
    assert found == [20, 40, 48], found
    assert "found on all subfolders together" in run.summary_report()


def scan_with_holes(folder, datetime, rng):
    """Phase A on the left with a few phase-B pixels inside it (holes in A's mask); phase B on the right."""
    data = np.zeros((24, 24, PROFILE_LENGTH), dtype=np.float32)
    data[:, :12] = gauss(20)
    data[:, 12:] = gauss(35)
    for y, x in [(5, 5), (12, 6), (18, 4)]:
        data[y, x] = gauss(35)
    data += 0.02 * rng.random(data.shape).astype(np.float32)
    write_scan(folder, datetime, data)
    # 4D data: every scan pixel's pattern holds its own index, so a sum tells which pixels went in
    index = np.arange(24 * 24, dtype=np.float32).reshape(24, 24)
    cube = np.repeat(np.repeat(index[:, :, None, None], 6, axis=2), 6, axis=3)
    hs.signals.Signal2D(cube).save(os.path.join(folder, "%s_corrected_scaled.hspy" % datetime), overwrite=True)
    return index


def check_outline_patterns(tmp):
    root = os.path.join(tmp, "patterns")
    rng = np.random.default_rng(0)
    index = None
    for dt in DTS[:2]:
        index = scan_with_holes(os.path.join(root, "a", dt), dt, rng)
    run = base.load(root, ["a"], 10)
    run.basic_setup([], 0.0, PROFILE_LENGTH * STEP, visual=False)
    np.random.seed(0)
    run.NMF_decompose(2, verbose=False)
    run.NMF_comparison(percentile_threshold=50, visual_individual=False)
    plt.close("all")
    run.single_phase_investigation(visual=False, eps=1.5, min_sample=4, virtual_4D=True, average_over="areas",
                                   dp_shape=[6, 6], crop_ind=[0, 6, 0, 6],
                                   boundary_method="custom", fill_method="path")
    plt.close("all")
    larger = 0
    for key in run.dp_storage:
        expected = []
        for per_file in run.pos_lv_pixel_split[0]:
            for points in per_file.get(key, []):
                if len(points):
                    expected.append(points)
        assert len(run.dp_storage[key]) == len(expected), key
        for pattern, points, n_pix, n_mask in zip(run.dp_storage[key], expected,
                                                  run.dp_num_pixel[key], run.dp_mask_pixel[key]):
            # each pattern is the sum over exactly the area's outline pixels
            assert np.allclose(pattern, index[points[:, 0], points[:, 1]].sum())
            assert n_pix == len(points)
            larger += n_pix > n_mask
        assert sum(run.dp_num_pixel[key]) == run.num_pixel[key]
    assert larger > 0, "no area had holes in the test setup"
    assert "Not in Mask" in run.summary_report()


def match_rows(sub, scores):
    rows, good = [], []
    for lv, ranked in scores.items():
        for rank, (s, score) in enumerate(ranked, start=1):
            text = "inf" if score == float("inf") else "%.6f" % score
            rows.append({"Sub Index": sub, "LV": lv, "Rank (reciprocal distance)": rank,
                         "Structure": s, "SAD Score": text})
            good.append([sub, lv, s, text])
    return good, pd.DataFrame(rows)


def phase_object(results_by_sample, num_comp=1):
    pa = phase_analysis()
    pa.phase_matching_initialization(["/x/X.cif", "/x/Y.cif"], [], profile=np.zeros((num_comp * len(results_by_sample), 10)),
                                     num_comp=num_comp, num_sub=len(results_by_sample))
    pa.match_results = results_by_sample
    return pa


def run_entry(params, sub, scores):
    good, table = match_rows(sub, scores)
    return [params, good, table]


def check_diff_one_set(tmp):
    set_a, set_b = [0.0095, 0.0001, 0.01, 0.01], [0.00953, 0.0001, 0.01, 0.01]
    # sample 1 separates the structures well with set A; sample 2 slightly better with set B,
    # where it ranks Y first. One set for both samples is A, so sample 2's Diff winner is X.
    sample1 = [run_entry(set_a, "SI1", {"LV1": [("X", 0.01), ("Y", 0.11)]}),
               run_entry(set_b, "SI1", {"LV1": [("X", 0.01), ("Y", 0.02)]})]
    sample2 = [run_entry(set_a, "SI2", {"LV1": [("X", 0.01), ("Y", 0.03)]}),
               run_entry(set_b, "SI2", {"LV1": [("Y", 0.01), ("X", 0.04)]})]
    pa = phase_object([sample1, sample2])
    pa.best_match_frequency()
    pa.best_match_median()
    pa.best_match_diff()
    assert pa.diff_best_index == 0
    report = pa.summary_report()
    assert "| SI2 | LV1 | X |" in report, report
    assert "All samples together" in report


def check_median_inf(tmp):
    # X has no simulated peaks in two of three runs; Y scores 0.01 in all three
    runs = [run_entry([s, 0.0001, 0.01, 0.01], "SI1", scores) for s, scores in (
        (0.0095, {"LV1": [("X", 0.001), ("Y", 0.01)]}),
        (0.00953, {"LV1": [("Y", 0.01), ("X", float("inf"))]}),
        (0.0096, {"LV1": [("Y", 0.01), ("X", float("inf"))]}))]
    pa = phase_object([runs])
    pa.best_match_median()
    assert pa.median_winners["SI1"]["LV1"] == "Y", pa.median_winners
    assert np.isinf(pa.median_scores["SI1"]["LV1"]["X"])


def neighbor_object(rows):
    pa = phase_analysis()
    pa.phase_matching_initialization(["/x/X.cif"], [], profile=np.zeros((2, 10)), num_comp=2)
    pa.df_summary = pd.DataFrame(rows)
    return pa


def check_neighbor_shares(tmp):
    # four areas on a line: LV1 at x = 0, 1 and LV2 at x = 2, 10; one neighbor counted per area
    rows = [{"Sub Index": 1, "Data Index": 1, "LV": lv, "Centroid Y": 0.0, "Centroid X": float(x), "Area": 5}
            for lv, x in ((1, 0), (1, 1), (2, 2), (2, 10))]
    pa = neighbor_object(rows)
    pa.closest_neighbor_analysis(prox_neighbors=1)
    e = pa.global_enrichment_df
    assert np.isclose(e.loc[1, 1], 3.0) and np.isclose(e.loc[1, 2], 0.0), e
    assert np.isclose(e.loc[2, 1], 0.75) and np.isclose(e.loc[2, 2], 1.5), e
    try:
        pa.closest_neighbor_analysis(prox_neighbors=6, max_neighbors=5)
    except ValueError:
        pass
    else:
        raise AssertionError("prox_neighbors above max_neighbors was accepted")

    # random placement with 30 areas of LV1 and 3 of LV2: raw shares about 90% LV1, normalized about 1
    rng = np.random.default_rng(0)
    rows = []
    for scan in range(200):
        for lv, n in ((1, 30), (2, 3)):
            for _ in range(n):
                y, x = rng.random(2) * 100
                rows.append({"Sub Index": 1, "Data Index": scan + 1, "LV": lv, "Centroid Y": y, "Centroid X": x, "Area": 5})
    pa = neighbor_object(rows)
    pa.closest_neighbor_analysis(prox_neighbors=3)
    assert pa.global_prox_df.loc[2, 1] > 85.0, pa.global_prox_df
    assert abs(pa.global_enrichment_df.loc[2, 1] - 1.0) < 0.1, pa.global_enrichment_df
    assert "observed / random" in pa.summary_report().lower()


def check_steps_and_crop(tmp):
    assert phase_module.steps_by_significant_figures(0.009525649, [2, 3]) == [0.0095, 0.00953]
    assert phase_module.steps_by_significant_figures(0.0095, [2, 3]) == [0.0095]
    pa = phase_analysis()
    pa.phase_matching_initialization(["/x/X.cif"], [], profile=np.zeros((1, 360)), num_comp=1,
                                     crop_q=[0.133, 0.6], profile_step=0.009525649)
    assert pa.crop == [14, 63], pa.crop
    for kwargs in (dict(crop=[14, 63], crop_q=[0.133, 0.6], profile_step=0.0095), dict(crop_q=[0.133, 0.6])):
        try:
            phase_analysis().phase_matching_initialization(["/x/X.cif"], [], profile=np.zeros((1, 360)), num_comp=1, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("crop settings %s were accepted" % kwargs)
    try:
        pa.MMAD_matching([0.0095], 1e-8, 3, [0.0001], [0.01], [0.005], profile_step_sig_figs=[2])
    except ValueError:
        pass
    else:
        raise AssertionError("both step settings were accepted")


def check_summary_save_writes(tmp):
    root = os.path.join(tmp, "summary")
    rng = np.random.default_rng(1)
    for dt in DTS[:2]:
        base.two_phase_scan(os.path.join(root, "a", dt), dt, rng)
    run = base.load(root, ["a"], 10)
    run.basic_setup([], 0.0, PROFILE_LENGTH * STEP, visual=False)
    np.random.seed(0)
    run.NMF_decompose(2, verbose=False)
    run.NMF_comparison(percentile_threshold=50, visual_individual=False)
    plt.close("all")

    def listing():
        return sorted(os.path.join(d, f) for d, _, files in os.walk(root) for f in files)

    before = listing()
    out = os.path.join(tmp, "summary_out")
    os.makedirs(out)
    cwd = os.getcwd()
    os.chdir(out)
    try:
        run.NMF_summary_save(save=False, also_dp=False)
        plt.close("all")
        assert listing() == before and os.listdir(out) == [], "save=False wrote files"
        run.NMF_summary_save(save=True, also_dp=False)
        plt.close("all")
    finally:
        os.chdir(cwd)
    assert listing() == before, "files were written into the data folders"
    # since the run-record batch, outputs go into the run's own folder (before it: the working folder)
    target = getattr(run, "run_dir", out)
    assert any(name.endswith("_summary.png") for name in os.listdir(target))


CHECKS = [check_rebin_256, check_xcorrel_shift, check_shared_windows, check_outline_patterns,
          check_diff_one_set, check_median_inf, check_neighbor_shares, check_steps_and_crop,
          check_summary_save_writes]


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
