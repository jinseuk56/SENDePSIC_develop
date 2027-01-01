"""Checks for the twentieth batch: averages over every mask pixel, with areas made only where they are needed (No. 45).

Run with:  python tests/test_mask_average.py
The averages of single_phase_investigation against sums made here from the files; the same step with the old rule; what
is left when no areas are made; the patterns; the report, the run record and the saved profiles' information; and the
grain-size films of the scorecard. Each check builds small synthetic data in a temporary folder.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import test_clear_faults as base
import test_clear_faults_2 as batch2
from sendepsic import guarantees, synthetic
from sendepsic.phase import phase_analysis, read_profile_info

AREA_KW = dict(visual=False, eps=1.5, min_sample=4, boundary_method="custom", fill_method="path")
PATTERN_KW = dict(AREA_KW, virtual_4D=True, dp_shape=[6, 6], crop_ind=[0, 6, 0, 6])


def quiet(fn, *args, **kwargs):
    import matplotlib.pyplot as plt
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(*args, **kwargs)
    plt.close("all")
    return out


def raises(fn, *args, **kwargs):
    try:
        quiet(fn, *args, **kwargs)
    except ValueError as err:
        return str(err)
    raise AssertionError("no error")


def two_samples(tmp, name):
    """Two samples with two and one scans, with 4D files, fitted and masked."""
    root, rng = os.path.join(tmp, name), np.random.default_rng(0)
    for sub, dts in (("a", base.DTS[:2]), ("b", base.DTS[2:3])):
        for dt in dts:
            batch2.scan_with_holes(os.path.join(root, sub, dt), dt, rng)
    run = quiet(base.load, root, ["a", "b"], 10)
    quiet(run.basic_setup, [], 0.0, base.PROFILE_LENGTH * base.STEP, visual=False)
    quiet(run.NMF_decompose, 2, verbose=False, seed=0)
    quiet(run.NMF_comparison, percentile_threshold=50, visual_individual=False)
    return run


def direct(run, split, pixels):
    """{key: (sum of the profiles, number of pixels)} over pixels(i, j, lv), a list of point arrays."""
    out = {}
    for i in range(len(run.subfolders)):
        for lv in range(run.num_comp):
            total, n = np.zeros(run.profile_length), 0
            for j in range(len(split[i])):
                for p in pixels(i, j, lv):
                    if len(p):
                        total += split[i][j].data[p[:, 0], p[:, 1]].sum(axis=0)
                        n += len(p)
            out["sub_index_%d_LV%d" % (i + 1, lv + 1)] = (total, n)
    return out


def mask_points(run):
    return lambda i, j, lv: [np.argwhere(np.asarray(run.thresh_coeff_split[lv][i][j]) > 0)]


def check_mask_average(tmp):
    """The default averages every mask pixel once: the sums of the files, the profiles NMF_comparison draws, and no
    clustering. The area lists stay empty but keep their form, so the notebooks' next cells run."""
    run = two_samples(tmp, "mask")
    quiet(run.single_phase_investigation, virtual_4D=False, visual=False)
    assert run.average_over == "mask" and run.areas_made is False
    for split, means in ((run.radial_var_split, run.mean_rvp), (run.radial_avg_split, run.mean_rmp)):
        for key, (total, n) in direct(run, split, mask_points(run)).items():
            assert np.allclose(means[key], total) and run.num_pixel[key] == run.component_num_pixel[key] == n, key
    for i in range(2):
        for lv in range(2):
            key = "sub_index_%d_LV%d" % (i + 1, lv + 1)
            if run.num_pixel[key]:
                assert np.allclose(run.mean_rvp[key] / run.num_pixel[key], run.lv_line_sub[lv][i]), key
    assert sum(run.num_areas.values()) == 0 and not run.cluster_settings_per_scan and not run.too_large_areas
    assert [len(s) for s in run.clustered_lv_split] == [2, 1] and not any(np.any(m) for s in run.clustered_lv_split for j in s for m in j)
    assert all(v == [] for s in run.pos_lv_pixel_split for j in s for v in j.values())
    assert all(len(v) == 0 for v in run.dp_storage.values()) and not os.path.exists(run.run_path("area_patterns.h5"))
    path = os.path.join(tmp, "areas.pkl")
    with open(path, "wb") as f:
        pickle.dump({"pos_lv_pixel_split": run.pos_lv_pixel_split, "centroid_lv_split": run.centroid_lv_split}, f)
    pa = quiet(phase_analysis, output_dir=os.path.join(tmp, "neighbors"))
    quiet(pa.neighbor_phase_initialization, pkl_adr=path)
    assert len(pa.df_summary) == 0


def check_area_average(tmp):
    """average_over="areas" sums the pixels inside the outlines, as before; the masks' and areas' pixel counts agree with
    the lists; a dense mask that DBSCAN joins into one too-large area is left out of it, but not of the mask average."""
    run = two_samples(tmp, "areas")
    quiet(run.single_phase_investigation, virtual_4D=False, average_over="areas", **AREA_KW)
    inside = lambda i, j, lv: run.pos_lv_pixel_split[i][j]["sub_index_%d_LV%d" % (i + 1, lv + 1)]
    for key, (total, n) in direct(run, run.radial_var_split, inside).items():
        assert np.allclose(run.mean_rvp[key], total) and run.num_pixel[key] == run.area_num_pixel[key] == n, key
    for key, (_, n) in direct(run, run.radial_var_split, mask_points(run)).items():
        assert run.component_num_pixel[key] == n and run.mask_num_pixel[key] <= run.area_in_mask[key] <= n, key
        assert run.area_in_mask[key] + run.area_not_in_mask[key] <= run.area_num_pixel[key], key
    assert sum(run.area_num_pixel.values()) > sum(run.area_in_mask.values()) > 0        # the outlines fill holes
    # a frame of mask pixels with a separate block inside: the frame's filled outline holds the block again
    keep, shape = run.thresh_coeff_split[0][1][0], np.shape(run.thresh_coeff_split[0][1][0])
    frame = np.zeros(shape)
    frame[1:13, 1:13] = 1
    frame[3:11, 3:11] = 0
    frame[5:8, 5:8] = 1
    run.thresh_coeff_split[0][1][0] = frame
    quiet(run.single_phase_investigation, virtual_4D=False, areas=True, **AREA_KW)
    key = "sub_index_2_LV1"
    assert run.num_areas[key] == 2 and run.area_num_pixel[key] == 144 + 9 and run.component_num_pixel[key] == 80 + 9
    assert (run.area_in_mask[key], run.area_not_in_mask[key]) == (89, 55) and run.num_pixel[key] == 89
    row = [r for r in quiet(run.summary_report).splitlines() if r.startswith("| b | LV1 | 89 |")]
    assert row and row[0].split("|")[4:8] == [" 2 ", " 153 ", " 0% ", " 38% "], row
    run.thresh_coeff_split[0][1][0] = keep
    quiet(run.single_phase_investigation, virtual_4D=False, average_over="areas", **AREA_KW)
    old = dict(run.num_pixel)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run.single_phase_investigation(virtual_4D=False, average_over="areas", cut_too_large=0.01, **AREA_KW)
    assert run.too_large_areas and sum(run.num_pixel.values()) < sum(old.values())
    quiet(run.single_phase_investigation, virtual_4D=False, areas=True, cut_too_large=0.01, **AREA_KW)
    assert run.too_large_areas and run.num_pixel == run.component_num_pixel


def check_patterns(tmp):
    """One pattern per area is the same whichever pixels the profiles are averaged over; the profiles are the masks'."""
    run = two_samples(tmp, "patterns")
    quiet(run.single_phase_investigation, average_over="areas", **PATTERN_KW)
    first, counts = {k: np.asarray(v) for k, v in run.dp_storage.items()}, {k: list(v) for k, v in run.dp_num_pixel.items()}
    quiet(run.single_phase_investigation, **PATTERN_KW)
    assert run.average_over == "mask" and run.areas_made and sum(len(v) for v in first.values()) >= 3
    # a finished run that is loaded and averaged again without patterns keeps its pattern file
    state, kept = os.path.join(tmp, "finished.pkl"), run.run_path("area_patterns.h5")
    quiet(run.save_state, state)
    with open(state, "rb") as f:
        again = pickle.load(f)
    again.radial_var_split, again.radial_avg_split = run.radial_var_split, run.radial_avg_split      # not in the state file
    quiet(again.single_phase_investigation, virtual_4D=False, visual=False)
    assert os.path.exists(kept) and all(len(v) == 0 for v in again.dp_storage.values())
    assert all(np.array_equal(np.asarray(run.dp_storage[k]), first[k]) for k in first) and run.dp_num_pixel == counts
    for key, (total, n) in direct(run, run.radial_var_split, mask_points(run)).items():
        assert np.allclose(run.mean_rvp[key], total) and run.num_pixel[key] == n, key


def check_spectra(tmp):
    """EDX spectra and moments are averaged over the same pixels as the profiles."""
    run = two_samples(tmp, "spectra")
    rng = np.random.default_rng(1)
    shape = run.radial_var_split[0][0].data.shape[:2]
    run.edx_split = [[SimpleNamespace(data=rng.random(shape + (5,))) for _ in s] for s in run.radial_var_split]
    run.zernike_split = [[SimpleNamespace(data=rng.random(shape + (4,))) for _ in s] for s in run.radial_var_split]
    run.simult_edx, run.edx_range_flag, run.edx_dim, run.zernike, run.zernike_length = True, True, 5, True, 4
    quiet(run.single_phase_investigation, virtual_4D=False, visual=False)
    for split, means in ((run.edx_split, run.mean_edx), (run.zernike_split, run.mean_zernike)):
        for i in range(2):
            for lv in range(2):
                want = sum(split[i][j].data[np.asarray(run.thresh_coeff_split[lv][i][j]) > 0].sum(axis=0) for j in range(len(split[i])))
                assert np.allclose(means["sub_index_%d_LV%d" % (i + 1, lv + 1)], want)


def check_settings_and_reports(tmp):
    """Settings that contradict each other are refused; the run record, the reports, the state file and the profile
    file's information say which pixels were averaged; a state saved before these fields still gives a report."""
    run = two_samples(tmp, "reports")
    assert "average_over" in raises(run.single_phase_investigation, average_over="pixels", virtual_4D=False)
    assert "virtual_4D" in raises(run.single_phase_investigation, areas=False, virtual_4D=True)
    assert "areas" in raises(run.single_phase_investigation, areas=False, virtual_4D=False, average_over="areas")
    quiet(run.single_phase_investigation, virtual_4D=False, visual=False)
    with open(run.run_path("run_record.json"), encoding="utf-8") as f:
        step = [s for s in json.load(f)["steps"] if s["step"] == "single_phase_investigation"][-1]
    assert step["settings"]["average_over"] == step["resolved"]["average_over"] == "mask" and step["resolved"]["areas_made"] is False
    assert step["resolved"]["pixels_averaged"] == step["resolved"]["mask_pixels"] == run.num_pixel
    text = quiet(run.summary_report)
    assert "every pixel of each component's mask" in text and "Left Out" not in text and "Spatial Clustering" not in text
    quiet(run.single_phase_investigation, virtual_4D=False, areas=True, **AREA_KW)
    text = quiet(run.summary_report)
    assert "used only for the patterns" in text and "Left Out" in text and "Spatial Clustering" in text
    quiet(run.single_phase_investigation, virtual_4D=False, average_over="areas", **AREA_KW)
    assert "depend on what the clustering keeps" in quiet(run.summary_report)
    for name in ("average_over", "areas_made", "component_num_pixel", "area_num_pixel", "area_in_mask", "area_not_in_mask"):
        delattr(run, name)                          # a state saved before the twentieth batch
    assert "inside the areas' outlines" in quiet(run.summary_report)

    import hyperspy.api as hs
    s = hs.signals.Signal1D(np.random.default_rng(0).random((2, 60)))
    for k, v in (("num_sub", 1), ("num_comp", 2), ("subfolders", "a"), ("fit_id", "f1")):
        s.metadata.set_item("Signal." + k, v)
    assert read_profile_info(s)["averaged_over"] is None
    s.metadata.set_item("Signal.averaged_over", "mask")
    assert read_profile_info(s)["averaged_over"] == "mask"
    cif = os.path.join(tmp, "A.cif")
    synthetic.write_cubic_cif(cif, 4.0)
    pa = quiet(phase_analysis, output_dir=os.path.join(tmp, "phase"))
    quiet(pa.phase_matching_initialization, str_path=[cif], target_structures=["A"], profile=s.data, num_comp=2, num_sub=1,
          crop=[10, 50], profile_step=0.01, averaged_over="mask")
    assert "Profiles Averaged over**: every pixel of each component's mask" in quiet(pa.summary_report)


def check_grain_size(tmp):
    """The mask average gives the planted profile and label for every grain size; the area average does not."""
    t = quiet(guarantees.grain_size_profiles, os.path.join(tmp, "grains"))
    m, a = (t[t["average_over"] == k].set_index("film") for k in ("mask", "areas"))
    limit = guarantees.TOLERANCES["grain_size"]
    assert (m["error"] <= limit).all() and (m["label"] == "A").all(), t.to_string()
    assert a.loc["small grains", "error"] > 2 * m.loc["small grains", "error"], t.to_string()
    assert a.loc["small grains", "left_out"] > 0.5 > a.loc["large grains", "left_out"], t.to_string()
    assert not a.loc["rare small grains", "error"] <= limit and a.loc["rare small grains", "label"] != "A", t.to_string()


CHECKS = [check_mask_average, check_area_average, check_patterns, check_spectra, check_settings_and_reports, check_grain_size]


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
                import traceback
                print("FAIL", check.__name__, type(err).__name__, err, traceback.format_exc().splitlines()[-3:])
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)
    print("%d of %d checks passed" % (len(CHECKS) - failures, len(CHECKS)))
    sys.exit(1 if failures else 0)
