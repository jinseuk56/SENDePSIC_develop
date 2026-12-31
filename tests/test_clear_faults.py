"""Checks for the fixes to clear faults (loading, area outlines, matching rules).

Run with:  python tests/test_clear_faults.py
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
import pandas as pd
import hyperspy.api as hs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sendepsic.radial_profile as rp_module
from sendepsic.radial_profile import radial_profile_analysis
from sendepsic.feature_extract import feature_extract
from sendepsic.phase import phase_analysis

PROFILE_LENGTH = 60
STEP = 0.01


def make_scan(folder, datetime, value, scan_shape=(8, 8), step=STEP, mean_file=True):
    """One scan folder with variance and mean profiles filled with `value`."""
    os.makedirs(folder, exist_ok=True)
    data = np.full(scan_shape + (PROFILE_LENGTH,), float(value), dtype=np.float32)
    for name, write in (("var", True), ("mean", mean_file)):
        if not write:
            continue
        sig = hs.signals.Signal1D(data.copy())
        sig.axes_manager[-1].scale = step
        sig.save(os.path.join(folder, "%s_azimuthal_%s.hspy" % (datetime, name)), overwrite=True)
    plt.imsave(os.path.join(folder, "%s_azimuthal_data_centre.png" % datetime), np.zeros((4, 4)))


def make_set(base, sub, datetimes, edx_names=None, **kw):
    for k, dt in enumerate(datetimes):
        make_scan(os.path.join(base, sub, dt), dt, k + 1, **kw)
    if edx_names is not None:
        os.makedirs(os.path.join(base, sub, "EDX"), exist_ok=True)
        for name, value in edx_names:
            edx = hs.signals.Signal1D(np.full((8, 8, 20), value, dtype=np.uint16))
            edx.save(os.path.join(base, sub, "EDX", name), overwrite=True)


def load(base, subs, num_load, **kw):
    kw.setdefault("verbose", False)
    return radial_profile_analysis(base, subs, PROFILE_LENGTH, num_load, None, [], [], **kw)


DTS = ["20250101_000001", "20250101_000002", "20250101_000003", "20250101_000004"]


def check_selection_seed(tmp):
    base = os.path.join(tmp, "seed")
    make_set(base, "a", DTS)
    first = load(base, ["a"], 2, selection_seed=123)
    second = load(base, ["a"], 2, selection_seed=123)
    assert first.loaded_data_path == second.loaded_data_path
    assert first.selection_seed == 123
    drawn = load(base, ["a"], 2)
    repeat = load(base, ["a"], 2, selection_seed=drawn.selection_seed)
    assert drawn.loaded_data_path == repeat.loaded_data_path
    assert "Scan Selection Seed" in drawn.summary_report()
    # the selection keeps path order
    assert first.loaded_data_path[0] == sorted(first.loaded_data_path[0])


def check_keywords(tmp):
    base = os.path.join(tmp, "keys")
    make_set(base, "a", DTS)
    run = radial_profile_analysis(base, ["a"], PROFILE_LENGTH, 10, None,
                                  ["000001", "20250101_00000"], ["000003"], verbose=False)
    names = [os.path.basename(p) for p in run.loaded_data_path[0]]
    # each file once; 000003 excluded
    assert names == ["%s_azimuthal_var.hspy" % dt for dt in ("20250101_000001", "20250101_000002", "20250101_000004")], names
    # None keyword lists behave like empty lists
    run = radial_profile_analysis(base, ["a"], PROFILE_LENGTH, 10, verbose=False)
    assert len(run.loaded_data_path[0]) == 4


def check_edx_pairing(tmp):
    base = os.path.join(tmp, "edx")
    # EDX names sort in the reverse order of the scans
    edx_names = [("%s_%s.rpl" % ("zyxw"[k], dt), k + 1) for k, dt in enumerate(DTS)]
    make_set(base, "a", DTS, edx_names=edx_names)
    run = load(base, ["a"], 10, simult_edx=True, roll_axis=False)
    for scan, edx, scan_path, edx_path in zip(run.radial_var_split[0], run.edx_split[0],
                                              run.loaded_data_path[0], run.loaded_edx_path[0]):
        assert scan.data.mean() == edx.data.mean(), (scan_path, edx_path)
        assert os.path.basename(scan_path)[:15] in os.path.basename(edx_path)

    # a scan without its EDX file stops the run
    base = os.path.join(tmp, "edx_missing")
    make_set(base, "a", DTS, edx_names=edx_names[:3])
    try:
        load(base, ["a"], 10, simult_edx=True, roll_axis=False)
    except ValueError as err:
        assert "exactly one EDX file" in str(err)
    else:
        raise AssertionError("missing EDX file was not reported")

    # two EDX files for one scan stop the run
    base = os.path.join(tmp, "edx_double")
    make_set(base, "a", DTS, edx_names=edx_names + [("copy_%s.rpl" % DTS[0], 9)])
    try:
        load(base, ["a"], 10, simult_edx=True, roll_axis=False)
    except ValueError as err:
        assert "exactly one EDX file" in str(err)
    else:
        raise AssertionError("duplicate EDX file was not reported")


def check_missing_mean(tmp):
    base = os.path.join(tmp, "nomean")
    make_set(base, "a", DTS[:1], mean_file=False)
    try:
        load(base, ["a"], 10)
    except FileNotFoundError as err:
        assert "_azimuthal_mean.hspy" in str(err)
    else:
        raise AssertionError("missing mean profile was not reported")


def check_calibration(tmp):
    base = os.path.join(tmp, "calib")
    make_scan(os.path.join(base, "a", DTS[0]), DTS[0], 1, step=0.0100)
    make_scan(os.path.join(base, "a", DTS[1]), DTS[1], 2, step=0.0125)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load(base, ["a"], 10)
    messages = [str(w.message) for w in caught if "Reciprocal pixel sizes differ" in str(w.message)]
    assert messages and DTS[1] in messages[0], messages

    # same calibration: no warning
    base = os.path.join(tmp, "calib_same")
    make_set(base, "a", DTS[:2])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load(base, ["a"], 10)
    assert not [w for w in caught if "Reciprocal pixel sizes differ" in str(w.message)]

    # files with different channel counts stop the NMF input instead of scrambling it
    # (the same range in 1/Å covers fewer channels when the pixel size is larger)
    signals = []
    for step in (0.0100, 0.0125):
        sig = hs.signals.Signal1D(np.ones((4, 4, PROFILE_LENGTH)))
        sig.axes_manager[-1].scale = step
        signals.append(sig)
    fe = feature_extract(["first", "second"], dat_dim=3, dat_unit="1/Å", cr_range=[0.0, 0.2, 0.01],
                         dat_scale=1, rescale=False, data_storage=signals, verbose=False)
    try:
        fe.make_input()
    except ValueError as err:
        assert "second" in str(err)
    else:
        raise AssertionError("channel mismatch was not reported")


def check_data_key(tmp):
    base = os.path.join(tmp, "datakey")
    make_set(base, "a", DTS[:2])
    run = load(base, ["a"], 10)
    for key in ("", "20250101_00000"):
        try:
            run._select_data_by_key(key)
        except ValueError:
            pass
        else:
            raise AssertionError("data_key %r was accepted" % key)
    run._select_data_by_key(DTS[1])
    assert (run.sub_ind, run.img_ind) == (0, 1)


def two_phase_scan(folder, datetime, rng):
    """Left half one phase, right half another; a few isolated pixels of phase B on the left."""
    os.makedirs(folder, exist_ok=True)
    q = np.arange(PROFILE_LENGTH)
    peak_a = np.exp(-0.5 * ((q - 20) / 1.5) ** 2)
    peak_b = np.exp(-0.5 * ((q - 35) / 1.5) ** 2)
    data = np.zeros((24, 24, PROFILE_LENGTH), dtype=np.float32)
    data[:, :12] = peak_a
    data[:, 12:] = peak_b
    data += 0.02 * rng.random(data.shape).astype(np.float32)
    for name in ("var", "mean"):
        sig = hs.signals.Signal1D(data.copy())
        sig.axes_manager[-1].scale = STEP
        sig.save(os.path.join(folder, "%s_azimuthal_%s.hspy" % (datetime, name)), overwrite=True)
    plt.imsave(os.path.join(folder, "%s_azimuthal_data_centre.png" % datetime), np.zeros((4, 4)))


class BrokenHull:
    """Outline finder that returns an outline that cannot be filled."""
    def __init__(self, points, k, use_gpu=False):
        self.points = points

    def calculate(self):
        return self.points[:2].astype(float)


def check_failed_outlines(tmp):
    base = os.path.join(tmp, "outline")
    rng = np.random.default_rng(0)
    for dt in DTS[:2]:
        two_phase_scan(os.path.join(base, "a", dt), dt, rng)
    run = load(base, ["a"], 10)
    run.basic_setup([], 0.0, PROFILE_LENGTH * STEP, visual=False)
    np.random.seed(0)
    run.NMF_decompose(2, verbose=False)
    run.NMF_comparison(percentile_threshold=50, visual_individual=False)
    plt.close("all")

    original = rp_module.ConcaveHull
    rp_module.ConcaveHull = BrokenHull
    try:
        run.single_phase_investigation(visual=False, eps=1.5, min_sample=4, virtual_4D=False, average_over="areas",
                                       boundary_method="custom", fill_method="shapely")
    finally:
        rp_module.ConcaveHull = original
        plt.close("all")
    failed = [f for name, f in run.failed_outlines for f in f]
    assert failed, "no outline failed in the test setup"
    # every area keeps its pixels: no empty area is stored
    for per_file in run.pos_lv_pixel_split[0]:
        for areas in per_file.values():
            assert all(len(a) > 0 for a in areas)
    assert sum(run.num_pixel.values()) > 0


def match_table(sub, rows):
    """rows: (LV, rank, structure, score) -> the summary table MMAD_matching builds."""
    return pd.DataFrame([{"Sub Index": sub, "LV": lv, "Rank (reciprocal distance)": rank,
                          "Structure": s, "SAD Score": score} for lv, rank, s, score in rows])


def run_result(params, scores):
    """scores: {LV: [(structure, score), ...]} in rank order -> one MMAD_matching result."""
    rows, good = [], []
    for lv, ranked in scores.items():
        for rank, (s, score) in enumerate(ranked, start=1):
            text = "inf" if score == float("inf") else "%.6f" % score
            rows.append((lv, rank, s, text))
            good.append(["SI1", lv, s, text])
    return [params, good, match_table("SI1", rows)]


def phase_object(results, num_comp=2):
    pa = phase_analysis()
    pa.phase_matching_initialization(["/x/A.cif", "/x/B.cif", "/x/C.cif"], [], profile=np.zeros((num_comp, 10)),
                                     num_comp=num_comp, num_sub=1)
    pa.match_results = [results]
    return pa


def check_matching_rules(tmp):
    # an empty target list means every CIF
    pa = phase_object([])
    assert pa.target_structures == ["A", "B", "C"]

    # set 1: LV1 gaps large, LV2 gaps tiny; set 2: LV1 gaps a bit smaller, LV2 gaps large.
    # Looking at LV1 only picks set 1; every component together picks set 2.
    set1 = run_result([0.01, 0.0001, 0.01, 0.01], {"LV1": [("A", 0.01), ("B", 0.05), ("C", 0.09)],
                                                    "LV2": [("B", 0.01), ("A", 0.011), ("C", 0.012)]})
    set2 = run_result([0.0095, 0.0001, 0.01, 0.01], {"LV1": [("A", 0.01), ("B", 0.04), ("C", 0.07)],
                                                      "LV2": [("C", 0.01), ("B", 0.06), ("A", 0.11)]})
    pa = phase_object([set1, set2])
    pa.best_match_frequency()           # works before best_match_diff
    pa.best_match_diff()
    assert np.allclose(pa.diffs[0][1][0], np.mean([0.03, 0.03, 0.05, 0.05]))
    report = pa.summary_report()
    assert "| SI1 | LV2 | C |" in report, report

    # "inf" in a component's top three no longer stops the Diff rule
    set3 = run_result([0.01, 0.0001, 0.01, 0.01], {"LV1": [("A", 0.01), ("B", 0.02), ("C", float("inf"))],
                                                    "LV2": [("B", 0.01), ("A", float("inf")), ("C", float("inf"))]})
    pa = phase_object([set3])
    pa.best_match_diff()
    assert np.isclose(pa.diffs[0][0][0], 0.01)

    # tallies start fresh on every call
    pa = phase_object([set1, set2])
    pa.frequency_counts = {"SI9": {"LV9": {"old": 1}}}
    pa.median_scores = {"SI9": {}}
    pa.best_match_frequency()
    pa.best_match_median()
    assert "SI9" not in pa.frequency_counts and "SI9" not in pa.median_scores


def check_area_analysis(tmp):
    pa = phase_analysis()
    pa.df_summary = pd.DataFrame([
        {"Sub Index": 1, "Data Index": 1, "LV": 1, "Centroid Y": 0, "Centroid X": 0, "Area": 10},
        {"Sub Index": 1, "Data Index": 1, "LV": 2, "Centroid Y": 5, "Centroid X": 5, "Area": 20},
        {"Sub Index": 2, "Data Index": 1, "LV": 1, "Centroid Y": 0, "Centroid X": 0, "Area": 30},
    ])
    pa.area_analysis()                  # LV2 has no areas in sub 2
    assert np.isnan(pa.mean_areas[1][1])


def check_abs_threshold(tmp):
    base = os.path.join(tmp, "threshold")
    rng = np.random.default_rng(1)
    for dt in DTS[:2]:
        two_phase_scan(os.path.join(base, "a", dt), dt, rng)
    run = load(base, ["a"], 10)
    run.basic_setup([], 0.0, PROFILE_LENGTH * STEP, visual=False)
    run.variance_map(sv_range=[0.18, 0.22])
    run.high_variance_map(abs_threshold=0.5)
    plt.close("all")
    assert run.abs_threshold == 0.5 and run.threshold_rule.startswith("absolute")
    run.high_variance_map()
    plt.close("all")
    assert run.threshold_rule.startswith("percentile")


CHECKS = [check_selection_seed, check_keywords, check_edx_pairing, check_missing_mean,
          check_calibration, check_data_key, check_failed_outlines, check_matching_rules,
          check_area_analysis, check_abs_threshold]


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
