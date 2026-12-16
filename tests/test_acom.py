"""Checks for the ACOM batch: beam center and window, every pattern used, each pattern's own
origin, a disk threshold relative to each pattern, the orientation range from the crystal's
point group, results painted back onto the scan maps, area-weighted shares, and pattern sources.

Run with:  python tests/test_acom.py
Each check builds small synthetic data in a temporary folder.
"""
import os
import sys
import shutil
import pickle
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from sendepsic import acom

DET = 96          # detector side of the synthetic patterns
WIDTH = 64        # ACOM window


def disk(shape, center, radius=3.0, value=1.0):
    rows, cols = np.ogrid[:shape[0], :shape[1]]
    return np.where((rows - center[0]) ** 2 + (cols - center[1]) ** 2 <= radius ** 2, value, 0.0)


def synthetic_pattern(beam, spots=((0, 16), (16, 0), (0, -16), (-16, 0)), spot_value=0.3, beam_value=5.0):
    p = disk((DET, DET), beam, value=beam_value)
    for dr, dc in spots:
        p += disk((DET, DET), (beam[0] + dr, beam[1] + dc), value=spot_value)
    return p


def check_beam_center_and_window(tmp):
    p = synthetic_pattern((50.0, 41.0)) + 0.01
    r, c = acom.measure_beam_center(p)
    assert abs(r - 50.0) < 0.5 and abs(c - 41.0) < 0.5, (r, c)
    assert acom.centered_window((50.0, 41.0), WIDTH, (DET, DET)) == [18, 82, 9, 73]
    assert acom.centered_window((5.0, 90.0), WIDTH, (DET, DET)) == [0, 64, 32, 96]   # moved inside


def patterns_with_offsets(n=7):
    """n patterns (not a square number) whose beams sit at different offsets around (48, 46)."""
    offsets = [(-2, 1), (1, -2), (0, 0), (2, 2), (-1, -1), (2, -1), (-2, 2), (1, 1), (0, -2)][:n]
    beams = [(48.0 + dr, 46.0 + dc) for dr, dc in offsets]
    return np.stack([synthetic_pattern(b) for b in beams]).astype(np.float32), beams


def check_layouts_and_origins(tmp):
    patterns, beams = patterns_with_offsets(7)
    kw = dict(window_width=WIDTH, threshold_mode="relative", disk_threshold=0.2, min_peak_spacing=5, gpu=False)
    res = acom.run_acom(patterns, 0.01, {}, 300, layout="list", **kw)
    st = res["settings"]
    assert st["n_patterns"] == 7 and st["n_used"] == 7 and st["beam_energy_kv"] == 300
    # the window is centred on the mean beam position
    top, bottom, left, right = st["window"]
    assert abs((top + bottom) / 2 - 48.0) <= 1 and abs((left + right) / 2 - 46.0) <= 1, st["window"]
    # beam plus four spots in every pattern
    assert np.all(res["disks_per_pattern"] == 5), res["disks_per_pattern"].ravel()
    # each pattern keeps its own measured origin
    qx0, qy0 = res["origin_measured"]
    for k, (br, bc) in enumerate(beams):
        assert abs(qx0[k, 0] - (br - top)) < 0.6 and abs(qy0[k, 0] - (bc - left)) < 0.6, (k, qx0[k, 0], qy0[k, 0])
    # the old square grid keeps 4 of the 7 patterns
    res = acom.run_acom(patterns, 0.01, {}, 300, layout="grid", **kw)
    assert res["settings"]["n_used"] == 4
    # the recorded default: 0.1 relative to each pattern's strongest diffracted disk
    res = acom.run_acom(patterns, 0.01, {}, 300, layout="list", window_width=WIDTH, min_peak_spacing=5, gpu=False)
    assert res["settings"]["threshold_mode"] == "relative" and res["settings"]["disk_threshold"] == 0.1
    try:
        acom.run_acom(patterns, 0.01, {}, 300, threshold_mode="absolute", window_width=WIDTH, gpu=False)
    except ValueError:
        pass
    else:
        raise AssertionError("an absolute threshold without a value was accepted")


def check_relative_threshold(tmp):
    patterns, _ = patterns_with_offsets(4)
    weak = patterns.copy()
    weak[:, :, :] = 0
    for k in range(4):
        weak[k] = synthetic_pattern((48.0, 46.0), spot_value=0.3) + synthetic_pattern((48.0, 46.0), spots=((12, 12),), spot_value=0.02, beam_value=0)
    kw = dict(window_width=WIDTH, min_peak_spacing=5, gpu=False)
    counts = {}
    for scale in (1.0, 1000.0):
        rel = acom.run_acom(weak * scale, 0.01, {}, 300, threshold_mode="relative", disk_threshold=0.2, **kw)
        ab = acom.run_acom(weak * scale, 0.01, {}, 300, threshold_mode="absolute", disk_threshold=0.5, **kw)
        counts[scale] = (rel["disks_per_pattern"].ravel().tolist(), ab["disks_per_pattern"].ravel().tolist())
    # relative: the same disks whatever the scale; absolute: depends on the scale (dose)
    assert counts[1.0][0] == counts[1000.0][0], counts
    assert counts[1.0][1] != counts[1000.0][1], counts


CIF = """data_test
_symmetry_space_group_name_H-M   'P m -3 m'
_cell_length_a   4.00
_cell_length_b   4.00
_cell_length_c   4.00
_cell_angle_alpha   90
_cell_angle_beta   90
_cell_angle_gamma   90
_symmetry_Int_Tables_number   221
loop_
_symmetry_equiv_pos_as_xyz
  'x, y, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
  Cs1  Cs  0.0  0.0  0.0  1
  Cl1  Cl  0.5  0.5  0.5  1
"""


def check_zone_axis_range(tmp):
    path = os.path.join(tmp, "cubic_test.cif")
    with open(path, "w") as f:
        f.write(CIF)
    coarse = dict(k_max=0.6, angle_step_zone_axis=5.0, angle_step_in_plane=10.0, gpu=False)
    crystals = acom.plan_crystals([path], 300, "auto", **coarse)
    entry = crystals["cubic_test"]
    assert entry["point_group"] == "m-3m", entry["point_group"]
    assert acom._same_corners([[0, 1, 1], [1, 1, 1]], entry["zone_axis_range"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        acom.plan_crystals([path], 300, np.array([[0, 1, 1], [1, 1, 1]]), **coarse)
        acom.plan_crystals([path], 300, np.array([[1, 0, 0], [0, 1, 0]]), **coarse)
    messages = [str(w.message) for w in caught if "zone_axis_range" in str(w.message)]
    assert len(messages) == 1 and "cubic_test" in messages[0] and "m-3m" in messages[0], messages


def check_paint(tmp):
    key = "sub_index_1_LV2"
    a = np.array([[0, 0], [0, 1]]); b = np.array([[5, 5]]); c = np.array([[2, 3], [3, 3]])
    single_phase = {"pos_lv_pixel_split": [[{key: [a, [], b]}, {key: [c]}]],
                    "clustered_lv_split": [[[np.zeros((6, 6)), np.zeros((6, 6))], [np.zeros((4, 5)), np.zeros((4, 5))]]]}
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    images = acom.paint_area_orientations(colors, [0, 0, 1], [0, 2, 0], single_phase, 1, 2,
                                          unindexed=np.array([False, True, False]))
    assert images[0].shape == (6, 6, 3) and images[1].shape == (4, 5, 3)
    assert np.all(images[0][0, 0] == [1, 0, 0]) and np.all(images[0][0, 1] == [1, 0, 0])
    assert np.all(images[0][5, 5] == [0.5, 0.5, 0.5])             # unindexed area in gray
    assert np.all(images[1][2, 3] == [0, 0, 1]) and np.all(images[1][0, 0] == 0)


def check_weighted_shares(tmp):
    # one area along [100] with 9 pixels, one along [111] with 1 pixel
    vectors = np.array([[[1.0, 0.0, 0.0]], [[0.6, 0.6, 0.6]]])
    res = acom.map_3d_orientations(vectors, num_clusters=2, crystal_system="cubic", color_style="cubic",
                                   threshold=0.01, weights=np.array([[9.0], [1.0]]))
    share = acom._shares(res["labels_grid"], res["weights_grid"])
    assert sorted(round(share(k), 1) for k in range(2)) == [10.0, 90.0]
    # the summary reads the pixel counts saved with a per-area result
    image = np.zeros((2, 1, 3, 2))
    image[:, :, :, 0] = vectors
    image[:, :, :, 1] = vectors
    path = os.path.join(tmp, "acom_result.pkl")
    with open(path, "wb") as f:
        pickle.dump({"areas_image_orientation": {"cubic": image}, "areas_num_pixel": np.array([9, 1]),
                     "areas_settings": {"layout": "list", "n_used": 2, "n_patterns": 2}}, f)
    report = acom.acom_orientation_summary(path, crystal_system="cubic", num_clusters=2, threshold=0.01)
    assert "weighted by each area's pixel count" in report and "90.0%" in report, report


def check_pattern_sources(tmp):
    import test_clear_faults_2 as batch2
    import test_clear_faults as base
    root = os.path.join(tmp, "sources")
    rng = np.random.default_rng(0)
    index = None
    for dt in base.DTS[:2]:
        index = batch2.scan_with_holes(os.path.join(root, "a", dt), dt, rng)
    run = base.load(root, ["a"], 10)
    run.basic_setup([], 0.0, base.PROFILE_LENGTH * base.STEP, visual=False)
    np.random.seed(0)
    run.NMF_decompose(2, verbose=False)
    run.NMF_comparison(percentile_threshold=50, visual_individual=False)
    run.single_phase_investigation(visual=False, eps=1.5, min_sample=4, virtual_4D=True, dp_shape=[6, 6],
                                   crop_ind=[0, 6, 0, 6], boundary_method="custom", fill_method="path")
    plt.close("all")
    for key, patterns in run.dp_storage.items():
        assert len(run.dp_source[key]) == len(patterns)
        for pattern, (datetime, j, area) in zip(patterns, run.dp_source[key]):
            points = run.pos_lv_pixel_split[0][j][key][area]
            assert datetime == base.DTS[j]
            assert np.allclose(pattern, index[points[:, 0], points[:, 1]].sum())


CHECKS = [check_beam_center_and_window, check_layouts_and_origins, check_relative_threshold,
          check_zone_axis_range, check_paint, check_weighted_shares, check_pattern_sources]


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
