"""Checks for the orientation statistics (No. 28): the matrix convention, symmetry reduction,
nearest-pole shares against the random baseline, weights, phase labels and the report.

Run with:  python tests/test_texture.py
"""
import os
import sys
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sendepsic import texture

CIFS = {
    "cubic": ("P m -3 m", 221, (4.0, 4.0, 4.0), (90, 90, 90), [("Cs", 0, 0, 0), ("Cl", 0.5, 0.5, 0.5)]),
    "ortho": ("P m m 2", 25, (4.0, 5.0, 7.0), (90, 90, 90), [("Pb", 0, 0, 0), ("I", 0.5, 0.5, 0.3)]),
    "trig": ("P -3 m 1", 164, (4.5, 4.5, 7.0), (90, 90, 120),
             [("Cd", 0, 0, 0), ("I", 1 / 3, 2 / 3, 0.25), ("I", 2 / 3, 1 / 3, 0.75)]),
}


def crystal(tmp, name):
    import py4DSTEM
    hm, number, abc, angles, atoms = CIFS[name]
    text = ["data_%s" % name, "_symmetry_space_group_name_H-M   '%s'" % hm, "_symmetry_Int_Tables_number   %d" % number]
    text += ["_cell_length_%s   %.4f" % (k, v) for k, v in zip("abc", abc)]
    text += ["_cell_angle_%s   %.1f" % (k, v) for k, v in zip(("alpha", "beta", "gamma"), angles)]
    text += ["loop_", "_symmetry_equiv_pos_as_xyz", "  'x, y, z'", "loop_", "_atom_site_label", "_atom_site_type_symbol",
             "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_occupancy"]
    text += ["  %s%d  %s  %.6f  %.6f  %.6f  1" % (el, k, el, x, y, z) for k, (el, x, y, z) in enumerate(atoms)]
    path = os.path.join(tmp, name + ".cif")
    with open(path, "w") as f:
        f.write("\n".join(text) + "\n")
    return py4DSTEM.process.diffraction.Crystal.from_CIF(path)


def random_rotations(n, rng):
    """Uniformly random rotation matrices (from uniformly random unit quaternions)."""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)], axis=1)


class FakeMap:
    """Stands in for a py4DSTEM orientation map: matrix (N, 1, 1, 3, 3) and corr (N, 1, 1)."""
    def __init__(self, matrices, corr=None):
        self.matrix = np.asarray(matrices)[:, None, None]
        self.corr = (np.ones(len(matrices)) if corr is None else np.asarray(corr))[:, None, None]


def check_matrix_convention(tmp):
    cr = crystal(tmp, "cubic")
    cr.calculate_structure_factors(1.2)
    cr.orientation_plan(zone_axis_range="auto", angle_step_zone_axis=1.0, angle_step_in_plane=1.0,
                        accel_voltage=300e3, CUDA=False)
    peaks, _ = cr.generate_diffraction_pattern(zone_axis_lattice=np.array([1.0, 1.0, 1.0]),
                                               proj_x_lattice=np.array([1.0, -1.0, 0.0]),
                                               sigma_excitation_error=0.02, return_orientation_matrix=True)
    o = cr.match_single_pattern(peaks, num_matches_return=1, min_number_peaks=3, verbose=False)
    plt.close("all")
    group, _, _ = texture.laue_group(cr)
    poles = texture.pole_vectors(cr, texture.DEFAULT_POLES["cubic"])
    beam, inplane = texture.directions_from_matrices(np.asarray(o.matrix)[0])
    idx, angle = texture.nearest_pole(beam, poles, group)
    assert idx[0] == 2 and angle[0] < 3.0, (idx, angle)            # <111>
    idx, angle = texture.nearest_pole(inplane, poles, group)
    assert idx[0] == 1 and angle[0] < 3.0, (idx, angle)            # [1-10] is a <011> direction


def check_groups_and_poles(tmp):
    for name, order, symbol in (("cubic", 48, "m-3m"), ("ortho", 8, "mm2"), ("trig", 12, "-3m")):
        cr = crystal(tmp, name)
        group, point_group, system = texture.laue_group(cr)
        assert len(group) == order and point_group == symbol, (name, len(group), point_group)
        uvw = texture.DEFAULT_POLES[system]
        kept, vectors, merged = texture.merged_pole_families(uvw, texture.pole_vectors(cr, uvw), group)
        assert len(kept) == 3 and not merged, (name, kept, merged)
        base = texture.random_baseline(vectors, group, n=50000)
        assert np.isclose(base.sum(), 1.0)
    # in a cubic crystal [100], [010] and [001] are one family
    cr = crystal(tmp, "cubic")
    group, _, _ = texture.laue_group(cr)
    uvw = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
    kept, _, merged = texture.merged_pole_families(uvw, texture.pole_vectors(cr, uvw), group)
    assert kept == [[1, 0, 0], [1, 1, 1]] and merged == [[0, 1, 0], [0, 0, 1]]


def check_random_and_symmetry(tmp):
    rng = np.random.default_rng(1)
    for name in ("cubic", "ortho", "trig"):
        cr = crystal(tmp, name)
        rot = random_rotations(6000, rng)
        res = texture.phase_texture({"d_orientation_maps": {name: FakeMap(rot)}}, {"d": name}, {name: cr},
                                    baseline_samples=100000)["phases"][name]
        for direction in ("out_of_plane", "in_plane"):
            sigma = np.sqrt(res["baseline"] * (1 - res["baseline"]) / 6000)
            assert np.all(np.abs(res[direction]["shares"] - res["baseline"]) < 4 * sigma + 1e-3), (
                name, direction, res[direction]["shares"], res["baseline"])
        # symmetry-equivalent orientations give the same nearest pole and angle
        group = res["group"]
        g = next(m for m in group if np.linalg.det(m) > 0 and not np.allclose(m, np.eye(3)))  # a proper rotation
        rot_eq = np.einsum("ij,njk->nik", g, rot[:200])
        a = texture.nearest_pole(texture.directions_from_matrices(rot[:200])[0], res["pole_vectors"], group)
        b = texture.nearest_pole(texture.directions_from_matrices(rot_eq)[0], res["pole_vectors"], group)
        assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1], atol=1e-6)


def check_single_pole_and_weights(tmp):
    cr = crystal(tmp, "cubic")
    rng = np.random.default_rng(2)
    # beam directions within 5 degrees of [011]
    beams = []
    for _ in range(300):
        v = np.array([0.0, 1.0, 1.0]) / np.sqrt(2) + rng.normal(scale=0.03, size=3)
        beams.append(v / np.linalg.norm(v))
    mats = []
    for b in beams:
        x = np.cross(b, [1.0, 0.0, 0.0]); x /= np.linalg.norm(x)
        mats.append(np.stack([x, np.cross(b, x), b], axis=1))
    res = texture.phase_texture({"d_orientation_maps": {"c": FakeMap(np.array(mats))}}, {"d": "c"}, {"c": cr},
                                baseline_samples=20000)["phases"]["c"]
    assert np.isclose(res["out_of_plane"]["shares"][1], 1.0)
    # one large area along [001] and three small ones along [111], weighted by pixel count
    eye = np.eye(3)
    b111 = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
    x = np.cross(b111, [1.0, 0.0, 0.0]); x /= np.linalg.norm(x)
    m111 = np.stack([x, np.cross(b111, x), b111], axis=1)
    result = {"d_orientation_maps": {"c": FakeMap(np.array([eye, m111, m111, m111]), corr=[1, 1, 1, 0])},
              "d_num_pixel": np.array([90, 5, 5, 50])}
    res = texture.phase_texture(result, {"d": "c"}, {"c": cr}, baseline_samples=20000)["phases"]["c"]
    assert np.allclose(res["out_of_plane"]["shares"], [0.9, 0.0, 0.1]), res["out_of_plane"]["shares"]
    assert res["indexed_patterns"] == 3 and np.isclose(res["unindexed_area_share"], 50 / 150)


def check_labels_and_report(tmp):
    cr = crystal(tmp, "cubic")
    rot = random_rotations(50, np.random.default_rng(3))
    datasets = ["run_2D_DP_sub_index_1_LV1_clustering", "run_2D_DP_sub_index_1_LV2_clustering",
                "run_2D_DP_sub_index_2_LV1_clustering"]
    winners = {"SI1": {"LV1": "cubic", "LV2": "cubic"}, "SI2": {}}
    labels = texture.labels_from_winners(winners, datasets)
    assert labels == {datasets[0]: "cubic", datasets[1]: "cubic"}
    result = {d + "_orientation_maps": {"cubic": FakeMap(rot)} for d in datasets}
    t = texture.phase_texture(result, labels, {"cubic": cr}, baseline_samples=20000)
    assert t["unlabeled"] == [datasets[2]] and t["phases"]["cubic"]["patterns"] == 100
    report = texture.texture_report(t, "Frequency winners")
    assert "Frequency winners" in report and "random" in report and datasets[2] in report
    texture.plot_texture(t["phases"]["cubic"]); plt.close("all")
    try:
        texture.phase_texture(result, {datasets[0]: "other"}, {"cubic": cr})
    except KeyError:
        pass
    else:
        raise AssertionError("a label without a matched crystal was accepted")


CHECKS = [check_matrix_convention, check_groups_and_poles, check_random_and_symmetry,
          check_single_pole_and_weights, check_labels_and_report]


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
