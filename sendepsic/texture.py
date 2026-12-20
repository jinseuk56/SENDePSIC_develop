"""Orientation statistics from orientation matrices.

Each matched pattern has an orientation matrix M (py4DSTEM, crystal Cartesian frame): its third
column is the crystal direction along the beam, its first column the crystal direction along the
scan x axis. A direction and all its images under the crystal's Laue group (point group plus
inversion, because diffraction does not tell a direction from its opposite) are the same pole.

The statistic is the share of area whose direction lies nearest each of a few pole families,
shown beside the share that uniformly random orientations give for the same partition. Shares
are pooled per phase: every component labeled with a phase adds its patterns, matched with that
phase's crystal.
"""
import numpy as np


# Pole families named by real-space directions [uvw] of the crystal's own cell, per crystal system.
DEFAULT_POLES = {
    "cubic": [[0, 0, 1], [0, 1, 1], [1, 1, 1]],
    "tetragonal": [[0, 0, 1], [1, 0, 0], [1, 1, 0]],
    "hexagonal": [[0, 0, 1], [1, 0, 0], [2, 1, 0]],
    "trigonal": [[0, 0, 1], [1, 0, 0], [2, 1, 0]],
    "orthorhombic": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "monoclinic": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "triclinic": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
}


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def read_crystal(cif_path):
    """A CIF as a py4DSTEM Crystal in the conventional cell, or in the CIF's own cell when pymatgen finds no symmetry
    (a cation spread over several orientations)."""
    import py4DSTEM
    try:
        return py4DSTEM.process.diffraction.Crystal.from_CIF(cif_path)
    except Exception:
        return py4DSTEM.process.diffraction.Crystal.from_CIF(cif_path, conventional_standard_structure=False)


def crystal_symmetry(crystal, symprec=0.01, heavy_symprec=0.1, heavy=True):
    """The pymatgen symmetry analyzer of a py4DSTEM Crystal, and what it was read from ("all atoms" or "heavy atoms").

    The organic cation of a hybrid perovskite is often written in one arbitrary orientation, or spread over
    several, so the symmetry of all atoms can be none at all although the lattice that scatters is tetragonal or
    cubic. For a structure with C and N, the symmetry is also read from its other atoms (Pb, I, Br, Cs; H, C
    and N left out), which may sit up to heavy_symprec (Å) off their symmetric positions, and is used when it is
    higher (heavy=False: never). symprec: the tolerance for all atoms. Raises ValueError when neither gives a symmetry."""
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    lattice, numbers = Lattice(np.asarray(crystal.lat_real)), np.asarray(crystal.numbers).astype(int)
    positions = np.asarray(crystal.positions)

    def analyzer(keep, precision):
        try:
            a = SpacegroupAnalyzer(Structure(lattice, list(numbers[keep]), positions[keep]), symprec=precision)
            a.get_point_group_symbol()
            return a, len(a.get_point_group_operations())
        except Exception:
            return None, 0

    found, order = analyzer(np.ones(len(numbers), dtype=bool), symprec)
    source = "all atoms"
    framework = ~np.isin(numbers, (1, 6, 7))
    if heavy and {6, 7} <= set(numbers.tolist()) and framework.any():
        a, n = analyzer(framework, heavy_symprec)
        if n > order:
            found, order, source = a, n, "heavy atoms"
    if found is None:
        raise ValueError("no symmetry found, neither from all atoms nor from the heavy atoms")
    return found, source


def laue_group(crystal, symprec=0.01):
    """Rotation matrices of the Laue group in the crystal's Cartesian frame, with the point-group
    symbol and crystal system. crystal: a py4DSTEM Crystal (positions in fractional coordinates). A crystal
    planned by acom.plan_crystals keeps the symmetry its plan used."""
    analyzer = getattr(crystal, "sendepsic_symmetry", None)
    if analyzer is None:
        analyzer, _ = crystal_symmetry(crystal, symprec)
    mats = [np.asarray(op.rotation_matrix, dtype=float) for op in analyzer.get_point_group_operations(cartesian=True)]
    group = []
    for m in mats + [-m for m in mats]:
        if not any(np.allclose(m, g, atol=1e-6) for g in group):
            group.append(m)
    return np.array(group), analyzer.get_point_group_symbol(), analyzer.get_crystal_system()


def pole_vectors(crystal, poles_uvw):
    """Unit Cartesian vectors of real-space directions [uvw] of the crystal's cell."""
    lat = np.asarray(crystal.lat_real, dtype=float)       # rows: a, b, c
    return _unit(np.array([lat.T @ np.asarray(p, dtype=float) for p in poles_uvw]))


def directions_from_matrices(matrices):
    """(beam, in-plane x) crystal directions, unit vectors, from orientation matrices (..., 3, 3)."""
    m = np.asarray(matrices, dtype=float)
    return _unit(m[..., :, 2]), _unit(m[..., :, 0])


def nearest_pole(directions, poles, group):
    """Index of the nearest pole family for each direction, and the angle to it (degrees).
    A family is a pole and all its images under the Laue group."""
    d = _unit(np.atleast_2d(directions))
    cosines = np.empty((len(d), len(poles)))
    for k, p in enumerate(poles):
        images = group @ p                                   # (n_ops, 3)
        cosines[:, k] = np.max(d @ images.T, axis=1)
    idx = np.argmax(cosines, axis=1)
    return idx, np.degrees(np.arccos(np.clip(cosines[np.arange(len(d)), idx], -1.0, 1.0)))


def merged_pole_families(poles_uvw, poles, group):
    """Drop poles that the Laue group makes equivalent to an earlier one; returns kept (uvw, vectors, merged)."""
    kept_uvw, kept, merged = [], [], []
    for uvw, p in zip(poles_uvw, poles):
        if any(np.max(np.abs((group @ q) @ p)) > 1 - 1e-6 for q in kept):
            merged.append(list(uvw))
            continue
        kept_uvw.append(list(uvw))
        kept.append(p)
    return kept_uvw, np.array(kept), merged


def random_baseline(poles, group, n=200000, seed=0):
    """Share of uniformly random directions nearest each pole family (uniformly random rotations
    put both the beam and the in-plane direction uniformly on the sphere)."""
    rng = np.random.default_rng(seed)
    idx, _ = nearest_pole(_unit(rng.normal(size=(n, 3))), poles, group)
    return np.bincount(idx, minlength=len(poles)) / n


def _first_match(orientation_map):
    m = np.asarray(orientation_map.matrix)
    corr = np.asarray(orientation_map.corr)
    return m[..., 0, :, :].reshape(-1, 3, 3), corr[..., 0].reshape(-1)


def phase_texture(acom_result, labels, crystals, min_correlation=0.0, poles=None, baseline_samples=200000, seed=0):
    """Orientation statistics pooled per phase.

    acom_result: the dict saved as ACOM_result.pkl (keys <dataset>_orientation_maps and, for
      per-area results, <dataset>_num_pixel used as area weights).
    labels: {dataset: phase name}, a phase name being a key of the matched crystals; datasets
      without a label are left out and listed.
    crystals: {phase name: py4DSTEM Crystal} (e.g. from acom.plan_crystals, entry["crystal"]).
    min_correlation: patterns at or below it count as unindexed.
    poles: optional {phase name: [[u, v, w], ...]}; default from the crystal system.
    """
    datasets = [k[:-len("_orientation_maps")] for k in acom_result if k.endswith("_orientation_maps")]
    unlabeled = [d for d in datasets if d not in labels]
    pooled = {}
    for d in datasets:
        if d not in labels:
            continue
        phase = labels[d]
        maps = acom_result[d + "_orientation_maps"]
        if phase not in maps:
            raise KeyError("%s is labeled %s, but its ACOM result has no match with that crystal (has %s)."
                           % (d, phase, sorted(maps)))
        matrices, corr = _first_match(maps[phase])
        weights = acom_result.get(d + "_num_pixel")
        weights = np.ones(len(corr)) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
        entry = pooled.setdefault(phase, {"matrices": [], "corr": [], "weights": [], "datasets": []})
        entry["matrices"].append(matrices); entry["corr"].append(corr); entry["weights"].append(weights)
        entry["datasets"].append(d)

    out = {"phases": {}, "unlabeled": unlabeled, "min_correlation": min_correlation}
    for phase, entry in pooled.items():
        crystal = crystals[phase]
        group, point_group, system = laue_group(crystal)
        uvw = (poles or {}).get(phase, DEFAULT_POLES[system])
        kept_uvw, vectors, merged = merged_pole_families(uvw, pole_vectors(crystal, uvw), group)
        matrices = np.concatenate(entry["matrices"]); corr = np.concatenate(entry["corr"])
        weights = np.concatenate(entry["weights"])
        indexed = corr > min_correlation
        beam, inplane = directions_from_matrices(matrices[indexed])
        w = weights[indexed]
        baseline = random_baseline(vectors, group, n=baseline_samples, seed=seed)
        # for plotting: each pole family's image nearest the first pole, so the poles form one sector
        near = [vectors[0]]
        for p in vectors[1:]:
            images = group @ p
            near.append(images[np.argmax(images @ vectors[0])])
        result = {"point_group": point_group, "crystal_system": system, "laue_order": len(group),
                  "poles": kept_uvw, "merged_poles": merged, "baseline": baseline,
                  "patterns": int(len(corr)), "indexed_patterns": int(indexed.sum()),
                  "unindexed_area_share": float(weights[~indexed].sum() / weights.sum()) if weights.sum() > 0 else 0.0,
                  "datasets": entry["datasets"], "weighted": any(acom_result.get(d + "_num_pixel") is not None
                                                                 for d in entry["datasets"]),
                  "pole_vectors": vectors, "pole_images_near_first": np.array(near), "group": group}
        for name, dirs in (("out_of_plane", beam), ("in_plane", inplane)):
            idx, angle = nearest_pole(dirs, vectors, group) if len(dirs) else (np.array([], int), np.array([]))
            shares = np.array([w[idx == k].sum() for k in range(len(vectors))]) / w.sum() if w.sum() > 0 else np.zeros(len(vectors))
            result[name] = {"shares": shares, "nearest": idx, "angle": angle, "directions": dirs, "weights": w}
        out["phases"][phase] = result
    return out


def labels_from_winners(winners, datasets):
    """{dataset: phase} from phase-matching winners {"SI1": {"LV1": phase}} (e.g. the Frequency
    winners), for per-area ACOM datasets named ..._sub_index_<i>_LV<j>_clustering."""
    labels = {}
    for d in datasets:
        if "_sub_index_" not in d or "_LV" not in d:
            continue
        sub = int(d.split("_sub_index_")[1].split("_")[0])
        lv = int(d.split("_LV")[1].split("_")[0])
        phase = winners.get("SI%d" % sub, {}).get("LV%d" % lv)
        if phase is not None:
            labels[d] = phase
    return labels


def labels_from_margins(table, datasets):
    """{dataset: phase} from the labels with margins or the labels read together (phase_analysis.label_with_margins
    or label_together: the table, or the path of labels_with_margins.csv or labels_together.csv), for per-area ACOM datasets named ..._sub_index_<i>_LV<j>_clustering. Only
    labeled components get a phase: a component that is undecided, "not explained", "no crystalline phase" or "no peak above the noise"
    is left out, and phase_texture lists it as unlabeled."""
    import pandas as pd
    t = pd.read_csv(table) if isinstance(table, str) else table
    labeled = {(str(r["sample"]), str(r["component"])): str(r["label"]) for _, r in t.iterrows()
               if r.get("status") == "labeled"}
    labels = {}
    for d in datasets:
        if "_sub_index_" not in d or "_LV" not in d:
            continue
        sub = int(d.split("_sub_index_")[1].split("_")[0])
        lv = int(d.split("_LV")[1].split("_")[0])
        phase = labeled.get(("SI%d" % sub, "LV%d" % lv))
        if phase is not None:
            labels[d] = phase
    return labels


def _uvw_str(uvw):
    return "⟨" + "".join(str(int(v)) if v >= 0 else "̅" + str(int(-v)) for v in uvw) + "⟩"


def texture_report(texture, label_source):
    """Markdown tables: per phase, the share of area nearest each pole family beside its random baseline."""
    lines = ["# Orientation Statistics per Phase", "",
             f"- Phase labels: {label_source}",
             f"- Unindexed: correlation at or below {texture['min_correlation']}",
             "- Shares are the share of indexed area (patterns weighted by their pixel counts where saved) whose "
             "direction lies nearest each pole family, under the crystal's Laue group. The random baseline is the "
             "share that uniformly random orientations give for the same families.", ""]
    if texture["unlabeled"]:
        lines.append(f"- Left out, no phase label: {', '.join(texture['unlabeled'])}")
        lines.append("")
    for phase, r in texture["phases"].items():
        lines.append(f"## {phase} ({r['crystal_system']}, point group {r['point_group']})")
        lines.append(f"- {r['indexed_patterns']} of {r['patterns']} patterns indexed; unindexed share of area "
                     f"{100 * r['unindexed_area_share']:.1f}%; from {len(r['datasets'])} component file(s)")
        if r["merged_poles"]:
            lines.append(f"- Poles equivalent under the Laue group, merged: {r['merged_poles']}")
        header = "| Direction | " + " | ".join(_uvw_str(p) for p in r["poles"]) + " |"
        lines += ["", header, "| --- |" + " --- |" * len(r["poles"])]
        for name, label in (("out_of_plane", "Beam (out-of-plane)"), ("in_plane", "Scan x (in-plane)")):
            cells = [f"{100 * s:.0f}% (random {100 * b:.0f}%)" for s, b in zip(r[name]["shares"], r["baseline"])]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def plot_texture(phase_result, direction="out_of_plane", ax=None, title=None):
    """Stereographic plot of the directions of one phase. Each direction is drawn at its symmetric
    image nearest the centre of the pole families, sized by area and colored by its nearest pole
    family; the poles are starred and labeled with their share and random baseline."""
    import matplotlib.pyplot as plt
    r = phase_result
    data = r[direction]
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    colors = plt.cm.tab10(np.arange(10))
    poles = r["pole_images_near_first"]
    centre = _unit(poles.mean(axis=0))
    helper = np.array([0.0, 0.0, 1.0]) if abs(centre[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    e1 = _unit(np.cross(centre, helper))
    e2 = np.cross(centre, e1)

    def project(v):
        v = np.atleast_2d(v)
        return (v @ e1) / (1 + v @ centre), (v @ e2) / (1 + v @ centre)

    dirs = data["directions"]
    if len(dirs):
        images = np.einsum("gij,nj->ngi", r["group"], dirs)
        best = images[np.arange(len(dirs)), np.argmax(images @ centre, axis=1)]
        x, y = project(best)
        w = data["weights"]
        ax.scatter(x, y, s=10 + 150 * w / w.max(), c=colors[data["nearest"] % 10], alpha=0.6, edgecolors="none")
    # the sector's edges: great-circle arcs between consecutive poles
    for a, b in zip(poles, np.roll(poles, -1, axis=0)):
        angle = np.arccos(np.clip(a @ b, -1.0, 1.0))
        if angle < 1e-6:
            continue
        t = np.linspace(0, 1, 50)[:, None]
        arc = (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle)
        ax.plot(*project(arc), color="0.6", lw=1, zorder=1)
    for k, (p, uvw) in enumerate(zip(poles, r["poles"])):
        px, py = project(p)
        ax.scatter(px, py, marker="*", s=250, c=[colors[k % 10]], edgecolors="k", zorder=3)
        ax.annotate(f"{_uvw_str(uvw)} {100 * data['shares'][k]:.0f}% (random {100 * r['baseline'][k]:.0f}%)",
                    (px[0], py[0]), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or direction.replace("_", "-"))
    return ax
