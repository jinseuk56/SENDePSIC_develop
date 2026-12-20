import contextlib
import os
import pickle
import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

MANY_DIRECTIONS = 10000        # beam directions of one crystal's search (cubic: about 1,000 at 1 degree)


# ---------------------------------------------------------------------------
# ACOM input and settings
# ---------------------------------------------------------------------------

def measure_beam_center(pattern, smooth=2.0, radius=5):
    """(row, col) of the direct beam in a 2D pattern: the maximum of the pattern smoothed with a
    Gaussian of `smooth` pixels, refined by the intensity-weighted centroid of the unsmoothed
    pattern within `radius` pixels of it."""
    pattern = np.asarray(pattern, dtype=np.float64)
    smoothed = gaussian_filter(pattern, smooth) if smooth else pattern
    r0, c0 = np.unravel_index(np.argmax(smoothed), smoothed.shape)
    rows, cols = np.ogrid[:pattern.shape[0], :pattern.shape[1]]
    near = (rows - r0) ** 2 + (cols - c0) ** 2 <= radius ** 2
    weights = np.where(near, np.clip(pattern - np.min(pattern[near]), 0, None), 0.0)
    total = weights.sum()
    if total <= 0:
        return float(r0), float(c0)
    return float((weights * rows).sum() / total), float((weights * cols).sum() / total)


def centered_window(center, width, shape):
    """[top, bottom, left, right] of a width x width detector window centred on `center`
    (row, col), moved inside a detector of `shape` if it would reach past an edge."""
    if width > min(shape):
        raise ValueError("A window of %d pixels does not fit in a %s detector." % (width, tuple(shape)))
    top = int(round(center[0] - width / 2))
    left = int(round(center[1] - width / 2))
    top = min(max(top, 0), shape[0] - width)
    left = min(max(left, 0), shape[1] - width)
    return [top, top + width, left, left + width]


def _unit_rows(vectors):
    v = np.asarray(vectors, dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _range_as_corners(zone_axis_range):
    """A typed range of two vectors starts at [0, 0, 1] (as in py4DSTEM); three vectors are the corners."""
    v = _unit_rows(zone_axis_range)
    if len(v) == 2:
        v = np.vstack([[0.0, 0.0, 1.0], v])
    return v


def _same_corners(a, b, tol_deg=0.5):
    a, b = _range_as_corners(a), _range_as_corners(b)
    if len(a) != len(b):
        return False
    cos_tol = np.cos(np.radians(tol_deg))
    return all(np.max(b @ va) >= cos_tol for va in a) and all(np.max(a @ vb) >= cos_tol for vb in b)


@contextlib.contextmanager
def _symmetry_of(analyzer):
    """py4DSTEM's orientation_plan reads the symmetry from all atoms, with pymatgen's SpacegroupAnalyzer; inside
    this block it gets the given analyzer instead."""
    import pymatgen.symmetry.analyzer as module
    original = module.SpacegroupAnalyzer
    module.SpacegroupAnalyzer = lambda *args, **kwargs: analyzer
    try:
        yield
    finally:
        module.SpacegroupAnalyzer = original


def symmetry_wedge(group, seed=0):
    """The three corners of one symmetry wedge of a Laue group: the triangle of directions its mirror planes cut
    out, found from the rotation matrices themselves, so it holds in any setting of the CIF. None for the groups whose
    mirrors cut no triangle (-1, 2/m, 4/m, -3, -3m, 6/m, m-3)."""
    normals = []
    for m in group:
        if np.linalg.det(m) < 0 and abs(np.trace(m) - 1) < 1e-3:      # a mirror: its normal has eigenvalue -1
            w, v = np.linalg.eig(m)
            n = np.real(v[:, np.argmin(np.abs(w + 1))])
            normals.append(n / np.linalg.norm(n))
    if len(normals) < 3:
        return None
    normals = np.array(normals)
    inside = np.random.default_rng(seed).normal(size=3)
    normals *= np.sign(normals @ inside)[:, None]
    corners = []
    for i in range(len(normals)):
        for j in range(i):
            c = np.cross(normals[i], normals[j])
            if np.linalg.norm(c) < 1e-3:
                continue
            c /= np.linalg.norm(c)
            for c in (c, -c):
                if np.all(normals @ c >= -0.02) and not any(c @ k > np.cos(np.radians(2)) for k in corners):
                    corners.append(c)
    if len(corners) != 3:
        return None
    corners = np.array(corners)
    return corners if np.linalg.det(corners) > 0 else corners[[0, 2, 1]]


def largest_gap(crystal, samples=1000):
    """How far (degrees) a beam direction can lie from the planned zone axes and their symmetry images."""
    from .texture import laue_group
    group = laue_group(crystal)[0]
    v = np.random.default_rng(0).normal(size=(samples, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    zones = _unit_rows(crystal.orientation_vecs)
    best = np.max([np.max(v @ g.T @ zones.T, axis=1) for g in group], axis=0)
    return float(np.degrees(np.arccos(np.clip(best.min(), -1, 1))))


def _symmetry_for_plan(cif_path):
    """What a CIF is planned with: (symmetry analyzer, "all atoms" or "heavy atoms", search range). The range is
    "auto" (py4DSTEM's range for the point group, which assumes the main axis along c) for the symmetry of all atoms,
    and the wedge of the group's own mirror planes for the heavy atoms'."""
    from .texture import crystal_symmetry, laue_group, read_crystal
    crystal = read_crystal(cif_path)
    try:
        analyzer, source = crystal_symmetry(crystal)
        if source == "heavy atoms":
            crystal.sendepsic_symmetry = analyzer
            wedge = symmetry_wedge(laue_group(crystal)[0])
            if wedge is not None:
                return analyzer, source, wedge
            analyzer, source = crystal_symmetry(crystal, heavy=False)
    except ValueError as err:
        raise ValueError("%s: %s. Check the CIF, or leave it out of the search." % (os.path.basename(cif_path), err))
    return analyzer, source, "auto"


def plan_crystals(cif_paths, beam_energy_kv, zone_axis_range="auto", k_max=0.7, angle_step_zone_axis=1.0,
                  angle_step_in_plane=1.0, gpu=False):
    """Orientation plans for each CIF. zone_axis_range "auto" takes the range and symmetry from the
    CIF's point group (py4DSTEM uses pymatgen). For a structure with an organic cation the point group is also
    read from the heavy atoms (Pb, I, Br, Cs) and used when it is higher (texture.crystal_symmetry), since a
    cation written in one orientation would otherwise ask for a search over every direction. The entry's
    "symmetry_from" says which atoms gave it. A CIF that still needs more than MANY_DIRECTIONS directions is
    named in a warning. A typed range is compared with the one the point
    group gives, and a range that disagrees is named in a warning; the typed range is then used.
    beam_energy_kv is required: the data files do not store it."""
    from .texture import read_crystal
    crystals = {}
    for cif_path in cif_paths:
        name = os.path.basename(cif_path).split(".")[0]
        analyzer, symmetry_from, full_range = _symmetry_for_plan(cif_path)
        crystal = read_crystal(cif_path)
        crystal.calculate_structure_factors(k_max)
        crystal.sendepsic_symmetry = analyzer
        auto_range = None
        if isinstance(zone_axis_range, str) and zone_axis_range == "auto":
            probe = read_crystal(cif_path)
            probe.calculate_structure_factors(k_max)
            with _symmetry_of(analyzer):
                probe.orientation_plan(zone_axis_range=full_range, angle_step_zone_axis=angle_step_zone_axis,
                                       angle_step_in_plane=angle_step_in_plane, accel_voltage=beam_energy_kv * 1e3,
                                       calculate_correlation_array=False, CUDA=False)
                directions = int(probe.orientation_num_zones)
                if directions > MANY_DIRECTIONS:
                    warnings.warn("%s: its point group %s needs %d beam directions, so the search will be slow. A CIF with the "
                                  "structure's full symmetry needs fewer." % (os.path.basename(cif_path),
                                                                              analyzer.get_point_group_symbol(), directions))
                crystal.orientation_plan(zone_axis_range=full_range, angle_step_zone_axis=angle_step_zone_axis,
                                         angle_step_in_plane=angle_step_in_plane, accel_voltage=beam_energy_kv * 1e3, CUDA=gpu)
            auto_range = used_range = np.asarray(crystal.orientation_zone_axis_range, dtype=float)
        else:
            # the range the point group gives, without the correlation array (cheap)
            probe = read_crystal(cif_path)
            probe.calculate_structure_factors(k_max)
            with _symmetry_of(analyzer):
                probe.orientation_plan(zone_axis_range=full_range, angle_step_zone_axis=angle_step_zone_axis,
                                       angle_step_in_plane=angle_step_in_plane, accel_voltage=beam_energy_kv * 1e3,
                                       calculate_correlation_array=False, CUDA=False)
            auto_range = np.asarray(probe.orientation_zone_axis_range, dtype=float)
            if not _same_corners(zone_axis_range, auto_range):
                warnings.warn("%s: the typed zone_axis_range %s differs from the range of the CIF's point group (%s), %s. "
                              "The typed range is used." % (name, np.asarray(zone_axis_range).tolist(),
                                                            probe.pointgroup.get_point_group_symbol(),
                                                            np.round(auto_range, 3).tolist()))
            with _symmetry_of(analyzer):
                crystal.orientation_plan(zone_axis_range=np.asarray(zone_axis_range), angle_step_zone_axis=angle_step_zone_axis,
                                         angle_step_in_plane=angle_step_in_plane, accel_voltage=beam_energy_kv * 1e3, CUDA=gpu)
            used_range = np.asarray(crystal.orientation_zone_axis_range, dtype=float)
        crystals[name] = {"crystal": crystal, "point_group": crystal.pointgroup.get_point_group_symbol(),
                          "symmetry_from": symmetry_from, "directions": int(crystal.orientation_num_zones),
                          "zone_axis_range": used_range, "auto_zone_axis_range": auto_range}
    return crystals


def run_acom(patterns, q_pixel_size, crystals, beam_energy_kv, layout="list", r_pixel_size=1.0, r_pixel_units="area",
             window=None, window_width=300, threshold_mode="relative", disk_threshold=None, relative_to_peak=1,
             min_peak_spacing=10, origin=None, min_number_peaks=3, corr_range=(0, 5), gpu=False,
             probe_radius=3, probe_width=3, kernel_radii=(0.5, 5), max_num_peaks=20, corr_power=1.0, sigma=0,
             edge_boundary=2, subpixel="poly", upsample_factor=4, orientation_images=True):
    """ACOM (py4DSTEM disk detection and orientation matching) on diffraction patterns.

    patterns: (N, qy, qx) per-area patterns, or (Ry, Rx, qy, qx) for layout "scan".
    layout "list": every pattern is used (N x 1); "grid": the largest square grid, the rest
      dropped (the old notebooks' layout, kept to reproduce old results); "scan": a real scan.
    window: [top, bottom, left, right] on the detector; None centres a window of window_width
      pixels on the beam measured from the mean pattern.
    threshold_mode "relative": disks weaker than disk_threshold times the strongest diffracted disk
      of each pattern are dropped (relative_to_peak=1 skips the direct beam); "absolute": disks
      weaker than disk_threshold in pattern units are dropped (the old notebooks used 0.5 per area
      and 0.1 per scan). The default 0.1 (relative) was chosen on 16 Dec 2026 from a screen on
      the mg42267 ctrl and BA n = 2 patterns and the SS 100:0 patterns: it kept patterns at the
      20-disk cap to 1-2% while indexing 89-95% of them; it applies when disk_threshold is None.
      An absolute threshold must be given explicitly.
    origin "measured": each pattern's own measured beam position; "fit": a plane fitted to the
      measured positions across the scan (meaningful for a real scan). None: "measured" for the
      list and grid layouts, "fit" for "scan".
    crystals: from plan_crystals. beam_energy_kv is recorded with the result and must match the plans.
    """
    import py4DSTEM
    if disk_threshold is None:
        if threshold_mode != "relative":
            raise ValueError("threshold_mode 'absolute' needs disk_threshold, in pattern units.")
        disk_threshold = 0.1   # chosen 16 Dec 2026 from the threshold screen (see the docstring)
    patterns = np.asarray(patterns)
    if layout == "scan":
        if patterns.ndim != 4:
            raise ValueError("layout 'scan' needs patterns of shape (Ry, Rx, qy, qx).")
        n_patterns = patterns.shape[0] * patterns.shape[1]
        mean_pattern = patterns.mean(axis=(0, 1))
    else:
        if patterns.ndim != 3:
            raise ValueError("layouts 'list' and 'grid' need patterns of shape (N, qy, qx).")
        n_patterns = patterns.shape[0]
        mean_pattern = patterns.mean(axis=0)
    beam_center = measure_beam_center(mean_pattern)
    if window is None:
        window = centered_window(beam_center, window_width, mean_pattern.shape)
    top, bottom, left, right = window

    if layout == "list":
        cube = patterns[:, None, top:bottom, left:right]
        n_used = n_patterns
    elif layout == "grid":
        side = int(np.sqrt(n_patterns))
        n_used = side * side
        cube = patterns[:n_used].reshape(side, side, patterns.shape[1], patterns.shape[2])[:, :, top:bottom, left:right]
    elif layout == "scan":
        cube = patterns[:, :, top:bottom, left:right]
        n_used = n_patterns
    else:
        raise ValueError("layout must be 'list', 'grid' or 'scan'.")
    if origin is None:
        origin = "fit" if layout == "scan" else "measured"

    datacube = py4DSTEM.DataCube(np.ascontiguousarray(cube, dtype=np.float32))
    datacube.calibration.set_Q_pixel_size(q_pixel_size)
    datacube.calibration.set_Q_pixel_units("A^-1")
    datacube.calibration.set_R_pixel_size(r_pixel_size)
    datacube.calibration.set_R_pixel_units(r_pixel_units)

    probe = py4DSTEM.braggvectors.probe.Probe.generate_synthetic_probe(
        probe_radius, probe_width, (datacube.data.shape[-1], datacube.data.shape[-1]))
    kernel = probe.get_kernel(mode="sigmoid", radii=(probe_radius * kernel_radii[0], probe_radius * kernel_radii[1]),
                              bilinear=True)
    if threshold_mode == "relative":
        limits = dict(minAbsoluteIntensity=0, minRelativeIntensity=disk_threshold, relativeToPeak=relative_to_peak)
    elif threshold_mode == "absolute":
        limits = dict(minAbsoluteIntensity=disk_threshold, minRelativeIntensity=0)
    else:
        raise ValueError("threshold_mode must be 'relative' or 'absolute'.")
    bragg = datacube.find_Bragg_disks(template=kernel, corrPower=corr_power, sigma=sigma, edgeBoundary=edge_boundary,
                                      minPeakSpacing=min_peak_spacing, subpixel=subpixel, upsample_factor=upsample_factor,
                                      maxNumPeaks=max_num_peaks, CUDA=gpu, **limits)
    ry, rx = datacube.data.shape[:2]
    disks = np.array([[len(bragg.raw[i, j].data) for j in range(rx)] for i in range(ry)])

    qx0, qy0, _ = bragg.measure_origin()
    if origin == "fit":
        bragg.fit_origin(plot=False)
    elif origin == "measured":
        bragg.calibration.set_origin((qx0, qy0))
        bragg.calibrate()
    else:
        raise ValueError("origin must be 'measured' or 'fit'.")

    orientation_maps, image_orientations, ranges = {}, {}, {}
    for name, entry in crystals.items():
        crystal = entry["crystal"]
        orientation_maps[name] = crystal.match_orientations(bragg, num_matches_return=1, min_number_peaks=min_number_peaks,
                                                            progress_bar=False)
        if orientation_images:
            image_orientations[name] = crystal.plot_orientation_maps(orientation_maps[name], orientation_ind=0,
                                                                     corr_range=np.asarray(corr_range), camera_dist=10,
                                                                     show_axes=False)
            plt.close("all")
        ranges[name] = np.round(entry["zone_axis_range"], 4).tolist()

    settings = dict(layout=layout, n_patterns=int(n_patterns), n_used=int(n_used), window=[int(v) for v in window],
                    beam_center=[round(beam_center[0], 2), round(beam_center[1], 2)], threshold_mode=threshold_mode,
                    disk_threshold=disk_threshold, relative_to_peak=relative_to_peak if threshold_mode == "relative" else None,
                    min_peak_spacing=min_peak_spacing, max_num_peaks=max_num_peaks, origin=origin,
                    min_number_peaks=min_number_peaks, beam_energy_kv=beam_energy_kv, q_pixel_size=q_pixel_size,
                    zone_axis_ranges=ranges, point_groups={n: e["point_group"] for n, e in crystals.items()},
                    symmetry_from={n: e.get("symmetry_from", "all atoms") for n, e in crystals.items()})
    return {"orientation_maps": orientation_maps, "image_orientations": image_orientations,
            "disks_per_pattern": disks, "origin_measured": (qx0, qy0), "settings": settings}


def area_result_entries(name, signal, result):
    """The entries one per-area dataset adds to ACOM_result.pkl, keyed <name>_...: the orientation maps and
    images, the run settings, each pattern's pixel count (_num_pixel, the area weights), where each pattern
    came from (_source: scan, the file's position in its subfolder and the area's position in that file's
    area list) and the NMF fit that made the patterns (_fit_id; None for patterns saved before fit IDs).
    signal: the per-area patterns as saved by the radial notebook (<run>_2D_DP_sub_index_<i>_LV<j>_clustering);
    result: run_acom's output on them. The synthesis uses the sources to give each component its own areas'
    orientations, and the fit ID to refuse patterns from another fit."""
    md = signal.metadata

    def item(key):
        return md.get_item("Signal." + key) if md.has_item("Signal." + key) else None

    entries = {name + "_orientation_maps": result["orientation_maps"],
               name + "_image_orientation": result["image_orientations"],
               name + "_settings": result["settings"],
               name + "_fit_id": None if item("fit_id") is None else str(item("fit_id"))}
    if item("num_pixel") is not None:
        entries[name + "_num_pixel"] = np.asarray(item("num_pixel"))
    if item("source_scan") is not None:
        entries[name + "_source"] = dict(scan=str(item("source_scan")).split(","),
                                         file_index=np.asarray(item("source_file_index")),
                                         area=np.asarray(item("source_area")))
    return entries


def screen_disk_threshold(patterns, q_pixel_size, crystals, beam_energy_kv, values, **acom_kwargs):
    """For each candidate relative threshold: mean disks per pattern, the share of patterns indexed
    (correlation above 0) and the mean correlation, for every planned crystal. One row per value and crystal."""
    rows = []
    for value in values:
        result = run_acom(patterns, q_pixel_size, crystals, beam_energy_kv, threshold_mode="relative",
                          disk_threshold=value, orientation_images=False, **acom_kwargs)
        for name, om in result["orientation_maps"].items():
            corr = np.asarray(om.corr)[..., 0].ravel()
            rows.append(dict(threshold=value, crystal=name, disks_per_pattern=float(np.mean(result["disks_per_pattern"])),
                             at_disk_cap=float(np.mean(result["disks_per_pattern"] >= result["settings"]["max_num_peaks"])),
                             indexed_fraction=float(np.mean(corr > 0)), mean_correlation=float(np.mean(corr))))
    return rows


def paint_area_orientations(colors, source_file_index, source_area, single_phase, sub_index, lv, unindexed=None,
                            full_brightness=True):
    """Scan maps with each area painted in its pattern's orientation color.

    colors: (N, 3) RGB per pattern; source_file_index, source_area: per pattern, the file's position
    in its subfolder and the area's position in that file's area list (saved with the patterns).
    single_phase: the dict saved as <run>_single_phase.pkl. unindexed: optional (N,) bool; those
    areas are painted gray. full_brightness: py4DSTEM dims each color by its match correlation; this
    scales each color to full brightness so the hue alone shows the orientation.
    Returns one (Ry, Rx, 3) image per file of the subfolder."""
    colors = np.asarray(colors, dtype=float)
    if full_brightness:
        peak = colors.max(axis=1, keepdims=True)
        colors = np.where(peak > 0, colors / np.where(peak > 0, peak, 1.0), colors)
    key = 'sub_index_%d_LV%d' % (sub_index, lv)
    files = single_phase["pos_lv_pixel_split"][sub_index - 1]
    shapes = [np.asarray(single_phase["clustered_lv_split"][sub_index - 1][j][lv - 1]).shape for j in range(len(files))]
    images = [np.zeros(shape + (3,)) for shape in shapes]
    for k, (j, a) in enumerate(zip(source_file_index, source_area)):
        points = np.asarray(files[int(j)][key][int(a)])
        if points.size == 0:
            continue
        color = (0.5, 0.5, 0.5) if (unindexed is not None and unindexed[k]) else colors[k]
        images[int(j)][points[:, 0], points[:, 1]] = color
    return images


# ---------------------------------------------------------------------------
# Orientation summaries
# ---------------------------------------------------------------------------

def assign_rgb_colors(cluster_centers, mapping_style='orthorhombic'):
    """Assigns RGB numerical values to cluster centers based on proximity to standard poles."""
    if mapping_style == 'cubic':
        reference_poles = {
            '~[100]': {'vector': normalize([[1.0, 0.0, 0.0]], norm='l2')[0], 'rgb': [1.0, 0.0, 0.0]}, 
            '~[110]': {'vector': normalize([[1.0, 1.0, 0.0]], norm='l2')[0], 'rgb': [0.0, 1.0, 0.0]}, 
            '~[111]': {'vector': normalize([[1.0, 1.0, 1.0]], norm='l2')[0], 'rgb': [0.0, 0.0, 1.0]}  
        }
    else:
        reference_poles = {
            '~[100]': {'vector': np.array([1.0, 0.0, 0.0]), 'rgb': [1.0, 0.0, 0.0]}, 
            '~[010]': {'vector': np.array([0.0, 1.0, 0.0]), 'rgb': [0.0, 1.0, 0.0]}, 
            '~[001]': {'vector': np.array([0.0, 0.0, 1.0]), 'rgb': [0.0, 0.0, 1.0]}  
        }

    cluster_rgbs = []
    cluster_names = []
    
    for center in cluster_centers:
        best_rgb = [0.5, 0.5, 0.5] 
        best_name = 'Unknown'
        highest_similarity = -1
        
        for name, data in reference_poles.items():
            similarity = np.dot(center, data['vector'])
            if similarity > highest_similarity:
                highest_similarity = similarity
                best_rgb = data['rgb']
                best_name = name

        cluster_rgbs.append(best_rgb)
        cluster_names.append(best_name)
        
    return cluster_rgbs, cluster_names

def _shares(labels_grid, weights_grid=None):
    """Share (%) of each label, counting entries by weight when weights are given."""
    w = np.ones(labels_grid.shape) if weights_grid is None else np.asarray(weights_grid, dtype=float)
    total = w.sum()
    return lambda label: (w[labels_grid == label].sum() / total * 100) if total > 0 else 0.0


def plot_orientation_image(results, save_path=None):
    """Plots the final RGB image map, including black unindexed pixels."""
    rgb_image = results["rgb_image"]
    labels_grid = results["labels_grid"]
    
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=150)
    im = ax.imshow(rgb_image, origin='upper')
    
    legend_elements = []
    share = _shares(labels_grid, results.get("weights_grid"))
    
    # Plot the valid clusters
    if len(results["centers"]) > 0:
        for i in range(len(results["centers"])):
            c_rgb = results["cluster_rgbs"][i]
            c_name = results["cluster_names"][i]
            # share of the whole image (of the summed weights when weights are given)
            pct = share(i)
            legend_elements.append(Patch(
                facecolor=c_rgb, edgecolor='black', 
                label=f'{c_name} ({pct:.1f}%) ({results["centers"][i][0]:.2f}, {results["centers"][i][1]:.2f}, {results["centers"][i][2]:.2f})'
            ))
            
    # Calculate and plot the black (unindexed) pixels
    unindexed_pixels = np.sum(labels_grid == -1)
    if unindexed_pixels > 0:
        unindexed_pct = share(-1)
        threshold_val = results["threshold"]
        legend_elements.append(Patch(
            facecolor='black', edgecolor='gray', 
            label=f'Unindexed (<{threshold_val}) ({unindexed_pct:.1f}%)'
        ))
        
    ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.05, 0.5), title="Dominant Planes")
    ax.set_xlabel('X Scan (Pixels)')
    ax.set_ylabel('Y Scan (Pixels)')
    ax.set_title('ACOM Crystal Orientation Map')
    
    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def map_3d_orientations(hkl_map_3d, num_clusters=3, crystal_system='orthorhombic', color_style='orthorhombic', threshold=0.01,
                        weights=None):
    """
    Accepts 3D array of shape (Y, X, 3) representing orientation vectors.
    Filters noise, folds vectors by symmetry, runs K-Means clustering, and assigns RGB colors.
    weights: optional (Y, X) weights (e.g. each area's pixel count for per-area patterns); the
    clustering and the reported percentages then count each entry by its weight.
    """
    hkl_map_3d = np.array(hkl_map_3d)
    Y_height, X_width, _ = hkl_map_3d.shape
    total_pixels = Y_height * X_width
    
    # Flatten the 3D grid into a 2D list of shape (N, 3)
    flat_indices = hkl_map_3d.reshape(-1, 3)
    
    # 1. Threshold Masking
    magnitudes = np.linalg.norm(flat_indices, axis=1)
    valid_mask = magnitudes >= threshold
    valid_indices = flat_indices[valid_mask]
    
    if len(valid_indices) == 0:
        return {
            "rgb_image": np.zeros((Y_height, X_width, 3)),
            "labels_grid": np.full((Y_height, X_width), -1),
            "cluster_rgbs": [], "cluster_names": [], "centers": [], "threshold": threshold
        }

    # 2. Symmetry Folding
    if crystal_system.lower() == 'cubic':
        folded_indices = np.abs(valid_indices)
        folded_indices = np.sort(folded_indices, axis=1)[:, ::-1]
    elif crystal_system.lower() == 'tetragonal':
        folded_indices = np.abs(valid_indices)
        hk_sorted = np.sort(folded_indices[:, :2], axis=1)[:, ::-1]
        folded_indices = np.column_stack((hk_sorted, folded_indices[:, 2]))
    elif crystal_system.lower() == 'orthorhombic':
        folded_indices = np.abs(valid_indices)
    else:
        raise ValueError("Unsupported crystal system.")

    # 3. Normalize and Cluster
    normalized_vectors = normalize(folded_indices, norm='l2', axis=1)
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    flat_weights = None if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    valid_labels = kmeans.fit_predict(normalized_vectors,
                                      sample_weight=None if flat_weights is None else flat_weights[valid_mask])
    final_centers = normalize(kmeans.cluster_centers_, norm='l2', axis=1)
    
    rgbs, names = assign_rgb_colors(final_centers, mapping_style=color_style)
    
    # 4. Reconstruct the Full Image
    flat_pixel_colors = np.zeros((total_pixels, 3)) 
    flat_labels = np.full(total_pixels, -1)         
    
    valid_pixel_colors = np.array([rgbs[label] for label in valid_labels])
    flat_pixel_colors[valid_mask] = valid_pixel_colors
    flat_labels[valid_mask] = valid_labels
    
    rgb_image = flat_pixel_colors.reshape(Y_height, X_width, 3)
    labels_grid = flat_labels.reshape(Y_height, X_width)
    
    return {
        "rgb_image": rgb_image,
        "labels_grid": labels_grid,
        "cluster_rgbs": rgbs,
        "cluster_names": names,
        "centers": final_centers,
        "threshold": threshold,
        "weights_grid": None if flat_weights is None else flat_weights.reshape(Y_height, X_width)
    }


def acom_orientation_summary(pkl_path, crystal_system='cubic', num_clusters=3, threshold=0.1):
    """
    Loads ACOM result pickle file and clusters orientations to provide a Markdown summary report.
    """
    if not os.path.exists(pkl_path):
        return f"# ACOM Orientation Summary\n\n*Error: ACOM result file not found at `{pkl_path}`.*"
        
    with open(pkl_path, "rb") as f:
        result = pickle.load(f)
        
    report = []
    report.append("# ACOM Dominant Orientation Summary Report\n")
    report.append("*Pole names here come from clustering inverse-pole-figure colors, which mislabels poles "
                  "(a sorted color triplet is not a direction). For orientation statistics use "
                  "`texture.phase_texture` and `texture.texture_report`.*\n")
    report.append(f"- **Result File**: `{os.path.basename(pkl_path)}`")
    report.append(f"- **Crystal System**: `{crystal_system}`")
    report.append(f"- **Number of Clusters**: {num_clusters}")
    report.append(f"- **Intensity Threshold**: {threshold}\n")
    
    for key in result.keys():
        if "image_orientation" in key:
            dataset_name = key.replace("_image_orientation", "")
            report.append(f"## Dataset: `{dataset_name}`")
            # per-area results carry each area's pixel count: shares then count pixels, not areas
            weights = result.get(dataset_name + "_num_pixel")
            if dataset_name + "_settings" in result:
                st = result[dataset_name + "_settings"]
                report.append(f"- ACOM settings: layout `{st.get('layout')}` ({st.get('n_used')} of {st.get('n_patterns')} patterns used), "
                              f"window `{st.get('window')}` around the beam at `{st.get('beam_center')}`, "
                              f"{st.get('threshold_mode')} disk threshold `{st.get('disk_threshold')}`, origin `{st.get('origin')}`, "
                              f"{st.get('beam_energy_kv')} kV, zone-axis ranges `{st.get('zone_axis_ranges')}`")
            if weights is not None:
                report.append("- Shares are weighted by each area's pixel count.")
            
            for str_key in result[key].keys():
                dominant_orientation = result[key][str_key]
                report.append(f"### CIF Phase Structure: `{str_key}`")
                
                # dominant_orientation shape is (Y, X, 3, 2)
                # index 0 is out-of-plane, index 1 is in-plane
                out_of_plane = dominant_orientation[:, :, :, 0]
                in_plane = dominant_orientation[:, :, :, 1]
                
                for dir_name, dir_data in [("In-Plane", in_plane), ("Out-of-Plane", out_of_plane)]:
                    weights_grid = None if weights is None else np.asarray(weights, dtype=float).reshape(dir_data.shape[:2])
                    res = map_3d_orientations(dir_data, num_clusters=num_clusters, crystal_system=crystal_system, color_style=crystal_system,
                                              threshold=threshold, weights=weights_grid)
                    share = _shares(res["labels_grid"], weights_grid)
                    
                    report.append(f"#### {dir_name} Direction:")
                    centers = res["centers"]
                    names = res["cluster_names"]
                    labels_grid = res["labels_grid"]
                    total_pixels = labels_grid.size
                    
                    if len(centers) == 0:
                        report.append("- *No pixels passed the intensity threshold.*")
                        continue
                        
                    for c_idx in range(len(centers)):
                        pct = share(c_idx)
                        c_vec = centers[c_idx]
                        c_vec_str = f"[{c_vec[0]:.2f}, {c_vec[1]:.2f}, {c_vec[2]:.2f}]"
                        report.append(f"- **Cluster {c_idx+1}**: Pole `{names[c_idx]}` (Center Vector: `{c_vec_str}`) - **{pct:.1f}%** area")
                    
                    unindexed_pixels = np.sum(labels_grid == -1)
                    if unindexed_pixels > 0:
                        unindexed_pct = share(-1)
                        report.append(f"- **Unindexed (Noise/Void)**: **{unindexed_pct:.1f}%**")
                    report.append("")
            report.append("---")
            
    return "\n".join(report)
