"""Synthetic scans with planted phases, for testing what the analysis guarantees.

Each planted phase is a simple cubic lattice (one atom per cell), whose rings sit at
|g| = sqrt(h^2 + k^2 + l^2) / a. A scan is divided into blob-like regions with exactly the
planted area fractions: each phase's pixels show its rings on a broad diffuse hump, the remaining
pixels ("none") the hump only. Two more kinds of region can be planted: a mixture, where phases
overlap along the beam (each phase's rings at its weight), and "vacuum", a low-count region with a
faint hump. A scan can be written with a wrong q step (a calibration error), and an Au
cross-grating calibration file, or a whole Au scan with gold's rings drawn about a known ellipse at a
known width, can be written in the form the ePSIC processing writes. A scan can also be made of grains of real
structures (write_grain_scan): each grain has one random orientation and shows only the few reflections that orientation
allows, and the electrons are counted. Its structures can differ from the CIFs the analysis is given. The files are
written in the layout the loader reads:
<root>/<subfolder>/<datetime>/<datetime>_azimuthal_var.hspy, _azimuthal_mean.hspy and
_azimuthal_data_centre.png, with the q step and scan step in the axes. Matching CIF files
can be written too, so phase matching sees the same lattices.
"""
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter, label as connected_regions

# h^2 + k^2 + l^2 values a simple cubic lattice has (7, 15 and 23 cannot be written as a sum of three squares)
_SIMPLE_CUBIC_N = [n for n in range(1, 40) if any(h * h + k * k + l * l == n for h in range(7) for k in range(7) for l in range(7))]


def ring_positions(a, q_max):
    """Ring positions (1/Å) of a simple cubic lattice with cell a (Å), up to q_max."""
    return [np.sqrt(n) / a for n in _SIMPLE_CUBIC_N if np.sqrt(n) / a <= q_max]


def phase_profile(q, a, width=0.006):
    """A planted phase's radial profile: Gaussian rings at its positions, weaker at higher q."""
    profile = np.zeros_like(q, dtype=float)
    for k, g in enumerate(ring_positions(a, q[-1] + 3 * width)):
        profile += np.exp(-0.5 * ((q - g) / width) ** 2) / (1.0 + 0.3 * k)
    return profile


def diffuse_profile(q, center=0.32, width=0.09):
    """The broad hump of pixels without a planted phase."""
    return 0.25 * np.exp(-0.5 * ((q - center) / width) ** 2)


def label_map(shape, fractions, rng, smooth=2.5):
    """Regions with exactly the given area fractions ({name: fraction}; the rest is "none"), as blobs:
    pixels are ranked by a smoothed random field and handed out in that order. smooth (pixels) sets the blobs' size."""
    field = gaussian_filter(rng.normal(size=shape), smooth).ravel()
    order = np.argsort(field)
    labels = np.full(field.size, "none", dtype=object)
    start = 0
    for name, fraction in fractions.items():
        n = int(round(fraction * field.size))
        labels[order[start:start + n]] = name
        start += n
    return labels.reshape(shape)


VACUUM_LEVEL = 0.05   # a vacuum pixel's hump and baseline, relative to the other pixels'


def _save_profiles(folder, datetime, var, mean, step, scan_step):
    """One scan's profile files in the layout the loader reads."""
    import hyperspy.api as hs
    import matplotlib.pyplot as plt
    os.makedirs(folder, exist_ok=True)
    for kind, values in (("var", var), ("mean", mean)):
        sig = hs.signals.Signal1D(values.astype(np.float32))
        sig.axes_manager[-1].scale = float(step)
        sig.axes_manager[-1].units = "1/Å"
        for ax in sig.axes_manager.navigation_axes:
            ax.scale, ax.units = scan_step, "nm"
        sig.save(os.path.join(folder, "%s_azimuthal_%s.hspy" % (datetime, kind)), overwrite=True)
    plt.imsave(os.path.join(folder, "%s_azimuthal_data_centre.png" % datetime), np.zeros((4, 4)))


def write_scan(folder, datetime, labels, phases, q, scale=1.0, noise=0.02, rng=None, scan_step=6.25, mixtures=None,
               file_step=None, grain_spread=0.0):
    """Write one planted scan. phases: {name: lattice parameter a}; mixtures: {label: {phase: weight}}
    for regions where phases overlap along the beam; the label "vacuum" plants a low-count region.
    scale multiplies the intensity (thickness or dose). noise is the Gaussian noise SD as a fraction
    of the brightest profile at scale 1; it grows with the square root of the scale, as counting noise
    does, so a brighter scan is relatively less noisy. file_step: the q step written in the files when it
    should differ from the true one (q[1] - q[0]), as in a wrongly calibrated scan. grain_spread: above 0, every
    grain (connected region of a phase) shows the phase's rings at its own heights, as grains of different orientation
    do: each ring times a random factor of mean 1 and this SD. Returns the scan's profiles without the noise."""
    rng = rng or np.random.default_rng()
    profiles = {name: phase_profile(q, a) for name, a in phases.items()}
    profiles["none"] = np.zeros_like(q)
    for name, weights in (mixtures or {}).items():
        profiles[name] = sum(w * phase_profile(q, phases[ph]) for ph, w in weights.items())
    diffuse = diffuse_profile(q)
    unknown = set(np.unique(labels)) - set(profiles) - {"vacuum"}
    if unknown:
        raise ValueError("labels without a profile: %s" % sorted(unknown))
    data = np.empty(labels.shape + (len(q),), dtype=np.float32)
    for name, prof in profiles.items():
        data[labels == name] = prof + diffuse
    data[labels == "vacuum"] = VACUUM_LEVEL * diffuse
    peak = float(data.max())           # before the grains' own ring heights, so that the noise is the same in every scan
    for name in phases if grain_spread else ():
        grains, count = connected_regions(labels == name)
        rings = np.array(ring_positions(phases[name], q[-1] + 0.02))
        nearest = np.argmin(np.abs(q[:, None] - rings[None, :]), axis=1)      # the ring each channel belongs to
        height = rng.gamma(1 / grain_spread**2, grain_spread**2, size=(count + 1, len(rings)))
        data[labels == name] = diffuse + (profiles[name] * height[:, nearest])[grains[labels == name]]
    clean = scale * data
    data = (scale * data + noise * peak * np.sqrt(scale) * rng.normal(size=data.shape)).clip(min=0)
    level = np.where(labels == "vacuum", VACUUM_LEVEL, 1.0)[..., None]
    _save_profiles(folder, datetime, data, 2.0 * data + scale * 0.1 * level, q[1] - q[0] if file_step is None else file_step,
                   scan_step)
    return clean


# --- scans made of grains of real structures ---

ELECTRON_WAVELENGTH = 0.0197   # Å, 300 kV

# (cell a, b, c in Å and alpha, beta, gamma in degrees; atoms as (element, x, y, z)). Cr stands for formamidinium: one
# atom with the molecule's 24 electrons at the cell's center
CUBIC_FAPBI3 = ((6.36, 6.36, 6.36, 90, 90, 90),
                (("Pb", 0, 0, 0), ("I", 0.5, 0, 0), ("I", 0, 0.5, 0), ("I", 0, 0, 0.5), ("Cr", 0.5, 0.5, 0.5)))
PBI2_2H = ((4.557, 4.557, 6.979, 90, 90, 120), (("Pb", 0, 0, 0), ("I", 1 / 3, 2 / 3, 0.2675), ("I", 2 / 3, 1 / 3, 0.7325)))


# PbI2 3R: the same layers, each shifted against the last, three to a cell
PBI2_3R = ((4.557, 4.557, 20.937, 90, 90, 120),
           tuple((el, (x + u) % 1, (y + v) % 1, (z + w) % 1) for u, v, w in ((0, 0, 0), (2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3))
                 for el, x, y, z in (("Pb", 0, 0, 0), ("I", 1 / 3, 2 / 3, 0.2675 / 3), ("I", 2 / 3, 1 / 3, -0.2675 / 3))))


def altered(structure, q_factor=1.0, shape=1.0, moved=0.0, seed=0):
    """A structure that differs from its CIF: every ring at q_factor times its place (the cell 1 / q_factor as large), the
    cell stretched along c to shape times its c/a at the same volume, and every atom but the first moved by `moved` of the
    cell in a random direction (the rings keep their places and change their strengths)."""
    (a, b, c, *angles), atoms = structure
    cell = (a / q_factor / shape ** (1 / 3), b / q_factor / shape ** (1 / 3), c / q_factor * shape ** (2 / 3), *angles)
    if moved:
        step = np.random.default_rng(seed).normal(size=(len(atoms), 3))
        step *= moved / np.linalg.norm(step, axis=1, keepdims=True)
        step[0] = 0
        atoms = tuple((atom[0], *(np.array(atom[1:]) + d)) for atom, d in zip(atoms, step))
    return cell, atoms


def reflections(structure, q_max):
    """A structure's reflections up to q_max (1/Å), as py4DSTEM computes them: their vectors (3 x N) and intensities."""
    from py4DSTEM.process.diffraction import Crystal
    from pymatgen.core import Element
    cell, atoms = structure
    crystal = Crystal(np.array([atom[1:] for atom in atoms], dtype=float), np.array([Element(atom[0]).Z for atom in atoms]),
                      np.array(cell, dtype=float))
    crystal.calculate_structure_factors(q_max)
    keep = crystal.g_vec_leng > 1e-6
    return np.array(crystal.g_vec_all)[:, keep], np.array(crystal.struct_factors_int)[keep]


def grain_map(shape, fractions, grain_size, rng):
    """Grains as the cells nearest to random seeds, about grain_size pixels across, handed out to the phases until each has
    its area fraction ({name: fraction}, met within about a grain; the rest is "none"). Returns (labels, grain numbers)."""
    from scipy.spatial import cKDTree
    count = max(int(round(shape[0] * shape[1] / grain_size ** 2)), 1)
    seeds = rng.uniform(0, 1, size=(count, 2)) * np.array(shape)
    pixels = np.stack(np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij"), axis=-1) + 0.5
    grains = cKDTree(seeds).query(pixels.reshape(-1, 2))[1].reshape(shape)
    size, names = np.bincount(grains.ravel(), minlength=count), np.full(count, "none", dtype=object)
    free = list(rng.permutation(count))
    for name, fraction in fractions.items():
        left = fraction * grains.size
        while free and left > 0.5 * size[free[0]]:
            left -= size[free[0]]
            names[free.pop(0)] = name
    return names[grains], grains


def write_grain_scan(folder, datetime, labels, grains, phases, q, counts=800, crystal_share=0.4, spot_sigma=0.017,
                     excitation_width=0.01, angles=90, rng=None, scan_step=6.25):
    """Write one scan made of grains (grain_map). phases: {name: (vectors, intensities)} (reflections). Every grain gets one
    random orientation. A reflection shows by how far it lies from the Ewald sphere (single scattering, a Gaussian of SD
    excitation_width in 1/Å), so a grain shows a few spots, not rings. counts: electrons expected per pattern in the
    channels of q (the real ctrl films hold about 750 to 870 between 0.14 and 0.60 1/Å); crystal_share: the part of them
    in the spots of an average grain, the rest lies on the diffuse hump; spot_sigma: a spot's Gaussian SD in 1/Å (0.017
    gives rings about as wide as the ctrl films': a full width of 0.031 1/Å in the variance profiles, 0.039 in the mean). Every pattern is counted (Poisson noise) in
    `angles` angular bins, and the profiles are the mean and the variance over the angle, as py4DSTEM makes them."""
    from scipy.spatial.transform import Rotation
    rng = rng or np.random.default_rng()
    step, turn = q[1] - q[0], 2 * np.pi / angles
    area = np.maximum(q / step, 0.5) * turn                 # detector pixels in one angular bin of each channel
    phi = turn * (np.arange(angles) + 0.5)
    hump = np.tile(diffuse_profile(q), (angles, 1)) * area
    hump /= hump.sum()
    patterns = np.zeros((int(grains.max()) + 1, angles, len(q)))
    for name, (vectors, strength) in phases.items():
        mine = np.unique(grains[labels == name])
        for g in mine:
            v = Rotation.from_quat(rng.normal(size=4)).as_matrix() @ vectors      # a random orientation
            length = np.linalg.norm(v, axis=0)
            off = v[2] + 0.5 * ELECTRON_WAVELENGTH * length ** 2
            shown = strength * np.exp(-0.5 * (off / excitation_width) ** 2)
            use = shown > 1e-4 * strength.max()
            # each spot as a round Gaussian on the detector, read in angular bins: a broad ring then sits a little inside
            # its reflection (by about spot_sigma^2 / 2q in the mean and half of that in the variance), as in real profiles
            turned = np.cos(phi[:, None] - np.arctan2(v[1], v[0])[use])
            for k, (g0, height) in enumerate(zip(length[use], shown[use])):
                patterns[g] += height * area * np.exp(-0.5 * (q ** 2 + g0 ** 2 - 2 * q * g0 * turned[:, k, None]) / spot_sigma ** 2)
        if len(mine):
            patterns[mine] *= crystal_share / patterns[mine].sum(axis=(1, 2)).mean()
    share = np.where(np.isin(np.arange(len(patterns)), grains[labels != "none"]), 1 - crystal_share, 1.0)
    patterns = counts * (patterns + share[:, None, None] * hump)
    var, mean = np.empty(labels.shape + (len(q),), dtype=np.float32), np.empty(labels.shape + (len(q),), dtype=np.float32)
    for row in range(labels.shape[0]):
        seen = rng.poisson(patterns[grains[row]]) / area
        mean[row], var[row] = seen.mean(axis=1), seen.var(axis=1)
    _save_profiles(folder, datetime, var, mean, step, scan_step)


def write_cif(path, structure):
    """A structure ((cell), (atoms)) as a CIF without symmetry (P 1)."""
    cell, atoms = structure
    lines = ["data_%s" % os.path.splitext(os.path.basename(path))[0].replace(" ", "_"), "_symmetry_space_group_name_H-M   'P 1'",
             "_symmetry_Int_Tables_number   1"]
    lines += ["_cell_%s   %.5f" % (key, value) for key, value in
              zip(("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"), cell)]
    lines += ["loop_", "_symmetry_equiv_pos_as_xyz", "  'x, y, z'", "loop_", "_atom_site_label", "_atom_site_type_symbol",
              "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_occupancy"]
    lines += ["  %s%d  %s  %.6f  %.6f  %.6f  1" % (atom[0], n + 1, atom[0], *atom[1:]) for n, atom in enumerate(atoms)]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def write_sample(root, subfolder, datetimes, fractions, phases, q, scale=1.0, shape=(32, 32), seed=0, mixtures=None):
    """Write the scans of one sample, each in a different layout. fractions: one {label: fraction}
    for every scan, or a list with one per scan (scans of a sample differ, as real ones do).
    Returns {datetime: label map}."""
    rng = np.random.default_rng(seed)
    per_scan = fractions if isinstance(fractions, (list, tuple)) else [fractions] * len(datetimes)
    if len(per_scan) != len(datetimes):
        raise ValueError("%d fraction sets for %d scans" % (len(per_scan), len(datetimes)))
    maps = {}
    for dt, frac in zip(datetimes, per_scan):
        labels = label_map(shape, frac, rng)
        write_scan(os.path.join(root, subfolder, dt), dt, labels, phases, q, scale=scale, rng=rng, mixtures=mixtures)
        maps[dt] = labels
    return maps


def write_au_reference(folder, datetime, step, camera_length=0.2):
    """An Au cross-grating calibration file as the ePSIC processing writes it:
    <folder>/<datetime>/<datetime>_CL_<cm>cm.json with the reciprocal pixel size (1/Å) and the nominal
    camera length (m). Returns its path."""
    out = os.path.join(folder, datetime)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "%s_CL_%dcm.json" % (datetime, round(100 * camera_length)))
    with open(path, "w") as f:
        json.dump({"reciprocal_space_pix(1/A)": float(step), "nominal_camera_length(m)": float(camera_length)}, f)
    return path


def write_au_scan(folder, datetime, step, ring_width, p_ellipse=(80.0, 79.0, 62.0, 58.0, 0.5), camera_length=0.2,
                  size=160, scan=(4, 4), seed=0):
    """An Au cross-grating scan as the ePSIC processing leaves it: <folder>/<datetime>/<datetime>_data.hdf5
    (frames at Experiments/__unnamed__/data, scan x scan x size x size) and <datetime>_CL_<cm>cm.json with
    the reciprocal pixel size, the camera length and p_ellipse (x0, y0, a, b, theta). The pattern has gold's
    rings, each a Gaussian of full width ring_width (1/Å) in q, drawn with py4DSTEM's forward ellipse map
    (x = x0 + a r cos(phi) cos(theta) + b r sin(phi) sin(theta), y = y0 + a r cos(phi) sin(theta) - b r
    sin(phi) cos(theta), q = r sqrt(a b) step), on a falling background, with counting noise. Returns the
    json path."""
    import h5py
    from .reference import au_ring_positions
    x0, y0, a, b, theta = [float(v) for v in p_ellipse]
    scale = np.sqrt(a * b) * step
    sigma = ring_width / (2 * np.sqrt(2 * np.log(2)))
    image = np.zeros((size, size))
    phi = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    for q0 in au_ring_positions(size * step * 1.5):
        rq = np.linspace(q0 - 4 * sigma, q0 + 4 * sigma, 161)
        for qr in rq[rq > 0]:
            r = qr / scale
            weight = np.exp(-0.5 * ((qr - q0) / sigma) ** 2) * r      # ring density times the area element
            x = x0 + a * r * np.cos(phi) * np.cos(theta) + b * r * np.sin(phi) * np.sin(theta)
            y = y0 + a * r * np.cos(phi) * np.sin(theta) - b * r * np.sin(phi) * np.cos(theta)
            ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
            ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
            np.add.at(image, (ix[ok], iy[ok]), weight)
    density = np.zeros_like(image)
    norm = np.zeros_like(image)
    # the same splatting with unit weight gives the area each pixel received, so the image is a density
    for q0 in au_ring_positions(size * step * 1.5):
        rq = np.linspace(q0 - 4 * sigma, q0 + 4 * sigma, 161)
        for qr in rq[rq > 0]:
            r = qr / scale
            x = x0 + a * r * np.cos(phi) * np.cos(theta) + b * r * np.sin(phi) * np.sin(theta)
            y = y0 + a * r * np.cos(phi) * np.sin(theta) - b * r * np.sin(phi) * np.cos(theta)
            ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
            ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
            np.add.at(norm, (ix[ok], iy[ok]), r)
    density[norm > 0] = image[norm > 0] / norm[norm > 0]
    X, Y = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    background = 100.0 * np.exp(-np.hypot(X - x0, Y - y0) * step / 0.3)
    mean = background + 80.0 * density
    rng = np.random.default_rng(seed)
    frames = rng.poisson(np.broadcast_to(mean, tuple(scan) + mean.shape)).astype(np.uint16)
    out = os.path.join(folder, datetime)
    os.makedirs(out, exist_ok=True)
    with h5py.File(os.path.join(out, datetime + "_data.hdf5"), "w") as f:
        f.create_dataset("Experiments/__unnamed__/data", data=frames)
    path = os.path.join(out, "%s_CL_%dcm.json" % (datetime, round(100 * camera_length)))
    with open(path, "w") as f:
        json.dump({"reciprocal_space_pix(1/A)": float(step), "p_ellipse": [x0, y0, a, b, theta],
                   "nominal_camera_length(m)": float(camera_length)}, f)
    return path


def write_cubic_cif(path, a, element="Pb"):
    """A simple cubic CIF (Pm-3m, one atom at the origin) with cell a, matching phase_profile."""
    name = os.path.splitext(os.path.basename(path))[0]
    lines = ["data_%s" % name, "_symmetry_space_group_name_H-M   'P m -3 m'", "_symmetry_Int_Tables_number   221",
             "_cell_length_a   %.4f" % a, "_cell_length_b   %.4f" % a, "_cell_length_c   %.4f" % a,
             "_cell_angle_alpha   90", "_cell_angle_beta   90", "_cell_angle_gamma   90",
             "loop_", "_symmetry_equiv_pos_as_xyz", "  'x, y, z'",
             "loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y",
             "_atom_site_fract_z", "_atom_site_occupancy", "  %s1  %s  0.0  0.0  0.0  1" % (element, element)]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path
