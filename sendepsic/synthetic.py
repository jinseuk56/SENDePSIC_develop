"""Synthetic scans with planted phases, for testing what the analysis guarantees.

Each planted phase is a simple cubic lattice (one atom per cell), whose rings sit at
|g| = sqrt(h^2 + k^2 + l^2) / a. A scan is divided into blob-like regions with exactly the
planted area fractions: each phase's pixels show its rings on a broad diffuse hump, the remaining
pixels ("none") the hump only. Two more kinds of region can be planted: a mixture, where phases
overlap along the beam (each phase's rings at its weight), and "vacuum", a low-count region with a
faint hump. A scan can be written with a wrong q step (a calibration error), and an Au
cross-grating calibration file can be written in the form the ePSIC processing writes. The files are
written in the layout the loader reads:
<root>/<subfolder>/<datetime>/<datetime>_azimuthal_var.hspy, _azimuthal_mean.hspy and
_azimuthal_data_centre.png, with the q step and scan step in the axes. Matching CIF files
can be written too, so phase matching sees the same lattices.
"""
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter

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
    pixels are ranked by a smoothed random field and handed out in that order."""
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


def write_scan(folder, datetime, labels, phases, q, scale=1.0, noise=0.02, rng=None, scan_step=6.25, mixtures=None,
               file_step=None):
    """Write one planted scan. phases: {name: lattice parameter a}; mixtures: {label: {phase: weight}}
    for regions where phases overlap along the beam; the label "vacuum" plants a low-count region.
    scale multiplies the intensity (thickness or dose). noise is the Gaussian noise SD as a fraction
    of the brightest profile at scale 1; it grows with the square root of the scale, as counting noise
    does, so a brighter scan is relatively less noisy. file_step: the q step written in the files when it
    should differ from the true one (q[1] - q[0]), as in a wrongly calibrated scan."""
    import hyperspy.api as hs
    import matplotlib.pyplot as plt
    rng = rng or np.random.default_rng()
    os.makedirs(folder, exist_ok=True)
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
    peak = float(data.max())
    data = (scale * data + noise * peak * np.sqrt(scale) * rng.normal(size=data.shape)).clip(min=0)
    level = np.where(labels == "vacuum", VACUUM_LEVEL, 1.0)[..., None]
    for kind, values in (("var", data), ("mean", 2.0 * data + scale * 0.1 * level)):
        sig = hs.signals.Signal1D(values.astype(np.float32))
        sig.axes_manager[-1].scale = float(q[1] - q[0]) if file_step is None else float(file_step)
        sig.axes_manager[-1].units = "1/Å"
        for ax in sig.axes_manager.navigation_axes:
            ax.scale, ax.units = scan_step, "nm"
        sig.save(os.path.join(folder, "%s_azimuthal_%s.hspy" % (datetime, kind)), overwrite=True)
    plt.imsave(os.path.join(folder, "%s_azimuthal_data_centre.png" % datetime), np.zeros((4, 4)))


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
