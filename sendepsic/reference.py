"""The Au cross-grating reference: which measured pixel size each scan's q-axis carries.

The ePSIC processing measures the reciprocal pixel size of each session on an Au cross-grating scan
and writes it to <scan>_CL_<length>cm.json next to that scan, with the key
"reciprocal_space_pix(1/A)" (1/Å per detector pixel) and "nominal_camera_length(m)". The sample
profiles take their q step from it. This module reads those files and matches each loaded scan's
q step to them, so a run records which Au scan calibrated each file, how far the file is from it,
and how far the session's Au scans at one camera length are from each other (the calibration's
own spread). A file further than the tolerance from every Au scan is named in a warning.
"""
import glob
import json
import os

import numpy as np

STEP_KEY = "reciprocal_space_pix(1/A)"
LENGTH_KEY = "nominal_camera_length(m)"


def read_au_references(paths):
    """Au calibration files from a path or a list of paths: each a .json file or a folder searched
    (with its subfolders) for .json files that carry the reciprocal pixel size. Returns a list of
    {"file", "step", "camera_length"} sorted by file; raises when a path holds none."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    refs = []
    for path in paths:
        path = os.fspath(path)
        if os.path.isdir(path):
            files = sorted(glob.glob(os.path.join(path, "**", "*.json"), recursive=True))
        elif os.path.isfile(path):
            files = [path]
        else:
            raise FileNotFoundError("Au reference %s does not exist" % path)
        found = []
        for f in files:
            try:
                with open(f) as fh:
                    content = json.load(fh)
            except (OSError, ValueError):
                continue
            if isinstance(content, dict) and STEP_KEY in content:
                length = content.get(LENGTH_KEY)
                found.append({"file": f, "step": float(content[STEP_KEY]),
                              "camera_length": None if length is None else float(length)})
        if not found:
            raise ValueError("No Au calibration file (a .json with %r) in %s" % (STEP_KEY, path))
        refs.extend(found)
    return sorted(refs, key=lambda r: r["file"])


def reference_spread(refs):
    """Per nominal camera length: the relative spread (max - min) / mean of the Au scans' steps, and
    how many scans it rests on."""
    out = {}
    for length in sorted({r["camera_length"] for r in refs}, key=lambda v: (v is None, v)):
        steps = np.array([r["step"] for r in refs if r["camera_length"] == length])
        out[length] = {"scans": int(len(steps)),
                       "spread": float((steps.max() - steps.min()) / steps.mean()) if len(steps) > 1 else None}
    return out


def match_reference(step, refs):
    """The Au scan whose step is closest to a file's q step: (reference, relative difference
    (file - reference) / reference)."""
    best = min(refs, key=lambda r: abs(step - r["step"]) / r["step"])
    return best, float((step - best["step"]) / best["step"])


AU_LATTICE = 4.0782   # Å, the cubic cell of gold (fcc)


def au_ring_positions(q_max, q_min=0.0):
    """q (1/Å, 1/d) of gold's rings up to q_max: fcc reflections (h, k, l all even or all odd)."""
    n_max = int(np.ceil(q_max * AU_LATTICE)) + 1
    out = set()
    for h in range(n_max + 1):
        for k in range(h + 1):
            for l in range(k + 1):
                if (h, k, l) == (0, 0, 0) or len({h % 2, k % 2, l % 2}) != 1:
                    continue
                q = np.sqrt(h * h + k * k + l * l) / AU_LATTICE
                if q_min <= q <= q_max:
                    out.add(round(float(q), 6))
    return sorted(out)


def _au_data(json_file):
    """The 4-D (or 3-D, frames) data set of an Au calibration scan next to its CL json: (path, dataset)."""
    folder = os.path.dirname(os.path.abspath(json_file))
    stamp = os.path.basename(json_file).split("_CL_")[0]
    for name, key in ((stamp + "_data.hdf5", "Experiments/__unnamed__/data"), (stamp + ".hdf", "data/frames")):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path, key
    raise FileNotFoundError("No Au scan data next to %s (looked for %s_data.hdf5 and %s.hdf)" % (json_file, stamp, stamp))


def au_mean_pattern(json_file):
    """Mean diffraction pattern of the Au scan next to a CL json (read frame block by frame block)."""
    import h5py
    try:
        import hdf5plugin  # noqa: F401  (registers the compression filters the ePSIC files use)
    except ImportError:
        pass
    path, key = _au_data(json_file)
    with h5py.File(path, "r") as f:
        ds = f[key]
        frames = ds.shape[:-2]
        flat = int(np.prod(frames))
        acc = np.zeros(ds.shape[-2:], dtype=np.float64)
        if ds.ndim == 4:
            for i in range(0, ds.shape[0], 4):
                acc += ds[i:i + 4].sum(axis=(0, 1), dtype=np.float64)
        else:
            for i in range(0, ds.shape[0], 64):
                acc += ds[i:i + 64].sum(axis=0, dtype=np.float64)
    return acc / flat, path


def au_ring_width(json_file, q_range=(0.3, 1.0), scale_range=0.03, group_gap=0.1, margin=0.08):
    """The instrument's ring width from a session's Au cross-grating scan.

    The radial profile (the median of each ring of pixels, half a pixel wide) of the scan's mean pattern is
    taken about the ellipse the ePSIC processing fitted (p_ellipse in the CL json, py4DSTEM's convention:
    x0, y0 along the first and second array axes, semi-axes a, b, tilt theta; q = elliptical radius x
    sqrt(a b) x the json's reciprocal pixel size). Gold's rings in q_range are fitted in groups (rings
    closer than group_gap, 1/Å, together, over the group's span plus margin on each side): one Gaussian per
    ring on a straight background, the rings of a group sharing one width and one scale of their positions
    (a calibration error stretches every ring alike; within +-scale_range). Rings that overlap are thus
    measured together. A group counts when its rings stand at least five times the profile's noise above
    the background and its width is at least one detector pixel. Returns {"file", "data", "camera_length",
    "step", "rings": [{"q_expected" (the group's rings), "q_found", "width", "height_over_noise"}], "width":
    the median full width at half maximum over the groups (1/Å)}."""
    from scipy import ndimage
    from scipy.optimize import curve_fit
    with open(json_file) as fh:
        meta = json.load(fh)
    if "p_ellipse" not in meta:
        raise ValueError("%s has no p_ellipse (the ring fit)" % json_file)
    step = float(meta[STEP_KEY])
    x0, y0, a, b, theta = [float(v) for v in meta["p_ellipse"]]
    mean, data_path = au_mean_pattern(json_file)
    X, Y = np.meshgrid(np.arange(mean.shape[0]), np.arange(mean.shape[1]), indexing="ij")
    dx, dy = X - x0, Y - y0
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = dx * np.sin(theta) - dy * np.cos(theta)
    q = np.sqrt((u / a) ** 2 + (v / b) ** 2) * np.sqrt(a * b) * step
    bin_width = step / 2
    index = np.floor(q / bin_width).astype(int)
    bins = np.unique(index)
    # the median of each ring of pixels, so single bright pixels do not make rings
    profile = np.asarray(ndimage.median(mean, labels=index, index=bins), dtype=float)
    centers = (bins + 0.5) * bin_width
    inside = (centers >= q_range[0] - margin) & (centers <= q_range[1] + margin)
    d2 = np.diff(profile[inside], 2)
    noise = float(np.median(np.abs(d2)) / (0.6745 * np.sqrt(6))) if len(d2) else 0.0
    groups, current = [], []
    for q_e in au_ring_positions(q_range[1], q_range[0]):
        if current and q_e - current[-1] > group_gap:
            groups.append(current)
            current = []
        current.append(q_e)
    if current:
        groups.append(current)
    fwhm = 2 * np.sqrt(2 * np.log(2))
    rings = []
    for group in groups:
        sel = (centers >= group[0] - margin) & (centers <= group[-1] + margin)
        qq, yy = centers[sel], profile[sel]
        n = len(group)
        if len(qq) < n + 6:
            continue
        g = np.asarray(group)

        def model(x, c0, c1, scale, sigma, *heights):
            out = c0 + c1 * (x - qq[0])
            for h, q_e in zip(heights, g):
                out = out + h * np.exp(-0.5 * ((x - scale * q_e) / sigma) ** 2)
            return out

        base = float(np.min(yy))
        p0 = [base, 0.0, 1.0, 2 * step] + [max(float(np.interp(q_e, qq, yy)) - base, 0.0) for q_e in group]
        lo = [-np.inf, -np.inf, 1 - scale_range, step / 2] + [0.0] * n
        hi = [np.inf, np.inf, 1 + scale_range, 0.1] + [np.inf] * n
        try:
            p, _ = curve_fit(model, qq, yy, p0=p0, bounds=(lo, hi), maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        scale, sigma, heights = p[2], p[3], np.asarray(p[4:])
        width = fwhm * sigma
        if (noise > 0 and heights.max() < 5 * noise) or width < step:
            continue
        rings.append({"q_expected": [float(q_e) for q_e in group], "q_found": [float(scale * q_e) for q_e in group],
                      "width": float(width), "height_over_noise": float(heights.max() / noise) if noise else np.inf})
    if not rings:
        raise ValueError("No gold ring found in %s between %s 1/Å" % (data_path, list(q_range)))
    length = meta.get(LENGTH_KEY)
    return {"file": json_file, "data": data_path, "camera_length": None if length is None else float(length),
            "step": step, "rings": rings, "width": float(np.median([r["width"] for r in rings]))}
