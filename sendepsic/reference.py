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
