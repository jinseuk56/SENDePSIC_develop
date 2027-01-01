"""Run folders and run records.

Every analysis run writes its outputs into its own folder, named by the run's timestamp, so a
later run never overwrites an earlier one. The folder holds run_record.json: the inputs, every
setting of every recorded step (as called, plus values resolved inside, such as drawn seeds),
the package's git commit and the versions of the libraries the results depend on. The record is
rewritten after each step, so it is complete up to the last step even if a run stops early.
"""
import datetime
import functools
import importlib
import inspect
import json
import os
import platform
import subprocess

import numpy as np


def new_run_dir(output_dir=None, stamp=None):
    """Create and return <output_dir or the working folder>/<stamp>. A folder that already exists
    (two runs started in the same second) gets a suffix _2, _3, ... instead of being reused."""
    stamp = stamp or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.abspath(output_dir if output_dir is not None else os.getcwd())
    path = os.path.join(base, stamp)
    k = 2
    while True:
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            path = os.path.join(base, "%s_%d" % (stamp, k))
            k += 1


def _git(args, cwd):
    try:
        return subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def environment():
    """Python, platform, library versions, and the package's source folder and git commit."""
    versions = {}
    for module in ("numpy", "scipy", "sklearn", "hyperspy", "py4DSTEM", "pymatgen", "matplotlib", "shapely"):
        try:
            mod = importlib.import_module(module)
            versions[module] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[module] = "not installed"
    package_dir = os.path.dirname(os.path.abspath(__file__))
    commit = _git(["rev-parse", "HEAD"], package_dir)
    status = _git(["status", "--porcelain", "--", package_dir], package_dir)
    return {"python": platform.python_version(), "platform": platform.platform(), "versions": versions,
            "package_dir": package_dir, "git_commit": commit or "unknown (not a git checkout)",
            "git_uncommitted_changes": bool(status) if commit else None}


def to_jsonable(value, max_items=200):
    """JSON-safe copy of a setting: numpy values become Python values; long arrays are summarized."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v, max_items) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > max_items:
            return {"length": len(value), "first": to_jsonable(list(value[:5]), max_items)}
        return [to_jsonable(v, max_items) for v in value]
    if isinstance(value, np.ndarray):
        if value.size > max_items:
            return {"array_shape": list(value.shape), "dtype": str(value.dtype)}
        return to_jsonable(value.tolist(), max_items)
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)[:300]


class RunRecord:
    """The record of one run, kept in <run_dir>/run_record.json."""

    def __init__(self, run_dir, kind, stamp=None):
        self.path = os.path.join(run_dir, "run_record.json")
        self.data = {"kind": kind, "run": stamp or os.path.basename(run_dir), "run_dir": run_dir,
                     "created": datetime.datetime.now().isoformat(timespec="seconds"),
                     "environment": environment(), "inputs": {}, "steps": []}
        self.write()

    def set_inputs(self, **values):
        self.data["inputs"].update(to_jsonable(values))
        self.write()

    def add_step(self, name, settings):
        self.data["steps"].append({"step": name, "time": datetime.datetime.now().isoformat(timespec="seconds"),
                                   "settings": to_jsonable(settings)})
        self.write()

    def resolve(self, **values):
        """Values decided inside the current step (drawn seeds, windows found, files written)."""
        if self.data["steps"]:
            self.data["steps"][-1].setdefault("resolved", {}).update(to_jsonable(values))
            self.write()

    def write(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)


def recorded(method):
    """Method decorator: the call's settings (every argument, defaults filled in) go into the
    object's run record before the method runs."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        record = getattr(self, "run_record", None)
        depth = getattr(self, "_record_depth", 0)
        if record is not None and depth == 0:
            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            record.add_step(method.__name__, {k: v for k, v in bound.arguments.items() if k != "self"})
        self._record_depth = depth + 1
        try:
            return method(self, *args, **kwargs)
        finally:
            self._record_depth = depth

    return wrapper
