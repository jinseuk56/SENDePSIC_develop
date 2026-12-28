"""Area patterns kept on disk instead of in memory.

single_phase_investigation sums one diffraction pattern per area. A run of 147 scans has about 11,000 areas; at 2.1 MB
each they grew to more than 20 GB of memory, and the saved state held them a second time. PatternList keeps them in one
HDF5 file in the run folder. It reads like the list it replaces: len(), an index, a slice, a loop and np.asarray() all
work, so notebooks that use run_analysis.dp_storage[key] need no change. The patterns are stored as they were
summed (64-bit, compressed without loss).
"""
import os

import numpy as np


class PatternList:
    """The patterns of one component in one sample, in one dataset (key) of an HDF5 file.

    append() holds a pattern in memory until flush() writes it; the area step flushes after every scan, so memory does
    not grow with the number of scans. A pickled PatternList holds only the file's path and the dataset's name: the
    state file stays small, and the pattern file has to stay in the run folder."""

    def __init__(self, path, key):
        self.path, self.key = os.path.abspath(path), str(key)
        self._waiting, self._stored = [], 0

    def append(self, pattern):
        self._waiting.append(np.array(pattern))

    def flush(self, file=None):
        """Write the patterns still in memory. file: the open HDF5 file, when several lists are written together."""
        if not self._waiting:
            return
        import h5py
        if file is None:
            with h5py.File(self.path, "a") as f:
                return self.flush(f)
        new = np.stack(self._waiting)
        if self.key not in file:
            file.create_dataset(self.key, shape=(0,) + new.shape[1:], maxshape=(None,) + new.shape[1:], dtype=new.dtype,
                                chunks=(1,) + new.shape[1:], compression="gzip", compression_opts=1, shuffle=True)
        d = file[self.key]
        d.resize(self._stored + len(new), axis=0)
        d[self._stored:] = new
        self._stored += len(new)
        self._waiting = []

    def _file(self):
        """The pattern file, open for reading."""
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                "The area patterns are kept in %s, which is not there. If the run folder was moved, set .path of each list in "
                "dp_storage to the file's new place (sendepsic.patterns.relocate does it); the mean patterns are also in the "
                "run's *_2D_DP_sub_index_*_clustering.hspy files." % self.path)
        import h5py
        return h5py.File(self.path, "r")

    def __len__(self):
        return self._stored + len(self._waiting)

    def __getitem__(self, i):
        self.flush()
        n = len(self)
        if isinstance(i, slice):
            start, stop, step = i.indices(n)
            if step < 1:
                return [self[k] for k in range(start, stop, step)]
            if start >= stop:
                return []
            with self._file() as f:
                return list(f[self.key][start:stop:step])
        i = int(i)
        if not -n <= i < n:
            raise IndexError("pattern %d of %d" % (i, n))
        with self._file() as f:
            return f[self.key][i % n]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __array__(self, dtype=None, copy=None):
        self.flush()
        if not len(self):
            return np.array([], dtype=dtype or float)
        with self._file() as f:
            out = f[self.key][:]
        return out if dtype is None else out.astype(dtype, copy=False)

    def __getstate__(self):
        self.flush()
        return dict(self.__dict__)

    def __repr__(self):
        return "PatternList(%d patterns, %s in %s)" % (len(self), self.key, self.path)


def flush_all(lists):
    """Write what every PatternList of a dictionary still holds in memory, opening each file once."""
    import h5py
    by_file = {}
    for p in lists.values():
        if p._waiting:
            by_file.setdefault(p.path, []).append(p)
    for path, group in by_file.items():
        with h5py.File(path, "a") as f:
            for p in group:
                p.flush(f)


def relocate(run_analysis, folder):
    """Point a loaded radial analysis at its pattern file after the run folder was moved to `folder`."""
    for p in getattr(run_analysis, "dp_storage", {}).values():
        if isinstance(p, PatternList):
            p.path = os.path.join(os.path.abspath(folder), os.path.basename(p.path))
