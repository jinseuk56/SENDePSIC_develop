"""Comparisons that stay inside one fit.

Samples are compared only within one joint NMF fit, and each number carries its scan-to-scan spread
within that fit (the fit is not repeated over seeds or scan subsets). This module gives:

- input_identity / fit_identity: short IDs of the NMF input and of a fit. The input ID is made from
  the data the NMF sees (the profiles after cropping and rescaling, in loading order), its q values
  and the samples and scans they came from; the fit ID adds the component count, the seed and the
  fit settings. The same scans and settings give the same IDs; any change gives new ones.
- t_interval / welch_interval: intervals that widen when there are few scans. With 3 scans a
  bootstrap can draw only 10 different resamples, so its interval comes out too narrow.
- sample_contrasts: the difference between two samples' mean fractions, per component, with a
  Welch t interval from the two samples' scan-to-scan spreads.
- combine_runs: joins the per-scan (or label) tables of several runs only when they come from the
  same fit, mask rule, weak-pattern check and CIF library.
- main_ring / component_name: a component named by the strongest peak of its loading vector.
"""
import hashlib
import itertools
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks

ID_LENGTH = 12


def _digest(parts):
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            arr = np.ascontiguousarray(part)
            h.update(str((arr.dtype.str, arr.shape)).encode())
            h.update(memoryview(arr).cast("B"))   # the array's bytes, without a copy
        else:
            h.update(json.dumps(part, sort_keys=True, default=str).encode())
        h.update(b"|")
    return h.hexdigest()[:ID_LENGTH]


def input_identity(data, q, scans, profile_type):
    """ID of an NMF input: the profiles as the NMF sees them (2-D, one row per pixel, in loading order),
    their q values (None for Zernike), the scans as (sample, file, height, width) in loading order, and
    the profile type."""
    q = None if q is None else np.round(np.asarray(q, dtype=float), 9)
    return _digest([np.asarray(data), q, [list(s) for s in scans], profile_type])


def fit_identity(input_id, settings):
    """ID of a fit: the input ID and the settings that change the fit (component count, seed, tolerance,
    iteration limit, method)."""
    return _digest([input_id, settings])


def t_interval(values, level=0.95):
    """Student's t interval of the mean of values (NaN with fewer than two values)."""
    f = np.asarray(values, dtype=float)
    n = len(f)
    if n < 2:
        return np.nan, np.nan
    half = stats.t.ppf(0.5 + level / 2, n - 1) * f.std(ddof=1) / np.sqrt(n)
    return float(f.mean() - half), float(f.mean() + half)


def welch_interval(a, b, level=0.95):
    """Difference of means (a - b), its Welch t interval and the Welch degrees of freedom. NaN interval
    when either side has fewer than two values; a zero-width interval when neither side varies."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = float(a.mean() - b.mean()) if len(a) and len(b) else np.nan
    if len(a) < 2 or len(b) < 2:
        return diff, np.nan, np.nan, np.nan
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if se == 0:
        return diff, diff, diff, np.nan
    df = (va + vb) ** 2 / ((va ** 2 / (len(a) - 1) if va else 0.0) + (vb ** 2 / (len(b) - 1) if vb else 0.0))
    half = stats.t.ppf(0.5 + level / 2, df) * se
    return diff, float(diff - half), float(diff + half), float(df)


def sample_contrasts(table, reference=None, level=0.95, value="fraction"):
    """Differences between samples, per component (and per mask rule when the table has several).

    table: a per-scan table (one row per scan and component) with columns sample, component and value;
      mask_rule, main_ring_q and fit_id are carried over when present.
    reference: None compares every pair of samples (difference = first - second, in loading order); a
      sample name compares every other sample against it (difference = sample - reference).
    The interval is a Welch t interval from the two samples' scan-to-scan spreads; excludes_zero is
    empty when either sample has fewer than two scans. Nothing corrects for testing many pairs: with
    many pairs, about 1 in 20 of those with no real difference still excludes zero at level 0.95."""
    samples = list(dict.fromkeys(table["sample"]))
    if reference is not None and reference not in samples:
        raise ValueError("reference %r is not one of the samples %s" % (reference, samples))
    if reference is None:
        pairs = list(itertools.combinations(samples, 2))
    else:
        pairs = [(s, reference) for s in samples if s != reference]
    keys = [k for k in ("mask_rule", "component") if k in table.columns]
    rows = []
    for key, g in table.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        for a, b in pairs:
            fa = g.loc[g["sample"] == a, value].to_numpy(dtype=float)
            fb = g.loc[g["sample"] == b, value].to_numpy(dtype=float)
            if not len(fa) or not len(fb):
                continue
            diff, lo, hi, df = welch_interval(fa, fb, level)
            row = dict(zip(keys, key))
            for extra in ("main_ring_q", "fit_id"):
                if extra in g.columns:
                    row[extra] = g[extra].iloc[0]
            row.update(sample_a=a, sample_b=b, scans_a=len(fa), scans_b=len(fb), mean_a=float(fa.mean()),
                       mean_b=float(fb.mean()), difference=diff,
                       sd_a=float(fa.std(ddof=1)) if len(fa) > 1 else np.nan,
                       sd_b=float(fb.std(ddof=1)) if len(fb) > 1 else np.nan,
                       df=df, ci_low=lo, ci_high=hi, level=level,
                       excludes_zero=(bool(lo > 0 or hi < 0) if np.isfinite(lo) else None))
            rows.append(row)
    # with one sample there is no pair: the table is empty but keeps its columns
    columns = keys + [c for c in ("main_ring_q", "fit_id") if c in table.columns] + [
        "sample_a", "sample_b", "scans_a", "scans_b", "mean_a", "mean_b", "difference", "sd_a", "sd_b", "df",
        "ci_low", "ci_high", "level", "excludes_zero"]
    return pd.DataFrame(rows, columns=columns)


def _run_info(run_dir, table):
    record_path = os.path.join(run_dir, "run_record.json")
    record = {}
    if os.path.exists(record_path):
        with open(record_path, encoding="utf-8") as f:
            record = json.load(f)
    samples = record.get("inputs", {}).get("subfolders") or list(dict.fromkeys(table["sample"]))
    return dict(run=run_dir,
                fit_ids=sorted(table["fit_id"].dropna().astype(str).unique()) if "fit_id" in table.columns else [],
                samples=list(samples),
                mask_rules=sorted(table["mask_rule"].astype(str).unique()) if "mask_rule" in table.columns else ["unknown"],
                weak_checks=sorted(table["weak_check"].astype(str).unique()) if "weak_check" in table.columns else ["unknown"],
                cif_libraries=sorted(table["cif_library"].dropna().astype(str).unique()) if "cif_library" in table.columns else [],
                git_commit=record.get("environment", {}).get("git_commit"))


def combine_runs(run_dirs, table="per_scan_table.csv", allow_mixed=False, reason=None, save_to=None):
    """Join one table (per_scan_table.csv by default) from several run folders.

    The tables are joined only when every row comes from the same fit (fit ID), the same mask rule,
    the same weak-pattern check and, for phase-label tables, the same CIF library; otherwise a
    ValueError names what differs and the samples in each fit. Components of different fits are different components, and a sample's fractions change
    when other samples join its fit, so tables from different fits do not compare.
    allow_mixed=True joins them anyway (with a warning); each row keeps its run and fit ID, and the
    returned table's attrs["combine_record"] says they were mixed, why (reason) and what differed.
    Rows repeated because the same fit was given twice are kept once. A difference in the package's git
    commit between runs gives a warning only.
    save_to: a folder to write combined_<table> and combine_record.json into."""
    frames, infos = [], []
    for d in run_dirs:
        path = os.path.join(d, table)
        if not os.path.exists(path):
            raise FileNotFoundError("%s has no %s" % (d, table))
        t = pd.read_csv(path)
        infos.append(_run_info(d, t))
        t.insert(0, "run", os.path.basename(os.path.normpath(d)))
        frames.append(t)

    problems = []
    no_id = [i["run"] for i in infos if not i["fit_ids"]]
    if no_id:
        problems.append("no fit ID in %s (made before fit IDs were recorded)" % ", ".join(no_id))
    fit_ids = sorted(set(x for i in infos for x in i["fit_ids"]))
    if len(fit_ids) > 1:
        problems.append("different fits: " + "; ".join("%s: fit %s of %s" % (os.path.basename(os.path.normpath(i["run"])),
                                                                             "/".join(i["fit_ids"]) or "unknown",
                                                                             ", ".join(i["samples"])) for i in infos))
    for field, label in (("mask_rules", "mask rules"), ("weak_checks", "weak-pattern checks"),
                         ("cif_libraries", "CIF libraries")):
        values = sorted(set(x for i in infos for x in i[field]))
        if len(values) > 1:
            problems.append("different %s: %s" % (label, "; ".join("%s: %s" % (os.path.basename(os.path.normpath(i["run"])),
                                                                                 "/".join(i[field])) for i in infos)))
    if problems and not allow_mixed:
        raise ValueError("Not combined: " + " | ".join(problems) + ". Fit the samples together in one run, or pass "
                         "allow_mixed=True (with a reason) to combine them anyway.")
    commits = sorted(set(str(i["git_commit"]) for i in infos))
    if len(commits) > 1:
        warnings.warn("The runs were made with different package versions (git commits %s)." % ", ".join(commits))

    combined = pd.concat(frames, ignore_index=True)
    key = [c for c in ("fit_id", "mask_rule", "cif_library", "sample", "scan", "component") if c in combined.columns]
    repeated = combined.duplicated(subset=key) if key else pd.Series(False, index=combined.index)
    combined = combined[~repeated].reset_index(drop=True)
    if problems:
        warnings.warn("Combined tables that do not compare: " + " | ".join(problems))
    record = dict(table=table, runs=infos, mixed=bool(problems), problems=problems, reason=reason,
                  rows=int(len(combined)), repeated_rows_dropped=int(repeated.sum()))
    combined.attrs["combine_record"] = record
    if save_to is not None:
        os.makedirs(save_to, exist_ok=True)
        combined.to_csv(os.path.join(save_to, "combined_" + table), index=False)
        with open(os.path.join(save_to, "combine_record.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1, ensure_ascii=False, default=str)
    return combined


def main_ring(q, vector):
    """q of a loading vector's strongest peak (its highest interior maximum; the highest point when it
    has none). NaN when there is no q axis."""
    if q is None:
        return np.nan
    v, q = np.asarray(vector, dtype=float), np.asarray(q, dtype=float)
    peaks = find_peaks(v)[0]
    k = peaks[np.argmax(v[peaks])] if len(peaks) else int(np.argmax(v))
    return float(q[k])


def component_name(lv, q_main):
    """'LV3 (0.276 Å⁻¹)', or 'LV3' when there is no q axis. lv counts from 0."""
    if q_main is None or not np.isfinite(q_main):
        return "LV%d" % (lv + 1)
    return "LV%d (%.3f Å⁻¹)" % (lv + 1, q_main)
