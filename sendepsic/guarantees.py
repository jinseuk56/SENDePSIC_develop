"""Tests that define comparable: each guarantee the analysis should give, checked on planted scans.

run_guarantees(out_dir) writes planted scans (sendepsic.synthetic) into out_dir/data, runs the
analysis on them (runs in out_dir/runs) and writes a scorecard: for each guarantee whether it holds
today, the measured size, and what it waits for. A guarantee that does not hold is reported as a
known failure with its size, not hidden; once the decisions it waits for are made, the same checks
are the acceptance tests of the new code.
"""
import contextlib
import io
import os

import numpy as np
import pandas as pd

from . import synthetic

STEP = 0.01                    # q step (1/Å per channel) of the planted scans
LENGTH = 80                    # channels: 0 to 0.79 1/Å
PHASES = {"A": 4.0, "B": 5.0}  # planted simple cubic lattices (Å)
Q_RANGE = (0.1, 0.75)          # the range the NMF and the matching use
DATETIMES = {"x": ["20260101_000001", "20260101_000002", "20260101_000003"],
             "y": ["20260101_000004", "20260101_000005", "20260101_000006"],
             "c": ["20260101_000007", "20260101_000008", "20260101_000009"]}
FRACTIONS = {"x": {"A": 0.6, "B": 0.3}, "y": {"A": 0.3, "B": 0.6}, "c": {"A": 0.6}}

TOLERANCES = {"same_seed": 0.0, "scan_order": 0.005, "planted": 0.05, "intensity": 0.02, "intensity_relative": 0.10}


def _quiet(fn, *args, **kwargs):
    import matplotlib.pyplot as plt
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(*args, **kwargs)
    plt.close("all")
    return out


def write_planted_data(root, scale_y=1.0):
    """Samples x (A 60%, B 30%), y (A 30%, B 60%; intensity times scale_y) and the control c (A 60%, no B),
    three 32 x 32 scans each, and the two CIFs. Returns the planted label maps."""
    q = np.arange(LENGTH) * STEP
    maps = {}
    for k, sub in enumerate(("x", "y", "c")):
        scale = scale_y if sub == "y" else 1.0
        maps[sub] = synthetic.write_sample(root, sub, DATETIMES[sub], FRACTIONS[sub], PHASES, q, scale=scale, seed=10 + k)
    os.makedirs(os.path.join(root, "cif"), exist_ok=True)
    for name, a in PHASES.items():
        synthetic.write_cubic_cif(os.path.join(root, "cif", name + ".cif"), a)
    return maps


def _analyse(root, subfolders, out, seed, num_comp=3, percentile=90):
    from .radial_profile import radial_profile_analysis
    run = _quiet(radial_profile_analysis, root, subfolders, LENGTH, 10, None, [], [], verbose=False, output_dir=out)
    _quiet(run.basic_setup, [], Q_RANGE[0], Q_RANGE[1], visual=False)
    _quiet(run.NMF_decompose, num_comp, verbose=False, seed=seed)
    _quiet(run.NMF_comparison, percentile_threshold=percentile, visual_individual=False)
    _quiet(run.per_scan_table, n_boot=200)
    return run


def _component_phase(run):
    """Each component's planted phase: the planted profile its loading vector correlates with most."""
    q = np.asarray(run.run_SI.dat_dim_range, dtype=float)
    refs = {name: synthetic.phase_profile(q, a) for name, a in PHASES.items()}
    refs["none"] = synthetic.diffuse_profile(q)
    out = []
    for vec in run.run_SI.DR_comp_vectors:
        scores = {name: np.corrcoef(vec, ref)[0, 1] for name, ref in refs.items()}
        out.append(max(scores, key=scores.get))
    return out


def _measured(run, maps):
    """Per scan and planted phase: the fraction of the scan in the masks of the components matched to
    that phase, the planted fraction, and the share of those mask pixels that truly are the phase."""
    phases = _component_phase(run)
    rows = []
    for i, sub in enumerate(run.subfolders):
        for j, path in enumerate(run.loaded_data_path[i]):
            dt = os.path.basename(path)[:15]
            labels = maps[sub][dt]
            for name in PHASES:
                mask = np.zeros(labels.shape, dtype=bool)
                for lv, ph in enumerate(phases):
                    if ph == name:
                        mask |= np.asarray(run.thresh_coeff_split[lv][i][j]) > 0
                truth = labels == name
                rows.append(dict(sample=sub, scan=dt, phase=name, planted=float(truth.mean()), measured=float(mask.mean()),
                                 precision=float(truth[mask].mean()) if mask.any() else np.nan))
    return pd.DataFrame(rows), phases


def _label_components(run, cif_dir, sample_index):
    """Frequency-rule labels of one sample's components, from its mask-mean profiles (components whose
    mask is empty in that sample have no profile and get no label)."""
    from .phase import phase_analysis
    profiles, comps = [], []
    for lv in range(run.num_comp):
        line = np.asarray(run.lv_line_sub[lv][sample_index], dtype=float)
        if np.all(np.isfinite(line)) and line.max() > 0:
            profiles.append(line)
            comps.append(lv)
    if not profiles:
        return {}
    pa = _quiet(phase_analysis, output_dir=os.path.join(os.path.dirname(run.run_dir), "phase"))
    cifs = [os.path.join(cif_dir, n + ".cif") for n in PHASES]
    _quiet(pa.phase_matching_initialization, str_path=cifs, target_structures=list(PHASES), profile=np.array(profiles),
           num_comp=len(profiles), num_sub=1, crop_q=[0.15, Q_RANGE[1]], profile_step=STEP)
    _quiet(pa.MMAD_matching, profile_step_list=None, profile_step_sig_figs=[3], profile_prominence=1e-6, max_num_peaks=3,
           xrd_step_list=[0.0005], xrd_broadening_list=[0.006], xrd_prominence_list=[0.005], num_good_match=2)
    _quiet(pa.best_match_frequency)
    return {comps[k]: pa.frequency_winners["SI1"].get("LV%d" % (k + 1)) for k in range(len(comps))}


def run_guarantees(out_dir):
    """Run every guarantee on planted scans; write guarantee_scorecard.csv and .md into out_dir and
    return the scorecard as a DataFrame."""
    data = os.path.join(out_dir, "data")
    data2 = os.path.join(out_dir, "data_y_twice")
    runs = os.path.join(out_dir, "runs")
    maps = write_planted_data(data)
    write_planted_data(data2, scale_y=2.0)
    rows = []

    def add(name, status, measured, waits_for, detail):
        rows.append(dict(guarantee=name, status=status, measured=measured,
                         waits_for="-" if status == "holds" else waits_for, detail=detail))

    # 1. the same seed gives the same output
    r1 = _analyse(data, ["x", "y"], runs, seed=7)
    r2 = _analyse(data, ["x", "y"], runs, seed=7)
    diff = float(np.max(np.abs(r1.scan_table["fraction"].to_numpy() - r2.scan_table["fraction"].to_numpy())))
    same_fit = np.array_equal(r1.run_SI.DR_coeffs, r2.run_SI.DR_coeffs)
    add("Same seed, same output", "holds" if same_fit and diff <= TOLERANCES["same_seed"] else "FAILS",
        "largest fraction difference %.4g; fits identical: %s" % (diff, same_fit), "-", "two runs of samples x and y, seed 7")

    # 2. scan order does not matter
    m1, _ = _measured(r1, maps)
    r3 = _analyse(data, ["y", "x"], runs, seed=7)
    m3, _ = _measured(r3, maps)
    merged = m1.merge(m3, on=["sample", "scan", "phase"], suffixes=("", "_other"))
    diff = float(np.max(np.abs(merged["measured"] - merged["measured_other"])))
    add("Scan order does not matter", "holds" if diff <= TOLERANCES["scan_order"] else "FAILS",
        "largest change of a scan's measured fraction %.4f" % diff, "-", "subfolders loaded as x, y and as y, x")

    # 3. planted fractions are recovered
    err = (m1["measured"] - m1["planted"]).abs()
    worst = m1.loc[err.idxmax()]
    add("Planted fractions are recovered", "holds" if err.max() <= TOLERANCES["planted"] else "known failure",
        "largest error %.1f points (sample %s, phase %s: planted %.0f%%, measured %.1f%%); mask pixels that are the phase: %.0f%%"
        % (100 * err.max(), worst["sample"], worst["phase"], 100 * worst["planted"], 100 * worst["measured"],
           100 * np.nanmean(m1["precision"])),
        "decision 2 (what area fraction means)", "x: A 60%, B 30%; y: A 30%, B 60%; today's mask: top 10% of coefficients pooled over all files")

    # 4. doubling one sample's intensity leaves its fractions
    r4 = _analyse(data2, ["x", "y"], runs, seed=7)
    m4, _ = _measured(r4, maps)
    y1 = m1[m1["sample"] == "y"].groupby("phase")["measured"].mean()
    y2 = m4[m4["sample"] == "y"].groupby("phase")["measured"].mean()
    x1 = m1[m1["sample"] == "x"].groupby("phase")["measured"].mean()
    x2 = m4[m4["sample"] == "x"].groupby("phase")["measured"].mean()
    change = float(np.max(np.abs(y2 - y1)))
    relative = float(np.max(np.abs(y2 - y1) / y1))
    holds = change <= TOLERANCES["intensity"] and relative <= TOLERANCES["intensity_relative"]
    add("Doubling one sample's intensity leaves its fractions", "holds" if holds else "known failure",
        "y's fractions change by up to %.1f points, %.0f%% of their value (A %.1f%% -> %.1f%%, B %.1f%% -> %.1f%%); x's by up to %.1f points"
        % (100 * change, 100 * relative, 100 * y1["A"], 100 * y2["A"], 100 * y1["B"], 100 * y2["B"], 100 * float(np.max(np.abs(x2 - x1)))),
        "decision 2", "y at twice the counts (relative noise lower by the square root of 2), same layouts; NMF with "
        "rescale_0to1=True, as in the notebooks, which scales every pixel's profile to 0-1")

    # 5. a control without a phase gets no label for it
    r5 = _analyse(data, ["x", "c"], runs, seed=7)
    phases5 = _component_phase(r5)
    labels = _label_components(r5, os.path.join(data, "cif"), 1)
    wrong = [lv for lv, lab in labels.items() if lab == "B"]
    detail = ", ".join("LV%d (%s-like) -> %s" % (lv + 1, phases5[lv], lab) for lv, lab in sorted(labels.items()))
    add("A control without a phase gets no label for it", "holds" if not wrong else "known failure",
        "%d of %d labeled components of control c called B" % (len(wrong), len(labels)),
        "decision 3 (how a phase label is decided)", "control c: A 60%, no B; matched against A and B; " + detail)

    # 6 and 7: written down, not testable yet
    add("Refits over seeds and scan subsets cover the planted fractions", "skipped", "-",
        "decisions 1 and 2", "needs repeated fits over scan subsets and a mask rule that measures area")
    add("A 2% calibration error is detected and corrected", "skipped", "-",
        "a reference ring per session (e.g. the Au cross-grating)", "needs the per-session scale factor")

    card = pd.DataFrame(rows)
    card.to_csv(os.path.join(out_dir, "guarantee_scorecard.csv"), index=False)
    lines = ["# Guarantee Scorecard", "",
             "Planted scans: simple cubic phases A (a = 4.0 Å) and B (a = 5.0 Å), 32 x 32 pixels, three scans per sample, "
             "q step %.3g 1/Å; analysis with 3 components and today's settings." % STEP, "",
             "| Guarantee | Status | Measured | Waits for |", "| --- | --- | --- | --- |"]
    lines += ["| %s | %s | %s | %s |" % (r.guarantee, r.status, r.measured, r.waits_for) for r in card.itertuples()]
    lines += ["", "Details:"] + ["- %s: %s" % (r.guarantee, r.detail) for r in card.itertuples()]
    with open(os.path.join(out_dir, "guarantee_scorecard.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return card
