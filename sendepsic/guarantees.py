"""Tests that define comparable: each guarantee the analysis should give, checked on planted scans.

run_guarantees(out_dir) writes planted scans (sendepsic.synthetic) into out_dir/data, runs the
analysis on them (runs in out_dir/runs) and writes a scorecard: for each guarantee whether it holds
today, the measured size, and what it waits for. A guarantee that does not hold is reported as a
known failure with its size, not hidden; once the decisions it waits for are made, the same checks
are the acceptance tests of the new code. The fraction guarantees run under each mask rule
(sendepsic.masks) and with the NMF input rescaled 0-1 or not, so the rules can be compared.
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
MIXTURES = {"A+B": {"A": 0.6, "B": 0.4}, "B+A": {"B": 0.6, "A": 0.4}}   # phases overlapping along the beam
Q_RANGE = (0.1, 0.75)          # the range the NMF and the matching use
DATETIMES = {"x": ["20260101_000001", "20260101_000002", "20260101_000003"],
             "y": ["20260101_000004", "20260101_000005", "20260101_000006"],
             "c": ["20260101_000007", "20260101_000008", "20260101_000009"]}


def _scans(main, mean, rest):
    """Three scans whose main phase is planted at mean - 5, mean and mean + 5 points (scans of a sample differ)."""
    return [dict({main: mean + d}, **rest) for d in (-0.05, 0.0, 0.05)]


FRACTIONS = {"x": _scans("A", 0.50, {"B": 0.25, "A+B": 0.10, "vacuum": 0.05}),
             "y": _scans("B", 0.50, {"A": 0.20, "B+A": 0.10, "vacuum": 0.05}),
             "c": _scans("A", 0.60, {"vacuum": 0.05})}
# what a phase's fraction means under each rule: the area where it is present, or where it dominates
PRESENT = {ph: {ph} | {m for m, w in MIXTURES.items() if ph in w} for ph in PHASES}
DOMINANT = {ph: {ph} | {m for m, w in MIXTURES.items() if max(w, key=w.get) == ph} for ph in PHASES}

RULES = ("percentile", "share", "assign")
RULE_SETTINGS = {"percentile_threshold": 90, "share_threshold": 0.3, "weak_floor": 8.0}
SHARE_SCAN = (0.15, 0.2, 0.25, 0.3, 0.4)
TOLERANCES = {"same_seed": 0.0, "scan_order": 0.005, "planted": 0.05, "intensity": 0.02, "intensity_relative": 0.10}


def _quiet(fn, *args, **kwargs):
    import matplotlib.pyplot as plt
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(*args, **kwargs)
    plt.close("all")
    return out


def write_planted_data(root, scale_y=1.0):
    """Samples x (A 50% ± 5 by scan, B 25%, A+B overlap 10%, vacuum 5%), y (B 50% ± 5, A 20%, B+A overlap 10%,
    vacuum 5%; intensity times scale_y) and the control c (A 60% ± 5, vacuum 5%, no B), three 32 x 32 scans
    each, and the two CIFs. Returns the planted label maps."""
    q = np.arange(LENGTH) * STEP
    maps = {}
    for k, sub in enumerate(("x", "y", "c")):
        scale = scale_y if sub == "y" else 1.0
        maps[sub] = synthetic.write_sample(root, sub, DATETIMES[sub], FRACTIONS[sub], PHASES, q, scale=scale,
                                           seed=10 + k, mixtures=MIXTURES)
    os.makedirs(os.path.join(root, "cif"), exist_ok=True)
    for name, a in PHASES.items():
        synthetic.write_cubic_cif(os.path.join(root, "cif", name + ".cif"), a)
    return maps


def _analyse(root, subfolders, out, seed, num_comp=3, percentile=90, rescale=True):
    from .radial_profile import radial_profile_analysis
    run = _quiet(radial_profile_analysis, root, subfolders, LENGTH, 10, None, [], [], verbose=False, output_dir=out)
    _quiet(run.basic_setup, [], Q_RANGE[0], Q_RANGE[1], visual=False)
    _quiet(run.NMF_decompose, num_comp, verbose=False, seed=seed, rescale_0to1=rescale)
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


def _rule_masks(run, rule, **overrides):
    """Masks per scan (flat loading order) under one rule, from the run's fit."""
    st = dict(RULE_SETTINGS, **overrides)
    masks, _, _ = run._component_masks(rule, st["percentile_threshold"], st["share_threshold"], st["weak_floor"])
    return masks


def _measured(run, maps, rule="percentile", **overrides):
    """Per scan and planted phase under one mask rule: the fraction of the scan in the masks of the components
    matched to that phase; the planted fraction in the rule's meaning (present for percentile and share,
    dominant for assign); the share of those mask pixels that are truly the phase; and both fractions
    again counting only pixels outside the overlap regions."""
    phases = _component_phase(run)
    masks = _rule_masks(run, rule, **overrides)
    meaning = DOMINANT if rule == "assign" else PRESENT
    rows, k = [], 0
    for i, sub in enumerate(run.subfolders):
        for j, path in enumerate(run.loaded_data_path[i]):
            dt = os.path.basename(path)[:15]
            labels = maps[sub][dt]
            outside = ~np.isin(labels, list(MIXTURES))
            for name in PHASES:
                mask = np.zeros(labels.shape, dtype=bool)
                for lv, ph in enumerate(phases):
                    if ph == name:
                        mask |= masks[k][..., lv]
                truth = np.isin(labels, list(meaning[name]))
                rows.append(dict(sample=sub, scan=dt, phase=name, mask_rule=rule, planted=float(truth.mean()),
                                 measured=float(mask.mean()),
                                 precision=float(truth[mask].mean()) if mask.any() else np.nan,
                                 planted_outside_overlap=float((truth & outside).mean()),
                                 measured_outside_overlap=float((mask & outside).mean())))
            k += 1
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


def _input_name(rescale):
    return "rescaled 0-1" if rescale else "raw intensity"


def _status(holds):
    return "holds" if holds else "known failure"


def run_guarantees(out_dir):
    """Run every guarantee on planted scans, under each mask rule and with the NMF input rescaled 0-1 (the
    notebooks' default) and not rescaled (as in the Br_split 05 runs); write guarantee_scorecard.csv and .md
    and share_threshold_scan.csv into out_dir and return the scorecard as a DataFrame."""
    data = os.path.join(out_dir, "data")
    data2 = os.path.join(out_dir, "data_y_twice")
    runs = os.path.join(out_dir, "runs")
    maps = write_planted_data(data)
    write_planted_data(data2, scale_y=2.0)
    rows = []

    def add(name, rule, rescale, status, measured, waits_for, detail):
        rows.append(dict(guarantee=name, mask_rule=rule, nmf_input="-" if rescale is None else _input_name(rescale),
                         status=status, measured=measured, waits_for="-" if status == "holds" else waits_for, detail=detail))

    fits = {}
    for rescale in (True, False):
        fits[rescale] = (_analyse(data, ["x", "y"], runs, seed=7, rescale=rescale),
                         _analyse(data2, ["x", "y"], runs, seed=7, rescale=rescale))
    r1, _ = fits[True]

    # 1. the same seed gives the same output
    r2 = _analyse(data, ["x", "y"], runs, seed=7)
    same_fit = np.array_equal(r1.run_SI.DR_coeffs, r2.run_SI.DR_coeffs)
    for rule in RULES:
        a, b = _measured(r1, maps, rule)[0], _measured(r2, maps, rule)[0]
        diff = float(np.max(np.abs(a["measured"].to_numpy() - b["measured"].to_numpy())))
        add("Same seed, same output", rule, True, _status(same_fit and diff <= TOLERANCES["same_seed"]),
            "largest fraction difference %.4g; fits identical: %s" % (diff, same_fit), "-", "two runs of samples x and y, seed 7")

    # 2. scan order does not matter
    r3 = _analyse(data, ["y", "x"], runs, seed=7)
    for rule in RULES:
        m1, m3 = _measured(r1, maps, rule)[0], _measured(r3, maps, rule)[0]
        merged = m1.merge(m3, on=["sample", "scan", "phase"], suffixes=("", "_other"))
        diff = float(np.max(np.abs(merged["measured"] - merged["measured_other"])))
        add("Scan order does not matter", rule, True, _status(diff <= TOLERANCES["scan_order"]),
            "largest change of a scan's measured fraction %.4f" % diff, "-", "subfolders loaded as x, y and as y, x")

    # 3. planted fractions are recovered; 4. doubling one sample's intensity leaves its fractions;
    # 6. the scan-to-scan interval of a sample covers its planted fraction
    for rescale in (True, False):
        ra, rb = fits[rescale]
        for rule in RULES:
            m, _ = _measured(ra, maps, rule)
            err = (m["measured"] - m["planted"]).abs()
            err_out = (m["measured_outside_overlap"] - m["planted_outside_overlap"]).abs()
            worst = m.loc[err.idxmax()]
            meaning = "area where the phase dominates" if rule == "assign" else "area where the phase is present"
            add("Planted fractions are recovered", rule, rescale, _status(err.max() <= TOLERANCES["planted"]),
                "largest error %.1f points (sample %s, phase %s: planted %.0f%%, measured %.1f%%); outside the overlap "
                "regions %.1f points; mask pixels that are the phase: %.0f%%"
                % (100 * err.max(), worst["sample"], worst["phase"], 100 * worst["planted"], 100 * worst["measured"],
                   100 * err_out.max(), 100 * np.nanmean(m["precision"])),
                "the rule choice (decision 2)", "planted fraction read as the %s" % meaning)

            m2, _ = _measured(rb, maps, rule)
            y1 = m[m["sample"] == "y"].groupby("phase")["measured"].mean()
            y2 = m2[m2["sample"] == "y"].groupby("phase")["measured"].mean()
            x1 = m[m["sample"] == "x"].groupby("phase")["measured"].mean()
            x2 = m2[m2["sample"] == "x"].groupby("phase")["measured"].mean()
            change = float(max(np.max(np.abs(y2 - y1)), np.max(np.abs(x2 - x1))))
            relative = float(np.max(np.abs(y2 - y1) / y1.clip(lower=1e-9)))
            holds = change <= TOLERANCES["intensity"] and relative <= TOLERANCES["intensity_relative"]
            add("Doubling one sample's intensity leaves its fractions", rule, rescale, _status(holds),
                "fractions change by up to %.1f points (y: A %.1f%% -> %.1f%%, B %.1f%% -> %.1f%%; x: A %.1f%% -> %.1f%%)"
                % (100 * change, 100 * y1["A"], 100 * y2["A"], 100 * y1["B"], 100 * y2["B"], 100 * x1["A"], 100 * x2["A"]),
                "the rule choice (decision 2)", "y at twice the counts, same layouts; the fit is joint, so x can move too")

            worst_cov, missed = 0.0, []
            rng = np.random.default_rng(0)
            for (sub, ph), g in m.groupby(["sample", "phase"]):
                f = g["measured"].to_numpy()
                boots = rng.choice(f, size=(2000, len(f)), replace=True).mean(axis=1)
                lo, hi = np.percentile(boots, [2.5, 97.5])
                target = g["planted"].mean()
                if not lo <= target <= hi:
                    missed.append("%s %s (planted %.0f%%, interval %.1f-%.1f%%)" % (sub, ph, 100 * target, 100 * lo, 100 * hi))
                worst_cov = max(worst_cov, abs(f.mean() - target))
            add("The scan-to-scan interval covers the planted fraction", rule, rescale, _status(not missed),
                ("all 4 intervals cover" if not missed else "%d of 4 intervals miss: " % len(missed) + "; ".join(missed)),
                "the rule choice (decision 2)", "bootstrap 95%% interval of the mean over each sample's 3 scans (planted "
                "50%%, 45%% and 55%% for its main phase); largest gap between mean and planted %.1f points" % (100 * worst_cov))

    # 5. a control without a phase gets no label for it
    r5 = _analyse(data, ["x", "c"], runs, seed=7)
    phases5 = _component_phase(r5)
    labels = _label_components(r5, os.path.join(data, "cif"), 1)
    wrong = [lv for lv, lab in labels.items() if lab == "B"]
    detail = ", ".join("LV%d (%s-like) -> %s" % (lv + 1, phases5[lv], lab) for lv, lab in sorted(labels.items()))
    add("A control without a phase gets no label for it", "percentile", True, _status(not wrong),
        "%d of %d labeled components of control c called B" % (len(wrong), len(labels)),
        "decision 3 (how a phase label is decided)", "control c: A 60%, no B; matched against A and B; " + detail)

    # 7. written down, not testable yet
    add("A 2% calibration error is detected and corrected", "-", None, "skipped", "-",
        "the reference-ring code (Au cross-grating, decided 17 Dec)", "needs the per-session scale factor")

    # the share rule's threshold: largest error and mask precision at each value
    scan_rows = []
    for rescale in (True, False):
        for t in SHARE_SCAN:
            m, _ = _measured(fits[rescale][0], maps, "share", share_threshold=t)
            err = (m["measured"] - m["planted"]).abs()
            scan_rows.append(dict(nmf_input=_input_name(rescale), share_threshold=t, largest_error_points=round(100 * err.max(), 1),
                                  mean_precision=round(100 * float(np.nanmean(m["precision"])), 1)))
    scan = pd.DataFrame(scan_rows)
    scan.to_csv(os.path.join(out_dir, "share_threshold_scan.csv"), index=False)

    card = pd.DataFrame(rows)
    card.to_csv(os.path.join(out_dir, "guarantee_scorecard.csv"), index=False)
    lines = ["# Guarantee Scorecard", "",
             "Planted scans: simple cubic phases A (a = 4.0 Å) and B (a = 5.0 Å), overlap regions (A+B: A 0.6, B 0.4; "
             "B+A: B 0.6, A 0.4) and a vacuum region, 32 x 32 pixels, three scans per sample, q step %.3g 1/Å; "
             "3 components, NMF seed 7. Mask rules: percentile %g; share >= %g; assign; weak-signal floor %g for share "
             "and assign." % (STEP, RULE_SETTINGS["percentile_threshold"], RULE_SETTINGS["share_threshold"],
                              RULE_SETTINGS["weak_floor"]), "",
             "| Guarantee | Mask rule | NMF input | Status | Measured | Waits for |", "| --- | --- | --- | --- | --- | --- |"]
    lines += ["| %s | %s | %s | %s | %s | %s |" % (r.guarantee, r.mask_rule, r.nmf_input, r.status, r.measured, r.waits_for)
              for r in card.itertuples()]
    lines += ["", "Share threshold scan (largest error in points, mean mask precision in %):", "",
              "| NMF input | Share threshold | Largest error | Precision |", "| --- | --- | --- | --- |"]
    lines += ["| %s | %g | %.1f | %.1f |" % (r.nmf_input, r.share_threshold, r.largest_error_points, r.mean_precision)
              for r in scan.itertuples()]
    lines += ["", "Details:"] + ["- %s (%s, %s): %s" % (r.guarantee, r.mask_rule, r.nmf_input, r.detail) for r in card.itertuples()]
    with open(os.path.join(out_dir, "guarantee_scorecard.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return card
