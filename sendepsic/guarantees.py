"""Tests that define comparable: each guarantee the analysis should give, checked on planted scans.

run_guarantees(out_dir) writes planted scans (sendepsic.synthetic) into out_dir/data, runs the
analysis on them (runs in out_dir/runs) and writes a scorecard: for each guarantee whether it holds
today, the measured size, and what it waits for. A guarantee that does not hold is reported as a
known failure with its size, not hidden; once the decisions it waits for are made, the same checks
are the acceptance tests of the new code. The fraction guarantees run under each mask rule
(sendepsic.masks) and with the NMF input rescaled 0-1 or not, so the rules can be compared; every rule
uses the same weak-pattern check. The check's two measures are scored on the planted vacuum, and the
calibration guarantee runs on a sample with one scan 2% off its Au cross-grating reference. The joint-fit
guarantees check that every output names its fit, that runs from different fits are not combined, that a
planted difference between samples is found (and none where none is planted; x2 repeats x's fractions with
fresh layouts and noise), and how far adding a sample to the fit moves the others' fractions. The phase-label
guarantees use the labels with margins (sendepsic.labels) with their defaults (significant peaks, broadening
from the measured peak width): planted phases get their labels, the diffuse component and the control get none
they should not, a look-alike within the scale bound (each structure at its own q factor within 5%, so a few
percent between data and CIF decides nothing) leaves the label undecided and one outside it does not, a CIF whose
cell is planted 3% larger than the data's is reported with its q factor and still gets its label (each structure
takes its own q factor within 5% in the first-place test too), a component whose peaks are orders of one reflection
is flagged, and the instrument's ring width is read correctly from a planted Au scan. The synthesis guarantees
check that each component's orientations come from its own areas (per-area and whole-scan ACOM results, planted
orientations) and that the synthesis refuses an NMF run and phase labels from different fits. The labels read from
all components of a sample together (label_together) are scored on the same planted scans, on planted components
that show only two or three rings each, and on random rings. The grain-size guarantee compares a phase's averaged
profile in films with large, small and rare small grains with the planted one, averaged over the mask pixels and over
the areas. The CIF-error guarantees read films made of grains of cubic FAPbI3 that differs from its CIF (cell size, cell
shape, atoms moved; counted electrons, rings as wide as the ctrl films') with the unchanged CIFs: no label may be wrong,
a cell beyond the q-factor limit must be named, and how often the right label is found is scored.
"""
import warnings
import contextlib
import io
import json
import os

import numpy as np
import pandas as pd

from . import synthetic
from .compare import t_interval, sample_contrasts, combine_runs

STEP = 0.01                    # q step (1/Å per channel) of the planted scans
LENGTH = 80                    # channels: 0 to 0.79 1/Å
PHASES = {"A": 4.0, "B": 5.0}  # planted simple cubic lattices (Å)
MIXTURES = {"A+B": {"A": 0.6, "B": 0.4}, "B+A": {"B": 0.6, "A": 0.4}}   # phases overlapping along the beam
Q_RANGE = (0.1, 0.75)          # the range the NMF and the matching use
DATETIMES = {"x": ["20260101_000001", "20260101_000002", "20260101_000003"],
             "y": ["20260101_000004", "20260101_000005", "20260101_000006"],
             "c": ["20260101_000007", "20260101_000008", "20260101_000009"],
             "x2": ["20260101_000010", "20260101_000011", "20260101_000012"]}


def _scans(main, mean, rest):
    """Three scans whose main phase is planted at mean - 5, mean and mean + 5 points (scans of a sample differ)."""
    return [dict({main: mean + d}, **rest) for d in (-0.05, 0.0, 0.05)]


FRACTIONS = {"x": _scans("A", 0.50, {"B": 0.25, "A+B": 0.10, "vacuum": 0.05}),
             "y": _scans("B", 0.50, {"A": 0.20, "B+A": 0.10, "vacuum": 0.05}),
             "c": _scans("A", 0.60, {"vacuum": 0.05})}
FRACTIONS["x2"] = FRACTIONS["x"]   # a repeat of x: the same planted fractions, fresh layouts and noise
# candidate structures that look like A: a cell twice as large (its rings include all of A's), a cell 2% larger
# (inside the labels' 5% scale bound) and a cell 10% larger (outside it)
LOOKALIKES = {"A_big": 8.0, "A_2pct": 4.08, "A_10pct": 4.4}
LATTICE_OFFSET = 0.03          # A_offset: A's CIF with its cell 3% larger, so the data's q is 1.03 x the CIF's
OFFSETS = {"A_offset": PHASES["A"] * (1 + LATTICE_OFFSET)}
FAMILY = (0.2, 0.4, 0.6)       # orders 1, 2, 3 of B's (100) ring: one reflection family
PLANTED_RING_WIDTH = 2 * np.sqrt(2 * np.log(2)) * 0.006   # full width of the planted rings (synthetic.phase_profile)
AU_RING_WIDTH = 0.02           # the planted Au scan's ring width (1/Å)
# what a phase's fraction means under each rule: the area where it is present, or where it dominates
PRESENT = {ph: {ph} | {m for m, w in MIXTURES.items() if ph in w} for ph in PHASES}
DOMINANT = {ph: {ph} | {m for m, w in MIXTURES.items() if max(w, key=w.get) == ph} for ph in PHASES}

RULES = ("percentile", "share", "assign")
# the weak-pattern limits: fit misfit 0.45 sits in the gap between the planted vacuum (0.66 and up) and the
# other pixels (0.22 and below); profile noise has no gap on the planted scans, and 0.10 flags 99% of the vacuum
WEAK_LIMITS = {"fit": 0.45, "noise": 0.10}
RULE_SETTINGS = {"percentile_threshold": 90, "share_threshold": 0.3, "weak_measure": "fit", "weak_limit": WEAK_LIMITS["fit"]}
CALIBRATION_ERROR = 0.02       # the planted scan's q step is 2% off its Au reference
SHARE_SCAN = (0.15, 0.2, 0.25, 0.3, 0.4)
TOLERANCES = {"same_seed": 0.0, "scan_order": 0.005, "planted": 0.05, "intensity": 0.02, "intensity_relative": 0.10,
              "joined_sample": 0.01, "grain_size": 0.04}


def _quiet(fn, *args, **kwargs):
    import matplotlib.pyplot as plt
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(*args, **kwargs)
    plt.close("all")
    return out


def write_planted_data(root, scale_y=1.0):
    """Samples x (A 50% ± 5 by scan, B 25%, A+B overlap 10%, vacuum 5%), y (B 50% ± 5, A 20%, B+A overlap 10%,
    vacuum 5%; intensity times scale_y), the control c (A 60% ± 5, vacuum 5%, no B) and x2 (x's fractions with
    fresh layouts and noise), three 32 x 32 scans each, and the CIFs of A, B, the look-alikes of A and A_offset.
    Returns the planted label maps."""
    q = np.arange(LENGTH) * STEP
    maps = {}
    for k, sub in enumerate(("x", "y", "c", "x2")):
        scale = scale_y if sub == "y" else 1.0
        maps[sub] = synthetic.write_sample(root, sub, DATETIMES[sub], FRACTIONS[sub], PHASES, q, scale=scale,
                                           seed=10 + k, mixtures=MIXTURES)
    os.makedirs(os.path.join(root, "cif"), exist_ok=True)
    for name, a in list(PHASES.items()) + list(LOOKALIKES.items()) + list(OFFSETS.items()):
        synthetic.write_cubic_cif(os.path.join(root, "cif", name + ".cif"), a)
    return maps


def _analyse(root, subfolders, out, seed, num_comp=3, percentile=90, rescale=True, length=LENGTH, q_range=Q_RANGE):
    from .radial_profile import radial_profile_analysis
    run = _quiet(radial_profile_analysis, root, subfolders, length, 10, None, [], [], verbose=False, output_dir=out)
    _quiet(run.basic_setup, [], q_range[0], q_range[1], visual=False)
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
    masks, _, _ = run._component_masks(rule, st["percentile_threshold"], st["share_threshold"], st["weak_measure"],
                                       st["weak_limit"])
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


def _margin_labels(run, cif_dir, sample_index, candidates=("A", "B"), rule="margins"):
    """Labels with margins (or, rule="together", the labels read together; sendepsic.labels) of one sample's components, from their mask-mean profiles, with
    the planted rings' width declared as the ring width. Returns {component: row of the label table}."""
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
    cifs = [os.path.join(cif_dir, n + ".cif") for n in candidates]
    _quiet(pa.phase_matching_initialization, str_path=cifs, target_structures=list(candidates), profile=np.array(profiles),
           num_comp=len(profiles), num_sub=1, crop_q=[0.15, Q_RANGE[1]], profile_step=STEP)
    _quiet(pa.MMAD_matching, profile_step_list=None, profile_step_sig_figs=[3], profile_prominence=1e-6, max_num_peaks=3,
           xrd_step_list=[0.0005], xrd_broadening_list=[0.006], xrd_prominence_list=[0.005], num_good_match=2)
    _quiet(pa.best_match_frequency)
    table = _quiet(pa.label_with_margins if rule == "margins" else pa.label_together, ring_width=PLANTED_RING_WIDTH)
    return {comps[k]: r for k, (_, r) in enumerate(table.iterrows())}


def _ring_profile(q, rings, heights, sigma=0.006, noise=0.002, rng=None):
    """A planted component profile: Gaussian rings on the diffuse hump, with noise."""
    line = sum(h * np.exp(-0.5 * ((q - g) / sigma) ** 2) for g, h in zip(rings, heights))
    line = line + 0.2 * synthetic.diffuse_profile(q)
    return np.clip(line + (0 if rng is None else noise * rng.normal(size=q.size)), 0, None)


FEW_RINGS_FACTOR = 1.015       # the planted components' rings sit 1.5% off A's CIF
FOREIGN_RINGS = ((0.300, 0.470), (0.325, 0.660))   # two components on no ring of A or B


def few_ring_profiles(seed=0):
    """Seven planted components as the films give them: five show two clear rings of A and a weak third one
    (n2 of its rings sqrt(n2)/a), two show rings of neither A nor B. Returns (profiles, what each is)."""
    q = np.arange(LENGTH) * STEP
    rng = np.random.default_rng(seed)
    ring = lambda n2: FEW_RINGS_FACTOR * np.sqrt(n2) / PHASES["A"]
    shown = [(1, 4, 2), (2, 8, 3), (3, 6, 1), (4, 1, 5), (5, 2, 6)]
    profiles = [_ring_profile(q, [ring(n) for n in s], (1.0, 0.15, 0.012), rng=rng) for s in shown]
    profiles += [_ring_profile(q, f, (1.0, 0.15), rng=rng) for f in FOREIGN_RINGS]
    return np.array(profiles), ["A"] * len(shown) + ["none"] * len(FOREIGN_RINGS)


def few_ring_labels(out_dir, cif_dir, candidates=("A", "B", "A_big", "A_10pct"), seed=0):
    """The planted few-ring components labeled with both rules: (labels with margins, labels read together, truth)."""
    from .phase import phase_analysis
    profiles, truth = few_ring_profiles(seed)
    pa = _quiet(phase_analysis, output_dir=os.path.join(out_dir, "runs_few_rings"))
    _quiet(pa.phase_matching_initialization, str_path=[os.path.join(cif_dir, n + ".cif") for n in candidates],
           target_structures=list(candidates), profile=profiles, num_comp=len(profiles), num_sub=1,
           crop_q=[0.15, Q_RANGE[1]], profile_step=STEP)
    _quiet(pa.MMAD_matching, profile_step_list=None, profile_step_sig_figs=[3], profile_prominence=1e-6, max_num_peaks=3,
           xrd_step_list=[0.0005], xrd_broadening_list=[0.006], xrd_prominence_list=[0.005], num_good_match=2)
    _quiet(pa.best_match_frequency)
    return (_quiet(pa.label_with_margins, ring_width=PLANTED_RING_WIDTH),
            _quiet(pa.label_together, ring_width=PLANTED_RING_WIDTH), truth)


def random_ring_samples(cif_dir, samples=100, components=7, candidates=("A", "B", "A_big"), draws=400, seed=0):
    """The share of samples made of random rings in which a structure is accepted (any label is wrong)."""
    from .labels import read_together
    from .utils import cif_rings
    lo, hi = 0.15, Q_RANGE[1]
    refl = {n: cif_rings(os.path.join(cif_dir, n + ".cif"), lo / 1.05, hi / 0.95)[0] for n in candidates}
    rng = np.random.default_rng(seed)
    wrong = 0
    for _ in range(samples):
        comps = {}
        for c in range(components):
            while True:
                q = rng.uniform(lo + STEP, hi - STEP, 3)
                if np.min(np.diff(np.sort(q))) > 2 * STEP:
                    break
            comps["LV%d" % (c + 1)] = {"q": q, "q_error": np.array([1e-4, 1e-3, 5e-3]), "significance": np.array([300.0, 20.0, 1.5]),
                                       "clear": np.array([True, True, False])}
        rows, _, _ = read_together(comps, refl, (lo + STEP, hi - STEP), STEP, draws=draws)
        wrong += any(r["structure"] is not None for r in rows.values())
    return wrong / samples


def leader_samples(cif_dir, samples=40, components=7, draws=400, seed=0):
    """Planted rings of A read together against A, B, A_big and A_2pct (a look-alike 2% off A, inside the scale
    bound), with leading_phase. Returns a list of (status, label, candidates, leader, lead) per component."""
    from .labels import read_together, leading_phase
    from .utils import cif_rings
    lo, hi = 0.15, Q_RANGE[1]
    refl = {n: cif_rings(os.path.join(cif_dir, n + ".cif"), lo / 1.05, hi / 0.95)[0] for n in ("A", "B", "A_big", "A_2pct")}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(samples):
        rings = refl["A"] * rng.uniform(0.96, 1.04)
        rings = rings[(rings > lo + STEP) & (rings < hi - STEP)]
        comps = {}
        for c in range(components):
            while True:
                q = rng.choice(rings, 3, replace=False) * (1 + rng.normal(0, 0.0015, 3))
                if np.min(np.diff(np.sort(q))) > 2 * STEP:
                    break
            e = np.array([1e-4, 8e-4, 4.5e-3])
            comps["LV%d" % (c + 1)] = {"q": q + rng.normal(0, 1, 3) * e * np.array([1, 1, 0.4]), "q_error": e,
                                       "significance": np.array([300.0, 20.0, 1.5]), "clear": np.array([True, True, False])}
        rows, rounds, _ = read_together(comps, refl, (lo + STEP, hi - STEP), STEP, draws=draws)
        for c, p in comps.items():
            r = rows[c]
            lp = leading_phase(p, r, rounds, refl)
            status = "labeled" if r["structure"] and not r["rivals"] else "undecided" if r["structure"] else "none"
            out.append((status, r["structure"], sorted([r["structure"]] + list(r["rivals"])) if r["structure"] else [],
                        lp["leading_phase"], lp["lead"]))
    return out


# three films with the same phase A in large, small and rare small grains: A's area fraction and the size of its regions
# (synthetic.label_map's smooth, pixels); B covers 30% of each
GRAIN_FILMS = {"large grains": (0.10, 3.0), "small grains": (0.10, 0.8), "rare small grains": (0.03, 0.8)}


def grain_size_profiles(out_dir, seed=0):
    """Phase A's averaged profile in GRAIN_FILMS, fitted together (three 64 x 64 scans a film, every grain with its own
    ring heights), averaged over the mask pixels and over the areas (DBSCAN and outlines, the notebooks' settings).
    Returns a table: film, average_over, left_out (share of the mask pixels in no area), false_left_out (share of
    these that are not A), error (difference from the mean of the planted A pixels without noise, at the best common
    scale, RMS over q, relative to the strongest ring; nan without pixels) and label (read together, candidates A and B)."""
    from .phase import phase_analysis
    q, rng = np.arange(LENGTH) * STEP, np.random.default_rng(seed)
    root, truth, is_a = os.path.join(out_dir, "data_grains"), {}, {}
    for k, (film, (fraction, smooth)) in enumerate(GRAIN_FILMS.items()):
        total, is_a[film] = [], []
        for d in range(3):
            dt = "202602%02d_00000%d" % (k + 1, d + 1)
            labels = synthetic.label_map((64, 64), {"A": fraction, "B": 0.30}, rng, smooth=smooth)
            clean = synthetic.write_scan(os.path.join(root, film, dt), dt, labels, PHASES, q, noise=0.05, rng=rng, grain_spread=0.7)
            is_a[film].append(labels == "A")
            total.append(clean[labels == "A"])
        truth[film] = np.concatenate(total).mean(axis=0) - synthetic.diffuse_profile(q)
    films = list(GRAIN_FILMS)
    run = _analyse(root, films, os.path.join(out_dir, "runs_grains"), seed=1)
    lv = _component_phase(run).index("A")
    cif_dir = os.path.join(out_dir, "data_grains_cif")
    os.makedirs(cif_dir, exist_ok=True)
    for name, a in PHASES.items():
        synthetic.write_cubic_cif(os.path.join(cif_dir, name + ".cif"), a)
    lo, hi = int(round(Q_RANGE[0] / STEP)), int(round(Q_RANGE[1] / STEP))
    rows = []
    for over in ("mask", "areas"):
        _quiet(run.single_phase_investigation, visual=False, virtual_4D=False, areas=True, average_over=over, eps=4.0,
               min_sample=20, boundary_method="custom", fill_method="path")
        keys = ["sub_index_%d_LV%d" % (i + 1, l + 1) for i in range(len(films)) for l in range(run.num_comp)]
        profiles = np.array([run.mean_rvp[k] / max(run.num_pixel[k], 1) for k in keys])
        pa = _quiet(phase_analysis, output_dir=os.path.join(out_dir, "runs_grains", "phase"))
        _quiet(pa.phase_matching_initialization, str_path=[os.path.join(cif_dir, n + ".cif") for n in PHASES],
               target_structures=list(PHASES), profile=profiles, num_comp=run.num_comp, num_sub=len(films),
               crop_q=[0.15, Q_RANGE[1]], profile_step=STEP, sample_names=films, averaged_over=over)
        labels = _quiet(pa.label_together, ring_width=PLANTED_RING_WIDTH).set_index(["sample_name", "component"])["label"]
        for i, film in enumerate(films):
            key = "sub_index_%d_LV%d" % (i + 1, lv + 1)
            error = np.nan
            if run.num_pixel[key]:
                p, t = (run.mean_rvp[key] / run.num_pixel[key] - synthetic.diffuse_profile(q))[lo:hi], truth[film][lo:hi]
                error = float(np.sqrt(np.mean((p / ((p @ t) / (t @ t)) - t) ** 2)) / t.max())
            out = false = 0
            for j in range(3):
                mask = np.asarray(run.thresh_coeff_split[lv][i][j]) > 0
                inside = np.zeros_like(mask)
                for points in run.pos_lv_pixel_split[i][j][key]:
                    if len(points):
                        inside[points[:, 0], points[:, 1]] = True
                out += int((mask & ~inside).sum())
                false += int((mask & ~inside & ~is_a[film][j]).sum())
            rows.append(dict(film=film, average_over=over, left_out=out / run.component_num_pixel[key],
                             false_left_out=false / max(out, 1), error=error, label=labels[(film, "LV%d" % (lv + 1))]))
    return pd.DataFrame(rows)


# films of cubic FAPbI3 that differs from its CIF, read with the unchanged CIFs (synthetic.altered's changes)
CIF_FILMS = {"as the CIF": {}, "3% off": {"q_factor": 1.03}, "4.7% off": {"q_factor": 1.047}, "5.3% off": {"q_factor": 1.053},
             "6% off": {"q_factor": 1.06}, "shape 1% off": {"shape": 1.01}, "atoms moved": {"moved": 0.05}}
CIF_CANDIDATES = {"cubic_FAPbI3": synthetic.CUBIC_FAPBI3, "PbI2_2H": synthetic.PBI2_2H, "PbI2_3R": synthetic.PBI2_3R}
CIF_STEP, CIF_LENGTH, CIF_RANGE = 0.0095, 72, (0.133, 0.60)      # q step, channels and q range close to the ctrl films'
CIF_AU_RING_WIDTH = 0.05                                         # the ring width of their Au scan (1/Å)
WRONG_LABEL_SHARE = 0.2        # a label is wrong when a smaller share of the component's mask pixels holds the phase


def cif_error_film(out_dir, film, seed=0, missing=(), cif_paths=None, num_comp=6, shape=(64, 64), fractions=None, grain_size=5.0,
                   **label_settings):
    """One film of CIF_FILMS from the scans to the labels: three scans of grains (synthetic.write_grain_scan; by default 60%
    cubic FAPbI3 with the film's change, 15% PbI2 2H, the rest without a crystal), one fit, the averages over the mask pixels
    and the labels read together with the unchanged CIFs. missing: candidates left out of the library. cif_paths: CIF files
    to read instead ({name: path}; their names must be the planted ones for label_share). Returns (label table, phase_analysis
    object). The table also has planted, the phase that holds most of the component's mask pixels, planted_share, and
    label_share, the share of the mask pixels that hold the labeled phase: a label with next to none is wrong."""
    fractions = fractions or {"cubic_FAPbI3": 0.60, "PbI2_2H": 0.15}
    q, rng = np.arange(CIF_LENGTH) * CIF_STEP, np.random.default_rng(seed)
    folder = os.path.join(out_dir, "cif_film_%s_%d%s" % (film.replace(" ", "_").replace("%", "pct"), seed, "_missing" if missing else ""))
    root, truth = os.path.join(folder, "data"), []
    planted = {n: synthetic.altered(CIF_CANDIDATES[n], seed=seed, **(CIF_FILMS[film] if n == "cubic_FAPbI3" else {})) for n in fractions}
    phases = {n: synthetic.reflections(s, q[-1] + 0.02) for n, s in planted.items()}
    for d in range(3):
        dt = "20260301_00000%d" % (d + 1)
        labels, grains = synthetic.grain_map(shape, fractions, grain_size, rng)
        synthetic.write_grain_scan(os.path.join(root, "film", dt), dt, labels, grains, phases, q, rng=rng)
        truth.append(labels)
    if cif_paths is None:
        os.makedirs(os.path.join(folder, "cif"), exist_ok=True)
        cif_paths = {n: synthetic.write_cif(os.path.join(folder, "cif", n + ".cif"), s) for n, s in CIF_CANDIDATES.items()}
    run = _analyse(root, ["film"], os.path.join(folder, "runs"), seed=1, num_comp=num_comp, length=CIF_LENGTH, q_range=CIF_RANGE)
    _quiet(run.single_phase_investigation, visual=False, virtual_4D=False)
    keys = ["sub_index_1_LV%d" % (lv + 1) for lv in range(num_comp)]
    profiles = np.array([run.mean_rvp[k] / max(run.num_pixel[k], 1) for k in keys])
    table, pa = cif_film_labels(profiles, {n: p for n, p in cif_paths.items() if n not in missing}, film,
                                os.path.join(folder, "phase"), averaged_over=run.average_over, **label_settings)
    held = []
    for lv in range(num_comp):
        mask = [np.asarray(run.thresh_coeff_split[lv][0][j]) > 0 for j in range(3)]
        found, count = np.unique(np.concatenate([truth[j][mask[j]] for j in range(3)]).astype(str), return_counts=True)
        held.append(dict(zip(found, count / max(count.sum(), 1))) or {"none": 0.0})
    return add_planted(table, held), pa


def cif_film_labels(profiles, cif_paths, film, out_dir, averaged_over=None, **label_settings):
    """The labels read together of one film's averaged profiles with the CIFs cif_paths ({name: path}):
    (label table, phase_analysis object)."""
    from .phase import phase_analysis
    pa = _quiet(phase_analysis, output_dir=out_dir)
    _quiet(pa.phase_matching_initialization, str_path=list(cif_paths.values()), target_structures=list(cif_paths), profile=profiles,
           num_comp=len(profiles), num_sub=1, crop_q=list(CIF_RANGE), profile_step=CIF_STEP, sample_names=[film], averaged_over=averaged_over)
    return _quiet(pa.label_together, **dict({"ring_width": CIF_AU_RING_WIDTH}, **label_settings)), pa


def add_planted(table, held):
    """The label table with planted, planted_share and label_share (cif_error_film); held: one {phase: share of the mask
    pixels} per component."""
    table["held"] = held
    table["planted"] = [max(h, key=h.get) for h in held]
    table["planted_share"] = [max(h.values()) for h in held]
    table["label_share"] = [h.get(r["label"], 0.0) if r["status"] == "labeled" else np.nan for h, (_, r) in zip(held, table.iterrows())]
    return table


def _family_labels(out_dir, cif_dir):
    """Labels with margins of three planted profiles, matched against A and B: B's (100) ring with its second
    and third orders only (FAMILY), the whole A pattern and the whole B pattern, each with counting-like noise.
    Returns the label table."""
    from .phase import phase_analysis
    q = np.arange(LENGTH) * STEP
    rng = np.random.default_rng(5)
    family = sum(np.exp(-0.5 * ((q - g) / 0.006) ** 2) / (1.0 + 0.5 * k) for k, g in enumerate(FAMILY))
    profiles = [family, synthetic.phase_profile(q, PHASES["A"]), synthetic.phase_profile(q, PHASES["B"])]
    profiles = np.array([p + synthetic.diffuse_profile(q) + 0.01 * rng.normal(size=q.size) for p in profiles])
    profiles = np.clip(profiles, 0, None)
    pa = _quiet(phase_analysis, output_dir=os.path.join(out_dir, "runs_family"))
    cifs = [os.path.join(cif_dir, n + ".cif") for n in PHASES]
    _quiet(pa.phase_matching_initialization, str_path=cifs, target_structures=list(PHASES), profile=profiles,
           num_comp=len(profiles), num_sub=1, crop_q=[0.15, Q_RANGE[1]], profile_step=STEP)
    _quiet(pa.MMAD_matching, profile_step_list=None, profile_step_sig_figs=[3], profile_prominence=1e-6, max_num_peaks=3,
           xrd_step_list=[0.0005], xrd_broadening_list=[0.006], xrd_prominence_list=[0.005], num_good_match=2)
    _quiet(pa.best_match_frequency)
    return _quiet(pa.label_with_margins, ring_width=PLANTED_RING_WIDTH)


def _beam_matrix(direction):
    """An orientation matrix (columns: the crystal directions along scan x, scan y and the beam) whose beam
    column is the given crystal direction."""
    b = np.asarray(direction, dtype=float)
    b = b / np.linalg.norm(b)
    helper = np.array([1.0, 0.0, 0.0]) if abs(b[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(helper, b)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(b, x), b])


def _orientation_map(directions):
    """A stand-in for py4DSTEM's orientation map: one match per pattern (or pixel), every one indexed.
    directions: (..., 3) beam directions."""
    from types import SimpleNamespace
    d = np.asarray(directions, dtype=float)
    m = np.array([_beam_matrix(v) for v in d.reshape(-1, 3)]).reshape(d.shape[:-1] + (1, 3, 3))
    return SimpleNamespace(matrix=m, corr=np.ones(d.shape[:-1] + (1,)))


SYNTHESIS_SCANS = ["20260101_000001", "20260101_000002"]


def planted_synthesis_inputs(fit_id="planted"):
    """Inputs for the synthesis with planted orientations: one sample x, two 4 x 4 scans, two components that
    are both phase A (as in the fifth batch's finding, where two components with one label got the same cells).
    In scan 1, LV1 holds the left half and LV2 the right half; in scan 2, LV1 the top and LV2 the bottom.
    Per-area ACOM result (one dataset per component): LV1's areas are along <001> (300 px in scan 1, 200 px in
    scan 2) plus one area along <011> (100 px, scan 1); LV2's areas are along <111> (250 and 150 px).
    Whole-scan ACOM result for scan 1: the left half along <001>, the right half along <111>.
    Returns (rpa, pa, per-area result, whole-scan result)."""
    from types import SimpleNamespace
    left = np.zeros((4, 4), bool); left[:, :2] = True
    top = np.zeros((4, 4), bool); top[:2] = True
    masks = [[[left, top]], [[~left, ~top]]]
    rpa = SimpleNamespace(subfolders=["x"], num_comp=2, thresh_coeff_split=masks, fit_id=fit_id,
                          loaded_data_path=[["/planted/%s_azimuthal_var.hspy" % d for d in SYNTHESIS_SCANS]],
                          mask_settings={"description": "planted masks"})
    labels = pd.DataFrame([dict(sample="SI1", sample_name="x", component="LV%d" % k, status="labeled", label="A",
                                candidates="A", fit_id=fit_id) for k in (1, 2)])
    pa = SimpleNamespace(margin_labels=labels, together_labels=labels.copy(), fit_id=fit_id,
                         margin_settings={"scale_bound": 0.05}, together_settings={"scale_bound": 0.05, "chance_limit": 0.05},
                         cif_library_id="planted-library")
    per_area = {}
    areas = {1: [((0, 0, 1), 0, 0, 300), ((0, 1, 1), 0, 1, 100), ((0, 0, 1), 1, 0, 200)],
             2: [((1, 1, 1), 0, 0, 250), ((1, 1, 1), 1, 0, 150)]}
    for lv, rows in areas.items():
        name = "run_2D_DP_sub_index_1_LV%d_clustering" % lv
        per_area[name + "_orientation_maps"] = {"A": _orientation_map([r[0] for r in rows])}
        per_area[name + "_num_pixel"] = np.array([r[3] for r in rows])
        per_area[name + "_source"] = dict(scan=[SYNTHESIS_SCANS[r[1]] for r in rows],
                                          file_index=np.array([r[1] for r in rows]), area=np.array([r[2] for r in rows]))
        per_area[name + "_fit_id"] = fit_id
        per_area[name + "_settings"] = dict(threshold_mode="relative", disk_threshold=0.1, beam_energy_kv=300, layout="list")
    beams = np.zeros((4, 4, 3)); beams[:, :2] = (0, 0, 1); beams[:, 2:] = (1, 1, 1)
    whole = {SYNTHESIS_SCANS[0] + "_orientation_maps": {"A": _orientation_map(beams)}}
    return rpa, pa, per_area, whole


def _synthesis_orientations(cif_dir):
    """The synthesis's orientation cells on planted_synthesis_inputs: {route: {(scan, component): beam cell}},
    with the cell the whole scan gives (what every component got before the fourteenth batch)."""
    import py4DSTEM
    from .synthesis import synthesis_table, phase_info, _orientation_cells
    crystal = _quiet(py4DSTEM.process.diffraction.Crystal.from_CIF, os.path.join(cif_dir, "A.cif"))
    infos = {"A": phase_info(crystal)}
    rpa, pa, per_area, whole = planted_synthesis_inputs()
    out = {}
    for route, acom in (("per-area", per_area), ("whole-scan", whole)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t, _ = synthesis_table(rpa, pa, acom, infos=infos)
        out[route] = {(r["Scan"], r["Component"]): (r["Beam (Out-of-Plane)"], r["Orientation From"])
                      for _, r in t.iterrows()}
    m = whole[SYNTHESIS_SCANS[0] + "_orientation_maps"]["A"]
    out["whole scan, every pixel"] = _orientation_cells(m.matrix[..., 0, :, :].reshape(-1, 3, 3), np.ones(16),
                                                        np.ones(16), infos["A"])[0]
    return out


def _phase_of_run(run, cif_dir, candidates=("A", "B")):
    """Labels with margins of every sample's components of one run, with the run's fit ID (as the notebooks pass
    it from the saved profiles). A component with an empty mask in a sample has a zero profile ("no profile")."""
    from .phase import phase_analysis
    profiles = []
    for si in range(len(run.subfolders)):
        for lv in range(run.num_comp):
            line = np.asarray(run.lv_line_sub[lv][si], dtype=float)
            profiles.append(line if np.all(np.isfinite(line)) else np.zeros_like(line))
    pa = _quiet(phase_analysis, output_dir=os.path.join(os.path.dirname(run.run_dir), "phase_of_run"))
    _quiet(pa.phase_matching_initialization, str_path=[os.path.join(cif_dir, n + ".cif") for n in candidates],
           target_structures=list(candidates), profile=np.array(profiles), num_comp=run.num_comp,
           num_sub=len(run.subfolders), crop_q=[0.15, Q_RANGE[1]], profile_step=STEP,
           sample_names=list(run.subfolders), fit_id=run.fit_id)
    _quiet(pa.MMAD_matching, profile_step_list=None, profile_step_sig_figs=[3], profile_prominence=1e-6, max_num_peaks=3,
           xrd_step_list=[0.0005], xrd_broadening_list=[0.006], xrd_prominence_list=[0.005], num_good_match=2)
    _quiet(pa.best_match_frequency)
    _quiet(pa.label_with_margins, ring_width=PLANTED_RING_WIDTH)
    _quiet(pa.label_together, ring_width=PLANTED_RING_WIDTH)
    return pa


def _scan_labels(run, maps):
    """The planted label map of every loaded scan, in loading order."""
    return [maps[sub][os.path.basename(path)[:15]] for i, sub in enumerate(run.subfolders) for path in run.loaded_data_path[i]]


def _weak_flags(run, measure):
    """Pixels the weak-pattern check flags with one measure at its planted limit, per scan (loading order)."""
    return [~(v <= WEAK_LIMITS[measure]) for v in run._weak_values(measure)]


def write_calibration_data(root):
    """Sample x with its third scan's q step written 2% too large, and the Au reference (true step) in
    root/au_xgrating. Returns (label maps, name of the planted scan, Au reference folder)."""
    q = np.arange(LENGTH) * STEP
    maps = synthetic.write_sample(root, "x", DATETIMES["x"], FRACTIONS["x"], PHASES, q, seed=10, mixtures=MIXTURES)
    wrong = DATETIMES["x"][2]
    synthetic.write_scan(os.path.join(root, "x", wrong), wrong, maps[wrong], PHASES, q, rng=np.random.default_rng(99),
                         mixtures=MIXTURES, file_step=STEP * (1 + CALIBRATION_ERROR))
    au = os.path.join(root, "au_xgrating")
    synthetic.write_au_reference(au, "20260101_000000", STEP)
    return {"x": maps}, wrong, au


def _ring_offset(run, scan_name):
    """Largest distance (1/Å) between phase A's planted rings from 0.4 to 0.72 1/Å and the peaks of a scan's
    mean variance profile near them (peak positions refined by a parabola through three channels)."""
    j = [os.path.basename(p)[:15] for p in run.loaded_data_path[0]].index(scan_name)
    sig = run.radial_var_split[0][j]
    profile = np.asarray(sig.data, dtype=float).mean(axis=(0, 1))
    step = sig.axes_manager[-1].scale
    q = np.arange(len(profile)) * step
    worst = 0.0
    for ring in synthetic.ring_positions(PHASES["A"], 0.72):
        if ring < 0.4:
            continue
        window = np.where(np.abs(q - ring) <= 0.025)[0]
        k = window[np.argmax(profile[window])]
        a, b, c = profile[k - 1], profile[k], profile[k + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        worst = max(worst, abs((k + shift) * step - ring))
    return worst


def _calibration_run(root, out, **kwargs):
    from .radial_profile import radial_profile_analysis
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = _quiet(radial_profile_analysis, root, ["x"], LENGTH, 10, None, [], [], verbose=False, output_dir=out, **kwargs)
    return run, [str(w.message) for w in caught]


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

    fits, fits_diff, fits_joined = {}, {}, {}
    for rescale in (True, False):
        fits[rescale] = (_analyse(data, ["x", "y"], runs, seed=7, rescale=rescale),
                         _analyse(data2, ["x", "y"], runs, seed=7, rescale=rescale))
        fits_diff[rescale] = _analyse(data, ["x", "y", "x2"], runs, seed=7, rescale=rescale)
        fits_joined[rescale] = _analyse(data, ["x", "y", "c"], runs, seed=7, rescale=rescale)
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

    # every output names the fit that made it; the ID changes with the seed, the count and the samples
    r5 = _analyse(data, ["x", "c"], runs, seed=7)
    _quiet(r1.mask_rule_comparison, n_boot=200)
    _quiet(r1.sample_contrasts)
    _quiet(r1.sample_contrasts, all_rules=True)
    tables = ("per_scan_table.csv", "per_sample_summary.csv", "mask_rule_comparison.csv", "mask_rule_summary.csv",
              "sample_contrasts.csv", "sample_contrasts_all_rules.csv")
    named = {t: sorted(set(pd.read_csv(os.path.join(r1.run_dir, t))["fit_id"].astype(str))) for t in tables}
    tables_ok = all(v == [r1.fit_id] for v in named.values())
    with open(os.path.join(r1.run_dir, "run_record.json"), encoding="utf-8") as f:
        steps = json.load(f)["steps"]
    record_ok = any(st["step"] == "NMF_decompose" and st.get("resolved", {}).get("fit_id") == r1.fit_id for st in steps)
    first_id = r2.fit_id
    _quiet(r2.NMF_decompose, 3, verbose=False, seed=8)
    other_seed = r2.fit_id
    _quiet(r2.NMF_decompose, 4, verbose=False, seed=7)
    other_count = r2.fit_id
    ids_ok = first_id == r1.fit_id and len({r1.fit_id, other_seed, other_count, r5.fit_id}) == 4
    add("Every output names the fit that made it", "-", True, _status(tables_ok and record_ok and ids_ok),
        "%d of %d tables carry the fit's ID only; run record: %s; same scans and seed give the same ID: %s; another seed, "
        "count or sample list gives a new one: %s" % (sum(v == [r1.fit_id] for v in named.values()), len(tables), record_ok,
                                                       first_id == r1.fit_id, len({r1.fit_id, other_seed, other_count, r5.fit_id}) == 4),
        "-", "fit %s of x and y, seed 7; refitted with seed 8 (%s), with 4 components (%s), and x with c (%s)"
        % (r1.fit_id, other_seed, other_count, r5.fit_id))

    # runs from different fits are not combined
    joined = combine_runs([r1.run_dir, r2.run_dir])   # r2's saved table is from its first fit, the same as r1's
    try:
        combine_runs([r1.run_dir, r5.run_dir])
        refused = False
    except ValueError:
        refused = True
    add("Runs from different fits are not combined", "-", True, _status(refused and len(joined) == len(r1.scan_table)),
        "two runs of the same fit join into %d rows (one fit's %d): %s; a fit of x and y with a fit of x and c is refused: %s"
        % (len(joined), len(r1.scan_table), len(joined) == len(r1.scan_table), refused), "-",
        "sendepsic.compare.combine_runs on the runs' per_scan_table.csv")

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
            for (sub, ph), g in m.groupby(["sample", "phase"]):
                f = g["measured"].to_numpy()
                lo, hi = t_interval(f)
                target = g["planted"].mean()
                if not lo <= target <= hi:
                    missed.append("%s %s (planted %.0f%%, interval %.1f-%.1f%%)" % (sub, ph, 100 * target, 100 * lo, 100 * hi))
                worst_cov = max(worst_cov, abs(f.mean() - target))
            add("The scan-to-scan interval covers the planted fraction", rule, rescale, _status(not missed),
                ("all 4 intervals cover" if not missed else "%d of 4 intervals miss: " % len(missed) + "; ".join(missed)),
                "the rule choice (decision 2)", "t 95%% interval of the mean over each sample's 3 scans (planted "
                "50%%, 45%% and 55%% for its main phase); largest gap between mean and planted %.1f points" % (100 * worst_cov))

            # a planted difference between samples is found (x against y), and none where none is planted (x
            # against x2), from one joint fit of x, y and x2
            md, _ = _measured(fits_diff[rescale], maps, rule)
            contrasts = sample_contrasts(md.rename(columns={"phase": "component", "measured": "fraction"}))
            planted = md.groupby(["sample", "phase"])["planted"].mean()
            wrong, parts = [], []
            for _, c in contrasts.iterrows():
                if c["sample_b"] == "x2" and c["sample_a"] == "y":
                    continue
                ph, a, b = c["component"], c["sample_a"], c["sample_b"]
                should_differ = (a, b) == ("x", "y")
                sign = np.sign(planted[(a, ph)] - planted[(b, ph)])
                ok = (bool(c["excludes_zero"]) and np.sign(c["difference"]) == sign) if should_differ else not c["excludes_zero"]
                parts.append("%s − %s %s %+.1f (%+.1f to %+.1f)" % (a, b, ph, 100 * c["difference"], 100 * c["ci_low"],
                                                                     100 * c["ci_high"]))
                if not ok:
                    wrong.append("%s − %s %s" % (a, b, ph))
            add("A planted difference between samples is found, and none where none is planted", rule, rescale,
                _status(not wrong), ("as planted" if not wrong else "wrong: " + ", ".join(wrong)) + "; " + "; ".join(parts),
                "the rule choice (decision 2)", "one joint fit of x, y and x2 (x2 repeats x's fractions); Welch t 95% "
                "intervals over 3 scans each, in points; x and y should differ in both phases with the planted sign, x and "
                "x2 in neither")

            # adding a sample to the fit leaves the others' fractions
            mj, _ = _measured(fits_joined[rescale], maps, rule)
            merged = m.merge(mj, on=["sample", "scan", "phase"], suffixes=("", "_joined"))
            moved = (merged["measured_joined"] - merged["measured"]).abs()
            moved_out = (merged["measured_outside_overlap_joined"] - merged["measured_outside_overlap"]).abs()
            worst = merged.loc[moved.idxmax()]
            add("Adding a sample to the fit leaves the others' fractions", rule, rescale,
                _status(moved.max() <= TOLERANCES["joined_sample"]),
                "fractions of x and y move by up to %.1f points (%s %s, scan %s: %.1f%% -> %.1f%%); outside the overlap "
                "regions by up to %.1f points" % (100 * moved.max(), worst["sample"], worst["phase"], worst["scan"],
                                                  100 * worst["measured"], 100 * worst["measured_joined"], 100 * moved_out.max()),
                "the rule choice (decision 2)",
                "x and y fitted together, then fitted again with the control c (A 60%, no B); same seed and count")

    # 5. a control without a phase gets no label for it (labels with margins; today's Frequency labels in the detail)
    phases5 = _component_phase(r5)
    cif_dir = os.path.join(data, "cif")
    today = _label_components(r5, cif_dir, 1)
    labels = _margin_labels(r5, cif_dir, 1)
    wrong = [lv for lv, r in labels.items() if r["status"] == "labeled" and r["label"] == "B"]
    detail = ", ".join("LV%d (%s-like): %s (today %s)" % (lv + 1, phases5[lv], r["label"], today.get(lv, "-"))
                       for lv, r in sorted(labels.items()))
    add("A control without a phase gets no label for it", "percentile", True, _status(not wrong),
        "%d of %d components of control c labeled B (today's Frequency rule: %d)" % (
            len(wrong), len(labels), sum(1 for lab in today.values() if lab == "B")),
        "decision 3 (how a phase label is decided)", "control c: A 60%, no B; matched against A and B; " + detail)

    # planted phases get their labels: A and B components labeled A and B, the diffuse one no crystalline phase
    phases1 = _component_phase(r1)
    expect = {"A": "A", "B": "B", "none": "no crystalline phase"}
    wrong, parts = [], []
    for si, sub in enumerate(r1.subfolders):
        for lv, r in sorted(_margin_labels(r1, cif_dir, si).items()):
            parts.append("%s LV%d (%s): %s" % (sub, lv + 1, phases1[lv], r["label"]))
            if r["label"] != expect[phases1[lv]]:
                wrong.append("%s LV%d" % (sub, lv + 1))
    add("Planted phases get their labels", "percentile", True, _status(not wrong),
        ("as planted" if not wrong else "wrong: " + ", ".join(wrong)) + "; " + "; ".join(parts),
        "decision 3 (how a phase label is decided)", "samples x and y; candidates A and B; ring width %.4f 1/Å declared "
        "(the planted rings' full width)" % PLANTED_RING_WIDTH)

    # a look-alike within the scale bound leaves the label undecided; one outside it does not
    wrong, parts = [], []
    for extra, want in (("A_big", "undecided between A and A_big"), ("A_2pct", "undecided between A and A_2pct"),
                        ("A_10pct", "A")):
        for si, sub in enumerate(r1.subfolders):
            for lv, r in sorted(_margin_labels(r1, cif_dir, si, candidates=("A", "B", extra)).items()):
                parts.append("with %s, %s LV%d (%s): %s" % (extra, sub, lv + 1, phases1[lv], r["label"]))
                if phases1[lv] == "A" and r["label"] != want:
                    wrong.append("%s with %s" % (sub, extra))
    add("A look-alike within the scale bound leaves the label undecided", "percentile", True,
        _status(not wrong), ("as expected" if not wrong else "wrong: " + ", ".join(wrong)) + "; " + "; ".join(parts),
        "decision 3 (how a phase label is decided)",
        "each structure is scaled by its own q factor within 5% before the first-place test and the look-alike "
        "check. A_big (a cell twice "
        "A's; its rings include all of A's) and A_2pct (a cell 2% larger, A's rings at a factor 1.02) should leave "
        "the A components undecided; A_10pct (a cell 10% larger, outside the bound) should not. Only the A "
        "components are scored; the B components (2 significant peaks) are listed as they come")

    # a CIF whose cell is 3% larger than the data's is reported with its q factor, and still gets its label
    wrong, parts, factors, unlabeled = [], [], [], []
    expect_offset = {"A": "A_offset", "B": "B", "none": "no crystalline phase"}
    for si, sub in enumerate(r1.subfolders):
        for lv, r in sorted(_margin_labels(r1, cif_dir, si, candidates=("A_offset", "B")).items()):
            qf = r["q_factor"] if isinstance(r["q_factor"], str) and r["q_factor"] else "-"
            parts.append("%s LV%d (%s): %s, q factor %s" % (sub, lv + 1, phases1[lv], r["label"], qf))
            if r["label"] != expect_offset[phases1[lv]]:
                unlabeled.append("%s LV%d (%s): %s" % (sub, lv + 1, phases1[lv], r["label"]))
            if phases1[lv] != "A":
                continue
            found = [float(v.split()[1]) for v in qf.split("; ") if v.startswith("A_offset ")]
            factors += found
            if not found or abs(found[0] - (1 + LATTICE_OFFSET)) > 0.003:
                wrong.append("%s LV%d" % (sub, lv + 1))
    add("A planted lattice offset is reported", "percentile", True, _status(not wrong),
        "A_offset's q factor on the A components: %s (planted %.3f)" % (
            ", ".join("%.3f" % f for f in factors) or "not reported", 1 + LATTICE_OFFSET) +
        ("" if not wrong else "; wrong: " + ", ".join(wrong)) + "; " + "; ".join(parts),
        "decision 3 (how a phase label is decided)",
        "candidates A_offset (A's CIF with the cell 3% larger) and B; the factor is fitted to the significant peaks "
        "within 5%")
    add("A CIF a few percent off the data still gets its label", "percentile", True, _status(not unlabeled),
        ("A components A_offset, B components B, the diffuse one no crystalline phase" if not unlabeled else
         "wrong: " + "; ".join(unlabeled)), "decision 3 (how a phase label is decided)",
        "candidates A_offset (A's CIF with the cell 3% larger) and B; each structure takes its own q factor within 5% "
        "in the first-place test (scaled_first_place). Without it (the thirteenth batch) the A components were "
        "undecided between A_offset and B")

    # a component whose peaks are orders of one reflection is flagged
    fam = _family_labels(out_dir, cif_dir)
    names = ["B (100) orders 1-3", "whole A", "whole B"]
    flags = list(fam["reflection_family"].fillna(""))
    holds = flags[0].startswith("orders 1, 2, 3 of 0.2") and not flags[1] and not flags[2]
    add("One reflection family is flagged", "-", None, _status(holds),
        "; ".join("%s: %s (%s)" % (n, f or "not flagged", lab) for n, f, lab in zip(names, flags, fam["label"])),
        "-", "planted profiles matched against A and B: B's (100) ring at %s 1/Å with its second and third orders "
        "only, and the whole A and B patterns, each on the diffuse hump with noise" % ", ".join("%g" % g for g in FAMILY))

    # the components of a sample read together: the planted scans, components with few rings, random rings
    wrong, parts = [], []
    for run, samples, phases in ((r1, (0, 1), phases1), (r5, (1,), phases5)):
        for si in samples:
            for lv, r in sorted(_margin_labels(run, cif_dir, si, rule="together").items()):
                name = "%s LV%d (%s)" % (run.subfolders[si], lv + 1, phases[lv])
                parts.append("%s: %s" % (name, r["label"]))
                if r["label"] != expect[phases[lv]] and not (run is r5 and r["label"] != "B"):
                    wrong.append(name)
    add("Read together, planted phases get their labels", "percentile", True, _status(not wrong),
        ("as planted" if not wrong else "wrong: " + ", ".join(wrong)) + "; " + "; ".join(parts), "-",
        "samples x and y, and the control c (no B; scored for B only); candidates A and B")
    alone, together, truth = few_ring_labels(out_dir, cif_dir)
    right = [r["label"] == "A" if w == "A" else r["status"] != "labeled" for (_, r), w in zip(together.iterrows(), truth)]
    factor = [float(r["q_factor"]) for (_, r), w in zip(together.iterrows(), truth) if w == "A" and r["label"] == "A"]
    ok = all(right) and all(abs(f - FEW_RINGS_FACTOR) <= 0.003 for f in factor)
    add("Components with few rings are labeled when read together", "-", None, _status(ok),
        "%d of %d right, shared q factor %s (planted %.3f): %s | with margins, each alone: %s" % (
            sum(right), len(right), "/".join(sorted({"%.3f" % f for f in factor})) or "-", FEW_RINGS_FACTOR,
            "; ".join("%s (%s): %s" % (r["component"], w, r["label"]) for (_, r), w in zip(together.iterrows(), truth)),
            "; ".join("%s: %s" % (r["component"], r["label"]) for _, r in alone.iterrows())), "-",
        "five components with two clear rings and a weak third ring of A, 1.5% off A's CIF, and two on no ring of A or B; "
        "candidates A, B, A_big (a cell twice A's, whose rings include all of A's) and A_10pct")
    share = random_ring_samples(cif_dir)
    add("Random rings get no label", "-", None, _status(share <= 0.10),
        "a structure accepted in %.0f%% of 100 samples of seven components with random rings" % (100 * share), "-",
        "chance limit 5%, counting every structure tried; 100 samples can show up to 10% by counting scatter")
    leaders = leader_samples(cif_dir)
    named = [x for x in leaders if x[0] == "labeled"]
    alike = [x for x in leaders if x[0] == "undecided"]
    same = sum(x[3] == x[1] for x in named)
    big = [x for x in alike if x[4] >= 3]
    few = [r for _, r in together.iterrows() if r["status"] == "labeled"]
    same_few = sum(r["leading_phase"] == r["label"] for r in few)
    ok = (same == len(named) and same_few == len(few) and not big and all(x[2] == ["A", "A_2pct"] for x in alike))
    add("An undecided component names its leader, never as a label", "-", None, _status(ok),
        "labeled: leader = label in %d of %d planted and %d of %d few-ring components; undecided between A and its "
        "look-alike A_2pct: %d of %d, labels kept, leads %s, leader A in %.0f%% (a coin flip, as the lead says)" % (
            same, len(named), same_few, len(few), len(alike), len(leaders),
            "%.2f–%.2f×" % (min(x[4] for x in alike), max(x[4] for x in alike)) if alike else "-",
            100 * np.mean([x[3] == "A" for x in alike]) if alike else 0), "-",
        "40 samples of seven components on A's rings, candidates A, B, A_big and A_2pct; the toy CIFs give no lead "
        "of 3× or more, so how often a large lead is right is measured on the AM paper's CIFs (labels.LEAD_GUIDE)")

    # the averaged profile of a phase does not depend on how large its grains are
    grains = grain_size_profiles(out_dir)
    for over, name in (("mask", "mask pixels"), ("areas", "areas")):
        g = grains[grains["average_over"] == over]
        ok = bool((g["error"] <= TOLERANCES["grain_size"]).all() and (g["label"] == "A").all())
        add("A phase's averaged profile does not depend on its grain size", "percentile, averaged over " + name, True, _status(ok),
            "; ".join("%s: %s, label %s" % (r["film"], "%.1f%% off the planted profile" % (100 * r["error"]) if np.isfinite(r["error"])
                                            else "no profile", r["label"]) for _, r in g.iterrows())
            + (" | mask pixels in no area: " + ", ".join("%.0f%% (%.0f%% of them truly A)" % (100 * r["left_out"], 100 * (1 - r["false_left_out"]))
                                                         for _, r in g.iterrows()) if over == "areas" else ""),
            "-" if over == "mask" else "nothing: the averages use the mask pixels now; areas serve the patterns saved per grain",
            "A in large grains (10% of the film), small grains (10%) and rare small grains (3%), B 30%, three 64 x 64 scans "
            "a film, every grain with its own ring heights; areas with eps 4 and min_sample 20; limit " + "%g%%" % (100 * TOLERANCES["grain_size"]))

    # a CIF that is not exact: films of altered cubic FAPbI3 read with the unchanged CIFs
    near = ["as the CIF", "3% off", "4.7% off", "shape 1% off", "atoms moved"]
    films = {f: cif_error_film(os.path.join(out_dir, "cif_films"), f) for f in near + ["6% off"]}
    named = {f: t[t["status"] == "labeled"] for f, (t, _) in films.items()}
    wrong = {f: int((n["label_share"] < WRONG_LABEL_SHARE).sum()) for f, n in named.items()}
    what = ("one film each (three 64 x 64 scans of grains with counted electrons; 60% cubic FAPbI3, 15% PbI2 2H): the cell as the "
            "CIF, 3% and 4.7% off in q, its shape 1% off, atoms moved by 5% of the cell; candidates cubic FAPbI3, PbI2 2H and 3R")
    add("A film whose CIF is not exact gets no wrong label", "percentile", True, _status(not sum(wrong[f] for f in near)),
        "; ".join("%s: %d labels, %d wrong" % (f, len(named[f]), wrong[f]) for f in near), "-",
        what + "; a label is wrong when under %g%% of the component's pixels hold the phase" % (100 * WRONG_LABEL_SHARE))
    cubic = {f: t[(t["planted"] == "cubic_FAPbI3") & (t["planted_share"] >= 0.8)] for f, (t, _) in films.items()}
    found = {f: float((cubic[f]["label"] == "cubic_FAPbI3").mean()) for f in near}
    add("A cubic film gets its label, also from a CIF a few percent off", "percentile", True, _status(min(found.values()) >= 0.8),
        "; ".join("%s: %d of %d" % (f, round(found[f] * len(cubic[f])), len(cubic[f])) for f in near) + " cubic components labeled",
        "an allowance for a peak's position that follows its width", what + "; components with at least 80% cubic pixels; the peaks "
        "of broad rings lie farther from their reflections than the rule allows (0.5% of q and the noise's error)")
    note = [n for n in films["6% off"][1].together_limit_notes if "cubic_FAPbI3" in n]
    beyond = films["6% off"][1].together_tests["beyond_q_factor"].dropna().tolist()
    ok = bool(note) and not len(named["6% off"]) and all(abs(b - 1.06) <= 0.005 for b in beyond)
    add("A CIF beyond the q-factor limit is named", "percentile", True, _status(ok), "; ".join(note) or "not named", "-",
        "the cell 6% off in q, the limit 5%: no label is possible, and the note says why")
    without = {}
    for f in near:
        t, pa = films[f]
        paths = {os.path.splitext(os.path.basename(p))[0]: p for p in pa.cif_files}
        m, _ = cif_film_labels(np.array(pa.profile), {n: p for n, p in paths.items() if n != "cubic_FAPbI3"}, f,
                               os.path.join(out_dir, "cif_films", "without_cubic"))
        m = add_planted(m, list(t["held"]))
        without[f] = int(((m["status"] == "labeled") & (m["label_share"] < WRONG_LABEL_SHARE)).sum())
    add("Without the right CIF no other structure gets its label", "percentile", True, _status(sum(v > 0 for v in without.values()) <= 1),
        "; ".join("%s: %d wrong labels" % kv for kv in without.items()), "-",
        "the same films read without the CIF of cubic FAPbI3; the chance limit lets about one film in twenty through (3 of 56 in a "
        "longer trial), so one of the five may show it")

    # the synthesis: each component's orientations come from its own areas
    cells = _synthesis_orientations(cif_dir)
    want = {(SYNTHESIS_SCANS[0], "LV1"): "⟨001⟩ 75%", (SYNTHESIS_SCANS[1], "LV1"): "⟨001⟩ 100%",
            (SYNTHESIS_SCANS[0], "LV2"): "⟨111⟩ 100%", (SYNTHESIS_SCANS[1], "LV2"): "⟨111⟩ 100%"}
    want_whole = {(SYNTHESIS_SCANS[0], "LV1"): "⟨001⟩ 100%", (SYNTHESIS_SCANS[0], "LV2"): "⟨111⟩ 100%"}
    ok = all(cells["per-area"][k][0].startswith(v) for k, v in want.items()) and \
        all(cells["whole-scan"][k][0].startswith(v) for k, v in want_whole.items()) and \
        cells["whole-scan"][(SYNTHESIS_SCANS[1], "LV1")][0] == "N/A"
    add("Each component's orientation comes from its own areas", "-", None, _status(ok),
        "per-area: " + "; ".join("%s %s %s from %s" % (sc[-1], lv, c, f) for (sc, lv), (c, f) in sorted(cells["per-area"].items()))
        + " | whole-scan, scan 1: " + "; ".join("%s %s" % (lv, c) for (sc, lv), (c, _) in sorted(cells["whole-scan"].items())
                                                if sc == SYNTHESIS_SCANS[0])
        + " | the whole scan, every pixel (what each component got before): " + cells["whole scan, every pixel"],
        "-", "two components of one sample, both labeled A, in two 4 x 4 scans. Per-area ACOM: LV1's areas along "
        "<001> (300 and 200 px) and one along <011> (100 px, scan 1); LV2's along <111>. Whole-scan ACOM of scan 1: "
        "left half <001> (LV1's mask), right half <111> (LV2's); scan 2 has no whole-scan result")

    # the synthesis refuses an NMF run and phase labels from different fits
    pa_same, pa_other = _phase_of_run(r1, cif_dir), _phase_of_run(r5, cif_dir)
    from .synthesis import synthesis_table
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t_same, _ = synthesis_table(r1, pa_same, None)
        try:
            synthesis_table(r1, pa_other, None)
            refused, message = False, "joined"
        except ValueError as err:
            refused, message = True, str(err)
        t_mixed, info_mixed = synthesis_table(r1, pa_other, None, allow_mixed=True, reason="planted test")
    names = refused and r1.fit_id in message and r5.fit_id in message
    per_scan = r1.scan_table.set_index(["scan", "component"])["fraction"]
    area_diff = max(abs(float(r["Area %"]) - 100 * per_scan[(r["Scan"], r["Component"])]) for _, r in t_same.iterrows())
    # the area column is printed to 0.1 points, so it may differ from the table by half of that
    holds = names and area_diff <= 0.0501 and info_mixed["fit"]["mixed"] and len(t_mixed) == len(t_same)
    add("The synthesis refuses inputs from different fits", "percentile", True, _status(holds),
        "labels from fit %s (x and c) beside the run of fit %s (x and y): refused, naming both: %s; the same fit: %d rows, "
        "area column up to %.3f points from the per-scan table; allow_mixed with a reason: joined and marked mixed: %s"
        % (r5.fit_id, r1.fit_id, names, len(t_same), area_diff, info_mixed["fit"]["mixed"]),
        "-", "the NMF run of x and y; labels with margins from its own profiles and from the fit of x and c")

    # the instrument's ring width is read from a planted Au scan
    au_json = synthetic.write_au_scan(os.path.join(out_dir, "data_au"), "20260101_000000", 0.008, AU_RING_WIDTH)
    from .reference import au_ring_width
    measured = au_ring_width(au_json, q_range=(0.3, 0.6))["width"]
    add("The instrument's ring width is read from the Au scan", "-", None,
        _status(abs(measured - AU_RING_WIDTH) <= 0.1 * AU_RING_WIDTH),
        "measured %.4f 1/Å for planted %.4f 1/Å (%+.1f%%)" % (measured, AU_RING_WIDTH, 100 * (measured / AU_RING_WIDTH - 1)),
        "-", "planted Au scan: gold's rings about an ellipse (a/b = 1.07, tilted 0.5 rad), 4 x 4 frames with counting noise")

    # 7. a 2% calibration error is detected and corrected with the Au cross-grating reference
    cal_root = os.path.join(out_dir, "data_calibration")
    _, wrong, au = write_calibration_data(cal_root)
    plain, _ = _calibration_run(cal_root, runs)
    named, messages = _calibration_run(cal_root, runs, au_reference=au)
    fixed, _ = _calibration_run(cal_root, runs, au_reference=au, au_correct=True)
    au_warn = [m for m in messages if "Au cross-grating" in m]
    others = [d for d in DATETIMES["x"] if d != wrong]
    detected = len(au_warn) == 1 and wrong in au_warn[0] and not any(d in au_warn[0] for d in others)
    before, after = _ring_offset(plain, wrong), _ring_offset(fixed, wrong)
    match = named.au_matches[0][[os.path.basename(p)[:15] for p in named.loaded_data_path[0]].index(wrong)]
    add("A 2% calibration error is detected and corrected", "-", None, _status(detected and after <= STEP / 2),
        "the warning names %s only (%+.2f%% from the Au scan): %s; its A rings sit up to %.4f 1/Å off without the "
        "reference and %.4f 1/Å off with the correction (half a channel is %.3f)"
        % (wrong, 100 * match["au_difference"], detected, before, after, STEP / 2),
        "-", "sample x with scan %s written with a q step 2%% too large; Au reference file with the true step" % wrong)

    # 8. the weak-pattern check: does it find the planted vacuum, and does it flag the same pixels when
    # one sample's intensity doubles?
    for rescale in (True, False):
        ra, rb = fits[rescale]
        labels = np.concatenate([lab.ravel() for lab in _scan_labels(ra, maps)])
        vacuum = labels == "vacuum"
        for measure in ("fit", "noise"):
            flags_a = np.concatenate([f.ravel() for f in _weak_flags(ra, measure)])
            flags_b = np.concatenate([f.ravel() for f in _weak_flags(rb, measure)])
            found, other = float(flags_a[vacuum].mean()), float(flags_a[~vacuum].mean())
            add("The weak-pattern check finds the vacuum", "%s > %g" % (measure, WEAK_LIMITS[measure]), rescale,
                _status(found >= 0.99 and other <= 0.01),
                "vacuum flagged %.1f%%, other pixels flagged %.1f%%" % (100 * found, 100 * other),
                "a measure that separates vacuum from sharp rings", "planted vacuum: 5% of each scan")
            changed = int(np.sum(flags_a != flags_b))
            add("Doubling one sample's counts leaves the weak-pattern flags", "%s > %g" % (measure, WEAK_LIMITS[measure]),
                rescale, _status(changed == 0), "%d of %d pixels flagged differently" % (changed, flags_a.size),
                "a measure that separates vacuum from sharp rings",
                "samples x and y, with y at twice the counts; its counting noise is then smaller by a factor 1.4, so a "
                "pixel near the limit can rightly cross it")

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
             "3 components, NMF seed 7. Mask rules: percentile %g; share >= %g; assign; every rule leaves out the "
             "pixels whose %s misfit is above %g (weak patterns)." % (STEP, RULE_SETTINGS["percentile_threshold"],
                                                                      RULE_SETTINGS["share_threshold"], RULE_SETTINGS["weak_measure"],
                                                                      RULE_SETTINGS["weak_limit"]), "",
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
