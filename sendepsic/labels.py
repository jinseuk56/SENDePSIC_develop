"""Phase labels with margins: a label only when it survives the measurement's own uncertainty.

The rule (label_component), for one component profile and a set of candidate structures:

(a) No crystalline phase: when the instrument's ring width is known (the session's Au cross-grating
    rings, see sendepsic.reference.au_ring_width, or a declared width), a component with no peak
    narrower than width_factor (2) ring widths gets "no crystalline phase". Only peaks that stand at
    least SIGNIFICANT (5) times the profile's noise above their surroundings count as peaks here: noise
    wiggles are narrow but are not diffraction.
(b) Uncertainty: the best structure must stay first when every peak moves within its position
    uncertainty and the q-axis is stretched within the calibration uncertainty (checked on a grid of
    shifts that includes the points where a peak meets a reflection).
    Since the fourteenth batch (the default with the measured broadening), each structure first takes its
    own best q factor within the scale bound (scale_to_peaks), as in the look-alike check below, so a CIF
    a few percent off the data does not lose to an unrelated structure.
(c) Every setting: it must come first under every screened matching setting, not only most of them.
A component failing (b) or (c) is "undecided between X and Y", naming every structure that can come
first. Then the look-alike check:
(d) a look-alike of the winner X is a candidate Y that explains every matched peak about as well as X
    does (its nearest reflection no farther than X's plus one profile bin). X keeps its label only if at
    least one of its own reflections (an X reflection with no Y reflection within one bin) is seen in the
    profile; otherwise the component is "undecided between X and Y".
    Since the thirteenth batch (the default), X and Y each first take their own best q factor within the scale
    bound (scaled_pair), and their reflections are the CIF's rings unbroadened: a few percent between the data
    and an ideal CIF, or how rings that may be absent would merge, does not decide the label. A look-alike
    then explains every significant peak about as well as X, so no significant peak tells them apart, and a
    noise-level bump near one of X's own reflections is no evidence (a large cell has rings nearly
    everywhere): every look-alike leaves the component "undecided between X and Y".

The score is today's: the sum over the component's peaks of the distance to the nearest simulated
reflection. Peak positions are fitted between channels (fit_peaks), each with an error from the profile's
own noise. cif_library_id names a set of candidate CIFs by their contents.

What the rule matches (the defaults since the thirteenth batch):
- the component's significant peaks (significant_peaks): every peak standing SIGNIFICANT (5) times the
  profile's noise above its surroundings, up to 12. A component with none is "no peak above the noise".
- each candidate simulated once, broadened to the component's own peak width (measured_broadening: the
  median full width at half height of its significant peaks, as a Gaussian sigma), instead of under each
  screened broadening. The broadening decides which reflections merge; the measured width says which merge
  in the data.
Reported beside the label:
- the q factor (fit_q_factor): how far the data's rings sit from a structure's simulated rings, as the
  factor f (data q = f x CIF q) that best fits the significant peaks within a declared bound. Real
  crystals need not match an ideal CIF (strain, composition, temperature, calibration), so a few percent is
  expected. The factor is bounded because, left free, large cells index nearly every peak; within the
  bound it is used in (b) and (d) since the fourteenth batch (the thirteenth batch reported it only).
- reflection_family: whether the significant peaks are orders of one reflection (q in ratios 1:2:3).
  Such a label rests on one spacing, which many structures share.
"""
import hashlib
import itertools
import os

import numpy as np
from scipy.signal import find_peaks, peak_widths

NO_PHASE = "no crystalline phase"
NO_PEAK = "no peak above the noise"
SIGNIFICANT = 5.0      # a peak is significant when its prominence is this many noise levels
FWHM_PER_SIGMA = 2 * np.sqrt(2 * np.log(2))
MAX_COMBINATIONS = 20000


def noise_level(line):
    """Noise of a profile from its second differences (robust to peaks): median |d2| / (0.6745 sqrt 6)."""
    d2 = np.diff(np.asarray(line, dtype=float), 2)
    return float(np.median(np.abs(d2)) / (0.6745 * np.sqrt(6))) if len(d2) else 0.0


def fit_peaks(line, step, crop, prominence, max_num_peaks):
    """The profile's peaks inside crop, as the matching finds them (the profile divided by its maximum in
    the crop, scipy find_peaks with the prominence, the max_num_peaks most prominent), each refined between
    channels by a parabola through its highest channel and the two neighbours.
    Returns a dict of arrays, most prominent first: q (1/Å), q_error (from the profile's noise, 1/Å),
    width (full width at half prominence, 1/Å), prominence (of the normalized profile), significance
    (prominence over the profile's noise level) and channel."""
    start, end = int(crop[0]), int(crop[-1])
    y = np.asarray(line, dtype=float)[start:end].copy()
    empty = {k: np.array([]) for k in ("q", "q_error", "width", "prominence", "significance", "channel")}
    if not len(y) or not np.isfinite(y).all() or y.max() <= 0:
        return empty
    y /= y.max()
    peaks, props = find_peaks(y, prominence=prominence)
    if not len(peaks):
        return empty
    order = np.argsort(props["prominences"])[::-1][:max_num_peaks]
    peaks, prom = peaks[order], props["prominences"][order]
    sigma = noise_level(y)
    shift, err = np.zeros(len(peaks)), np.zeros(len(peaks))
    for n, k in enumerate(peaks):
        a, b, c = y[k - 1], y[k], y[k + 1]
        D, N = a - 2 * b + c, a - c
        if D < 0:
            shift[n] = np.clip(0.5 * N / D, -0.5, 0.5)
            grad = np.array([0.5 * (D - N) / D ** 2, N / D ** 2, 0.5 * (-D - N) / D ** 2])
            err[n] = min(sigma * np.sqrt(np.sum(grad ** 2)), 0.5)
        else:
            err[n] = 0.5
    width = peak_widths(y, peaks, rel_height=0.5)[0] * step
    significance = prom / sigma if sigma > 0 else np.full(len(prom), np.inf)
    return {"q": (start + peaks + shift) * step, "q_error": err * step, "width": width, "prominence": prom,
            "significance": significance, "channel": start + peaks}


def significant_peaks(line, step, crop, prominence=1e-8, max_num_peaks=12, significance=SIGNIFICANT):
    """The profile's peaks that stand at least `significance` noise levels above their surroundings (up to
    max_num_peaks, most prominent first), as fit_peaks gives them. prominence is the find_peaks threshold on
    the profile divided by its maximum in the crop; a peak must pass both."""
    fp = fit_peaks(line, step, crop, prominence, max_num_peaks)
    keep = fp["significance"] >= significance
    return {k: v[keep] for k, v in fp.items()}


def measured_broadening(widths):
    """The Gaussian sigma (1/Å) of a component's peaks: the median of their full widths at half height over
    2 sqrt(2 ln 2). NaN without peaks."""
    widths = np.asarray(widths, dtype=float)
    widths = widths[np.isfinite(widths) & (widths > 0)]
    return float(np.median(widths) / FWHM_PER_SIGMA) if len(widths) else np.nan


def fit_q_factor(peaks, reflections, bound, min_peaks=2):
    """The factor f within 1 +- bound that best fits the peaks to f x reflections (data q = f x CIF q), by
    today's score (the sum of distances to the nearest reflection). The score is piecewise linear in f and
    its minimum lies where a peak meets a reflection, or at a bound, so those points are searched exactly;
    of equal scores the factor closest to 1 is kept. Returns (f, score at f, at_bound). With fewer than
    min_peaks peaks f is NaN (for a reported factor: one peak fits any reflection within the bound)."""
    p = np.asarray(peaks, dtype=float)
    r = np.asarray(reflections, dtype=float)
    r = r[r > 0]
    if len(p) < max(min_peaks, 1) or not len(r):
        return np.nan, np.nan, False
    ratios = (p[:, None] / r[None, :]).ravel()
    factors = np.unique(np.concatenate([[1.0 - bound, 1.0, 1.0 + bound],
                                        ratios[(ratios >= 1.0 - bound) & (ratios <= 1.0 + bound)]]))
    scores = np.array([score(p, f * r) for f in factors])
    best = scores.min()
    tied = factors[scores <= best + 1e-12]
    f = float(tied[np.argmin(np.abs(tied - 1.0))])
    return f, float(best), bool(np.isclose(f, 1.0 - bound) or np.isclose(f, 1.0 + bound))


def reflection_family(q, errors, tolerance):
    """Whether peaks are orders of one reflection: with the lowest peak as order 1, every peak's order is
    its q over the lowest peak's, rounded; the orders must differ, and every peak must lie within its error
    plus tolerance of its order times the fitted base (least squares over the orders). Returns (base q,
    orders) or None. Fewer than two peaks: None (see the caller for one peak)."""
    q = np.asarray(q, dtype=float)
    e = np.asarray(errors, dtype=float)
    if len(q) < 2:
        return None
    k = np.argsort(q)
    q, e = q[k], e[k]
    if q[0] <= 0:
        return None
    n = np.round(q / q[0]).astype(int)
    if np.any(n < 1) or len(set(n.tolist())) != len(n):
        return None
    base = float(np.sum(n * q) / np.sum(n * n))
    if np.all(np.abs(q - n * base) <= e + tolerance):
        return base, n.tolist()
    return None


def family_text(q, errors, tolerance):
    """The reflection-family flag of a component's significant peaks: "orders 1, 2, 3 of 0.1641 1/Å
    (d = 6.09 Å)", "one peak (d = ...)" or ""."""
    q = np.asarray(q, dtype=float)
    if len(q) == 1:
        return "one peak (d = %.2f Å)" % (1.0 / q[0]) if q[0] > 0 else "one peak"
    fam = reflection_family(q, errors, tolerance)
    if fam is None:
        return ""
    base, orders = fam
    return "orders %s of %.4f 1/Å (d = %.2f Å)" % (", ".join(str(o) for o in orders), base, 1.0 / base)


def score(peaks, reflections):
    """Today's matching score: the sum over peaks of the distance to the nearest reflection (inf without
    reflections)."""
    r = np.asarray(reflections, dtype=float)
    if not len(r):
        return np.inf
    p = np.asarray(peaks, dtype=float)
    return float(np.sum(np.min(np.abs(r[None, :] - p[:, None]), axis=1))) if len(p) else 0.0


def _shift_levels(p, e, all_reflections):
    levels = {-e, -e / 2, 0.0, e / 2, e}
    for r in all_reflections:
        if abs(r - p) <= e:
            levels.add(float(r - p))
    return sorted(levels)


def first_place(peaks, errors, reflections, stretch):
    """Which structures can come first when each peak moves within its error and the q-axis is stretched
    by up to +-stretch (a fraction). reflections: {structure: array of q}. Returns (the set that can come
    first, the nominal winners, the margin): the margin is, over the grid, the smallest lead of the nominal
    winner over the best other structure (1/Å; negative when another structure overtakes it; NaN when the
    nominal result is a tie or there is one structure)."""
    names = list(reflections)
    peaks = np.asarray(peaks, dtype=float)
    errors = np.asarray(errors, dtype=float)
    nominal = {n: score(peaks, reflections[n]) for n in names}
    best = min(nominal.values()) if nominal else np.inf
    winners = {n for n, s in nominal.items() if s <= best + 1e-12 and np.isfinite(s)}
    if not len(peaks) or not np.isfinite(best):
        return set(winners), winners, np.nan
    every = np.concatenate([np.asarray(reflections[n], dtype=float) for n in names]) if names else np.array([])
    levels = [_shift_levels(p, e, every) for p, e in zip(peaks, errors)]
    if np.prod([len(l) for l in levels]) * 3 > MAX_COMBINATIONS:
        levels = [[-e, 0.0, e] for e in errors]
    stretches = sorted({1.0 - stretch, 1.0, 1.0 + stretch})
    possible = set(winners)
    x = next(iter(winners)) if len(winners) == 1 else None
    margin = np.inf if x is not None and len(names) > 1 else np.nan
    for f in stretches:
        for shifts in itertools.product(*levels):
            moved = (peaks + np.asarray(shifts)) * f
            s = {n: score(moved, reflections[n]) for n in names}
            low = min(s.values())
            possible |= {n for n, v in s.items() if v <= low + 1e-12}
            if x is not None and len(names) > 1:
                margin = min(margin, min(v for n, v in s.items() if n != x) - s[x])
    return possible, winners, float(margin)


def scaled_pair(peaks, x_refl, y_refl, bound):
    """X's and Y's reflections, each scaled by its own best q factor within 1 +- bound (fit_q_factor, from one
    peak on), so that a few percent between the data and an ideal CIF does not decide which structure explains
    the peaks better. Returns (X scaled, Y scaled, X's factor, Y's factor); a structure without reflections
    keeps factor 1."""
    out = []
    for refl in (x_refl, y_refl):
        refl = np.asarray(refl, dtype=float)
        f = fit_q_factor(peaks, refl, bound, min_peaks=1)[0] if bound > 0 else 1.0
        f = 1.0 if not np.isfinite(f) else f
        out.append((refl * f, f))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def scale_to_peaks(peaks, reflections, bound):
    """Each structure's reflections scaled by its own best q factor within 1 +- bound (fit_q_factor, from one
    peak on), for the first-place test. reflections: {structure: array of q}. Returns ({structure: scaled q},
    {structure: factor}); a structure without reflections, or bound 0, keeps factor 1."""
    scaled, factors = {}, {}
    for name, refl in reflections.items():
        refl = np.asarray(refl, dtype=float)
        f = fit_q_factor(peaks, refl, bound, min_peaks=1)[0] if bound > 0 else 1.0
        f = 1.0 if not np.isfinite(f) else float(f)
        scaled[name], factors[name] = refl * f, f
    return scaled, factors


def own_reflections(x_refl, y_refl, tolerance):
    """Reflections of X with no Y reflection within tolerance."""
    x_refl, y_refl = np.asarray(x_refl, dtype=float), np.asarray(y_refl, dtype=float)
    if not len(y_refl):
        return x_refl
    return np.array([q for q in x_refl if np.min(np.abs(y_refl - q)) > tolerance])


def is_lookalike(peaks, x_refl, y_refl, tolerance):
    """Y explains every peak about as well as X: its nearest reflection is no farther than X's plus tolerance."""
    x_refl, y_refl = np.asarray(x_refl, dtype=float), np.asarray(y_refl, dtype=float)
    if not len(peaks) or not len(y_refl) or not len(x_refl):
        return False
    for p in peaks:
        if np.min(np.abs(y_refl - p)) > np.min(np.abs(x_refl - p)) + tolerance:
            return False
    return True


def seen(reflections, profile_peaks, tolerance):
    """The reflections with a profile peak within tolerance."""
    profile_peaks = np.asarray(profile_peaks, dtype=float)
    return [float(q) for q in reflections if len(profile_peaks) and np.min(np.abs(profile_peaks - q)) <= tolerance]


def label_text(status, candidates, label):
    if status == "labeled":
        return label
    if status in (NO_PHASE, NO_PEAK):
        return status
    return "undecided between " + " and ".join(sorted(candidates))


def no_structure_text(rounds):
    """The label where no structure was accepted in a sample (read_together's rounds): either none beats chance, or
    one does but no single component has all its deciding peaks on its rings."""
    passed = [name for r in rounds for name in r.get("passed", [])]
    if not passed:
        return "undecided: no structure beats chance"
    if len(passed) == 1:
        return "undecided: %s beats chance but fits no single component" % passed[0]
    return "undecided: %s beat chance but fit no single component" % " and ".join(passed)


def cif_library_id(paths):
    """ID of a set of CIF files from their names and contents (order does not matter). A file that cannot
    be read counts by its name only, marked as missing."""
    h = hashlib.sha256()
    for path in sorted(paths, key=os.path.basename):
        h.update(os.path.basename(path).encode())
        try:
            with open(path, "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(b"<missing>")
        h.update(b"|")
    return h.hexdigest()[:12]


# --- reading a sample's components together (label_together) ---

NOT_EXPLAINED = "not explained"
FACTOR_STEP = 0.001            # grid of the shared q factor (a fifth of the default calibration uncertainty)
RANDOM_DRAWS = 2000            # random ring sets of the chance test


def component_peaks(line, step, crop, prominence=1e-8, num_peaks=3, max_peaks=12, significance=SIGNIFICANT):
    """The peaks label_together reads from one profile: its num_peaks (3) most prominent peaks, as the Diff,
    Frequency and Median rules take them, and every further clear peak, up to max_peaks. A clear peak stands
    `significance` (5) noise levels above its surroundings. Returns fit_peaks' dict with two masks: "clear", and "decides" for the clear ones
    among the num_peaks most prominent, which decide the component's label."""
    fp = fit_peaks(line, step, crop, prominence, max_peaks)
    clear = fp["significance"] >= significance
    keep = clear | (np.arange(len(clear)) < num_peaks)
    out = {k: v[keep] for k, v in fp.items()}
    out["clear"] = clear[keep]
    out["decides"] = out["clear"] & (np.arange(int(keep.sum())) < num_peaks)
    return out


def ring_tolerance(q, q_error, calibration_uncertainty):
    """How far a peak may lie from a ring: its own position error and the calibration uncertainty (a fraction
    of q), added in quadrature."""
    return np.hypot(np.asarray(q_error, dtype=float), calibration_uncertainty * np.asarray(q, dtype=float))


def distinct_rings(q, q_error, weight, spacing):
    """The distinct rings behind the peaks of several components: the same ring seen in two components is one
    piece of evidence, not two. From the most significant peak (weight) down, a peak closer than spacing (one
    profile channel) to a ring already kept is that ring. Returns the indices of the kept peaks."""
    q = np.asarray(q, dtype=float)
    kept = []
    for k in np.argsort(-np.asarray(weight, dtype=float), kind="stable"):
        if all(abs(q[k] - q[m]) >= spacing for m in kept):
            kept.append(int(k))
    return kept


def _nearest(values, sorted_refl):
    """Distance from every value to the nearest entry of a sorted array."""
    k = np.searchsorted(sorted_refl, values)
    left = np.abs(values - sorted_refl[np.clip(k - 1, 0, len(sorted_refl) - 1)])
    right = np.abs(values - sorted_refl[np.clip(k, 0, len(sorted_refl) - 1)])
    return np.minimum(left, right)


def on_rings(q, q_error, reflections, factor, calibration_uncertainty):
    """Which peaks lie on factor x reflections, each within its ring_tolerance."""
    q = np.asarray(q, dtype=float)
    r = np.sort(np.asarray(reflections, dtype=float))
    if not len(r):
        return np.zeros(len(q), dtype=bool)
    return _nearest(q / factor, r) * factor <= ring_tolerance(q, q_error, calibration_uncertainty)


def shared_factor(q, q_error, reflections, scale_bound, calibration_uncertainty):
    """The one q factor (data q = factor x CIF q, within 1 +- scale_bound) that puts the most rings on the
    structure's reflections; of equal counts, the one with the smallest distances (in tolerances), then the
    closest to 1. Returns (factor, mask of the rings on the reflections)."""
    q, e = np.asarray(q, dtype=float), np.asarray(q_error, dtype=float)
    r = np.sort(np.asarray(reflections, dtype=float))
    if not len(r) or not len(q):
        return 1.0, np.zeros(len(q), dtype=bool)
    factors = _factor_grid(scale_bound)
    tol = ring_tolerance(q, e, calibration_uncertainty)
    dist = np.array([_nearest(q / f, r) * f for f in factors]) / tol
    on = dist <= 1
    cost = np.sum(np.where(on, dist, 0.0) ** 2, axis=1)
    best = min(range(len(factors)), key=lambda n: (-on[n].sum(), round(cost[n], 6), abs(factors[n] - 1)))
    return float(factors[best]), on[best]


def _factor_grid(scale_bound):
    n = int(round(scale_bound / FACTOR_STEP))
    return 1.0 + FACTOR_STEP * np.arange(-n, n + 1) if n > 0 else np.array([1.0])


def random_rings(n_rings, q_lo, q_hi, spacing, draws, rng):
    """Random ring sets: n_rings positions anywhere in q_lo to q_hi, at least spacing apart."""
    free = (q_hi - q_lo) - (n_rings - 1) * spacing
    if free <= 0:
        raise ValueError("Too many rings for the q range: %d rings at least %.4f 1/Å apart." % (n_rings, spacing))
    q = np.sort(rng.uniform(0, free, size=(draws, n_rings)), axis=1) + spacing * np.arange(n_rings)
    return q_lo + q


def chance_levels(q, q_error, clear, reflections, scale_bound, calibration_uncertainty, q_range, spacing,
                  draws=RANDOM_DRAWS, seed=0):
    """How easily random rings would do as well. q, q_error, clear: the sample's distinct rings, and which of them
    are clear peaks; reflections: {structure: array of q}.

    Every structure is tested twice, on all rings and on the clear ones alone: weak peaks are evidence when they are
    real, and only dilute it when they are noise. It takes its own best shared factor each time, on the data and on
    every random ring set (as many rings, with the same position errors and clear marks in random order), and the
    better of its two tests counts. Returns {structure: dict}: "explained" of "of" rings in the better test, "used" the
    rings that test used, "factor" its q factor, "on" the rings on the structure at that factor (of all rings),
    "chance" the share of random sets explained as well in that test, and "chance_all", which counts every try: the
    share of random sets for which ANY structure, in either test, reaches a chance that small (the min-P method)."""
    rng = np.random.default_rng(seed)
    q, e, clear = np.asarray(q, dtype=float), np.asarray(q_error, dtype=float), np.asarray(clear, dtype=bool)
    names = [n for n in reflections if len(reflections[n])]
    n = len(q)
    sets = random_rings(n, q_range[0], q_range[1], spacing, draws, rng)
    order = rng.permuted(np.tile(np.arange(n), (draws, 1)), axis=1)
    tol, marks = ring_tolerance(sets, e[order], calibration_uncertainty), clear[order]
    two = bool(clear.any() and not clear.all())
    factors = _factor_grid(scale_bound)
    out, p_random = {}, []
    for name in names:
        r = np.sort(np.asarray(reflections[name], dtype=float))
        best = np.zeros((2, draws), dtype=int)
        for f in factors:
            on = _nearest(sets / f, r) * f <= tol
            best[0] = np.maximum(best[0], on.sum(axis=1))
            if two:
                best[1] = np.maximum(best[1], (on & marks).sum(axis=1))
        tests = []
        for k, use in enumerate([np.ones(n, dtype=bool), clear][:2 if two else 1]):
            f, on = shared_factor(q[use], e[use], r, scale_bound, calibration_uncertainty)
            tests.append((float((1 + np.sum(best[k] >= on.sum())) / (1 + draws)), k, int(on.sum()), int(use.sum()), f))
            at_least = np.array([np.sum(best[k] >= m) for m in range(n + 2)])     # random sets with at least m rings
            p_random.append(at_least[best[k]] / draws)
        chance, k, explained, of, f = min(tests)
        out[name] = {"explained": explained, "of": of, "factor": f, "chance": chance,
                     "used": clear.copy() if k else np.ones(n, dtype=bool),
                     "on": on_rings(q, e, r, f, calibration_uncertainty)}
    smallest = np.min(p_random, axis=0) if p_random else np.ones(draws)
    for name in names:
        out[name]["chance_all"] = float((1 + np.sum(smallest <= out[name]["chance"] + 1e-12)) / (1 + draws))
    return out


def coverage(q, q_error, reflections, factor, calibration_uncertainty, q_range, points=4000):
    """For each ring: the share of the q range within its tolerance of factor x reflections, i.e. the chance
    that a ring placed anywhere would lie on the structure. A structure with many rings covers more."""
    grid = np.linspace(q_range[0], q_range[1], points)
    d = _nearest(grid / factor, np.sort(np.asarray(reflections, dtype=float))) * factor
    tol = ring_tolerance(q, q_error, calibration_uncertainty)
    return np.array([max(np.mean(d <= t), 1.0 / points) for t in tol])


def ring_evidence(cover, on):
    """How much better a structure explains the sample's rings than rings placed anywhere would be (a natural
    logarithm). Each ring it explains counts by how unlikely a chance hit is (its coverage); the rings it leaves out
    count against it, as a mixture of rings of the structure and rings from elsewhere, with the share that fits best."""
    on = np.asarray(on, dtype=bool)
    n, k = len(on), int(on.sum())
    if k == 0:
        return 0.0
    value = -float(np.sum(np.log(np.asarray(cover)[on])))
    return value + (k * np.log(k / n) + (n - k) * np.log(1 - k / n) if k < n else 0.0)


def holds_peaks(peaks, reflections, factor, calibration_uncertainty):
    """True when the deciding peaks of a component (component_peaks: its clear peaks among the most prominent;
    without "decides", every clear peak) all lie on the rings at this q factor."""
    decides = np.asarray(peaks.get("decides", peaks["clear"]), dtype=bool)
    on = on_rings(peaks["q"], peaks["q_error"], reflections, factor, calibration_uncertainty)
    return bool(decides.any() and np.all(on[decides]))


def read_together(components, reflections, q_range, spacing, scale_bound=0.05, calibration_uncertainty=0.005,
                  chance_limit=0.05, min_rings=3, draws=RANDOM_DRAWS, seed=0, known=None):
    """Labels for the components of one sample, read together.

    components: {component: {"q", "q_error", "significance", "clear", "decides"}} (component_peaks; without "decides"
    every clear peak decides); reflections: {structure:
    array of q, the CIF's rings}; q_range: where peaks can be found (1/Å); spacing: one profile channel.

    1. The components' peaks give the sample's distinct rings (distinct_rings).
    2. Every structure takes one shared q factor for the whole sample and counts the rings it explains, once on all
       rings and once on the clear ones alone.
    3. A structure is accepted when it explains at least min_rings (3) rings and random rings would do as well in
       at most chance_limit (5%) of the draws, counting every structure and both tests (chance_levels). The one
       random rings reach least often is taken first.
    4. A component gets that label when every clear peak among its most prominent ones ("decides") lies on the
       structure's rings. A weak peak off the rings, or a further small one, is reported and does not take the label
       away.
    5. Another structure that explains a component too, at its own shared factor, leaves it undecided unless the
       sample's rings are at least 1/chance_limit (20) times likelier under the accepted one. A structure with many
       rings covers more of the q range, so it would be hit more often by chance; rings a structure leaves out
       count against it (ring_evidence).
    6. The components left over are read again on the rings not yet explained.
    A structure can pass step 3 and still be nobody's label, because no component left holds all its deciding peaks on
    the structure's rings. It is not accepted then; the round names it in "passed" and its reason says so.
    known: a dict that keeps the chance tests, for reading the same components again with another chance_limit.
    Returns (rows {component: dict}, rounds: a list with every round's test of every structure)."""
    rows, rounds = {}, []
    left = [c for c in components if np.any(components[c]["clear"])]
    tried = dict(reflections)
    accepted = []

    def on_structure(peaks, name, factor):
        return on_rings(peaks["q"], peaks["q_error"], reflections[name], factor, calibration_uncertainty)

    def fits(c, name, factor):
        return holds_peaks(components[c], reflections[name], factor, calibration_uncertainty)

    while left and tried:
        q = np.concatenate([components[c]["q"] for c in left])
        e = np.concatenate([components[c]["q_error"] for c in left])
        w = np.concatenate([components[c]["significance"] for c in left])
        k = np.concatenate([np.asarray(components[c]["clear"], dtype=bool) for c in left])
        new = np.ones(len(q), dtype=bool)
        for name, f in accepted:                  # rings an accepted structure explains are no new evidence
            new &= ~on_structure({"q": q, "q_error": e}, name, f)
        idx = np.flatnonzero(new)
        rings = idx[distinct_rings(q[idx], e[idx], w[idx], spacing)] if len(idx) else idx
        if len(rings) < min_rings:
            rounds.append({"rings": q[rings], "rings_error": e[rings], "rings_clear": k[rings], "accepted": None, "tests": {},
                           "reason": "%d distinct ring%s left, at least %d needed" % (len(rings), "" if len(rings) == 1 else "s", min_rings)})
            break
        key = (tuple(left), tuple(rings), tuple(tried))
        if known is not None and key in known:
            tests = known[key]
        else:
            tests = chance_levels(q[rings], e[rings], k[rings], tried, scale_bound, calibration_uncertainty, q_range, spacing, draws, seed)
            if known is not None:
                known[key] = tests
        tests = {name: dict(t) for name, t in tests.items()}
        order = sorted(tests, key=lambda n: (tests[n]["chance_all"], tests[n]["chance"], -tests[n]["explained"], len(tried[n])))
        info = {"rings": q[rings], "rings_error": e[rings], "rings_clear": k[rings], "tests": tests, "accepted": None, "reason": ""}
        rounds.append(info)
        winner, mine, passed = None, [], []
        for name in order:
            t = tests[name]
            if t["chance_all"] > chance_limit or t["explained"] < min_rings:
                break
            passed.append(name)
            mine = [c for c in left if fits(c, name, t["factor"])]
            if mine:
                winner = name
                break
        if winner is None:
            best = order[0] if order else None
            result = lambda n: "explains %d of %d, and random rings do as well in %.1f%% of the draws (limit %g%%)" % (
                tests[n]["explained"], tests[n]["of"], 100 * tests[n]["chance_all"], 100 * chance_limit)
            if passed:
                info["passed"] = passed
                info["reason"] = "; ".join("%s beats chance (%s), but no component has all its deciding peaks on its rings"
                                           % (n, result(n)) for n in passed)
            else:
                info["reason"] = "no structure explains the rings better than chance" + (
                    "" if best is None else ": the best, %s, %s" % (best, result(best)))
            break
        t = tests[winner]
        rivals = {c: [] for c in mine}
        use = t["used"]                           # compared on the rings that decided for the winner
        base = ring_evidence(coverage(q[rings], e[rings], reflections[winner], t["factor"], calibration_uncertainty, q_range)[use],
                             t["on"][use])
        for name in tests:
            if name == winner or tests[name]["explained"] < min_rings:
                continue
            f, on = tests[name]["factor"], tests[name]["on"]
            cover = coverage(q[rings], e[rings], reflections[name], f, calibration_uncertainty, q_range)
            tests[name]["ratio"] = float(np.exp(min(ring_evidence(cover[use], on[use]) - base, 700)))     # its evidence over the winner's
            if tests[name]["ratio"] > chance_limit:
                for c in mine:
                    if fits(c, name, f):
                        rivals[c].append(name)
        info.update(accepted=winner, rivals=sorted({n for v in rivals.values() for n in v}), components=mine)
        for c in mine:
            rows[c] = {"structure": winner, "factor": t["factor"], "rivals": rivals[c], "round": len(rounds)}
        accepted.append((winner, t["factor"]))
        left = [c for c in left if c not in mine]
        tried = {n: r for n, r in tried.items() if n != winner}
    for c in left:
        rows[c] = {"structure": None, "factor": np.nan, "rivals": [], "round": None}
    for c, row in rows.items():
        if row["structure"] is not None:
            p = components[c]
            on = on_structure(p, row["structure"], row["factor"])
            cover = coverage(p["q"], p["q_error"], reflections[row["structure"]], row["factor"], calibration_uncertainty, q_range)
            row["own_chance"] = float(np.prod(cover[on]))     # reported: that its own peaks lie there by chance
    return rows, rounds, accepted


def beyond_limit(rounds, reflections, q_range, spacing, scale_bound=0.05, calibration_uncertainty=0.005, chance_limit=0.05,
                 min_rings=3, draws=RANDOM_DRAWS, seed=0, widen=2.0):
    """Structures whose rings fit only at, or beyond, the limit of the q factor (1 +- scale_bound), from read_together's
    rounds. Without this a CIF farther off the data than the limit just does not explain the rings, and nothing says why.
    No label is changed.

    reflections: {structure: array of q}, reaching as far as the wider range needs. Three cases:
    - an accepted structure whose q factor sits at the limit, or that explains more of its round's rings beyond it;
    - a structure not accepted in the last round that beats chance beyond the limit: the q factor may go widen (2)
      times as far, random rings get the same freedom, and the same rule holds (at least min_rings rings, random rings
      doing as well in at most chance_limit of the draws, every structure tried counted);
    - the structure that came closest in the last round, when its q factor sits at the limit and it does not beat chance.
    Returns {structure: dict}: "accepted", "at_limit" (the factor inside the limit sits at it), "factor" (the best one in
    the wider range; in the third case the one at the limit), "explained" of "of" rings, "chance" (as chance_all; nan for an
    accepted structure) and "beats_chance"."""
    out = {}
    if scale_bound <= 0:
        return out
    wide = widen * scale_bound
    outside = lambda f: abs(f - 1) > scale_bound + FACTOR_STEP / 2
    for info in rounds:
        name = info["accepted"]
        if name is None:
            continue
        t = info["tests"][name]
        use = t["used"]
        f, on = shared_factor(info["rings"][use], info["rings_error"][use], reflections[name], wide, calibration_uncertainty)
        at_limit = abs(t["factor"] - 1) > scale_bound - FACTOR_STEP / 2
        if at_limit or (outside(f) and on.sum() > t["explained"]):
            out[name] = {"accepted": True, "at_limit": bool(at_limit), "factor": f, "explained": int(on.sum()),
                         "of": int(use.sum()), "chance": np.nan, "beats_chance": True}
    last = rounds[-1] if rounds else None
    if last is None or last["accepted"] is not None or not last["tests"]:
        return out
    tests = chance_levels(last["rings"], last["rings_error"], last["rings_clear"], {n: reflections[n] for n in last["tests"]},
                          wide, calibration_uncertainty, q_range, spacing, draws, seed)
    for name, t in tests.items():
        inside = last["tests"][name]
        if t["chance_all"] <= chance_limit and t["explained"] >= min_rings and outside(t["factor"]) and t["chance_all"] < inside["chance_all"]:
            out[name] = {"accepted": False, "at_limit": bool(abs(inside["factor"] - 1) > scale_bound - FACTOR_STEP / 2),
                         "factor": t["factor"], "explained": t["explained"], "of": t["of"], "chance": t["chance_all"], "beats_chance": True}
    closest = min(last["tests"], key=lambda n: (last["tests"][n]["chance_all"], last["tests"][n]["chance"], n))
    t = last["tests"][closest]
    if closest not in out and t["explained"] >= min_rings and abs(t["factor"] - 1) > scale_bound - FACTOR_STEP / 2:
        out[closest] = {"accepted": False, "at_limit": True, "factor": t["factor"], "explained": t["explained"], "of": t["of"],
                        "chance": t["chance_all"], "beats_chance": t["chance_all"] <= chance_limit}
    return out


def limit_text(name, b, scale_bound):
    """One line on a structure at or beyond the q-factor limit (beyond_limit)."""
    limit = "the ±%g%% limit" % (100 * scale_bound)
    if b["accepted"]:
        if abs(b["factor"] - 1) > scale_bound + FACTOR_STEP / 2:
            return "%s fits best at a q factor of %.3f, beyond %s (%d of %d rings there)" % (name, b["factor"], limit, b["explained"], b["of"])
        return "%s sits at %s of the q factor (%.3f)" % (name, limit, b["factor"])
    chance = "random rings do as well in %s of the draws" % ("under 0.1%" if b["chance"] < 0.001 else "%.1f%%" % (100 * b["chance"]))
    if abs(b["factor"] - 1) <= scale_bound + FACTOR_STEP / 2:
        return "%s comes closest and sits at %s of the q factor (%.3f, %d of %d rings); %s" % (name, limit, b["factor"], b["explained"], b["of"], chance)
    return "%s would explain %d of %d rings at a q factor of %.3f, beyond %s; %s" % (name, b["explained"], b["of"], b["factor"], limit, chance)


def same_label(a, b):
    """Whether two of read_together's rows give the same label (the structure and the structures it is not told from)."""
    return a["structure"] == b["structure"] and sorted(a["rivals"]) == sorted(b["rivals"])


def row_text(row):
    """The label of one of read_together's rows, in words."""
    if row["structure"] is None:
        return "no label"
    return label_text("undecided" if row["rivals"] else "labeled", [row["structure"]] + list(row["rivals"]), row["structure"])


def borderline_text(row, others):
    """Whether a label hangs on the chance limit: others is {chance limit: read_together's row at that limit}. Empty when
    the label is the same at every limit."""
    return "; ".join("%s at a %g%% limit" % (row_text(r), 100 * limit) for limit, r in sorted(others.items()) if not same_label(row, r))


# How often the leading phase was the planted one, on planted rings of the nine candidate CIFs of the AM paper data
# (candidate_phase/new_selected, rings of at least 2% of the strongest), seven components of three rings per
# sample (a main ring, a clear second and a weak third), 40 samples per CIF, pure and with two foreign components,
# default settings; 4,320 components (the eighteenth batch, test folder leadingphase_20261221). A guide to reading a
# lead, not a guarantee: it depends on the candidates, and no leader is right when the right CIF is not a candidate.
LEAD_GUIDE = ("on planted rings of the nine AM-paper candidate CIFs, a lead under 1.5× named the planted phase in 53% of "
              "cases (a coin flip), 1.5–3× in 56%, 3× or more in 88% (96% outside look-alikes such as alpha-FAPbI3 and "
              "alpha-FAPbBr3, whose rings differ only by their lattice size; alpha-FAPbI3 itself 71%). Where no structure "
              "beat chance, the leader was the planted phase in 71% of cases when random rings did as well in under 15% "
              "of the draws, 70% at 15–50% and 53% above 50%")


def leading_phase(peaks, row, rounds, reflections, calibration_uncertainty=0.005):
    """The phase that leads for one component, whatever its label, from read_together's row and rounds.
    The label is not changed: a lead is reported beside it.

    - Labeled, or undecided between candidates: the structures of the component's round whose rings hold its
      deciding peaks at their shared q factor and whose ring evidence was compared (they explain at least
      min_rings rings): the label, its rivals and any other that holds the peaks. The leader has the most ring
      evidence (ring_evidence, on the rings that decided the round), which need not be the structure accepted
      first; lead = its evidence over the runner-up's (inf when no other structure holds the peaks).
    - Not explained, or no structure accepted: among the structures of the last round with a test that hold
      the component's deciding peaks, the one random rings match least often (the order read_together tries
      them in); no evidence ratio (lead is nan).
    Returns {"leading_phase", "runner_up", "lead", "leading_chance"}: leading_chance is how often random rings do
    as well as the leader, counting every structure and both tests (chance_all). Empty when no structure holds
    the deciding peaks."""
    out = {"leading_phase": "", "runner_up": "", "lead": np.nan, "leading_chance": np.nan}
    if row.get("structure") is not None:
        tests = rounds[row["round"] - 1]["tests"]
        evidence = {row["structure"]: 1.0}
        for name, t in tests.items():
            ratio = t.get("ratio", np.nan)
            if name != row["structure"] and np.isfinite(ratio) and holds_peaks(peaks, reflections[name], t["factor"],
                                                                               calibration_uncertainty):
                evidence[name] = float(ratio)
        order = sorted(evidence, key=lambda n: (-evidence[n], tests[n]["chance_all"], n))
        lead = evidence[order[0]] / evidence[order[1]] if len(order) > 1 else np.inf
        out.update(leading_phase=order[0], runner_up=order[1] if len(order) > 1 else "", lead=float(lead),
                   leading_chance=float(tests[order[0]]["chance_all"]))
        return out
    tested = [x for x in rounds if x["tests"]]
    if not tested:
        return out
    tests = tested[-1]["tests"]
    holding = [n for n, t in tests.items() if holds_peaks(peaks, reflections[n], t["factor"], calibration_uncertainty)]
    order = sorted(holding, key=lambda n: (tests[n]["chance_all"], tests[n]["chance"], -tests[n]["explained"],
                                           len(reflections[n]), n))
    if order:
        out.update(leading_phase=order[0], runner_up=order[1] if len(order) > 1 else "",
                   leading_chance=float(tests[order[0]]["chance_all"]))
    return out


def _times(x):
    return "%.1f×" % x if x < 10 else "%.0f×" % x


def lead_text(leading, runner_up, lead, chance, status):
    """One line on the leading phase (leading_phase's fields and the label's status), for tables and reports."""
    if not isinstance(leading, str) or not leading:
        return "-"
    lead = float(lead) if lead is not None else np.nan
    if not np.isfinite(lead) and np.isinf(lead):
        ahead = "no other structure holds its peaks"
    elif np.isfinite(lead):
        ahead = "%s ahead of %s" % (_times(lead), runner_up)
    else:
        return "%s; random rings do as well in %.0f%% of the draws" % (leading, 100 * float(chance))
    return "%s (%s)" % (leading, ahead) if status == "labeled" else "%s, %s" % (leading, ahead)
