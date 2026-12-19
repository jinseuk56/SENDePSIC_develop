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
