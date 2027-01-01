"""Rules that turn NMF coefficient maps into component masks: which pixels count for a component.

percentile  today's rule, kept as the default. A pixel counts for a component when its coefficient is
            above the given percentile of that component's coefficients, pooled over every loaded
            scan. Each mask therefore covers (100 - percentile)% of all loaded pixels by construction,
            whatever the samples contain, and one sample's fractions depend on the other samples
            loaded with it.
share       a pixel counts for a component when the component's share of the pixel's reconstructed
            signal reaches share_threshold. The share of component k is c_k * sum(h_k) divided by the
            same sum over all components (c: the pixel's coefficients, h: the loading vectors), so it
            does not depend on how NMF splits scale between a loading vector and its coefficients,
            nor on the pixel's total intensity. A pixel can count for several components, as where
            phases overlap along the beam. Its fraction reads "area where the component is present".
assign      each pixel goes to the component with the largest share, one component per pixel. Its
            fraction reads "area where the component dominates".

A weak-pattern check, the same under every rule, leaves out pixels whose pattern is too weak or too
noisy to compare peaks. Its measures have no units: scaling a pixel's intensity does not change them. They
are computed on the profile the NMF fit sees (after any 0-1 rescaling). Datasets whose per-pixel counting
noise differs still spread differently, so a limit is chosen per dataset from its own maps
(radial_profile_analysis.weak_pattern_maps), not carried over:
fit     the part of the pixel's profile the components leave unexplained, |x - c H| / |x|
        (0: fully explained; about 1: nothing explained, as for pure noise);
noise   the profile's noise, estimated from second differences between neighboring channels
        (median |d2| / (0.6745 sqrt 6)), over the profile's range (max - min). Sharp rings a channel
        or two wide also raise it.
A pixel whose value is above weak_limit, or whose profile is all zero, is a "weak pattern" and counts
for no component; under the percentile rule the thresholds are then taken over the other pixels.
Under share and assign, a pixel whose reconstructed signal is zero is also left out. None (the
default) means no check, and the percentile rule then gives exactly the masks it always gave.
"""
import numpy as np

RULES = ("percentile", "share", "assign")
WEAK_MEASURES = ("fit", "noise")


def fit_misfit(profiles, coeffs, loading_vectors):
    """|x - c H| / |x| per pixel: the part of each profile the components leave unexplained.

    profiles: (n_pixels, n_channels) NMF input; coeffs: (n_pixels, n_comp); loading_vectors:
    (n_comp, n_channels). An all-zero profile gets 1.0."""
    x = np.asarray(profiles, dtype=float)
    residual = x - np.asarray(coeffs, dtype=float) @ np.asarray(loading_vectors, dtype=float)
    norm = np.linalg.norm(x, axis=1)
    out = np.ones(len(x))
    np.divide(np.linalg.norm(residual, axis=1), norm, out=out, where=norm > 0)
    return out


def profile_noise(profiles):
    """Each profile's noise over its range: the median absolute second difference between neighboring
    channels, scaled to a Gaussian SD (/ (0.6745 sqrt 6)), divided by max - min. A flat profile gets 1.0."""
    x = np.asarray(profiles, dtype=float)
    d2 = x[:, :-2] - 2.0 * x[:, 1:-1] + x[:, 2:]
    sd = np.median(np.abs(d2), axis=1) / (0.6745 * np.sqrt(6.0))
    span = x.max(axis=1) - x.min(axis=1)
    out = np.ones(len(x))
    np.divide(sd, span, out=out, where=span > 0)
    return out


def weak_pattern_values(measure, profiles, coeffs=None, loading_vectors=None):
    """One weak-pattern measure ("fit" or "noise") for every pixel (rows of profiles)."""
    if measure == "fit":
        return fit_misfit(profiles, coeffs, loading_vectors)
    if measure == "noise":
        return profile_noise(profiles)
    raise ValueError("weak_measure must be one of %s, not %r" % (WEAK_MEASURES, measure))


def describe_weak(info):
    """What the weak-pattern check does, in words."""
    if info.get("weak_measure") is None:
        return "no weak-pattern check"
    name = {"fit": "fit misfit", "noise": "profile noise"}[info["weak_measure"]]
    return "pixels whose %s is above %g are weak patterns" % (name, info["weak_limit"])


def signal_shares(coeffs, loading_vectors):
    """Each component's share of a pixel's reconstructed signal.

    coeffs: (..., n_comp) NMF coefficients; loading_vectors: (n_comp, n_channels).
    Returns (shares with the shape of coeffs, total reconstructed signal per pixel)."""
    weight = np.asarray(loading_vectors, dtype=float).sum(axis=1)
    signal = np.asarray(coeffs, dtype=float) * weight
    total = signal.sum(axis=-1)
    shares = np.zeros_like(signal)
    np.divide(signal, total[..., None], out=shares, where=total[..., None] > 0)
    return shares, total


def describe_rule(info):
    """One line saying what a mask rule's fraction means, for tables and reports."""
    rule = info["rule"]
    weak = describe_weak(info)
    if rule == "percentile":
        return ("percentile: top %g%% of each component's coefficients, pooled over every loaded file (%s)"
                % (100 - info["percentile_threshold"], weak))
    if rule == "share":
        return "share: the component's share of the pixel's signal is at least %g (%s)" % (info["share_threshold"], weak)
    return "assign: each pixel to the component with the largest share of its signal (%s)" % weak


def component_masks(coeff_maps, loading_vectors, rule="percentile", percentile_threshold=90, share_threshold=0.3,
                    weak_measure=None, weak_limit=None, weak_values=None, pooled_coeffs=None):
    """Masks of every component in every scan under one rule.

    coeff_maps: list, one per scan, of (H, W, n_comp) coefficient arrays.
    loading_vectors: (n_comp, n_channels) NMF loading vectors (used by share and assign).
    weak_measure, weak_limit: the weak-pattern check ("fit" or "noise", and the value above which a pixel
        is a weak pattern); both None for no check.
    weak_values: list, one per scan, of (H, W) values of weak_measure; needed when the check is on.
    pooled_coeffs: (n_pixels, n_comp) coefficients of every loaded pixel, for the percentile rule
        without the check (default: all scans' coefficients together, which is the same set).
    Returns (masks, weak, info): masks[s] a bool (H, W, n_comp) array, weak[s] a bool (H, W) array of
    the pixels left out, info the rule's settings, with the per-component thresholds under the
    percentile rule."""
    if rule not in RULES:
        raise ValueError("mask_rule must be one of %s, not %r" % (RULES, rule))
    if (weak_measure is None) != (weak_limit is None):
        raise ValueError("the weak-pattern check needs both weak_measure and weak_limit (or neither)")
    if weak_measure is not None and weak_measure not in WEAK_MEASURES:
        raise ValueError("weak_measure must be one of %s, not %r" % (WEAK_MEASURES, weak_measure))
    coeff_maps = [np.asarray(c) for c in coeff_maps]   # kept in their own precision: the percentile rule
    n_comp = coeff_maps[0].shape[-1]                    # must give exactly the masks it always gave
    info = {"rule": rule, "weak_measure": weak_measure,
            "weak_limit": None if weak_limit is None else float(weak_limit)}
    weak = [np.zeros(c.shape[:2], dtype=bool) for c in coeff_maps]
    if weak_measure is not None:
        if weak_values is None or len(weak_values) != len(coeff_maps):
            raise ValueError("the weak-pattern check needs one map of %s values per scan" % weak_measure)
        for s, (c, v) in enumerate(zip(coeff_maps, weak_values)):
            v = np.asarray(v, dtype=float)
            if v.shape != c.shape[:2]:
                raise ValueError("weak-pattern map %d has shape %s, its coefficient map %s" % (s, v.shape, c.shape[:2]))
            weak[s] = ~(v <= weak_limit)          # NaN counts as weak

    if rule == "percentile":
        if percentile_threshold is None or not 0 <= percentile_threshold < 100:
            raise ValueError("percentile_threshold must be in [0, 100), not %r" % (percentile_threshold,))
        if weak_measure is None:
            pooled = (np.asarray(pooled_coeffs) if pooled_coeffs is not None
                      else np.concatenate([c.reshape(-1, n_comp) for c in coeff_maps]))
        else:
            pooled = np.concatenate([c[~w] for c, w in zip(coeff_maps, weak)])
            if len(pooled) == 0:
                raise ValueError("every pixel is a weak pattern at weak_limit=%g" % weak_limit)
        thresholds = [np.percentile(pooled[:, lv], percentile_threshold) for lv in range(n_comp)]
        info.update(percentile_threshold=percentile_threshold, thresholds=[float(t) for t in thresholds])
        masks = [np.stack([c[..., lv] > thresholds[lv] for lv in range(n_comp)], axis=-1) for c in coeff_maps]
        if weak_measure is not None:
            masks = [m & ~w[..., None] for m, w in zip(masks, weak)]
        info["description"] = describe_rule(info)
        return masks, weak, info

    if rule == "share" and not 0 < share_threshold <= 1:
        raise ValueError("share_threshold must be in (0, 1], not %r" % (share_threshold,))
    if rule == "share":
        info.update(share_threshold=float(share_threshold))
    masks = []
    for s, c in enumerate(coeff_maps):
        shares, total = signal_shares(c, loading_vectors)
        weak[s] = weak[s] | ~(total > 0)
        if rule == "share":
            m = shares >= share_threshold
        else:
            m = np.zeros(shares.shape, dtype=bool)
            winner = np.argmax(shares, axis=-1)
            np.put_along_axis(m, winner[..., None], True, axis=-1)
        masks.append(m & ~weak[s][..., None])
    info["description"] = describe_rule(info)
    return masks, weak, info
