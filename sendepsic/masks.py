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

For share and assign, a pixel whose intensity is below weak_floor, or whose reconstructed signal is
zero, is "weak signal" and counts for no component. The floor is in the data's own intensity units
(the summed mean profile over the analysis q-range) and is recorded with the rule; None means no
weak-signal class.
"""
import numpy as np

RULES = ("percentile", "share", "assign")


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
    if rule == "percentile":
        return ("percentile: top %g%% of each component's coefficients, pooled over every loaded file"
                % (100 - info["percentile_threshold"]))
    floor = info.get("weak_floor")
    weak = "no weak-signal class" if floor is None else "pixels with intensity below %g are weak signal" % floor
    if rule == "share":
        return "share: the component's share of the pixel's signal is at least %g (%s)" % (info["share_threshold"], weak)
    return "assign: each pixel to the component with the largest share of its signal (%s)" % weak


def component_masks(coeff_maps, loading_vectors, rule="percentile", percentile_threshold=90, share_threshold=0.3,
                    weak_floor=None, intensity_maps=None, pooled_coeffs=None):
    """Masks of every component in every scan under one rule.

    coeff_maps: list, one per scan, of (H, W, n_comp) coefficient arrays.
    loading_vectors: (n_comp, n_channels) NMF loading vectors (used by share and assign).
    intensity_maps: list, one per scan, of (H, W) intensities; needed when weak_floor is given.
    pooled_coeffs: (n_pixels, n_comp) coefficients of every loaded pixel, for the percentile rule
        (default: all scans' coefficients together, which is the same set).
    Returns (masks, weak, info): masks[s] a bool (H, W, n_comp) array, weak[s] a bool (H, W) array
    (always all False under the percentile rule, which has no weak-signal class), info the rule's
    settings, with the per-component thresholds under the percentile rule."""
    if rule not in RULES:
        raise ValueError("mask_rule must be one of %s, not %r" % (RULES, rule))
    coeff_maps = [np.asarray(c) for c in coeff_maps]   # kept in their own precision: the percentile rule
    n_comp = coeff_maps[0].shape[-1]                    # must give exactly the masks it always gave
    info = {"rule": rule}
    if rule == "percentile":
        if percentile_threshold is None or not 0 <= percentile_threshold < 100:
            raise ValueError("percentile_threshold must be in [0, 100), not %r" % (percentile_threshold,))
        pooled = (np.asarray(pooled_coeffs) if pooled_coeffs is not None
                  else np.concatenate([c.reshape(-1, n_comp) for c in coeff_maps]))
        thresholds = [np.percentile(pooled[:, lv], percentile_threshold) for lv in range(n_comp)]
        info.update(percentile_threshold=percentile_threshold, thresholds=[float(t) for t in thresholds])
        masks = [np.stack([c[..., lv] > thresholds[lv] for lv in range(n_comp)], axis=-1) for c in coeff_maps]
        weak = [np.zeros(c.shape[:2], dtype=bool) for c in coeff_maps]
        info["description"] = describe_rule(info)
        return masks, weak, info

    if rule == "share" and not 0 < share_threshold <= 1:
        raise ValueError("share_threshold must be in (0, 1], not %r" % (share_threshold,))
    if weak_floor is not None:
        if intensity_maps is None:
            raise ValueError("weak_floor needs the pixels' intensities (intensity_maps)")
        if len(intensity_maps) != len(coeff_maps):
            raise ValueError("one intensity map per scan is needed: %d maps for %d scans" % (len(intensity_maps), len(coeff_maps)))
    info.update(weak_floor=None if weak_floor is None else float(weak_floor))
    if rule == "share":
        info.update(share_threshold=float(share_threshold))
    masks, weak = [], []
    for s, c in enumerate(coeff_maps):
        shares, total = signal_shares(c, loading_vectors)
        w = ~(total > 0)
        if weak_floor is not None:
            intensity = np.asarray(intensity_maps[s], dtype=float)
            if intensity.shape != c.shape[:2]:
                raise ValueError("intensity map %d has shape %s, its coefficient map %s" % (s, intensity.shape, c.shape[:2]))
            w |= intensity < weak_floor
        if rule == "share":
            m = shares >= share_threshold
        else:
            m = np.zeros(shares.shape, dtype=bool)
            winner = np.argmax(shares, axis=-1)
            np.put_along_axis(m, winner[..., None], True, axis=-1)
        m &= ~w[..., None]
        masks.append(m)
        weak.append(w)
    info["description"] = describe_rule(info)
    return masks, weak, info
