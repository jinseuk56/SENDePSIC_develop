"""Checks for labels when the CIF is not exact: the simulated grains, the note at the q-factor limit, the borderline mark.

Run with:  python tests/test_cif_errors.py
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sendepsic import guarantees as G, synthetic as S, labels as L
from sendepsic.utils import cif_rings

CUBIC = np.sqrt(sorted({h * h + k * k + l * l for h in range(5) for k in range(5) for l in range(5)} - {0})) / 6.36
QR, STEP = (0.145, 0.59), 0.0095
ERR = np.array([1e-4, 8e-4, 4.5e-3])


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def sample(rings, seed, foreign=0):
    """Seven components of three peaks on the rings (the last `foreign` ones on random places)."""
    rng, comps = np.random.default_rng(seed), {}
    rings = rings[(rings > QR[0]) & (rings < QR[1])]
    for c in range(7):
        while True:
            q = rng.choice(rings, 3, replace=False) if c < 7 - foreign else rng.uniform(*QR, 3)
            if np.min(np.diff(np.sort(q))) > 2 * STEP:
                break
        q = q + rng.normal(0, 1, 3) * ERR * np.array([1, 1, 0.4])
        comps[c] = {"q": q, "q_error": ERR, "significance": np.array([300.0, 20.0, 1.5]), "clear": np.array([True, True, False])}
    return comps


def library(tmp, bound):
    os.makedirs(os.path.join(tmp, "cif"), exist_ok=True)
    out = {}
    for name, structure in G.CIF_CANDIDATES.items():
        path = S.write_cif(os.path.join(tmp, "cif", name + ".cif"), structure)
        q, i = quiet(cif_rings, path, 0.133 / (1 + bound), 0.60 / (1 - bound))
        out[name] = q[i >= 0.02 * i.max()]
    return out


def rings_of(structure, q_max=0.6):
    g, i = S.reflections(structure, q_max)
    q = np.linalg.norm(g, axis=0)
    values = np.unique(np.round(q[i > 1e-3 * i.max()], 5))
    return values, np.array([i[np.abs(q - v) < 2e-5].sum() for v in values])


def check_altered(tmp):
    """The changed structures: every ring at q_factor times its place, the shape at the same volume, moved atoms at the same
    places with other strengths; a written CIF gives the same rings."""
    q0, i0 = rings_of(S.CUBIC_FAPBI3, 0.55)
    q1, _ = rings_of(S.altered(S.CUBIC_FAPBI3, q_factor=1.03), 0.55 * 1.03)
    assert len(q0) == len(q1) and np.allclose(q1, 1.03 * q0, atol=3e-5)
    cell, _ = S.altered(S.CUBIC_FAPBI3, shape=1.01)
    assert np.isclose(cell[2] / cell[0], 1.01) and np.isclose(cell[0] * cell[1] * cell[2], 6.36 ** 3)
    q2, i2 = rings_of(S.altered(S.CUBIC_FAPBI3, moved=0.05, seed=3), 0.55)
    assert all(np.min(np.abs(q2 - q)) < 3e-5 for q in q0)
    common = np.array([i2[np.argmin(np.abs(q2 - q))] for q in q0])
    assert np.max(np.abs(common / common.max() - i0 / i0.max())) > 0.05
    assert S.altered(S.CUBIC_FAPBI3, moved=0.05, seed=3)[1][0] == S.CUBIC_FAPBI3[1][0]     # the first atom stays
    path = S.write_cif(os.path.join(tmp, "PbI2_2H.cif"), S.PBI2_2H)
    q, i = quiet(cif_rings, path, 0.1, 0.55)
    q3, _ = rings_of(S.PBI2_2H, 0.55)
    assert all(np.min(np.abs(q3 - x)) < 2e-4 for x in q[i > 0.02 * i.max()])


def check_grains(tmp):
    """Grains: the area fractions within a grain, one phase each; the scans have the counts asked for, broad rings a little
    inside their reflection as a round spot gives, and the same seed gives the same scan."""
    import hyperspy.api as hs
    labels, grains = S.grain_map((64, 64), {"A": 0.6, "B": 0.15}, 5.0, np.random.default_rng(1))
    assert abs((labels == "A").mean() - 0.6) < 0.02 and abs((labels == "B").mean() - 0.15) < 0.02
    assert all(len(set(labels[grains == g])) == 1 for g in np.unique(grains))
    q, data = np.arange(G.CIF_LENGTH) * STEP, []
    ring = 0.3145 * np.array([[1, -1, 0, 0, 0, 0], [0, 0, 1, -1, 0, 0], [0, 0, 0, 0, 1, -1.0]])
    lab, gr = np.full((40, 40), "A", dtype=object), np.arange(1600).reshape(40, 40) // 4
    for n, seed in enumerate((0, 0, 1)):
        d = os.path.join(tmp, "scan%d" % n)
        S.write_grain_scan(d, "20260101_000001", lab, gr, {"A": (ring, np.ones(6))}, q, counts=800, rng=np.random.default_rng(seed))
        data.append([hs.load(os.path.join(d, "20260101_000001_azimuthal_%s.hspy" % k)).data for k in ("var", "mean")])
    assert np.array_equal(data[0], data[1]) and not np.array_equal(data[0], data[2])
    var, mean = data[0]
    area = 2 * np.pi * np.maximum(q / STEP, 0.5)
    total = float((mean * area).sum(axis=-1).mean())
    assert abs(total - 800) < 8, total
    for profile, inside in ((var, 0.017 ** 2 / 4 / 0.3145), (mean, 0.017 ** 2 / 2 / 0.3145)):
        p = L.component_peaks(profile.mean(axis=(0, 1)), STEP, [14, 63])
        assert abs(p["q"][0] - 0.3145 + inside) < 4e-4, (p["q"][0], inside)
    assert abs(L.component_peaks(var.mean(axis=(0, 1)), STEP, [14, 63])["width"][0] - 0.031) < 0.004


def check_note(tmp):
    """The note at the q-factor limit: a cell 6% or 8% off is named with its factor, one inside the limit is not, and
    random rings are not either; no label is changed by it."""
    near, wide = library(tmp, 0.05), library(tmp, 0.10)
    named = {}
    for factor in (1.0, 1.03, 1.06, 1.08):
        named[factor] = []
        for seed in range(6):
            comps = sample(factor * CUBIC, seed)
            rows, rounds, _ = L.read_together(comps, near, QR, STEP, draws=400)
            before = {c: (r["structure"], tuple(r["rivals"])) for c, r in rows.items()}
            out = L.beyond_limit(rounds, wide, QR, STEP, draws=400)
            assert before == {c: (r["structure"], tuple(r["rivals"])) for c, r in rows.items()}
            named[factor].append(out.get("cubic_FAPbI3"))
            if factor > 1.05:
                assert all(r["structure"] != "cubic_FAPbI3" for r in rows.values())
    assert not any(named[1.0]) and not any(named[1.03]), named
    for factor in (1.06, 1.08):
        found = [b for b in named[factor] if b]
        assert len(found) >= 5 and all(abs(b["factor"] - factor) <= 0.004 and b["beats_chance"] and not b["accepted"] for b in found)
        text = L.limit_text("cubic_FAPbI3", found[0], 0.05)
        assert "beyond the ±5% limit" in text and "%.3f" % found[0]["factor"] in text, text
    random = 0
    for seed in range(20):
        _, rounds, _ = L.read_together(sample(CUBIC, seed, foreign=7), near, QR, STEP, draws=400)
        random += any(abs(b["factor"] - 1) > 0.0505 for b in L.beyond_limit(rounds, wide, QR, STEP, draws=400).values())
    assert random <= 3, random
    # an accepted structure at the limit, and no limit at all
    rows, rounds, _ = L.read_together(sample(1.053 * CUBIC, 0), near, QR, STEP, draws=400)
    b = L.beyond_limit(rounds, wide, QR, STEP, draws=400)["cubic_FAPbI3"]
    assert b["accepted"] and "beyond" in L.limit_text("cubic_FAPbI3", b, 0.05)
    assert L.beyond_limit(rounds, wide, QR, STEP, scale_bound=0) == {}


def check_borderline(tmp):
    """A label is borderline exactly when half or twice the chance limit gives another one; the kept chance tests give the
    same labels as fresh ones."""
    near, marked, plain = library(tmp, 0.05), 0, 0
    for seed in range(12):
        comps, known = sample(CUBIC, seed, foreign=4), {}
        read = lambda limit, k: L.read_together(comps, near, QR, STEP, chance_limit=limit, draws=400, known=k)[0]
        rows = {limit: read(limit, known) for limit in (0.05, 0.025, 0.10)}
        for limit, r in rows.items():
            fresh = read(limit, None)
            assert all(L.same_label(r[c], fresh[c]) for c in r)
        for c, r in rows[0.05].items():
            text = L.borderline_text(r, {limit: rows[limit][c] for limit in (0.025, 0.10)})
            assert bool(text) == (not L.same_label(r, rows[0.025][c]) or not L.same_label(r, rows[0.10][c]))
            marked, plain = marked + bool(text), plain + (not text)
            if text:
                assert "limit" in text and ("2.5%" in text or "10%" in text), text
    assert marked and plain, (marked, plain)


def check_film(tmp):
    """From simulated scans to the report: a film 6% off its CIF gets no label, and table, tests, printout and report say
    why; the new columns change no label; the borderline check can be left out."""
    table, pa = G.cif_error_film(tmp, "6% off", 0)
    assert not (table["status"] == "labeled").any()
    note = [n for n in pa.together_limit_notes if "cubic_FAPbI3" in n]
    assert len(note) == 1 and "beyond the ±5% limit" in note[0], pa.together_limit_notes
    t = pa.together_tests
    b = t[t["structure"] == "cubic_FAPbI3"].iloc[-1]
    assert abs(b["beyond_q_factor"] - 1.06) <= 0.005 and b["beyond_chance"] <= 0.05 and not b["accepted"]
    assert table["limit_note"].fillna("").str.contains("cubic_FAPbI3").any()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        again = pa.label_together(ring_width=G.CIF_AU_RING_WIDTH)
        without = pa.label_together(ring_width=G.CIF_AU_RING_WIDTH, borderline_factor=None, save=False)
    assert out.getvalue().count("At the q-factor limit") == 1, out.getvalue()
    same = ["status", "label", "candidates", "leading_phase", "reason", "q_factor", "chance"]
    assert again[same].astype(str).equals(without[same].astype(str)) and (without["borderline"].fillna("") == "").all()
    import pandas as pd
    saved = pd.read_csv(pa.run_path("labels_together.csv"))
    assert {"borderline", "limit_note"} <= set(saved.columns)
    assert {"at_limit", "beyond_q_factor", "beyond_explained", "beyond_chance"} <= set(pd.read_csv(pa.run_path("labels_together_tests.csv")).columns)
    report = quiet(pa.summary_report)
    assert "At the q-factor limit" in report and note[0] in report
    # the components' real phases are known: the shares of the mask pixels
    assert ((table["planted_share"] > 0) & (table["planted_share"] <= 1)).all() and (table["planted"] == "cubic_FAPbI3").sum() >= 3


CHECKS = [check_altered, check_grains, check_note, check_borderline, check_film]


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    tmp = tempfile.mkdtemp()
    cwd = os.getcwd()
    os.chdir(tmp)     # run folders of objects made without output_dir land here, not in the repository
    failures = 0
    try:
        for check in CHECKS:
            try:
                folder = os.path.join(tmp, check.__name__)
                os.makedirs(folder)
                check(folder)
                print("PASS", check.__name__)
            except Exception as err:
                failures += 1
                print("FAIL", check.__name__, type(err).__name__, err)
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)
    print("%d of %d checks passed" % (len(CHECKS) - failures, len(CHECKS)))
    sys.exit(1 if failures else 0)
