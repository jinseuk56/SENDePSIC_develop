"""Checks for the thirteenth batch: matching on what a component's profile can show.

Run with:  python tests/test_measured_width.py
Significant peaks, broadening from the measured peak width, the q factor (reported; since the fourteenth batch
also used in the first-place test, see tests/test_synthesis.py), the
reflection-family flag, the scaled look-alike check, the CIF's rings, and label_with_margins on planted scans
with the new defaults and in the twelfth batch's mode. Each check builds small synthetic data in a temporary
folder.
"""
import contextlib
import io
import json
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
sys.path.insert(0, HERE)
from sendepsic import guarantees, synthetic
from sendepsic.labels import (significant_peaks, measured_broadening, fit_q_factor, reflection_family, family_text,
                              scaled_pair, NO_PHASE, NO_PEAK, FWHM_PER_SIGMA)
from sendepsic.phase import phase_analysis
from sendepsic.utils import cif_rings, cif_reflections, simul_xrd_peak
import test_phase_margins as tpm


def quiet(fn, *args, **kwargs):
    import matplotlib.pyplot as plt
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(*args, **kwargs)
    plt.close("all")
    return out


def _gaussians(q, centres, heights, sigma):
    return sum(h * np.exp(-0.5 * ((q - c) / sigma) ** 2) for c, h in zip(centres, heights))


def check_significant_peaks(tmp):
    """Peaks standing 5 noise levels above their surroundings are kept, a peak at about 2 noise levels is not,
    and pure noise gives none."""
    step = 0.01
    q = np.arange(80) * step
    rng = np.random.default_rng(3)
    line = _gaussians(q, (0.25, 0.40, 0.55), (1.0, 0.6, 0.02), 0.008) + 0.1 + 0.01 * rng.normal(size=q.size)
    sp = significant_peaks(line, step, [10, 75])
    assert np.allclose(np.sort(sp["q"]), [0.25, 0.40], atol=0.1 * step), sp["q"]
    assert np.all(sp["significance"] >= 5)
    noise = 0.1 + 0.01 * rng.normal(size=q.size)
    assert len(significant_peaks(noise, step, [10, 75])["q"]) == 0


def check_measured_broadening(tmp):
    """The median full width of the significant peaks, as a Gaussian sigma: planted 0.008 1/Å read within 20%;
    NaN without peaks."""
    step = 0.005
    q = np.arange(160) * step
    rng = np.random.default_rng(4)
    line = _gaussians(q, (0.25, 0.40, 0.55), (1.0, 0.7, 0.5), 0.008) + 0.05 + 0.003 * rng.normal(size=q.size)
    sp = significant_peaks(line, step, [20, 150])
    sigma = measured_broadening(sp["width"])
    assert abs(sigma / 0.008 - 1) < 0.2, sigma
    assert np.isnan(measured_broadening([])) and np.isnan(measured_broadening([np.nan, 0.0]))
    assert np.isclose(measured_broadening([0.01, 0.02, 0.05]), 0.02 / FWHM_PER_SIGMA)


def check_fit_q_factor(tmp):
    """The factor is found exactly where it is planted, a factor beyond the bound stops at the bound (and says
    so), equal scores keep the factor closest to 1, and one peak gives no factor unless allowed."""
    r = np.array([0.25, np.sqrt(2) / 4, np.sqrt(3) / 4, 0.5, np.sqrt(5) / 4])
    f, s, at_bound = fit_q_factor(1.03 * r[[0, 2, 3]], r, 0.05)
    assert np.isclose(f, 1.03) and s < 1e-12 and not at_bound, (f, s)
    f, _, at_bound = fit_q_factor(1.08 * r, r, 0.05)
    assert np.isclose(f, 1.05) and at_bound, f
    f, s, _ = fit_q_factor(r, r, 0.05)
    assert f == 1.0 and s < 1e-12
    assert np.isnan(fit_q_factor([0.26], r, 0.05)[0])
    f, _, _ = fit_q_factor([0.26], r, 0.05, min_peaks=1)
    assert np.isclose(f, 0.26 / 0.25)
    assert np.isnan(fit_q_factor(r, [], 0.05)[0])


def check_reflection_family(tmp):
    """Orders of one reflection are flagged (SY_mg42267's ctrl-40 LV1 at 0.164, 0.330, 0.494 and LV2 at 0.2318,
    0.4574 1/Å); peaks that are not (a 60:40 component's 0.2826, 0.4562, 0.5604, and simple cubic A's rings)
    are not; one peak is named as such."""
    e = np.full(3, 0.002)
    fam = reflection_family([0.164, 0.330, 0.494], e, 0.005)
    assert fam is not None and fam[1] == [1, 2, 3] and abs(fam[0] - 0.1647) < 0.0005, fam
    fam = reflection_family([0.4574, 0.2318], e[:2], 0.005)
    assert fam is not None and fam[1] == [1, 2], fam
    assert reflection_family([0.2826, 0.4562, 0.5604], e, 0.005) is None
    rings = synthetic.ring_positions(4.0, 0.72)
    assert reflection_family(rings, np.full(len(rings), 0.002), 0.005) is None
    assert reflection_family([0.25], [0.002], 0.005) is None
    assert family_text([0.164, 0.330, 0.494], e, 0.005).startswith("orders 1, 2, 3 of 0.164")
    assert family_text([0.25], [0.002], 0.005) == "one peak (d = 4.00 Å)"
    assert family_text(rings, np.full(len(rings), 0.002), 0.005) == ""


def check_scaled_pair(tmp):
    """Each structure takes its own factor: A's rings 2% smaller line up with A's at a factor 1.02; with a bound
    of 0 nothing is scaled."""
    rings = np.array(synthetic.ring_positions(4.0, 0.72))
    small = rings / 1.02
    xs, ys, fx, fy = scaled_pair(rings, rings, small, 0.05)
    assert fx == 1.0 and np.isclose(fy, 1.02) and np.allclose(ys, rings), (fx, fy)
    xs, ys, fx, fy = scaled_pair(rings, rings, small, 0.0)
    assert fx == fy == 1.0 and np.allclose(ys, small)
    _, ys, _, fy = scaled_pair(rings, rings, [], 0.05)
    assert fy == 1.0 and len(ys) == 0


def check_cif_rings_and_simulation(tmp):
    """The CIF's rings are the planted cell's (simple cubic: every h^2 + k^2 + l^2), and simul_xrd_peak gives the
    profile py4DSTEM computes straight from the CIF; a rewritten CIF is read again, not served from the cache."""
    import py4DSTEM
    path = os.path.join(tmp, "cubic.cif")
    synthetic.write_cubic_cif(path, 4.0)
    q, inten = quiet(cif_rings, path, 0.15, 0.75)
    assert np.allclose(q, [g for g in synthetic.ring_positions(4.0, 0.75) if g >= 0.15], atol=1e-6), q
    assert np.all(inten > 0)
    k = np.arange(0.1, 0.8, 0.0005)
    _, prof, peaks = quiet(simul_xrd_peak, path, k, 0.006, 0.005)
    crystal = quiet(py4DSTEM.process.diffraction.Crystal.from_CIF, path, conventional_standard_structure=False)
    quiet(crystal.calculate_structure_factors, k[-1])
    direct = quiet(py4DSTEM.process.diffraction.utils.calc_1D_profile, k, crystal.g_vec_leng, crystal.struct_factors_int,
                   k_broadening=0.006, int_scale=1.0, normalize_intensity=True)
    assert np.allclose(prof, direct), np.abs(prof - direct).max()
    assert np.allclose(np.sort(peaks), [g for g in synthetic.ring_positions(4.0, 0.8) if 0.1 < g < 0.8], atol=0.001)
    synthetic.write_cubic_cif(path, 5.0)
    os.utime(path, ns=(1, 2))           # a new modification time, whatever the file system's resolution
    q5, _ = quiet(cif_rings, path, 0.15, 0.75)
    assert np.allclose(q5, [g for g in synthetic.ring_positions(5.0, 0.75) if g >= 0.15], atol=1e-6), q5
    g_len, _ = quiet(cif_reflections, path, 0.75)
    assert np.isclose(np.min(g_len[g_len > 0]), 0.2)


def check_defaults_on_planted_scans(tmp):
    """With the defaults: A and B components labeled, the diffuse one "no crystalline phase" with no family flag;
    the measured broadening near the planted 0.006 1/Å; q factors near 1 for the planted CIFs; the new columns,
    the run record and the report carry the settings."""
    pa, t, phases = tpm._planted_phase(tmp, ring_width=guarantees.PLANTED_RING_WIDTH)
    for col in ("significant_peaks", "reflection_family", "broadening", "q_factor"):
        assert col in t.columns, col
    expect = {"A": "A", "B": "B", "none": NO_PHASE}
    for _, r in t.iterrows():
        planted = phases[int(r["component"][2:]) - 1]
        if r["status"] == "no profile":
            continue
        assert r["label"] == expect[planted], (r["sample_name"], r["component"], r["label"])
        if planted == "none":
            assert r["reflection_family"] == "" and r["q_factor"] == ""
            continue
        sigma = float(r["broadening"])
        assert 0.0045 < sigma < 0.0075, sigma
        name, f = r["q_factor"].split()[:2]
        assert name == planted and abs(float(f) - 1) <= 0.005, r["q_factor"]
    a_rows = t[[phases[int(c[2:]) - 1] == "A" for c in t["component"]]]
    assert set(a_rows["significant_peaks"]) == {7}, a_rows["significant_peaks"].tolist()
    with open(pa.run_path("run_record.json")) as f:
        step = [s for s in json.load(f)["steps"] if s["step"] == "label_with_margins"][-1]
    st = step["settings"]
    assert st["peaks"] == "significant" and st["broadening"] == "measured" and st["scale_bound"] == 0.05, st
    assert step["resolved"]["settings"] == 1 and step["resolved"]["family_tolerance"] == 0.5 * guarantees.STEP
    report = quiet(pa.summary_report)
    assert "q Factor" in report and "Reflection Family" in report and "used in the first-place test" in report


def check_twelfth_batch_mode(tmp):
    """peaks="matching", broadening="screened" runs the twelfth batch's rule: the matching's peaks, every
    screened setting, the screened look-alike check; the planted labels are the same."""
    pa, t, phases = tpm._planted_phase(tmp, ring_width=guarantees.PLANTED_RING_WIDTH, peaks="matching",
                                       broadening="screened")
    expect = {"A": "A", "B": "B", "none": NO_PHASE}
    for _, r in t.iterrows():
        if r["status"] != "no profile":
            assert r["label"] == expect[phases[int(r["component"][2:]) - 1]], (r["component"], r["label"])
            assert r["broadening"] == "screened"
    assert pa.margin_settings["peaks"] == "matching" and pa.margin_settings["broadening"] == "screened"
    for bad in (dict(peaks="all"), dict(broadening="fitted")):
        try:
            quiet(pa.label_with_margins, **bad)
            raise AssertionError("accepted %s" % bad)
        except ValueError:
            pass


def check_offset_reported(tmp):
    """A CIF with A's cell 3% larger: its q factor on the A components reads 1.030 (within 0.003). Whether the
    factor also decides the label is checked in tests/test_synthesis.py (check_scaled_first_place)."""
    _, t, phases = tpm._planted_phase(tmp, candidates=("A_offset", "B"), ring_width=guarantees.PLANTED_RING_WIDTH)
    a_rows = t[[phases[int(c[2:]) - 1] == "A" for c in t["component"]]]
    assert len(a_rows) == 2
    for v in a_rows["q_factor"]:
        f = [float(p.split()[1]) for p in v.split("; ") if p.startswith("A_offset ")]
        assert f and abs(f[0] - 1.03) <= 0.003, v


def check_family_flag_and_no_peak(tmp):
    """Planted profiles: B's (100) ring with its second and third orders only is flagged as one family, the whole
    A and B patterns are not; a profile of noise alone is "no peak above the noise"."""
    tpm._planted_phase(tmp)
    cif_dir = os.path.join(tpm._PLANTED["root"], "cif")
    fam = guarantees._family_labels(os.path.join(tmp, "family"), cif_dir)
    flags = list(fam["reflection_family"].fillna(""))
    assert flags[0].startswith("orders 1, 2, 3 of 0.2") and flags[1] == "" and flags[2] == "", flags
    q = np.arange(guarantees.LENGTH) * guarantees.STEP
    rng = np.random.default_rng(8)
    profiles = np.array([0.1 + 0.01 * rng.normal(size=q.size), synthetic.phase_profile(q, 4.0) + 0.1])
    pa = quiet(phase_analysis, output_dir=os.path.join(tmp, "noise"))
    quiet(pa.phase_matching_initialization, str_path=[os.path.join(cif_dir, n + ".cif") for n in ("A", "B")],
          target_structures=["A", "B"], profile=profiles, num_comp=2, num_sub=1, crop_q=[0.15, guarantees.Q_RANGE[1]],
          profile_step=guarantees.STEP)
    quiet(pa.MMAD_matching, profile_step_list=None, profile_step_sig_figs=[3], profile_prominence=1e-6, max_num_peaks=3,
          xrd_step_list=[0.0005], xrd_broadening_list=[0.006], xrd_prominence_list=[0.005], num_good_match=2)
    t = quiet(pa.label_with_margins, ring_width=guarantees.PLANTED_RING_WIDTH)
    assert list(t["label"]) == [NO_PEAK, "A"], t[["label", "reason"]]
    assert t["significant_peaks"].iloc[0] == 0


CHECKS = [check_significant_peaks, check_measured_broadening, check_fit_q_factor, check_reflection_family,
          check_scaled_pair, check_cif_rings_and_simulation, check_defaults_on_planted_scans, check_twelfth_batch_mode,
          check_offset_reported, check_family_flag_and_no_peak]


if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    cwd = os.getcwd()
    os.chdir(tmp)     # run folders of objects made without output_dir land here, not in the repository
    failures = 0
    try:
        for check in CHECKS:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    check(tmp)
                print("PASS", check.__name__)
            except Exception as err:
                failures += 1
                print("FAIL", check.__name__, type(err).__name__, err)
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)
    print("%d of %d checks passed" % (len(CHECKS) - failures, len(CHECKS)))
    sys.exit(1 if failures else 0)
