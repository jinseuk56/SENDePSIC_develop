"""Checks for the guarantee tests: the planted-scan generator, and the scorecard itself.

Run with:  python tests/test_guarantees.py
The scorecard's known failures are reported, not failed: this script fails only if a guarantee
that holds today stops holding, or the scorecard cannot be made.
"""
import contextlib
import io
import os
import sys
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sendepsic import synthetic, guarantees


def check_generator(tmp):
    rng = np.random.default_rng(0)
    labels = synthetic.label_map((32, 32), {"A": 0.6, "B": 0.3}, rng)
    assert abs((labels == "A").mean() - 0.6) < 1e-3 and abs((labels == "B").mean() - 0.3) < 1e-3
    assert np.allclose(synthetic.ring_positions(4.0, 0.5), [0.25, np.sqrt(2) / 4, np.sqrt(3) / 4, 0.5])
    q = np.arange(guarantees.LENGTH) * guarantees.STEP
    maps = synthetic.write_sample(os.path.join(tmp, "gen"), "s", ["20260101_000001"], {"A": 0.5}, {"A": 4.0}, q)
    from sendepsic.radial_profile import radial_profile_analysis
    with contextlib.redirect_stdout(io.StringIO()):
        run = radial_profile_analysis(os.path.join(tmp, "gen"), ["s"], guarantees.LENGTH, 10, None, [], [], verbose=False,
                                      output_dir=os.path.join(tmp, "runs"))
    data = run.radial_var_split[0][0].data
    a_pixels = maps["20260101_000001"] == "A"
    # the planted ring at 0.25 1/Å is bright in A pixels and absent elsewhere
    k = int(round(0.25 / guarantees.STEP))
    assert data[a_pixels][:, k].mean() > 5 * data[~a_pixels][:, k].mean()
    assert np.isclose(run.pixel_size_inv_Ang, guarantees.STEP)

    # overlap and vacuum regions: an overlap pixel shows both phases' first rings, a vacuum pixel is dim
    frac = {"A": 0.3, "A+B": 0.3, "vacuum": 0.2}
    maps = synthetic.write_sample(os.path.join(tmp, "gen2"), "s", ["20260101_000002"], frac, guarantees.PHASES, q,
                                  mixtures=guarantees.MIXTURES)
    labels = maps["20260101_000002"]
    for name, f in frac.items():
        assert abs((labels == name).mean() - f) < 1e-3, name
    with contextlib.redirect_stdout(io.StringIO()):
        run = radial_profile_analysis(os.path.join(tmp, "gen2"), ["s"], guarantees.LENGTH, 10, None, [], [], verbose=False,
                                      output_dir=os.path.join(tmp, "runs"))
    var, mean = run.radial_var_split[0][0].data, run.radial_avg_split[0][0].data
    ka, kb = int(round(0.25 / guarantees.STEP)), int(round(0.2 / guarantees.STEP))
    overlap, vacuum = labels == "A+B", labels == "vacuum"
    assert var[overlap][:, ka].mean() > 3 * var[vacuum][:, ka].mean() and var[overlap][:, kb].mean() > 3 * var[labels == "A"][:, kb].mean()
    assert mean[vacuum].sum(axis=-1).max() < 0.5 * mean[~vacuum].sum(axis=-1).min()


def check_scorecard(tmp):
    card = guarantees.run_guarantees(os.path.join(tmp, "card"))
    print(card[["guarantee", "mask_rule", "nmf_input", "status", "measured"]].to_string(index=False))
    status = {(r.guarantee, r.mask_rule, r.nmf_input): r.status for r in card.itertuples()}
    for rule in guarantees.RULES:
        assert status[("Same seed, same output", rule, "rescaled 0-1")] == "holds", rule
        assert status[("Scan order does not matter", rule, "rescaled 0-1")] == "holds", rule
        for nmf_input in ("rescaled 0-1", "raw intensity"):
            for name in ("Planted fractions are recovered", "Doubling one sample's intensity leaves its fractions",
                         "The scan-to-scan interval covers the planted fraction"):
                assert (name, rule, nmf_input) in status, (name, rule, nmf_input)
    # what holds today for the two new rules: neither moves when one sample's intensity doubles
    for rule in ("share", "assign"):
        for nmf_input in ("rescaled 0-1", "raw intensity"):
            assert status[("Doubling one sample's intensity leaves its fractions", rule, nmf_input)] == "holds", (rule, nmf_input)
    assert status[("A 2% calibration error is detected and corrected", "-", "-")] == "holds"
    # the weak-pattern check: fit misfit finds the planted vacuum and nothing else, and flags the same pixels when
    # one sample's counts double, with either NMF input; profile noise is scored too, whatever it gives
    for nmf_input in ("rescaled 0-1", "raw intensity"):
        assert status[("The weak-pattern check finds the vacuum", "fit > 0.45", nmf_input)] == "holds", nmf_input
        assert status[("Doubling one sample's counts leaves the weak-pattern flags", "fit > 0.45", nmf_input)] == "holds"
        assert ("The weak-pattern check finds the vacuum", "noise > 0.1", nmf_input) in status
    # the joint-fit guarantees: outputs name their fit, runs from different fits are not combined, and a planted
    # difference between samples is found (none where none is planted) under every rule and input; how far adding
    # a sample moves the others is scored per rule and input, whatever it gives
    assert status[("Every output names the fit that made it", "-", "rescaled 0-1")] == "holds"
    assert status[("Runs from different fits are not combined", "-", "rescaled 0-1")] == "holds"
    for rule in guarantees.RULES:
        for nmf_input in ("rescaled 0-1", "raw intensity"):
            assert status[("A planted difference between samples is found, and none where none is planted", rule,
                           nmf_input)] == "holds", (rule, nmf_input)
            assert ("Adding a sample to the fit leaves the others' fractions", rule, nmf_input) in status
    # labels with margins: the control gets no label for the absent phase, planted phases get their labels, a
    # look-alike within the scale bound leaves the label undecided, a planted lattice offset is reported, one
    # reflection family is flagged; the Au ring width is read
    assert status[("A control without a phase gets no label for it", "percentile", "rescaled 0-1")] == "holds"
    assert status[("Planted phases get their labels", "percentile", "rescaled 0-1")] == "holds"
    assert status[("A look-alike within the scale bound leaves the label undecided", "percentile", "rescaled 0-1")] == "holds"
    assert status[("A planted lattice offset is reported", "percentile", "rescaled 0-1")] == "holds"
    assert status[("A CIF a few percent off the data still gets its label", "percentile", "rescaled 0-1")] == "holds"
    # the synthesis: each component's own orientations, one fit
    assert status[("Each component's orientation comes from its own areas", "-", "-")] == "holds"
    assert status[("The synthesis refuses inputs from different fits", "percentile", "rescaled 0-1")] == "holds"
    assert status[("One reflection family is flagged", "-", "-")] == "holds"
    assert status[("The instrument's ring width is read from the Au scan", "-", "-")] == "holds"
    # films whose CIF is not exact: no wrong label, a cell beyond the q-factor limit named; how often the right label is
    # found is scored, whatever it gives
    percentile = ("percentile", "rescaled 0-1")
    for name in ("A film whose CIF is not exact gets no wrong label", "A CIF beyond the q-factor limit is named",
                 "Without the right CIF no other structure gets its label"):
        assert status[(name,) + percentile] == "holds", name
    assert ("A cubic film gets its label, also from a CIF a few percent off",) + percentile in status
    assert set(status.values()) <= {"holds", "known failure", "skipped"}, status
    for name in ("guarantee_scorecard.csv", "guarantee_scorecard.md", "share_threshold_scan.csv"):
        assert os.path.exists(os.path.join(tmp, "card", name))


CHECKS = [check_generator, check_scorecard]


if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    cwd = os.getcwd()
    os.chdir(tmp)     # run folders of objects made without output_dir land here, not in the repository
    failures = 0
    try:
        for check in CHECKS:
            try:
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
