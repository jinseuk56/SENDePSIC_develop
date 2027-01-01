"""Checks for the guarantee tests: the planted-scan generator, and the scorecard itself.

Run with:  python tests/test_guarantees.py
The scorecard's known failures are reported, not failed: this script fails only if a guarantee
that holds today stops holding, or the scorecard cannot be made.
"""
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
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        run = radial_profile_analysis(os.path.join(tmp, "gen"), ["s"], guarantees.LENGTH, 10, None, [], [], verbose=False,
                                      output_dir=os.path.join(tmp, "runs"))
    data = run.radial_var_split[0][0].data
    a_pixels = maps["20260101_000001"] == "A"
    # the planted ring at 0.25 1/Å is bright in A pixels and absent elsewhere
    k = int(round(0.25 / guarantees.STEP))
    assert data[a_pixels][:, k].mean() > 5 * data[~a_pixels][:, k].mean()
    assert np.isclose(run.pixel_size_inv_Ang, guarantees.STEP)


def check_scorecard(tmp):
    card = guarantees.run_guarantees(os.path.join(tmp, "card"))
    status = dict(zip(card["guarantee"], card["status"]))
    print(card[["guarantee", "status", "measured"]].to_string(index=False))
    assert status["Same seed, same output"] == "holds"
    assert status["Scan order does not matter"] == "holds"
    assert status["Refits over seeds and scan subsets cover the planted fractions"] == "skipped"
    assert status["A 2% calibration error is detected and corrected"] == "skipped"
    assert set(status.values()) <= {"holds", "known failure", "skipped"}, status
    for name in ("guarantee_scorecard.csv", "guarantee_scorecard.md"):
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
