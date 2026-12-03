"""G2-R3 re-audit fixes: stratified_disparity, correct_across, generate_recommendation.

stratified_disparity: the Mantel-Haenszel difference is p1 - p0 of two separately
weighted sums, so a gap exactly zero in every stratum came out -5.6e-17 and the
raw sign product called it a reversal of direction (Simpson's pattern): 375 of
4,000 designs with a pooled gap and none within strata. Direction is now read
after rounding, in one helper every reader goes through, and a weighted
difference of zero-in-every-stratum gaps is 0.

correct_across: its own pin never reached a corrected 'found' whose interval
includes 0, so a corrected status that also asked the interval to exclude 0
stayed green. The G2-R2 case is pinned through correct_across([r], 'none').

generate_recommendation: two of the four N/A branches (satisfying with no
measurable accuracy, every method collapsed) had no pin on their priority.
"""

import json
import warnings

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics.stratified import (
    SIGN_REVERSAL,
    correct_across,
    stratified_disparity,
)


def _read(y, g, s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return stratified_disparity(
            np.asarray(y), np.asarray(g), np.asarray(s), focal="F", reference="M"
        )


def _examiner_repro():
    y = [1] * 13 + [0] * 37 + [1, 0, 0] * 10 + [1, 0, 0] * 7
    g = ["F"] * 12 + ["M"] + ["F"] * 5 + ["M"] * 32 + ["F"] * 30 + ["M"] * 21
    s = ["hi"] * 13 + ["lo"] * 37 + ["mid"] * 51
    return y, g, s


def test_a_gap_zero_in_every_stratum_has_no_direction():
    y, g, s = _examiner_repro()
    r = _read(y, g, s)
    # Recomputed: every stratum's focal and reference rates are equal.
    for row in r["per_stratum"]:
        assert (
            row["selected_focal"] * row["n_reference"] == row["selected_reference"] * row["n_focal"]
        )
    mh = r["stratified"]["risk_difference"]["value"]
    assert mh == pytest.approx(0.0, abs=1e-15) and np.copysign(1.0, mh) == 1.0
    assert r["tests"]["cmh"]["statistic"] == pytest.approx(0.0, abs=1e-12)
    assert r["reversal"]["estimates_reverse"] is False
    assert r["reversal"]["pooled_shown"] is True
    for text in (r["reading"], r["reversal"]["reading"]):
        assert "reverses" not in text and "Simpson" not in text
        assert "-0.000" not in text
    assert "the strata account for it" in r["reversal"]["reading"]
    json.dumps(r, allow_nan=False)
    (c,) = correct_across([r], correction="none")
    assert c["reversal"]["estimates_reverse"] is False
    assert "Simpson" not in c["reading"] and "reverses" not in c["reading"]


def test_the_rounding_family_has_no_false_reversal():
    """The examiner's family: 4,000 designs, a pooled gap, every stratum gap 0.

    Before the fix 378 of them read estimates_reverse True (375 with the pooled
    gap shown, so the sentence named a Simpson's pattern).
    """
    rng = np.random.default_rng(1)
    reversed_, pooled_shown, n = 0, 0, 4000
    for _ in range(n):
        nf1, nr1 = rng.integers(10, 40), rng.integers(1, 6)
        nf0, nr0 = rng.integers(1, 6), rng.integers(10, 40)
        mf, mr = rng.integers(3, 12, 2)
        ys = [1] * (nf1 + nr1) + [0] * (nf0 + nr0) + [1, 0, 0] * mf + [1, 0, 0] * mr
        gs = ["F"] * nf1 + ["M"] * nr1 + ["F"] * nf0 + ["M"] * nr0
        gs += ["F"] * (3 * mf) + ["M"] * (3 * mr)
        ss = ["hi"] * (nf1 + nr1) + ["lo"] * (nf0 + nr0) + ["mid"] * (3 * mf + 3 * mr)
        r = _read(ys, gs, ss)
        reversed_ += r["reversal"]["estimates_reverse"]
        pooled_shown += r["reversal"]["pooled_shown"]
        assert r["stratified"]["risk_difference"]["value"] == pytest.approx(0.0, abs=1e-15)
    assert reversed_ == 0
    # The family does what it is for: the pooled gap is shown in almost all.
    assert pooled_shown > 0.9 * n


def test_a_kept_reading_with_rounding_noise_is_read_without_direction():
    """correct_across re-reads a stored result: a value kept from before the fix
    (-5.55e-17) goes through the same rounding reader."""
    y, g, s = _examiner_repro()
    r = _read(y, g, s)
    r["stratified"]["risk_difference"]["value"] = -5.551115123125783e-17
    (c,) = correct_across([r], correction="none")
    assert c["reversal"]["estimates_reverse"] is False
    assert "Simpson" not in c["reversal"]["reading"]


def test_a_real_reversal_is_still_named():
    # Within each stratum F is selected 0.1 more often; pooled, far less often.
    y = [1] * 90 + [0] * 10 + [1] * 800 + [0] * 200 + [1] * 200 + [0] * 800 + [1] * 10 + [0] * 90
    g = ["F"] * 100 + ["M"] * 1000 + ["F"] * 1000 + ["M"] * 100
    s = ["A"] * 1100 + ["B"] * 1100
    r = _read(y, g, s)
    pooled = 290 / 1100 - 810 / 1100
    assert r["pooled"]["difference"]["value"] == pytest.approx(pooled)
    assert r["stratified"]["risk_difference"]["value"] == pytest.approx(0.1)
    assert r["reversal"]["estimates_reverse"] is True
    assert r["reversal"]["kind"] == SIGN_REVERSAL
    assert "Simpson's paradox" in r["reading"]


def test_a_small_real_gap_keeps_its_direction():
    # One stratum: F 1 of 1000 selected, M 0 of 1000, pooled the same table;
    # a gap of 0.001 is far above rounding and keeps its sign.
    y = [1] + [0] * 999 + [0] * 1000
    g = ["F"] * 1000 + ["M"] * 1000
    s = ["only"] * 2000
    r = _read(y, g, s)
    assert r["stratified"]["risk_difference"]["value"] == pytest.approx(0.001)
    assert r["pooled"]["difference"]["value"] == pytest.approx(0.001)
    # Same direction pooled and within: no reversal, and no zeroing.
    assert r["reversal"]["estimates_reverse"] is False


@pytest.mark.parametrize("correction", ["none", "bonferroni", "benjamini_hochberg"])
def test_a_corrected_found_whose_interval_includes_zero_stays_found(correction):
    """The G2-R2 case: CMH p 0.0495 shows the gap, the Mantel-Haenszel interval
    [-0.015, +0.811] includes 0. The status is the test's decision, the
    interval is a note beside it, after the correction as before."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = stratified_disparity(
            [0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0],
            list("FMFFMFFMMFM"),
            [0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3],
            focal="F",
            reference="M",
        )
    assert r["tests"]["cmh"]["pvalue"] == pytest.approx(0.0495, abs=5e-4)
    lo, hi = r["stratified"]["risk_difference"]["ci"]
    assert lo < 0 < hi
    (c,) = correct_across([r], correction=correction)
    # A family of one: every correction leaves p as it is.
    assert c["tests"]["cmh"]["adjusted_pvalue"] == pytest.approx(r["tests"]["cmh"]["pvalue"])
    assert c["status"] == "found"
    assert c["reversal"]["within_strata_shown"] is True
    assert (c["status"] == "found") == c["reversal"]["within_strata_shown"]
    assert "still includes 0 although the test shows the gap" in c["reading"]
    assert "the strata account for it" not in c["reading"]


def _analyzer():
    from vfairness.in_processing.analyzer import FairnessTrainingAnalyzer

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 2))
    y = (rng.random(80) < 0.5).astype(int)
    return FairnessTrainingAnalyzer(X, y, np.array([0, 1] * 40))


@pytest.mark.parametrize("bad_accuracy", [float("nan"), None, float("inf")])
def test_satisfying_methods_without_a_measured_accuracy_carry_no_priority(bad_accuracy):
    from vfairness.in_processing.analyzer import MethodComparison

    comps = [
        MethodComparison(
            method_name=name,
            accuracy=bad_accuracy,
            fairness_violation=0.01,
            constraint_satisfied=flag,
        )
        for name, flag in (("a", True), ("b", np.bool_(True)))
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = _analyzer().generate_recommendation(comps)
    d = rec.to_dict()
    assert d["recommended_method"] == "N/A"
    assert d["priority"] is None
    assert "satisfy the fairness constraint" in d["rationale"]
    json.dumps(d, allow_nan=False)


def test_every_method_collapsed_carries_no_priority():
    from vfairness.in_processing.analyzer import MethodComparison

    comps = [
        MethodComparison(
            method_name=name,
            accuracy=0.69,
            fairness_violation=0.0,
            constraint_satisfied=True,
            parameters={"degenerate_constant_predictions": flag},
        )
        for name, flag in (("a", True), ("b", np.bool_(True)), ("c", True))
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = _analyzer().generate_recommendation(comps)
    d = rec.to_dict()
    assert d["recommended_method"] == "N/A"
    assert d["priority"] is None
    assert "collapsed to a constant prediction" in d["rationale"]
    json.dumps(d, allow_nan=False)


def test_a_graded_comparison_keeps_its_priority():
    from vfairness.in_processing.analyzer import MethodComparison

    an = _analyzer()
    sat = [
        MethodComparison(
            method_name="m", accuracy=0.8, fairness_violation=0.01, constraint_satisfied=True
        )
    ]
    assert an.generate_recommendation(sat).to_dict()["priority"] == "high"
    ranked = [
        MethodComparison(
            method_name="r", accuracy=0.8, fairness_violation=0.2, constraint_satisfied=False
        )
    ]
    assert an.generate_recommendation(ranked).to_dict()["priority"] == "medium"
