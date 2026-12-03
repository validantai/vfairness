"""G2-R2 fix for batch G2R2-02: the statistics the second re-audit overturned.

Each defect is pinned here with a healthy control and sabotaged (record:
``docs/surface-grading-2026-12-01-fix-g2r2-02.json``):

* stratified_disparity: the status read the CMH test and the reversal reading
  also asked the Mantel-Haenszel interval, so a ``found`` result could read
  "the strata account for it". Both now read one decision.
* design_group_rates / design_difference / design_wald_test: a group in two or
  three clusters of its own was read on a CR1 variance and a t quantile on all
  clusters, and a true null was rejected four times as often as stated. The
  Bell-McCaffrey bias reduction and degrees of freedom (HTZ for the Wald test)
  replace it.
* Side notes: subgroup_robustness_audit names unreadable predictions apart from
  absent ones; generate_recommendation gives no priority to "N/A";
  comprehensive_fairness_test reads any iterable of metric names.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from vfairness.exceptions import ConfigurationError


def _strict(obj):
    return json.dumps(obj, allow_nan=False, default=str)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, [str(w.message) for w in caught]


# ===========================================================================
# stratified_disparity: the status and the reading share one decision.
# ===========================================================================


def test_the_examiners_found_result_does_not_read_as_accounted_for():
    from vfairness.evaluation.vfairness_metrics.stratified import stratified_disparity

    r = _quiet(
        stratified_disparity,
        [0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0],
        list("FMFFMFFMMFM"),
        [0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3],
        focal="F",
        reference="M",
    )
    assert r["status"] == "found" and r["tests"]["cmh"]["pvalue"] < 0.05
    lo, hi = r["stratified"]["risk_difference"]["ci"]
    assert lo < 0 < hi  # the interval and the test disagree here
    assert r["reversal"]["within_strata_shown"] is True
    assert "strata account for it" not in r["reading"]
    assert "not shown within strata" not in r["reading"]
    assert "still includes 0 although the test shows the gap" in r["reading"]
    _strict(r)


def _sparse_design(rng):
    """The examiner's generator: 2 to 24 strata of 1 to 5 rows per group."""
    k = int(rng.integers(2, 25))
    m = int(rng.integers(1, 5))
    gs, ds, ss = [], [], []
    base = rng.random()
    for s in range(k):
        nf, nm = rng.integers(1, m + 2), rng.integers(1, m + 2)
        pf = min(1, max(0, base + 0.35 + rng.normal(0, 0.2)))
        pm = min(1, max(0, base + rng.normal(0, 0.2)))
        for _ in range(nf):
            gs.append("F")
            ds.append(int(rng.random() < pf))
            ss.append(s)
        for _ in range(nm):
            gs.append("M")
            ds.append(int(rng.random() < pm))
            ss.append(s)
    return ds, gs, ss


def test_status_and_reading_never_disagree_over_random_sparse_designs():
    """1,500 of the examiner's designs (the full 12,000 gave 168 contradictions
    before and 0 after). Both directions are checked, and the sweep must reach
    the region where an interval and its test disagree, or it proves nothing."""
    from vfairness.evaluation.vfairness_metrics.stratified import stratified_disparity

    rng = np.random.default_rng(7)
    contradictions, disagreements, found = [], 0, 0
    for _ in range(1500):
        ds, gs, ss = _sparse_design(rng)
        r = _quiet(stratified_disparity, ds, gs, ss, focal="F", reference="M")
        if not r.get("available"):
            continue
        shown = r["reversal"]["within_strata_shown"]
        if (r["status"] == "found") != shown:
            contradictions.append((ds, gs, ss))
        reading = r["reading"]
        if r["status"] == "found":
            found += 1
            if "strata account for it" in reading or "not shown within strata" in reading:
                contradictions.append((ds, gs, ss))
        elif "a gap within strata is not shown in the pooled" in reading:
            contradictions.append((ds, gs, ss))
        disagreements += "although the test" in reading
    assert contradictions == []
    assert found > 500 and disagreements > 20


def test_the_corrected_screen_reads_status_and_reversal_on_one_decision():
    from vfairness.evaluation.vfairness_metrics.stratified import (
        correct_across,
        stratified_disparity,
    )

    rng = np.random.default_rng(3)
    results = []
    for _ in range(40):
        ds, gs, ss = _sparse_design(rng)
        results.append(_quiet(stratified_disparity, ds, gs, ss, focal="F", reference="M"))
    read = _quiet(correct_across, results, correction="bonferroni")
    assert read
    for r in read:
        assert (r["status"] == "found") == r["reversal"]["within_strata_shown"]
        if r["status"] == "found":
            assert "strata account for it" not in r["reading"]


def test_control_a_gap_shown_by_test_and_interval_carries_no_note():
    from vfairness.evaluation.vfairness_metrics.stratified import stratified_disparity

    rng = np.random.default_rng(5)
    n = 2000
    g = rng.choice(["F", "M"], n)
    s = rng.choice(["a", "b", "c"], n)
    y = (rng.random(n) < np.where(g == "F", 0.3, 0.5)).astype(int)
    r = _quiet(stratified_disparity, y, g, s, focal="F", reference="M")
    assert r["status"] == "found" and r["reversal"]["within_strata_shown"] is True
    assert r["reversal"]["pooled_shown"] is True
    assert "although" not in r["reading"]
    assert r["reversal"]["reading"] == (
        "the pooled and the stratified readings do not contradict each other"
    )
    # No gap at all (every group-by-stratum cell selects exactly 40%): not shown
    # on either side, and still no note.
    i = np.arange(2400)
    g0 = np.where(i % 2 == 0, "F", "M")
    s0 = np.array(["a", "b", "c"])[(i // 2) % 3]
    y0 = ((i // 6) % 5 < 2).astype(int)
    r0 = _quiet(stratified_disparity, y0, g0, s0, focal="F", reference="M")
    assert r0["status"] == "not_shown" and r0["reversal"]["within_strata_shown"] is False
    assert r0["reversal"]["pooled_shown"] is False and "although" not in r0["reading"]


# ===========================================================================
# design_*: a group in few clusters of its own is read on its own clusters.
# ===========================================================================


def _own_clusters(rng, n_own, rate_b=0.4, n_b=20):
    g = np.array(["a"] * 400 + ["b"] * n_b)
    cl = np.r_[rng.integers(0, 40, 400), np.arange(n_b) % n_own + 100]
    y = (rng.random(400 + n_b) < np.where(g == "a", 0.4, rate_b)).astype(int)
    return y, g, cl


def _rejections(n_own, draws, rate_b=0.4, n_b=20, seed=5):
    from vfairness.evaluation.vfairness_metrics.weighting import (
        design_difference,
        design_group_rates,
        design_wald_test,
    )

    rng = np.random.default_rng(seed)
    rej = rej_w = tested = 0
    for _ in range(draws):
        y, g, cl = _own_clusters(rng, n_own, rate_b, n_b)
        est = design_group_rates(y, g, clusters=cl)
        d = design_difference(est, "b", "a")
        if d["pvalue"] is None:
            continue
        tested += 1
        rej += d["pvalue"] < 0.05
        w = design_wald_test(est)
        rej_w += w["pvalue"] is not None and w["pvalue"] < 0.05
    return rej / tested, rej_w / tested, tested


@pytest.mark.parametrize("n_own", [2, 3])
def test_a_group_in_two_or_three_own_clusters_holds_its_level(n_own):
    """H0 true, rows independent. Before: 0.225 and 0.220 at a stated 0.05
    (2,000 draws). 600 draws: Monte Carlo se 0.009, so 0.08 is three se over."""
    diff, wald, tested = _rejections(n_own, 600)
    assert tested > 450
    assert diff <= 0.08 and wald <= 0.08


def test_the_examiners_single_case_is_no_longer_significant():
    """b = 7 of 10 split 5/5 over two branches against 167 of 397 in 40: p was
    0.00067 on t(40); Fisher's exact test on the table gives 0.106."""
    from vfairness.evaluation.vfairness_metrics.weighting import (
        design_difference,
        design_group_rates,
        design_wald_test,
    )

    rng = np.random.default_rng(0)
    ya = np.r_[np.ones(167), np.zeros(230)]
    rng.shuffle(ya)
    y = np.r_[ya, [1, 0, 1, 1, 0, 1, 1, 1, 0, 1.0]]
    g = np.r_[["a"] * 397, ["b"] * 10]
    cl = np.r_[rng.integers(0, 40, 397), [98] * 5 + [99] * 5]
    est = design_group_rates(y, g, clusters=cl)
    d = design_difference(est, "b", "a")
    assert d["pvalue"] > 0.05
    assert 1.0 <= d["df"] < 1.5  # one cluster contrast of b, plus a little from a
    assert est["pairwise_df"]["b"]["a"] == pytest.approx(d["df"])
    assert -1.0 <= d["ci"][0] < 0 < d["value"] < d["ci"][1] <= 1.0
    assert design_wald_test(est)["pvalue"] == pytest.approx(d["pvalue"], rel=1e-9)
    _strict(est)


@pytest.mark.parametrize("n_own", [2, 3, 5, 8])
def test_a_group_in_equal_own_clusters_has_clusters_minus_one_df(n_own):
    """Recomputed from the theory: m equal clusters holding only the group give
    the corrected variance the Gram matrix (I - J/m) / (m - 1) up to scale, so
    its Bell-McCaffrey degrees of freedom are exactly m - 1."""
    from vfairness.evaluation.vfairness_metrics.weighting import design_group_rates

    rng = np.random.default_rng(n_own)
    # A draw whose clusters all hold b at one rate has no variance at all
    # (pinned in test_fix_g2r_a); the first draw where they differ is read.
    while True:
        y, g, cl = _own_clusters(rng, n_own, n_b=8 * n_own)
        est = design_group_rates(y, g, clusters=cl)
        if est["groups"]["b"]["variance_reason"] is None:
            break
    assert est["groups"]["b"]["df"] == pytest.approx(n_own - 1, rel=1e-9)
    assert est["df"] == len(np.unique(cl)) - 1


def test_the_corrected_variance_is_unbiased_for_a_group_in_few_clusters():
    """Rows independent, unequal weights, b in 3 clusters of its own of unequal
    size. The true variance of b's Hajek rate is p (1 - p) sum (w / W)^2,
    recomputed here; the CR1 variance averaged about half of it (design effect
    0.24 in the examiner's case)."""
    from vfairness.evaluation.vfairness_metrics.weighting import design_group_rates

    rng = np.random.default_rng(4)
    w_b = rng.uniform(0.5, 2.0, 24)
    g = np.array(["a"] * 300 + ["b"] * 24)
    w = np.r_[np.ones(300), w_b]
    cl = np.r_[rng.integers(0, 30, 300), [100] * 12 + [101] * 8 + [102] * 4]
    true = 0.4 * 0.6 * np.sum((w_b / w_b.sum()) ** 2)
    v = []
    for _ in range(1500):
        y = (rng.random(324) < 0.4).astype(int)
        b = design_group_rates(y, g, weights=w, clusters=cl)["groups"]["b"]
        if b["se"] is not None:
            v.append(b["se"] ** 2)
    assert len(v) > 1400
    assert np.mean(v) / true == pytest.approx(1.0, abs=0.06)


def test_three_groups_hold_the_level_with_one_thin_group():
    """The adjusted F on HTZ degrees of freedom. Before: 0.146 with the thin
    group in 3 clusters of its own (2,000 draws); after 0.036."""
    from vfairness.evaluation.vfairness_metrics.weighting import (
        design_group_rates,
        design_wald_test,
    )

    rng = np.random.default_rng(9)
    rej = tested = 0
    for _ in range(500):
        g = np.array(["a"] * 300 + ["b"] * 30 + ["c"] * 200)
        cl = np.r_[rng.integers(0, 30, 300), np.arange(30) % 3 + 100, rng.integers(200, 230, 200)]
        y = (rng.random(530) < 0.4).astype(int)
        w = design_wald_test(design_group_rates(y, g, clusters=cl))
        if w["pvalue"] is None:
            continue
        tested += 1
        rej += w["pvalue"] < 0.05
    assert tested > 400 and rej / tested <= 0.08


def test_control_power_and_level_where_the_clusters_carry_information():
    """Over-refusal control: a real gap is still found, and a balanced design
    keeps its level."""
    from vfairness.evaluation.vfairness_metrics.weighting import (
        design_difference,
        design_group_rates,
    )

    power, _w, tested = _rejections(10, 300, rate_b=0.7)
    assert tested > 280 and power >= 0.55  # 0.690 over 2,000 draws
    rng = np.random.default_rng(1)
    rej = 0
    for _ in range(300):
        g = rng.permutation(np.array(["a"] * 200 + ["b"] * 200))
        cl = rng.integers(0, 40, 400)
        y = (rng.random(400) < 0.4).astype(int)
        d = design_difference(design_group_rates(y, g, clusters=cl), "b", "a")
        rej += d["pvalue"] < 0.05
    assert 0.02 <= rej / 300 <= 0.09


def test_control_no_clusters_keep_the_row_variance_and_the_normal():
    from vfairness.evaluation.vfairness_metrics.weighting import (
        design_difference,
        design_group_rates,
    )

    rng = np.random.default_rng(2)
    y = (rng.random(300) < 0.4).astype(int)
    g = rng.choice(["a", "b"], 300)
    est = design_group_rates(y, g)
    assert est["pairwise_df"] is None and est["small_sample_basis"] is None
    assert est["groups"]["a"]["df"] is None
    d = design_difference(est, "b", "a")
    assert d["df"] is None and d["pvalue"] is not None


# ===========================================================================
# Side notes.
# ===========================================================================


def test_words_among_scores_are_named_unreadable_not_missing():
    from vfairness.evaluation.vfairness_metrics.robustness import subgroup_robustness_audit

    rng = np.random.default_rng(0)
    n = 200
    attrs = {
        "a": np.repeat(["x", "y"], n // 2),
        "b": np.tile(np.repeat(["p", "q"], n // 4), 2),
    }
    s = rng.random(n).round(3).astype(object)
    s[[3, 50, 120]] = ["high", "low", "maybe"]
    s[7] = None
    r, msgs = _caught(subgroup_robustness_audit, s, attrs)
    assert r.n_rows_missing_prediction == 4 and r.n_rows_unreadable_prediction == 3
    text = " ".join(msgs)
    assert "1 row(s) had no prediction" in text
    assert "3 row(s) held a prediction that is unreadable as a number" in text
    assert "'high'" in text and "4 row(s) had no prediction" not in text
    assert r.gerrymandering_detected is None
    assert r.to_dict()["n_rows_unreadable_prediction"] == 3


def test_control_absent_predictions_are_still_missing_not_unreadable():
    from vfairness.evaluation.vfairness_metrics.robustness import subgroup_robustness_audit

    rng = np.random.default_rng(1)
    n = 200
    attrs = {"a": np.repeat(["x", "y"], n // 2)}
    d = (rng.random(n) < 0.5).astype(float)
    d[[2, 9]] = np.nan
    r, msgs = _caught(subgroup_robustness_audit, d, attrs)
    assert r.n_rows_missing_prediction == 2 and r.n_rows_unreadable_prediction == 0
    assert any("2 row(s) had no prediction" in m for m in msgs)
    assert not any("unreadable" in m for m in msgs)


def test_no_recommendation_carries_no_priority():
    from vfairness.in_processing.analyzer import FairnessTrainingAnalyzer, MethodComparison

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 2))
    y = (rng.random(80) < 0.5).astype(int)
    s = np.array([0, 1] * 40)
    an = FairnessTrainingAnalyzer(X, y, s)
    for comps in ([], None):
        rec = an.generate_recommendation(comps)
        d = rec.to_dict()
        assert d["recommended_method"] == "N/A" and d["priority"] is None
        _strict(d)
    # Control: a graded comparison keeps its priority.
    graded = [
        MethodComparison(
            method_name="m3", accuracy=0.8, fairness_violation=0.01, constraint_satisfied=True
        )
    ]
    rec = an.generate_recommendation(graded)
    assert rec.recommended_method == "m3" and rec.to_dict()["priority"] == "high"


def test_metric_names_may_come_from_any_iterable():
    from vfairness.evaluation.vfairness_metrics.robustness import comprehensive_fairness_test

    rng = np.random.default_rng(0)
    g = np.array(["a", "b"] * 100)
    yp = (rng.random(200) < np.where(g == "a", 0.6, 0.45)).astype(int)
    yt = (rng.random(200) < 0.5).astype(int)
    kw = dict(n_permutations=199, random_state=0)
    names = ["demographic_parity", "equal_opportunity"]
    as_list = _quiet(comprehensive_fairness_test, yt, yp, g, names, **kw)
    as_gen = _quiet(comprehensive_fairness_test, yt, yp, g, (m for m in names), **kw)
    assert as_gen["n_tests"] == as_list["n_tests"] == 2
    assert as_gen["p_values"] == pytest.approx(as_list["p_values"])
    one = _quiet(comprehensive_fairness_test, yt, yp, g, "demographic_parity", **kw)
    assert one["n_tests"] == 1
    with pytest.raises(ConfigurationError, match="not int"):
        comprehensive_fairness_test(yt, yp, g, 5, **kw)
