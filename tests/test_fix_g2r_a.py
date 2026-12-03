"""G2-R fix wave A: second fixes for batches G2R-01, G2R-02 and G2R-05.

The re-audit of the G2 fixes found each first fix closed its own repro and left the
same defect one input over. Each is pinned here with a healthy control and
sabotaged (record: ``docs/surface-grading-2026-12-01-fix-g2r-a.json``):

* explain_confidence_interval judged names the library cannot place against zero.
* legitimate_factor_gap refused an exact pay scale that applies a real group gap.
* subgroup_robustness_audit averaged scores and text as if they were decisions.
* stratified_disparity lost the Mantel-Haenszel interval when strata separate.
* design_group_rates read a group filling one cluster as known exactly.
* necessity_record_status read 'N/A' in a free-text field as written.
* is_employment_domain / resolve_rule_pack read credit, rental, admissions and
  computing domains as employment.
* check_geographic_redlining_risk let one extreme row decide a continuous reading.
* identify_proxy_variables read an unlearnable encoding as a clean screen.
* rank_intervals: the resample-failure branch is pinned.
* compare_to_benchmark renormalised a benchmark that leaves an observed group out.
* calibration_curve divided by span + 1e-10 and passed a span of rounding noise.
* LIME / KernelSHAP explained hard classifiers on their class codes; a lambda
  around a text classifier died inside shap; LinearSHAP died on a binary
  RidgeClassifier.
* detect_heterogeneous_effects / run_full_analysis in cluster designs: the CR1
  test and the percentile cluster bootstrap did not hold their level.
* Side notes: an infinite bootstrap estimate is labelled, the constant-target
  summary gives its own reason, knn_consistency says when it reduces k,
  comprehensive_fairness_test counts a repeated metric once, the KernelSHAP
  'auto' sample count meets the floor, a single-class-0 forest is refused by
  KernelSHAP as by TreeSHAP, calibration_vs_error_parity names a withheld
  verdict, and mediation refuses a fit whose squares overflow.
"""

from __future__ import annotations

import datetime
import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.exceptions import ConfigurationError


def _strict(obj):
    return json.dumps(obj, allow_nan=False, default=str)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, [str(w.message) for w in caught]


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ===========================================================================
# G2R-01. explain_confidence_interval: only a name the library places has a null.
# ===========================================================================


def _ci(*args):
    from vfairness.evaluation.vfairness_metrics.explainer import FairExplAIner

    return FairExplAIner().explain_confidence_interval(*args)


@pytest.mark.parametrize(
    "name, lo, hi",
    [
        ("adverse_impact", 0.9, 1.1),
        ("disparity_ratio", 0.95, 1.05),
        ("four_fifths", 0.9, 1.1),
        ("my_metric", 0.9, 1.1),
        # A higher-is-better floor has no parity value either.
        ("worst_group_accuracy", 0.8, 0.9),
    ],
)
def test_an_interval_for_a_name_without_a_null_is_could_not_check(name, lo, hi):
    e = _ci(name, (lo + hi) / 2, lo, hi)
    assert e.severity == "could_not_check"
    assert "COULD NOT CHECK significance" in e.evaluation
    assert "excludes" not in e.evaluation and "includes" not in e.evaluation
    # The interval itself is still described.
    assert f"[{lo:.4f}, {hi:.4f}]" in e.evaluation
    _strict(e.to_dict())


def test_control_named_metrics_are_read_against_their_parity():
    e = _ci("demographic_parity_ratio", 1.0, 0.9, 1.1)
    assert e.severity == "info" and "includes parity (1)" in e.evaluation
    e = _ci("demographic_parity_difference", 0.2, 0.1, 0.3)
    assert e.severity == "info" and "excludes zero" in e.evaluation
    e = _ci("mae_parity_difference", 0.02, -0.01, 0.05)
    assert e.severity == "info" and "includes zero" in e.evaluation


# ===========================================================================
# G2R-01. legitimate_factor_gap: an exact scale with a group gap is measured.
# ===========================================================================


def _pay_frame(seed=0, n=400):
    rng = np.random.default_rng(seed)
    g = np.array(["A", "B"] * (n // 2))
    exp = rng.integers(0, 30, n)
    return g, exp, pd.DataFrame({"exp": exp})


def _lfg(pay, g, data, log=False):
    from vfairness.evaluation.vfairness_metrics.regression import (
        LegitimateFactor,
        LegitimateFactorSet,
        legitimate_factor_gap,
    )

    fs = LegitimateFactorSet("pay", "1", (LegitimateFactor("exp", "law"),))
    return _quiet(
        legitimate_factor_gap,
        pd.Series(pay),
        pd.Series(g),
        fs,
        data=data,
        focal="B",
        log_outcome=log,
    )


def test_an_exact_pay_scale_with_a_fixed_group_penalty_is_measured():
    g, exp, data = _pay_frame()
    pay = 1000 + 30 * exp - 150 * (g == "B")
    r = _lfg(pay.astype(float), g, data)
    assert r["available"] is True and r["status"] == "limit_exceeded"
    assert r["exact_fit"] is True
    assert r["coefficient"]["value"] == pytest.approx(-150.0, abs=1e-6)
    assert r["coefficient"]["se"] == 0.0 and r["coefficient"]["pvalue"] is None
    assert r["coefficient"]["ci"] == pytest.approx([-150.0, -150.0], abs=1e-6)
    assert r["significant"] is None and "no sampling noise" in r["significance_reason"]
    assert r["direction"] == "focal_lower"
    _strict(r)


@pytest.mark.parametrize("share", [0.95, 0.80])
def test_an_exact_scale_with_a_share_penalty_is_measured_in_log_units(share):
    g, exp, data = _pay_frame(1)
    pay = np.exp(1 + 0.03 * exp) * np.where(g == "B", share, 1.0)
    r = _lfg(pay, g, data, log=True)
    assert r["available"] is True
    assert r["effect"]["log_points"]["value"] == pytest.approx(math.log(share), abs=1e-9)
    assert r["effect"]["exact"]["value"] == pytest.approx(share - 1.0, abs=1e-9)
    _strict(r)


@pytest.mark.parametrize("which", ["constant", "gap_free_scale"])
def test_control_an_exact_fit_with_no_gap_is_still_refused(which):
    g, exp, data = _pay_frame(2)
    pay = np.full(len(g), 3000.0) if which == "constant" else 1000.0 + 30 * exp
    r = _lfg(pay, g, data)
    assert r["available"] is False and r["status"] == "could_not_check"
    assert "rounding noise" in r["reason"]


def test_control_noisy_pay_keeps_its_t_test():
    g, exp, data = _pay_frame(3)
    rng = np.random.default_rng(3)
    pay = 1000 + 30 * exp - 150 * (g == "B") + rng.normal(0, 50, len(g))
    r = _lfg(pay, g, data)
    assert r["available"] is True and r["significant"] is True
    assert r["coefficient"]["se"] > 0 and 0 <= r["coefficient"]["pvalue"] < 1e-6
    assert "exact_fit" not in r


# ===========================================================================
# G2R-01 notes.
# ===========================================================================


def test_the_constant_target_summary_gives_the_reports_own_reason():
    from vfairness.evaluation.vfairness_metrics.explainer import explain_fairness_report
    from vfairness.evaluation.vfairness_metrics.report import regression_fairness_report

    rng = np.random.default_rng(0)
    g = np.array(["a", "b"] * 200)
    report = _quiet(regression_fairness_report, np.ones(400), rng.normal(size=400), g)
    summary = _quiet(explain_fairness_report, report)["summary"]
    assert "the groups were compared" in summary
    assert "y_true is constant" in summary
    assert "did not compare groups" not in summary and "min_group_size" not in summary


def test_control_a_single_group_report_keeps_the_group_size_reason():
    from vfairness.evaluation.vfairness_metrics.explainer import explain_fairness_report
    from vfairness.evaluation.vfairness_metrics.report import regression_fairness_report

    rng = np.random.default_rng(1)
    y = rng.normal(size=80)
    report = _quiet(regression_fairness_report, y, y + rng.normal(0, 0.1, 80), np.array(["a"] * 80))
    summary = _quiet(explain_fairness_report, report)["summary"]
    assert "did not compare groups" in summary and "min_group_size" in summary


def _knn_frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["g"] = rng.choice(["a", "b"], n)
    decisions = (df.x1 + rng.normal(0, 0.5, n) > 0).astype(int)
    return df, decisions


def test_knn_consistency_says_when_it_reduces_k():
    from vfairness.evaluation.vfairness_metrics.individual import knn_consistency

    df, d = _knn_frame()
    r, msgs = _caught(knn_consistency, df, d, ["g"], feature_columns=["x1", "x2"], k=600)
    assert r["k"] == 599 and r["k_requested"] == 600
    assert "overall agreement rate" in r["k_reduced_reason"]
    assert any("k was reduced to 599" in m for m in msgs)
    # The figure really is the overall agreement rate.
    p = float(np.mean(d))
    m = len(d)
    agree = (p * (p * m - 1) + (1 - p) * ((1 - p) * m - 1)) / (m - 1)
    assert r["consistency"] == pytest.approx(agree, abs=1e-9)


def test_control_knn_consistency_at_a_normal_k_reports_no_reduction():
    from vfairness.evaluation.vfairness_metrics.individual import knn_consistency

    df, d = _knn_frame()
    r, msgs = _caught(knn_consistency, df, d, ["g"], feature_columns=["x1", "x2"], k=10)
    assert r["k"] == 10 and r["k_requested"] == 10 and r["k_reduced_reason"] is None
    assert not any("k was reduced" in m for m in msgs)


def test_a_metric_named_twice_is_one_test():
    from vfairness.evaluation.vfairness_metrics.robustness import comprehensive_fairness_test

    rng = np.random.default_rng(0)
    g = np.array(["a", "b"] * 200)
    yp = (rng.random(400) < np.where(g == "a", 0.6, 0.45)).astype(int)
    yt = (rng.random(400) < 0.5).astype(int)
    kw = dict(n_permutations=300, random_state=0)
    r, msgs = _caught(comprehensive_fairness_test, yt, yp, g, ["demographic_parity"] * 3, **kw)
    once = _quiet(comprehensive_fairness_test, yt, yp, g, ["demographic_parity"], **kw)
    assert r["n_tests"] == 1 == once["n_tests"]
    assert r["adjusted_p_values"] == pytest.approx(once["adjusted_p_values"])
    assert any("repeated metric" in m for m in msgs)


@pytest.mark.parametrize("method", ["percentile", "bca", "basic"])
@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_an_infinite_bootstrap_estimate_is_labelled_could_not_check(method, bad):
    from vfairness.evaluation.vfairness_metrics._statistics import bootstrap_ci

    x = np.r_[np.arange(1, 20.0), bad]
    r = _quiet(bootstrap_ci, x, np.mean, 300, method=method, random_state=0)
    d = r.to_dict()
    assert d["metadata"]["could_not_check"] is True
    assert "infinite" in d["metadata"]["could_not_check_reason"]
    assert d["lower_bound"] is None and d["upper_bound"] is None
    assert d["point_estimate"] is None and r.point_estimate == bad
    _strict(d)


def test_an_infinite_stratified_and_metric_estimate_is_labelled_too():
    from vfairness.evaluation.vfairness_metrics._statistics import (
        compute_metric_with_ci,
        stratified_bootstrap_ci,
    )

    x = np.r_[np.arange(1, 20.0), np.inf]
    g = np.array(["a", "b"] * 10)
    r = _quiet(
        stratified_bootstrap_ci,
        x,
        g,
        lambda d, gg: d[gg == "a"].mean() - d[gg == "b"].mean(),
        300,
        random_state=0,
    )
    assert r.metadata["could_not_check"] is True and r.metadata["n_groups"] == 2
    yt = np.array([0, 1] * 50)
    r = _quiet(
        compute_metric_with_ci,
        lambda a, b, s: float("inf"),
        yt,
        yt,
        np.array(["a"] * 50 + ["b"] * 50),
        n_bootstrap=200,
        method="bootstrap",
        random_state=0,
    )
    assert r.metadata["could_not_check"] is True and "infinite" in r.metadata["warning"]


def test_control_a_finite_bootstrap_estimate_keeps_its_interval():
    from vfairness.evaluation.vfairness_metrics._statistics import bootstrap_ci

    r = _quiet(bootstrap_ci, np.arange(1, 21.0), np.mean, 500, random_state=0)
    assert r.point_estimate == pytest.approx(10.5)
    assert r.lower_bound < 10.5 < r.upper_bound
    assert "could_not_check" not in r.metadata


# ===========================================================================
# G2R-02. subgroup_robustness_audit reads decisions and labels as 0/1.
# ===========================================================================


def _sra_data(seed=0, n=200):
    rng = np.random.default_rng(seed)
    a = np.repeat(["x", "y"], n // 2)
    b = np.tile(np.repeat(["p", "q"], n // 4), 2)
    dec = (rng.random(n) < np.where(a == "x", 0.5, 0.3)).astype(int)
    yt = (rng.random(n) < 0.5).astype(int)
    scores = np.clip(0.6 * dec + 0.4 * rng.random(n), 0, 1)
    return {"a": a, "b": b}, dec, yt, scores


@pytest.mark.parametrize("metric", ["error_rate", "tpr", "fpr"])
def test_a_label_metric_over_scores_is_refused(metric):
    from vfairness.evaluation.vfairness_metrics.robustness import subgroup_robustness_audit

    attrs, _dec, yt, scores = _sra_data()
    with pytest.raises(ConfigurationError, match="y_pred holds 200 of 200"):
        subgroup_robustness_audit(scores, attrs, y_true=yt, metric=metric)


def test_a_label_metric_over_text_labels_is_refused():
    from vfairness.evaluation.vfairness_metrics.robustness import subgroup_robustness_audit

    attrs, dec, yt, _s = _sra_data()
    with pytest.raises(ConfigurationError, match="y_true holds"):
        subgroup_robustness_audit(
            dec, attrs, y_true=np.where(yt == 1, "yes", "no"), metric="error_rate"
        )


def test_positive_rate_refuses_codes_and_says_it_cuts_scores():
    from vfairness.evaluation.vfairness_metrics.robustness import subgroup_robustness_audit

    attrs, dec, _yt, scores = _sra_data()
    with pytest.raises(ConfigurationError, match="positive_rate"):
        subgroup_robustness_audit(dec * 2, attrs)
    r, msgs = _caught(subgroup_robustness_audit, scores, attrs)
    assert any("above 0.5" in m for m in msgs)
    sub = pd.Series(attrs["a"]) + "_" + pd.Series(attrs["b"])
    for k, v in r.subgroup_metrics.items():
        assert v["rate"] == pytest.approx(float(np.mean(scores[(sub == k).to_numpy()] > 0.5)))


def test_control_label_metrics_on_decisions_are_measured_by_hand():
    from vfairness.evaluation.vfairness_metrics.robustness import subgroup_robustness_audit

    attrs, dec, yt, _s = _sra_data()
    sub = (pd.Series(attrs["a"]) + "_" + pd.Series(attrs["b"])).to_numpy()
    r = subgroup_robustness_audit(dec, attrs, y_true=yt, metric="tpr")
    for k, v in r.subgroup_metrics.items():
        assert v["rate"] == pytest.approx(dec[(sub == k) & (yt == 1)].mean())
    # Text '1'/'0' and booleans are decisions.
    r2 = subgroup_robustness_audit(
        dec.astype(str), attrs, y_true=yt.astype(bool), metric="error_rate"
    )
    for k, v in r2.subgroup_metrics.items():
        assert v["rate"] == pytest.approx(np.mean(dec[sub == k] != yt[sub == k]))
    assert r2.gerrymandering_detected is not None


# ===========================================================================
# G2R-02. stratified_disparity: the stratified interval does not collapse.
# ===========================================================================


def test_fully_separated_strata_keep_a_stratified_interval():
    from vfairness.evaluation.vfairness_metrics.stratified import stratified_disparity

    r = _quiet(
        stratified_disparity,
        [1, 1, 0, 0] * 10,
        ["F", "F", "M", "M"] * 10,
        (["a"] * 4 + ["b"] * 4) * 5,
        focal="F",
        reference="M",
    )
    mh = r["stratified"]["risk_difference"]
    assert mh["value"] == pytest.approx(1.0)
    assert mh["ci"] is not None and 0.0 < mh["ci"][0] < 1.0 and mh["ci"][1] == pytest.approx(1.0)
    assert "strata account for it" not in r["reading"]
    assert r["reversal"]["reading"].startswith("the pooled and the stratified readings do not")
    _strict(r)


def test_the_stratified_newcombe_interval_covers_at_the_edge():
    """Recomputed by simulation: five strata of 6 per group at a selection rate of
    0.01 and no gap, where Sato's variance gave no interval in about half the
    samples; and 50 to 60 rows per cell at moderate rates."""
    from vfairness.evaluation.vfairness_metrics.stratified import _stratified_newcombe

    z = stats.norm.ppf(0.975)
    for n1, n0, p0, rd, floor in (
        ([6] * 5, [6] * 5, [0.01] * 5, 0.0, 0.93),
        ([50] * 3, [60] * 3, [0.3, 0.4, 0.5], -0.1, 0.92),
    ):
        rng = np.random.default_rng(11)
        n1a, n0a = np.array(n1, float), np.array(n0, float)
        p1 = np.clip(np.array(p0) + rd, 0, 1)
        hits = 0
        for _ in range(600):
            a = rng.binomial(n1, p1).astype(float)
            c = rng.binomial(n0, p0).astype(float)
            d, (lo, hi) = _stratified_newcombe(a, n1a, c, n0a, z)
            hits += lo <= rd <= hi
        assert hits / 600 >= floor, hits


def test_control_healthy_strata_agree_with_the_pooled_reading():
    from vfairness.evaluation.vfairness_metrics.stratified import stratified_disparity

    rng = np.random.default_rng(5)
    n = 2000
    g = rng.choice(["F", "M"], n)
    s = rng.choice(["a", "b", "c"], n)
    y = (rng.random(n) < np.where(g == "F", 0.3, 0.5)).astype(int)
    r = _quiet(stratified_disparity, y, g, s, focal="F", reference="M")
    lo, hi = r["stratified"]["risk_difference"]["ci"]
    plo, phi = r["pooled"]["difference"]["ci"]
    assert lo < -0.2 < hi < 0 and abs(lo - plo) < 0.02 and abs(hi - phi) < 0.02
    assert r["status"] == "found"


# ===========================================================================
# G2R-02. design_* : a group the clusters cannot vary has no design variance.
# ===========================================================================


def _design_data(seed=0):
    rng = np.random.default_rng(seed)
    ya = np.r_[np.ones(167), np.zeros(230)]
    rng.shuffle(ya)
    yb = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 1.0])
    y = np.r_[ya, yb]
    g = np.r_[["a"] * 397, ["b"] * 10]
    return y, g, rng


def test_a_group_in_one_cluster_has_no_variance_and_no_test():
    from vfairness.evaluation.vfairness_metrics.weighting import (
        design_difference,
        design_group_rates,
        design_wald_test,
    )

    y, g, rng = _design_data()
    cl = np.r_[rng.integers(0, 40, 397), [99] * 10]
    est = design_group_rates(y, g, clusters=cl)
    b = est["groups"]["b"]
    assert b["se"] is None and b["interval"] is None and b["design_effect"] is None
    assert "one cluster" in b["variance_reason"]
    assert est["groups"]["a"]["se"] > 0
    diff = design_difference(est, "b", "a")
    assert diff["pvalue"] is None and diff["ci"] is None and "'b'" in diff["reason"]
    assert diff["value"] == pytest.approx(0.7 - 167 / 397)
    wald = design_wald_test(est)
    assert wald["pvalue"] is None and "'b'" in wald["reason"]
    _strict(est)


def test_clusters_equal_to_groups_and_equal_cluster_rates_are_refused():
    from vfairness.evaluation.vfairness_metrics.weighting import (
        design_difference,
        design_group_rates,
        design_wald_test,
    )

    y, g, rng = _design_data()
    est = design_group_rates(y, g, clusters=g)
    assert est["groups"]["a"]["se"] is None and est["groups"]["b"]["se"] is None
    assert design_difference(est, "b", "a")["pvalue"] is None
    assert design_wald_test(est)["pvalue"] is None
    # Two clusters each holding the group at the same rate: zero to rounding.
    y2 = np.r_[y[:397], [1, 0, 1, 0]]
    g2 = np.r_[g[:397], ["b"] * 4]
    c2 = np.r_[rng.integers(0, 40, 397), [50, 50, 51, 51]]
    est2 = design_group_rates(y2, g2, clusters=c2)
    assert est2["groups"]["b"]["se"] is None
    assert "same rate" in est2["groups"]["b"]["variance_reason"]


def test_the_wald_test_names_its_other_refusals():
    from vfairness.evaluation.vfairness_metrics.weighting import (
        design_group_rates,
        design_wald_test,
    )

    one = design_group_rates(np.array([1, 0, 1.0]), np.array(["a", "a", "a"]))
    w = design_wald_test(one)
    assert w["pvalue"] is None and "a test of equal rates needs two" in w["reason"]
    three = design_group_rates(
        np.array([1, 0, 1, 0, 1, 0.0]),
        np.array(["a", "a", "b", "b", "c", "c"]),
        clusters=np.array([1, 2, 1, 2, 1, 2]),
    )
    w = design_wald_test(three)
    assert w["pvalue"] is None and "no denominator degrees of freedom" in w["reason"]


def test_control_a_group_spread_over_clusters_is_measured():
    from vfairness.evaluation.vfairness_metrics.weighting import (
        design_difference,
        design_group_rates,
        design_wald_test,
    )

    y, g, rng = _design_data()
    cl = np.r_[rng.integers(0, 40, 397), rng.integers(40, 45, 10)]
    est = design_group_rates(y, g, clusters=cl)
    assert est["groups"]["b"]["se"] > 0 and est["groups"]["b"]["variance_reason"] is None
    d = design_difference(est, "b", "a")
    assert d["pvalue"] is not None and 0 < d["pvalue"] < 1
    assert design_wald_test(est)["pvalue"] == pytest.approx(d["pvalue"], rel=1e-9)


# ===========================================================================
# G2R-02. necessity_record_status: 'N/A' in a free-text field is empty.
# ===========================================================================


def _record(**over):
    from vfairness.preprocessing.bias_detection.absent_attributes import NECESSITY_FIELDS

    r = {f: "written down" for f in NECESSITY_FIELDS}
    r["deletion_date"] = "2099-06-30"
    r.update(over)
    return r


@pytest.mark.parametrize(
    "text", ["N/A", "n/a", "NA", "#N/A", "-", "...", "not applicable", "TBD", " nan "]
)
def test_an_absence_spelling_in_a_record_field_is_missing(text):
    from vfairness.preprocessing.bias_detection.absent_attributes import necessity_record_status

    r = necessity_record_status(_record(purpose=text), as_of=datetime.date(2026, 12, 1))
    assert r["valid"] is False and r["missing"] == ["purpose"]


@pytest.mark.parametrize("text", ["Fraud prevention", "North America office", "NAFTA review"])
def test_control_a_written_field_is_read(text):
    from vfairness.preprocessing.bias_detection.absent_attributes import necessity_record_status

    r = necessity_record_status(_record(purpose=text), as_of=datetime.date(2026, 12, 1))
    assert r["valid"] is True


def test_a_legitimacy_basis_spelled_as_absence_is_no_basis():
    from vfairness.evaluation.vfairness_metrics.regression import (
        LegitimateFactor,
        LegitimateFactorSet,
    )

    for text in ("N/A", "nan", "-"):
        with pytest.raises(ValueError, match="basis"):
            LegitimateFactor("exp", text)
    with pytest.raises(ValueError, match="name"):
        LegitimateFactorSet("N/A", "1", (LegitimateFactor("exp", "law"),))
    assert LegitimateFactor("exp", "collective agreement, art. 4").basis


def test_group_labels_keep_na_as_a_label():
    from vfairness._favourable import free_text_is_absent, group_label_is_absent

    assert group_label_is_absent("N/A") is False and group_label_is_absent("NA") is False
    assert free_text_is_absent("N/A") is True and free_text_is_absent("NA") is True


# ===========================================================================
# G2R-02. is_employment_domain / resolve_rule_pack.
# ===========================================================================

_NOT_EMPLOYMENT = [
    "mortgage underwriting with employment verification",
    "employment income verification for loans",
    "loan applicants employment status",
    "employment insurance claims",
    "car hiring",
    "equipment hiring",
    "bike hiring scheme",
    "student recruitment",
    "background job processing",
    "ETL job monitoring",
    "tenant screening for employed renters",
    "hire bikes",
    "venue hire",
    "hire of a van",
    "plant hire",
]
_EMPLOYMENT = [
    "job applicants",
    "HR recruiting",
    "staff selection",
    "clinical staff hiring",
    "nurse recruitment",
    "loan officer hiring",
    "hiringPlatform",
    "employment",
    "employment screening",
    "graduate recruitment",
    "background checks for job applicants",
    "candidate employment history in hiring",
    "plant hiring",
]


@pytest.mark.parametrize("domain", _NOT_EMPLOYMENT)
def test_credit_rental_admissions_and_computing_are_not_employment(domain):
    from vfairness.preprocessing.bias_detection.adverse_impact import (
        is_employment_domain,
        resolve_rule_pack,
    )

    assert is_employment_domain(domain) is False
    assert resolve_rule_pack("US", domain)["pack"] != "us_employment"


@pytest.mark.parametrize("domain", _EMPLOYMENT)
def test_control_employment_domains_still_read_as_employment(domain):
    from vfairness.preprocessing.bias_detection.adverse_impact import (
        is_employment_domain,
        resolve_rule_pack,
    )

    assert is_employment_domain(domain) is True
    assert resolve_rule_pack("US", domain)["pack"] == "us_employment"


# ===========================================================================
# G2R-02. check_geographic_redlining_risk: a continuous outcome's scale is robust.
# ===========================================================================


def _zip_frame(drop, n=100, seed=1, outlier=None):
    rng = np.random.default_rng(seed)
    z = np.repeat([f"z{i}" for i in range(6)], n)
    y = rng.normal(50000, 10000, 6 * n)
    y[z == "z0"] -= drop
    if outlier is not None:
        y[350 if n == 100 else 6 * n - 1] = outlier
    return pd.DataFrame({"zip": z, "y": y, "race": rng.choice(["a", "b"], 6 * n)})


def _redline(df):
    from vfairness.preprocessing.bias_detection.historical import check_geographic_redlining_risk

    return _quiet(check_geographic_redlining_risk, df, "zip", "y", "race")


def _has_gap(r):
    return any("outcome disparity" in f for f in r["findings"])


@pytest.mark.parametrize("outlier", [None, 200000.0, 2e6])
def test_one_extreme_income_does_not_hide_a_zip_gap(outlier):
    r = _redline(_zip_frame(25000, outlier=outlier))
    assert _has_gap(r)
    assert r["outcome_analysis"]["gap_scale"]["unit"] == "share_of_central_95_percent_range"
    assert r["outcome_analysis"]["unit_with_max_gap"] == "z0"
    _strict(r)


def test_a_thirty_percent_drop_is_found_at_thirty_rows_per_zip():
    found = sum(_has_gap(_redline(_zip_frame(15000, n=30, seed=s))) for s in range(10))
    assert found >= 8, found


@pytest.mark.parametrize("outlier", [None, 200000.0])
def test_control_continuous_noise_is_not_a_finding(outlier):
    hits = sum(_has_gap(_redline(_zip_frame(0, seed=s, outlier=outlier))) for s in range(10))
    assert hits == 0


def test_control_a_two_valued_outcome_keeps_its_rate_scale():
    rng = np.random.default_rng(0)
    z = np.repeat([f"z{i}" for i in range(6)], 100)
    noise = pd.DataFrame({"zip": z, "y": rng.choice([0, 100], 600), "race": "a"})
    r = _redline(noise)
    assert not _has_gap(r)
    assert r["outcome_analysis"]["gap_scale"]["unit"] == "share_of_observed_range"
    planted = 1 + np.where(z == "z0", rng.random(600) < 0.15, rng.random(600) < 0.5)
    r = _redline(pd.DataFrame({"zip": z, "y": planted.astype(int), "race": "a"}))
    assert _has_gap(r)


# ===========================================================================
# G2R-02. identify_proxy_variables: an unlearnable encoding is not clean.
# ===========================================================================


def _proxy_frame(kind, n=500):
    rng = np.random.default_rng(0)
    race = rng.choice(["a", "b"], n)
    income = (race == "b") + rng.normal(0, 0.3, n)
    col = {
        "float": pd.Series(income),
        "object": pd.Series(income, dtype=object),
        "str": pd.Series(income).astype(str),
    }[kind]
    return pd.DataFrame({"race": race, "income": col})


def _identifier_frame(n=500):
    # Since G2-R2 (2026-12-01) a numeric column held as text is read as numbers
    # (tests/test_fix_g2r2_05.py), so the unlearnable case is pinned with a
    # text identifier: every row holds a level of its own.
    df = _proxy_frame("float", n)
    df["income"] = [f"r{i}x" for i in range(n)]
    return df


@pytest.mark.parametrize("kind", ["object", "str"])
def test_a_numeric_column_held_as_text_is_unassessed_not_clean(kind):
    from vfairness.preprocessing.bias_detection.proxy import identify_proxy_variables

    frame = _identifier_frame()
    if kind == "object":
        frame["income"] = frame["income"].astype(object)
    r, msgs = _caught(identify_proxy_variables, frame, ["race"], feature_columns=["income"])
    assert [row["status"] for row in r.test_ledger] == ["not_testable"]
    assert "occurs more than once" in r.test_ledger[0]["reason"]
    assert len(r.not_assessed) == 1
    assert any("UNASSESSED, not clean" in m for m in msgs)


def test_control_the_same_column_as_numbers_is_a_finding():
    from vfairness.preprocessing.bias_detection.proxy import identify_proxy_variables

    r = _quiet(
        identify_proxy_variables, _proxy_frame("float"), ["race"], feature_columns=["income"]
    )
    assert [x.feature for x in r] == ["income"] and r[0].correlation > 0.8


def test_control_a_repeated_high_cardinality_code_is_encoded_and_measured():
    from vfairness.preprocessing.bias_detection.proxy import identify_proxy_variables

    rng = np.random.default_rng(0)
    z = rng.integers(0, 60, 500)
    race = np.where(
        z < 30, rng.choice(["a", "b"], 500, p=[0.9, 0.1]), rng.choice(["a", "b"], 500, p=[0.1, 0.9])
    )
    df = pd.DataFrame({"race": race, "code": pd.Series(z).map(lambda v: f"K{v:03d}")})
    r = _quiet(identify_proxy_variables, df, ["race"], feature_columns=["code"], max_cardinality=20)
    assert [row["status"] for row in r.test_ledger] == ["finding"]


def test_the_leakage_model_lists_an_unlearnable_column_as_not_used():
    from vfairness.preprocessing.bias_detection.proxy import multivariate_proxy_leakage

    df = _identifier_frame(600)
    df["x"] = np.random.default_rng(1).normal(size=600)
    r, msgs = _caught(multivariate_proxy_leakage, df, ["race"], feature_columns=["income", "x"])
    d = (r[0] if isinstance(r, list) else r).to_dict()
    assert [c["column"] for c in d["columns_not_used"]] == ["income"]
    assert any("left out of the leakage model" in m for m in msgs)


# ===========================================================================
# G2R-02. rank_intervals: the resample-failure branch lists the findings.
# ===========================================================================


def test_resamples_that_empty_a_group_still_list_every_measurable_finding():
    from vfairness.preprocessing.bias_detection.rank_intervals import rank_intervals

    rng = np.random.default_rng(0)
    g = np.r_[["p"] * 300, ["q"] * 300, ["s", "s"], ["t", "t"]]
    y = np.r_[
        (rng.random(300) < 0.4).astype(int),
        (rng.random(300) < 0.6).astype(int),
        [1, 0],
        [0, 1],
    ]
    df = pd.DataFrame({"g": g, "y": y})
    findings = [
        {"attribute": "g", "outcome": "y", "group": "p", "reference": "q", "id": "pq"},
        {"attribute": "g", "outcome": "y", "group": "s", "reference": "t", "id": "st"},
    ]
    out = _quiet(rank_intervals, df, findings, n_boot=200, measure="difference")
    assert out["status"] == "could_not_check" and "resamples left a group" in out["reason"]
    by_id = {f["id"]: f for f in out["findings"]}
    assert set(by_id) == {"pq", "st"}
    assert all(f["status"] == "not_ranked" and f["point_rank"] is None for f in by_id.values())
    # The rate gap of the reference over the focal group, as the measure reads it.
    assert by_id["pq"]["estimate"] == pytest.approx(y[g == "q"].mean() - y[g == "p"].mean())
    assert by_id["st"]["estimate"] == pytest.approx(0.0)


# ===========================================================================
# G2R-02. compare_to_benchmark: a benchmark leaving an observed group out.
# ===========================================================================


def test_a_benchmark_that_leaves_out_an_observed_group_is_not_renormalised():
    from vfairness.preprocessing.bias_detection.representation import compare_to_benchmark

    d = pd.DataFrame({"g": ["m"] * 150 + ["f"] * 150})
    r, msgs = _caught(compare_to_benchmark, d, "g", {"f": 0.3})
    assert r["benchmark_renormalised_from"] is None
    assert r["representation_ratios"]["f"] == pytest.approx(0.5 / 0.3)
    assert r["gaps"]["f"] == pytest.approx(0.2)
    assert r["groups_not_measured"] == ["m"] and r["measurement_status"] == "partial"
    assert any("does not name the observed group" in m for m in msgs)
    r = _quiet(compare_to_benchmark, d, "g", {"f": 50})
    assert r["measurement_status"] == "could_not_measure" and r["representation_ratios"] == {}
    _strict(r)


def test_control_a_complete_percentage_benchmark_is_still_renormalised():
    from vfairness.preprocessing.bias_detection.representation import compare_to_benchmark

    d = pd.DataFrame({"g": ["m"] * 150 + ["f"] * 150})
    r = _quiet(compare_to_benchmark, d, "g", {"m": 50, "f": 50})
    assert r["benchmark_renormalised_from"] == pytest.approx(100.0)
    assert r["representation_ratios"] == {"f": pytest.approx(1.0), "m": pytest.approx(1.0)}


# ===========================================================================
# G2R-05. calibration_curve: a span of rounding noise is constant.
# ===========================================================================


def test_scores_constant_up_to_rounding_have_no_rescale():
    from vfairness.post_processing.calibration.metrics import calibration_curve

    y = np.tile([1, 1, 1, 0, 0, 1, 1, 0, 1, 0], 10)
    s = np.r_[np.full(50, 0.6), np.full(50, 0.1 * 6)]
    assert np.ptp(s) > 0
    with pytest.raises(ValueError, match="rounding"):
        calibration_curve(y, s, normalize=True)


@pytest.mark.parametrize("span", [1e-9, 1e-6, 0.2])
def test_a_real_span_is_rescaled_onto_zero_to_one_exactly(span):
    from vfairness.post_processing.calibration.metrics import calibration_curve

    y = np.tile([1, 1, 1, 0, 0, 1, 1, 0, 1, 0], 10)
    s = np.r_[np.full(50, 0.6), np.full(50, 0.6 + span)]
    r = _quiet(calibration_curve, y, s, normalize=True)
    assert np.asarray(r.prob_pred) == pytest.approx([0.0, 1.0], abs=1e-12)


def test_control_normalised_logits_match_their_probability_scale():
    from vfairness.post_processing.calibration.metrics import calibration_curve

    rng = np.random.default_rng(0)
    p = rng.random(500)
    y = (rng.random(500) < p).astype(int)
    a = _quiet(calibration_curve, y, 0.4 + 0.2 * p, normalize=True)
    b = _quiet(calibration_curve, y, 5 * p - 2, normalize=True)
    assert a.overall_ece == pytest.approx(b.overall_ece, abs=1e-9)


def test_a_withheld_no_conflict_is_named_in_not_assessed():
    from vfairness.post_processing.calibration.tradeoffs import calibration_vs_error_parity

    rng = np.random.default_rng(0)
    g = np.r_[["A"] * 200, ["B"] * 200, ["C"] * 20]
    y = np.r_[(rng.random(400) < 0.5).astype(int), np.ones(20, int)]
    p = np.clip(np.where(y == 1, 0.7, 0.3) + rng.normal(0, 0.05, 420), 0.01, 0.99)
    r = _quiet(calibration_vs_error_parity, y, p, g)
    assert r["conflict_exists"] is None and "conflict_exists" in r["not_assessed"]
    keep = g != "C"
    r = _quiet(calibration_vs_error_parity, y[keep], p[keep], g[keep])
    assert r["conflict_exists"] is not None and "conflict_exists" not in r["not_assessed"]


# ===========================================================================
# G2R-05. LIME / KernelSHAP / LinearSHAP: only coding-invariant outputs.
# ===========================================================================

_KW = dict(instance_id="i", subject_id="s", model_hash="m", data_hash="d")


def _xai_models():
    from sklearn.svm import LinearSVC

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y3 = np.digitize(X[:, 0] + 0.5 * X[:, 1], [-0.5, 0.5])
    y12 = np.where(X[:, 0] + X[:, 1] > 0, 2, 1)
    y01 = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, {
        "three_classes": LinearSVC().fit(X, y3),
        "coded_1_2": LinearSVC().fit(X, y12),
        "coded_0_1": LinearSVC().fit(X, y01),
        "text": LinearSVC().fit(X, np.where(y01 == 1, "approved", "denied")),
    }


def _explainers():
    pytest.importorskip("shap")
    pytest.importorskip("lime")
    from vfairness.xai.explainers import KernelShapExplainer, LimeExplainer

    return [LimeExplainer(), KernelShapExplainer()]


@pytest.mark.parametrize("which", ["three_classes", "coded_1_2"])
def test_a_hard_classifier_not_coded_0_1_is_declined_and_refused(which):
    X, models = _xai_models()
    for e in _explainers():
        ok, msgs = _caught(e.supports, models[which], "blackbox")
        assert ok is False and any("class code" in m for m in msgs)
        with pytest.raises(ValueError, match="class code"):
            _quiet(e.explain_local, models[which], X[0], X[:60], **_KW)


def test_lime_classification_mode_refuses_labels_1_2_rather_than_publish_probability_2():
    X, models = _xai_models()
    lime_ = _explainers()[0]
    with pytest.raises(ValueError, match="class code"):
        _quiet(lime_.explain_local, models["coded_1_2"], X[0], X[:60], mode="classification", **_KW)
    with pytest.raises(ValueError, match="class code"):
        _quiet(
            lime_.explain_global,
            models["coded_1_2"],
            X[:2],
            X[:60],
            subject_id="s",
            model_hash="m",
            data_hash="d",
            mode="classification",
        )


def test_a_lambda_around_a_text_classifier_is_refused_before_the_library_runs():
    X, models = _xai_models()
    fn = lambda a: models["text"].predict(a)  # noqa: E731
    for e in _explainers():
        assert _quiet(e.supports, fn, "blackbox") is True  # nothing to read uncalled
        with pytest.raises(ValueError, match="not numbers"):
            _quiet(e.explain_local, fn, X[0], X[:60], **_KW)


def test_control_a_0_1_hard_classifier_is_still_explained():
    X, models = _xai_models()
    for e in _explainers():
        assert _quiet(e.supports, models["coded_0_1"], "blackbox") is True
        ex = _quiet(e.explain_local, models["coded_0_1"], X[0], X[:60], **_KW)
        assert len(ex.attributions) == 3 and math.isfinite(ex.base_value)


@pytest.mark.parametrize("name", ["RidgeClassifier", "RidgeClassifierCV"])
def test_a_binary_ridge_classifier_is_explained_by_linear_shap(name):
    pytest.importorskip("shap")
    import sklearn.linear_model as lm

    from vfairness.xai.explainers import LinearShapExplainer

    X, _m = _xai_models()
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    m = getattr(lm, name)().fit(X, y)
    assert LinearShapExplainer().supports(m, "linear") is True
    ex = _quiet(LinearShapExplainer().explain_local, m, X[0], X[:50], **_KW)
    assert ex.prediction == pytest.approx(float(m.decision_function(X[:1])[0]), abs=1e-9)
    coef = np.asarray(m.coef_).reshape(-1)
    want = coef * (X[0] - X[:50].mean(axis=0))
    assert [a.contribution for a in ex.attributions] == pytest.approx(list(want), abs=1e-9)
    assert ex.params["local_accuracy_ok"] is True


def test_kernel_shap_refuses_a_forest_fitted_on_class_0_only_as_tree_shap_does():
    pytest.importorskip("shap")
    from sklearn.ensemble import RandomForestClassifier

    from vfairness.xai.explainers import KernelShapExplainer

    X, _m = _xai_models()
    rf0 = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, np.zeros(300, int))
    ok, msgs = _caught(KernelShapExplainer().supports, rf0, "blackbox")
    assert ok is False and any("single outcome" in m for m in msgs)
    with pytest.raises(ValueError, match="single outcome"):
        _quiet(KernelShapExplainer().explain_local, rf0, X[0], X[:20], **_KW)
    rf1 = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, np.ones(300, int))
    ex = _quiet(KernelShapExplainer().explain_local, rf1, X[0], X[:20], **_KW)
    assert ex.prediction == pytest.approx(1.0)


@pytest.mark.parametrize("n_features", [3, 15, 255, 260, 1000])
def test_the_auto_sample_count_meets_the_floor(n_features):
    from vfairness.xai.explainers.shap_adapter import (
        _KERNEL_SAMPLES_PER_FEATURE,
        _kernel_nsamples,
    )

    used = _kernel_nsamples("auto", n_features)
    floor = min(_KERNEL_SAMPLES_PER_FEATURE * (n_features + 1), 2**n_features - 2)
    assert used >= floor and used >= 2 * n_features + 2048


# ===========================================================================
# G2R-05. Cluster designs: Welch on cluster means holds its level.
# ===========================================================================


def _cluster_frames(seed, sizes=(40,) * 10, effect=0.0, het=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    half = len(sizes) // 2
    for c, m in enumerate(sizes):
        u = rng.normal(0, 1)
        treated = c < half
        for i in range(m):
            g = "f" if i % 2 else "m"
            shift = (effect + (het if g == "f" else 0.0)) if treated else 0.0
            rows.append({"cl": c, "g": g, "t": int(treated), "y": u + rng.normal(0, 1) + shift})
    df = pd.DataFrame(rows)
    return df[df.t == 0].drop(columns="t"), df[df.t == 1].drop(columns="t")


def _cluster_run(c, t, seed):
    from vfairness.operations.experimentation.experiment import (
        DesignType,
        ExperimentConfig,
        FairnessExperiment,
    )

    cfg = ExperimentConfig(
        design_type=DesignType.CLUSTER,
        cluster_column="cl",
        n_bootstrap=50,
        random_state=seed,
        min_group_size=2,
    )
    return _quiet(FairnessExperiment(c, t, ["g"], "y", config=cfg).run_full_analysis)


def test_unequal_clusters_no_longer_reject_a_true_null_half_the_time():
    """Measured before: 152 of 300 (0.507) at sizes [5, 200, 20] per arm. Since
    G2-R3 (2026-12-01) a 3 v 3 design has only 20 assignments of its clusters,
    so no p-value can fall below 0.05 and it is could-not-check; the level is
    held at [5, 200, 20] twice per arm (6 v 6). Here 200 runs, nominal 10."""
    r = _cluster_run(*_cluster_frames(0, sizes=(5, 200, 20, 5, 200, 20)), 0)
    assert math.isnan(r.overall_p_value)
    assert "20 distinct assignment" in r.metadata["cluster_test_reason"]
    rej = miss = 0
    for seed in range(200):
        r = _cluster_run(*_cluster_frames(seed, sizes=(5, 200, 20) * 4), seed)
        rej += r.overall_p_value < 0.05
        lo, hi = r.overall_ci
        miss += not (lo <= 0.0 <= hi)
        # The interval is the inverted test: they cannot disagree.
        assert (not (lo <= 0.0 <= hi)) == (r.overall_p_value < 0.05)
    assert rej <= 18 and miss <= 18, (rej, miss)


def test_the_interval_covers_at_five_clusters_per_arm():
    """Measured before: the cluster bootstrap missed the true effect in 0.127 of
    runs at 5 v 5. After, 2,000 runs: 0.040 (null) and 0.063 (effect 1)."""
    miss = 0
    for seed in range(200):
        r = _cluster_run(*_cluster_frames(seed, effect=1.0), seed)
        lo, hi = r.overall_ci
        miss += not (lo <= 1.0 <= hi)
        for e in r.intersection_effects:
            assert math.isfinite(e.ci_lower) and e.ci_lower < e.ci_upper
    assert miss <= 20, miss


def test_the_cluster_result_is_welch_on_cluster_means_recomputed():
    # The pooled t from G2-R2, the cluster randomisation test since G2-R3
    # (2026-12-01). The name is kept for the wave files that cite it.
    from tests.test_fix_g2r3_stats_experiments import cluster_values, reference_p

    c, t = _cluster_frames(3, sizes=(10, 80, 30, 50, 20, 70, 15, 40), effect=0.7)
    r = _cluster_run(c, t, 3)
    mt, mc = t.groupby("cl").y.mean(), c.groupby("cl").y.mean()
    rows_t = [g.y.to_numpy(float) for _, g in t.groupby("cl")]
    rows_c = [g.y.to_numpy(float) for _, g in c.groupby("cl")]
    m, s = cluster_values(rows_t + rows_c)
    arms = [True] * len(rows_t) + [False] * len(rows_c)
    assert r.overall_effect == pytest.approx(mt.mean() - mc.mean(), abs=1e-12)
    assert r.overall_p_value == pytest.approx(reference_p(m, s, arms), abs=1e-12)
    lo, hi = r.overall_ci
    eps = 1e-5 * (hi - lo)
    assert reference_p(m, s, arms, lo + eps) >= 0.05 > reference_p(m, s, arms, lo - eps)
    assert r.metadata["inference"] == "cluster_means"
    assert r.metadata["effect_estimand"] == "difference of mean cluster means"


def test_heterogeneity_in_a_cluster_design_holds_its_level_and_finds_a_real_one():
    null = sum(
        bool(_cluster_run(*_cluster_frames(s, sizes=(40,) * 20), s).heterogeneity_detected)
        for s in range(150)
    )
    assert null <= 15, null
    real = sum(
        bool(_cluster_run(*_cluster_frames(s, sizes=(40,) * 20, het=1.0), s).heterogeneity_detected)
        for s in range(40)
    )
    assert real >= 30, real


def test_control_a_simple_design_keeps_welch_on_rows():
    from vfairness.operations.experimentation.experiment import ExperimentConfig, FairnessExperiment

    c, t = _cluster_frames(4, effect=0.7)
    r = _quiet(
        FairnessExperiment(
            c, t, ["g"], "y", config=ExperimentConfig(n_bootstrap=50, random_state=4)
        ).run_full_analysis
    )
    assert r.overall_p_value == pytest.approx(
        stats.ttest_ind(t.y, c.y, equal_var=False).pvalue, rel=1e-9
    )
    assert r.overall_effect == pytest.approx(t.y.mean() - c.y.mean())
    assert r.metadata["inference"] == "independent_rows"


def test_mediation_refuses_a_fit_whose_squares_overflow():
    from vfairness.operations.experimentation.analysis import ExperimentAnalysis
    from vfairness.operations.experimentation.experiment import ExperimentConfig, FairnessExperiment

    def frames(big):
        r = np.random.default_rng(1)
        n = 100
        c = pd.DataFrame({"g": ["f", "m"] * (n // 2), "m": r.normal(0, 1, n)})
        c["y"] = 0.5 * c["m"] + r.normal(0, 1, n)
        t = pd.DataFrame({"g": ["f", "m"] * (n // 2), "m": r.normal(1, 1, n)})
        t["y"] = 0.5 * t["m"] + 0.5 + r.normal(0, 1, n)
        if big:
            t.loc[0, "y"] = 1e308
        return c, t

    for big in (True, False):
        c, t = frames(big)
        fe = FairnessExperiment(
            c, t, ["g"], "y", config=ExperimentConfig(n_bootstrap=50, random_state=0)
        )
        _quiet(fe.run_full_analysis)
        d, msgs = _caught(ExperimentAnalysis(fe._result, experiment=fe).mediation_analysis, "m")
        if big:
            assert math.isnan(d.total_effect)
            assert set(d.steps_satisfied.values()) == {None}
            assert any("overflow" in m for m in msgs)
        else:
            assert d.total_effect == pytest.approx(1.0, abs=0.3)
            assert d.steps_satisfied["step1_treatment_to_outcome"] is True
