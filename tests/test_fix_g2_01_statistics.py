"""G2-01 fix wave: what the second examiner proved in the statistics core.

One block per root cause, each with a healthy control that shows real data is
still measured. Expected values are recomputed independently (numpy least
squares, the RNG replayed, the Wald boundaries from their formula), never copied
from the output. The JSON rule: a to_dict writes null for an unmeasured number
(the key kept), the object keeps NaN.
"""

from __future__ import annotations

import importlib
import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError

ST = importlib.import_module("vfairness.evaluation.vfairness_metrics._statistics")
SE = importlib.import_module("vfairness.evaluation.vfairness_metrics._stats_engine")
CL = importlib.import_module("vfairness.evaluation.vfairness_metrics.classification")
DISC = importlib.import_module("vfairness.evaluation.vfairness_metrics.discovery")


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _strict(payload):
    return json.loads(json.dumps(payload, allow_nan=False))


def _assert_could_not_check(res):
    """NaN estimate, NaN bounds, no verdict, a named reason, strict JSON nulls."""
    assert math.isnan(res.lower_bound) and math.isnan(res.upper_bound), res
    assert res.is_significant is None
    assert res.metadata.get("could_not_check") is True
    assert "NaN" in res.metadata.get("could_not_check_reason", "")
    d = _strict(res.to_dict())
    assert d["lower_bound"] is None and d["upper_bound"] is None
    assert d["is_significant"] is None


# ---------------------------------------------------------------------------
# 1. A NaN point estimate has no interval (bootstrap_ci, stratified_bootstrap_ci,
#    bootstrap_over_index, compute_metric_with_ci, CDD percentile path)
# ---------------------------------------------------------------------------

NAN_ROW = np.r_[np.arange(1.0, 20.0), np.nan]


@pytest.mark.parametrize("method", ["percentile", "basic", "bca"])
@pytest.mark.parametrize("seed", [0, 7])
def test_bootstrap_ci_nan_point_estimate_is_could_not_check(method, seed):
    res = _quiet(
        ST.bootstrap_ci, NAN_ROW, np.mean, n_bootstrap=400, method=method, random_state=seed
    )
    assert math.isnan(res.point_estimate)
    _assert_could_not_check(res)
    assert res.n_bootstrap == 0


def test_bootstrap_ci_nan_point_warns_with_the_reason():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ST.bootstrap_ci(NAN_ROW, np.mean, n_bootstrap=200, random_state=0)
    assert any("NaN on the full data" in str(w.message) for w in caught)


@pytest.mark.parametrize("method", ["percentile", "basic"])
def test_bootstrap_ci_healthy_control_is_measured(method):
    data = np.arange(1.0, 21.0)
    res = _quiet(ST.bootstrap_ci, data, np.mean, n_bootstrap=500, method=method, random_state=3)
    assert res.point_estimate == pytest.approx(float(np.mean(data)))
    assert math.isfinite(res.lower_bound) and math.isfinite(res.upper_bound)
    assert res.lower_bound < res.point_estimate < res.upper_bound
    assert "could_not_check" not in res.metadata
    assert "nan_replicates_dropped" not in res.metadata


@pytest.mark.parametrize("seed", [0, 11])
def test_bootstrap_ci_with_nan_replicates_is_could_not_check_with_the_count(seed):
    """A finite point estimate whose statistic is NaN on some resamples. Until the
    G2-R2 re-audit (2026-12-01) those replicates were dropped and the interval
    built from the rest; the bootstrap family now has one rule, any replicate that
    is not a finite number means no interval, and the count is in the reason. The
    count is recomputed by replaying the same generator."""
    data = np.array([0.0, 0.0, 0.0, 0.0, 1.0])

    def stat(x):
        return float(np.mean(x)) if np.sum(x) > 0 else float("nan")

    b = 600
    res = _quiet(ST.bootstrap_ci, data, stat, n_bootstrap=b, random_state=seed)
    rng = np.random.default_rng(seed)
    expected = sum(int(np.sum(data[rng.integers(0, 5, size=5)]) == 0) for _ in range(b))
    assert expected > 0
    assert res.point_estimate == pytest.approx(0.2)
    assert res.metadata["could_not_check"] is True
    assert res.metadata["n_undefined_replicates"] == expected
    assert f"{expected} of {b}" in res.metadata["could_not_check_reason"]
    d = _strict(res.to_dict())
    assert d["lower_bound"] is None and d["upper_bound"] is None and d["is_significant"] is None


def _gap(x, g):
    return float(x[g == 0].mean() - x[g == 1].mean())


@pytest.mark.parametrize("method", ["percentile", "basic"])
def test_stratified_bootstrap_ci_nan_point_estimate_is_could_not_check(method):
    g = np.array([0] * 10 + [1] * 10)
    res = _quiet(
        ST.stratified_bootstrap_ci, NAN_ROW, g, _gap, n_bootstrap=400, method=method, random_state=0
    )
    assert math.isnan(res.point_estimate)
    _assert_could_not_check(res)
    assert res.metadata["n_groups"] == 2


def test_stratified_bootstrap_ci_healthy_control_is_measured():
    data = np.arange(1.0, 21.0)
    g = np.array([0] * 10 + [1] * 10)
    res = _quiet(ST.stratified_bootstrap_ci, data, g, _gap, n_bootstrap=400, random_state=0)
    assert res.point_estimate == pytest.approx(float(data[:10].mean() - data[10:].mean()))
    assert res.lower_bound < res.point_estimate < res.upper_bound
    assert res.is_significant is True


@pytest.mark.parametrize("grouped", [False, True])
def test_bootstrap_over_index_nan_point_estimate_is_could_not_check(grouped):
    groups = np.array(["a"] * 10 + ["b"] * 10) if grouped else None
    res = _quiet(
        ST.bootstrap_over_index,
        20,
        lambda i: float(np.mean(NAN_ROW[i])),
        groups,
        n_bootstrap=400,
        random_state=0,
    )
    assert math.isnan(res.point_estimate)
    _assert_could_not_check(res)


def test_bootstrap_over_index_healthy_control_is_measured():
    data = np.arange(1.0, 21.0)
    res = _quiet(
        ST.bootstrap_over_index,
        20,
        lambda i: float(np.mean(data[i])),
        n_bootstrap=400,
        random_state=0,
    )
    assert res.point_estimate == pytest.approx(10.5)
    assert res.lower_bound < 10.5 < res.upper_bound


@pytest.mark.parametrize("n", [2.5, True, -1, float("nan"), float("inf"), "20"])
def test_bootstrap_over_index_refuses_a_row_count_that_is_not_whole(n):
    with pytest.raises(ConfigurationError, match="whole"):
        ST.bootstrap_over_index(n, lambda i: float(len(i)), n_bootstrap=50, random_state=0)


@pytest.mark.parametrize("n", [20, 20.0, np.int64(20)])
def test_bootstrap_over_index_accepts_a_whole_row_count_in_any_numeric_type(n):
    data = np.arange(1.0, 21.0)
    res = _quiet(
        ST.bootstrap_over_index,
        n,
        lambda i: float(np.mean(data[i])),
        n_bootstrap=200,
        random_state=0,
    )
    assert res.sample_size == 20 and res.point_estimate == pytest.approx(10.5)


def _mean_gap(yt, yp, s):
    return float(np.mean(yp[s == "a"]) - np.mean(yp[s == "b"]))


@pytest.mark.parametrize("seed", [0, 5])
def test_compute_metric_with_ci_nan_point_estimate_is_could_not_check(seed):
    rng = np.random.default_rng(seed)
    s = np.array(["a"] * 100 + ["b"] * 100)
    yt = rng.integers(0, 2, 200)
    yp = rng.random(200)
    yp[0] = np.nan
    res = _quiet(
        ST.compute_metric_with_ci,
        _mean_gap,
        yt,
        yp,
        s,
        n_bootstrap=300,
        random_state=seed,
        method="bootstrap",
    )
    assert math.isnan(res.point_estimate)
    _assert_could_not_check(res)
    assert res.metadata["group_sizes"] == {"a": 100, "b": 100}


def test_compute_metric_with_ci_healthy_control_is_measured():
    rng = np.random.default_rng(2)
    s = np.array(["a"] * 100 + ["b"] * 100)
    yt = rng.integers(0, 2, 200)
    yp = rng.random(200) + 0.3 * (s == "a")
    res = _quiet(
        ST.compute_metric_with_ci,
        _mean_gap,
        yt,
        yp,
        s,
        n_bootstrap=300,
        random_state=0,
        method="bootstrap",
    )
    assert res.point_estimate == pytest.approx(float(yp[:100].mean() - yp[100:].mean()))
    assert res.lower_bound < res.point_estimate < res.upper_bound
    assert "could_not_check" not in res.metadata


def test_compute_metric_with_ci_with_nan_replicates_is_could_not_check_with_the_count():
    """A metric NaN on some resamples (a group keeping too few positives): no
    interval since the G2-R2 re-audit (2026-12-01), the point estimate kept, and
    how many replicates were undefined in the result."""
    rng = np.random.default_rng(4)
    s = np.array(["a"] * 50 + ["b"] * 50)
    yt = np.r_[np.array([1, 1, 1] + [0] * 47), rng.integers(0, 2, 50)]
    yp = rng.integers(0, 2, 100)

    def metric(yt_, yp_, s_):
        pos = (s_ == "a") & (yt_ == 1)
        if pos.sum() < 3:
            return float("nan")
        return float(np.mean(yp_[pos]) - np.mean(yp_[(s_ == "b") & (yt_ == 1)]))

    b = 400
    res = _quiet(
        ST.compute_metric_with_ci,
        metric,
        yt,
        yp,
        s,
        n_bootstrap=b,
        random_state=0,
        method="bootstrap",
    )
    undefined = res.metadata["n_undefined_replicates"]
    assert 0 < undefined < b
    assert res.metadata["could_not_check"] is True and res.is_significant is None
    assert math.isnan(res.lower_bound) and math.isfinite(res.point_estimate)


def test_library_metric_with_a_missing_prediction_is_still_measured():
    """No over-refusal: the library's own metrics exclude a missing row before
    the point estimate, so it stays measured."""
    from vfairness import demographic_parity_difference

    rng = np.random.default_rng(8)
    s = np.array(["a"] * 120 + ["b"] * 120)
    yt = rng.integers(0, 2, 240)
    yp = (rng.random(240) < np.where(s == "a", 0.6, 0.4)).astype(float)
    yp[3] = np.nan
    res = _quiet(
        ST.compute_metric_with_ci,
        demographic_parity_difference,
        yt,
        yp,
        s,
        n_bootstrap=200,
        random_state=0,
    )
    assert math.isfinite(res.point_estimate)
    assert math.isfinite(res.lower_bound) and math.isfinite(res.upper_bound)


@pytest.mark.parametrize("method", ["percentile", "basic"])
def test_cdd_bootstrap_paths_never_publish_an_interval_beside_a_nan_estimate(method):
    rng = np.random.default_rng(0)
    a = np.array(["a"] * 100 + ["b"] * 100)
    yp = (rng.random(200) < np.where(a == "a", 0.6, 0.4)).astype(int)
    strata = np.array([f"s{i % 40}" for i in range(200)])
    res = _quiet(
        CL.conditional_demographic_disparity_with_ci,
        yp,
        a,
        strata,
        n_bootstrap=300,
        random_state=0,
        method=method,
    )
    assert math.isnan(res.point_estimate)
    _assert_could_not_check(res)


def test_pricing_interval_is_never_finite_beside_a_nan_estimate():
    """The library route the examiner used. Whatever pricing does with a missing
    price, a finite interval may only stand beside a finite estimate."""
    from vfairness.evaluation.vfairness_metrics.regression import pricing_disparity_with_ci

    rng = np.random.default_rng(0)
    price = np.r_[rng.normal(100, 5, 60), rng.normal(110, 5, 60)]
    price[5] = np.nan
    res = _quiet(
        pricing_disparity_with_ci, price, ["x"] * 60 + ["y"] * 60, n_bootstrap=200, random_state=0
    )
    finite_bounds = math.isfinite(res.lower_bound) and math.isfinite(res.upper_bound)
    assert finite_bounds == math.isfinite(res.point_estimate)


# ---------------------------------------------------------------------------
# 2. The tie-aware CDD interval refuses a resample with no variation
# ---------------------------------------------------------------------------

A200 = np.array(["a"] * 100 + ["b"] * 100)
S2 = np.array(["s1", "s2"] * 100)


@pytest.mark.parametrize(
    "yp, expected_point",
    [
        (np.ones(200, int), 0.0),
        (np.tile([0, 1], 100), 0.0),
        (np.r_[np.ones(100, int), np.zeros(100, int)], 1.0),
    ],
    ids=["all_selected", "cells_all_0_or_1", "group_a_all_b_none"],
)
def test_cdd_tie_aware_refuses_a_zero_width_interval(yp, expected_point):
    res = _quiet(
        CL.conditional_demographic_disparity_with_ci, yp, A200, S2, n_bootstrap=300, random_state=0
    )
    assert res.method == "stratified_bootstrap_tie_aware"
    assert res.point_estimate == pytest.approx(expected_point)
    assert math.isnan(res.lower_bound) and math.isnan(res.upper_bound)
    assert res.is_significant is None
    assert res.metadata["interval_not_estimated"] is True
    d = _strict(res.to_dict())
    assert d["lower_bound"] is None and d["point_estimate"] == pytest.approx(expected_point)


@pytest.mark.parametrize("seed", [0, 3])
def test_cdd_tie_aware_healthy_control_is_measured(seed):
    rng = np.random.default_rng(seed)
    yp = (rng.random(200) < np.where(A200 == "a", 0.6, 0.4)).astype(int)
    res = _quiet(
        CL.conditional_demographic_disparity_with_ci, yp, A200, S2, n_bootstrap=300, random_state=0
    )
    # Recompute the size-weighted within-stratum range.
    expected = 0.0
    for st_ in ("s1", "s2"):
        m = S2 == st_
        rates = [yp[m & (A200 == g)].mean() for g in ("a", "b")]
        expected += m.mean() * (max(rates) - min(rates))
    assert res.point_estimate == pytest.approx(expected)
    assert res.lower_bound <= res.point_estimate <= res.upper_bound
    assert res.upper_bound > res.lower_bound
    assert "interval_not_estimated" not in res.metadata


def test_cdd_tie_aware_measures_when_only_one_stratum_is_degenerate():
    """No over-refusal: a stratum where everyone is selected sits beside one
    whose rates vary, so the resample does vary and the interval is estimated."""
    rng = np.random.default_rng(1)
    yp = np.where(S2 == "s1", 1, (rng.random(200) < np.where(A200 == "a", 0.7, 0.3)).astype(int))
    res = _quiet(
        CL.conditional_demographic_disparity_with_ci, yp, A200, S2, n_bootstrap=300, random_state=0
    )
    assert math.isfinite(res.lower_bound) and math.isfinite(res.upper_bound)
    assert res.upper_bound > res.lower_bound


# ---------------------------------------------------------------------------
# 3. _stats_engine.fit refuses an exact fit; unidentified coefficients are NaN
# ---------------------------------------------------------------------------

needs_sm = pytest.mark.skipif(not SE.statsmodels_available(), reason="statsmodels not installed")


def _design(s, g):
    return np.column_stack([np.ones(len(s)), s, (g == "B").astype(float)])


G400 = np.array(["A"] * 200 + ["B"] * 200)


@needs_sm
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e6])
def test_fit_refuses_an_outcome_exactly_linear_in_the_predictors(scale):
    s = np.random.default_rng(0).normal(0, 1, 400)
    y = scale * (1 + 2 * s)
    f = SE.fit(y, _design(s, G400), ["c", "s", "b"], SE.LINEAR)
    assert f.converged is False
    assert "reproduce the outcome exactly" in f.reason


@needs_sm
@pytest.mark.parametrize("mean", [0.0, 5e4])
def test_fit_healthy_control_is_converged_with_least_squares_coefficients(mean):
    rng = np.random.default_rng(1)
    s = rng.normal(0, 1, 400)
    y = mean + 1 + 2 * s + 0.5 * (G400 == "B") + rng.normal(0, 1, 400)
    X = _design(s, G400)
    f = SE.fit(y, X, ["c", "s", "b"], SE.LINEAR)
    assert f.converged is True and f.reason is None
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    assert f.params == pytest.approx(beta, rel=1e-8, abs=1e-8)
    assert np.all(f.bse > 0)


@needs_sm
@pytest.mark.parametrize("extra", ["zero", "duplicate"])
def test_fit_publishes_no_estimate_for_a_coefficient_the_design_cannot_identify(extra):
    rng = np.random.default_rng(2)
    s = rng.normal(0, 1, 300)
    y = 1 + 2 * s + rng.normal(0, 1, 300)
    third = np.zeros(300) if extra == "zero" else 2 * s
    f = SE.fit(y, np.column_stack([np.ones(300), s, third]), ["c", "s", "z"], SE.LINEAR)
    assert f.converged is True
    assert f.wald("z")["pvalue"] is None and f.wald("z")["value"] is None
    if extra == "zero":
        # The identified coefficients are the least squares fit without the column.
        beta = np.linalg.lstsq(np.column_stack([np.ones(300), s]), y, rcond=None)[0]
        assert f.params[:2] == pytest.approx(beta)
        assert f.wald("s")["pvalue"] is not None
    else:
        assert f.wald("s")["value"] is None


@needs_sm
@pytest.mark.parametrize("shift", [0.0, 1.0])
def test_differential_prediction_exact_fit_carries_no_numbers(shift):
    from vfairness.evaluation.vfairness_metrics.differential_prediction import (
        differential_prediction,
    )

    s = np.random.default_rng(3).normal(0, 1, 400)
    r = differential_prediction(2 * s + 1 + shift * (G400 == "B"), s, G400)
    assert r["status"] == "could_not_check" and r["available"] is False
    assert "reproduce the outcome exactly" in r["reason"]
    assert "groups" not in r and "tests" not in r
    _strict(r)


@needs_sm
def test_differential_prediction_healthy_control_matches_least_squares():
    from vfairness.evaluation.vfairness_metrics.differential_prediction import (
        differential_prediction,
    )

    rng = np.random.default_rng(4)
    s = rng.normal(0, 1, 400)
    y = 2 * s + 1 + 0.5 * (G400 == "B") + rng.normal(0, 1, 400)
    r = differential_prediction(y, s, G400)
    assert r["status"] == "found"
    xc = s - s.mean()
    d = (G400 == "B").astype(float)
    beta = np.linalg.lstsq(np.column_stack([np.ones(400), xc, d, d * xc]), y, rcond=None)[0]
    assert r["groups"]["B"]["intercept_difference"]["value"] == pytest.approx(beta[2])
    assert r["groups"]["B"]["slope_difference"]["value"] == pytest.approx(beta[3])


@needs_sm
def test_differential_prediction_constant_score_group_has_no_slope_difference():
    """A group with one score value cannot separate its intercept from its slope:
    neither difference has an estimate, while the omnibus test is still read."""
    from vfairness.evaluation.vfairness_metrics.differential_prediction import (
        differential_prediction,
    )

    rng = np.random.default_rng(1)
    s = np.r_[rng.normal(0, 1, 200), np.full(200, 0.7)]
    y = 2 * s + rng.normal(0, 1, 400) + 0.5 * (G400 == "B")
    r = differential_prediction(y, s, G400)
    assert r["tests"]["omnibus"]["pvalue"] is not None
    assert r["groups"]["B"]["slope_difference"]["pvalue"] is None
    assert r["groups"]["B"]["intercept_difference"]["pvalue"] is None


@needs_sm
def test_feature_dif_exact_fit_feature_carries_no_numbers_beside_a_measured_one():
    from vfairness.evaluation.vfairness_metrics.differential_prediction import feature_dif

    rng = np.random.default_rng(5)
    m = rng.normal(0, 1, 400)
    f2 = m + 0.5 * rng.normal(0, 1, 400) + 0.3 * (G400 == "B")
    df = pd.DataFrame({"m": m, "f1": 2 * m + 1, "f2": f2, "g": G400})
    r = feature_dif(df, ["f1", "f2"], "m", "g")
    rows = {row["feature"]: row for row in r["features"]}
    f1 = rows["f1"]
    assert f1["status"] == "could_not_check"
    assert "group_shift" not in f1 and "effect_size" not in f1 and "tests" not in f1
    assert rows["f2"]["status"] in ("found", "not_shown")
    mz = (m - m.mean()) / m.std()
    beta = np.linalg.lstsq(
        np.column_stack([np.ones(400), mz, (G400 == "B").astype(float)]), f2, rcond=None
    )[0]
    assert rows["f2"]["group_shift"]["B"]["value"] == pytest.approx(beta[2])
    _strict(r)


# ---------------------------------------------------------------------------
# 4. reliability_tier, sequential_fairness_test, MultipleTestingResult
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n", [float("inf"), np.float64("inf"), np.float32("inf"), float("nan"), float("-inf")]
)
def test_reliability_tier_calls_a_size_nobody_counted_invalid(n):
    assert ST.reliability_tier(n) == "invalid"


@pytest.mark.parametrize(
    "n, tier",
    [
        (100, "reliable"),
        (99, "caution"),
        (30, "caution"),
        (29, "underpowered"),
        (10, "underpowered"),
        (9, "invalid"),
        (10**400, "reliable"),
        (np.int64(250), "reliable"),
    ],
)
def test_reliability_tier_healthy_sizes_keep_their_tier(n, tier):
    assert ST.reliability_tier(n) == tier


@pytest.mark.parametrize(
    "kwargs",
    [
        {"power": float("nan")},
        {"power": 0.05},
        {"power": 0.01},
        {"power": 1.0},
        {"power": True},
        {"effect_size": float("nan")},
        {"effect_size": 0.0},
        {"effect_size": -0.5},
        {"effect_size": float("inf")},
        {"effect_size": "0.2"},
    ],
)
def test_sequential_fairness_test_refuses_an_unusable_design(kwargs):
    rng = np.random.default_rng(0)
    with pytest.raises(ConfigurationError, match="sequential_fairness_test"):
        ST.sequential_fairness_test(rng.normal(0, 1, 50), rng.normal(1, 1, 50), **kwargs)


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_sequential_fairness_test_refuses_an_infinite_observation(bad):
    r = ST.sequential_fairness_test([bad, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0])
    assert r["available"] is False and r["decision"] == "could_not_check"
    assert "infinite" in r["reason"]
    assert r["logLikelihoodRatio"] is None
    _strict(r)


@pytest.mark.parametrize("power, effect, alpha", [(0.8, 0.2, 0.05), (0.9, 0.5, 0.01)])
def test_sequential_fairness_test_healthy_design_is_decided(power, effect, alpha):
    rng = np.random.default_rng(6)
    r = ST.sequential_fairness_test(
        rng.normal(0, 1, 300), rng.normal(1, 1, 300), alpha=alpha, power=power, effect_size=effect
    )
    assert r["available"] is True
    assert r["upperBoundary"] == pytest.approx(math.log(power / alpha), abs=1e-4)
    assert r["lowerBoundary"] == pytest.approx(math.log((1 - power) / (1 - alpha)), abs=1e-4)
    assert math.isfinite(r["logLikelihoodRatio"])
    assert r["decision"] == "reject_h0_groups_differ"


@pytest.mark.parametrize("pvals", [[0.01, np.nan], [np.nan, np.nan], [0.001, 0.2, np.nan]])
def test_multiple_testing_to_dict_writes_null_for_a_hypothesis_never_tested(pvals):
    res = ST.benjamini_yekutieli_correction(np.array(pvals))
    d = _strict(res.to_dict())
    tested = [not math.isnan(p) for p in pvals]
    assert d["tested_mask"] == tested
    for verdict, was_tested, obj in zip(d["rejection_mask"], tested, res.rejection_mask):
        if was_tested:
            assert verdict is bool(obj)
        else:
            assert verdict is None
    # The object keeps its bool array.
    assert res.rejection_mask.dtype == bool


def test_multiple_testing_to_dict_healthy_family_keeps_every_verdict():
    p = np.array([0.001, 0.04, 0.3])
    d = _strict(ST.benjamini_hochberg_correction(p).to_dict())
    # Step-up by hand: ranks 1..3, bars 0.05 * k / 3.
    assert d["rejection_mask"] == [True, False, False]
    assert d["n_not_tested"] == 0


def test_multiple_testing_result_keeps_the_untested_state():
    """The record (not only its payload): untested entries stay NaN and are
    counted, and a tested one keeps its adjusted p."""
    res = ST.benjamini_hochberg_correction(np.array([0.01, np.nan, 0.03]))
    assert res.tested_mask.tolist() == [True, False, True]
    assert res.n_not_tested == 1
    assert math.isnan(res.adjusted_p_values[1])
    # BH over the two tested: sorted 0.01, 0.03 -> min(0.01 * 2 / 1, 0.03) = 0.02, 0.03.
    assert res.adjusted_p_values[0] == pytest.approx(0.02)
    assert res.adjusted_p_values[2] == pytest.approx(0.03)


# ---------------------------------------------------------------------------
# 5. Smaller observations: whole counts and finite_or_none
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("successes, n", [(2.5, 10), (2, 10.5), (True, 10), (2, "10")])
def test_empirical_likelihood_ci_refuses_a_count_that_is_not_whole(successes, n):
    with pytest.raises(ConfigurationError, match="whole number"):
        ST.empirical_likelihood_ci(successes, n)


def test_empirical_likelihood_ci_whole_counts_in_any_numeric_type_agree():
    base = ST.empirical_likelihood_ci(2, 10)
    for s, n in ((2.0, 10.0), (np.int64(2), np.int64(10))):
        other = ST.empirical_likelihood_ci(s, n)
        assert other.lower_bound == pytest.approx(base.lower_bound)
        assert other.upper_bound == pytest.approx(base.upper_bound)
    # The lower bound solves -2 log R(p) = chi2(1, 0.95) by hand. The library's
    # normal quantile is the Abramowitz-Stegun approximation (z 1.96039 for
    # 1.95996), so the critical value is matched to 1e-3.
    p, phat = base.lower_bound, 0.2
    stat = 2 * (2 * math.log(phat / p) + 8 * math.log((1 - phat) / (1 - p)))
    assert stat == pytest.approx(3.841458820694124, rel=1e-3)


@pytest.mark.parametrize("n_a, n_b", [(2.5, 5), (5, 4.5), (True, 5), (5, np.True_)])
def test_min_attainable_p_mannwhitney_a_size_that_is_not_whole_is_could_not_check(n_a, n_b):
    # None is this function's could-not-check, as for a size of 0 or NaN.
    assert ST.min_attainable_p_mannwhitney(n_a, n_b) is None


def test_min_attainable_p_mannwhitney_whole_sizes_agree():
    assert ST.min_attainable_p_mannwhitney(5.0, 5) == pytest.approx(
        ST.min_attainable_p_mannwhitney(5, 5)
    )
    # Exact two-sided floor for 5 v 5 is 2 / C(10, 5); the tie-corrected one is lower.
    assert ST.min_attainable_p_mannwhitney(5, 5) <= 2 / math.comb(10, 5)


@pytest.mark.parametrize("value", [True, False, np.True_, 10**400, -(10**400)])
def test_finite_or_none_refuses_a_bool_and_an_int_past_the_float_range(value):
    assert SE.finite_or_none(value) is None


@pytest.mark.parametrize(
    "value, expected", [(3, 3.0), (np.float32(0.5), 0.5), (np.int64(-7), -7.0), (10**300, 1e300)]
)
def test_finite_or_none_healthy_numbers_pass(value, expected):
    assert SE.finite_or_none(value) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# 6. ColumnRole: a record whose confidence was not measured keeps its role
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["unknown", "job_relevant", "protected"])
def test_column_role_with_unmeasured_confidence_keeps_its_role(role):
    rec = DISC.ColumnRole("c", role, float("nan"), "reason")
    assert rec.role == role
    d = _strict(rec.to_dict())
    assert d["role"] == role and d["confidence"] is None


def test_column_role_measured_confidence_control():
    rec = DISC.ColumnRole("age", "protected", 0.91234, "auto-detected", category="age")
    d = _strict(rec.to_dict())
    assert d == {
        "column": "age",
        "role": "protected",
        "confidence": 0.912,
        "reason": "auto-detected",
        "category": "age",
        "evidence": {},
    }
