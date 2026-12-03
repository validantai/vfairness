"""Intervals chosen by metric type: Wilson, Newcombe, Katz, Jeffreys (2026-11-16).

Before this date every disparity interval from ``compute_metric_with_ci`` was a
stratified bootstrap, also for small groups, and ``method='bayesian'`` warned and
ran that same bootstrap. These tests pin the closed forms against independent
implementations (statsmodels) and a published worked example, pin the routing,
and pin the refusal of a Bayesian request on a metric that has no Bayesian
interval.

Reference parity rows follow the convention of test_reference_parity_registry.py:
every row also asserts that a value moved by three tolerances is REFUSED by the
same comparison, so a row cannot pass by being unable to fail.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

smp = pytest.importorskip("statsmodels.stats.proportion")

from vfairness.evaluation.vfairness_metrics import _statistics as S  # noqa: E402
from vfairness.evaluation.vfairness_metrics.classification import (  # noqa: E402
    demographic_parity_difference,
    demographic_parity_difference_with_ci,
    disparate_impact_ratio_with_ci,
    equal_opportunity_difference_with_ci,
    equalized_odds_difference_with_ci,
)
from vfairness.exceptions import ConfigurationError  # noqa: E402

TOL = 1e-9


def _agrees(ours: float, theirs: float, tol: float = TOL) -> bool:
    return abs(ours - theirs) <= tol


def _assert_parity(ours: float, theirs: float, tol: float = TOL) -> None:
    assert _agrees(ours, theirs, tol), (ours, theirs)
    # The same comparison must refuse a wrong answer.
    assert not _agrees(ours + 3 * max(tol, 1e-6), theirs, tol)


# --- Wilson, single rate ---------------------------------------------------


@pytest.mark.parametrize(
    "successes,trials", [(0, 7), (1, 30), (15, 148), (37, 40), (50, 50), (400, 1000)]
)
@pytest.mark.parametrize("level", [0.80, 0.90, 0.95, 0.99])
def test_wilson_matches_statsmodels(successes, trials, level):
    ours = S.wilson_score_interval(successes, trials, level)
    lo, hi = smp.proportion_confint(successes, trials, alpha=1 - level, method="wilson")
    _assert_parity(ours.lower_bound, float(lo), 1e-10)
    _assert_parity(ours.upper_bound, float(hi), 1e-10)


# --- Newcombe, difference of two rates -------------------------------------


def test_newcombe_reproduces_the_published_worked_example():
    # Newcombe (1998) Table II, example (a): 56/70 against 48/80, method 10.
    r = S.newcombe_difference_ci(56, 70, 48, 80, 0.95)
    assert r.method == "newcombe_hybrid_score"
    assert abs(r.point_estimate - 0.2) < 1e-12
    assert round(r.lower_bound, 4) == 0.0524
    assert round(r.upper_bound, 4) == 0.3339


@pytest.mark.parametrize(
    "x1,n1,x2,n2",
    [
        (56, 70, 48, 80),
        (0, 22, 114, 1601),
        (9, 10, 3, 10),
        (5, 5, 0, 5),
        (425, 500, 312, 380),
        (1, 40, 2, 35),
    ],
)
@pytest.mark.parametrize("level", [0.90, 0.95, 0.99])
def test_newcombe_matches_statsmodels(x1, n1, x2, n2, level):
    ours = S.newcombe_difference_ci(x1, n1, x2, n2, level)
    lo, hi = smp.confint_proportions_2indep(
        x1, n1, x2, n2, method="newcomb", compare="diff", alpha=1 - level
    )
    _assert_parity(ours.lower_bound, float(lo), 1e-9)
    _assert_parity(ours.upper_bound, float(hi), 1e-9)


def test_newcombe_refuses_impossible_counts_and_reports_an_empty_group():
    with pytest.raises(ConfigurationError):
        S.newcombe_difference_ci(11, 4, 2, 10)
    empty = S.newcombe_difference_ci(0, 0, 2, 10)
    assert math.isnan(empty.lower_bound) and empty.metadata["could_not_check"] is True


# --- Katz, ratio of two rates ----------------------------------------------


@pytest.mark.parametrize(
    "x1,n1,x2,n2", [(30, 100, 50, 100), (12, 80, 40, 90), (300, 1000, 330, 1000)]
)
@pytest.mark.parametrize("level", [0.90, 0.95])
def test_katz_matches_statsmodels_log_ratio(x1, n1, x2, n2, level):
    ours = S.katz_ratio_ci(x1, n1, x2, n2, level)
    lo, hi = smp.confint_proportions_2indep(
        x1, n1, x2, n2, method="log", compare="ratio", alpha=1 - level
    )
    assert ours.metadata["zero_cell_correction"] is False
    _assert_parity(ours.lower_bound, float(lo), 1e-9)
    _assert_parity(ours.upper_bound, float(hi), 1e-9)


def test_katz_adds_half_only_when_a_cell_is_zero_and_says_so():
    zero = S.katz_ratio_ci(0, 40, 20, 40)
    assert zero.metadata["zero_cell_correction"] is True
    assert "0.5" in zero.metadata["zero_cell_correction_note"]
    assert zero.point_estimate == 0.0
    # The corrected interval, by hand: 0.5/41 over 20.5/41.
    a, m1, b, m2 = 0.5, 41.0, 20.5, 41.0
    se = math.sqrt(1 / a - 1 / m1 + 1 / b - 1 / m2)
    z = 1.959963984540054
    centre = math.log((a / m1) / (b / m2))
    assert abs(zero.lower_bound - math.exp(centre - z * se)) < 1e-12
    assert abs(zero.upper_bound - math.exp(centre + z * se)) < 1e-12
    # Saturated groups are zero cells too (no non-events).
    assert S.katz_ratio_ci(40, 40, 39, 40).metadata["zero_cell_correction"] is True
    # Both rates zero: no ratio, no interval.
    both = S.katz_ratio_ci(0, 40, 0, 40)
    assert math.isnan(both.point_estimate) and math.isnan(both.upper_bound)


# --- Routing in compute_metric_with_ci --------------------------------------


def _two_groups(xa, na, xb, nb):
    a = np.array(["a"] * na + ["b"] * nb)
    yp = np.r_[np.ones(xa), np.zeros(na - xa), np.ones(xb), np.zeros(nb - xb)].astype(int)
    yt = np.ones(na + nb, dtype=int)
    return yt, yp, a


@pytest.mark.parametrize("xa,na,xb,nb", [(425, 500, 312, 380), (3, 12, 9, 14), (0, 22, 114, 1601)])
def test_auto_gives_the_folded_newcombe_interval_for_two_groups(xa, na, xb, nb):
    yt, yp, a = _two_groups(xa, na, xb, nb)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = demographic_parity_difference_with_ci(yt, yp, a, min_group_size=1)
        point = demographic_parity_difference(yt, yp, a, min_group_size=1)
    assert r.method == "newcombe_hybrid_score"
    assert r.metadata["interval_method"] == "newcombe_hybrid_score"
    assert r.point_estimate == point
    hi_x, hi_n, lo_x, lo_n = (xa, na, xb, nb) if xa / na >= xb / nb else (xb, nb, xa, na)
    signed = S.newcombe_difference_ci(hi_x, hi_n, lo_x, lo_n)
    expected_lo = 0.0 if signed.lower_bound <= 0 <= signed.upper_bound else signed.lower_bound
    assert abs(r.lower_bound - expected_lo) < 1e-12
    assert abs(r.upper_bound - signed.upper_bound) < 1e-12
    # The agreed sign convention: group minus reference, the reference the higher rate.
    s_lo, s_hi = r.metadata["signed_interval"]
    assert s_hi <= 0.0 + 1e-12 or s_lo < 0.0
    assert abs(s_lo + signed.upper_bound) < 1e-12


def test_auto_on_identical_rates_keeps_zero_inside_the_interval():
    yt, yp, a = _two_groups(40, 100, 40, 100)
    r = demographic_parity_difference_with_ci(yt, yp, a)
    assert r.lower_bound == 0.0 and r.upper_bound > 0.0
    assert r.is_significant is False


def test_more_than_two_groups_uses_bonferroni_pairs():
    rng = np.random.default_rng(3)
    a = np.repeat(["a", "b", "c", "d"], [200, 150, 120, 90])
    yp = rng.binomial(1, 0.4, a.size)
    yt = rng.binomial(1, 0.5, a.size)
    r = demographic_parity_difference_with_ci(yt, yp, a)
    assert r.method == "newcombe_hybrid_score_pairwise_bonferroni"
    assert r.metadata["n_pairs"] == 6
    assert abs(r.metadata["per_pair_confidence_level"] - (1 - 0.05 / 6)) < 1e-12
    assert r.lower_bound <= r.point_estimate <= r.upper_bound


def test_ratio_routes_to_katz_and_keeps_its_null():
    yt, yp, a = _two_groups(30, 100, 50, 100)
    r = disparate_impact_ratio_with_ci(yt, yp, a)
    assert r.method == "katz_log"
    assert r.null_value == 1.0
    katz = S.katz_ratio_ci(30, 100, 50, 100)
    assert abs(r.lower_bound - katz.lower_bound) < 1e-12
    assert abs(r.upper_bound - katz.upper_bound) < 1e-12


def test_explicit_bootstrap_is_still_a_bootstrap():
    yt, yp, a = _two_groups(40, 100, 30, 100)
    r = demographic_parity_difference_with_ci(
        yt, yp, a, method="bootstrap", n_bootstrap=200, random_state=0
    )
    assert r.method.startswith("stratified_bootstrap")
    assert r.metadata["interval_method"] == r.method


def test_a_metric_without_a_closed_form_keeps_the_bootstrap():
    rng = np.random.default_rng(5)
    a = np.repeat(["a", "b"], [150, 150])
    yt = rng.binomial(1, 0.5, 300)
    yp = rng.binomial(1, 0.5, 300)
    r = equalized_odds_difference_with_ci(yt, yp, a, n_bootstrap=200, random_state=0)
    assert r.method.startswith("stratified_bootstrap")


# --- method='bayesian' -------------------------------------------------------


def test_bayesian_is_a_jeffreys_posterior_with_a_recorded_seed():
    yt, yp, a = _two_groups(12, 20, 5, 18)
    r = demographic_parity_difference_with_ci(yt, yp, a, method="bayesian", min_group_size=1)
    assert r.method == "jeffreys_beta_monte_carlo"
    assert r.interval_type is S.IntervalType.CREDIBLE
    assert r.metadata["prior"].startswith("Beta(0.5, 0.5)")
    assert r.metadata["random_seed"] == S.JEFFREYS_DEFAULT_SEED
    again = demographic_parity_difference_with_ci(yt, yp, a, method="bayesian", min_group_size=1)
    assert (again.lower_bound, again.upper_bound) == (r.lower_bound, r.upper_bound)
    other = demographic_parity_difference_with_ci(
        yt, yp, a, method="bayesian", min_group_size=1, random_state=7
    )
    assert other.metadata["random_seed"] == 7


def test_bayesian_interval_agrees_with_the_exact_posterior_quantiles():
    # Two groups: the signed pairwise interval is the equal-tailed interval of the
    # difference of two Beta posteriors; compare against a large independent draw.
    yt, yp, a = _two_groups(30, 60, 18, 60)
    r = equal_opportunity_difference_with_ci(yt, yp, a, method="bayesian", n_bootstrap=40000)
    rng = np.random.default_rng(12345)
    d = rng.beta(30.5, 30.5, 400000) - rng.beta(18.5, 42.5, 400000)
    lo, hi = np.quantile(d, [0.025, 0.975])
    assert abs(r.upper_bound - hi) < 0.005
    assert abs(r.lower_bound - lo) < 0.005
    assert not abs(r.upper_bound - (hi + 0.02)) < 0.005


def test_bayesian_on_identical_counts_does_not_exclude_parity():
    yt, yp, a = _two_groups(10, 25, 10, 25)
    r = demographic_parity_difference_with_ci(yt, yp, a, method="bayesian", min_group_size=1)
    assert r.lower_bound == 0.0
    assert r.is_significant is False


def test_bayesian_on_a_metric_without_a_posterior_raises_instead_of_bootstrapping():
    rng = np.random.default_rng(1)
    a = np.repeat(["a", "b"], [100, 100])
    yt = rng.binomial(1, 0.5, 200)
    yp = rng.binomial(1, 0.5, 200)
    with pytest.raises(ConfigurationError, match="rate metrics only"):
        equalized_odds_difference_with_ci(yt, yp, a, method="bayesian")
