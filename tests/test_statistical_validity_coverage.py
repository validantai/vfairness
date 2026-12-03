"""Do the library's confidence intervals cover at the level they state? (P4, CB-02)

A PROVEN grade says only that a unit does not report a number it did not
measure. It says nothing about whether a 95% interval contains the true value 95%
of the time. These tests measure that: data are simulated with a KNOWN true value
of the fairness quantity, the interval is computed through the public entry
point, and the share of replicates whose interval contains the truth is the
empirical coverage.

THE TOLERANCE BAND, stated once and used everywhere below. For a nominal level
``L`` the miss rate is ``1 - L``; an interval whose real miss rate is DOUBLE that
(a "95%" interval that is really a 90% one) is the defect these tests exist to
catch. With ``R`` replicates the measured coverage has binomial standard error
``sqrt(c (1 - c) / R)``.

* The FULL tests (marker ``slow``) require coverage above ``(2L - 1) + 3 SE``,
  with SE taken at ``c = 2L - 1``: they reject, at three standard errors, the
  hypothesis that the interval is no better than one with twice the stated miss
  rate. ``R`` is chosen so that a real ``L`` interval clears that floor with room
  to spare (``R = 2000`` puts the floor at 0.920 for a 95% interval, five
  standard errors below 0.95).
* The FAST tests in the normal suite use fewer replicates and require coverage
  above ``L - 3 SE`` with SE taken at ``c = L``: consistent with the stated level.
  At that ``R`` they cannot tell 95% from 90% (that is the full tests' job); they
  catch a collapse such as the 0% coverage of a percentile interval on a folded
  spread.

Over-coverage is reported, not failed: the pairwise Bonferroni intervals over
many groups are conservative by construction.

A BAYESIAN CREDIBLE INTERVAL is held to CALIBRATION UNDER ITS STATED PRIOR, not to
frequentist coverage at a fixed parameter: the true value is drawn from the
prior the function states, the data from that value, and a 95% credible
interval must then contain the drawn value 95% of the time. Where the stated
prior is improper (the 1/sigma^2 variance prior of ``bayesian_mean_ci``) the
variance is held fixed and only the proper part of the prior is drawn from.

Every seed is fixed, so a run is reproducible. Where a regime falls short and no
clear fix exists the test is ``xfail(strict=True)`` with the measured value in
its reason: it documents the limitation and turns red the day the limitation is
removed, so the record cannot go stale.
"""

from __future__ import annotations

import math
import warnings
from typing import Callable, Optional, Tuple

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics._statistics import (
    _rate_disparity_interval,
    bayesian_difference_ci,
    bayesian_mean_ci,
    bayesian_proportion_ci,
    bootstrap_ci,
    katz_ratio_ci,
    newcombe_difference_ci,
    stratified_bootstrap_ci,
    welch_mean_difference_ci,
    wilson_score_interval,
)
from vfairness.evaluation.vfairness_metrics.classification import (
    demographic_parity_difference_with_ci,
    disparate_impact_ratio_with_ci,
    equal_opportunity_difference_with_ci,
    equalized_odds_difference_with_ci,
    get_group_metrics_with_ci,
)
from vfairness.evaluation.vfairness_metrics.regression import (
    mae_parity_difference_with_ci,
    mean_prediction_difference_with_ci,
)
from vfairness.llm.judge_inference import ppi_difference, ppi_mean
from vfairness.post_processing.calibration.metrics import ece_confidence_intervals

Draw = Callable[[np.random.Generator, int], Optional[Tuple[float, float, float]]]


def full_floor(level: float, reps: int) -> float:
    """Rejects 'really a doubled-miss-rate interval' at three standard errors."""
    c0 = 2.0 * level - 1.0
    return c0 + 3.0 * math.sqrt(c0 * (1.0 - c0) / reps)


def fast_floor(level: float, reps: int) -> float:
    """Consistent with the stated level at three standard errors."""
    return level - 3.0 * math.sqrt(level * (1.0 - level) / reps)


def coverage(draw: Draw, reps: int, seed: int) -> Tuple[float, int]:
    """(coverage over the measured replicates, number measured).

    ``draw`` returns ``(lower, upper, truth)``, or None when the unit returned
    could-not-check (NaN bounds, an ``not_estimated`` state). A refusal is not a
    hit and not a miss: it is counted out, and every test that can refuse also
    asserts how often it did, so refusing everything cannot pass.
    """
    rng = np.random.default_rng(seed)
    hits = measured = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(reps):
            out = draw(rng, i)
            if out is None:
                continue
            lower, upper, truth = out
            if not (math.isfinite(lower) and math.isfinite(upper)):
                continue
            measured += 1
            hits += lower <= truth <= upper
    return hits / max(measured, 1), measured


def check(draw: Draw, reps: int, seed: int, level: float, slow: bool, min_measured: float = 0.9):
    cov, measured = coverage(draw, reps, seed)
    assert measured >= min_measured * reps, (measured, reps)
    floor = full_floor(level, measured) if slow else fast_floor(level, measured)
    assert cov > floor, f"coverage {cov:.4f} over {measured} replicates, floor {floor:.4f}"
    return cov


# --------------------------------------------------------------------------
# data generators
# --------------------------------------------------------------------------


def _labels(sizes):
    return np.concatenate([[f"g{i}"] * n for i, n in enumerate(sizes)])


def _selection(rng, sizes, rates):
    y_pred = np.concatenate([rng.binomial(1, p, n) for p, n in zip(rates, sizes)])
    y_true = rng.integers(0, 2, len(y_pred))
    return y_true, y_pred, _labels(sizes)


def _classifier(rng, sizes, tprs, fprs, base):
    y_true, y_pred = [], []
    for n, t, f, b in zip(sizes, tprs, fprs, base):
        yt = rng.binomial(1, b, n)
        y_true.append(yt)
        y_pred.append(np.where(yt == 1, rng.binomial(1, t, n), rng.binomial(1, f, n)))
    return np.concatenate(y_true), np.concatenate(y_pred), _labels(sizes)


# --------------------------------------------------------------------------
# single rate: Wilson
# --------------------------------------------------------------------------


def _wilson_draw(n, p, level=0.95):
    def draw(rng, _i):
        r = wilson_score_interval(rng.binomial(n, p), n, level)
        return r.lower_bound, r.upper_bound, p

    return draw


@pytest.mark.parametrize("n,p", [(30, 0.05), (200, 0.3)])
def test_wilson_covers_fast(n, p):
    check(_wilson_draw(n, p), 600, 1, 0.95, slow=False)


@pytest.mark.slow
@pytest.mark.parametrize(
    "n,p,level",
    [(30, 0.5, 0.95), (30, 0.05, 0.95), (30, 0.95, 0.95), (200, 0.02, 0.95), (1000, 0.3, 0.95)]
    + [(50, 0.1, 0.90), (100, 0.5, 0.99)],
)
def test_wilson_covers_full(n, p, level):
    # Measured by this test: 0.959, 0.937, 0.937, 0.932, 0.949 at 95%, 0.908 at 90%,
    # 0.987 at 99%. The dips
    # near 0 and 1 are the Wilson interval's own oscillation (Brown, Cai and
    # DasGupta 2001), well above a 90% interval.
    check(_wilson_draw(n, p, level), 4000, 1, level, slow=True)


# --------------------------------------------------------------------------
# difference and ratio of two rates: Newcombe, Katz
# --------------------------------------------------------------------------

TWO_RATE_REGIMES = [
    (200, 0.3, 200, 0.3),  # balanced, at the null
    (1000, 0.3, 50, 0.3),  # unequal groups
    (30, 0.3, 30, 0.4),  # both at the library's minimum group size
    (30, 0.03, 30, 0.03),  # rates near 0, small groups
    (200, 0.02, 200, 0.05),  # rates near 0
    (30, 0.97, 30, 0.99),  # rates near 1
    (50, 0.5, 1000, 0.1),
]


def _newcombe_draw(n1, p1, n2, p2):
    def draw(rng, _i):
        r = newcombe_difference_ci(rng.binomial(n1, p1), n1, rng.binomial(n2, p2), n2)
        return r.lower_bound, r.upper_bound, p1 - p2

    return draw


def _katz_draw(n1, p1, n2, p2):
    def draw(rng, _i):
        r = katz_ratio_ci(rng.binomial(n1, p1), n1, rng.binomial(n2, p2), n2)
        return r.lower_bound, r.upper_bound, p1 / p2

    return draw


@pytest.mark.parametrize("regime", [TWO_RATE_REGIMES[2], TWO_RATE_REGIMES[4]])
def test_newcombe_covers_fast(regime):
    check(_newcombe_draw(*regime), 600, 2, 0.95, slow=False)


@pytest.mark.slow
@pytest.mark.parametrize("regime", TWO_RATE_REGIMES)
def test_newcombe_covers_full(regime):
    # Measured by this test: 0.947, 0.950, 0.951, 0.997, 0.955, 0.9995, 0.955.
    check(_newcombe_draw(*regime), 2000, 2, 0.95, slow=True)


@pytest.mark.slow
@pytest.mark.parametrize(
    "regime",
    [(200, 0.3, 200, 0.3), (1000, 0.3, 50, 0.3), (30, 0.3, 30, 0.4), (200, 0.05, 200, 0.1)]
    + [(30, 0.9, 30, 0.95), (30, 0.1, 30, 0.2)],
)
def test_katz_covers_full(regime):
    # Measured by this test: 0.956, 0.941, 0.957, 0.955, 0.962, 0.976.
    check(_katz_draw(*regime), 2000, 3, 0.95, slow=True)


# --------------------------------------------------------------------------
# the rate-disparity metrics through their public *_with_ci entry points
# --------------------------------------------------------------------------

INTERSECTIONAL = [400, 300, 200, 60, 35, 30]  # sparse cells down to the 30-row floor


def _dpd_draw(sizes, rates, method="auto"):
    truth = max(rates) - min(rates)

    def draw(rng, i):
        yt, yp, a = _selection(rng, sizes, rates)
        r = demographic_parity_difference_with_ci(
            yt, yp, a, method=method, n_bootstrap=2000, random_state=i
        )
        return r.lower_bound, r.upper_bound, truth

    return draw


def _dir_draw(sizes, rates):
    truth = min(rates) / max(rates)

    def draw(rng, _i):
        yt, yp, a = _selection(rng, sizes, rates)
        r = disparate_impact_ratio_with_ci(yt, yp, a)
        return r.lower_bound, r.upper_bound, truth

    return draw


def _eopp_draw(sizes, tprs, base):
    truth = max(tprs) - min(tprs)

    def draw(rng, _i):
        yt, yp, a = _classifier(rng, sizes, tprs, [0.2] * len(sizes), base)
        r = equal_opportunity_difference_with_ci(yt, yp, a)
        return r.lower_bound, r.upper_bound, truth

    return draw


@pytest.mark.parametrize(
    "sizes,rates", [([30, 30], [0.3, 0.4]), (INTERSECTIONAL, [0.1, 0.1, 0.12, 0.05, 0.2, 0.1])]
)
def test_demographic_parity_difference_with_ci_covers_fast(sizes, rates):
    check(_dpd_draw(sizes, rates), 300, 4, 0.95, slow=False)


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,rates",
    [
        ([200, 200], [0.3, 0.3]),
        ([200, 200], [0.3, 0.4]),
        ([1000, 50], [0.3, 0.3]),
        ([30, 30], [0.3, 0.4]),
        ([30, 30], [0.05, 0.05]),
        ([200, 200], [0.02, 0.05]),
        ([30, 30], [0.97, 0.99]),
        (INTERSECTIONAL, [0.1] * 6),
        (INTERSECTIONAL, [0.1, 0.1, 0.12, 0.05, 0.2, 0.1]),
    ],
)
def test_demographic_parity_difference_with_ci_covers_full(sizes, rates):
    # Measured by this test: 0.939, 0.961, 0.951, 0.975, 0.990, 0.975, 1.000,
    # 0.971, 0.9995 (the last two are the conservative pairwise Bonferroni
    # aggregate).
    check(_dpd_draw(sizes, rates), 2000, 4, 0.95, slow=True)


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,rates",
    [
        ([200, 200], [0.3, 0.3]),
        ([1000, 50], [0.3, 0.3]),
        ([30, 30], [0.3, 0.4]),
        ([200, 200], [0.05, 0.1]),
        ([30, 30], [0.9, 0.97]),
        (INTERSECTIONAL, [0.1] * 6),
    ],
)
def test_disparate_impact_ratio_with_ci_covers_full(sizes, rates):
    # Measured by this test: 0.954, 0.950, 0.987, 0.983, 0.978, 0.969.
    check(_dir_draw(sizes, rates), 2000, 5, 0.95, slow=True)


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,tprs,base",
    [
        ([200, 200], [0.7, 0.7], [0.5, 0.5]),
        ([400, 60], [0.7, 0.7], [0.5, 0.5]),
        ([200, 200], [0.7, 0.7], [0.5, 0.1]),  # unequal base rates: 20 positives
        ([60, 60], [0.9, 0.97], [0.5, 0.5]),  # TPRs near 1, about 30 positives
    ],
)
def test_equal_opportunity_difference_with_ci_covers_full(sizes, tprs, base):
    # Measured by this test: 0.948, 0.948, 0.952, 0.993.
    check(_eopp_draw(sizes, tprs, base), 2000, 6, 0.95, slow=True)


def _jeffreys_calibration_draw(sizes):
    """Calibration of method='bayesian' under its stated Jeffreys prior: every
    group's rate is drawn from Beta(0.5, 0.5), then the data from those rates."""

    def draw(rng, i):
        rates = rng.beta(0.5, 0.5, len(sizes))
        yt, yp, a = _selection(rng, sizes, rates)
        r = demographic_parity_difference_with_ci(
            yt, yp, a, method="bayesian", n_bootstrap=4000, random_state=i
        )
        return r.lower_bound, r.upper_bound, float(rates.max() - rates.min())

    return draw


def test_jeffreys_credible_interval_is_calibrated_fast():
    check(_jeffreys_calibration_draw([40, 40]), 300, 7, 0.95, slow=False)


@pytest.mark.slow
@pytest.mark.parametrize("sizes", [[40, 40], [200, 30], [100, 60, 30]])
def test_jeffreys_credible_interval_is_calibrated_full(sizes):
    # Two groups: the equal-tailed posterior interval of the gap, calibrated by
    # construction up to the Monte Carlo error of 4,000 posterior draws. Three
    # groups: the pairwise Bonferroni aggregate, conservative.
    check(_jeffreys_calibration_draw(sizes), 1500, 7, 0.95, slow=True)


# --------------------------------------------------------------------------
# the CI/CD gate's folds of those intervals
# --------------------------------------------------------------------------


def _gate_draw(sizes, rates, which):
    """WITHIN reads the upper bound of a 90% two-sided, per-pair interval, a
    one-sided 95% upper bound; BEYOND reads the lower bound of a 95% interval at
    the Bonferroni level over every pair, a one-sided bound of at least 97.5% when
    the true gap is away from 0 (at a gap of exactly 0 the fold of a two-sided
    interval misses on both sides, so it is a 95% bound there, and BEYOND never
    asserts a gap of 0)."""
    truth = max(rates) - min(rates)
    k = len(sizes) * (len(sizes) - 1) // 2

    def draw(rng, _i):
        counts = {
            f"g{i}": (int(rng.binomial(n, p)), n) for i, (n, p) in enumerate(zip(sizes, rates))
        }
        # The other side is set to the end of the gap's range [0, 1], so only
        # the bound the verdict reads can miss.
        if which == "within":
            r = _rate_disparity_interval(counts, "difference", 0.90, simultaneous=False)
            return 0.0, r.upper_bound, truth
        r = _rate_disparity_interval(counts, "difference", 0.95, simultaneous=True, family_size=k)
        return r.lower_bound, 1.0, truth

    return draw


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,rates",
    [
        ([200, 200], [0.3, 0.45]),
        ([1000, 60], [0.2, 0.35]),
        (INTERSECTIONAL, [0.1, 0.1, 0.12, 0.05, 0.2, 0.1]),
    ],
)
@pytest.mark.parametrize("which,level", [("within", 0.95), ("beyond", 0.975)])
def test_gate_folds_hold_their_one_sided_level_full(sizes, rates, which, level):
    check(_gate_draw(sizes, rates, which), 2000, 8, level, slow=True)


# --------------------------------------------------------------------------
# per-group rates and the Bayesian proportion helpers
# --------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    "n,p,method",
    [(30, 0.5, "wilson"), (30, 0.05, "wilson"), (20, 0.1, "wilson"), (200, 0.3, "auto")],
)
def test_get_group_metrics_with_ci_wilson_covers_full(n, p, method):
    # 'auto' at n >= 30 is the Wilson interval. Measured by this test: 0.958,
    # 0.936, 0.952, 0.943.
    def draw(rng, _i):
        yt, yp, a = _selection(rng, [n, n], [p, p])
        r = get_group_metrics_with_ci(yt, yp, a, method=method, min_group_size=5)
        s = r["g0"]["positive_rate"]
        return s.lower_bound, s.upper_bound, p

    check(draw, 2000, 9, 0.95, slow=True)


@pytest.mark.slow
@pytest.mark.parametrize("n,method", [(20, "bayesian"), (30, "bayesian"), (20, "auto")])
def test_get_group_metrics_with_ci_credible_interval_is_calibrated_full(n, method):
    # The credible interval (method='bayesian', and 'auto' below 30 rows) uses
    # the uniform Beta(1, 1) prior, so the rate is drawn from it.
    def draw(rng, _i):
        p = float(rng.beta(1.0, 1.0))
        yt, yp, a = _selection(rng, [n, n], [p, p])
        r = get_group_metrics_with_ci(yt, yp, a, method=method, min_group_size=5)
        s = r["g0"]["positive_rate"]
        return s.lower_bound, s.upper_bound, p

    check(draw, 2000, 9, 0.95, slow=True)


def _beta_calibration_draw(n, a0, b0):
    def draw(rng, _i):
        p = rng.beta(a0, b0)
        r = bayesian_proportion_ci(rng.binomial(n, p), n, 0.95, a0, b0)
        return r.lower_bound, r.upper_bound, p

    return draw


def test_bayesian_proportion_ci_is_calibrated_fast():
    check(_beta_calibration_draw(10, 1.0, 1.0), 600, 10, 0.95, slow=False)


@pytest.mark.slow
@pytest.mark.parametrize("n,a0,b0", [(10, 1, 1), (30, 1, 1), (30, 0.5, 0.5), (5, 2, 5)])
def test_bayesian_proportion_ci_is_calibrated_full(n, a0, b0):
    # Exact conjugate posterior quantiles: calibrated by construction. Measured
    # by this test: 0.942, 0.948, 0.943, 0.950.
    check(_beta_calibration_draw(n, a0, b0), 3000, 10, 0.95, slow=True)


@pytest.mark.slow
@pytest.mark.parametrize("n1,n2", [(30, 30), (10, 50)])
def test_bayesian_difference_ci_is_calibrated_full(n1, n2):
    def draw(rng, i):
        p1, p2 = rng.beta(1, 1), rng.beta(1, 1)
        r = bayesian_difference_ci(
            rng.binomial(n1, p1), n1, rng.binomial(n2, p2), n2, n_samples=4000, random_state=i
        )
        return r.lower_bound, r.upper_bound, p1 - p2

    check(draw, 2000, 12, 0.95, slow=True)


# --------------------------------------------------------------------------
# bayesian_mean_ci: FIXED (normal posterior with a plug-in variance -> Student-t)
# --------------------------------------------------------------------------


def _mean_calibration_draw(n, sigma, prior_std=10.0):
    """Calibration under the stated prior: the mean is drawn from
    N(0, prior_std^2); the variance prior 1/sigma^2 is improper and cannot be
    drawn from, so sigma is held fixed."""

    def draw(rng, i):
        mu = rng.normal(0.0, prior_std)
        x = rng.normal(mu, sigma, n)
        r = bayesian_mean_ci(x, prior_mean=0.0, prior_std=prior_std, n_samples=4000, random_state=i)
        return r.lower_bound, r.upper_bound, mu

    return draw


def test_bayesian_mean_ci_small_sample_is_calibrated():
    """THE PIN. Before the fix the posterior was normal with the sample variance
    plugged in as known: 0.876 at n = 5 and 0.912 at n = 10 (2,000 replicates),
    a nominal 95% interval behaving like an 88% one. The Student-t posterior with
    n - 1 degrees of freedom is exact for a vague prior. 1,500 replicates put the
    full floor at 0.923, which the old 0.876 cannot reach."""
    check(_mean_calibration_draw(5, 1.0), 1500, 23, 0.95, slow=True)


def test_control_bayesian_mean_ci_large_sample_is_unchanged():
    """Healthy control: at n = 400 the t and normal quantiles agree to 0.3%, so a
    real mean keeps the interval it had (centre and scale are untouched)."""
    data = np.random.default_rng(1).normal(5.0, 2.0, 400)
    r = bayesian_mean_ci(data, random_state=1)
    se = np.std(data, ddof=1) / math.sqrt(400)
    assert r.point_estimate == pytest.approx(np.mean(data), abs=1e-3)
    assert (r.upper_bound - r.lower_bound) / 2 == pytest.approx(1.966 * se, rel=0.03)
    assert "Student-t(df=399" in r.metadata["posterior"]


@pytest.mark.slow
@pytest.mark.parametrize(
    "n,sigma,prior_std", [(10, 1.0, 10.0), (30, 1.0, 10.0), (30, 5.0, 10.0), (5, 1.0, 0.5)]
)
def test_bayesian_mean_ci_is_calibrated_full(n, sigma, prior_std):
    # The last regime has an informative prior (prior_std 0.5 against a
    # standard error of 0.45), where the t posterior errs on the wide side.
    check(_mean_calibration_draw(n, sigma, prior_std), 2000, 23, 0.95, slow=True)


# --------------------------------------------------------------------------
# generic bootstrap primitives
# --------------------------------------------------------------------------


def _boot_mean_draw(dist, n, method, truth):
    def draw(rng, i):
        if dist == "normal":
            x = rng.normal(0.0, 1.0, n)
        elif dist == "exp":
            x = rng.exponential(1.0, n)
        else:
            x = rng.binomial(1, float(dist), n).astype(float)
        r = bootstrap_ci(x, np.mean, n_bootstrap=999, method=method, random_state=i)
        return r.lower_bound, r.upper_bound, truth

    return draw


def test_bootstrap_ci_rare_events_no_longer_report_a_zero_width_interval():
    """THE PIN for the zero-spread refusal. 0/1 data at a rate of 0.05, n = 30:
    about one sample in five is all zeros, every resample of it is 0, and the
    interval was the point [0.0, 0.0], which cannot contain 0.05. Coverage 0.806
    over 1,000 replicates, every miss one of those samples. Now they are
    could-not-check, and the intervals that ARE reported cover."""
    reps = 400
    cov, measured = coverage(_boot_mean_draw("0.05", 30, "percentile", 0.05), reps, 20)
    # The refusals are the all-zero samples, 0.95^30 = 21% of them; nothing else.
    assert 0.70 * reps < measured < 0.88 * reps, measured
    assert cov > fast_floor(0.95, measured), cov


def test_control_bootstrap_ci_still_measures_a_varying_sample():
    x = np.random.default_rng(4).normal(2.0, 1.0, 60)
    r = bootstrap_ci(x, np.mean, n_bootstrap=999, random_state=0)
    assert r.lower_bound < np.mean(x) < r.upper_bound
    assert r.upper_bound - r.lower_bound == pytest.approx(
        2 * 1.96 * np.std(x) / math.sqrt(60), rel=0.15
    )


def test_bootstrap_ci_constant_sample_is_could_not_check():
    with pytest.warns(UserWarning, match="identical value"):
        r = bootstrap_ci(np.zeros(30), np.mean, n_bootstrap=200, random_state=0)
    assert r.point_estimate == 0.0
    assert math.isnan(r.lower_bound) and math.isnan(r.upper_bound)
    assert r.metadata["interval_not_estimated"] is True


def test_metric_bootstrap_with_no_variation_is_could_not_check():
    """compute_metric_with_ci runs its own resampler for metrics with no closed
    form. A model that predicts 0 for all 120 rows has an equalized-odds gap of 0
    in every resample, and the interval was the point [0.0, 0.0]: certainty from
    a sample in which nothing varied."""
    rng = np.random.default_rng(5)
    y_true = rng.integers(0, 2, 120)
    with pytest.warns(UserWarning, match="identical value"):
        r = equalized_odds_difference_with_ci(
            y_true, np.zeros(120, dtype=int), _labels([60, 60]), n_bootstrap=200, random_state=0
        )
    assert r.point_estimate == pytest.approx(0.0)
    assert math.isnan(r.lower_bound) and math.isnan(r.upper_bound)
    assert r.metadata["interval_not_estimated"] is True
    # Control: predictions that vary get a real interval from the same path.
    y_pred = rng.integers(0, 2, 120)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ok = equalized_odds_difference_with_ci(
            y_true, y_pred, _labels([60, 60]), n_bootstrap=200, random_state=0
        )
    assert math.isfinite(ok.lower_bound) and ok.upper_bound > ok.lower_bound


def test_stratified_bootstrap_ci_constant_strata_are_could_not_check():
    data = np.zeros(60)
    groups = np.array([0] * 30 + [1] * 30)
    with pytest.warns(UserWarning, match="identical value"):
        r = stratified_bootstrap_ci(
            data, groups, lambda d, g: float(d[g == 0].mean() - d[g == 1].mean()), n_bootstrap=200
        )
    assert math.isnan(r.lower_bound) and r.metadata["interval_not_estimated"] is True


@pytest.mark.slow
@pytest.mark.parametrize(
    "dist,n,method,truth",
    [
        ("normal", 30, "percentile", 0.0),
        ("normal", 30, "bca", 0.0),
        ("exp", 100, "percentile", 1.0),
        ("exp", 100, "bca", 1.0),
        ("0.05", 100, "percentile", 0.05),
        ("0.3", 30, "percentile", 0.3),
    ],
)
def test_bootstrap_ci_covers_full(dist, n, method, truth):
    # Measured by this test: 0.938, 0.936, 0.939, 0.936, 0.959, 0.963.
    check(_boot_mean_draw(dist, n, method, truth), 1000, 20, 0.95, slow=True)


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason=(
        "DOCUMENTED LIMITATION: the bootstrap of a mean of 30 exponential draws "
        "under-covers whatever the cheap construction, and the basic interval of a "
        "rate of 0.05 at n = 100 under-covers. Re-examined 2026-11-30 (round 2) on "
        "these very draws (1,000 samples, 999 resamples). Exponential, n = 30: basic "
        "0.893, percentile 0.914, BCa with jackknife acceleration 0.917, Hesterberg's "
        "(2015) expanded percentile and expanded BCa 0.930 (Monte Carlo 95% 0.913 to "
        "0.944, under 0.95), studentized 0.942, double bootstrap (Hall & Martin 1988, "
        "100 inner resamples) 0.952. Rate 0.05, n = 100: basic 0.892, percentile "
        "0.959, BCa 0.958, expanded BCa 0.960, double bootstrap 0.982, studentized "
        "infinite in 232 of 995 samples. So BCa does not reach the level on the "
        "exponential case and making it the default would not close this pin; the "
        "two constructions that do cost n (studentized: a standard error per resample, "
        "inconsistent for a median) or 100 (double bootstrap) times the statistic "
        "evaluations of a black-box callable, and the studentized one fails on 0/1 "
        "data. method='basic' is the textbook reflection, which no unit of the "
        "package requests of bootstrap_ci; computing something else under that name "
        "would make it lie. The "
        "bootstrap_ci docstring states all of it."
    ),
)
# DISCLOSED, not fixed (B2c, 2026-11-30): bootstrap_ci warns in both regimes and writes
# the figures above into its result. scripts/release_gate.py checks the link.
@pytest.mark.disclosed_limitation(
    "bootstrap_ci.small_skewed_sample",
    "bootstrap_ci.basic_rare_binary",
    warning_test="test_coverage_limitation_warnings.py::test_bootstrap_ci_warns_in_the_pinned_regimes",
    control_test="test_coverage_limitation_warnings.py::test_bootstrap_ci_is_silent_on_the_healthy_controls",
)
@pytest.mark.parametrize("dist,n,method", [("exp", 30, "basic"), ("0.05", 100, "basic")])
def test_bootstrap_ci_small_skewed_samples_fall_short(dist, n, method):
    truth = 1.0 if dist == "exp" else 0.05
    check(_boot_mean_draw(dist, n, method, truth), 1000, 20, 0.95, slow=True)


def test_bootstrap_ci_bca_jackknife_deletes_rows_of_2d_data():
    """bootstrap_ci resamples ROWS (``data[idx]``), so BCa's jackknife must delete
    rows. ``np.delete`` without an axis flattened 2-D data and deleted one cell:
    a statistic that reads columns raised IndexError, and one that tolerates 1-D
    input got the acceleration of a flattened array. Recomputed independently:
    (x, y) rows with mean(x) - mean(y) are the same resamples and the same
    jackknife as the 1-D differences x - y, so the two BCa intervals are equal."""
    rng = np.random.default_rng(22)
    x, y = rng.exponential(1.0, 40), rng.exponential(1.0, 40)
    one_d = bootstrap_ci(x - y, np.mean, n_bootstrap=999, method="bca", random_state=3)
    two_d = bootstrap_ci(
        np.column_stack([x, y]),
        lambda d: float(d[:, 0].mean() - d[:, 1].mean()),
        n_bootstrap=999,
        method="bca",
        random_state=3,
    )
    assert two_d.lower_bound == pytest.approx(one_d.lower_bound, rel=1e-9)
    assert two_d.upper_bound == pytest.approx(one_d.upper_bound, rel=1e-9)
    # Control: BCa still differs from the percentile interval on skewed data.
    perc = bootstrap_ci(x - y, np.mean, n_bootstrap=999, random_state=3)
    assert perc.lower_bound != pytest.approx(one_d.lower_bound, rel=1e-6)


def _strat_draw(n0, n1, s0, s1, dist, method):
    def stat(d, g):
        return float(np.mean(d[g == 0]) - np.mean(d[g == 1]))

    def draw(rng, i):
        if dist == "normal":
            d = np.concatenate([rng.normal(0, s0, n0), rng.normal(0, s1, n1)])
        elif dist == "exp":
            d = np.concatenate([rng.exponential(1, n0), rng.exponential(1, n1)])
        else:
            d = rng.binomial(1, 0.1, n0 + n1).astype(float)
        g = np.array([0] * n0 + [1] * n1)
        r = stratified_bootstrap_ci(d, g, stat, n_bootstrap=499, method=method, random_state=i)
        return r.lower_bound, r.upper_bound, 0.0

    return draw


def test_stratified_bootstrap_ci_covers_fast():
    check(_strat_draw(30, 30, 1, 1, "normal", "percentile"), 200, 21, 0.95, slow=False)


@pytest.mark.slow
@pytest.mark.parametrize(
    "n0,n1,s0,s1,dist,method",
    [
        (30, 30, 1, 1, "normal", "percentile"),
        (30, 30, 1, 1, "normal", "basic"),
        (200, 40, 1, 3, "normal", "percentile"),
        (30, 30, 1, 1, "exp", "percentile"),
        (30, 30, 1, 1, "exp", "basic"),
    ],
)
def test_stratified_bootstrap_ci_covers_full(n0, n1, s0, s1, dist, method):
    # Measured by this test: 0.939, 0.936, 0.931, 0.953, 0.959.
    check(_strat_draw(n0, n1, s0, s1, dist, method), 2000, 21, 0.95, slow=True)


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason=(
        "DOCUMENTED LIMITATION: a rare 0/1 outcome (rate 0.1) in a 30-row stratum "
        "contributes almost no resampling variance, and in 4% of samples that "
        "stratum holds no event at all. Re-examined 2026-11-30 (round 2) on these "
        "800 samples: percentile 0.919, basic 0.901, a stratified BCa 0.918, the "
        "studentized (Welch standard error per resample) 0.920, the expanded "
        "percentile 0.926, and resampling each stratum with one success and one "
        "failure added 0.925, all under the 0.932 floor. The score intervals that "
        "KNOW the statistic is a rate gap reach it on the same samples: Newcombe's "
        "(MOVER with Wilson limits, Zou & Donner 2008) 0.966, Agresti-Caffo 0.968. "
        "stratified_bootstrap_ci receives an arbitrary callable and cannot know "
        "that; the library's own rate gaps already route to Newcombe through "
        "compute_metric_with_ci, and the docstring sends a caller's rate gap there. "
        "A refusal keyed to the event count would select the samples whose small "
        "group over-reads its rate (round 1)."
    ),
)
# DISCLOSED, not fixed (B2c, 2026-11-30): a warning, not a refusal, keyed to the event
# count, with the figures above in the result. scripts/release_gate.py checks the link.
@pytest.mark.disclosed_limitation(
    "stratified_bootstrap_ci.rare_outcome_small_stratum",
    warning_test="test_coverage_limitation_warnings.py::test_stratified_bootstrap_ci_warns_on_a_rare_outcome_in_a_small_stratum",
    control_test="test_coverage_limitation_warnings.py::test_stratified_bootstrap_ci_is_silent_on_the_healthy_controls",
)
@pytest.mark.parametrize("method", ["percentile", "basic"])
def test_stratified_bootstrap_ci_rare_events_in_a_small_stratum_fall_short(method):
    check(_strat_draw(100, 30, 1, 1, "bern", method), 800, 21, 0.95, slow=True)


@pytest.mark.slow
@pytest.mark.parametrize(
    "n0,n1,s0,s1,dist", [(30, 30, 1, 1, "normal"), (200, 30, 1, 3, "normal"), (30, 30, 1, 1, "exp")]
)
def test_welch_mean_difference_ci_covers_full(n0, n1, s0, s1, dist):
    # Measured by this test: 0.949, 0.954, 0.953 (and 0.9395 for exponential
    # groups of 30 and 200, skewness again, above the floor).
    def draw(rng, _i):
        if dist == "normal":
            a, b = rng.normal(0, s0, n0), rng.normal(0, s1, n1)
        else:
            a, b = rng.exponential(1, n0), rng.exponential(1, n1)
        _, lo, hi = welch_mean_difference_ci(a, b)
        return lo, hi, 0.0

    check(draw, 4000, 22, 0.95, slow=True)


# --------------------------------------------------------------------------
# bootstrap metrics: equalized odds (fold-debiased) and the regression spreads
# --------------------------------------------------------------------------


def _eod_draw(sizes, tprs, fprs, base):
    truth = max(max(tprs) - min(tprs), max(fprs) - min(fprs))

    def draw(rng, i):
        yt, yp, a = _classifier(rng, sizes, tprs, fprs, base)
        r = equalized_odds_difference_with_ci(yt, yp, a, n_bootstrap=400, random_state=i)
        return r.lower_bound, r.upper_bound, truth

    return draw


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,tprs,fprs,base",
    [
        ([200, 200], [0.7, 0.7], [0.2, 0.2], [0.5, 0.5]),
        ([400, 60], [0.7, 0.7], [0.2, 0.2], [0.5, 0.5]),
        ([500, 500], [0.7, 0.7], [0.2, 0.2], [0.5, 0.05]),
    ],
)
def test_equalized_odds_difference_with_ci_covers_full(sizes, tprs, fprs, base):
    # Measured by this test: 0.960, 0.977, 0.957. 300 replicates cannot separate 95%
    # from 90% (each costs a bootstrap and a permutation gate), so this uses the
    # fast floor; it catches the 0% collapse the fold-debiasing was built for.
    check(_eod_draw(sizes, tprs, fprs, base), 300, 24, 0.95, slow=False)


@pytest.mark.slow
@pytest.mark.parametrize(
    "fn,sizes,shifts,sds,truth",
    [
        (mae_parity_difference_with_ci, [200, 200], [0.0, 0.0], [1, 1], 0.0),
        (mae_parity_difference_with_ci, [40, 40], [0.0, 0.0], [1, 1], 0.0),
        (
            mae_parity_difference_with_ci,
            [400, 40],
            [0.0, 0.0],
            [1, 2],
            2 * math.sqrt(2 / math.pi) - math.sqrt(2 / math.pi),
        ),
        (mean_prediction_difference_with_ci, [200, 200], [0.0, 0.3], [1, 1], 0.3),
        (mean_prediction_difference_with_ci, [400, 40], [0.0, 0.0], [1, 2], 0.0),
        (mean_prediction_difference_with_ci, [40, 40], [0.0, 0.5], [1, 1], 0.5),
    ],
)
def test_regression_spread_intervals_cover_full(fn, sizes, shifts, sds, truth):
    # Measured by this test: 0.983, 0.980, 0.920, 0.953, 0.930, 0.953. Fast floor,
    # for the cost reason given above.
    def draw(rng, i):
        y_true = rng.normal(5.0, 1.0, sum(sizes))
        noise = np.concatenate([rng.normal(s, sd, n) for s, sd, n in zip(shifts, sds, sizes)])
        y_pred = y_true + noise if fn is mae_parity_difference_with_ci else noise
        r = fn(y_true, y_pred, _labels(sizes), n_bootstrap=400, random_state=i)
        return r.lower_bound, r.upper_bound, truth

    check(draw, 300, 25, 0.95, slow=False)


# --------------------------------------------------------------------------
# ECE: FIXED (L1 projection around the plug-in), disclosed on every row
# --------------------------------------------------------------------------


def ece_l1_interval(y, p, n_boot, random_state, ci=0.95, n_bins=10):
    """The ECE interval of the FIRST group ece_confidence_intervals visits,
    recomputed here: its rows resampled from a fresh generator seeded with
    ``random_state`` (the unit's stream starts with that group), the per-bin gap
    vector on 10 uniform bins, the ``ci`` quantile ``q`` of the L1 error, and the
    bounds ``[max(0, ece - q), min(1, ece + q)]``. Returns (ece, lower, upper).

    G2-07 (2026-12-01): where bins hold rows of one class only, ``q`` is the
    ``1 - alpha/2`` quantile plus, for the rows in all-1 bins and the rows in
    all-0 bins (each set that exists), ``(n_S / n) * (1 - a ** (1 / n_S))`` with
    ``a`` alpha/2 shared between the sets: the exact bound on the outcome error
    the bootstrap cannot see there."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    n = len(y)
    bins = np.digitize(p, np.linspace(0, 1, n_bins + 1)[1:-1])
    gaps = np.array([np.sum(y[bins == b] - p[bins == b]) for b in range(n_bins)]) / n
    rng = np.random.default_rng(random_state)
    roots = []
    for _ in range(n_boot):
        s = rng.choice(np.arange(n), size=n, replace=True)
        g = np.array([np.sum(y[s][bins[s] == b] - p[s][bins[s] == b]) for b in range(n_bins)])
        roots.append(np.sum(np.abs(g / n - gaps)))
    sizes = []
    for cls in (1.0, 0.0):
        rows = sum(
            int(np.sum(bins == b))
            for b in range(n_bins)
            if np.sum(bins == b) and np.all(y[bins == b] == cls)
        )
        if rows:
            sizes.append(rows)
    alpha = 1.0 - ci
    if sizes:
        a = alpha / (2 * len(sizes))
        q = float(np.percentile(roots, 100 * (1 - alpha / 2)))
        q += sum((r / n) * (1 - a ** (1 / r)) for r in sizes)
    else:
        q = float(np.percentile(roots, 100 * ci))
    ece = float(np.sum(np.abs(gaps)))
    return ece, max(0.0, ece - q), min(1.0, ece + q)


def _population_ece(delta: float) -> float:
    grid = (np.arange(200000) + 0.5) / 200000
    gap = np.clip(grid + delta, 0, 1) - grid
    bins = np.minimum((grid * 10).astype(int), 9)
    return float(sum(abs(gap[bins == b].mean()) * np.mean(bins == b) for b in range(10)))


def _ece_draw(n, delta):
    truth = _population_ece(delta)

    def draw(rng, i):
        p = rng.uniform(0, 1, n)
        y = rng.binomial(1, np.clip(p + delta, 0, 1))
        r = ece_confidence_intervals(y, p, np.array(["a"] * n), n_bootstrap=400, random_state=i)[
            "a"
        ]
        if r["ci_lower"] is None:
            return None
        return r["ci_lower"], r["ci_upper"], truth

    return draw


def test_ece_rows_say_what_their_interval_bounds():
    """THE PIN for the disclosure: a reader of the dict alone sees what the
    interval bounds. It was the biased plug-in and said so; since 2026-11-30 it is
    a confidence interval for the population ECE, and says that instead."""
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 400)
    y = rng.binomial(1, p)
    a = np.array(["a"] * 200 + ["b"] * 180 + ["c"] * 20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ece_confidence_intervals(y, p, a, n_bootstrap=100)
    for name in ("a", "b", "c"):
        estimand = res[name]["interval_estimand"]
        assert "confidence interval for the population binned ECE" in estimand
        assert "NOT" not in estimand


def test_ece_interval_is_the_l1_projection_around_the_plug_in():
    """The construction, recomputed here independently of the module: the per-bin
    gaps of one group on 10 uniform bins (floor binning, not digitize), their L1
    norm is the published ECE, and the bounds are the ECE plus and minus one
    common half-width, floored at 0. Both bounds of a group with no
    miscalibration stay finite, and its lower bound reaches 0."""
    rng = np.random.default_rng(31)
    for n, delta in [(500, 0.1), (400, 0.0), (250, -0.08)]:
        p = rng.uniform(0.0, 1.0, n)
        y = rng.binomial(1, np.clip(p + delta, 0, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ece_confidence_intervals(y, p, np.array(["a"] * n), n_bootstrap=200)["a"]
        bins = np.minimum((p * 10).astype(int), 9)
        want = sum(abs(float(np.sum(y[bins == b] - p[bins == b]))) / n for b in range(10))
        assert r["ece"] == pytest.approx(want, abs=1e-12)
        upper_half = r["ci_upper"] - r["ece"]
        assert upper_half > 0
        assert r["ci_lower"] == pytest.approx(max(0.0, r["ece"] - upper_half), abs=1e-12)
        if delta == 0.0:
            assert r["ci_lower"] == 0.0 and math.isfinite(r["ci_upper"])


@pytest.mark.slow
def test_ece_interval_covers_when_bins_are_well_filled():
    # The healthy control: measured by this test 0.948 over 600 at 1,000 rows and a
    # true ECE of 0.095 with the old percentile interval, 1.000 (Monte Carlo 95% interval 0.994 to 1.000) now (the
    # interval is conservative where every gap is clear of zero).
    check(_ece_draw(1000, 0.1), 600, 26, 0.95, slow=True)


@pytest.mark.slow
@pytest.mark.parametrize("n,delta", [(300, 0.1), (1000, 0.05)])
def test_ece_interval_covers_the_population_ece(n, delta):
    """Was a strict xfail ("the binned plug-in ECE is biased upward, so its
    percentile interval under-covers the population ECE"): measured 0.878 at 300
    rows and a true ECE of 0.095, 0.842 at 1,000 rows and 0.049, 0.000 at a true
    ECE of 0. Fixed 2026-11-30 by bounding |ECE - true ECE| with the bootstrap
    quantile of the L1 error of the per-bin gaps: 0.997 (Monte Carlo 95% interval 0.988 to 0.999) and 1.000 (0.994 to 1.000) on these
    draws. Held to the FULL floor."""
    check(_ece_draw(n, delta), 600, 26, 0.95, slow=True)


def test_ece_interval_covers_a_true_ece_of_zero():
    """The regime the percentile interval could never reach (0.000): a perfectly
    calibrated group, 400 rows. Fast floor over 60 samples."""
    check(_ece_draw(400, 0.0), 60, 27, 0.95, slow=False)


# --------------------------------------------------------------------------
# prediction-powered inference: FIXED (zero-disagreement refusal, Wilson labels)
# --------------------------------------------------------------------------


def _ppi_draw(n, p, err, which="ppi", n_unlabelled=1000):
    def draw(rng, _i):
        y = rng.binomial(1, p, n_unlabelled + n)
        f = np.abs(y - rng.binomial(1, err, n_unlabelled + n))
        r = ppi_mean(f[:n_unlabelled], f[n_unlabelled:], y[n_unlabelled:])
        if which == "classical":
            c = r["classical"]
            return None if c["ci_low"] is None else (c["ci_low"], c["ci_high"], p)
        if r["state"] != "estimated":
            return None
        return r["ci_low"], r["ci_high"], p

    return draw


def test_ppi_mean_does_not_trust_a_judge_never_seen_to_err():
    """THE PIN. 10 labels, a true rate of 0.05, a judge flipping 5% of labels.
    The labelled sample usually shows no judge error at all, the correction's
    variance is then estimated as zero, and the interval was as narrow as the
    judge's own noise: coverage 0.409 over 809 estimated replicates (0.679 over
    every zero-disagreement replicate of a 48-cell grid). Those are now
    not_estimated, and the estimates that remain cover."""
    reps = 600
    cov, measured = coverage(_ppi_draw(10, 0.05, 0.05), reps, 27)
    assert measured >= 10, measured  # some samples do show an error and are estimated
    assert cov > fast_floor(0.95, measured), (cov, measured)


def test_control_ppi_mean_still_estimates_when_the_judge_errs():
    """Healthy control: 60 labels, a judge that errs on some of them."""
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.3, 1060)
    f = np.abs(y - rng.binomial(1, 0.2, 1060))
    r = ppi_mean(f[:1000], f[1000:], y[1000:])
    assert int(np.sum(y[1000:] != f[1000:])) > 0
    assert r["state"] == "estimated" and r["se"] > 0


def test_ppi_mean_zero_disagreement_is_not_estimated():
    y = np.array([0, 1] * 15)
    r = ppi_mean(list(np.random.default_rng(0).integers(0, 2, 300)), list(y), list(y))
    assert r["state"] == "not_estimated"
    assert "agreed with every one of the 30 labels" in r["reason"]
    assert r["classical"]["ci_low"] is not None


def test_ppi_mean_classical_interval_is_wilson_for_01_labels():
    """THE PIN for the labels-alone interval: 30 labels at a rate of 0.1 had a
    Wald interval with coverage 0.846 (2,000 replicates). Recomputed here from
    the Wilson formula, independently of the library."""
    y = [1] * 3 + [0] * 27
    r = ppi_mean([0, 1] * 50, [1] * 30, y)
    z = 1.959963984540054
    n, ph = 30, 0.1
    centre = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    assert r["classical"]["ci_low"] == pytest.approx(centre - half)
    assert r["classical"]["ci_high"] == pytest.approx(centre + half)


@pytest.mark.slow
@pytest.mark.parametrize(
    "n,p,err,which",
    [
        (30, 0.1, 0.05, "classical"),  # Wald 0.846 before
        (100, 0.05, 0.05, "classical"),  # Wald 0.875 before
        (10, 0.5, 0.05, "classical"),  # Wald 0.8925 before
        (30, 0.5, 0.05, "ppi"),
        (100, 0.1, 0.05, "ppi"),
        (200, 0.5, 0.2, "ppi"),
        (20, 0.1, 0.2, "ppi"),
    ],
)
def test_ppi_mean_covers_full(n, p, err, which):
    check(_ppi_draw(n, p, err, which), 2000, 27, 0.95, slow=True, min_measured=0.5)


@pytest.mark.slow
def test_ppi_difference_covers_full():
    def draw(rng, _i):
        groups = []
        for rate in (0.3, 0.2):
            y = rng.binomial(1, rate, 560)
            f = np.abs(y - rng.binomial(1, 0.15, 560))
            groups.append(
                {"pred_unlabeled": f[:500], "pred_labeled": f[500:], "y_labeled": y[500:]}
            )
        d = ppi_difference(*groups)
        if d["state"] != "tested":
            return None
        return d["ci_low"], d["ci_high"], 0.1

    check(draw, 2000, 28, 0.95, slow=True)
