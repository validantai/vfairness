"""Coverage and type I error of the intervals and tests wave one did not reach (P4, CB-02/03).

The method and THE TOLERANCE BAND are those of
``tests/test_statistical_validity_coverage.py`` and
``tests/test_statistical_validity_error_rates.py``, and their helpers are imported
from there rather than restated:

* coverage: FULL tests (marker ``slow``) require coverage above
  ``(2L - 1) + 3 SE`` (they reject "the real miss rate is double the stated one"
  at three standard errors); FAST tests require coverage above ``L - 3 SE``
  (consistent with the stated level). A unit whose replicate costs a bootstrap of
  a model refit is held to the fast floor even under ``slow``, as wave one did for
  the equalized-odds and regression spreads: a few hundred replicates cannot tell
  95% from 90%, and they do catch a collapse.
* type I error: a rejection rate above ``alpha + 3 SE`` fails.

Every true value is computed from the simulation's own parameters, never from
the unit under test: a rate is the Bernoulli parameter, a price gap the planted
coefficient gap, a calibration error the planted offset of the outcome
probability from the score, a conditional disparity the size-weighted
within-stratum gap of the planted cell rates. Each test that can refuse counts
refusals out and asserts how many replicates were measured.

What it cost: the fast tests run in the normal suite in about 20 seconds; the
slow ones in about 320 seconds in all, of which the ICI coverage tests take about
115 (one core, measured 2026-11-29 on a loaded machine).
Every seed is fixed. A shortfall with no clear fix is ``xfail(strict=True)`` with
the measured value in its reason, so the record turns red the day it is fixed.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from tests.test_statistical_validity_coverage import _labels, check, coverage, fast_floor
from tests.test_statistical_validity_error_rates import ceiling
from vfairness.evaluation.vfairness_metrics._statistics import (
    empirical_likelihood_ci,
    sequential_fairness_test,
    simultaneous_disparity_bounds,
)
from vfairness.evaluation.vfairness_metrics.analyzer import _fairness_verdict
from vfairness.evaluation.vfairness_metrics.classification import (
    conditional_demographic_disparity_with_ci,
)
from vfairness.evaluation.vfairness_metrics.decomposition import disparity_decomposition
from vfairness.evaluation.vfairness_metrics.regression import pricing_disparity_with_ci
from vfairness.evaluation.vfairness_metrics.report import classification_fairness_report
from vfairness.evaluation.vfairness_metrics.root_cause import disparity_root_cause
from vfairness.llm.nondeterminism import NonDeterminismAnalyzer, noise_floor_from_runs
from vfairness.operations.pulse.pipeline import _gap_bootstrap_ci
from vfairness.post_processing.calibration.metrics import (
    _default_bandwidth,
    _ici_value,
    _IciNoiseModel,
    integrated_calibration_index,
    integrated_calibration_index_with_ci,
    multicalibration_with_ci,
)

Z95 = 1.959963984540054


# --------------------------------------------------------------------------
# empirical_likelihood_ci: FIXED (the bounds were grid points, never 0 or 1)
# --------------------------------------------------------------------------


def _el_draw(n, p, level=0.95):
    def draw(rng, _i):
        r = empirical_likelihood_ci(int(rng.binomial(n, p)), n, level)
        return r.lower_bound, r.upper_bound, p

    return draw


@pytest.mark.parametrize("n,p", [(50, 0.0), (50, 1.0), (10, 0.0)])
def test_empirical_likelihood_ci_covers_a_rate_of_zero_or_one(n, p):
    """THE PIN. The bounds were the first and last point of a grid from 1e-6 to
    1 - 1e-6 inside the likelihood-ratio set, so a group never selected had the
    interval [1e-6, 0.0377] around its true rate of 0: coverage 0.000 over 2,000
    samples of 50 rows, and the same at a true rate of 1. Every sample here is all
    zeros (or all ones), so a single miss is a failure."""
    cov, measured = coverage(_el_draw(n, p), 50, 40)
    assert measured == 50 and cov == 1.0, cov


@pytest.mark.parametrize("s,n", [(0, 50), (1, 50), (15, 30), (3, 10), (50, 50), (290, 1000)])
def test_control_empirical_likelihood_bounds_are_the_likelihood_ratio_roots(s, n):
    """Healthy control, recomputed independently: each bound is the root of
    -2 log R(p) = z^2 found by scipy's brentq, and the level the library uses is
    its own normal quantile, so the comparison is to the solver's tolerance
    rather than to the old grid's 2.5e-4 step."""
    from vfairness.evaluation.vfairness_metrics._statistics import _chi2_1_quantile

    crit = _chi2_1_quantile(0.95)
    ph = s / n

    def g(p):
        t = 0.0
        if s:
            t += s * math.log(ph / p)
        if n - s:
            t += (n - s) * math.log((1 - ph) / (1 - p))
        return 2 * t - crit

    lo = 0.0 if s == 0 else optimize.brentq(g, 1e-15, ph)
    hi = 1.0 if s == n else optimize.brentq(g, ph, 1 - 1e-15)
    r = empirical_likelihood_ci(s, n)
    assert r.point_estimate == pytest.approx(ph)
    assert r.lower_bound == pytest.approx(lo, abs=1e-9)
    assert r.upper_bound == pytest.approx(hi, abs=1e-9)


@pytest.mark.parametrize("n,p", [(30, 0.05), (200, 0.3)])
def test_empirical_likelihood_ci_covers_fast(n, p):
    check(_el_draw(n, p), 600, 41, 0.95, slow=False)


@pytest.mark.slow
@pytest.mark.parametrize(
    "n,p",
    [(30, 0.5), (30, 0.05), (30, 0.95), (200, 0.02), (1000, 0.3), (10, 0.1), (100, 0.5)],
)
def test_empirical_likelihood_ci_covers_full(n, p):
    # Measured by this test: 0.963, 0.984, 0.984, 0.968, 0.948, 0.988, 0.939 (the
    # likelihood-ratio interval of a binomial; conservative near the bounds,
    # where the discreteness is coarse).
    check(_el_draw(n, p), 2000, 41, 0.95, slow=True)


# --------------------------------------------------------------------------
# simultaneous_disparity_bounds: simultaneous coverage over every group
# --------------------------------------------------------------------------


def _simultaneous_draw(sizes, rates):
    """Hit when EVERY group's true rate is inside its interval at once AND the
    worst-case gap and ratio bounds hold against the true gap and ratio; the
    second follows from the first, and is checked because it is what a reader of
    the result is told."""
    gap = max(rates) - min(rates)
    ratio = min(rates) / max(rates)

    def draw(rng, _i):
        counts = {
            f"g{j}": (int(rng.binomial(n, p)), n) for j, (n, p) in enumerate(zip(sizes, rates))
        }
        r = simultaneous_disparity_bounds(counts)
        if not r["available"]:
            return None
        inside = all(
            r["groups"][f"g{j}"]["ci_low"] <= p <= r["groups"][f"g{j}"]["ci_high"]
            for j, p in enumerate(rates)
        )
        if inside:
            # Rounded to 4 places in the result, so compared at that resolution.
            assert r["worstCaseDifferenceBound"] >= gap - 1e-4
            assert r["worstCaseRatioBound"] <= ratio + 1e-4
        return (0.0, 1.0, 0.5) if inside else (0.0, 0.0, 0.5)

    return draw


SIX = [400, 300, 200, 60, 35, 30]


def test_simultaneous_bounds_cover_jointly_fast():
    check(_simultaneous_draw(SIX, [0.1, 0.1, 0.12, 0.05, 0.2, 0.1]), 600, 42, 0.95, slow=False)


def test_simultaneous_bounds_cover_a_group_never_selected():
    """PIN through the caller: a group whose true rate is 0 sat outside its own
    interval (lower bound 1e-6) in every sample, so the joint statement
    'every rate lies in its interval' held 0.000 of the time. Now 0.963."""
    check(_simultaneous_draw([200, 100, 60], [0.0, 0.1, 0.2]), 400, 43, 0.95, slow=True)


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,rates",
    [
        ([200, 200], [0.3, 0.3]),
        (SIX, [0.1, 0.1, 0.12, 0.05, 0.2, 0.1]),
        ([30] * 10, [0.05] * 10),
        ([1000, 30], [0.3, 0.02]),
        ([500, 40], [0.99, 0.9]),
    ],
)
def test_simultaneous_bounds_cover_jointly_full(sizes, rates):
    # Measured by this test: 0.948, 0.959, 0.962, 0.955, 0.949. Bonferroni over
    # the groups: exact for two, conservative above.
    check(_simultaneous_draw(sizes, rates), 2000, 42, 0.95, slow=True)


# --------------------------------------------------------------------------
# sequential_fairness_test: FIXED (type I error under optional stopping)
# --------------------------------------------------------------------------


def _sequential_trial(gen, looks, effect_size, stop_on_accept=False):
    """One monitored stream under a TRUE null: look after every batch and count a
    rejection at ANY look. With ``stop_on_accept`` False the stream also goes on
    past an 'accept', the harder reading of 'anytime-valid' that the result's own
    interpretation states; Ville's inequality bounds it by 1/16 at the default
    alpha 0.05 and power 0.8 when the noise is known."""

    def trial(rng, _i):
        a, b = gen(rng)
        for na, nb in looks:
            d = sequential_fairness_test(a[:na], b[:nb], effect_size=effect_size)["decision"]
            if d == "reject_h0_groups_differ":
                return True
            if d == "accept_h0_no_difference" and stop_on_accept:
                return False
        return False

    return trial


def _size(trial, reps, seed):
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rejected = sum(bool(trial(rng, i)) for i in range(reps))
    return rejected / reps


def test_sequential_test_holds_alpha_with_unequal_arms_and_spreads():
    """THE PIN for the pooled standard deviation. 3:1 allocation, the small arm
    three times as noisy, looks every 40 rows: the pooled SD understated the
    noise of the difference and the type I error was 0.23 (300 streams); the
    Welch standard error holds it (0.003)."""
    looks = [(3 * n, n) for n in range(10, 201, 10)]
    rate = _size(
        _sequential_trial(lambda r: (r.normal(0, 1, 600), r.normal(0, 3, 200)), looks, 0.2),
        300,
        44,
    )
    assert rate <= ceiling(300), rate


def test_sequential_test_holds_alpha_from_the_first_looks():
    """THE PIN for the variance read as known. effect_size 0.8 and a look after
    every row from 2 per arm: the standardised difference of a handful of rows
    is heavy-tailed, and reading it as normal rejected 0.132 of 1,000 true-null
    streams; mapping the t statistic to its normal score holds the level
    (0.040 over 400)."""
    looks = [(n, n) for n in range(2, 41)]
    rate = _size(
        _sequential_trial(lambda r: (r.normal(0, 1, 40), r.normal(0, 1, 40)), looks, 0.8),
        400,
        45,
    )
    assert rate <= ceiling(400), rate


def test_control_sequential_test_still_detects_a_real_difference():
    """Healthy control: the designed effect (0.5 SD) is still found; the LLR is
    recomputed independently (Welch standard error, Welch-Satterthwaite df, the
    t tail mapped to the normal score by scipy), and on equal arms with equal
    spreads it stays within 2% of the known-variance form it replaced."""
    rng = np.random.default_rng(46)
    found = 0
    for _ in range(100):
        a, b = rng.normal(0, 1, 400), rng.normal(0.5, 1, 400)
        for n in range(25, 401, 25):
            d = sequential_fairness_test(a[:n], b[:n], effect_size=0.5)["decision"]
            if d != "continue_insufficient_evidence":
                found += d == "reject_h0_groups_differ"
                break
    assert found >= 80, found
    from scipy import stats

    for n_a, n_b, sd_b in [(200, 200, 1.0), (150, 60, 2.5)]:
        a, b = rng.normal(0, 1, n_a), rng.normal(0.3, sd_b, n_b)
        r = sequential_fairness_test(a, b, effect_size=0.2)
        va, vb = a.var(ddof=1), b.var(ddof=1)
        pooled = math.sqrt((va * (n_a - 1) + vb * (n_b - 1)) / (n_a + n_b - 2))
        se = math.sqrt(va / n_a + vb / n_b)
        df = se**4 / ((va / n_a) ** 2 / (n_a - 1) + (vb / n_b) ** 2 / (n_b - 1))
        t = (b.mean() - a.mean()) / se
        z = math.copysign(stats.norm.isf(stats.t.sf(abs(t), df)), t)
        m = 0.2 * pooled / se
        expected = float(np.logaddexp(m * z, -m * z) - math.log(2) - m * m / 2)
        assert r["logLikelihoodRatio"] == pytest.approx(expected, abs=1e-4)
        obs = (b.mean() - a.mean()) / pooled
        assert r["standardisedDifference"] == pytest.approx(obs, abs=1e-4)
        if n_a == n_b:
            v = 1 / n_a + 1 / n_b
            k = 0.2 * obs / v
            known = float(np.logaddexp(k, -k) - math.log(2) - 0.2**2 / (2 * v))
            assert r["logLikelihoodRatio"] == pytest.approx(known, rel=0.02)


@pytest.mark.slow
@pytest.mark.parametrize(
    "name,gen,looks,effect_size",
    [
        ("normal", lambda r: (r.normal(0, 1, 500), r.normal(0, 1, 500)), "eq10", 0.2),
        (
            "rate 0.3",
            lambda r: (r.binomial(1, 0.3, 500) * 1.0, r.binomial(1, 0.3, 500) * 1.0),
            "eq10",
            0.2,
        ),
        (
            "rate 0.02",
            lambda r: (r.binomial(1, 0.02, 500) * 1.0, r.binomial(1, 0.02, 500) * 1.0),
            "eq10",
            0.2,
        ),
        ("exponential", lambda r: (r.exponential(1, 500), r.exponential(1, 500)), "eq10", 0.2),
        ("3:1 equal spread", lambda r: (r.normal(0, 1, 600), r.normal(0, 1, 200)), "3to1", 0.2),
        ("every row", lambda r: (r.normal(0, 1, 200), r.normal(0, 1, 200)), "every", 0.8),
    ],
)
def test_sequential_test_type_i_error_under_optional_stopping_full(name, gen, looks, effect_size):
    # Measured by this test (1,000 streams, no stop at 'accept'): 0.038, 0.035,
    # 0.020, 0.042, 0.032, 0.043. Rates and exponential scores are not normal;
    # under the null the t mapping still holds the level at these sizes.
    schedule = {
        "eq10": [(n, n) for n in range(10, 501, 10)],
        "3to1": [(3 * n, n) for n in range(10, 201, 5)],
        "every": [(n, n) for n in range(2, 201)],
    }[looks]
    rate = _size(_sequential_trial(gen, schedule, effect_size), 1000, 47)
    assert rate <= ceiling(1000), (name, rate)


# --------------------------------------------------------------------------
# pricing_disparity_with_ci: FIXED (percentile interval of a folded spread)
# --------------------------------------------------------------------------


def _price_draw(sizes, betas, n_bootstrap=200, controls=True):
    """Price = group effect + 0.5 * a control that is correlated with the group
    + noise; the true adjusted disparity is the largest planted gap."""
    truth = max(betas) - min(betas)

    def draw(rng, i):
        g = np.concatenate([[k] * n for k, n in enumerate(sizes)])
        x = rng.normal(0.3 * g, 1.0)
        y = np.asarray(betas, dtype=float)[g] + 0.5 * x + rng.normal(0, 1.0, len(g))
        r = pricing_disparity_with_ci(
            y, _labels(sizes), x if controls else None, n_bootstrap=n_bootstrap, random_state=i
        )
        return r.lower_bound, r.upper_bound, truth

    return draw


def test_pricing_disparity_with_ci_reaches_zero_at_parity():
    """THE PIN. Equal prices in both groups after the control: the percentile
    interval of the max-min gap sat strictly above 0 in 300 of 300 samples
    (coverage 0.000), so every model without a price effect read as
    'significant'. The signed pair interval folded onto the gap covers 0
    (0.94 over 100)."""
    check(_price_draw([200, 200], [0.0, 0.0]), 100, 48, 0.95, slow=False)


def test_control_pricing_disparity_with_ci_still_shows_a_real_gap():
    """Healthy control: a planted gap of 0.6 is measured, the interval excludes 0
    and contains the truth, and the folded bounds are the magnitudes of the
    signed pair interval the result reports."""
    rng = np.random.default_rng(49)
    g = np.r_[[0] * 300, [1] * 300]
    x = rng.normal(0.3 * g, 1.0)
    y = 0.6 * g + 0.5 * x + rng.normal(0, 1.0, 600)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pricing_disparity_with_ci(y, _labels([300, 300]), x, n_bootstrap=400, random_state=0)
    X = np.column_stack([g == 0, g == 1, x]).astype(float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    assert r.point_estimate == pytest.approx(abs(beta[1] - beta[0]), abs=1e-9)
    assert 0.0 < r.lower_bound < 0.6 < r.upper_bound
    assert r.is_significant
    ((lo, hi),) = r.metadata["pair_intervals"].values()
    assert sorted([abs(lo), abs(hi)]) == pytest.approx([r.lower_bound, r.upper_bound])


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,betas,n_bootstrap",
    [
        ([200, 200], [0.0, 0.0], 400),
        ([200, 200], [0.1, 0.0], 400),
        ([200, 200], [0.3, 0.0], 400),
        ([400, 40], [0.5, 0.0], 400),
        ([200, 100, 50], [0.0, 0.0, 0.0], 600),
        ([200, 100, 50], [0.6, 0.3, 0.0], 600),
    ],
)
def test_pricing_disparity_with_ci_covers_full(sizes, betas, n_bootstrap):
    # Measured by this test: 0.967, 0.977, 0.967, 0.937, 0.940,
    # 0.993. Fast floor: every replicate refits
    # the joint OLS n_bootstrap times per pair (three pairs for three groups,
    # hence fewer replicates there).
    reps = 300 if len(sizes) == 2 else 150
    check(_price_draw(sizes, betas, n_bootstrap), reps, 48, 0.95, slow=False)


# --------------------------------------------------------------------------
# conditional_demographic_disparity_with_ci: measured, no defect
# --------------------------------------------------------------------------


def _cdd_draw(cells, rates, method=None, definition="max_within_stratum_rate_gap", n_bootstrap=400):
    """cells[g][k] rows and rates[g][k] selection probabilities per (group,
    stratum). The default definition's truth is the stratum-size-weighted
    max-min of the planted rates; Wachter's is the size-weighted
    P(g0 | rejected, k) - P(g0 | accepted, k) of the expected counts."""
    G, K = len(cells), len(cells[0])
    nk = [sum(cells[g][k] for g in range(G)) for k in range(K)]
    if definition == "max_within_stratum_rate_gap":
        per = [
            max(rates[g][k] for g in range(G)) - min(rates[g][k] for g in range(G))
            for k in range(K)
        ]
    else:
        per = []
        for k in range(K):
            acc = [cells[g][k] * rates[g][k] for g in range(G)]
            rej = [cells[g][k] * (1 - rates[g][k]) for g in range(G)]
            per.append(rej[0] / sum(rej) - acc[0] / sum(acc))
    truth = sum(n * d for n, d in zip(nk, per)) / sum(nk)
    a = np.concatenate([[f"g{g}"] * cells[g][k] for g in range(G) for k in range(K)])
    s = np.concatenate([[f"s{k}"] * cells[g][k] for g in range(G) for k in range(K)])
    kw = {} if definition == "max_within_stratum_rate_gap" else {"focal_group": "g0"}

    def draw(rng, i):
        yp = np.concatenate(
            [rng.binomial(1, rates[g][k], cells[g][k]) for g in range(G) for k in range(K)]
        )
        r = conditional_demographic_disparity_with_ci(
            yp,
            a,
            s,
            method=method,
            n_bootstrap=n_bootstrap,
            random_state=i,
            definition=definition,
            **kw,
        )
        return r.lower_bound, r.upper_bound, truth

    return draw


CDD_PARITY = ([[100, 100], [100, 100]], [[0.3, 0.6], [0.3, 0.6]])
CDD_GAP = ([[100, 100], [100, 100]], [[0.4, 0.6], [0.3, 0.6]])
CDD_UNEVEN = ([[200, 50], [40, 120]], [[0.3, 0.5], [0.2, 0.4]])
CDD_THREE = ([[60, 60], [60, 60], [60, 60]], [[0.3, 0.5]] * 3)


@pytest.mark.parametrize("cells,rates", [CDD_PARITY, CDD_UNEVEN])
def test_conditional_demographic_disparity_with_ci_covers_fast(cells, rates):
    check(_cdd_draw(cells, rates), 300, 50, 0.95, slow=False)


@pytest.mark.slow
@pytest.mark.parametrize("cells,rates", [CDD_PARITY, CDD_GAP, CDD_UNEVEN, CDD_THREE])
def test_conditional_demographic_disparity_with_ci_covers_full(cells, rates):
    # The default tie-aware interval. Measured by this test: 0.963, 0.968, 0.973, 0.963
    # (conservative where groups tie, as its docstring says).
    check(_cdd_draw(cells, rates), 2000, 50, 0.95, slow=True)


@pytest.mark.slow
@pytest.mark.parametrize("cells,rates", [CDD_GAP, CDD_UNEVEN])
def test_conditional_demographic_disparity_wachter_covers_full(cells, rates):
    # The signed composition statistic, basic bootstrap. Measured by this test:
    # 0.925, 0.975. Fast floor: each replicate recomputes the statistic per draw.
    check(
        _cdd_draw(cells, rates, method="basic", definition="wachter_composition"),
        200,
        51,
        0.95,
        slow=False,
    )


# --------------------------------------------------------------------------
# integrated_calibration_index_with_ci and multicalibration_with_ci:
# FIXED (debiased ICI 2026-11-29, cell band 2026-11-30), disclosed on every result
# --------------------------------------------------------------------------


def _calibration_draw(fn, sizes, deltas, truth, which="two_sided", n_bootstrap=200):
    """Scores uniform on [0.1, 0.8]; the outcome probability of group g is the
    score plus ``deltas[g]`` (never clipped on that range). So every group's
    population ICI is |delta_g| and every (group, bin) cell's population
    calibration gap is delta_g: the ICI disparity is max - min of the deltas and
    multicalibration alpha is max |delta|."""

    def draw(rng, i):
        p = rng.uniform(0.1, 0.8, sum(sizes))
        d = np.concatenate([[dl] * n for dl, n in zip(deltas, sizes)])
        y = rng.binomial(1, p + d)
        r = fn(y, p, _labels(sizes), n_bootstrap=n_bootstrap, random_state=i)
        if which == "upper":
            # Only the upper bound can miss: the lower is set below any truth.
            return -1.0, r.upper_bound, truth
        return r.lower_bound, r.upper_bound, truth

    return draw


def test_calibration_intervals_say_what_they_bound():
    """THE PIN for the disclosure: a reader of the result alone sees what each
    interval bounds. The ICI interval is a confidence interval for the population
    disparity since the debiased estimator (see the ICI tests below); the
    multicalibration interval is one for the population alpha since the cell band
    (2026-11-30)."""
    rng = np.random.default_rng(52)
    p = rng.uniform(0.1, 0.8, 400)
    y = rng.binomial(1, p)
    a = _labels([200, 200])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ici = integrated_calibration_index_with_ci(y, p, a, n_bootstrap=50, random_state=0)
        mc = multicalibration_with_ci(y, p, a, n_bootstrap=50, random_state=0)
    assert (
        "confidence interval for the population ICI disparity"
        in (ici.metadata["interval_estimand"])
    )
    assert ici.method == "per_group_offset_inversion"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = integrated_calibration_index(y, p, a)
    # The point estimate is the debiased gap the bounds are built around.
    assert ici.point_estimate == pytest.approx(plain.ici_disparity_debiased)
    assert ici.lower_bound <= ici.point_estimate <= ici.upper_bound
    assert ici.metadata["plug_in_disparity"] == pytest.approx(plain.ici_disparity)
    with pytest.raises(ValueError, match="n_bootstrap"):
        integrated_calibration_index_with_ci(y, p, a, n_bootstrap=1)
    # Since 2026-11-30 the multicalibration interval is a two-sided one too.
    assert (
        "a two-sided confidence interval for the population alpha"
        in (mc.metadata["interval_estimand"])
    )
    assert mc.method == "simultaneous_cell_band"
    assert mc.lower_bound <= mc.point_estimate <= mc.upper_bound


# integrated_calibration_index_with_ci: FIXED (P4, 2026-11-29). Each group's
# plug-in ICI is biased upward by the smoother's noise, so the gap of plug-ins
# shrank when one group was miscalibrated, and the percentile interval of that
# gap put its UPPER bound below a true disparity of 0.10 in 26 to 31 of 60
# samples (300 + 300 rows), the false PASS direction for a seal reading it. The
# interval is now built from per-group debiased ICIs (offset inversion of the
# closed-form expected plug-in) with Bonferroni-held per-group bounds.

_ICI_CI = integrated_calibration_index_with_ci


@pytest.mark.parametrize(
    "sizes,deltas", [([300, 300], [0.1, 0.0]), ([300, 60], [0.1, 0.0]), ([300, 60], [0.0, 0.1])]
)
def test_ici_disparity_upper_bound_covers_fast(sizes, deltas):
    """THE PIN for the false PASS. Before the fix this draw measured one-sided
    coverage of the upper bound 0.57 (300 + 300, a true 0.10), and 0.72 and 0.99
    for 300 + 60 with the miscalibrated group the large or the small one."""
    truth = max(deltas) - min(deltas)
    draw = _calibration_draw(_ICI_CI, sizes, deltas, truth, "upper", n_bootstrap=100)
    check(draw, 60, 53, 0.95, slow=False)


def _ici_slope_draw(sizes, slope, n_bootstrap=100):
    """Group 0 off by ``slope * (score - 0.45)`` (too extreme or too moderate, a
    sign that changes along the score range), group 1 calibrated. The true ICI of
    group 0 is ``|slope| * E|score - 0.45| = |slope| * 0.175`` for scores uniform on
    [0.1, 0.8], so that is the true disparity."""
    truth = abs(slope) * 0.175

    def draw(rng, i):
        p = rng.uniform(0.1, 0.8, sum(sizes))
        off = np.r_[slope * (p[: sizes[0]] - 0.45), np.zeros(sizes[1])]
        y = rng.binomial(1, p + off)
        r = _ICI_CI(y, p, _labels(sizes), n_bootstrap=n_bootstrap, random_state=i)
        return -1.0, r.upper_bound, truth

    return draw


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,deltas,which,reps",
    [
        ([300, 300], [0.0, 0.0], "two_sided", 300),
        ([300, 300], [0.1, 0.0], "upper", 300),
        ([300, 300], [-0.1, 0.0], "upper", 300),
        ([1000, 1000], [0.0, 0.0], "two_sided", 200),
        ([1000, 1000], [0.1, 0.0], "upper", 300),
        ([300, 60], [0.1, 0.0], "upper", 300),
        ([300, 60], [0.0, 0.1], "upper", 300),
        ([300, 60], [0.0, 0.0], "two_sided", 300),
    ],
)
def test_ici_disparity_interval_covers_the_population_disparity(sizes, deltas, which, reps):
    """Was a strict xfail (0 of 60 at parity, 0.57 at a true 0.10). Held to the
    FULL floor at the two-sided 95% level: the upper bound is a one-sided 97.5%
    bound, so this rejects 'really no better than 90%' for it at three standard
    errors."""
    truth = max(deltas) - min(deltas)
    draw = _calibration_draw(_ICI_CI, sizes, deltas, truth, which, n_bootstrap=100)
    check(draw, reps, 53, 0.95, slow=True)


@pytest.mark.slow
def test_ici_disparity_upper_bound_covers_a_sloped_miscalibration():
    """The inversion's working model is a constant offset; a miscalibration whose
    sign changes along the score range is outside it and must still be covered."""
    check(_ici_slope_draw([300, 300], -0.4), 300, 57, 0.95, slow=True)


def _seal_reads_fair(r, tolerance):
    # The seal reading: 'fair' only when the WHOLE interval sits under the
    # tolerance, i.e. on the upper bound (analyzer._fairness_verdict).
    return (
        _fairness_verdict(
            r.point_estimate,
            r.lower_bound,
            r.upper_bound,
            tolerance,
            metric_name="integrated_calibration_index",
        )
        == "fair"
    )


def _ici_data(rng, sizes, deltas):
    p = rng.uniform(0.1, 0.8, sum(sizes))
    off = np.concatenate([[d] * n for d, n in zip(deltas, sizes)])
    return rng.binomial(1, p + off), p, _labels(sizes)


@pytest.mark.parametrize("sizes,tolerance", [([300, 300], 0.08), ([300, 60], 0.10)])
def test_seal_does_not_pass_a_group_miscalibrated_by_ten_points(sizes, tolerance):
    """THE SEAL-LEVEL PIN. One group off by 0.10, the other calibrated: a valid
    97.5% upper bound reads 'fair' against a tolerance at or below 0.10 in at most
    2.5% of samples (ceiling at three standard errors, 3 of 40). MEASURED BEFORE
    the fix on 60 such draws: 'fair' in 15 of 60 (300 + 300, tolerance 0.08) and
    24 of 60 (300 + 60, tolerance 0.10); after, 0 and 0."""
    rng = np.random.default_rng(71)
    reps = 40
    passes = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(reps):
            y, p, a = _ici_data(rng, sizes, [0.1, 0.0])
            r = _ICI_CI(y, p, a, n_bootstrap=100, random_state=i)
            passes += _seal_reads_fair(r, tolerance)
    assert passes / reps <= ceiling(reps, 0.025), (passes, reps)


def test_control_seal_still_passes_a_well_calibrated_model():
    """The healthy control: the fix must not make the seal unreachable. Two
    calibrated groups of 3,000 rows read 'fair' at a tolerance of 0.05 in at least
    9 of 10 samples (measured 10 of 10, upper bounds 0.025 to 0.045). The price of
    a bound that holds is width at parity: the mean upper bound is 0.059 at 1,000
    rows per group (0.031 before, when it was not a bound) and 0.043 at 2,000
    (0.022), so at 1,000 rows a calibrated model passes 0.05 in 9 of 60 samples."""
    rng = np.random.default_rng(72)
    passes = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(10):
            y, p, a = _ici_data(rng, [3000, 3000], [0.0, 0.0])
            passes += _seal_reads_fair(_ICI_CI(y, p, a, n_bootstrap=100, random_state=i), 0.05)
    assert passes >= 9, passes


def test_ici_noise_model_matches_simulated_outcomes():
    """The closed form the debiasing rests on, recomputed independently: draw
    outcomes with probability score + offset (offset 0 is a perfectly calibrated
    model) and average the plug-in ICI. Allowed gap for the mean: three Monte Carlo
    standard errors plus 0.003 for the normal approximation. Away from zero the
    first-order standard deviation the upper bound uses is within 20% of the
    simulated one (at zero it is not used alone: the folding is second order)."""
    cases = [
        (300, 0.1, 0.8, 0.0),
        (60, 0.1, 0.8, 0.0),
        (1000, 0.02, 0.98, 0.0),
        (300, 0.1, 0.8, 0.1),
    ]
    for n, lo, hi, off in cases:
        rng = np.random.default_rng(73)
        p = rng.uniform(lo, hi, n)
        h = _default_bandwidth(p)
        model = _IciNoiseModel(p, h)
        sims = np.array(
            [_ici_value(rng.binomial(1, p + off).astype(float), p, h) for _ in range(300)]
        )
        se = float(np.std(sims)) / math.sqrt(len(sims))
        assert abs(model.expected(off) - float(np.mean(sims))) <= 3 * se + 0.003, (n, off)
        if off != 0.0:
            assert model.linear_sd(off) == pytest.approx(float(np.std(sims)), rel=0.2)


@pytest.mark.parametrize("delta", [0.1, -0.1, 0.0])
def test_debiased_group_ici_recovers_the_true_offset(delta):
    """Per group, against the truth |delta| (1,000 rows, 30 samples), recomputed
    from the planted offset, never from the unit. Off zero the debiased ICI is
    within 0.01 on average (measured 0.099). AT zero no estimator of |offset| is
    unbiased, because it cannot go below zero: the debiased value averages 0.011
    where the plug-in reads 0.025, so it is held under 0.015 and under half the
    plug-in."""
    rng = np.random.default_rng(74)
    deb, plug = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(30):
            y, p, a = _ici_data(rng, [1000, 1000], [delta, delta])
            r = integrated_calibration_index(y, p, a)
            deb.append(r.group_ici_debiased["g0"])
            plug.append(r.group_ici["g0"])
    if delta == 0.0:
        assert np.mean(plug) > 0.02  # the bias the debiasing removes is real here
        assert np.mean(deb) < min(0.015, 0.5 * np.mean(plug))
    else:
        assert np.mean(deb) == pytest.approx(abs(delta), abs=0.01)


def test_debiased_group_ici_near_the_score_edges():
    """Scores across [0.02, 0.98] and outcomes off by +0.25, clipped at 1: the true
    ICI is mean |min(score + 0.25, 1) - score|, integrated here on a fine grid, about
    0.222 and not 0.25. The debiased ICI reports the ICI of the offset it fits, so it
    lands on the truth (within 0.01, 30 samples of 1,000 rows); reporting the offset
    itself read 0.25 and more, above the plug-in it debiases."""
    grid = np.linspace(0.02, 0.98, 100001)
    truth = float(np.mean(np.minimum(grid + 0.25, 1.0) - grid))
    rng = np.random.default_rng(76)
    deb = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(30):
            p = rng.uniform(0.02, 0.98, 2000)
            y = rng.binomial(1, np.minimum(p + np.r_[np.full(1000, 0.25), np.zeros(1000)], 1.0))
            deb.append(
                integrated_calibration_index(y, p, _labels([1000, 1000])).group_ici_debiased["g0"]
            )
    assert np.mean(deb) == pytest.approx(truth, abs=0.01), (np.mean(deb), truth)


def test_has_significant_disparity_reads_the_debiased_gap():
    """300 rows off by 0.10 beside 60 calibrated rows: the plug-in gap called this
    no material disparity (<= 0.05) in 43 of 60 samples; the debiased gap in 8.
    Held at 30 of the first 40."""
    rng = np.random.default_rng(71)
    flagged = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(40):
            y, p, a = _ici_data(rng, [300, 60], [0.1, 0.0])
            flagged += integrated_calibration_index(y, p, a).has_significant_disparity is True
    assert flagged >= 30, flagged


def test_report_grades_the_debiased_ici_gap():
    """classification_fairness_report grades integrated_calibration_index on the
    debiased gap, the value has_significant_disparity reads."""
    rng = np.random.default_rng(75)
    y, p, a = _ici_data(rng, [300, 60], [0.1, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = classification_fairness_report(y, (p > 0.5).astype(int), a, y_prob=p)
        r = integrated_calibration_index(y, p, a)
    graded = [
        e
        for e in rep["assessment"]["passed_metrics"] + rep["assessment"]["failed_metrics"]
        if e["metric"] == "integrated_calibration_index"
    ]
    assert len(graded) == 1
    assert graded[0]["value"] == pytest.approx(r.ici_disparity_debiased)
    assert abs(r.ici_disparity_debiased - r.ici_disparity) > 1e-3  # the two differ here


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,deltas", [([300, 300], [0.0, 0.0]), ([300, 300], [0.1, 0.0]), ([1000, 1000], [0.1, 0.0])]
)
def test_multicalibration_upper_bound_holds_its_one_sided_level(sizes, deltas):
    # The bound the seal reads. A one-sided 97.5% bound, held here to the 95%
    # fast floor; measured by this test: 1.000, 1.000, 1.000 with the old
    # percentile interval (the plug-in max is biased upward, so the bound errs
    # high), and with the cell band since 2026-11-30.
    draw = _calibration_draw(multicalibration_with_ci, sizes, deltas, max(deltas), "upper")
    check(draw, 100, 54, 0.95, slow=False)


@pytest.mark.slow
@pytest.mark.parametrize("deltas", [[0.0, 0.0], [0.1, 0.0]])
def test_multicalibration_interval_covers_the_population_alpha(deltas):
    """Was a strict xfail: alpha is a maximum over (group x bin) cells, biased
    upward, so the lower bound of its percentile interval sat above the true alpha
    of 0 in 60 of 60 samples (two groups of 300), and of a true 0.10 in 100 of 100.
    Fixed 2026-11-30 with a bootstrap band that holds every cell's gap at once,
    projected onto the maximum: 0.983 (Monte Carlo 95% interval 0.911 to 0.997) at a true alpha of 0 and 1.000 (0.940 to 1.000) at 0.10 on
    these draws, every replicate measured. Fast floor, each replicate costs a
    bootstrap."""
    check(
        _calibration_draw(multicalibration_with_ci, [300, 300], deltas, max(deltas)),
        60,
        55,
        0.95,
        slow=False,
        min_measured=1.0,
    )


def test_multicalibration_band_is_the_projection_of_the_cell_gaps():
    """The construction, recomputed from the result's own cells: alpha is the
    largest absolute cell gap, the bounds are the extremes of max |gap| over the
    band gap_c +- q / sqrt(n_c), recomputed here from an independent floor
    binning of the planted data, and a band whose cells all contain 0 gives a
    lower bound of exactly 0."""
    rng = np.random.default_rng(81)
    for deltas in ([0.0, 0.0], [0.15, 0.0]):
        p = rng.uniform(0.1, 0.8, 1200)
        a = _labels([600, 600])
        y = rng.binomial(1, p + np.repeat(deltas, 600))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = multicalibration_with_ci(y, p, a, n_bootstrap=200, random_state=3)
        bins = np.minimum((p * 10).astype(int), 9)
        gaps, sizes = [], []
        for g in ("g0", "g1"):
            for b in range(10):
                cell = (a == g) & (bins == b)
                if cell.sum() >= 10:
                    gaps.append(abs(float(y[cell].mean() - p[cell].mean())))
                    sizes.append(int(cell.sum()))
        gaps, sizes = np.array(gaps), np.array(sizes)
        q = r.metadata["critical_value"]
        assert r.metadata["n_cells"] == len(gaps)
        assert r.point_estimate == pytest.approx(gaps.max(), abs=1e-12)
        assert r.upper_bound == pytest.approx(float(np.max(gaps + q / np.sqrt(sizes))), abs=1e-12)
        assert r.lower_bound == pytest.approx(
            max(0.0, float(np.max(gaps - q / np.sqrt(sizes)))), abs=1e-12
        )
        if deltas == [0.15, 0.0]:
            assert r.lower_bound > 0.0  # a real gap of 0.15 is still bounded away from 0


def test_multicalibration_band_refuses_cells_a_resample_can_empty():
    """Cells of 2 labelled rows in groups of 10: about one resample in ten leaves
    such a cell empty, and that resample's error is unbounded, so no critical value
    exists. NaN bounds with the reason, never a band that skips the empty cell;
    the point estimate is still measured."""
    rng = np.random.default_rng(82)
    p = np.tile(np.array([0.05, 0.08, 0.25, 0.28, 0.45, 0.48, 0.65, 0.68, 0.85, 0.88]), 2)
    y = rng.binomial(1, p)
    a = _labels([10, 10])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = multicalibration_with_ci(
            y, p, a, min_group_size=5, min_cell=2, n_bootstrap=200, random_state=0
        )
    assert math.isfinite(r.point_estimate)
    assert math.isnan(r.lower_bound) and math.isnan(r.upper_bound)
    assert "left an evaluated cell empty" in r.metadata["reason"]
    with pytest.raises(ValueError, match="n_bootstrap"):
        multicalibration_with_ci(y, p, a, n_bootstrap=1)


# --------------------------------------------------------------------------
# Pulse gap interval: FIXED (signed gap, mapped through |.|)
# --------------------------------------------------------------------------


def _pulse_gap_draw(n_a, n_b, p_a, p_b):
    truth = abs(p_a - p_b)

    def draw(rng, i):
        pred = np.r_[rng.binomial(1, p_a, n_a), rng.binomial(1, p_b, n_b)]
        group = np.array(["A"] * n_a + ["B"] * n_b)
        _, lo, hi = _gap_bootstrap_ci(
            pred,
            group,
            "A",
            "B",
            lambda x: float(x.mean()),
            n_iter=500,
            rng=np.random.default_rng(i),
        )
        return lo, hi, truth

    return draw


@pytest.mark.slow
@pytest.mark.parametrize("args", [(200, 200, 0.3, 0.3), (500, 50, 0.2, 0.2)])
def test_pulse_gap_bootstrap_interval_covers_parity(args):
    """Was a strict xfail: pipeline._gap_bootstrap_ci took the percentile interval
    of |gap|, a folded statistic, so at equal rates it covered the true 0 in 200 of
    300 samples (two groups of 200) and 0 of 300 (500 against 50). Fixed
    2026-11-30: the signed gap is bootstrapped and its interval mapped through
    |.|: 0.930 and 0.950 on these draws (Monte Carlo 95% intervals 0.895 to 0.954
    and 0.919 to 0.970), every replicate measured. The only caller,
    run_pulse_pipeline, is still quarantined."""
    check(_pulse_gap_draw(*args), 300, 56, 0.95, slow=False, min_measured=1.0)


@pytest.mark.slow
@pytest.mark.parametrize("args", [(200, 200, 0.3, 0.4), (40, 40, 0.1, 0.3)])
def test_pulse_gap_bootstrap_interval_covers_away_from_parity(args):
    # The healthy control. Measured by this test: 0.973, 0.970 with the folded
    # percentile interval, 0.963 and 0.967 with the signed one mapped through |.|.
    check(_pulse_gap_draw(*args), 300, 56, 0.95, slow=False, min_measured=1.0)


def test_pulse_gap_interval_refuses_what_it_cannot_resample():
    """A group under 5 rows used to get the zero-width [gap, gap], and a missing
    group the gap 0.0 (parity). Now the gap is kept and the bounds are NaN, and a
    missing group has no gap at all. Control: two varying groups get bounds that
    contain the gap, with the lower bound at 0 when the signed interval crosses 0,
    recomputed here from the same resamples."""
    mean = lambda x: float(x.mean())  # noqa: E731
    pred = np.r_[np.ones(3), np.zeros(1), np.r_[np.ones(20), np.zeros(30)]]
    group = np.array(["A"] * 4 + ["B"] * 50)
    gap, lo, hi = _gap_bootstrap_ci(pred, group, "A", "B", mean, rng=np.random.default_rng(0))
    assert gap == pytest.approx(0.75 - 0.4) and math.isnan(lo) and math.isnan(hi)
    gap, lo, hi = _gap_bootstrap_ci(pred, group, "A", "C", mean, rng=np.random.default_rng(0))
    assert math.isnan(gap) and math.isnan(lo) and math.isnan(hi)
    flat = np.r_[np.ones(10), np.ones(10)]
    gap, lo, hi = _gap_bootstrap_ci(
        flat, np.array(["A"] * 10 + ["B"] * 10), "A", "B", mean, rng=np.random.default_rng(0)
    )
    assert gap == 0.0 and math.isnan(lo) and math.isnan(hi)
    rng = np.random.default_rng(5)
    pred = np.r_[rng.binomial(1, 0.3, 80), rng.binomial(1, 0.32, 60)].astype(float)
    group = np.array(["A"] * 80 + ["B"] * 60)
    gap, lo, hi = _gap_bootstrap_ci(
        pred, group, "A", "B", mean, n_iter=400, rng=np.random.default_rng(9)
    )
    r = np.random.default_rng(9)
    a, b = pred[:80], pred[80:]
    signed = []
    for _ in range(400):
        ai = a[r.integers(0, 80, size=80)]
        bi = b[r.integers(0, 60, size=60)]
        signed.append(ai.mean() - bi.mean())
    s_lo, s_hi = np.quantile(signed, [0.025, 0.975])
    assert gap == pytest.approx(abs(a.mean() - b.mean()))
    if s_lo <= 0 <= s_hi:
        assert lo == 0.0 and hi == pytest.approx(max(-s_lo, s_hi))
    else:
        assert lo == pytest.approx(min(abs(s_lo), abs(s_hi)))
    assert lo <= gap <= hi


# --------------------------------------------------------------------------
# NonDeterminismAnalyzer.bootstrap_ci: FIXED (constant run refused; studentized mean)
# --------------------------------------------------------------------------


def _nd_draw(dist, n, statistic, truth):
    analyzer = NonDeterminismAnalyzer()

    def draw(rng, i):
        if dist == "normal":
            x = rng.normal(0.5, 0.1, n)
        elif dist == "lognormal":
            x = rng.lognormal(5.0, 0.5, n)
        else:
            x = rng.binomial(1, float(dist), n).astype(float)
        lo, hi = analyzer.bootstrap_ci(x, n_bootstrap=999, statistic=statistic, random_state=i)
        return lo, hi, truth

    return draw


LOGNORMAL_MEAN = math.exp(5.0 + 0.5**2 / 2)
LOGNORMAL_SD = math.sqrt((math.exp(0.5**2) - 1) * math.exp(2 * 5.0 + 0.5**2))


def test_nondeterminism_bootstrap_ci_refuses_a_constant_run():
    """THE PIN. 25 runs scored 0/1 (a refusal), true rate 0.05: 28% of samples
    hold no refusal at all, and their interval was (0.0, 0.0), which cannot
    contain 0.05. Coverage 0.715 over 400 samples, every miss one of those. Now
    (nan, nan), counted out here, and the intervals that are reported cover
    (0.997 over the 292 measured)."""
    reps = 400
    cov, measured = coverage(_nd_draw("0.05", 25, "mean", 0.05), reps, 57)
    assert 0.62 * reps < measured < 0.82 * reps, measured  # 0.95**25 = 0.28 refused
    assert cov > fast_floor(0.95, measured), cov


def test_control_nondeterminism_bootstrap_ci_measures_a_varying_run():
    analyzer = NonDeterminismAnalyzer()
    x = np.random.default_rng(58).normal(0.5, 0.1, 40)
    lo, hi = analyzer.bootstrap_ci(x, n_bootstrap=999, random_state=0)
    assert lo < x.mean() < hi
    assert hi - lo == pytest.approx(2 * Z95 * x.std() / math.sqrt(40), rel=0.15)
    with pytest.warns(RuntimeWarning, match="no sampling variation"):
        c = analyzer.bootstrap_ci(np.full(30, 0.5), random_state=0)
    assert all(math.isnan(v) for v in c)


def test_noise_floor_from_runs_says_why_a_constant_series_has_no_interval():
    """The caller: a constant series keeps its measured mean and profile, and its
    interval is None with the reason (Unmeasured is None with a reason), never
    [nan, nan] and never the zero-width [c, c] it used to be. Control: a series
    that varies keeps its interval."""
    runs = {
        "ref": ["The same answer."] * 25,
        "var": [("word " * (5 + k % 7)).strip() for k in range(25)],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = noise_floor_from_runs(runs, metrics=["response_length"], random_state=0)
    ref = out["variants"]["ref"]["metrics"]["response_length"]
    assert ref["mean_ci"] is None
    assert "same value" in ref["mean_ci_reason"]
    assert ref["profile"]["mean"] == pytest.approx(3.0)
    var = out["variants"]["var"]["metrics"]["response_length"]
    assert var["mean_ci"][0] < var["profile"]["mean"] < var["mean_ci"][1]
    assert "mean_ci_reason" not in var


@pytest.mark.slow
@pytest.mark.parametrize(
    "dist,n,statistic,truth",
    [
        ("normal", 25, "mean", 0.5),
        ("0.3", 25, "mean", 0.3),
        ("normal", 25, "median", 0.5),
    ],
)
def test_nondeterminism_bootstrap_ci_covers_full(dist, n, statistic, truth):
    # 25 runs is the recommended minimum for an LLM. Measured by this test with
    # the percentile interval: 0.9215 (just above the 0.920 floor: the percentile
    # interval of a mean of 25 is a little narrow), 0.9485, 0.945 (1,000
    # replicates for the median, whose resampling is the costliest). Since
    # 2026-11-30 the mean is studentized (0/1 runs: Jeffreys): 0.9415 and 0.9535
    # (Monte Carlo 95% intervals 0.930 to 0.951 and 0.943 to 0.962).
    reps = 1000 if statistic == "median" else 2000
    check(_nd_draw(dist, n, statistic, truth), reps, 59, 0.95, slow=True)


@pytest.mark.slow
def test_nondeterminism_bootstrap_ci_covers_a_spread():
    """Was the normal half of a strict xfail (B2c): the percentile interval of the SD
    of 25 normal runs covered 0.897 over these 600 samples, under the 0.937 floor.
    Fixed 2026-11-30 (round 2) with Bonett's (2006) kurtosis-based interval: 0.955
    (Monte Carlo 95% interval 0.935 to 0.969), every replicate measured, mean width
    0.0620 against 0.0501 (24% wider, because the percentile interval was too
    narrow)."""
    check(_nd_draw("normal", 25, "std", 0.1), 600, 60, 0.95, slow=True, min_measured=1.0)


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason=(
        "DOCUMENTED LIMITATION, stated in the bootstrap_ci docstring: the SD of 25 "
        "lognormal runs (sigma 0.5, excess kurtosis 5.9) is under-covered by every "
        "interval measured. On these 600 samples (2026-11-30, round 2): the percentile "
        "interval 0.720, BCa 0.800, the chi-square interval 0.785, Shoemaker's (2003) "
        "adjusted chi-square 0.843, a log-scale bootstrap-t with jackknife standard "
        "errors 0.892, Bonett's (2006) interval, now the unit's construction, 0.888 "
        "(Monte Carlo 95% 0.861 to 0.911), and Bonett's with the Joanes & Gill "
        "kurtosis estimator 0.892. Every interval for a spread rests on the kurtosis, "
        "and a sample of 25 from a heavy tail that misses is one whose sample kurtosis "
        "LOOKS light, so no data-driven adjustment can see it; the same holds for 25 "
        "exponential runs (Bonett 0.874) and 100 lognormal runs (0.898). Refusing 25 "
        "runs would also refuse the normal runs Bonett's interval covers (0.955, the "
        "test above)."
    ),
)
# DISCLOSED, not fixed (B2c, 2026-11-30): the spread interval warns on heavy-tailed runs
# with the 0.888 above. scripts/release_gate.py checks the link.
@pytest.mark.disclosed_limitation(
    "NonDeterminismAnalyzer.bootstrap_ci.heavy_tailed_spread",
    warning_test="test_coverage_limitation_warnings.py::test_spread_interval_warns_on_heavy_tailed_runs",
    control_test="test_coverage_limitation_warnings.py::test_spread_interval_is_silent_on_the_healthy_controls",
)
def test_nondeterminism_bootstrap_ci_of_a_heavy_tailed_spread_falls_short():
    check(_nd_draw("lognormal", 25, "std", LOGNORMAL_SD), 600, 60, 0.95, slow=True)


def test_nondeterminism_spread_interval_is_bonetts():
    """The construction, recomputed independently from Bonett (2006): the trimmed
    mean at 1 / (2 sqrt(n - 4)), the kurtosis about it, c = n / (n - z), and the
    interval for log(c s^2) mapped back to the SD. It does not resample, so the seed
    and n_bootstrap do not move it."""
    from scipy import stats as st

    analyzer = NonDeterminismAnalyzer()
    x = np.random.default_rng(64).lognormal(5.0, 0.5, 30)
    lo, hi = analyzer.bootstrap_ci(x, statistic="std", random_state=0)
    n, z = 30, st.norm.ppf(0.975)
    trim = st.trim_mean(x, 1 / (2 * math.sqrt(n - 4)))
    kurt = n * np.sum((x - trim) ** 4) / np.sum((x - x.mean()) ** 2) ** 2
    c = n / (n - z)
    se = c * math.sqrt((kurt - (n - 3) / n) / (n - 1))
    s2 = np.var(x, ddof=1)
    assert lo == pytest.approx(math.sqrt(c * s2 * math.exp(-z * se)), rel=1e-12)
    assert hi == pytest.approx(math.sqrt(c * s2 * math.exp(z * se)), rel=1e-12)
    assert lo < np.std(x, ddof=1) < hi
    assert analyzer.bootstrap_ci(
        x, statistic="std", n_bootstrap=50, random_state=9
    ) == pytest.approx((lo, hi), rel=1e-12)
    # A 90% interval sits inside the 95% one.
    lo90, hi90 = analyzer.bootstrap_ci(x, statistic="std", confidence=0.90)
    assert lo < lo90 < hi90 < hi


def test_nondeterminism_spread_of_01_runs_is_the_image_of_jeffreys():
    """A 0/1 run's SD is sqrt(p (1 - p)): its interval is the image of the Jeffreys
    interval for p under that function, which peaks at 0.5. Bonett's interval
    covered only 0.903 at 25 runs and a rate of 0.3."""
    from scipy import stats as st

    analyzer = NonDeterminismAnalyzer()
    f = lambda p: math.sqrt(p * (1 - p))  # noqa: E731
    for k, n in ((7, 25), (12, 25), (2, 40)):
        runs = np.array([1.0] * k + [0.0] * (n - k))
        lo, hi = analyzer.bootstrap_ci(runs, statistic="std")
        p_lo, p_hi = st.beta.ppf([0.025, 0.975], k + 0.5, n - k + 0.5)
        assert lo == pytest.approx(min(f(p_lo), f(p_hi)), rel=1e-9)
        expected_hi = 0.5 if p_lo <= 0.5 <= p_hi else max(f(p_lo), f(p_hi))
        assert hi == pytest.approx(expected_hi, rel=1e-9)


def test_nondeterminism_spread_interval_of_four_runs_is_not_estimated():
    """The trim of Bonett's interval is undefined below five runs: (nan, nan) with
    the reason, never the percentile interval of four values. Control: five runs
    get a finite interval."""
    analyzer = NonDeterminismAnalyzer()
    with pytest.warns(RuntimeWarning, match="at least 5"):
        lo, hi = analyzer.bootstrap_ci(np.array([0.4, 0.5, 0.55, 0.7]), statistic="std")
    assert math.isnan(lo) and math.isnan(hi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = analyzer.bootstrap_ci(np.array([0.4, 0.5, 0.55, 0.7, 0.6]), statistic="std")
    assert 0 < lo < hi and math.isfinite(hi)


@pytest.mark.parametrize("dist,n,truth", [("normal", 60, 0.1), ("0.3", 25, math.sqrt(0.21))])
def test_nondeterminism_spread_interval_covers_fast(dist, n, truth):
    # Closed forms, so a fast check: measured 0.925 and 0.975 over 400 samples.
    check(_nd_draw(dist, n, "std", truth), 400, 65, 0.95, slow=False)


@pytest.mark.slow
def test_nondeterminism_bootstrap_ci_covers_a_skewed_mean():
    """Was a strict xfail: the percentile interval of the mean of 25 lognormal runs
    (sigma 0.5, the skew of a response length) covered 0.9095 over these 2,000
    samples, below the 0.920 floor. Fixed 2026-11-30 with the studentized
    (bootstrap-t) interval: 0.9415 (Monte Carlo 95% interval 0.930 to 0.951), every
    replicate measured."""
    check(
        _nd_draw("lognormal", 25, "mean", LOGNORMAL_MEAN),
        2000,
        59,
        0.95,
        slow=True,
        min_measured=1.0,
    )


def test_nondeterminism_mean_interval_is_the_studentized_one():
    """The construction, recomputed independently: the same resample indices the
    unit draws (one generator, blocks of resamples), the studentized root, and its
    quantiles inverted around the mean. A 0/1 run gets the Jeffreys interval,
    recomputed from the Beta quantiles."""
    from scipy import stats as st

    analyzer = NonDeterminismAnalyzer()
    x = np.random.default_rng(63).lognormal(5.0, 0.5, 40)
    lo, hi = analyzer.bootstrap_ci(x, n_bootstrap=999, random_state=4)
    rng = np.random.default_rng(4)
    res = x[rng.integers(0, 40, size=(999, 40))]
    roots = (res.mean(1) - x.mean()) / (res.std(1, ddof=1) / math.sqrt(40))
    t_lo, t_hi = np.quantile(roots, [0.025, 0.975], method="nearest")
    se = x.std(ddof=1) / math.sqrt(40)
    assert lo == pytest.approx(x.mean() - t_hi * se, rel=1e-12)
    assert hi == pytest.approx(x.mean() - t_lo * se, rel=1e-12)
    # Skew goes to the right side: the upper arm is the longer one.
    assert hi - x.mean() > x.mean() - lo
    runs = np.array([1.0] * 7 + [0.0] * 18)
    jlo, jhi = analyzer.bootstrap_ci(runs, random_state=0)
    assert jlo == pytest.approx(st.beta.ppf(0.025, 7.5, 18.5), rel=1e-9)
    assert jhi == pytest.approx(st.beta.ppf(0.975, 7.5, 18.5), rel=1e-9)


def test_nondeterminism_mean_interval_refuses_a_nearly_constant_run():
    """23 of 25 runs at the same length: about one resample in eight repeats one
    value, the studentized root is infinite there, and no lower or upper bound
    exists. (nan, nan) with the reason, never an infinite bound and never the
    narrow percentile interval of a run that barely varied. Control: 15 of 25 at
    the same value still gets a finite interval around the mean."""
    analyzer = NonDeterminismAnalyzer()
    near = np.array([3.0] * 23 + [4.0, 5.0])
    with pytest.warns(RuntimeWarning, match="too close to constant"):
        lo, hi = analyzer.bootstrap_ci(near, n_bootstrap=999, random_state=0)
    assert math.isnan(lo) and math.isnan(hi)
    ok = np.array([3.0] * 15 + [4.0, 5.0, 6.0, 4.0, 5.0, 7.0, 3.5, 4.5, 5.5, 6.5])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = analyzer.bootstrap_ci(ok, n_bootstrap=999, random_state=0)
    assert lo < ok.mean() < hi and math.isfinite(lo) and math.isfinite(hi)


# --------------------------------------------------------------------------
# decomposition and root cause: no interval is not an interval that reaches zero
# --------------------------------------------------------------------------


def test_decomposition_names_why_the_gap_has_no_interval():
    """THE PIN for the wording. A focal group whose outcome is always 1 against a
    comparison group whose outcome is always 0: the gap is exactly 1.0 in every
    resample, no interval exists, and the share's reason said "the gap's
    interval reaches zero". So did too few resamples. Each cause now says its
    own name; a gap whose interval does reach zero keeps the old sentence."""
    rng = np.random.default_rng(61)
    g = np.array(["F"] * 200 + ["C"] * 200)
    x = rng.normal(size=400)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        constant = disparity_decomposition(
            np.r_[np.ones(200), np.zeros(200)],
            g,
            {"x": x},
            focal="F",
            comparison="C",
            n_bootstrap=99,
        )
        y = x + 0.5 * (g == "F") + rng.normal(size=400)
        few = disparity_decomposition(y, g, {"x": x}, focal="F", comparison="C", n_bootstrap=5)
        y0 = x + rng.normal(size=400)
        y0 = y0 - (y0[g == "F"].mean() - y0[g == "C"].mean()) * (g == "F")
        null = disparity_decomposition(y0, g, {"x": x}, focal="F", comparison="C", n_bootstrap=99)
    assert constant["gap"]["value"] == pytest.approx(1.0) and constant["gap"]["ci"] is None
    reason = constant["explained_share"]["reason"]
    assert "not estimated" in reason and "same gap" in reason and "reaches zero" not in reason
    reason = few["explained_share"]["reason"]
    assert "only 5 bootstrap" in reason and "reaches zero" not in reason
    assert null["gap"]["ci"][0] < 0 < null["gap"]["ci"][1]
    assert "reaches zero" in null["explained_share"]["reason"]


def test_root_cause_names_why_the_gap_has_no_interval():
    """Same defect one module over: fewer than 10 finite bootstrap draws gave no
    gap interval, and the comparison read 'no_gap_shown' with the sentence 'The
    interval of that gap reaches zero'. It is now 'gap_not_estimated', said."""
    rng = np.random.default_rng(62)
    n = 600
    g = np.where(np.arange(n) < n // 2, "A", "B")
    x1 = rng.normal(size=n)
    y = (x1 + rng.normal(size=n) > 0).astype(int)
    y = np.where((g == "B") & (rng.uniform(size=n) < 0.2), 1 - y, y)
    df = pd.DataFrame({"x1": x1, "group": g, "y": y})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = disparity_root_cause(
            df,
            label="y",
            protected_attribute="group",
            estimator=LogisticRegression(),
            flexible_estimator=DecisionTreeClassifier(max_depth=4, random_state=0),
            reference_group="A",
            n_bootstrap=5,
            n_seeds=1,
            random_state=0,
        )
    c = r["comparisons"][0]
    assert c["gap"]["ci"] is None and c["state"] == "gap_not_estimated"
    assert "reaches zero" not in c["plain"] and "No interval of that gap" in c["plain"]
    for part in c["parts"].values():
        assert "not estimated" in part["share"]["reason"]
