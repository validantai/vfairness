"""Do the library's tests reject a true null at the rate they state? (P4, CB-03)

Every simulation here draws data under a TRUE null (no difference between the
groups in the quantity the test is about) and counts how often the test calls it
significant at alpha 0.05: the empirical type I error. The multiple-testing
corrections are measured the same way, as the family-wise error rate
(Bonferroni) and the false discovery rate (Benjamini-Hochberg,
Benjamini-Yekutieli), with independent and with positively correlated p-values.

THE TOLERANCE BAND. With ``R`` replicates a rejection rate ``r`` has binomial
standard error ``sqrt(alpha (1 - alpha) / R)`` at the nominal rate. A test
FAILS when the measured rate exceeds ``alpha + 3 SE``: at three standard errors
that rejects the hypothesis that the real size is alpha or less. For the
false discovery rate, which is a mean of a bounded proportion rather than a
binomial count, the standard error is the replicates' own. A test that rejects
LESS often than alpha (Fisher's exact test, the conservative Yates-corrected
chi-square) is valid and is reported, not failed; its cost is power. The FULL
versions (marker ``slow``) use enough replicates that a test with double the
stated size (0.10) fails by more than five standard errors; the fast versions
in the normal suite use fewer and catch the gross failures.

A refusal (significance None, could-not-check) is neither a rejection nor an
acceptance: it is counted out, and each test asserts how many replicates were
measured, so refusing everything cannot pass.

Every seed is fixed. A regime with a documented shortfall and no clear fix is
``xfail(strict=True)`` with the measured value in its reason.
"""

from __future__ import annotations

import math
import warnings
from typing import Callable, Optional

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics._statistics import (
    apply_multiple_testing_correction,
    benjamini_hochberg_correction,
    benjamini_yekutieli_correction,
    bonferroni_correction,
    fisher_exact_test,
    fisher_mid_p,
    newcombe_difference_ci,
    proportion_z_test,
)
from vfairness.evaluation.vfairness_metrics.classification import (
    demographic_parity_difference_with_ci,
    disparate_impact_ratio_with_ci,
    equal_opportunity_difference_with_ci,
)
from vfairness.evaluation.vfairness_metrics.robustness import (
    comprehensive_fairness_test,
    contingency_test,
    permutation_test,
    permutation_test_demographic_parity,
    permutation_test_equal_opportunity,
)
from vfairness.evaluation.vfairness_metrics.robustness import (
    test_equalized_odds_chi_square as equalized_odds_chi_square,
)

ALPHA = 0.05
Trial = Callable[[np.random.Generator, int], Optional[bool]]


def ceiling(reps: int, alpha: float = ALPHA) -> float:
    return alpha + 3.0 * math.sqrt(alpha * (1.0 - alpha) / reps)


def rejection_rate(trial: Trial, reps: int, seed: int):
    """(rate over the measured replicates, number measured). ``trial`` returns
    True (rejected), False (not rejected) or None (could not check)."""
    rng = np.random.default_rng(seed)
    rejected = measured = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(reps):
            out = trial(rng, i)
            if out is None:
                continue
            measured += 1
            rejected += bool(out)
    return rejected / max(measured, 1), measured


def check_size(trial: Trial, reps: int, seed: int, min_measured: float = 0.9):
    rate, measured = rejection_rate(trial, reps, seed)
    assert measured >= min_measured * reps, (measured, reps)
    limit = ceiling(measured)
    assert rate <= limit, f"type I error {rate:.4f} over {measured} replicates, ceiling {limit:.4f}"
    return rate


def _labels(sizes):
    return np.concatenate([[f"g{i}"] * n for i, n in enumerate(sizes)])


def _null_classifier(rng, sizes, base, tpr=0.7, fpr=0.2):
    """Equal TPR and FPR in every group (the equal-opportunity and
    equalized-odds nulls), with each group's own base rate."""
    y_true = np.concatenate([rng.binomial(1, b, n) for b, n in zip(base, sizes)])
    y_pred = np.where(
        y_true == 1, rng.binomial(1, tpr, len(y_true)), rng.binomial(1, fpr, len(y_true))
    )
    return y_true, y_pred, _labels(sizes)


# --------------------------------------------------------------------------
# permutation tests
# --------------------------------------------------------------------------


def _dp_perm_trial(sizes, p):
    a = _labels(sizes)

    def trial(rng, i):
        r = permutation_test_demographic_parity(
            rng.binomial(1, p, len(a)), a, n_permutations=499, random_state=i
        )
        return r.significant_at_05

    return trial


@pytest.mark.parametrize("sizes,p", [([100, 100], 0.3), ([300, 30], 0.1)])
def test_permutation_test_demographic_parity_size_fast(sizes, p):
    check_size(_dp_perm_trial(sizes, p), 200, 30)


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,p", [([100, 100], 0.3), ([300, 30], 0.1), ([200, 100, 40], 0.2), ([30, 30], 0.5)]
)
def test_permutation_test_demographic_parity_size_full(sizes, p):
    # Measured by this test: 0.027, 0.030, 0.046, 0.033: exact, and conservative
    # through the discreteness of a 0/1 rate.
    check_size(_dp_perm_trial(sizes, p), 1000, 30)


def _eo_perm_trial(sizes, base, tpr):
    def trial(rng, i):
        yt, yp, a = _null_classifier(rng, sizes, base, tpr=tpr)
        return permutation_test_equal_opportunity(
            yt, yp, a, n_permutations=499, random_state=i
        ).significant_at_05

    return trial


def test_permutation_test_equal_opportunity_size_with_unequal_base_rates():
    """THE PIN. Equal TPR (0.7) in two groups of 500 whose base rates are 0.5
    and 0.05. The labels used to be shuffled over every row, which also
    reshuffled how many positives each group held: type I error 0.252 at a
    nominal 0.05 (1,000 replicates), 0.344 at base rates 0.5 and 0.03. Now the
    labels are permuted among the positive rows. 400 replicates put the ceiling
    at 0.083."""
    check_size(_eo_perm_trial([500, 500], [0.5, 0.05], 0.7), 400, 31)


def test_control_permutation_test_equal_opportunity_still_detects_a_real_gap():
    """Healthy control: a real TPR gap (0.9 against 0.6) under the same unequal
    base rates is still found."""
    rng = np.random.default_rng(2)
    sizes, base = [500, 500], [0.5, 0.2]
    y_true = np.concatenate([rng.binomial(1, b, n) for b, n in zip(base, sizes)])
    tpr = np.where(_labels(sizes) == "g0", 0.9, 0.6)
    y_pred = np.where(y_true == 1, rng.binomial(1, tpr), rng.binomial(1, 0.2, 1000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = permutation_test_equal_opportunity(
            y_true, y_pred, _labels(sizes), n_permutations=999, random_state=0
        )
    assert r.significant_at_05 is True
    assert r.p_value < 0.01


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,base,tpr",
    [
        ([300, 300], [0.5, 0.5], 0.7),
        ([500, 500], [0.5, 0.05], 0.7),
        ([500, 100], [0.5, 0.2], 0.6),
        ([600, 600], [0.5, 0.03], 0.5),
        ([300, 200, 60], [0.5, 0.3, 0.2], 0.6),
    ],
)
def test_permutation_test_equal_opportunity_size_full(sizes, base, tpr):
    # Before P4: 0.051, 0.252, 0.176, 0.344 (the 3-group regime not measured).
    check_size(_eo_perm_trial(sizes, base, tpr), 1000, 31)


def _comprehensive_trial(metric, sizes, base):
    def trial(rng, i):
        yt, yp, a = _null_classifier(rng, sizes, base)
        if metric == "predictive_parity":
            # Equal PPV with unequal selection rates: draw the label from the
            # prediction, at one PPV (0.6) and one NPV (0.8) for every group.
            sel = np.concatenate([rng.binomial(1, s, n) for s, n in zip(base, sizes)])
            yp = sel
            yt = np.where(sel == 1, rng.binomial(1, 0.6, len(sel)), rng.binomial(1, 0.2, len(sel)))
        res = comprehensive_fairness_test(
            yt, yp, a, metrics=[metric], n_permutations=199, random_state=i
        )
        return res["metric_tests"][metric]["significant_at_05"]

    return trial


@pytest.mark.parametrize("metric", ["equal_opportunity", "predictive_parity"])
def test_comprehensive_fairness_test_conditional_rates_hold_their_size(metric):
    """THE PIN for the same defect in the multi-metric entry point: the TPR gap
    and the PPV gap were permuted over every row. Measured before P4 on this
    exact regime and seed (two groups of 500, base or selection rates 0.5 and
    0.05, 300 replicates): type I error 0.297 for equal opportunity and 0.290
    for predictive parity, against a ceiling of 0.088."""
    check_size(_comprehensive_trial(metric, [500, 500], [0.5, 0.05]), 300, 32)


def test_permutation_tie_is_counted_as_at_least_as_extreme():
    """THE PIN for the floating-point tie (P4). Three groups of positive rows,
    3 / 3 / 100, TPRs 1, 1/3 and 1/2, so the observed gap is 2/3. A shuffled
    draw with gap 2/3 - 0 compares as 0.6666666666666666, the observed 1 - 1/3
    as 0.6666666666666667, and was counted as LESS extreme: p 0.127. The exact
    multivariate-hypergeometric tail, recomputed here, is 0.221."""
    y_true = np.zeros(206)
    y_pred = np.zeros(206)
    attr = np.array([0.0] * 53 + [1.0] * 53 + [2.0] * 100)
    y_true[0:3] = 1
    y_pred[0:3] = 1
    y_true[53:56] = 1
    y_pred[53] = 1
    y_true[106:206] = 1
    y_pred[106:156] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = permutation_test_equal_opportunity(
            y_true, y_pred, attr, n_permutations=4000, random_state=1
        )
    ones, zeros = 54, 52
    total = math.comb(106, 3) * math.comb(103, 3)
    exact = 0.0
    for a in range(4):
        for b in range(4):
            ways = math.comb(ones, a) * math.comb(zeros, 3 - a)
            ways *= math.comb(ones - a, b) * math.comb(zeros - (3 - a), 3 - b)
            rates = (a / 3, b / 3, (ones - a - b) / 100)
            if max(rates) - min(rates) >= 2 / 3 - 1e-12:
                exact += ways / total
    assert exact == pytest.approx(0.2213, abs=5e-4)
    # 4,000 draws: three standard errors at this p are 0.020.
    assert r.p_value == pytest.approx(exact, abs=0.02), (r.p_value, exact)


def _mean_diff(y, a):
    g = np.unique(a)
    return float(np.mean(y[a == g[0]]) - np.mean(y[a == g[1]])) if len(g) == 2 else float("nan")


def _studentized(y, a):
    g = np.unique(a)
    if len(g) < 2:
        return float("nan")
    x0, x1 = y[a == g[0]], y[a == g[1]]
    return float(
        (x0.mean() - x1.mean()) / math.sqrt(x0.var(ddof=1) / len(x0) + x1.var(ddof=1) / len(x1))
    )


def _continuous_trial(statistic, sizes, sds):
    a = _labels(sizes)

    def trial(rng, i):
        y = np.concatenate([rng.normal(0.0, s, n) for s, n in zip(sds, sizes)])
        return permutation_test(
            y, a, statistic, n_permutations=499, random_state=i
        ).significant_at_05

    return trial


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,sds", [([100, 100], [1, 1]), ([50, 50], [1, 3]), ([200, 20], [3, 1])]
)
def test_permutation_test_mean_difference_size_where_valid_full(sizes, sds):
    # Measured by this test: 0.047, 0.062, 0.000.
    check_size(_continuous_trial(_mean_diff, sizes, sds), 1000, 33)


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,sds",
    [([200, 20], [1, 3]), ([100, 100], [1, 1]), ([200, 20], [3, 1]), ([200, 50, 20], [1, 2, 3])],
)
def test_permutation_test_mean_difference_holds_its_size_under_unequal_variances(sizes, sds):
    """Was a strict xfail (B2c): a raw mean difference between a group of 200 (sd 1)
    and one of 20 (sd 3) with EQUAL means was rejected at 0.352 over these 1,000
    replicates, because a label shuffle tests identical distributions. The library's
    equal-means path, ``metric_func='mean_difference'``, permutes the studentized
    statistic (Welch for two groups, Chung & Romano 2013 for more). Measured by this
    test: 0.041, 0.047 (equal groups, the healthy control), 0.047 (spreads
    swapped), 0.055 (three groups)."""
    check_size(_continuous_trial("mean_difference", sizes, sds), 1000, 33)


@pytest.mark.slow
def test_permutation_test_mean_difference_keeps_the_welch_tests_power():
    """Power on a real difference, recomputed independently: on the same draws the
    studentized permutation test must reject about as often as Welch's t-test
    (scipy), and far more often than alpha. A mean shift of 1.5 in the group of 20
    with sd 3: measured 0.582 against Welch's 0.576 over 500 draws."""
    from scipy import stats as st

    a = _labels([200, 20])
    rng = np.random.default_rng(35)
    perm = welch = 0
    reps = 500
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(reps):
            y0, y1 = rng.normal(0.0, 1.0, 200), rng.normal(1.5, 3.0, 20)
            r = permutation_test(
                np.concatenate([y0, y1]), a, "mean_difference", n_permutations=499, random_state=i
            )
            perm += bool(r.significant_at_05)
            welch += bool(st.ttest_ind(y0, y1, equal_var=False).pvalue < 0.05)
    assert perm / reps > 0.45, perm / reps
    # Three binomial standard errors of a difference of two rates near 0.6.
    assert abs(perm - welch) / reps < 3 * math.sqrt(2 * 0.6 * 0.4 / reps), (perm, welch)


def test_permutation_test_states_the_null_it_tested():
    """A callable is tested for identical distributions and the result says so; the
    named statistic is tested for equal means and says that. The words travel in
    the record (to_dict) and on a refusal too."""
    rng = np.random.default_rng(36)
    y = np.concatenate([rng.normal(0, 1, 60), rng.normal(0, 3, 30)])
    a = _labels([60, 30])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = permutation_test(y, a, _mean_diff, n_permutations=199, random_state=0)
        known = permutation_test(y, a, "mean_difference", n_permutations=199, random_state=0)
        refused = permutation_test(y, np.array(["g0"] * 90), "mean_difference", n_permutations=199)
    assert raw.null_hypothesis.startswith("identical distributions")
    assert "mean_difference" in raw.null_hypothesis
    assert raw.method == "permutation"
    assert known.null_hypothesis.startswith("equal means")
    assert known.method == "permutation_studentized"
    assert known.to_dict()["null_hypothesis"] == known.null_hypothesis
    assert refused.significant_at_05 is None and math.isnan(refused.p_value)
    assert refused.null_hypothesis.startswith("equal means")
    # The rate wrappers keep the shuffle, which tests equal rates exactly for 0/1.
    dp = permutation_test_demographic_parity(
        rng.integers(0, 2, 90), a, n_permutations=199, random_state=0
    )
    assert "0/1 values" in dp.null_hypothesis


def test_permutation_test_mean_difference_statistic_is_the_welch_statistic():
    """The observed statistic, recomputed independently: scipy's Welch t for two
    groups, and the k-sample statistic sum w_i (m_i - m_w)^2, w_i = n_i / s_i^2,
    from its definition for three."""
    from scipy import stats as st

    rng = np.random.default_rng(37)
    x0, x1, x2 = rng.normal(0, 1, 40), rng.normal(0.3, 2, 25), rng.normal(-0.2, 0.5, 15)
    two = permutation_test(
        np.concatenate([x0, x1]),
        _labels([40, 25]),
        "mean_difference",
        n_permutations=199,
        random_state=1,
    )
    assert two.observed_statistic == pytest.approx(
        st.ttest_ind(x0, x1, equal_var=False).statistic, rel=1e-12
    )
    three = permutation_test(
        np.concatenate([x0, x1, x2]),
        _labels([40, 25, 15]),
        "mean_difference",
        n_permutations=199,
        random_state=1,
    )
    w = np.array([len(x) / np.var(x, ddof=1) for x in (x0, x1, x2)])
    m = np.array([x.mean() for x in (x0, x1, x2)])
    mw = (w * m).sum() / w.sum()
    assert three.observed_statistic == pytest.approx(float((w * (m - mw) ** 2).sum()), rel=1e-12)
    assert 0.0 < three.p_value <= 1.0


def test_permutation_test_mean_difference_refuses_what_it_cannot_test():
    y = np.random.default_rng(38).normal(0, 1, 90)
    with pytest.raises(ValueError, match="Unknown statistic"):
        permutation_test(y, _labels([60, 30]), "mean_diference")
    with pytest.raises(ValueError, match="no direction"):
        permutation_test(y, _labels([30, 30, 30]), "mean_difference", alternative="greater")
    with pytest.raises(ValueError, match="not numeric"):
        permutation_test(np.array(["a", "b"] * 45), _labels([60, 30]), "mean_difference")
    # One-sided with two groups keeps its direction (the first level minus the second).
    shifted = np.concatenate([y[:60] + 1.0, y[60:]])
    r = permutation_test(
        shifted,
        _labels([60, 30]),
        "mean_difference",
        alternative="greater",
        n_permutations=499,
        random_state=0,
    )
    assert r.observed_statistic > 0 and r.significant_at_05 is True


@pytest.mark.slow
def test_permutation_test_studentized_statistic_holds_its_size():
    """The remedy the docstring names, measured on the shape that fails above."""
    check_size(_continuous_trial(_studentized, [200, 20], [1, 3]), 1000, 33)


# --------------------------------------------------------------------------
# contingency tests: chi-square, Fisher, and the new Monte Carlo branch
# --------------------------------------------------------------------------


def _contingency_trial(sizes, p):
    a = _labels(sizes)

    def trial(rng, _i):
        return contingency_test(rng.binomial(1, p, len(a)), a).significant_at_05

    return trial


@pytest.mark.parametrize("sizes,p", [([100, 100], 0.3), ([40, 40], 0.05), ([30, 30, 30, 30], 0.1)])
def test_contingency_test_size_fast(sizes, p):
    check_size(_contingency_trial(sizes, p), 300, 34)


def test_sparse_wide_table_uses_the_permutation_reference():
    """THE PIN for the routing, deterministic: a 2x4 table with an expected
    count below 5 takes its p-value from the margins-fixed permutation, not
    the chi-square distribution."""
    a = _labels([2000, 30, 30, 30])
    y = np.zeros(len(a), dtype=int)
    y[:10] = 1
    y[2000] = 1
    y[2030] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = contingency_test(y, a)
    assert r.test_used == "chi_square_monte_carlo"
    assert r.p_value >= 1.0 / 2000
    healthy = contingency_test(np.random.default_rng(0).binomial(1, 0.3, 400), _labels([100] * 4))
    assert healthy.test_used == "chi_square"


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,p",
    [
        ([2000, 30, 30, 30], 0.005),  # 0.0908 with the chi-square reference
        ([500, 40, 40, 40], 0.01),  # 0.0715
        ([400, 300, 200, 60, 35, 30], 0.01),  # 0.0622
    ],
)
def test_sparse_wide_contingency_table_holds_its_size_full(sizes, p):
    """THE FULL PIN: these were above alpha with the chi-square reference
    distribution (6,000 tables each, measured before P4). 1,500 replicates put
    the ceiling at 0.067: the first two regimes exceed it on the old reference
    and go red when it is put back; the third (0.062 before) is above alpha but
    inside three standard errors at this count, so it is a control, not a pin.
    Measured by this test after the fix: 0.021, 0.037, 0.049."""
    check_size(_contingency_trial(sizes, p), 1500, 35)


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,p",
    [
        ([100, 100], 0.3),
        ([40, 40], 0.05),
        ([1000, 30], 0.03),
        ([30] * 6, 0.03),
        ([30, 30, 30, 30], 0.1),
    ],
)
def test_contingency_test_size_full(sizes, p):
    # Measured by this test: 0.034 (Yates), 0.0034 (Fisher), 0.026 (Fisher), 0.016
    # (permutation reference), 0.033.
    check_size(_contingency_trial(sizes, p), 1500, 34)


@pytest.mark.slow
@pytest.mark.parametrize(
    "sizes,base,tpr,fpr",
    [
        ([200, 200], [0.5, 0.5], 0.7, 0.2),
        ([300, 40], [0.3, 0.3], 0.6, 0.1),
        ([400, 300, 200, 60, 35, 30], [0.3] * 6, 0.5, 0.05),
    ],
)
@pytest.mark.parametrize("leg", ["tpr_test", "fpr_test"])
def test_equalized_odds_chi_square_size_full(sizes, base, tpr, fpr, leg):
    # Measured by this test: tpr 0.028, 0.029, 0.055; fpr 0.035, 0.033, 0.057.
    def trial(rng, _i):
        yt, yp, a = _null_classifier(rng, sizes, base, tpr=tpr, fpr=fpr)
        return equalized_odds_chi_square(yt, yp, a)[leg].significant_at_05

    check_size(trial, 1500, 36)


# --------------------------------------------------------------------------
# two-proportion tests
# --------------------------------------------------------------------------

TWO_GROUP_NULLS = [(100, 100, 0.3), (30, 30, 0.1), (30, 30, 0.5), (200, 30, 0.05), (1000, 50, 0.02)]


def _two_trial(n1, n2, p, test):
    def trial(rng, _i):
        x1, x2 = int(rng.binomial(n1, p)), int(rng.binomial(n2, p))
        if test == "z":
            pv = proportion_z_test(x1 / n1, n1, x2 / n2, n2)
        elif test == "fisher":
            pv = fisher_exact_test(x1, n1 - x1, x2, n2 - x2)
        elif test == "mid_p":
            pv = fisher_mid_p(x1, n1 - x1, x2, n2 - x2)
        else:
            pv = newcombe_difference_ci(x1, n1, x2, n2).metadata.get("p_value", float("nan"))
        return None if not math.isfinite(pv) else pv < ALPHA

    return trial


@pytest.mark.parametrize("test", ["z", "fisher", "mid_p", "newcombe"])
def test_two_proportion_tests_size_fast(test):
    check_size(_two_trial(30, 30, 0.1, test), 1000, 37)


@pytest.mark.slow
@pytest.mark.parametrize("n1,n2,p", TWO_GROUP_NULLS)
@pytest.mark.parametrize("test", ["z", "fisher", "mid_p", "newcombe"])
def test_two_proportion_tests_size_full(n1, n2, p, test):
    # Measured by this test, in TWO_GROUP_NULLS order: z 0.049/0.053/0.050/0.040/
    # 0.050, Fisher 0.034/0.009/0.026/0.028/0.026, mid-p 0.047/0.025/0.050/0.045/
    # 0.045, Newcombe's p 0.049/0.025/0.050/0.040/0.050.
    check_size(_two_trial(n1, n2, p, test), 5000, 37)


# --------------------------------------------------------------------------
# the significance flags of the main metrics
# --------------------------------------------------------------------------


def _flag_trial(fn, sizes, rate):
    def trial(rng, i):
        y_pred = rng.binomial(1, rate, sum(sizes))
        y_true = rng.integers(0, 2, sum(sizes))
        r = fn(y_true, y_pred, _labels(sizes), n_bootstrap=300, random_state=i)
        if not (math.isfinite(r.lower_bound) and math.isfinite(r.upper_bound)):
            return None
        return r.is_significant

    return trial


@pytest.mark.parametrize(
    "fn", [demographic_parity_difference_with_ci, disparate_impact_ratio_with_ci]
)
def test_metric_significance_flags_size_fast(fn):
    check_size(_flag_trial(fn, [200, 200], 0.3), 400, 38)


@pytest.mark.slow
@pytest.mark.parametrize(
    "fn",
    [
        demographic_parity_difference_with_ci,
        disparate_impact_ratio_with_ci,
        equal_opportunity_difference_with_ci,
    ],
)
@pytest.mark.parametrize(
    "sizes,rate",
    [([200, 200], 0.3), ([1000, 50], 0.3), ([30, 30], 0.1), ([400, 300, 200, 60, 35, 30], 0.1)],
)
def test_metric_significance_flags_size_full(fn, sizes, rate):
    # One minus the coverage at the null, which the coverage file measures:
    # 0.0505, 0.0475, 0.006, 0.038 for demographic parity.
    check_size(_flag_trial(fn, sizes, rate), 2000, 38)


# equalized_odds_difference_with_ci is not repeated here: at a true gap of 0 its
# is_significant is exactly "the interval misses 0", which
# test_statistical_validity_coverage.py measures at the null regimes of
# test_equalized_odds_difference_with_ci_covers_full (each replicate costs a
# bootstrap and a permutation gate). Measured there: coverage 0.960 and 0.957 at
# the two null regimes, so is_significant fired at 0.040 and 0.043.


# --------------------------------------------------------------------------
# multiple-testing corrections
# --------------------------------------------------------------------------


def _correlated_one_sided_p(rng, m, m0, rho, effect):
    """One-sided p-values of equicorrelated normals: positive regression
    dependence (PRDS), the dependence Benjamini and Yekutieli (2001) show BH
    still controls. The first m0 hypotheses are true nulls."""
    from scipy.stats import norm

    z = math.sqrt(rho) * rng.normal() + math.sqrt(1.0 - rho) * rng.normal(size=m)
    mu = np.zeros(m)
    mu[m0:] = effect
    return norm.sf(z + mu)


CORRECTIONS = {
    "bonferroni": lambda p: bonferroni_correction(p, ALPHA),
    "benjamini_hochberg": lambda p: benjamini_hochberg_correction(p, ALPHA),
    "benjamini_yekutieli": lambda p: benjamini_yekutieli_correction(p, ALPHA),
    "apply_bonferroni": lambda p: apply_multiple_testing_correction(p, "bonferroni", ALPHA),
    "apply_fdr": lambda p: apply_multiple_testing_correction(p, "fdr", ALPHA),
}

MT_REGIMES = [
    (10, 10, 0.0, 0.0),
    (10, 10, 0.5, 0.0),
    (20, 14, 0.0, 3.0),
    (20, 14, 0.5, 3.0),
    (50, 40, 0.8, 2.5),
    (5, 5, 0.9, 0.0),
]


def _error_rates(correction, m, m0, rho, effect, reps, seed):
    rng = np.random.default_rng(seed)
    fwe = np.zeros(reps)
    fdp = np.zeros(reps)
    for i in range(reps):
        rejected = CORRECTIONS[correction](
            _correlated_one_sided_p(rng, m, m0, rho, effect)
        ).rejection_mask
        v, r = int(rejected[:m0].sum()), int(rejected.sum())
        fwe[i] = v > 0
        fdp[i] = v / r if r else 0.0
    return fwe, fdp


def _assert_controls(correction, m, m0, rho, effect, reps):
    fwe, fdp = _error_rates(correction, m, m0, rho, effect, reps, 40)
    if correction in ("bonferroni", "apply_bonferroni"):
        assert fwe.mean() <= ceiling(reps), (fwe.mean(), ceiling(reps))
    else:
        # BH and BY control the FDR at (m0 / m) alpha under independence and
        # PRDS. A mean of a proportion in [0, 1]: its own standard error.
        bound = ALPHA * m0 / m
        se = fdp.std(ddof=1) / math.sqrt(reps)
        assert fdp.mean() <= bound + 3.0 * se, (fdp.mean(), bound, se)


@pytest.mark.parametrize("correction", sorted(CORRECTIONS))
@pytest.mark.parametrize("regime", [MT_REGIMES[1], MT_REGIMES[3]])
def test_multiple_testing_error_rate_fast(correction, regime):
    _assert_controls(correction, *regime, reps=1500)


@pytest.mark.slow
@pytest.mark.parametrize("correction", sorted(CORRECTIONS))
@pytest.mark.parametrize("regime", MT_REGIMES)
def test_multiple_testing_error_rate_full(correction, regime):
    # Measured by this test, in MT_REGIMES order: Bonferroni FWER 0.047, 0.039,
    # 0.040, 0.023, 0.013, 0.025; BH FDR 0.048, 0.043, 0.034 (bound 0.035), 0.032,
    # 0.032, 0.037; BY FDR 0.021, 0.017, 0.011, 0.009, 0.008, 0.015.
    _assert_controls(correction, *regime, reps=4000)
