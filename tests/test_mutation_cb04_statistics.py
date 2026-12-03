"""Mutation-testing kills for the statistics module (CB-04, 2026-11-30).

Each test here was written against a mutant of
``evaluation/vfairness_metrics/_statistics.py`` (intervals, tests, multiple
testing corrections) that the existing suite let survive. The record of the run
is ``docs/audits/mutation-statistics.json``.

Expected values are recomputed independently (scipy, statsmodels-free closed
forms written out here, or a property every correct answer has), never copied
from the function's own output.
"""

import math
import sys
import warnings

import numpy as np
import pytest
from scipy.stats import chi2_contingency, fisher_exact

from vfairness.evaluation.vfairness_metrics._statistics import fisher_exact_test

# === fisher_exact_test without scipy =========================================
#
# The function imports scipy lazily and falls back to its own computation when
# that import fails. No test reached the fallback, so every mutant in it
# survived, and reaching it showed the defect the docstring records as fixed:
# for n > 200 the fallback still answered 1.0 whenever an expected cell was
# below 1, so [[1, 0], [100, 149]] (exact p about 0.40) read as the largest
# p-value there is. A test that cannot be run answers NaN in this module.


@pytest.fixture
def no_scipy_stats(monkeypatch):
    """Make ``from scipy.stats import ...`` raise ImportError inside the call."""
    monkeypatch.setitem(sys.modules, "scipy.stats", None)


_SMALL = [
    (3, 7, 9, 2),
    (10, 10, 2, 18),
    (5, 0, 0, 5),
    (0, 6, 7, 1),
    (12, 13, 11, 14),
    (40, 60, 70, 30),
]
# The references are computed here, at import, while scipy.stats is still there.
_SMALL_EXACT = {t: fisher_exact([[t[0], t[1]], [t[2], t[3]]])[1] for t in _SMALL}
_LARGE = [(60, 70, 40, 80), (150, 50, 100, 120), (90, 30, 70, 50), (60, 41, 40, 60)]
_LARGE_CHI2 = {
    t: chi2_contingency([[t[0], t[1]], [t[2], t[3]]], correction=False)[1] for t in _LARGE
}


@pytest.mark.parametrize("table", _SMALL)
def test_fallback_small_tables_match_the_exact_test(table, no_scipy_stats):
    with pytest.warns(UserWarning, match="scipy is not available"):
        got = fisher_exact_test(*table)
    assert got == pytest.approx(_SMALL_EXACT[table], rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("table", _LARGE)
def test_fallback_large_tables_match_the_uncorrected_chi_square(table, no_scipy_stats):
    # Above n = 200 the fallback is the uncorrected chi-square on one degree of
    # freedom (the last table has n = 201, where the exact p is 0.0073 and the
    # chi-square 0.0059). Its tail comes from an erf approximation good to about
    # 1.5e-7.
    with pytest.warns(UserWarning, match="scipy is not available"):
        got = fisher_exact_test(*table)
    assert got == pytest.approx(_LARGE_CHI2[table], abs=1e-6)


@pytest.mark.parametrize("table", [(1, 0, 100, 149), (0, 2, 120, 130)])
def test_fallback_sparse_large_table_is_could_not_check_not_one(table, no_scipy_stats):
    # An expected cell below 1 means the chi-square approximation cannot be
    # used. Nothing else is computed here, so the honest answer is NaN.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = fisher_exact_test(*table)
    assert math.isnan(got)
    assert any("expected" in str(w.message) and "could not check" in str(w.message) for w in caught)


# Smallest expected cell exactly 1.0 and 1.5: the approximation is allowed.
_EDGE = [(1, 9, 24, 216), (2, 13, 23, 212)]
_EDGE_CHI2 = {t: chi2_contingency([[t[0], t[1]], [t[2], t[3]]], correction=False)[1] for t in _EDGE}


@pytest.mark.parametrize("table", _EDGE)
def test_fallback_uses_the_chi_square_from_an_expected_cell_of_one(table, no_scipy_stats):
    with pytest.warns(UserWarning, match="scipy is not available"):
        got = fisher_exact_test(*table)
    assert got == pytest.approx(_EDGE_CHI2[table], abs=1e-6)


def test_fallback_p_values_stay_inside_the_unit_interval(no_scipy_stats):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # The observed table is the most probable one, so every table counts,
        # the exact sum is 1, and in floating point it lands a hair above it.
        assert fisher_exact_test(34, 35, 18, 18) <= 1.0
        # Far beyond the double range on the chi-square path: the floor, not 0.
        p = fisher_exact_test(150, 0, 0, 150)
    assert 0.0 < p <= 1e-300


def test_fallback_is_not_taken_when_scipy_is_present():
    # Healthy control: with scipy available the same sparse table gets the
    # exact p-value, not NaN.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = fisher_exact_test(1, 0, 100, 149)
    assert got == pytest.approx(fisher_exact([[1, 0], [100, 149]])[1], rel=1e-12)
    assert 0.3 < got < 0.5


# === the normal approximations used by the experimentation layer =============
#
# _norm_ppf (scipy's ndtri since 2026-12-01; it was Abramowitz-Stegun 26.2.23,
# error up to about 4.5e-4, so z at 97.5% read 1.96039) and _norm_cdf (through
# _erf, A-S 7.1.26, error up to about 1.5e-7) are checked against the standard
# library's exact normal distribution, on both tails.


@pytest.mark.parametrize("p", [1e-6, 0.001, 0.025, 0.1, 0.3, 0.49, 0.51, 0.7, 0.9, 0.975, 0.999])
def test_norm_ppf_tracks_the_exact_normal_quantile(p):
    from statistics import NormalDist

    from vfairness.evaluation.vfairness_metrics._statistics import _norm_ppf

    # Exact now, so the tolerance is rounding, not the old approximation's 5e-4.
    assert _norm_ppf(p) == pytest.approx(NormalDist().inv_cdf(p), abs=1e-9)


def test_norm_ppf_edges():
    from vfairness.evaluation.vfairness_metrics._statistics import _norm_ppf

    assert _norm_ppf(0.5) == 0.0
    assert _norm_ppf(0.0) == -math.inf
    assert _norm_ppf(-0.2) == -math.inf
    assert _norm_ppf(1.0) == math.inf
    assert _norm_ppf(1.3) == math.inf


@pytest.mark.parametrize("x", [-6.0, -3.1, -1.96, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 1.96, 3.1, 6.0])
def test_norm_cdf_tracks_the_exact_normal_cdf(x):
    from statistics import NormalDist

    from vfairness.evaluation.vfairness_metrics._statistics import _erf, _norm_cdf

    assert _norm_cdf(x) == pytest.approx(NormalDist().cdf(x), abs=2e-7)
    assert _erf(x) == pytest.approx(math.erf(x), abs=2e-7)


# === proportion_z_test: the zero standard-error branch =======================


def test_z_test_with_a_vanishing_standard_error_is_no_difference_and_says_so():
    from vfairness.evaluation.vfairness_metrics._statistics import proportion_z_test

    # Equal rates of 1e-9 in two groups of 1e12: the pooled rate is inside (0, 1)
    # but the standard error is about 4.5e-11, below the 1e-10 floor.
    with pytest.warns(UserWarning, match="indistinguishable from zero") as caught:
        p = proportion_z_test(1e-9, 10**12, 1e-9, 10**12)
    assert p == 1.0
    assert caught[0].filename == __file__
    # A standard error of 1.5e-10 is above the floor: the z statistic is defined
    # (0 for equal rates) and the p-value of 1 comes from it, with no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert proportion_z_test(1.125e-8, 10**12, 1.125e-8, 10**12) == pytest.approx(1.0)
    # Control: an ordinary comparison keeps its measured p-value, recomputed here
    # from the pooled two-proportion statistic.
    p1, n1, p2, n2 = 0.30, 400, 0.22, 380
    pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    z = abs(p1 - p2) / math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = proportion_z_test(p1, n1, p2, n2)
    assert got == pytest.approx(math.erfc(z / math.sqrt(2.0)), rel=1e-9)
    assert 0.0 < got < 0.05


# === the two-rate intervals at empty groups and at the far tail ==============


@pytest.mark.parametrize("empty", [1, 2])
def test_katz_ratio_with_an_empty_group_is_unavailable(empty):
    from vfairness.evaluation.vfairness_metrics._statistics import katz_ratio_ci

    counts = (0, 0, 4, 10) if empty == 1 else (3, 10, 0, 0)
    r = katz_ratio_ci(*counts)
    assert math.isnan(r.point_estimate) and math.isnan(r.lower_bound) and math.isnan(r.upper_bound)
    assert r.metadata["could_not_check"] is True
    assert f"group {empty} has 0 trials" in r.metadata["could_not_check_reason"]
    assert r.null_value == 1.0
    assert r.sample_size == counts[1] + counts[3]
    assert r.method == "katz_log"
    # No interval was estimated: could not check (leftovers wave, 2026-11-30).
    assert r.is_significant is None


@pytest.mark.parametrize("empty", [1, 2])
def test_newcombe_difference_with_an_empty_group_is_unavailable(empty):
    from vfairness.evaluation.vfairness_metrics._statistics import newcombe_difference_ci

    counts = (0, 0, 4, 10) if empty == 1 else (3, 10, 0, 0)
    r = newcombe_difference_ci(*counts)
    assert math.isnan(r.lower_bound) and math.isnan(r.upper_bound)
    assert r.metadata["could_not_check"] is True
    assert f"group {empty} has 0 trials" in r.metadata["could_not_check_reason"]
    assert r.null_value == 0.0
    assert r.sample_size == counts[1] + counts[3]
    # No interval was estimated: could not check (leftovers wave, 2026-11-30).
    assert r.is_significant is None


def test_newcombe_p_value_below_the_double_range_is_zero_not_one():
    from vfairness.evaluation.vfairness_metrics._statistics import newcombe_difference_ci

    # Every one of 10^13 against none of 10^13: the bound facing zero stays
    # above zero for every normal quantile up to 1e6, so the p-value is below
    # the smallest double. It must read as overwhelming evidence, never as 1.0.
    n = 10**13
    r = newcombe_difference_ci(n, n, 0, n)
    assert r.metadata["p_value"] == 0.0
    assert r.lower_bound > 0.99 and r.is_significant


# === wilson_score_interval ===================================================


@pytest.mark.parametrize("successes,trials", [(-1, 10), (-3, 0), (2, -1), (11, 4)])
def test_wilson_refuses_an_impossible_count_pair(successes, trials):
    from vfairness.evaluation.vfairness_metrics._statistics import wilson_score_interval
    from vfairness.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="not a valid count pair"):
        wilson_score_interval(successes, trials)


def test_wilson_on_no_trials_is_an_empty_named_result():
    from vfairness.evaluation.vfairness_metrics._statistics import wilson_score_interval

    r = wilson_score_interval(0, 0)
    assert math.isnan(r.point_estimate) and math.isnan(r.lower_bound) and math.isnan(r.upper_bound)
    assert r.sample_size == 0 and r.method == "wilson_score"


@pytest.mark.parametrize("successes,trials", [(1, 1), (0, 1), (1, 2)])
def test_wilson_measures_a_single_trial(successes, trials):
    from statistics import NormalDist

    from vfairness.evaluation.vfairness_metrics._statistics import wilson_score_interval

    r = wilson_score_interval(successes, trials, 0.95)
    # The closed form, written out independently.
    z = NormalDist().inv_cdf(0.975)
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2)) / (1 + z * z / trials)
    assert r.sample_size == trials and r.point_estimate == pytest.approx(p)
    assert r.lower_bound == pytest.approx(max(0.0, centre - half), abs=1e-12)
    assert r.upper_bound == pytest.approx(min(1.0, centre + half), abs=1e-12)


@pytest.mark.parametrize("level", [0.5, 0.8, 0.95, 0.99])
def test_wilson_upper_bound_never_leaves_the_unit_interval(level):
    from vfairness.evaluation.vfairness_metrics._statistics import wilson_score_interval

    # At successes == trials the closed form equals 1 analytically and lands a
    # hair above it in floating point for many n (2 of 2 at 50%, for one).
    for n in range(1, 120):
        r = wilson_score_interval(n, n, level)
        assert r.upper_bound <= 1.0, (n, r.upper_bound)
        assert 0.0 <= r.lower_bound < 1.0


# === the Newcombe core refuses an empty or impossible group ==================


@pytest.mark.parametrize("counts", [(0, 0, 1, 5), (1, 5, 0, 0), (-1, 5, 1, 5), (6, 5, 1, 5)])
def test_newcombe_core_refuses_an_empty_or_impossible_group(counts):
    from vfairness.evaluation.vfairness_metrics._statistics import _newcombe_hybrid_score_difference
    from vfairness.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="not a valid"):
        _newcombe_hybrid_score_difference(*counts)


@pytest.mark.parametrize("counts", [(1, 1, 0, 3), (0, 3, 1, 1), (1, 1, 1, 1)])
def test_newcombe_core_measures_groups_of_one(counts):
    from vfairness.evaluation.vfairness_metrics._statistics import _newcombe_hybrid_score_difference

    d, lo, hi, p = _newcombe_hybrid_score_difference(*counts)
    assert d == pytest.approx(counts[0] / counts[1] - counts[2] / counts[3])
    assert -1.0 <= lo <= d <= hi <= 1.0
    assert 0.0 <= p <= 1.0


# === StatisticalResult.is_significant on a half-computed interval ===========


def _result(lo, hi, null=0.0):
    from vfairness.evaluation.vfairness_metrics._statistics import IntervalType, StatisticalResult

    return StatisticalResult(
        point_estimate=0.3,
        lower_bound=lo,
        upper_bound=hi,
        interval_type=IntervalType.CONFIDENCE,
        null_value=null,
    )


@pytest.mark.parametrize(
    "lo,hi", [(float("nan"), 0.5), (0.2, float("nan")), (float("nan"), float("nan"))]
)
def test_an_interval_with_a_nan_bound_is_not_significant(lo, hi):
    # Neither significant nor not: could not check (leftovers wave, 2026-11-30).
    assert _result(lo, hi).is_significant is None


def test_a_nan_null_cannot_be_excluded():
    # Could not check, not False (leftovers wave, 2026-11-30).
    assert _result(0.2, 0.5, null=float("nan")).is_significant is None
    # Controls: a real null outside and inside the same interval.
    assert _result(0.2, 0.5, null=0.0).is_significant is True
    assert _result(0.2, 0.5, null=0.3).is_significant is False


# === the Newcombe p-value is the dual of the interval ========================


@pytest.mark.parametrize(
    "counts", [(50, 100, 48, 100), (30, 60, 20, 55), (7, 9, 2, 11), (120, 400, 80, 410)]
)
def test_newcombe_p_value_is_the_level_where_the_interval_reaches_zero(counts):
    from vfairness.evaluation.vfairness_metrics._statistics import newcombe_difference_ci

    r = newcombe_difference_ci(*counts)
    p = r.metadata["p_value"]
    assert 0.0 < p < 1.0
    # At confidence 1 - p the bound facing zero sits on zero (test inversion),
    # and a hair either side of that level it lies on either side of zero.
    at = newcombe_difference_ci(*counts, confidence_level=1.0 - p)
    facing = at.lower_bound if r.point_estimate > 0 else -at.upper_bound
    assert abs(facing) < 1e-7
    inside = newcombe_difference_ci(*counts, confidence_level=min(1.0 - p + 1e-4, 1 - 1e-12))
    outside = newcombe_difference_ci(*counts, confidence_level=max(1.0 - p - 1e-4, 1e-12))
    sign = 1 if r.point_estimate > 0 else -1
    assert sign * (inside.lower_bound if sign > 0 else inside.upper_bound) < 0
    assert sign * (outside.lower_bound if sign > 0 else outside.upper_bound) > 0


def test_newcombe_result_carries_its_counts_method_and_null():
    from vfairness.evaluation.vfairness_metrics._statistics import newcombe_difference_ci

    r = newcombe_difference_ci(30, 60, 20, 55)
    assert r.point_estimate == pytest.approx(30 / 60 - 20 / 55)
    assert r.sample_size == 115 and r.null_value == 0.0 and r.method == "newcombe_hybrid_score"
    md = r.metadata
    assert md["interval_method"] == "newcombe_hybrid_score"
    assert md["group1"] == [30, 60] and md["group2"] == [20, 55]
    assert md["reference"] == "Newcombe (1998), method 10"
    assert 0.0 < md["p_value"] < 1.0
    empty = newcombe_difference_ci(0, 0, 4, 10)
    assert (
        empty.method == "newcombe_hybrid_score"
        and empty.metadata["interval_method"] == "newcombe_hybrid_score"
    )


@pytest.mark.parametrize("fn_name", ["newcombe_difference_ci", "katz_ratio_ci"])
def test_a_one_trial_group_is_measured_not_refused(fn_name):
    from vfairness.evaluation.vfairness_metrics import _statistics as st

    fn = getattr(st, fn_name)
    for counts in [(1, 1, 3, 10), (3, 10, 1, 1)]:
        r = fn(*counts)
        assert "could_not_check" not in r.metadata, counts
        assert math.isfinite(r.lower_bound) and math.isfinite(r.upper_bound)


@pytest.mark.parametrize("fn_name", ["newcombe_difference_ci", "katz_ratio_ci"])
@pytest.mark.parametrize(
    "group,counts",
    [("1", (-1, 10, 2, 10)), ("1", (11, 10, 2, 10)), ("2", (2, 10, -1, 10)), ("2", (2, 10, 3, 2))],
)
def test_an_impossible_count_pair_is_refused_naming_the_function_and_group(fn_name, group, counts):
    from vfairness.evaluation.vfairness_metrics import _statistics as st
    from vfairness.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError) as info:
        getattr(st, fn_name)(*counts)
    assert str(info.value).startswith(f"{fn_name}: group {group} has successes=")


# === katz_ratio_ci ===========================================================


def test_katz_with_no_events_anywhere_is_unavailable():
    from vfairness.evaluation.vfairness_metrics._statistics import katz_ratio_ci

    r = katz_ratio_ci(0, 10, 0, 12)
    assert r.method == "katz_log" and r.metadata["interval_method"] == "katz_log"
    assert math.isnan(r.point_estimate) and math.isnan(r.lower_bound)
    assert (
        r.metadata["could_not_check"] is True
        and "both rates are 0" in r.metadata["could_not_check_reason"]
    )
    assert r.sample_size == 22 and r.null_value == 1.0


@pytest.mark.parametrize("counts", [(12, 40, 6, 50), (30, 60, 20, 55), (5, 9, 7, 20)])
def test_katz_matches_the_log_interval_written_out(counts):
    from statistics import NormalDist

    from vfairness.evaluation.vfairness_metrics._statistics import katz_ratio_ci

    x1, n1, x2, n2 = counts
    r = katz_ratio_ci(*counts)
    ratio = (x1 / n1) / (x2 / n2)
    se = math.sqrt(1 / x1 - 1 / n1 + 1 / x2 - 1 / n2)
    z = NormalDist().inv_cdf(0.975)
    assert r.point_estimate == pytest.approx(ratio)
    assert r.lower_bound == pytest.approx(ratio * math.exp(-z * se), rel=1e-12)
    assert r.upper_bound == pytest.approx(ratio * math.exp(z * se), rel=1e-12)
    assert r.method == "katz_log" and r.null_value == 1.0 and r.sample_size == n1 + n2
    assert (
        r.metadata["interval_method"] == "katz_log" and r.metadata["zero_cell_correction"] is False
    )
    assert r.metadata["group1"] == [x1, n1] and r.metadata["group2"] == [x2, n2]
    assert r.metadata["log_standard_error"] == pytest.approx(se, rel=1e-12)
    assert r.metadata["reference"] == "Katz, Baptista, Azen and Pike (1978)"


@pytest.mark.parametrize(
    "counts", [(3, 10, 10, 10), (10, 10, 3, 10), (0, 10, 4, 10), (4, 10, 0, 10)]
)
def test_katz_corrects_every_kind_of_zero_cell(counts):
    from vfairness.evaluation.vfairness_metrics._statistics import katz_ratio_ci

    r = katz_ratio_ci(*counts)
    assert r.metadata["zero_cell_correction"] is True
    assert "Haldane-Anscombe" in r.metadata["zero_cell_correction_note"]
    # The corrected interval has real width, never collapsed onto a point.
    assert 0.0 < r.lower_bound < r.upper_bound < math.inf


# === the multiple-testing corrections ========================================


def test_corrections_count_the_untested_and_attribute_the_warning_to_the_caller():
    from vfairness.evaluation.vfairness_metrics._statistics import (
        benjamini_hochberg_correction,
        benjamini_yekutieli_correction,
        bonferroni_correction,
    )

    for fn, name in [
        (bonferroni_correction, "bonferroni_correction"),
        (benjamini_hochberg_correction, "benjamini_hochberg_correction"),
        (benjamini_yekutieli_correction, "benjamini_yekutieli_correction"),
    ]:
        with pytest.warns(UserWarning) as caught:
            r = fn(np.array([0.01, np.nan, 0.5]))
        assert r.n_not_tested == 1 and list(r.tested_mask) == [True, False, True]
        msg = [w for w in caught if "not finite" in str(w.message)]
        assert msg and str(msg[0].message).startswith(f"{name}: 1 of 3 p-values")
        assert msg[0].filename == __file__


@pytest.mark.parametrize(
    "fn_name",
    ["bonferroni_correction", "benjamini_hochberg_correction", "benjamini_yekutieli_correction"],
)
def test_an_invalid_alpha_is_refused_in_the_function_own_name(fn_name):
    from vfairness.evaluation.vfairness_metrics import _statistics as st
    from vfairness.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError) as info:
        getattr(st, fn_name)(np.array([0.01, 0.2]), alpha=1.5)
    assert str(info.value).startswith(f"{fn_name}: alpha must be")


def test_adjusted_p_values_are_capped_at_one():
    from vfairness.evaluation.vfairness_metrics._statistics import (
        benjamini_hochberg_correction,
        bonferroni_correction,
    )

    p = np.array([0.6, 0.9, 0.7])
    assert np.all(bonferroni_correction(p).adjusted_p_values == 1.0)
    bh = benjamini_hochberg_correction(np.array([0.9, 0.95]))
    assert np.all(bh.adjusted_p_values <= 1.0)
    assert bh.adjusted_p_values.max() == pytest.approx(0.95)


def test_an_adjusted_p_exactly_at_alpha_is_not_rejected():
    from vfairness.evaluation.vfairness_metrics._statistics import (
        apply_multiple_testing_correction,
        benjamini_hochberg_correction,
        benjamini_yekutieli_correction,
        bonferroni_correction,
    )

    assert bonferroni_correction(np.array([0.025, 0.5])).rejection_mask.tolist() == [False, False]
    assert bonferroni_correction(np.array([0.0249, 0.5])).rejection_mask.tolist() == [True, False]
    assert benjamini_yekutieli_correction(np.array([0.05])).rejection_mask.tolist() == [False]
    # BH: 0.025 * 2 / 1 is exactly 0.05.
    bh = benjamini_hochberg_correction(np.array([0.025, 0.5]))
    assert bh.adjusted_p_values[0] == pytest.approx(0.05) and bh.rejection_mask.tolist() == [
        False,
        False,
    ]
    assert benjamini_yekutieli_correction(np.array([0.0499])).rejection_mask.tolist() == [True]
    none = apply_multiple_testing_correction(np.array([0.05, 0.0499]), method="none")
    assert none.rejection_mask.tolist() == [False, True]


def test_bh_on_an_all_untested_family_names_its_method():
    from vfairness.evaluation.vfairness_metrics._statistics import benjamini_hochberg_correction

    with pytest.warns(UserWarning):
        r = benjamini_hochberg_correction(np.array([np.nan, np.nan]))
    assert r.method == "benjamini_hochberg" and r.n_rejected == 0 and r.n_not_tested == 2


def _by_reference(p, alpha=0.05):
    """Benjamini-Yekutieli written out: min(1, min_{k >= i} m c(m) p_(k) / k)."""
    p = np.asarray(p, dtype=float)
    finite = np.isfinite(p)
    q = p[finite]
    m = len(q)
    c = sum(1.0 / k for k in range(1, m + 1))
    order = sorted(range(m), key=lambda i: q[i])
    adj = [0.0] * m
    for pos, i in enumerate(order):
        adj[i] = min(1.0, min(m * c * q[order[k]] / (k + 1) for k in range(pos, m)))
    out = np.full(len(p), np.nan)
    out[finite] = adj
    return out


@pytest.mark.parametrize(
    "p",
    [
        [0.001, 0.02, 0.03, 0.5],
        [0.04, 0.01, 0.04, 0.2, 0.0],
        [0.3],
        [0.001, np.nan, 0.002, 0.9, 1.0],
    ],
)
def test_by_matches_the_formula_written_out(p):
    from vfairness.evaluation.vfairness_metrics._statistics import benjamini_yekutieli_correction

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = benjamini_yekutieli_correction(np.array(p))
    ref = _by_reference(p)
    np.testing.assert_allclose(r.adjusted_p_values, ref, rtol=1e-12, equal_nan=True)
    assert r.rejection_mask.tolist() == [bool(np.isfinite(x) and x < 0.05) for x in ref]
    assert r.method == "benjamini_yekutieli" and r.significance_level == 0.05


@pytest.mark.parametrize("bad", [-0.01, 1.2, 1.5, 2.5])
def test_by_refuses_a_p_value_outside_the_unit_interval(bad):
    from vfairness.evaluation.vfairness_metrics._statistics import benjamini_yekutieli_correction
    from vfairness.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="must lie in"):
        benjamini_yekutieli_correction(np.array([0.01, bad]))


# === proportion_z_test boundaries and wording ================================


def test_z_test_runs_on_groups_of_two_and_refuses_a_group_of_one():
    from vfairness.evaluation.vfairness_metrics._statistics import proportion_z_test

    # 2 of 2 against 0 of 2: pooled 0.5, se 0.5, z 2.
    assert proportion_z_test(1.0, 2, 0.0, 2) == pytest.approx(
        math.erfc(2 / math.sqrt(2)), rel=1e-12
    )
    for args in [(1.0, 1, 0.0, 50), (1.0, 50, 0.0, 1)]:
        with pytest.warns(UserWarning, match="too small") as caught:
            assert math.isnan(proportion_z_test(*args))
        assert caught[0].filename == __file__


@pytest.mark.parametrize("rate,word", [(0.0, "a non-event"), (1.0, "an event")])
def test_z_test_on_identical_boundary_rates_says_which_boundary(rate, word):
    from vfairness.evaluation.vfairness_metrics._statistics import proportion_z_test

    with pytest.warns(UserWarning) as caught:
        assert proportion_z_test(rate, 30, rate, 40) == 1.0
    text = str(caught[0].message)
    assert f"every observation in both arms is {word}" in text
    assert caught[0].filename == __file__


def test_z_test_on_an_unmeasured_rate_warns_at_the_caller():
    from vfairness.evaluation.vfairness_metrics._statistics import proportion_z_test

    with pytest.warns(UserWarning, match="not measured") as caught:
        assert math.isnan(proportion_z_test(float("nan"), 10, 0.3, 10))
    assert caught[0].filename == __file__


# === apply_multiple_testing_correction =======================================


def test_the_default_correction_is_benjamini_hochberg_under_either_name():
    from vfairness.evaluation.vfairness_metrics._statistics import apply_multiple_testing_correction

    p = np.array([0.001, 0.02, 0.03, 0.5])
    default = apply_multiple_testing_correction(p)
    alias = apply_multiple_testing_correction(p, method="benjamini_hochberg")
    assert default.method == alias.method == "benjamini_hochberg"
    np.testing.assert_allclose(default.adjusted_p_values, alias.adjusted_p_values)


def test_apply_correction_refuses_and_warns_in_its_own_name():
    from vfairness.evaluation.vfairness_metrics._statistics import apply_multiple_testing_correction
    from vfairness.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError) as info:
        apply_multiple_testing_correction(np.array([0.01, 0.2]), alpha=0.0)
    assert str(info.value).startswith("apply_multiple_testing_correction: alpha must be")
    with pytest.warns(UserWarning) as caught:
        apply_multiple_testing_correction(np.array([0.01, np.nan]), method="none")
    assert str(caught[0].message).startswith("apply_multiple_testing_correction(none): 1 of 2")


# === fisher_exact_test with scipy present ====================================


@pytest.mark.parametrize("table", [(3, 3, 2, 5), (4, 1, 6, 6), (2, 7, 3, 3), (5, 5, 5, 5)])
def test_fisher_with_equal_cells_in_a_row_is_still_measured(table):
    a, b, c, d = table
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = fisher_exact_test(*table)
    assert got == pytest.approx(fisher_exact([[a, b], [c, d]])[1], rel=1e-12)


def test_fisher_names_every_empty_margin_and_warns_at_the_caller():
    with pytest.warns(UserWarning) as caught:
        assert math.isnan(fisher_exact_test(0, 0, 0, 5))
    text = str(caught[0].message)
    assert "the first row and the first column of the table is empty" in text
    assert caught[0].filename == __file__


@pytest.mark.parametrize(
    "table,named",
    [((5, 5, 0, 0), "second row"), ((0, 0, 5, 5), "first row"), ((0, 5, 0, 5), "first column")],
)
def test_fisher_names_the_empty_margin(table, named):
    with pytest.warns(UserWarning) as caught:
        assert math.isnan(fisher_exact_test(*table))
    assert f"the {named} of the table is empty" in str(caught[0].message)


def test_fisher_on_an_overwhelming_table_reports_the_floor_not_zero():
    p = fisher_exact_test(1000, 0, 0, 1000)
    assert 0.0 < p <= 1e-300


# === fisher_mid_p against an exact enumeration written out ===================


def _mid_p_reference(a, b, c, d):
    from math import comb

    n, row1, col1 = a + b + c + d, a + b, a + c
    lo, hi = max(0, row1 + col1 - n), min(row1, col1)

    def prob(x):
        return comb(col1, x) * comb(n - col1, row1 - x) / comb(n, row1)

    p_obs = prob(a)
    less = sum(prob(x) for x in range(lo, hi + 1) if prob(x) < p_obs * (1 - 1e-9))
    equal = sum(prob(x) for x in range(lo, hi + 1) if abs(prob(x) - p_obs) <= 1e-9 * p_obs)
    return less + 0.5 * equal


@pytest.mark.parametrize(
    "table",
    [
        (3, 2, 2, 3),  # symmetric: tied probabilities on both tails
        (5, 0, 1, 4),
        (0, 4, 3, 2),  # the observed table at the bottom of the support
        (6, 1, 1, 0),  # row1 + col1 > n, so the support starts above 0
        (3, 3, 1, 5),  # equal cells in the first row
        (2, 6, 4, 4),  # equal cells in the second row
        (1, 0, 0, 1),  # every margin is 1
        (7, 3, 2, 8),
    ],
)
def test_fisher_mid_p_matches_the_exact_enumeration(table):
    from vfairness.evaluation.vfairness_metrics._statistics import fisher_mid_p

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = fisher_mid_p(*table)
    assert got == pytest.approx(_mid_p_reference(*table), rel=1e-9)


def test_fisher_mid_p_empty_margin_is_nan_and_warns_at_the_caller():
    from vfairness.evaluation.vfairness_metrics._statistics import fisher_mid_p

    with pytest.warns(UserWarning, match="margin") as caught:
        assert math.isnan(fisher_mid_p(0, 0, 3, 4))
    assert caught[0].filename == __file__
