"""G-19 follow-up: an interval for the max within-stratum rate gap that holds
its level where groups tie.

The conditional demographic disparity of the default definition is a sum of
per-stratum ranges, max minus min of the groups' rates. Its basic bootstrap
interval covered the planted within-stratum gap in about 0.905 of runs on the
planted grid; at parity its lower bound excluded zero in about one run in ten
with two groups and in about four runs in ten with three. The tie-aware
interval bounds each side separately and treats a stratum where groups may tie
by the directional derivative of the range.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness import conditional_demographic_disparity_with_ci as cdd_ci
from vfairness.evaluation.vfairness_metrics.classification import (
    conditional_demographic_disparity,
)
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import BiasDetector


def _frame(rng, n, gaps, groups=("A", "B", "C"), n_strata=4):
    a = rng.choice(np.array(groups, dtype=object), size=n)
    s = rng.integers(0, n_strata, size=n)
    base = 0.25 + 0.5 * s / (n_strata - 1)
    off = np.array([gaps.get(g, 0.0) for g in a])
    y = (rng.random(n) < base - off).astype(int)
    return y, a, s.astype(str)


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kw)


def test_three_groups_at_parity_the_interval_holds_its_level():
    """The basic interval excluded zero in 40 of these 80 runs."""
    reps, excluded = 80, 0
    for k in range(reps):
        y, a, s = _frame(np.random.default_rng(500 + k), 900, {})
        r = _quiet(cdd_ci, y, a, s, n_bootstrap=400, random_state=k)
        excluded += int(r.lower_bound > 0.0)
    assert excluded <= int(0.10 * reps), f"{excluded}/{reps} intervals excluded true parity"


def test_two_groups_at_parity_and_with_a_residual_gap_the_interval_covers():
    """Both sides: at parity (the basic interval covered 62 of 80) and at a
    0.10 gap in every stratum."""
    for gaps, truth in (({}, 0.0), ({"B": 0.10}, 0.10)):
        reps, covered = 80, 0
        for k in range(reps):
            y, a, s = _frame(np.random.default_rng(900 + k), 4000, gaps, groups=("A", "B"))
            r = _quiet(cdd_ci, y, a, s, n_bootstrap=400, random_state=k)
            covered += int(r.lower_bound <= truth <= r.upper_bound)
        assert covered >= int(0.88 * reps), f"gap {truth}: {covered}/{reps} covered"


def test_a_real_gap_is_still_found_and_the_interval_brackets_the_estimate():
    y, a, s = _frame(np.random.default_rng(7), 4000, {"B": 0.15}, groups=("A", "B"))
    r = _quiet(cdd_ci, y, a, s, n_bootstrap=500, random_state=1)
    assert r.lower_bound > 0.05
    assert r.lower_bound <= r.point_estimate <= r.upper_bound
    assert r.point_estimate == pytest.approx(0.15, abs=0.05)
    assert r.metadata["interval_construction"] == "tie_aware"
    assert r.metadata["strata_with_plausible_tie"] == 0
    assert r.is_significant


def test_the_point_estimate_is_the_unchanged_statistic():
    y, a, s = _frame(np.random.default_rng(11), 1200, {"C": 0.08})
    r = _quiet(cdd_ci, y, a, s, n_bootstrap=200, random_state=3)
    direct = _quiet(conditional_demographic_disparity, y, a, s)
    assert r.point_estimate == pytest.approx(direct, abs=1e-12)
    assert 0.0 <= r.lower_bound <= r.point_estimate <= r.upper_bound <= 1.0


def test_a_tie_widens_the_interval_where_the_basic_one_was_too_narrow():
    y, a, s = _frame(np.random.default_rng(13), 3000, {})
    tie = _quiet(cdd_ci, y, a, s, n_bootstrap=400, random_state=2)
    basic = _quiet(cdd_ci, y, a, s, n_bootstrap=400, random_state=2, method="basic")
    assert tie.metadata["strata_with_plausible_tie"] == 4
    assert basic.metadata["interval_construction"] == "basic_reverse_percentile"
    assert tie.lower_bound == pytest.approx(0.0, abs=1e-12)
    assert tie.upper_bound > basic.upper_bound - 0.01


def test_unrecorded_decisions_are_left_out_not_counted_as_rejections():
    y, a, s = _frame(np.random.default_rng(17), 2000, {"B": 0.1}, groups=("A", "B"))
    yf = y.astype(float)
    yf[::7] = np.nan
    r = _quiet(cdd_ci, yf, a, s, n_bootstrap=300, random_state=4)
    assert r.point_estimate == pytest.approx(
        _quiet(conditional_demographic_disparity, yf, a, s), abs=1e-12
    )
    kept = ~np.isnan(yf)
    ref = _quiet(cdd_ci, y[kept], a[kept], s[kept], n_bootstrap=300, random_state=4)
    assert r.point_estimate == pytest.approx(ref.point_estimate, abs=0.01)
    assert np.isfinite(r.lower_bound) and np.isfinite(r.upper_bound)
    assert r.upper_bound - r.lower_bound == pytest.approx(
        ref.upper_bound - ref.lower_bound, abs=0.03
    )


def test_no_assessable_stratum_gives_no_interval():
    y = np.array([1, 0] * 40)
    a = np.array(["A"] * 40 + ["B"] * 40, dtype=object)
    s = np.array(["x"] * 40 + ["y"] * 40, dtype=object)
    r = _quiet(cdd_ci, y, a, s, n_bootstrap=100, random_state=0)
    assert np.isnan(r.point_estimate)
    assert np.isnan(r.lower_bound) and np.isnan(r.upper_bound)
    assert not r.is_significant


def test_method_choices_and_the_signed_definition():
    y, a, s = _frame(np.random.default_rng(19), 1500, {"B": 0.1}, groups=("A", "B"))
    signed = _quiet(
        cdd_ci,
        y,
        a,
        s,
        n_bootstrap=200,
        random_state=0,
        definition="wachter_composition",
        focal_group="B",
    )
    assert signed.metadata["interval_construction"] == "basic_reverse_percentile"
    with pytest.raises(ConfigurationError):
        cdd_ci(
            y,
            a,
            s,
            method="tie_aware",
            definition="wachter_composition",
            focal_group="B",
        )
    with pytest.raises(ConfigurationError):
        cdd_ci(y, a, s, method="bca")
    with pytest.raises(ValueError):
        cdd_ci(y[:-1], a, s)


def test_the_spread_includes_the_variation_of_the_stratum_weights():
    """One stratum with a near-total gap, one with a small one: how many rows
    fall in each stratum varies between samples, and that moves the weighted
    sum. Without the weight term the interval's spread was 0.86 of the
    sampling spread; with it 0.98."""

    def frame(rng, n=2000):
        a = np.where(np.arange(n) % 2 == 0, "A", "B").astype(object)
        s = (rng.random(n) < 0.5).astype(int)
        p = np.where(s == 1, np.where(a == "A", 0.98, 0.02), np.where(a == "A", 0.6, 0.4))
        return (rng.random(n) < p).astype(int), a, s.astype(str)

    sampled = [
        _quiet(conditional_demographic_disparity, *frame(np.random.default_rng(k)))
        for k in range(300)
    ]
    spreads = [
        _quiet(
            cdd_ci, *frame(np.random.default_rng(10_000 + k)), n_bootstrap=400, random_state=k
        ).standard_error
        for k in range(60)
    ]
    ratio = float(np.median(spreads)) / float(np.std(sampled))
    assert 0.92 <= ratio <= 1.08, ratio


def test_the_detector_reads_the_tie_aware_interval_and_says_whether_it_excludes_zero():
    rng = np.random.default_rng(23)
    n = 4000
    g = np.where(np.arange(n) % 2 == 0, "A", "B").astype(object)
    high = rng.random(n) < np.where(g == "A", 0.7, 0.3)
    y = (rng.random(n) < np.where(high, 0.7, 0.3) - np.where(g == "B", 0.12, 0.0)).astype(int)
    df = pd.DataFrame({"group": g, "qualification": np.where(high, "H", "L"), "approved": y})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = BiasDetector(
            df,
            ["group"],
            label_column="approved",
            feature_columns=[],
            legitimate_factors=["qualification"],
        ).analyze_disparities()
    f = next(r for r in res if r.feature == "approved")
    (c,) = f.conditional_readings
    cd = c["conditional_disparity"]
    assert cd["method"] == "stratified_bootstrap_tie_aware"
    assert cd["ci_excludes_zero"] is True
    assert c["status"] == "remains"
    assert 0.0 < cd["ci"][0] <= cd["value"] <= cd["ci"][1]
