"""G2-07 fix wave: what the second examiner proved in vfairness.post_processing.calibration.

Every defect below was reproduced by running it on main before the fix. Each test
names what was measured and carries a healthy control, so a guard that refuses
everything cannot pass this file.

* ``CalibrationAnalyzer.get_recommendation`` dropped the analyzer's ``n_bins``.
* ``CalibrationFitResult.to_dict``: the null for an unmeasured fit metric was unpinned.
* ``calibration_curve(normalize=True)`` rescaled constant scores by 1e-10.
* ``ece_confidence_intervals`` gave a zero-width interval to a single-class bin.
* ``integrated_calibration_index`` stored 0.0 disparities with no groups and took
  any bandwidth; ``integrated_calibration_index_with_ci`` passed it through.
* ``multicalibration`` took ``min_cell=0``; ``multicalibration_with_ci`` dropped the
  uncovered-group disclosure and kept an upper bound over a subset.
* ``analyze_calibration_fairness_tradeoff`` labelled the middle sweep threshold 0.5
  and published a gap over some groups as the gap.
* ``calibration_vs_error_parity`` and ``impossibility_diagnostics`` kept a clean
  False over a subset.
* ``mitigation_pareto`` dropped a single-class or all-NaN numeric label column.
* ``recommend_calibration_strategy`` published a fixed fraction of the ECE as an
  expected improvement.
* ``plot_tradeoff_curve`` dropped the lower-bound caveat and labelled every
  current point 0.5.
* Out of batch: ``classification_fairness_report`` passed a multicalibration alpha
  over a subset, and ``maximum_calibration_error`` gave NaN for missing labels
  without the warning and count the ECE gives.
"""

from __future__ import annotations

import json
import math
import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics.report import classification_fairness_report
from vfairness.exceptions import ConfigurationError
from vfairness.post_processing.calibration import analyzer as A
from vfairness.post_processing.calibration import visualization as V
from vfairness.post_processing.calibration.methods import PlattScaling
from vfairness.post_processing.calibration.metrics import (
    _adaptive_n_bootstrap,
    calibration_curve,
    ece_confidence_intervals,
    expected_calibration_error,
    integrated_calibration_index,
    integrated_calibration_index_with_ci,
    maximum_calibration_error,
    multicalibration,
    multicalibration_with_ci,
)
from vfairness.post_processing.calibration.tradeoffs import (
    analyze_calibration_fairness_tradeoff,
    calibration_vs_error_parity,
    impossibility_diagnostics,
    mitigation_pareto,
    recommend_calibration_strategy,
)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(w.message) for w in caught]


def _hand_ece(y, p, n_bins):
    """Binned ECE on uniform bins, written out here (digitize on the inner edges)."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, edges[1:-1])
    return sum(abs(float(np.sum(y[idx == b] - p[idx == b]))) for b in range(n_bins)) / len(y)


# ── get_recommendation honours the analyzer's n_bins ─────────────────────────


def _an_frame():
    rng = np.random.default_rng(5)
    n = 400
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < p).astype(float)
    return y, p, np.array(["A"] * 200 + ["B"] * 200)


@pytest.mark.parametrize("n_bins", [3, 10, 20])
def test_the_recommendation_reads_the_ece_the_analyzer_measured(n_bins):
    """MEASURED BEFORE: built with n_bins=3 the report said ECE 0.0239 and "Well
    Calibrated: Yes" beside "Rationale: Overall ECE of 0.058 is moderate", the
    10-bin ECE; at n_bins=20 the report said 0.0737 and the rationale still 0.058."""
    y, p, g = _an_frame()
    report = _quiet(A.CalibrationAnalyzer(y, p, g, n_bins=n_bins).full_analysis)
    want = _hand_ece(y, p, n_bins)
    assert report.overall_metrics["ece"] == pytest.approx(want, abs=1e-12)
    rec = report.recommendation
    direct = _quiet(recommend_calibration_strategy, y, p, g, n_bins=n_bins)
    assert (rec.strategy, rec.priority) == (direct.strategy, direct.priority)
    ten_bin = _hand_ece(y, p, 10)
    if n_bins != 10:
        assert f"{ten_bin:.3f}" not in rec.rationale, rec.rationale
    if rec.strategy == "global_isotonic":
        # The control: where the rationale quotes the overall ECE it is this one.
        assert f"{want:.3f}" in rec.rationale, rec.rationale
    if want <= 0.05:
        assert rec.strategy == "monitor_only", rec


# ── CalibrationFitResult: an unmeasured fit metric is null in to_dict ─────────


def test_the_fit_result_writes_null_for_an_unmeasured_log_loss():
    """Platt on 60 rows of one constant score identifies no map: the object keeps
    log_loss NaN and the dict writes null with the key kept (strict JSON)."""
    rng = np.random.default_rng(2)
    y = (rng.uniform(size=60) < 0.5).astype(float)
    cal = _quiet(PlattScaling().fit, y, np.full(60, 0.5))
    assert math.isnan(cal.fit_result.fit_metrics["log_loss"])
    payload = cal.fit_result.to_dict()
    assert "log_loss" in payload["fit_metrics"]
    assert payload["fit_metrics"]["log_loss"] is None
    json.dumps(payload, allow_nan=False)


def test_control_a_healthy_fit_result_carries_its_measured_log_loss():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.95, 300)
    y = (rng.uniform(size=300) < p).astype(float)
    cal = _quiet(PlattScaling().fit, y, p)
    c = np.clip(cal.transform(p), 1e-15, 1 - 1e-15)
    want = -float(np.mean(y * np.log(c) + (1 - y) * np.log(1 - c)))
    got = cal.fit_result.to_dict()["fit_metrics"]["log_loss"]
    assert got == pytest.approx(want, rel=1e-6)
    assert 0.3 < got < 0.7


# ── calibration_curve: no rescale of a constant ──────────────────────────────


def test_normalize_refuses_scores_with_no_range():
    """MEASURED BEFORE: 100 rows at 0.6, 60 positive (perfectly calibrated), with
    normalize=True gave overall_ece 0.6 and prob_pred [0.0], no warning."""
    y = np.r_[np.ones(60), np.zeros(40)]
    with pytest.raises(ValueError, match="no rescale is defined"):
        calibration_curve(y, np.full(100, 0.6), normalize=True)
    # Control: the same scores binned as they are are measured, ECE 0.
    assert calibration_curve(y, np.full(100, 0.6)).overall_ece == pytest.approx(0.0, abs=1e-12)


def test_control_normalize_still_rescales_a_real_score_range():
    rng = np.random.default_rng(4)
    s = rng.uniform(0.2, 0.6, 200)
    y = (rng.uniform(size=200) < s).astype(float)
    got = calibration_curve(y, s, normalize=True).overall_ece
    rescaled = (s - s.min()) / (s.max() - s.min())
    assert got == pytest.approx(_hand_ece(y, rescaled, 10), abs=1e-6)


# ── ece_confidence_intervals: a single-class bin is bounded exactly ──────────


def _healthy_a(rng):
    pA = np.linspace(0.05, 0.95, 100)
    return (rng.uniform(size=100) < pA).astype(float), pA


def test_a_constant_score_single_class_group_gets_a_real_interval():
    """MEASURED BEFORE: B of 100 rows at 0.7, every label 1: ece 0.300, ci [0.300,
    0.300], ci_width 0.0, se 5.6e-17, unstable False. The bootstrap of a sample
    with no spread saw no uncertainty. One bin, so the root is 0 and the half-width
    is the Clopper-Pearson term alone: 1 - 0.025^(1/100)."""
    rng = np.random.default_rng(0)
    yA, pA = _healthy_a(rng)
    res = _quiet(
        ece_confidence_intervals,
        np.r_[yA, np.ones(100)],
        np.r_[pA, np.full(100, 0.7)],
        np.array(["A"] * 100 + ["B"] * 100),
        n_bootstrap=200,
    )
    b = res["B"]
    half = 1.0 - 0.025 ** (1.0 / 100)
    assert b["ece"] == pytest.approx(0.3, abs=1e-12)
    assert b["ci_lower"] == pytest.approx(0.3 - half, abs=1e-9)
    assert b["ci_upper"] == pytest.approx(0.3 + half, abs=1e-9)
    assert b["ci_width"] > 0.05 and b["unstable"] is True
    assert b["n_single_class_bins"] == 1


def test_the_interval_covers_in_the_regime_that_broke_it():
    """MEASURED BEFORE: B of 60 rows at 0.7 with a true event rate of 0.99 (true
    ECE 0.29): coverage 0.445 over 400 samples (0.552 of intervals zero-width).
    After: 0.998 (Monte Carlo SE 0.002) over the same 400. 40 samples here."""
    rng = np.random.default_rng(11)
    pA = np.linspace(0.05, 0.95, 60)
    cover = 0
    for r in range(40):
        yA = (rng.uniform(size=60) < pA).astype(float)
        yB = (rng.uniform(size=60) < 0.99).astype(float)
        res = _quiet(
            ece_confidence_intervals,
            np.r_[yA, yB],
            np.r_[pA, np.full(60, 0.7)],
            np.array(["A"] * 60 + ["B"] * 60),
            n_bootstrap=60,
            random_state=r,
        )["B"]
        cover += res["ci_lower"] <= 0.29 <= res["ci_upper"]
    assert cover >= 36, cover


def test_control_a_group_with_no_single_class_bin_keeps_its_bootstrap_interval():
    """The construction is unchanged where every bin holds both classes: the
    half-width is the 95% quantile of ||m* - m||_1, recomputed here by replaying the
    same resamples."""
    rng = np.random.default_rng(9)
    n = 600
    p = rng.uniform(0.0, 1.0, n)
    y = rng.binomial(1, p).astype(float)
    idx = np.minimum((p * 10).astype(int), 9)
    assert all(0 < y[idx == b].sum() < (idx == b).sum() for b in range(10))
    r = _quiet(
        ece_confidence_intervals, y, p, np.array(["a"] * n), n_bootstrap=300, random_state=5
    )["a"]
    assert r["n_single_class_bins"] == 0
    gaps = np.bincount(idx, weights=y - p, minlength=10) / n
    replay = np.random.default_rng(5)
    roots = []
    for _ in range(min(300, _adaptive_n_bootstrap(n))):
        s = replay.choice(np.arange(n), size=n, replace=True)
        roots.append(
            np.sum(np.abs(np.bincount(idx[s], weights=(y - p)[s], minlength=10) / n - gaps))
        )
    q = float(np.percentile(roots, 95.0))
    assert r["ece"] == pytest.approx(float(np.sum(np.abs(gaps))), abs=1e-12)
    assert r["ci_upper"] == pytest.approx(r["ece"] + q, abs=1e-12)
    assert r["ci_lower"] == pytest.approx(max(0.0, r["ece"] - q), abs=1e-12)


# ── integrated_calibration_index ─────────────────────────────────────────────


def _ici_frame():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 200)
    y = (rng.uniform(size=200) < p).astype(float)
    return y, p, np.array(["A"] * 100 + ["B"] * 100)


def test_no_protected_attribute_measures_no_disparity():
    """MEASURED BEFORE: to_dict() gave ici_disparity 0.0 and ici_disparity_debiased
    0.0, perfect parity, with no group comparison asked for."""
    y, p, g = _ici_frame()
    r = integrated_calibration_index(y, p)
    assert math.isnan(r.ici_disparity) and math.isnan(r.ici_disparity_debiased)
    d = r.to_dict()
    assert d["ici_disparity"] is None and d["ici_disparity_debiased"] is None
    assert d["has_significant_disparity"] is None
    json.dumps(d, allow_nan=False)
    # Control: the overall ICI is still measured, and with groups so is the gap.
    assert 0.0 < r.overall_ici < 0.2
    with_groups = _quiet(integrated_calibration_index, y, p, g)
    assert math.isfinite(with_groups.ici_disparity)
    assert with_groups.ici_disparity == pytest.approx(
        abs(with_groups.group_ici["A"] - with_groups.group_ici["B"]), abs=1e-12
    )


@pytest.mark.parametrize(
    "bandwidth", [0.0, 1e-6, 5e-4, 0.01, -0.1, float("nan"), float("inf"), True]
)
def test_a_bandwidth_the_smoother_cannot_use_is_refused(bandwidth):
    """MEASURED BEFORE: bandwidth 1e-6 gave overall_ici 0.5357 == mean(p), debiased
    {A: 0.0, B: 0.0} and has_significant_disparity False, silently (0.1 gives
    0.045 and True); -0.1 silently equalled 0.1; with_ci at 0.0 gave point 0.0."""
    y, p, g = _ici_frame()
    with pytest.raises(ConfigurationError, match="bandwidth"):
        integrated_calibration_index(y, p, g, bandwidth=bandwidth)
    with pytest.raises(ConfigurationError, match="bandwidth"):
        integrated_calibration_index_with_ci(y, p, g, bandwidth=bandwidth, n_bootstrap=20)


@pytest.mark.parametrize("bandwidth", [0.02, 0.05, 0.1])
def test_control_a_usable_bandwidth_matches_the_exact_smoother(bandwidth):
    y, p, _ = _ici_frame()
    r = integrated_calibration_index(y, p, bandwidth=bandwidth)
    K = np.exp(-0.5 * ((p[:, None] - p[None, :]) / bandwidth) ** 2)
    exact = float(np.mean(np.abs(p - np.clip(K @ y / K.sum(axis=1), 0, 1))))
    assert r.bandwidth == bandwidth
    assert r.overall_ici == pytest.approx(exact, abs=0.002)


# ── multicalibration ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("min_cell", [0, -1, 2.5, True])
def test_a_cell_floor_below_one_label_is_refused(min_cell):
    """MEASURED BEFORE: every label NaN, min_cell=0 gave alpha 0.0, group_max
    {A: 0.0, B: 0.0}, is_multicalibrated True; B unlabelled, min_cell=0 gave B 0.0
    and uncovered_groups []."""
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 200)
    g = np.array(["A"] * 100 + ["B"] * 100)
    with pytest.raises((ValueError, TypeError), match="min_cell"):
        _quiet(multicalibration, np.full(200, np.nan), p, g, min_cell=min_cell)


def test_control_min_cell_one_measures_what_is_labelled():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 200)
    y = (rng.uniform(size=200) < p).astype(float)
    y[100:] = np.nan
    g = np.array(["A"] * 100 + ["B"] * 100)
    r = _quiet(multicalibration, y, p, g, min_cell=1)
    assert math.isnan(r.group_max["B"]) and r.uncovered_groups == ["B"]
    idx = np.clip(np.digitize(p[:100], np.linspace(0, 1, 11)[1:-1]), 0, 9)
    want = max(
        abs(float(np.mean(y[:100][idx == b])) - float(np.mean(p[:100][idx == b])))
        for b in range(10)
        if (idx == b).any()
    )
    assert r.group_max["A"] == pytest.approx(want, abs=1e-12)


def _mc_frame(with_d=True, d_labelled=False):
    rng = np.random.default_rng(1)
    n = 3000
    pa = rng.uniform(0.0, 1.0, 2 * n)
    ya = (rng.uniform(size=2 * n) < pa).astype(float)
    if not with_d:
        return ya, pa, np.array(["a"] * n + ["b"] * n)
    pdd = np.r_[np.full(20, 0.1), np.full(20, 0.9)]
    if d_labelled:
        ydd = np.r_[np.ones(20), np.zeros(20)]
    else:
        ydd = np.r_[np.ones(9), [np.nan] * 11, np.zeros(9), [np.nan] * 11]
    return np.r_[ya, ydd], np.r_[pa, pdd], np.array(["a"] * n + ["b"] * n + ["d"] * 40)


def test_the_interval_names_the_uncovered_group_and_bounds_nothing_above():
    """MEASURED BEFORE (two calibrated groups of 20,000 beside d): point 0.0048, CI
    [0.0, 0.0149] under the 0.03 seal, metadata without d, while multicalibration
    said is_multicalibrated None; with d's labels alpha is 0.9."""
    y, p, g = _mc_frame()
    base = _quiet(multicalibration, y, p, g, n_bins=2)
    assert base.uncovered_groups == ["d"] and base.is_multicalibrated is None
    r = _quiet(multicalibration_with_ci, y, p, g, n_bins=2, n_bootstrap=100, random_state=0)
    assert r.metadata["uncovered_groups"] == ["d"]
    assert "upper_bound_withheld" in r.metadata
    assert math.isnan(r.upper_bound)
    assert r.point_estimate == pytest.approx(base.alpha, abs=1e-12)
    assert 0.0 <= r.lower_bound <= r.point_estimate
    labelled = _quiet(multicalibration, *_mc_frame(d_labelled=True), n_bins=2)
    assert labelled.alpha == pytest.approx(0.9, abs=1e-12)


def test_control_a_fully_covered_audit_keeps_its_interval():
    y, p, g = _mc_frame(with_d=False)
    r = _quiet(multicalibration_with_ci, y, p, g, n_bins=2, n_bootstrap=100, random_state=0)
    assert r.metadata["uncovered_groups"] == []
    assert "upper_bound_withheld" not in r.metadata
    assert math.isfinite(r.upper_bound) and r.upper_bound >= r.point_estimate >= r.lower_bound


# ── analyze_calibration_fairness_tradeoff ────────────────────────────────────


def _shifted_frame():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 400)
    y = (rng.uniform(size=400) < p).astype(float)
    p[200:] = np.clip(p[200:] + 0.2, 0, 1)
    return y, p, np.array(["A"] * 200 + ["B"] * 200)


def _fpr_gap(y, p, g, t, groups):
    rates = [float(np.mean(p[(g == k) & (y == 0)] >= t)) for k in groups]
    return max(rates) - min(rates)


def test_the_current_point_is_measured_at_half_whatever_is_swept():
    """MEASURED BEFORE: thresholds [0.2, 0.3, 0.4] gave current_point.threshold 0.5
    with fairness_violation 0.2168, the value at 0.3; the model at 0.5 has 0.2325."""
    y, p, g = _shifted_frame()
    r = _quiet(analyze_calibration_fairness_tradeoff, y, p, g, thresholds=[0.2, 0.3, 0.4])
    want = _fpr_gap(y, p, g, 0.5, ["A", "B"])
    assert r.current_point.threshold == 0.5
    assert r.current_point.fairness_violation == pytest.approx(want, abs=1e-12)
    assert r.current_point.fairness_violation != pytest.approx(
        r.metrics_at_thresholds[0.3]["fairness_violation"], abs=1e-6
    )
    assert r.to_dict()["current_point"]["threshold"] == 0.5
    # Control: with 0.5 in the default sweep the point IS that sweep entry.
    full = _quiet(analyze_calibration_fairness_tradeoff, y, p, g)
    assert full.current_point.fairness_violation == pytest.approx(
        full.metrics_at_thresholds[0.5]["fairness_violation"], abs=1e-12
    )
    assert full.current_point.fairness_violation == pytest.approx(want, abs=1e-12)


def _three_groups_c_thin():
    yA = np.zeros(200)
    yA[:100] = 1
    yB = yA.copy()
    pA = np.full(200, 0.5)
    pB = np.full(200, 0.5)
    yC = np.ones(40)
    yC[0] = 0
    pC = np.full(40, 0.9)
    return np.r_[yA, yB, yC], np.r_[pA, pB, pC], np.array(["A"] * 200 + ["B"] * 200 + ["C"] * 40)


def test_a_gap_over_some_groups_is_not_the_gap_and_not_a_frontier_point():
    """MEASURED BEFORE: A and B matched, C held one negative label: fairness_violation
    0.0, the frontier [(0.0, True)], and no recommendation named C."""
    y, p, g = _three_groups_c_thin()
    r = _quiet(analyze_calibration_fairness_tradeoff, y, p, g, thresholds=[0.3, 0.5, 0.7])
    assert r.groups_without_measured_rate == ["C"]
    for t, m in r.metrics_at_thresholds.items():
        assert math.isnan(m["fairness_violation"]), (t, m)
        assert m["fairness_violation_over_measured_groups"] == pytest.approx(
            _fpr_gap(y, p, g, t, ["A", "B"]), abs=1e-12
        )
    assert r.pareto_points == []
    assert math.isnan(r.current_point.fairness_violation)
    assert any("NOT ASSESSED" in line and "C" in line for line in r.recommendations), (
        r.recommendations
    )


def test_control_every_group_measured_keeps_the_gap_and_the_frontier():
    y, p, g = _shifted_frame()
    r = _quiet(analyze_calibration_fairness_tradeoff, y, p, g)
    assert r.groups_without_measured_rate == []
    for t, m in r.metrics_at_thresholds.items():
        assert m["fairness_violation"] == pytest.approx(_fpr_gap(y, p, g, t, ["A", "B"]), abs=1e-12)
        assert m["fairness_violation_over_measured_groups"] == pytest.approx(
            m["fairness_violation"], abs=1e-12
        )
    assert r.pareto_points and all(pt.is_pareto_optimal is True for pt in r.pareto_points)


# ── calibration_vs_error_parity and impossibility_diagnostics over a subset ──


def _ab_equal_plus_c(c_rows=20, c_labelled=True):
    yA = np.zeros(200)
    yA[:100] = 1
    yB = yA.copy()
    pA = np.full(200, 0.5)
    pB = np.full(200, 0.5)
    yC = np.ones(c_rows) if c_labelled else np.full(c_rows, np.nan)
    pC = np.full(c_rows, 0.1)
    return (
        np.r_[yA, yB, yC],
        np.r_[pA, pB, pC],
        np.array(["A"] * 200 + ["B"] * 200 + ["C"] * c_rows),
    )


def test_no_conflict_over_a_subset_is_withheld():
    """MEASURED BEFORE: C (20 rows, all positive) excluded: conflict_exists False with
    not_assessed []; at min_group_size=10 base_rate_disparity 0.5 and True. A 40-row
    unlabelled C inside the gate gave False too."""
    small = _ab_equal_plus_c()
    r, msgs = _caught(calibration_vs_error_parity, *small)
    assert r["excluded_groups"] == ["C"] and r["conflict_exists"] is None
    assert any("could create one" in m for m in msgs), msgs
    assert _quiet(calibration_vs_error_parity, *small, min_group_size=10)["conflict_exists"] is True
    unlabelled = _quiet(calibration_vs_error_parity, *_ab_equal_plus_c(40, c_labelled=False))
    assert unlabelled["groups_without_measured_base_rate"] == ["C"]
    assert unlabelled["conflict_exists"] is None


def test_control_no_conflict_over_every_group_is_a_measured_false():
    y, p, g = _ab_equal_plus_c()
    keep = g != "C"
    r = _quiet(calibration_vs_error_parity, y[keep], p[keep], g[keep])
    assert r["excluded_groups"] == [] and r["base_rate_disparity"] == pytest.approx(0.0)
    assert r["conflict_exists"] is False


def test_impossibility_withholds_the_two_fields_beside_its_verdict():
    """MEASURED BEFORE: C excluded: base_rates_differ False and
    calibration_sacrifice_estimate 0.0; with C: True and 0.25."""
    y, p, g = _ab_equal_plus_c()
    r = _quiet(impossibility_diagnostics, y, p, g)
    assert r["excluded_groups"] == ["C"]
    assert r["base_rates_differ"] is None
    # None on every path since the G2 consolidation (2026-12-01): never estimated.
    assert r["calibration_sacrifice_estimate"] is None
    assert r["impossibility_applies"] is None
    full = _quiet(impossibility_diagnostics, y, p, g, min_group_size=10)
    assert full["base_rates_differ"] is True
    assert full["calibration_sacrifice_estimate"] is None
    keep = g != "C"
    clean = _quiet(impossibility_diagnostics, y[keep], p[keep], g[keep])
    assert clean["base_rates_differ"] is False
    assert clean["calibration_sacrifice_estimate"] is None


# ── mitigation_pareto reads a numeric label column it was given ──────────────


def _pareto_frame():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 400)
    p[200:] = np.clip(p[200:] + 0.2, 0, 1)
    y = (rng.uniform(size=400) < p).astype(float)
    return y, p, np.array(["A"] * 200 + ["B"] * 200)


def test_a_column_with_no_finite_label_is_counted_and_said():
    """MEASURED BEFORE: y all NaN gave labelAware False, nRowsUnlabelled 0 and no
    warning, the output identical to y_true=None."""
    _, p, g = _pareto_frame()
    r, msgs = _caught(mitigation_pareto, np.full(400, np.nan), p, g)
    assert r["available"] is True and r["labelAware"] is False
    assert r["nRowsUnlabelled"] == 400
    assert any("none of its 400 row(s) carries a finite label" in m for m in msgs), msgs
    assert "not against ground truth" in r["summary"]


def test_a_single_class_label_column_is_ground_truth():
    """MEASURED BEFORE: y all 1 gave labelAware False, no warning (accuracy measured
    against the baseline decision instead)."""
    _, p, g = _pareto_frame()
    r = _quiet(mitigation_pareto, np.ones(400), p, g)
    assert r["labelAware"] is True and r["nRowsUnlabelled"] == 0
    current = next(pt for pt in r["points"] if pt["current"])
    assert current["accuracy"] == pytest.approx(round(float(np.mean(p >= 0.5)), 4))


def test_control_two_class_and_absent_labels_are_unchanged():
    y, p, g = _pareto_frame()
    r = _quiet(mitigation_pareto, y, p, g)
    assert r["labelAware"] is True and r["nRowsUnlabelled"] == 0
    current = next(pt for pt in r["points"] if pt["current"])
    assert current["accuracy"] == pytest.approx(round(float(np.mean((p >= 0.5) == (y == 1))), 4))
    none, msgs = _caught(mitigation_pareto, None, p, g)
    assert none["labelAware"] is False and none["nRowsUnlabelled"] == 0
    assert not any("mitigation_pareto" in m for m in msgs), msgs
    assert "not against ground truth" not in none["summary"]


# ── recommend_calibration_strategy: no improvement nobody estimated ──────────


@pytest.mark.parametrize("context", ["general", "risk_assessment", "healthcare", "lending"])
def test_no_expected_improvement_is_published(context):
    """MEASURED BEFORE: general 0.0522 (= ece_disparity * 0.6), risk_assessment and
    lending 0.0609 (* 0.7), healthcare 0.0534 (overall_ece * 0.6); no calibrator is
    fitted anywhere."""
    y, p, g = _shifted_frame()
    rec = _quiet(recommend_calibration_strategy, y, p, g, context=context)
    assert rec.expected_improvement is None
    d = rec.to_dict()
    assert "expected_improvement" in d and d["expected_improvement"] is None
    # Control: the decision itself is still made, on the measured disparity.
    disparity = abs(
        _hand_ece(y[g == "A"], p[g == "A"], 10) - _hand_ece(y[g == "B"], p[g == "B"], 10)
    )
    assert disparity > 0.05
    assert rec.strategy.startswith("group_specific")


def test_the_report_summary_prints_no_expected_improvement():
    y, p, g = _shifted_frame()
    report = _quiet(A.CalibrationAnalyzer(y, p, g).full_analysis)
    text = report.summary()
    assert "Expected Improvement" not in text
    assert f"Strategy: {report.recommendation.strategy}" in text


# ── plot_tradeoff_curve carries the result's caveats ─────────────────────────


def test_the_chart_names_the_group_left_out_and_the_measured_threshold():
    """MEASURED BEFORE: severity moderate, severity_is_lower_bound True, uncovered
    [C]; the chart said "Trade-off Severity: MODERATE" and nothing named C."""
    rng = np.random.default_rng(7)
    pA = rng.uniform(0.2, 0.8, 200)
    pB = rng.uniform(0.2, 0.8, 200)
    yA = np.zeros(200)
    yA[:90] = 1
    yB = np.zeros(200)
    yB[:110] = 1
    P = np.r_[pA, pB, np.full(20, 0.5)]
    Y = np.r_[yA, yB, np.ones(20)]
    G = np.array(["A"] * 200 + ["B"] * 200 + ["C"] * 20)
    r = _quiet(analyze_calibration_fairness_tradeoff, Y, P, G)
    assert r.tradeoff_severity == "moderate" and r.severity_is_lower_bound
    ax = _quiet(V.plot_tradeoff_curve, r)
    text = " ".join(t.get_text() for t in ax.texts)
    assert "MODERATE" in text and "C" in text and "at least" in text, text
    # Control: every group compared, the box carries no caveat.
    keep = G != "C"
    clean = _quiet(analyze_calibration_fairness_tradeoff, Y[keep], P[keep], G[keep])
    ax2 = _quiet(V.plot_tradeoff_curve, clean)
    assert [t.get_text() for t in ax2.texts] == [
        f"Trade-off Severity: {clean.tradeoff_severity.upper()}"
    ]
    labels = [t.get_text() for t in ax2.get_legend().get_texts()]
    assert "Current (t=0.5)" in labels


def test_the_plotted_current_point_is_the_model_at_half():
    y, p, g = _shifted_frame()
    r = _quiet(analyze_calibration_fairness_tradeoff, y, p, g, thresholds=[0.2, 0.3, 0.4])
    ax = _quiet(V.plot_tradeoff_curve, r)
    current = ax.collections[-1].get_offsets()[0]
    assert float(current[1]) == pytest.approx(_fpr_gap(y, p, g, 0.5, ["A", "B"]), abs=1e-12)


# ── out of batch: the report and the MCE ─────────────────────────────────────


def _report_frame(with_thin_d=True):
    rng = np.random.default_rng(2)
    n = 20000
    p = rng.uniform(0.05, 0.95, 2 * n)
    y = (rng.uniform(size=2 * n) < p).astype(float)
    g = np.array(["a"] * n + ["b"] * n)
    if with_thin_d:
        # 40 rows over ten bins, four per bin: no (group x bin) cell reaches 10.
        pd_ = np.repeat(np.linspace(0.05, 0.95, 10), 4)
        yd = np.tile([1.0, 0.0, 0.0, 0.0], 10)
        p, y, g = np.r_[p, pd_], np.r_[y, yd], np.r_[g, ["d"] * 40]
    return y, (p >= 0.5).astype(int), g, p


def test_the_report_does_not_pass_a_multicalibration_alpha_over_a_subset():
    y, y_pred, g, p = _report_frame()
    base = _quiet(multicalibration, y, p, g)
    assert base.uncovered_groups == ["d"] and base.alpha < 0.03
    report = _quiet(classification_fairness_report, y, y_pred, g, p)
    passed = {e["metric"] for e in report["assessment"]["passed_metrics"]}
    assert "multicalibration" not in passed
    entry = next(
        e
        for e in report["assessment"]["not_assessable_metrics"]
        if e["metric"] == "multicalibration"
    )
    assert "d" in entry["reason"] and "subset" in entry["reason"], entry
    assert math.isnan(report["metrics"]["multicalibration"])


def test_control_a_fully_covered_report_passes_its_measured_alpha():
    y, y_pred, g, p = _report_frame(with_thin_d=False)
    report = _quiet(classification_fairness_report, y, y_pred, g, p)
    passed = {e["metric"]: e for e in report["assessment"]["passed_metrics"]}
    assert "multicalibration" in passed
    assert report["metrics"]["multicalibration"] == pytest.approx(
        _quiet(multicalibration, y, p, g).alpha, abs=1e-12
    )


def test_the_mce_says_why_it_is_nan_and_counts_the_missing_labels():
    rng = np.random.default_rng(6)
    p = rng.uniform(0.05, 0.95, 55)
    y = (rng.uniform(size=55) < p).astype(float)
    y[:5] = np.nan
    r, msgs = _caught(maximum_calibration_error, y, p)
    assert math.isnan(r.overall_value)
    assert r.metadata["n_missing_labels"] == 5
    assert any("maximum_calibration_error: 5 of 55 label(s) are missing" in m for m in msgs), msgs
    ece = _quiet(expected_calibration_error, y, p)
    assert ece.metadata["n_missing_labels"] == r.metadata["n_missing_labels"]


def test_control_a_labelled_mce_is_measured_with_no_warning():
    rng = np.random.default_rng(6)
    p = rng.uniform(0.05, 0.95, 200)
    y = (rng.uniform(size=200) < p).astype(float)
    r, msgs = _caught(maximum_calibration_error, y, p)
    idx = np.digitize(p, np.linspace(0, 1, 11)[1:-1])
    want = max(abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(10) if (idx == b).any())
    assert r.overall_value == pytest.approx(want, abs=1e-12)
    assert r.metadata["n_missing_labels"] == 0 and msgs == []
