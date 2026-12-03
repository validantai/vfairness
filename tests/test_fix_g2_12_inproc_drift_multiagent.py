"""G2-12 fix wave: what the second examiner proved in in_processing, drift and multi_agent.

Each test holds one finding of audit batch G2-12 beside a healthy control that is
still measured (recomputed here, never copied from the output):

    FairnessTrainingAnalyzer.evaluate_baseline   regression no longer cut at 0.5
    FairnessTrainingAnalyzer.get_explanation     explains the report it is passed
    baseline_comparison_summary                  inf, numpy scalars, group length
    DriftResult / MultiscaleDriftResult.to_dict  drift_detected null where no test ran
    StatisticalParityRegularizer                 most rows alone in their group
    MultiAgentRunHarness.as_emergent_inputs      NaN passes through, never 0.0
    AdversarialCollusionDetector.analyze         a group nobody measured is not a gap
    TemporalFairnessAnalyzer.update_daily_metrics  NaT refused by name
    betting_fairness_audit (and two siblings)    the refusal names the real keyword
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.in_processing.analyzer import (
    FairnessTrainingAnalyzer,
    baseline_comparison_summary,
)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# evaluate_baseline, task_type='regression'
# ---------------------------------------------------------------------------


def _regression_world(seed, mean_a, mean_b, n=240):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    s = np.array(["a"] * (n // 2) + ["b"] * (n - n // 2))
    y = np.where(s == "a", mean_a, mean_b) + 2.0 * X[:, 0] + rng.normal(0, 0.05, n)
    return X, y, s


@pytest.mark.parametrize(
    "seed, mean_a, mean_b, shift, constraint",
    [
        (0, 100.0, 0.6, 0.0, "demographic_parity"),
        (1, 5.0, 0.0, 1000.0, "demographic_parity"),
        (2, 0.2, 0.3, 0.0, "equalized_odds"),
        (3, -4.0, 7.5, -3.0, "equal_opportunity"),
    ],
)
def test_a_regression_baseline_is_not_cut_at_one_half(seed, mean_a, mean_b, shift, constraint):
    X, y, s = _regression_world(seed, mean_a, mean_b)
    y_pred = y + shift * (s == "a")
    analyzer = _quiet(
        FairnessTrainingAnalyzer, X, y, s, task_type="regression", fairness_constraint=constraint
    )
    with pytest.warns(UserWarning, match="constraint was NOT EVALUATED"):
        result = analyzer.evaluate_baseline(y_pred=y_pred)
    assert result.fairness_violation is None
    assert result.constraint_satisfied is None
    p = result.parameters
    assert p["constraint_evaluated"] is False
    assert ">= 0.5" in p["constraint_not_evaluated_reason"]
    assert p["constraint_type"] == constraint
    # The regression quantity that does exist, recomputed independently.
    mean_a_pred = float(y_pred[s == "a"].mean())
    mean_b_pred = float(y_pred[s == "b"].mean())
    assert p["regression_group_mean_predictions"] == {
        "a": pytest.approx(mean_a_pred),
        "b": pytest.approx(mean_b_pred),
    }
    assert p["regression_mean_prediction_gap"] == pytest.approx(abs(mean_a_pred - mean_b_pred))
    assert p["regression_gap_not_measured_reason"] == ""
    # The accuracy (R^2) is still measured.
    r2 = 1 - np.mean((y_pred - y) ** 2) / np.var(y)
    assert result.accuracy == pytest.approx(r2)


def test_a_regression_report_says_not_assessed_and_prints_the_measured_gap():
    X, y, s = _regression_world(0, 100.0, 0.6)
    analyzer = _quiet(FairnessTrainingAnalyzer, X, y, s, task_type="regression")
    # A model that predicts the target exactly: the group means of its
    # predictions are the group means of y.
    model = type("Echo", (), {"fit": lambda self, X_, y_: self, "predict": lambda self, X_: y})()
    report = _quiet(analyzer.full_analysis, base_estimator=model)
    bm = report.baseline_metrics
    assert bm["fairness_violation"] is None and bm["constraint_satisfied"] is None
    assert ">= 0.5" in bm["constraint_not_evaluated_reason"]
    gap = abs(float(y[s == "a"].mean()) - float(y[s == "b"].mean()))
    assert bm["regression_mean_prediction_gap"] == pytest.approx(gap)
    text = report.summary()
    assert "Constraint Satisfied: True" not in text
    assert "Constraint Satisfied: not assessed" in text
    assert f"Group Mean Prediction Gap: {gap:.4f}" in text
    json.dumps(report.to_dict(), allow_nan=False)


def test_a_regression_gap_over_an_unreadable_prediction_is_not_measured():
    X, y, s = _regression_world(4, 3.0, 1.0)
    y_pred = y.copy()
    y_pred[7] = np.nan
    analyzer = _quiet(FairnessTrainingAnalyzer, X, y, s, task_type="regression")
    result = _quiet(analyzer.evaluate_baseline, y_pred=y_pred)
    assert result.parameters["regression_mean_prediction_gap"] is None
    assert result.parameters["regression_group_mean_predictions"] is None
    assert "1 of 240" in result.parameters["regression_gap_not_measured_reason"]


def test_a_bounded_group_loss_with_its_own_loss_still_runs_on_a_regression():
    from vfairness.in_processing.constraints import BoundedGroupLossConstraint

    X, y, s = _regression_world(5, 2.0, 0.0)
    analyzer = _quiet(FairnessTrainingAnalyzer, X, y, s, task_type="regression")
    analyzer.constraint = BoundedGroupLossConstraint(
        tolerance=0.5, loss_fn=lambda p, t: float(np.mean((p - t) ** 2))
    )
    y_pred = y + 0.3 * (s == "a")
    result = _quiet(analyzer.evaluate_baseline, y_pred=y_pred)
    assert result.parameters["constraint_evaluated"] is True
    assert result.parameters["constraint_not_evaluated_reason"] == ""
    assert result.fairness_violation is not None and np.isfinite(result.fairness_violation)


def test_control_a_classification_baseline_is_still_measured():
    rng = np.random.default_rng(6)
    n = 240
    X = rng.normal(size=(n, 2))
    s = np.array(["a"] * 120 + ["b"] * 120)
    y = np.where(s == "a", rng.random(n) < 0.7, rng.random(n) < 0.3).astype(int)
    analyzer = _quiet(FairnessTrainingAnalyzer, X, y, s)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = analyzer.evaluate_baseline(y_pred=y)
    rate_a, rate_b = y[s == "a"].mean(), y[s == "b"].mean()
    assert result.parameters["constraint_evaluated"] is True
    # Demographic parity on 0/1 predictions: the spread of the group rates.
    assert result.fairness_violation == pytest.approx(abs(rate_a - rate_b))
    assert result.fairness_violation > 0.05
    assert result.parameters["regression_mean_prediction_gap"] is None
    assert result.parameters["constraint_not_evaluated_reason"] == ""


# ---------------------------------------------------------------------------
# get_explanation reads the report it is passed
# ---------------------------------------------------------------------------


def _gap_world(single_group):
    rng = np.random.default_rng(0)
    n = 400
    X = rng.random((n, 4))
    groups = np.array(["a"] * (n // 2) + ["b"] * (n - n // 2))
    y = np.where(groups == "a", rng.random(n) < 0.7, rng.random(n) < 0.2).astype(int)
    if single_group:
        groups = np.array(["a"] * n)
    return X, y, groups


def test_get_explanation_explains_the_report_it_is_given_not_its_own_data():
    one = _quiet(FairnessTrainingAnalyzer, *_gap_world(single_group=True))
    two = _quiet(FairnessTrainingAnalyzer, *_gap_world(single_group=False))
    report_one = _quiet(one.full_analysis)
    report_two = _quiet(two.full_analysis)
    assert report_one.fairness_analysis["base_rate_disparity"] is None
    assert report_two.fairness_analysis["base_rate_disparity"] > 0.1
    # The one-group analyzer explaining the two-group report says INVESTIGATE.
    text = str(_quiet(one.get_explanation, report_two))
    assert "INVESTIGATE: Examine causes of base rate disparity" in text
    assert "could not be computed" not in text
    # And the reverse: the two-group analyzer explaining the one-group report.
    text = str(_quiet(two.get_explanation, report_one))
    assert "MEASURE: The base rate disparity could not be computed on this data" in text
    assert "INVESTIGATE: Examine causes of base rate disparity" not in text


# ---------------------------------------------------------------------------
# baseline_comparison_summary
# ---------------------------------------------------------------------------

Y = np.array([0, 1] * 20)
S = np.array(["f"] * 20 + ["m"] * 20)


@pytest.mark.parametrize(
    "base_value, fair_value, side",
    [
        (float("inf"), 0.1, "baseline"),
        (0.3, float("inf"), "fair"),
        (float("-inf"), 0.1, "baseline"),
        (np.float32("inf"), np.float32(0.1), "baseline"),
    ],
)
def test_an_infinite_disparity_is_never_subtracted(base_value, fair_value, side):
    with pytest.warns(UserWarning, match="fairness_gain cannot be computed"):
        out = baseline_comparison_summary(
            Y,
            Y,
            Y,
            {"sex": S},
            {"accuracy": 0.9, "demographic_parity_difference": base_value},
            {"accuracy": 0.85, "demographic_parity_difference": fair_value},
        )
    assert out["fairness_improved"] is None
    assert np.isnan(out["fairness_gain"])
    assert "inf" not in out["verdict"].split("NOT ASSESSED")[0]
    assert "NOT ASSESSED" in out["verdict"]
    assert f"{side} demographic_parity_difference=" in out["verdict"]
    assert "not a measured magnitude" in out["verdict"]
    # The accuracy half is still measured.
    assert out["accuracy_cost"] == pytest.approx(0.05)


@pytest.mark.parametrize(
    "cast", [np.float32, np.float64, np.float16, float, lambda v: np.int64(round(v * 10))]
)
def test_numpy_scalar_disparities_are_measured(cast):
    before, after = cast(0.3), cast(0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = baseline_comparison_summary(
            Y,
            Y,
            Y,
            {"sex": S},
            {"accuracy": 0.9, "demographic_parity_difference": before},
            {"accuracy": 0.85, "demographic_parity_difference": after},
        )
    expected = abs(float(before)) - abs(float(after))
    assert out["fairness_gain"] == pytest.approx(expected, rel=1e-3)
    assert out["fairness_improved"] is True
    assert out["violation_metric"] == "demographic_parity_difference"


@pytest.mark.parametrize("n_labels", [30, 39, 41, 80])
def test_a_group_column_of_the_wrong_length_is_refused_not_an_empty_table(n_labels):
    sens = np.array((["f", "m"] * 50)[:n_labels])
    with pytest.warns(UserWarning, match="per-group accuracy table was NOT MEASURED"):
        out = baseline_comparison_summary(
            Y,
            Y,
            Y,
            {"sex": sens},
            {"accuracy": 0.9, "demographic_parity_difference": 0.3},
            {"accuracy": 0.85, "demographic_parity_difference": 0.1},
        )
    assert out["per_group_impact"] == []
    assert f"{n_labels} group label(s) for 40 test row(s)" in out["per_group_not_measured_reason"]
    # The overall comparison stands.
    assert out["fairness_gain"] == pytest.approx(0.2)
    assert out["accuracy_cost"] == pytest.approx(0.05)
    json.dumps(out, allow_nan=False)


def test_control_a_healthy_comparison_is_measured_exactly():
    rng = np.random.default_rng(9)
    y = rng.integers(0, 2, 60)
    s = np.array(["f"] * 30 + ["m"] * 30)
    base = np.where(rng.random(60) < 0.8, y, 1 - y)
    fair = np.where(rng.random(60) < 0.7, y, 1 - y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = baseline_comparison_summary(
            y,
            base,
            fair,
            {"sex": s},
            {"demographic_parity_difference": 0.25},
            {"demographic_parity_difference": 0.05},
        )
    assert out["per_group_not_measured_reason"] == ""
    assert out["fairness_gain"] == pytest.approx(0.2)
    assert out["accuracy_cost"] == pytest.approx(float(np.mean(base == y) - np.mean(fair == y)))
    for g in ("f", "m"):
        row = next(r for r in out["per_group_impact"] if r["group"] == g)
        m = s == g
        assert row["delta"] == pytest.approx(
            float(np.mean(fair[m] == y[m]) - np.mean(base[m] == y[m]))
        )


# ---------------------------------------------------------------------------
# DriftResult.to_dict and MultiscaleDriftResult.to_dict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_points", [0, 3, 10, 18])
def test_a_scale_no_test_ran_on_writes_drift_detected_null(n_points):
    from vfairness.operations.monitoring.drift import FairnessDriftDetector

    result = _quiet(
        FairnessDriftDetector().detect_drift_ks, pd.Series(np.arange(float(n_points))), metric="dp"
    )
    assert result.drift_detected is False  # the object keeps its bool field
    d = result.to_dict()
    assert "drift_detected" in d and d["drift_detected"] is None
    assert d["comparison_ran"] is False
    json.dumps(d, allow_nan=False)


def test_a_refused_scale_nested_in_a_multiscale_result_is_null_too():
    from datetime import datetime

    from vfairness.operations.monitoring.drift import (
        FairnessDriftDetector,
        MultiscaleDriftResult,
    )

    det = FairnessDriftDetector()
    rng = np.random.default_rng(2)
    measured = _quiet(
        det.detect_drift_ks,
        pd.Series(np.r_[rng.normal(0, 0.1, 100), rng.normal(2, 0.1, 100)]),
        metric="dp",
    )
    refused = _quiet(det.detect_drift_ks, pd.Series(np.arange(10.0)), metric="dp", scale="detail_1")
    ms = MultiscaleDriftResult(
        metric="dp",
        timestamp=datetime(2026, 12, 1),
        scales={"full_signal": measured, "detail_1": refused},
        overall_drift_score=measured.drift_score,
        drift_detected=True,
    )
    d = ms.to_dict()
    assert d["scales"]["detail_1"]["drift_detected"] is None
    assert d["scales"]["full_signal"]["drift_detected"] is True
    assert d["drift_detected"] is True
    json.dumps(d, allow_nan=False)


@pytest.mark.parametrize("shift, expected", [(2.0, True), (0.0, False)])
def test_control_a_scale_that_ran_keeps_its_verdict_in_the_dict(shift, expected):
    from vfairness.operations.monitoring.drift import FairnessDriftDetector

    rng = np.random.default_rng(3)
    series = pd.Series(np.r_[rng.normal(0, 0.1, 100), rng.normal(shift, 0.1, 100)])
    result = _quiet(FairnessDriftDetector().detect_drift_ks, series, metric="dp")
    d = result.to_dict()
    assert d["comparison_ran"] is True
    assert d["drift_detected"] is expected
    assert d["mean_shift"] == pytest.approx(
        float(series[100:].mean() - series[:100].mean()), abs=1e-5
    )


# ---------------------------------------------------------------------------
# StatisticalParityRegularizer: most rows alone in their group
# ---------------------------------------------------------------------------


def _spr(pred, attr, **kw):
    from vfairness.in_processing.regularizers.fairness_regularizers import (
        StatisticalParityRegularizer,
    )

    return StatisticalParityRegularizer(strength=1.0, **kw)(pred, attr, return_metrics=True)


def test_the_auditors_case_no_longer_reports_the_prediction_spread_as_a_parity_gap():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    pred = torch.rand(100, generator=gen)
    attr = torch.arange(100.0)
    attr[1] = 0  # one group of two rows beside 98 one-row groups
    # The false dependence, measured: the mean over groups of |group mean -
    # overall| is close to the mean absolute deviation of the predictions.
    p = pred.numpy().astype(float)
    a = attr.numpy()
    groups = np.unique(a)
    false_dependence = float(np.mean([abs(p[a == g].mean() - p.mean()) for g in groups]))
    mad = float(np.mean(np.abs(p - p.mean())))
    assert false_dependence == pytest.approx(mad, rel=0.05)
    assert false_dependence > 0.2
    # G2-R2 (2026-12-01): the minimum group size is the noise-floor size, at
    # least 2 (tests/test_fix_g2r2_b1_units.py); the state was renamed with it.
    with pytest.warns(UserWarning, match="held at least"):
        penalty, metrics = _spr(pred, attr)
    assert metrics.measured is False
    assert np.isnan(metrics.dependence_measure)
    assert metrics.metadata["not_assessed"] == "most_rows_in_groups_below_the_minimum_size"
    assert metrics.metadata["min_group_size"] >= 2
    assert metrics.metadata["n_rows_in_groups_of_the_minimum_size"] in (0, 2)
    assert float(penalty.item()) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "codes",
    [
        [0, 0, 1, 2, 3, 4, 5, 6],
        [0, 0, 0, 1, 2, 3, 4, 5, 6],
        [0, 0, 1, 1, 2, 3, 4, 5, 6, 7],
    ],
)
def test_groups_too_small_to_estimate_dependence_are_refused(codes):
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(len(codes))
    pred = torch.rand(len(codes), generator=gen)
    with pytest.warns(UserWarning, match="held at least"):
        _penalty, metrics = _spr(pred, torch.tensor(codes, dtype=torch.float32))
    assert metrics.measured is False
    assert np.isnan(metrics.dependence_measure)


def test_the_unconditional_fallback_of_the_conditional_regularizer_refuses_too():
    torch = pytest.importorskip("torch")
    from vfairness.in_processing.regularizers.fairness_regularizers import (
        ConditionalIndependenceRegularizer,
    )

    pred = torch.rand(8, generator=torch.Generator().manual_seed(1))
    attr = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6], dtype=torch.float32)
    _penalty, metrics = _quiet(
        ConditionalIndependenceRegularizer(strength=1.0), pred, attr, return_metrics=True
    )
    assert metrics.measured is False
    assert metrics.metadata["fallback"] == "statistical_parity_no_y_true"


@pytest.mark.parametrize(
    "sizes, reduction",
    # G2-R2: groups of 3 and 2 are below the noise-floor size on these
    # predictions, so the 'max' and 'sum' controls use groups of 30 and 25.
    [
        ([50, 50], "mean"),
        ([48, 50, 1, 1], "mean"),
        ([30, 30, 30, 1, 1, 1], "max"),
        ([25, 25, 1], "sum"),
    ],
)
def test_control_real_groups_beside_a_few_rare_ones_are_still_measured(sizes, reduction):
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(sum(sizes))
    attr = torch.tensor(np.repeat(np.arange(len(sizes)), sizes), dtype=torch.float32)
    pred = torch.rand(sum(sizes), generator=gen) + 0.3 * (attr == 0)
    # G2-R audit, 2026-12-01: the real groups are measured and the one-row groups
    # are left out of the gap, with a warning only when there are some.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _penalty, metrics = _spr(pred, attr, reduction=reduction)
    assert any("LEFT OUT" in str(w.message) for w in caught) == (1 in sizes)
    p, a = pred.numpy().astype(float), attr.numpy()
    kept = [g for g, n in zip(np.unique(a), sizes) if n >= 2]
    rows = np.isin(a, kept)
    gaps = [abs(p[a == g].mean() - p[rows].mean()) for g in kept]
    expected = {"mean": np.mean, "max": np.max, "sum": np.sum}[reduction](gaps)
    assert metrics.measured is True
    assert metrics.dependence_measure == pytest.approx(float(expected), rel=1e-5)
    assert metrics.metadata["n_groups_with_one_row"] == sum(1 for n in sizes if n == 1)


# ---------------------------------------------------------------------------
# MultiAgentRunHarness.as_emergent_inputs
# ---------------------------------------------------------------------------


def test_as_emergent_inputs_passes_unmeasured_outputs_through_never_as_zero():
    from vfairness.multi_agent import EmergentBiasDetector, MultiAgentRunHarness

    harness = MultiAgentRunHarness()
    for i in range(40):
        g = i % 2
        harness.record_sample(
            g,
            {"a": 0.6 if g == 0 else float("nan"), "b": 0.4 + 0.01 * i},
            0.7 if g == 0 else float("nan"),
        )
    components, system, groups = harness.as_emergent_inputs()
    assert int(np.isnan(system).sum()) == 20
    assert np.all(np.isnan(system[groups == 1]))
    assert int(np.isnan(components["a"]).sum()) == 20
    assert not np.isnan(components["b"]).any()
    assert np.count_nonzero(system == 0.0) == 0
    assert np.count_nonzero(components["a"] == 0.0) == 0
    result = _quiet(EmergentBiasDetector().analyze, components, system, groups)
    assert result.is_emergent is None


def test_control_as_emergent_inputs_returns_measured_outputs_as_recorded():
    from vfairness.multi_agent import MultiAgentRunHarness

    harness = MultiAgentRunHarness()
    for i in range(10):
        harness.record_sample(i % 2, {"a": 0.1 * i}, 0.05 * i)
    components, system, groups = harness.as_emergent_inputs()
    assert system == pytest.approx([0.05 * i for i in range(10)])
    assert components["a"] == pytest.approx([0.1 * i for i in range(10)])
    assert groups.tolist() == [i % 2 for i in range(10)]


# ---------------------------------------------------------------------------
# AdversarialCollusionDetector.analyze: a group nobody measured
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nan_group", [0, 1])
@pytest.mark.parametrize("share", [1.0, 0.25])
def test_a_group_whose_outputs_are_unmeasured_is_could_not_check(nan_group, share):
    from vfairness.multi_agent import AdversarialCollusionDetector

    g = np.array([0] * 40 + [1] * 40)
    pre = {"a": np.full(80, 0.5), "b": np.full(80, 0.5)}
    post = {k: np.where(g == 0, 0.9, 0.1) for k in pre}
    hit = np.flatnonzero(g == nan_group)[: int(40 * share)]
    for k in post:
        post[k] = post[k].astype(float)
        post[k][hit] = np.nan
    with pytest.warns(UserWarning, match="not finite, so no permutation test was run"):
        result = AdversarialCollusionDetector(n_permutations=100).analyze(pre, post, g)
    assert result.is_collusion is None
    assert result.is_significant is None
    assert np.isnan(result.p_value)
    assert np.isnan(result.collusion_score)


def test_control_a_measured_amplification_is_still_found():
    from vfairness.multi_agent import AdversarialCollusionDetector

    g = np.array([0] * 40 + [1] * 40)
    pre = {"a": np.full(80, 0.5), "b": np.full(80, 0.5)}
    post = {k: np.where(g == 0, 0.9, 0.1) for k in pre}
    result = _quiet(AdversarialCollusionDetector(n_permutations=100).analyze, pre, post, g)
    assert result.collusion_score == pytest.approx(0.8)
    assert result.is_collusion is True


# ---------------------------------------------------------------------------
# TemporalFairnessAnalyzer.update_daily_metrics: NaT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("date", [pd.NaT, None, np.datetime64("NaT")])
def test_a_row_with_no_date_is_refused_by_name(date):
    from vfairness.operations.monitoring.tracker import TemporalFairnessAnalyzer

    analyzer = TemporalFairnessAnalyzer()
    with pytest.raises(ValueError, match="is not a date"):
        analyzer.update_daily_metrics(date, {"dp": 0.1})


def test_control_a_dated_row_is_stored_on_its_day():
    from vfairness.operations.monitoring.tracker import TemporalFairnessAnalyzer

    analyzer = TemporalFairnessAnalyzer()
    analyzer.update_daily_metrics(pd.Timestamp("2026-03-01 15:30"), {"dp": 0.1})
    stored = analyzer._daily_metrics
    assert stored["date"].tolist() == [pd.Timestamp("2026-03-01")]
    assert stored["dp"].tolist() == pytest.approx([0.1])


# ---------------------------------------------------------------------------
# The refusal names the keyword the called function takes
# ---------------------------------------------------------------------------

_CODED = pd.DataFrame({"g": ["a", "b"] * 60, "d": [1, 2, 2, 1, 2, 2] * 20})


def test_betting_refusal_names_favourable_value():
    from vfairness.operations.monitoring.betting import betting_fairness_audit

    out = _quiet(betting_fairness_audit, _CODED, ["g"], metric="selection_rate", decision="d")
    assert out["status"] != "measured"
    assert "favourable_value=<the favourable label>" in out["reason"]
    assert "favourable_values" not in out["reason"]
    # Control: the keyword it names is accepted and the run is measured.
    out = _quiet(
        betting_fairness_audit,
        _CODED,
        ["g"],
        metric="selection_rate",
        decision="d",
        favourable_value=2,
    )
    assert out["status"] == "measured"
    assert str(out["favourable_value"]) == "2"


def test_the_sibling_refusals_name_their_own_keyword():
    from vfairness._favourable import resolve_favourable_label
    from vfairness.evaluation.vfairness_metrics.weighting import poststratified_disparity
    from vfairness.preprocessing.bias_detection.adverse_impact import adverse_impact_screen

    screen = _quiet(adverse_impact_screen, _CODED, ["g"], "d")
    reasons = json.dumps(screen, default=str)
    assert "favourable=<the favourable label>" in reasons
    assert "favourable_values=" not in reasons
    out = _quiet(poststratified_disparity, _CODED, "d", "g", {"g": {"a": 0.5, "b": 0.5}})
    assert out["status"] == "could_not_check"
    assert "Pass favourable_value=<the favourable label>" in out["reason"]
    # Control: the keyword it names is accepted and the disparity is measured.
    out = _quiet(
        poststratified_disparity,
        _CODED,
        "d",
        "g",
        {"g": {"a": 0.5, "b": 0.5}},
        favourable_value=2,
        n_bootstrap=100,
    )
    assert out["status"] == "measured"
    # The shared helper's default still names the mapping keyword the
    # bias-detection callers take.
    _l, _b, reason = resolve_favourable_label([1, 2], "d")
    assert "favourable_values={'d': <the favourable label>}" in reason
