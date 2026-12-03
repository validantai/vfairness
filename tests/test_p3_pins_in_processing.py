"""Pins for in-processing units that were honest but held by no test that could fail.

Each was graded SEMI-PROVEN: run, judged honest, "pinned" by a test whose
discrimination had been checked for the family and not for the unit. The tests
below hold each unit's refusal on its own degenerate input and its exact answer
on healthy input (recomputed here, not copied), and each was sabotaged on its
own and seen to fail.

    FairnessTrainingAnalyzer.get_data_summary / get_explanation
    FairnessTrainingReport.to_dict / to_json / to_svg
    DemographicParityConstraint.signed_constraint_value
    BaseFairnessLoss.end_epoch / get_training_history / reset_history
    BaseRegularizer.forward is held by tests/test_bgl2_base_and_entry_points.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import warnings

import numpy as np
import pytest

from vfairness.in_processing.analyzer import FairnessTrainingAnalyzer
from vfairness.in_processing.constraints.base import DemographicParityConstraint
from vfairness.in_processing.loss_functions.base import (
    BaseFairnessLoss,
    LossComponents,
    TrainingMetrics,
)

needs_jinja2 = pytest.mark.skipif(
    importlib.util.find_spec("jinja2") is None, reason="needs the optional rendering extra"
)
needs_sklearn = pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="needs scikit-learn"
)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _gap_world(n=400, single_group=False):
    rng = np.random.default_rng(0)
    X = rng.random((n, 4))
    groups = np.array(["a"] * (n // 2) + ["b"] * (n - n // 2))
    # a's base rate is about 0.7, b's about 0.2: a real, findable disparity.
    y = np.where(groups == "a", rng.random(n) < 0.7, rng.random(n) < 0.2).astype(int)
    if single_group:
        groups = np.array(["a"] * n)
    return X, y, groups


# ---------------------------------------------------------------------------
# FairnessTrainingAnalyzer.get_data_summary
# ---------------------------------------------------------------------------


def test_get_data_summary_counts_exactly_what_it_was_given():
    rng = np.random.default_rng(4)
    for n, n_features, labels in [(90, 3, ["x", "y", "z"]), (40, 6, ["a", "b"])]:
        X = rng.random((n, n_features))
        groups = np.array([labels[i % len(labels)] for i in range(n)])
        summary = _quiet(
            FairnessTrainingAnalyzer, X, rng.integers(0, 2, n), groups, tolerance=0.07
        ).get_data_summary()
        assert summary == {
            "n_samples": n,
            "n_features": n_features,
            "n_groups": len(labels),
            "groups": sorted(labels),
            "task_type": "classification",
            "constraint": "DemographicParityConstraint",
            "tolerance": 0.07,
        }


def test_get_data_summary_reports_one_group_as_one_not_as_a_comparison():
    X, y, groups = _gap_world(single_group=True)
    summary = _quiet(FairnessTrainingAnalyzer, X, y, groups).get_data_summary()
    assert summary["n_groups"] == 1
    assert summary["groups"] == ["a"]
    assert summary["n_samples"] == len(y)


# ---------------------------------------------------------------------------
# FairnessTrainingAnalyzer.get_explanation
# ---------------------------------------------------------------------------


def test_get_explanation_says_the_base_rate_gap_was_not_computed_over_one_group():
    X, y, groups = _gap_world(single_group=True)
    analyzer = _quiet(FairnessTrainingAnalyzer, X, y, groups)
    text = str(_quiet(analyzer.get_explanation))
    assert "MEASURE: The base rate disparity could not be computed on this data" in text
    assert "INVESTIGATE: Examine causes of base rate disparity" not in text
    assert "0.0000" not in text


def test_control_get_explanation_sends_a_real_base_rate_gap_to_investigation():
    X, y, groups = _gap_world()
    analyzer = _quiet(FairnessTrainingAnalyzer, X, y, groups)
    report = _quiet(analyzer.full_analysis)
    gap = y[groups == "a"].mean() - y[groups == "b"].mean()
    assert report.fairness_analysis["base_rate_disparity"] == pytest.approx(gap)
    assert gap > 0.1
    text = str(_quiet(analyzer.get_explanation, report))
    assert "INVESTIGATE: Examine causes of base rate disparity" in text
    assert "could not be computed" not in text


# ---------------------------------------------------------------------------
# FairnessTrainingReport.to_dict / to_json / to_svg
# ---------------------------------------------------------------------------


def _baseline_report(kind):
    from sklearn.linear_model import LinearRegression, LogisticRegression

    rng = np.random.default_rng(0)
    n = 200
    X = rng.random((n, 4))
    groups = rng.choice(["a", "b"], n)
    if kind == "zero_variance_regression":
        # Inside [0, 1] on purpose (G2 audit, 2026-12-01): the rate constraints
        # now refuse a prediction column outside [0, 1], so at 3.0 the baseline
        # carries no constraint result at all and the chart takes its "nothing
        # was assessed" branch. At 0.3 the constraint is still evaluated and the
        # accuracy alone is the could-not-check these pins are about.
        y = np.full(n, 0.3)
        analyzer = _quiet(FairnessTrainingAnalyzer, X, y, groups, task_type="regression")
        estimator = LinearRegression()
    else:
        y = rng.integers(0, 2, n)
        analyzer = _quiet(FairnessTrainingAnalyzer, X, y, groups)
        estimator = LogisticRegression()
    report = _quiet(
        analyzer.full_analysis,
        base_estimator=estimator,
        include_comparisons=False,
        include_tradeoffs=False,
    )
    return report, X, y


def _strict_json(text):
    def _refuse(constant):
        raise ValueError(f"non-JSON constant {constant}")

    return json.loads(text, parse_constant=_refuse)


@needs_sklearn
def test_training_report_carries_an_unscored_baseline_as_none_with_its_reason():
    """R^2 is undefined on a constant target. The dict carries None and the flag
    beside it, the JSON is strict JSON (NaN is not), and the chart prints no
    number for it."""
    report, _X, _y = _baseline_report("zero_variance_regression")
    baseline = report.to_dict()["baseline_metrics"]
    assert baseline["accuracy"] is None
    assert baseline["accuracy_measured"] is False
    assert "zero variance" in baseline["accuracy_not_measured_reason"]

    payload = _strict_json(report.to_json())
    assert payload["baseline_metrics"]["accuracy"] is None
    assert payload["baseline_metrics"]["accuracy_measured"] is False


@needs_sklearn
@needs_jinja2
def test_training_report_svg_prints_no_number_for_an_unscored_baseline():
    report, _X, _y = _baseline_report("zero_variance_regression")
    svg = _quiet(report.to_svg)
    texts = re.findall(r"<text[^>]*>([^<]*)</text>", svg)
    assert not [t for t in texts if t.strip().lower() == "nan"], texts
    desc = re.findall(r"<desc[^>]*>([^<]*)</desc>", svg)
    # Since G2-12 the regression baseline carries no constraint verdict either
    # (the 0.5-cut rate it used to report is not a regression quantity), so the
    # chart says that NOTHING on it was assessed rather than naming the accuracy
    # alone.
    assert desc and "COULD NOT CHECK: nothing on this chart was assessed" in desc[0], desc
    assert "accuracy nan" not in svg


@needs_sklearn
def test_control_training_report_carries_a_scored_baseline_exactly():
    from sklearn.linear_model import LogisticRegression

    report, X, y = _baseline_report("classification")
    accuracy = float(np.mean(LogisticRegression().fit(X, y).predict(X) == y))
    for baseline in (
        report.to_dict()["baseline_metrics"],
        _strict_json(report.to_json())["baseline_metrics"],
    ):
        assert baseline["accuracy"] == pytest.approx(accuracy)
        assert baseline["accuracy_measured"] is True
        assert baseline["accuracy_not_measured_reason"] == ""


@needs_sklearn
@needs_jinja2
def test_control_training_report_svg_prints_a_scored_baseline():
    from sklearn.linear_model import LogisticRegression

    report, X, y = _baseline_report("classification")
    accuracy = float(np.mean(LogisticRegression().fit(X, y).predict(X) == y))
    svg = _quiet(report.to_svg)
    texts = re.findall(r"<text[^>]*>([^<]*)</text>", svg)
    assert f"{accuracy:.4f}" in texts
    desc = re.findall(r"<desc[^>]*>([^<]*)</desc>", svg)
    assert f"Baseline accuracy {accuracy:.3f}" in desc[0]


# ---------------------------------------------------------------------------
# DemographicParityConstraint.signed_constraint_value
# ---------------------------------------------------------------------------


def _dp_world():
    # a: 40 rows selected at 0.75; b: 80 rows selected at 0.25 (unequal sizes, so
    # the overall rate is not the midpoint of the two).
    y_pred = np.array([1, 1, 1, 0] * 10 + [1, 0, 0, 0] * 20)
    groups = np.array(["a"] * 40 + ["b"] * 80)
    return y_pred, groups


def test_signed_constraint_value_is_each_groups_signed_gap_from_the_overall_rate():
    y_pred, groups = _dp_world()
    overall = y_pred.mean()
    c = DemographicParityConstraint(tolerance=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for g in ("a", "b"):
            expected = y_pred[groups == g].mean() - overall
            assert c.signed_constraint_value(y_pred, y_pred, groups, g) == pytest.approx(expected)
    assert c.signed_constraint_value(y_pred, y_pred, groups, "b") < 0


def test_signed_constraint_value_over_one_group_is_steering_and_says_so():
    y_pred, groups = _dp_world()
    c = DemographicParityConstraint(tolerance=0.05)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = c.signed_constraint_value(y_pred[:40], y_pred[:40], groups[:40], "a")
    # 0.0 is the documented no-push steering value; the measurement is the NaN.
    assert value == 0.0
    assert any(
        issubclass(w.category, RuntimeWarning) and "UNMEASURABLE" in str(w.message) for w in caught
    ), [str(w.message) for w in caught]
    violation = c.compute_violation(y_pred[:40], y_pred[:40], groups[:40])
    assert math.isnan(violation.group_violations["a"])
    assert violation.details["insufficient_data"] is True


def test_signed_constraint_value_refuses_a_group_that_was_never_fitted():
    y_pred, groups = _dp_world()
    with pytest.raises(KeyError, match="no group 'z'"):
        DemographicParityConstraint(tolerance=0.05).signed_constraint_value(
            y_pred, y_pred, groups, "z"
        )


# ---------------------------------------------------------------------------
# BaseFairnessLoss.end_epoch / get_training_history / reset_history
# ---------------------------------------------------------------------------


class _DirectLoss(BaseFairnessLoss):
    """A direct subclass, which is what an external implementer writes. Every
    loss the library exports overrides end_epoch, so this is the only way to
    execute the base aggregation."""

    def forward(self, *args, **kwargs):  # pragma: no cover - not under test
        raise NotImplementedError


def _batch(total, task, fairness):
    return LossComponents(
        total_loss=total, task_loss=task, fairness_loss=fairness, regularization_loss=0.0
    )


def test_end_epoch_averages_exactly_the_batches_of_this_epoch():
    loss = _DirectLoss(track_metrics=True)
    first = [_batch(1.0, 0.8, 0.2), _batch(3.0, 2.0, 1.0), _batch(2.0, 1.1, 0.9)]
    loss._batch_history = list(first)
    m1 = loss.end_epoch()
    assert isinstance(m1, TrainingMetrics)
    assert m1.avg_total_loss == pytest.approx(np.mean([b.total_loss for b in first]))
    assert m1.avg_task_loss == pytest.approx(np.mean([b.task_loss for b in first]))
    assert m1.avg_fairness_loss == pytest.approx(np.mean([b.fairness_loss for b in first]))
    # The next epoch averages only its own batch, not this epoch's again.
    loss._batch_history = [_batch(5.0, 4.0, 1.0)]
    m2 = loss.end_epoch()
    assert (m2.avg_total_loss, m2.avg_task_loss, m2.avg_fairness_loss) == pytest.approx(
        (5.0, 4.0, 1.0)
    )


def test_end_epoch_keeps_an_unassessed_batch_unassessed():
    """A NaN task loss is a batch whose loss could not be measured. The epoch
    average over it is NaN, never the average of the others presented as the
    whole epoch, and never 0.0."""
    loss = _DirectLoss(track_metrics=True)
    loss._batch_history = [_batch(1.0, 0.8, 0.2), _batch(float("nan"), float("nan"), 0.4)]
    metrics = loss.end_epoch()
    assert math.isnan(metrics.avg_task_loss)
    assert math.isnan(metrics.avg_total_loss)
    assert metrics.avg_fairness_loss == pytest.approx(0.3)


@pytest.mark.parametrize("track", [True, False])
def test_end_epoch_reports_nothing_when_nothing_was_tracked(track):
    loss = _DirectLoss(track_metrics=track)
    if not track:
        loss._batch_history = [_batch(1.0, 0.8, 0.2)]
    assert loss.end_epoch() is None
    assert loss.get_training_history() == []


def test_get_training_history_returns_every_epoch_and_a_list_the_caller_owns():
    loss = _DirectLoss(track_metrics=True)
    for total in (1.0, 2.0, 4.0):
        loss._batch_history = [_batch(total, total / 2, total / 2)]
        loss.end_epoch()
    history = loss.get_training_history()
    assert [m.avg_total_loss for m in history] == pytest.approx([1.0, 2.0, 4.0])
    history.clear()
    assert len(loss.get_training_history()) == 3, "a caller emptied the recorded history"


def test_reset_history_after_a_recorded_epoch_leaves_nothing_to_average():
    loss = _DirectLoss(track_metrics=True)
    loss._batch_history = [_batch(1.0, 0.8, 0.2)]
    loss.end_epoch()
    loss.set_epoch(3)
    loss._batch_history = [_batch(9.0, 9.0, 0.0)]  # a half-finished epoch

    loss.reset_history()

    assert loss.get_training_history() == []
    # The half-finished epoch's batch is gone too: nothing is left to average.
    assert loss.end_epoch() is None
    # Epoch numbering restarts: the next recorded epoch is published as epoch 0.
    loss._batch_history = [_batch(2.0, 1.0, 1.0)]
    assert loss.end_epoch().epoch == 0
