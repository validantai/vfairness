"""Pins for CI/CD units that were honest but held by no test that could fail.

Each was graded SEMI-PROVEN. The tests below hold the refusal on the unit's own
degenerate input and the exact answer on healthy input, and each unit was
sabotaged on its own and seen to fail.

    operations.cicd.gate.ModelFairnessGate.get_explanation
    operations.cicd.monitor.BiasMonitor.drift_detected
    operations.cicd.monitor.DriftAlert.to_dict (the MEASURED half; the
        could-not-check half is held by tests/test_surface_grade_g018.py)
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime

import numpy as np
import pytest

from vfairness.operations.cicd.gate import ModelFairnessGate
from vfairness.operations.cicd.monitor import (
    AlertSeverity,
    BiasMonitor,
    DriftType,
    MonitorConfig,
)

METRIC = "demographic_parity_difference"


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# ModelFairnessGate.get_explanation
# ---------------------------------------------------------------------------


def _gate_world(kind):
    rng = np.random.default_rng(1)
    n = 200
    y_true = rng.integers(0, 2, n)
    if kind == "single_group":
        return y_true, rng.integers(0, 2, n), np.array(["a"] * n)
    groups = np.array(["a"] * 100 + ["b"] * 100)
    if kind == "gap":
        # a selected 70 of 100, b 30 of 100.
        y_pred = np.array(([1] * 70 + [0] * 30) + ([1] * 30 + [0] * 70))
    else:
        # a selected 1000 of 2000, b 980 of 2000: a gap of 0.01, and enough rows
        # that the gate's interval check can verify it lies inside 0.1.
        y_true = rng.integers(0, 2, 4000)
        groups = np.array(["a"] * 2000 + ["b"] * 2000)
        y_pred = np.array(([1] * 1000 + [0] * 1000) + ([1] * 980 + [0] * 1020))
    return y_true, y_pred, groups


def _explained(kind, threshold=0.1):
    gate = ModelFairnessGate(thresholds={METRIC: threshold})
    y_true, y_pred, groups = _gate_world(kind)
    decision = _quiet(gate.evaluate, y_true, y_pred, groups)
    explanation = _quiet(gate.get_explanation, decision)
    return decision, explanation, str(explanation), y_pred, groups


def test_gate_explanation_says_the_metric_could_not_be_computed_over_one_group():
    decision, explanation, text, _p, _g = _explained("single_group")
    assert decision.approved is False
    assert f"{METRIC} could not be computed on this data" in text
    assert "fails closed rather than approving an unevaluated metric" in text
    assert "N/A (insufficient data)" in text
    assert "exceeds threshold" not in text
    assert "within threshold" not in text
    # No number stands in for the value that was never computed.
    assert "0.0000" not in text
    assert any("could not be computed" in r for r in explanation.to_dict()["recommendations"])


def test_control_gate_explanation_states_a_measured_failure_with_its_value():
    decision, _explanation, text, y_pred, groups = _explained("gap")
    dp = abs(y_pred[groups == "a"].mean() - y_pred[groups == "b"].mean())
    assert dp == pytest.approx(0.4)
    assert decision.approved is False
    assert f"{METRIC} ({dp:.4f}) exceeds threshold (0.1000)" in text
    assert "could not be computed" not in text


def test_control_gate_explanation_approves_a_measured_pass():
    decision, _explanation, text, y_pred, groups = _explained("pass")
    dp = abs(y_pred[groups == "a"].mean() - y_pred[groups == "b"].mean())
    assert dp == pytest.approx(0.01)
    assert decision.approved is True
    assert "APPROVED" in text
    assert f"{dp:.4f}" in text
    assert "could not be computed" not in text
    assert "exceeds threshold" not in text


# ---------------------------------------------------------------------------
# BiasMonitor.drift_detected
# ---------------------------------------------------------------------------


def _batch(rate_a, rate_b, n=100, unreadable_b=False):
    y_pred = np.concatenate(
        [
            np.array([1] * int(rate_a * n) + [0] * (n - int(rate_a * n)), dtype=float),
            np.array([1] * int(rate_b * n) + [0] * (n - int(rate_b * n)), dtype=float),
        ]
    )
    if unreadable_b:
        y_pred[n:] = np.nan
    y_true = np.concatenate([np.array([1] * (n // 2) + [0] * (n - n // 2))] * 2)
    return y_pred, y_true, np.array(["A"] * n + ["B"] * n)


def _monitor(baseline, metrics=(METRIC,)):
    return BiasMonitor(
        baseline_metrics={m: baseline for m in metrics},
        config=MonitorConfig(metrics_to_monitor=list(metrics)),
    )


def test_drift_detected_is_true_for_a_metric_that_could_not_be_measured():
    """None is could-not-check, and this boolean is the 'is everything fine'
    question. Answering False for a metric nobody measured is the false
    all-clear; get_drift_status keeps the three states apart."""
    monitor = _monitor(baseline=0.4)
    _quiet(monitor.log_batch, *_batch(0.7, 0.3, unreadable_b=True), batch_id="b1")
    assert monitor.get_drift_status() == {METRIC: None}
    assert monitor.drift_detected() is True


def test_drift_detected_is_true_for_a_measured_drift_and_false_for_a_measured_hold():
    gap = 0.7 - 0.3
    drifting = _monitor(baseline=0.0)
    _quiet(drifting.log_batch, *_batch(0.7, 0.3), batch_id="b1")
    assert drifting.get_drift_status() == {METRIC: True}
    assert drifting.drift_detected() is True

    holding = _monitor(baseline=gap)
    _quiet(holding.log_batch, *_batch(0.7, 0.3), batch_id="b1")
    assert holding.get_drift_status() == {METRIC: False}
    assert holding.drift_detected() is False


def test_drift_detected_is_false_before_anything_was_compared():
    """A monitor that has seen no batch has no status at all; that is not a
    drift, and get_summary names the metric as never compared."""
    monitor = _monitor(baseline=0.0)
    assert monitor.get_drift_status() == {}
    assert monitor.drift_detected() is False


# ---------------------------------------------------------------------------
# DriftAlert.to_dict, the MEASURED half
# ---------------------------------------------------------------------------


def test_drift_alert_to_dict_carries_a_measured_drift_exactly():
    gap = 0.7 - 0.3
    monitor = _monitor(baseline=0.05)
    result = _quiet(monitor.log_batch, *_batch(0.7, 0.3), batch_id="b1")
    assert len(result.alerts) == 1
    alert = result.alerts[0]
    payload = alert.to_dict()
    assert payload["metric_name"] == METRIC
    assert payload["drift_type"] == DriftType.METRIC_DRIFT.value == "metric_drift"
    assert payload["severity"] == alert.severity.value
    assert payload["severity"] in {s.value for s in AlertSeverity}
    assert payload["baseline_value"] == pytest.approx(0.05)
    assert payload["current_value"] == pytest.approx(gap)
    assert payload["drift_magnitude"] == pytest.approx(gap - 0.05)
    assert datetime.fromisoformat(payload["timestamp"]) == alert.timestamp
    assert payload["alert_id"] == alert.alert_id and payload["alert_id"]
    assert payload["message"] == alert.message


def test_drift_alert_to_dict_carries_the_could_not_check_alert_as_null():
    """Null, not NaN, since the P2-01 follow-up: a to_dict writes null for an
    unmeasured number (the bare NaN token is not JSON); the object keeps NaN."""
    monitor = _monitor(baseline=0.05)
    result = _quiet(monitor.log_batch, *_batch(0.7, 0.3, unreadable_b=True), batch_id="b1")
    alert = result.alerts[0]
    payload = alert.to_dict()
    assert payload["drift_type"] == "not_measurable"
    assert "drift_magnitude" in payload and payload["drift_magnitude"] is None
    assert "current_value" in payload and payload["current_value"] is None
    assert math.isnan(alert.current_value)
    json.dumps(payload, allow_nan=False)
    assert payload["baseline_value"] == pytest.approx(0.05)
