"""Mutation-testing kills for the CI/CD gate decision (CB-04, 2026-11-30).

Each test here was written against a mutant of ``operations/cicd/gate.py``
(``evaluate_from_metrics`` and the helpers its decision runs through) that the
existing suite let survive. The record of the run is
``docs/audits/mutation-cicd-gate.json``.

The gate's answer is three fields a release reads together: ``approved``, the
per-metric ``passed`` and the ``summary`` sentence. ``passed`` is a bool, and a
None in its place serialises as ``null``, which a consumer reads as "not
recorded", so these tests check it by identity.
"""

import pytest

from vfairness.evaluation.vfairness_metrics._metric_direction import MetricInterval
from vfairness.operations.cicd.gate import (
    VERDICT_COULD_NOT_CHECK,
    VERDICT_INCONCLUSIVE,
    GateConfig,
    GateStatus,
    ModelFairnessGate,
)

DPD = "demographic_parity_difference"
EOD = "equalized_odds_difference"


def _iv(lo90, hi90, lo95, hi95, method="newcombe_hybrid_score"):
    return MetricInterval(lower_90=lo90, upper_90=hi90, lower_95=lo95, upper_95=hi95, method=method)


# A gap of 0.02 whose intervals lie well inside a 0.1 tolerance: WITHIN.
_WITHIN = _iv(0.01, 0.03, 0.005, 0.035)


def _by_name(decision):
    return {e.metric_name: e for e in decision.metric_evaluations}


# === the summary sentence ====================================================


def test_summary_counts_each_blocking_inconclusive_metric_once_and_keeps_its_prefix():
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: 0.1})
    # 0.06 inside the bound, but the 90% interval reaches past it: INCONCLUSIVE.
    decision = gate.evaluate_from_metrics({DPD: 0.06}, intervals={DPD: _iv(0.02, 0.12, 0.0, 0.15)})
    assert _by_name(decision)[DPD].verdict == VERDICT_INCONCLUSIVE
    assert decision.approved is False
    assert decision.summary.startswith("BLOCKED - 1 fairness requirement(s) not met")
    assert "(1 inconclusive:" in decision.summary


def test_summary_does_not_count_a_non_blocking_inconclusive_metric():
    gate = ModelFairnessGate(
        metrics=[DPD, EOD], thresholds={DPD: 0.1, EOD: 0.1}, blocking_metrics=[EOD]
    )
    decision = gate.evaluate_from_metrics(
        {DPD: 0.06, EOD: 0.5},  # DPD inconclusive and only warns; EOD a measured breach
        intervals={DPD: _iv(0.02, 0.12, 0.0, 0.15), EOD: _iv(0.4, 0.6, 0.35, 0.65)},
    )
    evs = _by_name(decision)
    assert evs[DPD].verdict == VERDICT_INCONCLUSIVE and evs[DPD].is_blocking is False
    assert decision.approved is False
    assert "inconclusive" not in decision.summary


# === every configured metric is evaluated, whatever happened to the one before


@pytest.mark.parametrize(
    "first_value,thresholds",
    [
        pytest.param(float("nan"), {DPD: 0.1, EOD: 0.1}, id="unmeasured-first"),
        pytest.param(0.02, {EOD: 0.1}, id="unconfigured-threshold-first"),
    ],
)
def test_a_refused_metric_does_not_stop_the_metrics_after_it(first_value, thresholds):
    gate = ModelFairnessGate(metrics=[DPD, EOD], thresholds=thresholds)
    decision = gate.evaluate_from_metrics(
        {DPD: first_value, EOD: 0.02}, intervals={DPD: _WITHIN, EOD: _WITHIN}
    )
    evs = _by_name(decision)
    assert set(evs) == {DPD, EOD}
    assert evs[DPD].passed is False and evs[DPD].verdict == VERDICT_COULD_NOT_CHECK
    assert evs[EOD].passed is True and evs[EOD].message == ""


def test_an_unconfigured_threshold_records_passed_false():
    gate = ModelFairnessGate(metrics=[DPD], thresholds={})
    decision = gate.evaluate_from_metrics({DPD: 0.02}, intervals={DPD: _WITHIN})
    ev = _by_name(decision)[DPD]
    assert ev.passed is False
    assert decision.approved is False


# === a pass carries an empty message, and the config travels with the decision


def test_an_approved_metric_has_an_empty_message_and_the_decision_carries_its_config():
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: 0.1})
    decision = gate.evaluate_from_metrics({DPD: 0.02}, intervals={DPD: _WITHIN})
    ev = _by_name(decision)[DPD]
    assert decision.approved is True and decision.status is GateStatus.APPROVED
    assert ev.passed is True and ev.message == ""
    assert decision.metadata["config"] == gate.config.to_dict()
    assert decision.to_dict()["metric_evaluations"][0]["message"] == ""


# === an interval the comparator never looked at is not marked as read =======


def test_an_unknown_direction_with_an_interval_is_not_read_off_it():
    name = "shiny_new_metric_2027"
    gate = ModelFairnessGate(metrics=[name], thresholds={name: 0.1})
    decision = gate.evaluate_from_metrics({name: 0.02}, intervals={name: _WITHIN})
    ev = _by_name(decision)[name]
    assert ev.verdict == VERDICT_COULD_NOT_CHECK
    assert ev.interval_read is False
    assert ev.interval_problem == ev.message and "better-direction" in ev.message
    # Control: a known direction with the same interval is read off it.
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: 0.1})
    ev = _by_name(gate.evaluate_from_metrics({DPD: 0.02}, intervals={DPD: _WITHIN}))[DPD]
    assert ev.interval_read is True and ev.interval_problem is None


# === every refusal branch records passed as the bool False ===================


def test_a_vacuous_threshold_records_passed_false():
    # A maximum of 2.0 on a gap that cannot exceed 1.0 grades nothing.
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: 2.0})
    ev = _by_name(gate.evaluate_from_metrics({DPD: 0.02}, intervals={DPD: _WITHIN}))[DPD]
    assert ev.passed is False and ev.verdict == VERDICT_COULD_NOT_CHECK


def test_an_unusable_improvement_margin_records_passed_false():
    gate = ModelFairnessGate(
        metrics=[DPD],
        thresholds={DPD: 0.1},
        require_improvement=True,
        improvement_margin=float("nan"),
    )
    decision = gate.evaluate_from_metrics(
        {DPD: 0.02}, baseline_metrics={DPD: 0.05}, intervals={DPD: _WITHIN}
    )
    ev = _by_name(decision)[DPD]
    assert ev.passed is False and decision.approved is False


def test_a_missed_improvement_records_passed_false():
    gate = ModelFairnessGate(
        metrics=[DPD], thresholds={DPD: 0.1}, require_improvement=True, improvement_margin=0.05
    )
    # Baseline 0.06, not 0.03 (G2-R3 re-audit, 2026-12-01): a gap of 0.03 can
    # improve by 0.03 at most, so a margin of 0.05 no model can meet is
    # could-not-check now. From 0.06 it is reachable, and 0.02 improves by 0.04.
    decision = gate.evaluate_from_metrics(
        {DPD: 0.02}, baseline_metrics={DPD: 0.06}, intervals={DPD: _WITHIN}
    )
    ev = _by_name(decision)[DPD]
    assert ev.passed is False and "did not improve by required margin" in ev.message


def test_an_improvement_exactly_at_the_margin_meets_it():
    # 0.5 - 0.25 is exactly 0.25 in binary floating point, so this is the
    # boundary itself: "improve by at least the margin" is met.
    iv = _iv(0.24, 0.26, 0.23, 0.27)
    gate = ModelFairnessGate(
        metrics=[DPD], thresholds={DPD: 0.3}, require_improvement=True, improvement_margin=0.25
    )
    decision = gate.evaluate_from_metrics(
        {DPD: 0.25}, baseline_metrics={DPD: 0.5}, intervals={DPD: iv}
    )
    ev = _by_name(decision)[DPD]
    assert ev.improvement == pytest.approx(0.25)
    assert ev.passed is True and decision.approved is True
    # One step short of the margin is not.
    decision = gate.evaluate_from_metrics(
        {DPD: 0.25}, baseline_metrics={DPD: 0.4999}, intervals={DPD: iv}
    )
    assert _by_name(decision)[DPD].passed is False


def test_a_degradation_beyond_the_margin_records_passed_false():
    config = GateConfig(metrics=[DPD], thresholds={DPD: 0.1}, allow_degradation_margin=0.0)
    gate = ModelFairnessGate(config=config)
    decision = gate.evaluate_from_metrics(
        {DPD: 0.02}, baseline_metrics={DPD: 0.01}, intervals={DPD: _WITHIN}
    )
    ev = _by_name(decision)[DPD]
    assert ev.passed is False and "degraded beyond allowed margin" in ev.message
    # Control: unchanged is not a degradation under zero tolerance.
    decision = gate.evaluate_from_metrics(
        {DPD: 0.02}, baseline_metrics={DPD: 0.02}, intervals={DPD: _WITHIN}
    )
    assert _by_name(decision)[DPD].passed is True
