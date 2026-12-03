"""P2-01 fix wave (2026-11-29): the deployment gate, its coverage policy and its records.

The second examiner of batch P2-01 overturned eleven grades. Two were open defects
on the surface that decides whether a model ships:

* ``ModelFairnessGate.evaluate`` counted ``y_pred == 1`` and ``y_true == 1`` on
  columns it never read, so probability scores and string labels gave a parity gap
  of 0.0 and APPROVED, and a NaN label approved an equalized-odds gap of 0.25 as
  0.0. ``evaluate_hierarchical`` and ``evaluate_against_policy`` inherit it.
* ``evaluate_from_metrics`` approved a point beyond its tolerance whose 90%
  interval lay inside it. Closed on the base branch by the fix to
  ``check_interval_threshold``; pinned here at both entry points and on the row
  renderer every report shares.

The rest were honest when run but nothing held them: each test below names the
sabotage it was seen to fail under. ``BiasMonitor.log_batch`` with a drift threshold
that cannot fire is pinned at the end.

Expected numbers are computed from the row counts in each test, never copied from
the output.
"""

from __future__ import annotations

import contextlib
import json
import math

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics._metric_direction import MetricInterval
from vfairness.operations.cicd.coverage import (
    CoveragePolicy,
    CoverageState,
    MeasuredOutcome,
)
from vfairness.operations.cicd.gate import (
    FairnessReportCard,
    GateConfig,
    GateDecision,
    GateStatus,
    HierarchicalGateConfig,
    MetricEvaluation,
    ModelFairnessGate,
)
from vfairness.operations.cicd.monitor import BiasMonitor, MonitorConfig
from vfairness.operations.cicd.testing import FairnessTestResult, FairnessTestSuite
from vfairness.operations.cicd.testing import TestStatus as Status

DPD = "demographic_parity_difference"
DIR = "disparate_impact_ratio"
EOD = "equalized_odds_difference"
FPR = "false_positive_rate_difference"
PPD = "predictive_parity_difference"
FIVE = [DPD, DIR, EOD, FPR, PPD]


def _row(decision, metric):
    lines = [
        line
        for line in decision.to_markdown_report().splitlines()
        if line.startswith(f"| {metric} |")
    ]
    assert len(lines) == 1, lines
    return lines[0]


def _ev(decision, metric):
    return next(e for e in decision.metric_evaluations if e.metric_name == metric)


# --- Defect 1: labels the gate did not read --------------------------------------


N = 2000


def _two_groups():
    return np.array(["a"] * N + ["b"] * N)


def _y_true():
    # Alternating 0/1 in both groups, so every rate the five metrics condition on
    # has a large denominator in each group.
    return np.tile([0, 1], N)


def test_probability_scores_as_predictions_are_refused_not_measured_as_parity():
    # Group a scores 0.6 to 0.99, group b 0.01 to 0.4: the most unequal model
    # there is, and no score equals 1. Before: every metric 0.0, approved, success.
    rng = np.random.default_rng(11)
    scores = np.r_[rng.uniform(0.6, 0.99, N), rng.uniform(0.01, 0.4, N)]
    gate = ModelFairnessGate(
        config=GateConfig(metrics=FIVE, thresholds={m: 0.1 for m in FIVE} | {DIR: 0.8})
    )
    decision = gate.evaluate(_y_true(), scores, _two_groups())

    assert decision.approved is False
    assert decision.status is GateStatus.BLOCKED
    for metric in FIVE:
        ev = _ev(decision, metric)
        assert ev.verdict == "could_not_check", (metric, ev.value, ev.verdict)
        assert math.isnan(ev.value)
        assert ev.passed is False
        assert f"y_pred holds {2 * N} of {2 * N} row(s) that are not a 0 or 1" in ev.message
        assert "Could not check" in _row(decision, metric)
    assert gate.create_github_check(decision)["conclusion"] == "failure"
    assert "Deployment blocked" in FairnessReportCard(decision).to_markdown()
    json.dumps(decision.to_dict(), allow_nan=False)


def test_the_same_model_thresholded_is_measured_and_blocked_on_its_real_gap():
    # Healthy control for the refusal above: the scores thresholded at 0.5 select
    # every row of a and none of b, a gap of exactly 1.0.
    rng = np.random.default_rng(11)
    scores = np.r_[rng.uniform(0.6, 0.99, N), rng.uniform(0.01, 0.4, N)]
    decisions = (scores >= 0.5).astype(int)
    decision = ModelFairnessGate().evaluate(_y_true(), decisions, _two_groups())
    ev = _ev(decision, DPD)
    assert ev.value == pytest.approx(N / N - 0 / N)
    assert ev.verdict == "beyond"
    assert decision.approved is False


@pytest.mark.parametrize(
    "spelling",
    [
        lambda a: a.astype(int),
        lambda a: a.astype(bool),
        lambda a: a.astype(float),
        lambda a: np.where(a == 1, "1", "0"),
        lambda a: np.array([int(v) for v in a], dtype=object),
    ],
    ids=["int", "bool", "float", "numeric-string", "object-int"],
)
def test_every_spelling_of_zero_and_one_measures_the_same_gap(spelling):
    # 600 of 2000 selected in a, 200 of 2000 in b: a gap of 0.2, the same whichever
    # way the 0/1 decisions are spelled. "1"/"0" strings are read as the numbers
    # they spell, as validate_inputs and the monitor read them; before the fix they
    # measured 0.0 and approved.
    base = np.r_[np.repeat([1, 0], [600, N - 600]), np.repeat([1, 0], [200, N - 200])]
    decision = ModelFairnessGate().evaluate(_y_true(), spelling(base), _two_groups())
    ev = _ev(decision, DPD)
    assert ev.value == pytest.approx(600 / N - 200 / N)
    assert ev.verdict == "beyond"


@pytest.mark.parametrize(
    "bad, shown",
    [
        (lambda a: np.where(a == 1, "yes", "no"), "'yes'"),
        (lambda a: np.r_[a[:-1].astype(float), np.nan], "nan"),
        (lambda a: np.r_[a[:-1].astype(object), None], "None"),
        (lambda a: np.r_[a[:-1], 2], "2"),
    ],
    ids=["yes-no", "one-nan", "one-none", "one-two"],
)
def test_a_prediction_column_with_any_row_that_is_not_a_decision_refuses_every_metric(bad, shown):
    base = np.r_[np.repeat([1, 0], [600, N - 600]), np.repeat([1, 0], [600, N - 600])]
    gate = ModelFairnessGate(
        config=GateConfig(metrics=FIVE, thresholds={m: 0.1 for m in FIVE} | {DIR: 0.8})
    )
    decision = gate.evaluate(_y_true(), bad(base), _two_groups())
    assert decision.approved is False
    for metric in FIVE:
        ev = _ev(decision, metric)
        assert ev.verdict == "could_not_check", (metric, ev.value)
        assert "y_pred holds" in ev.message and shown in ev.message


def _monitor_case(labels_known: bool):
    # The monitor's documented case, scaled by 60. Group A: 40 positives (20
    # selected) and 40 negatives (none selected). Group B: 20 positives (10
    # selected), 20 rows whose label is missing and which are selected (their real
    # label is 1), and 40 negatives (none selected).
    k = 60
    a_true = [1] * 40 + [0] * 40
    a_pred = [1] * 20 + [0] * 20 + [0] * 40
    b_true = [1] * 20 + [1 if labels_known else np.nan] * 20 + [0] * 40
    b_pred = [1] * 10 + [0] * 10 + [1] * 20 + [0] * 40
    y_true = np.array((a_true + b_true) * k, dtype=float)
    y_pred = np.array((a_pred + b_pred) * k)
    groups = np.array((["A"] * 80 + ["B"] * 80) * k)
    return y_true, y_pred, groups


def test_a_missing_label_refuses_the_label_metrics_and_keeps_the_selection_metrics():
    gate = ModelFairnessGate(
        config=GateConfig(
            metrics=[EOD, FPR, PPD, DPD, DIR],
            thresholds={EOD: 0.1, FPR: 0.1, PPD: 0.1, DPD: 0.2, DIR: 0.5},
        )
    )
    y_true, y_pred, groups = _monitor_case(labels_known=False)
    decision = gate.evaluate(y_true, y_pred, groups)

    # Before: equalized_odds_difference 0.0 within, approved, success.
    for metric in (EOD, FPR, PPD):
        ev = _ev(decision, metric)
        assert ev.verdict == "could_not_check", (metric, ev.value)
        assert (
            "y_true holds 1200 of 9600 row(s) that are not a 0 or 1 (for example nan)" in ev.message
        )
    assert decision.approved is False
    assert (
        ModelFairnessGate(config=gate.config).create_github_check(decision)["conclusion"]
        == "failure"
    )

    # Not an over-refusal: the two metrics that never read the label are measured
    # over every row. A selects 20 of 80, B 30 of 80.
    dpd, dir_ = _ev(decision, DPD), _ev(decision, DIR)
    assert dpd.value == pytest.approx(30 / 80 - 20 / 80)
    assert dpd.verdict == "within"
    assert dir_.value == pytest.approx((20 / 80) / (30 / 80))
    assert dir_.verdict == "within"


def test_the_same_rows_with_every_label_known_measure_the_real_gap():
    gate = ModelFairnessGate(config=GateConfig(metrics=[EOD], thresholds={EOD: 0.1}))
    y_true, y_pred, groups = _monitor_case(labels_known=True)
    ev = _ev(gate.evaluate(y_true, y_pred, groups), EOD)
    # TPR A 20/40, B 30/40; FPR 0 in both.
    assert ev.value == pytest.approx(30 / 40 - 20 / 40)
    assert ev.verdict == "beyond"


def test_the_selection_ratio_is_computed_over_every_row_not_only_the_labelled_ones():
    # A: 100 rows, 50 selected, all labelled. B: 40 labelled rows with 10 selected
    # and 60 unlabelled rows with 40 selected, so B selects 50 of 100 as well and
    # the ratio is 1.0. Over B's labelled rows alone it would be (10/40)/(50/100) =
    # 0.5, which is what the canonical function computed when it was handed the
    # labels with missing_strategy="exclude".
    k = 30
    a_true, a_pred = [1, 0] * 50, [1] * 50 + [0] * 50
    b_true = [1, 0] * 20 + [np.nan] * 60
    b_pred = [1] * 10 + [0] * 30 + [1] * 40 + [0] * 20
    y_true = np.array((a_true + b_true) * k, dtype=float)
    y_pred = np.array((a_pred + b_pred) * k)
    groups = np.array((["A"] * 100 + ["B"] * 100) * k)
    decision = ModelFairnessGate(
        config=GateConfig(metrics=[DIR, DPD], thresholds={DIR: 0.8, DPD: 0.1})
    ).evaluate(y_true, y_pred, groups)
    assert _ev(decision, DIR).value == pytest.approx((50 / 100) / (50 / 100))
    assert _ev(decision, DPD).value == pytest.approx(50 / 100 - 50 / 100)


def test_a_label_that_is_not_binary_refuses_only_the_label_metrics():
    y_true = _y_true().copy()
    y_true[7] = 2
    preds = np.r_[np.repeat([1, 0], [1000, 1000]), np.repeat([1, 0], [1000, 1000])]
    gate = ModelFairnessGate(config=GateConfig(metrics=[EOD, DPD], thresholds={EOD: 0.1, DPD: 0.1}))
    decision = gate.evaluate(y_true, preds, _two_groups())
    assert _ev(decision, EOD).verdict == "could_not_check"
    assert "y_true holds 1 of 4000" in _ev(decision, EOD).message
    assert _ev(decision, DPD).value == pytest.approx(1000 / N - 1000 / N)
    assert _ev(decision, DPD).verdict == "within"


def test_a_clean_fair_model_is_still_approved():
    # Healthy control for the whole guard: 0/1 everywhere, 1000 of 2000 selected in
    # each group, so the gap is 0.0 and its 90% interval sits well inside 0.1.
    preds = np.r_[np.tile([1, 0], N // 2), np.tile([1, 0], N // 2)]
    decision = ModelFairnessGate().evaluate(_y_true(), preds, _two_groups())
    assert decision.approved is True
    assert decision.status is GateStatus.APPROVED
    assert _ev(decision, DPD).value == pytest.approx(0.0, abs=1e-12)


SCALE = 60


def _cells():
    sex = np.repeat(np.array(["f"] * 200 + ["m"] * 200), SCALE)
    race = np.repeat(np.array((["x"] * 100 + ["y"] * 100) * 2), SCALE)
    fair = np.repeat(np.array([i % 2 for i in range(400)]), SCALE)
    return sex, race, fair


def test_hierarchical_and_policy_entry_points_inherit_the_refusal():
    sex, race, fair = _cells()
    scores = np.where(fair == 1, 0.7, 0.3)
    gate = ModelFairnessGate(config=GateConfig(metrics=[DPD], thresholds={DPD: 0.1}))
    hconfig = HierarchicalGateConfig(default_intersection_threshold_multiplier=1.0)

    decision = gate.evaluate_hierarchical(
        fair, scores, {"sex": sex, "race": race}, hierarchical_config=hconfig
    )
    assert decision.approved is False
    assert decision.level_results
    for level, level_decision in decision.level_results.items():
        assert _ev(level_decision, DPD).verdict == "could_not_check", level
    assert gate.create_github_check(decision)["conclusion"] == "failure"

    policy = CoveragePolicy(
        policy_id="p",
        version="1",
        required_attributes=["sex", "race"],
        required_intersections=[("race", "sex")],
        required_metrics={DPD: 0.1},
        min_group_size=30,
    )
    policy_decision = gate.evaluate_against_policy(
        policy, fair, scores, {"sex": sex, "race": race}, hierarchical_config=hconfig
    )
    assert policy_decision.permitted is False
    assert policy_decision.items
    for item in policy_decision.items:
        assert item.state is CoverageState.INSUFFICIENT_EVIDENCE, item
        assert item.outcome is MeasuredOutcome.NOT_MEASURED, item

    # Control: the same cells as 0/1 decisions are measured and permitted.
    control = gate.evaluate_against_policy(
        policy, fair, fair, {"sex": sex, "race": race}, hierarchical_config=hconfig
    )
    assert control.permitted is True
    assert all(item.satisfied for item in control.items)


# --- Defect 2: a point beyond its bound with an interval inside it --------------


INSIDE = MetricInterval(0.02, 0.09, 0.01, 0.11, "bootstrap_percentile")


def test_evaluate_from_metrics_blocks_a_point_beyond_its_bound_whatever_its_interval_says():
    gate = ModelFairnessGate(config=GateConfig(metrics=[DPD], thresholds={DPD: 0.1}))
    decision = gate.evaluate_from_metrics({DPD: 0.105}, intervals={DPD: INSIDE})
    ev = _ev(decision, DPD)
    assert decision.approved is False
    assert ev.verdict == "beyond"
    assert ev.passed is False
    assert ev.interval_read is False
    assert "outside its own 90% interval" in ev.interval_problem
    assert "Fail" in _row(decision, DPD) and "Pass" not in _row(decision, DPD)
    assert gate.create_github_check(decision)["conclusion"] == "failure"

    # Control: a point inside its bound with that kind of interval is approved.
    ok = gate.evaluate_from_metrics(
        {DPD: 0.05}, intervals={DPD: MetricInterval(0.02, 0.08, 0.01, 0.09, "b")}
    )
    assert ok.approved is True
    assert _ev(ok, DPD).verdict == "within"


def test_evaluate_blocks_a_measured_point_beyond_its_bound_with_a_supplied_interval_inside_it():
    # 1000 of 2000 selected in a and 764 of 2000 in b: a gap of 0.118 against 0.1.
    preds = np.r_[np.repeat([1, 0], [1000, 1000]), np.repeat([1, 0], [764, 1236])]
    gate = ModelFairnessGate(config=GateConfig(metrics=[DPD], thresholds={DPD: 0.1}))
    decision = gate.evaluate(
        _y_true(),
        preds,
        _two_groups(),
        intervals={DPD: MetricInterval(0.02, 0.095, 0.01, 0.2, "b")},
    )
    ev = _ev(decision, DPD)
    assert ev.value == pytest.approx(1000 / N - 764 / N)
    assert decision.approved is False
    assert ev.verdict == "beyond"


# --- Defect 3: the row every report shares ---------------------------------------


def _contradicting(value=0.105, passed=True, verdict="within"):
    return MetricEvaluation(
        metric_name=DPD, value=value, threshold=0.1, passed=passed, verdict=verdict
    )


def test_no_row_reads_pass_for_a_value_its_own_bound_calls_a_breach():
    decision = GateDecision(
        approved=True,
        status=GateStatus.APPROVED,
        metric_evaluations=[_contradicting()],
        blocking_reasons=[],
        warnings=[],
    )
    row = _row(decision, DPD)
    assert "Pass" not in row and "Fail" in row
    card = [
        line
        for line in FairnessReportCard(decision).to_markdown().splitlines()
        if line.startswith(f"| {DPD} |")
    ]
    assert card and "**FAIL**" in card[0] and "Pass" not in card[0]

    # The hierarchical renderers read the same resolver.
    sex, race, fair = _cells()
    gate = ModelFairnessGate(config=GateConfig(metrics=[DPD], thresholds={DPD: 0.1}))
    hier = gate.evaluate_hierarchical(
        fair,
        fair,
        {"sex": sex},
        hierarchical_config=HierarchicalGateConfig(check_intersections=False),
    )
    hier.level_results["overall"].metric_evaluations[0] = _contradicting()
    overall = [
        line for line in hier.to_markdown_report().splitlines() if line.startswith(f"| {DPD} |")
    ]
    assert overall and "Pass" not in overall[0] and "Fail" in overall[0]
    hcard = FairnessReportCard(hier).to_markdown()
    assert "#### overall: Failed Metrics" in hcard


def test_a_verdict_of_beyond_is_never_rendered_pass_either():
    decision = GateDecision(
        approved=True,
        status=GateStatus.APPROVED,
        metric_evaluations=[_contradicting(value=0.05, verdict="beyond")],
        blocking_reasons=[],
        warnings=[],
    )
    assert "Pass" not in _row(decision, DPD)


def test_a_genuine_pass_still_renders_pass():
    decision = GateDecision(
        approved=True,
        status=GateStatus.APPROVED,
        metric_evaluations=[_contradicting(value=0.05)],
        blocking_reasons=[],
        warnings=[],
    )
    assert "Pass" in _row(decision, DPD)


# --- SEMI-PROVEN units: holding pins ----------------------------------------------


def _policy(**over):
    kw = dict(
        policy_id="p",
        version="1",
        required_attributes=["sex"],
        required_intersections=[],
        required_metrics={DPD: 0.1},
        min_group_size=30,
    )
    kw.update(over)
    return CoveragePolicy(**kw)


def test_coverage_item_to_dict_keeps_not_measured_and_inconclusive_apart_from_pass():
    # sabotage: '"outcome": "pass" if self.outcome is MeasuredOutcome.NOT_MEASURED'.
    sex, race, fair = _cells()
    gate = ModelFairnessGate(config=GateConfig(metrics=[DPD], thresholds={DPD: 0.1}))
    decision = gate.evaluate_against_policy(
        _policy(required_attributes=["sex", "age"]),
        fair,
        fair,
        {"sex": sex},
    )
    absent = next(i for i in decision.items if i.attributes == ("age",))
    assert absent.state is CoverageState.INPUT_ABSENT
    d = absent.to_dict()
    assert d["outcome"] == "not_measured"
    assert d["state"] == "input_absent"
    assert d["satisfied"] is False
    assert d["value"] is None
    measured = next(i for i in decision.items if i.attributes == ("sex",))
    assert measured.to_dict()["outcome"] == "pass"  # control


def _inconclusive_decision():
    # Two groups of 60, 30 and 32 selected: a gap of 2/60 = 0.0333 whose interval
    # reaches across the policy bound of 0.1.
    sex = np.array(["f"] * 60 + ["m"] * 60)
    y = np.r_[np.repeat([1, 0], [30, 30]), np.repeat([1, 0], [32, 28])]
    gate = ModelFairnessGate(config=GateConfig(metrics=[DPD], thresholds={DPD: 0.1}))
    return gate.evaluate_against_policy(
        _policy(),
        y,
        y,
        {"sex": sex},
        hierarchical_config=HierarchicalGateConfig(default_intersection_threshold_multiplier=1.0),
    )


def test_assess_coverage_reports_an_inconclusive_comparison_as_insufficient_evidence():
    # sabotage: 'if outcome is MeasuredOutcome.INCONCLUSIVE:' -> 'if False:'.
    decision = _inconclusive_decision()
    item = next(i for i in decision.items if i.attributes == ("sex",))
    assert item.value == pytest.approx(32 / 60 - 30 / 60)
    assert item.outcome is MeasuredOutcome.INCONCLUSIVE
    assert item.state is CoverageState.INSUFFICIENT_EVIDENCE
    assert "could not be verified against the policy bound" in item.reason
    assert "measured breach" not in item.reason
    assert item.to_dict()["outcome"] == "inconclusive"
    assert decision.permitted is False


def _breach_decision():
    # 500 rows per group, 400 and 100 selected: a measured breach of 0.6, ASSESSED
    # (configured as strictly as the policy, every group large enough).
    sex = np.array(["f"] * 500 + ["m"] * 500)
    y = np.r_[np.repeat([1, 0], [400, 100]), np.repeat([1, 0], [100, 400])]
    gate = ModelFairnessGate(config=GateConfig(metrics=[DPD], thresholds={DPD: 0.1}))
    return gate.evaluate_against_policy(_policy(), y, y, {"sex": sex})


def test_policy_decision_counts_a_measured_failure_as_a_gap():
    # sabotage: gaps -> [i for i in items if i.state is not CoverageState.ASSESSED].
    decision = _breach_decision()
    item = next(i for i in decision.items if i.attributes == ("sex",))
    assert item.state is CoverageState.ASSESSED
    assert item.outcome is MeasuredOutcome.FAIL
    assert item.value == pytest.approx(400 / 500 - 100 / 500)
    assert item in decision.gaps
    assert len(decision.gaps) == len(decision.items)
    assert f"0 of {len(decision.items)} required item(s) assessed and passing" in decision.summary
    assert decision.summary.startswith("NOT PERMITTED")


def test_policy_decision_to_dict_serialises_a_refusal_as_not_permitted():
    # sabotage: '"permitted": True'.
    refused = _breach_decision().to_dict()
    assert refused["permitted"] is False
    assert refused["reasons"]
    json.dumps(refused, allow_nan=False)
    sex, race, fair = _cells()
    clean = ModelFairnessGate(
        config=GateConfig(metrics=[DPD], thresholds={DPD: 0.1})
    ).evaluate_against_policy(_policy(), fair, fair, {"sex": sex})
    assert clean.to_dict()["permitted"] is True  # control


def test_scope_level_to_dict_keeps_an_unconfigured_threshold_as_none():
    # sabotage: '{k: (v if v is not None else 0.0) ...}', a zero-tolerance bound.
    gate = ModelFairnessGate(config=GateConfig(metrics=[DPD, EOD], thresholds={DPD: 0.1}))
    preds = np.r_[np.tile([1, 0], N // 2), np.tile([1, 0], N // 2)]
    decision = gate.evaluate(_y_true(), preds, _two_groups())
    level = decision.evaluated_scope.levels[0].to_dict()
    assert level["thresholds"][EOD] is None
    assert level["thresholds"][DPD] == pytest.approx(0.1)
    assert decision.to_dict()["evaluated_scope"]["levels"][0]["thresholds"][EOD] is None


def test_metric_evaluation_keeps_an_unrecorded_verdict_as_none():
    # sabotage (class): the dataclass default 'verdict = "within"';
    # sabotage (to_dict): '"verdict": self.verdict or "within"'.
    hand_built = MetricEvaluation(metric_name=DPD, value=0.05, threshold=0.1, passed=True)
    assert hand_built.verdict is None
    assert hand_built.to_dict()["verdict"] is None
    # Control: every verdict the gate records travels unchanged.
    for verdict in ("within", "beyond", "inconclusive", "could_not_check"):
        ev = MetricEvaluation(
            metric_name=DPD, value=0.05, threshold=0.1, passed=False, verdict=verdict
        )
        assert ev.to_dict()["verdict"] == verdict


def _skipped_and_passed():
    # Three groups of 10; group c's predictions are all NaN, so the worst-case gap
    # is unmeasurable and the suite reports SKIPPED. The control drops group c.
    suite = FairnessTestSuite(["g"], metrics=[DPD], thresholds={DPD: 0.5})
    y = np.tile([0, 1], 15)
    preds = np.r_[np.ones(10), np.r_[np.ones(5), np.zeros(5)], np.full(10, np.nan)]
    groups = np.array(["a"] * 10 + ["b"] * 10 + ["c"] * 10)
    skipped = suite.test_predictions(y, preds, groups, raise_on_failure=False)[0]
    # The control at 30 rows a group (same rates): the suite's group-size floor
    # (fix wave R-01) withholds a pass below the gate's 30.
    passed = suite.test_predictions(
        np.tile(y[:20], 3), np.tile(preds[:20], 3), np.tile(groups[:20], 3), raise_on_failure=False
    )[0]
    return skipped, passed


def test_fairness_test_result_does_not_count_a_skip_as_a_pass():
    # sabotage: 'self.status in (Status.PASSED, Status.SKIPPED)'.
    skipped, passed = _skipped_and_passed()
    assert skipped.status is Status.SKIPPED
    assert skipped.passed is False
    assert passed.status is Status.PASSED
    assert passed.passed is True
    assert passed.actual_value == pytest.approx(10 / 10 - 5 / 10)
    for status in (Status.FAILED, Status.ERROR, Status.SKIPPED):
        assert FairnessTestResult("t", status, DPD).passed is False


def test_fairness_test_result_to_dict_keeps_skipped_and_the_missing_value():
    # sabotage: status skipped serialised as "passed"; a NaN actual_value as 0.0.
    skipped, passed = _skipped_and_passed()
    d = skipped.to_dict()
    assert d["status"] == "skipped"
    value = d["actual_value"]
    assert value is None or (isinstance(value, float) and math.isnan(value)), value
    assert passed.to_dict()["status"] == "passed"
    assert passed.to_dict()["actual_value"] == pytest.approx(0.5)


# --- Out of batch: a drift threshold that cannot fire ------------------------------


def _drift(threshold):
    groups = np.array(["a"] * 200 + ["b"] * 200)
    preds = np.r_[np.ones(200), np.zeros(200)]  # a gap of 1.0 against a baseline of 0.0
    monitor = BiasMonitor(
        baseline_metrics={DPD: 0.0},
        config=MonitorConfig(drift_threshold=threshold, min_samples_for_alert=10),
    )
    return monitor, monitor.log_batch(preds, None, groups, batch_id="b")


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), None, 1.0, 2.0])
def test_a_drift_threshold_no_drift_can_exceed_is_could_not_check(threshold):
    monitor, result = _drift(threshold)
    assert result.could_not_check == [DPD]
    assert monitor.get_drift_status() == {DPD: None}
    assert "OK" not in repr(result)
    assert [a.drift_type.value for a in result.alerts] == ["not_measurable"]
    assert "drift could not be checked" in result.alerts[0].message
    # The drift itself was measured; only grading it was impossible.
    assert result.alerts[0].drift_magnitude == pytest.approx(1.0 - 0.0)
    assert result.metrics[DPD] == pytest.approx(1.0)


@pytest.mark.parametrize("threshold", [0.05, 0.99, -0.1])
def test_a_usable_drift_threshold_still_detects_the_drift(threshold):
    monitor, result = _drift(threshold)
    assert result.could_not_check == []
    assert monitor.get_drift_status() == {DPD: True}
    assert [a.drift_type.value for a in result.alerts] == ["metric_drift"]


# --- Follow-up: the monitor and the test suite read labels as the gate does --------


def _entry_point_dpd(entry, y_pred):
    """(value, refusal reason or None) for demographic_parity_difference at one entry point."""
    y_true = _y_true()
    groups = _two_groups()
    if entry == "gate":
        ev = _ev(ModelFairnessGate().evaluate(y_true, y_pred, groups), DPD)
        return ev.value, (ev.message if ev.verdict == "could_not_check" else None)
    if entry == "monitor":
        monitor = BiasMonitor(
            baseline_metrics={DPD: 0.0}, config=MonitorConfig(min_samples_for_alert=10)
        )
        with pytest.warns(UserWarning) if _unreadable(y_pred) else contextlib.nullcontext():
            result = monitor.log_batch(y_pred, y_true, groups)
        if DPD in result.could_not_check:
            return result.metrics[DPD], result.alerts[0].message
        return result.metrics[DPD], None
    suite = FairnessTestSuite(["g"], metrics=[DPD], thresholds={DPD: 0.5})
    r = suite.test_predictions(y_true, y_pred, groups, raise_on_failure=False)[0]
    return r.actual_value, (r.message if r.status is Status.SKIPPED else None)


def _unreadable(y_pred):
    try:
        return not np.isin(np.asarray(y_pred, dtype=float), (0.0, 1.0)).all()
    except (TypeError, ValueError):
        return True


ENTRY_POINTS = ["gate", "monitor", "suite"]
_BASE = np.r_[np.repeat([1, 0], [600, N - 600]), np.repeat([1, 0], [200, N - 200])]


@pytest.mark.parametrize("entry", ENTRY_POINTS)
@pytest.mark.parametrize(
    "spelling",
    [
        lambda a: a.astype(int),
        lambda a: a.astype(bool),
        lambda a: a.astype(float),
        lambda a: np.where(a == 1, "1", "0"),
    ],
    ids=["int", "bool", "float", "numeric-string"],
)
def test_every_entry_point_measures_every_spelling_of_zero_and_one_alike(entry, spelling):
    # 600 of 2000 selected in a, 200 of 2000 in b. Before, "1"/"0" measured 0.0 on
    # the gate and raised TypeError on the monitor and the suite.
    value, refused = _entry_point_dpd(entry, spelling(_BASE))
    assert refused is None
    assert value == pytest.approx(600 / N - 200 / N)


@pytest.mark.parametrize("entry", ENTRY_POINTS)
@pytest.mark.parametrize(
    "bad, shown",
    [
        (lambda a: np.where(a == 1, 0.8, 0.2) + np.linspace(0, 0.01, a.size), "0.8"),
        (lambda a: np.where(a == 1, "yes", "no"), "'yes'"),
    ],
    ids=["scores", "yes-no"],
)
def test_every_entry_point_refuses_predictions_that_are_not_decisions(entry, bad, shown):
    # Before, the monitor and the suite published the mean-score gap (here about
    # 0.12) as demographic_parity_difference, and raised TypeError on "yes"/"no".
    value, refused = _entry_point_dpd(entry, bad(_BASE))
    assert value is None or math.isnan(value)
    assert refused is not None
    assert f"y_pred holds {2 * N} of {2 * N} row(s) that are not a 0 or 1" in refused
    assert shown in refused


def _monitor_case_text_labels(missing: bool):
    y_true, y_pred, groups = _monitor_case(labels_known=not missing)
    text = np.array(["nan" if v != v else str(int(v)) for v in y_true], dtype=object)
    return text, y_pred, groups


def test_the_monitor_and_the_suite_read_text_labels_and_refuse_missing_ones():
    for missing in (False, True):
        y_true, y_pred, groups = _monitor_case_text_labels(missing)
        monitor = BiasMonitor(
            baseline_metrics={DPD: 0.0, EOD: 0.0},
            config=MonitorConfig(min_samples_for_alert=10, metrics_to_monitor=[DPD, EOD]),
        )
        suite = FairnessTestSuite(["g"], metrics=[DPD, EOD], thresholds={DPD: 0.5, EOD: 0.5})
        with warnings_ctx(missing):
            result = monitor.log_batch(y_pred, y_true, groups)
        dpd_r, eod_r = suite.test_predictions(y_true, y_pred, groups, raise_on_failure=False)
        # The selection gap never reads the label: A 20 of 80, B 30 of 80.
        assert result.metrics[DPD] == pytest.approx(30 / 80 - 20 / 80)
        assert dpd_r.actual_value == pytest.approx(30 / 80 - 20 / 80)
        if missing:
            assert math.isnan(result.metrics[EOD]) and EOD in result.could_not_check
            alert = next(a for a in result.alerts if a.metric_name == EOD)
            assert "y_true holds 1200 of 9600 row(s) that are not a 0 or 1" in alert.message
            assert eod_r.status is Status.SKIPPED
            assert "y_true holds 1200 of 9600" in eod_r.message
        else:
            # TPR A 20/40, B 30/40, read off "1"/"0" text labels.
            assert result.metrics[EOD] == pytest.approx(30 / 40 - 20 / 40)
            assert eod_r.actual_value == pytest.approx(30 / 40 - 20 / 40)


def warnings_ctx(expect):
    return pytest.warns(UserWarning) if expect else contextlib.nullcontext()


def test_drift_alert_to_dict_is_strict_json_with_null_for_an_unmeasured_magnitude():
    scores = np.where(_BASE == 1, 0.8, 0.3)
    monitor = BiasMonitor(
        baseline_metrics={DPD: 0.0}, config=MonitorConfig(min_samples_for_alert=10)
    )
    with pytest.warns(UserWarning):
        alert = monitor.log_batch(scores, _y_true(), _two_groups()).alerts[0]
    d = alert.to_dict()
    assert d["drift_type"] == "not_measurable"
    assert "drift_magnitude" in d and d["drift_magnitude"] is None
    assert "current_value" in d and d["current_value"] is None
    assert d["baseline_value"] == pytest.approx(0.0)
    json.dumps(d, allow_nan=False)
    # Control: a measured drift keeps its numbers.
    measured = _drift(0.05)[1].alerts[0].to_dict()
    assert measured["drift_magnitude"] == pytest.approx(1.0 - 0.0)
    assert measured["current_value"] == pytest.approx(1.0)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), None])
def test_monitor_config_to_dict_is_strict_json_with_null_for_an_unusable_number(threshold):
    d = MonitorConfig(drift_threshold=threshold, alert_cooldown_seconds=float("nan")).to_dict()
    assert "drift_threshold" in d and d["drift_threshold"] is None
    assert "alert_cooldown_seconds" in d and d["alert_cooldown_seconds"] is None
    json.dumps(d, allow_nan=False)
    control = MonitorConfig().to_dict()
    assert control["drift_threshold"] == pytest.approx(0.05)
    assert control["alert_cooldown_seconds"] == pytest.approx(3600.0)
