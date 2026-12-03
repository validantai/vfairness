"""Fix wave G2-04: what the second examiner of batch G2-04 proved, pinned.

The G2 examiner of the CI/CD batch overturned nine grades. Eight were defects:
a policy that accepted a minimum no value can meet, two intersection builders
whose ``"_"`` join merged different cells, a gate explanation that cleared a
CONDITIONAL decision, a monitor with no group-size floor, a test suite (and
``assert_fairness`` through it) that passed a bound no value can breach, and a
data validator that published the group MEANS of a 1/2-coded label as outcome
rates. The ninth, ``GateDecision.summary``, was honest and had no pin on its
CONDITIONAL branch. Out of batch: plain-list attributes refused by the gate,
the monitor and the suite; a hierarchy with zero attributes blaming
``check_single_attributes``; and a refused string threshold crashing every
renderer that formatted it.

Every section has a healthy control proving real data is still measured, and the
expected numbers are recomputed here from the rows, never copied from the output.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError
from vfairness.operations.cicd.coverage import CoveragePolicy, CoverageState, MeasuredOutcome
from vfairness.operations.cicd.gate import (
    FairnessReportCard,
    GateStatus,
    HierarchicalGateConfig,
    ModelFairnessGate,
    _intersection_cells,
)
from vfairness.operations.cicd.monitor import BiasMonitor, MonitorConfig
from vfairness.operations.cicd.testing import FairnessTestSuite, assert_fairness
from vfairness.operations.cicd.testing import TestStatus as SuiteStatus
from vfairness.operations.cicd.validator import DataBiasValidator

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _block(rate: float, n: int) -> np.ndarray:
    k = int(round(rate * n))
    return np.r_[np.ones(k), np.zeros(n - k)].astype(int)


def _cell_rates(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """True per-cell selection rates, keyed by the value TUPLE (never a label)."""
    return {
        (x, z): float(y[(a == x) & (b == z)].mean())
        for x, z in sorted(set(zip(a.tolist(), b.tolist())))
    }


# ---------------------------------------------------------------------------
# 1. CoveragePolicy: a required minimum above the metric's range
# ---------------------------------------------------------------------------


class TestAPolicyMinimumNoValueCanMeet:
    @pytest.mark.parametrize("bound", [1.0000001, 1.2, 1.25, 5.0])
    @pytest.mark.parametrize("metric", ["disparate_impact_ratio", "demographic_parity_ratio"])
    def test_a_minimum_above_the_range_is_refused(self, metric, bound):
        with pytest.raises(ConfigurationError, match="can be met by no value"):
            CoveragePolicy("p", "1", ("sex",), {metric: bound})

    @pytest.mark.parametrize("bound", [0.5, 0.8, 1.0])
    def test_a_minimum_inside_the_range_is_kept(self, bound):
        policy = CoveragePolicy("p", "1", ("sex",), {"disparate_impact_ratio": bound})
        assert policy.required_metrics == {"disparate_impact_ratio": pytest.approx(bound)}

    def test_a_metric_with_no_declared_range_is_not_refused(self):
        # equal_opportunity_ratio is higher-is-better by its suffix and has no
        # declared range, so nothing can be shown about 1.2 being unreachable.
        policy = CoveragePolicy("p", "1", ("sex",), {"equal_opportunity_ratio": 1.2})
        assert policy.required_metrics["equal_opportunity_ratio"] == pytest.approx(1.2)

    def test_healthy_control_a_fair_model_passes_a_reachable_minimum(self):
        n = 4000
        sex = np.array(["m"] * (n // 2) + ["f"] * (n // 2))
        y = np.tile([0, 1], n // 2)
        rates = [y[sex == s].mean() for s in ("m", "f")]
        assert min(rates) / max(rates) == pytest.approx(1.0)
        gate = ModelFairnessGate(
            metrics=["disparate_impact_ratio"], thresholds={"disparate_impact_ratio": 0.8}
        )
        decision = gate.evaluate_against_policy(
            CoveragePolicy("p", "1", ("sex",), {"disparate_impact_ratio": 0.8}),
            y,
            y,
            {"sex": sex},
            hierarchical_config=HierarchicalGateConfig(check_intersections=False),
        )
        (item,) = decision.items
        assert item.state is CoverageState.ASSESSED
        assert item.outcome is MeasuredOutcome.PASS
        assert item.value == pytest.approx(1.0)
        assert decision.permitted is True


# ---------------------------------------------------------------------------
# 2. One collision-free cell key for the hierarchy and the policy check
# ---------------------------------------------------------------------------


REGION_AREA_COLLIDING = (
    ["north", "north_east", "north", "north_east"],
    ["east_urban", "urban", "urban", "east_urban"],
)


def _cells(regions, areas, sizes, rates):
    region = np.concatenate([[r] * n for r, n in zip(regions, sizes)])
    area = np.concatenate([[a] * n for a, n in zip(areas, sizes)])
    y = np.concatenate([_block(p, n) for p, n in zip(rates, sizes)])
    return region, area, y


class TestTheCellKey:
    @pytest.mark.parametrize(
        "left,right",
        [
            (("north", "east_urban"), ("north_east", "urban")),
            (("a_", "b"), ("a", "_b")),
            (("a\\", "_b"), ("a\\_", "b")),
            (("x_y_z", "w"), ("x", "y_z_w")),
        ],
    )
    def test_two_different_cells_never_share_a_label(self, left, right):
        attrs = {"p": [left[0], right[0]], "q": [left[1], right[1]]}
        labels = _intersection_cells(attrs, ("p", "q"))
        assert labels[0] != labels[1]
        # And the bare join that stood here did merge them.
        assert "_".join(left) == "_".join(right)

    def test_labels_without_an_underscore_are_unchanged(self):
        # The labels a caller already reads (per_intersection_thresholds keys,
        # SmallSampleWarning.group_name) stay byte-identical.
        attrs = {"gender": ["Female", "Male", 1], "race": ["Black", "White", 2.5]}
        labels = _intersection_cells(attrs, ("gender", "race"))
        assert labels.tolist() == ["Female_Black", "Male_White", "1_2.5"]

    def test_three_attributes_are_one_label_per_distinct_tuple(self):
        rng = np.random.default_rng(7)
        values = ["a", "a_", "_a", "a_b", "b", "_", "\\", "\\_"]
        attrs = {k: rng.choice(values, 2000).tolist() for k in ("p", "q", "r")}
        labels = _intersection_cells(attrs, ("p", "q", "r"))
        tuples = list(zip(attrs["p"], attrs["q"], attrs["r"]))
        assert len(set(labels.tolist())) == len(set(tuples))


class TestTheHierarchyMeasuresTheRealCells:
    def test_an_intersection_gap_merged_away_by_the_label_is_measured(self):
        region, area, y = _cells(*REGION_AREA_COLLIDING, [300] * 4, [0.9, 0.1, 0.5, 0.5])
        true_gap = max(_cell_rates(y, region, area).values()) - min(
            _cell_rates(y, region, area).values()
        )
        assert true_gap == pytest.approx(0.8)
        decision = ModelFairnessGate().evaluate_hierarchical(
            y,
            y,
            {"region": region, "area": area},
            hierarchical_config=HierarchicalGateConfig(
                check_overall=False, check_single_attributes=False
            ),
        )
        (evaluation,) = decision.level_results["intersection:region_x_area"].metric_evaluations
        assert evaluation.value == pytest.approx(true_gap)
        assert evaluation.verdict == "beyond"
        assert decision.approved is False

    def test_small_cells_merged_by_the_label_are_named_on_their_own(self):
        region, area, y = _cells(*REGION_AREA_COLLIDING, [20, 20, 200, 200], [0.5] * 4)
        decision = ModelFairnessGate().evaluate_hierarchical(y, y, {"region": region, "area": area})
        sizes = sorted(w.sample_size for w in decision.small_sample_warnings)
        assert sizes == [20, 20]

    def test_healthy_control_distinct_values_measure_the_same_gap(self):
        region, area, y = _cells(
            ["n", "ne", "n", "ne"], ["eu", "u", "u", "eu"], [300] * 4, [0.9, 0.1, 0.5, 0.5]
        )
        decision = ModelFairnessGate().evaluate_hierarchical(
            y,
            y,
            {"region": region, "area": area},
            hierarchical_config=HierarchicalGateConfig(
                check_overall=False, check_single_attributes=False
            ),
        )
        (evaluation,) = decision.level_results["intersection:region_x_area"].metric_evaluations
        assert evaluation.value == pytest.approx(0.8)

    def test_healthy_control_a_fair_intersection_is_still_approved(self):
        region, area, y = _cells(*REGION_AREA_COLLIDING, [400] * 4, [0.5] * 4)
        decision = ModelFairnessGate().evaluate_hierarchical(y, y, {"region": region, "area": area})
        assert decision.status is GateStatus.APPROVED
        assert decision.small_sample_warnings == []


class TestThePolicyCountsTheRealCells:
    def _policy_decision(self, regions, areas, sizes):
        region, area, y = _cells(regions, areas, sizes, [0.5] * 4)
        policy = CoveragePolicy(
            "p",
            "1",
            ("region", "area"),
            {"demographic_parity_difference": 0.2},
            (("region", "area"),),
        )
        gate = ModelFairnessGate(thresholds={"demographic_parity_difference": 0.1})
        return gate.evaluate_against_policy(
            policy,
            y,
            y,
            {"region": region, "area": area},
            hierarchical_config=HierarchicalGateConfig(
                default_intersection_threshold_multiplier=1.0
            ),
        )

    def test_two_small_cells_are_insufficient_evidence_not_a_pass(self):
        decision = self._policy_decision(*REGION_AREA_COLLIDING, [20, 20, 200, 200])
        item = decision.items[-1]
        assert item.attributes == ("region", "area")
        assert item.state is CoverageState.INSUFFICIENT_EVIDENCE
        assert sorted(n for _, n in item.undersized) == [20, 20]
        assert decision.permitted is False

    def test_healthy_control_large_cells_are_assessed(self):
        decision = self._policy_decision(*REGION_AREA_COLLIDING, [200] * 4)
        item = decision.items[-1]
        assert item.state is CoverageState.ASSESSED
        assert item.undersized == ()


# ---------------------------------------------------------------------------
# 3. GateDecision.summary: the CONDITIONAL branch
# ---------------------------------------------------------------------------


def _fair_rows(n=2000):
    group = np.array(["a"] * (n // 2) + ["b"] * (n // 2))
    y = np.tile([0, 1], n // 2)
    return y, y.copy(), group


def _conditional_gate():
    return ModelFairnessGate(
        metrics=["demographic_parity_difference", "auroc_parity"],
        thresholds={"demographic_parity_difference": 0.1, "auroc_parity": 0.1},
        blocking_metrics=["demographic_parity_difference"],
    )


class TestTheSummaryOfAConditionalDecision:
    def test_a_conditional_decision_says_it_has_warnings(self):
        decision = _conditional_gate().evaluate(*_fair_rows())
        assert decision.status is GateStatus.CONDITIONAL
        assert decision.approved is True
        assert decision.summary == f"APPROVED with {len(decision.warnings)} warning(s)"
        assert len(decision.warnings) == 1
        assert "All fairness requirements met" not in decision.summary

    def test_healthy_control_a_fully_measured_pass_says_all_met(self):
        decision = ModelFairnessGate().evaluate(*_fair_rows())
        assert decision.status is GateStatus.APPROVED
        assert decision.summary == "APPROVED - All fairness requirements met"


# ---------------------------------------------------------------------------
# 4. ModelFairnessGate.get_explanation
# ---------------------------------------------------------------------------


class TestTheGateExplanation:
    def test_a_conditional_decision_is_not_cleared_and_not_all_passing(self):
        gate = _conditional_gate()
        report = gate.get_explanation(gate.evaluate(*_fair_rows()))
        assert report.summary == "Gate status: CONDITIONAL. 1/2 metrics pass."
        assert report.severity == "medium"
        assert "All metrics pass." not in report.recommendations
        assert any("auroc_parity" in r for r in report.recommendations)
        card = report.explanations[0]
        assert "cleared for deployment" not in card.recommendation
        assert "1 of 2" in card.recommendation
        auroc = next(e for e in report.explanations if e.metric_name.endswith("auroc_parity"))
        assert "could not be checked" in auroc.recommendation
        assert "Improve" not in auroc.recommendation

    def test_a_refused_baseline_inside_the_threshold_is_not_told_to_improve(self):
        decision = ModelFairnessGate(require_improvement=True).evaluate(*_fair_rows())
        (evaluation,) = decision.metric_evaluations
        assert evaluation.value == pytest.approx(0.0) and evaluation.threshold == 0.1
        report = ModelFairnessGate().get_explanation(decision)
        row = report.explanations[1]
        assert "Improve" not in row.recommendation
        assert "inside its threshold" in row.recommendation

    def test_an_inconclusive_metric_is_not_told_to_improve(self):
        y = np.r_[np.ones(425), np.zeros(75), np.ones(312), np.zeros(68)].astype(int)
        group = np.array(["a"] * 500 + ["b"] * 380)
        gap = abs(425 / 500 - 312 / 380)
        decision = ModelFairnessGate(thresholds={"demographic_parity_difference": 0.05}).evaluate(
            y, y, group
        )
        (evaluation,) = decision.metric_evaluations
        assert evaluation.value == pytest.approx(gap)
        assert evaluation.verdict == "inconclusive"
        row = ModelFairnessGate().get_explanation(decision).explanations[1]
        assert "could not decide" in row.recommendation

    def test_healthy_control_a_clean_pass_and_a_real_breach(self):
        gate = ModelFairnessGate()
        clean = gate.get_explanation(gate.evaluate(*_fair_rows()))
        assert clean.severity == "info"
        assert clean.recommendations == ["All metrics pass."]
        assert "cleared for deployment" in clean.explanations[0].recommendation

        n = 1000
        group = np.array(["a"] * n + ["b"] * n)
        y = np.r_[_block(0.8, n), _block(0.2, n)]
        breach = gate.evaluate(y, y, group)
        assert breach.metric_evaluations[0].verdict == "beyond"
        report = gate.get_explanation(breach)
        assert report.severity == "high"
        assert report.explanations[1].recommendation == (
            "Improve demographic_parity_difference to meet the threshold."
        )


# ---------------------------------------------------------------------------
# 5. BiasMonitor.log_batch: a group-size floor, and plain lists
# ---------------------------------------------------------------------------


class TestTheMonitorFloor:
    def test_a_one_row_group_is_not_read_as_stable(self):
        y = np.ones(200, dtype=int)
        group = np.array(["a"] * 199 + ["b"])
        monitor = BiasMonitor(baseline_metrics={"demographic_parity_difference": 0.0})
        result = monitor.log_batch(y, None, group)
        assert result.metrics["demographic_parity_difference"] == pytest.approx(0.0)
        assert result.could_not_check == ["demographic_parity_difference"]
        assert monitor.get_drift_status() == {"demographic_parity_difference": None}
        assert monitor.drift_detected() is True
        (alert,) = result.alerts
        assert alert.drift_type.value == "not_measurable"
        assert "'b' n=1" in alert.message

    def test_equalized_odds_on_one_positive_label_is_not_read_as_stable(self):
        group = np.array(["a"] * 200 + ["b"] * 200)
        y_true = np.r_[np.tile([0, 1], 100), [1] + [0] * 199]
        assert int(((group == "b") & (y_true == 1)).sum()) == 1
        monitor = BiasMonitor(
            baseline_metrics={"equalized_odds_difference": 0.0},
            config=MonitorConfig(metrics_to_monitor=["equalized_odds_difference"]),
        )
        result = monitor.log_batch(y_true.copy(), y_true, group)
        assert result.metrics["equalized_odds_difference"] == pytest.approx(0.0)
        assert monitor.get_drift_status() == {"equalized_odds_difference": None}
        assert "true label is 1" in result.alerts[0].message

    def test_a_measured_drift_on_a_small_group_is_still_a_drift(self):
        y = np.r_[np.tile([0, 1], 100)[:199], [0]].astype(int)
        group = np.array(["a"] * 199 + ["b"])
        monitor = BiasMonitor(baseline_metrics={"demographic_parity_difference": 0.0})
        result = monitor.log_batch(y, None, group)
        expected = y[group == "a"].mean() - y[group == "b"].mean()
        assert result.metrics["demographic_parity_difference"] == pytest.approx(expected)
        assert monitor.get_drift_status() == {"demographic_parity_difference": True}
        assert result.could_not_check == []

    def test_healthy_control_large_groups_are_measured_and_stable(self):
        group = np.array(["a"] * 100 + ["b"] * 100)
        y = np.tile([0, 1], 100)
        monitor = BiasMonitor(baseline_metrics={"demographic_parity_difference": 0.0})
        result = monitor.log_batch(y, None, group)
        assert result.could_not_check == []
        assert monitor.get_drift_status() == {"demographic_parity_difference": False}

    def test_healthy_control_a_floor_of_one_switches_it_off(self):
        y = np.ones(200, dtype=int)
        group = np.array(["a"] * 199 + ["b"])
        monitor = BiasMonitor(
            baseline_metrics={"demographic_parity_difference": 0.0}, min_group_size=1
        )
        monitor.log_batch(y, None, group)
        assert monitor.get_drift_status() == {"demographic_parity_difference": False}

    @pytest.mark.parametrize("bad", [0, -3, 2.5, float("nan"), True, "30", None])
    def test_an_unusable_floor_is_refused(self, bad):
        with pytest.raises(ConfigurationError):
            MonitorConfig(min_group_size=bad)

    def test_the_floor_is_on_the_config_dict(self):
        config = MonitorConfig(min_group_size=np.int64(50))
        assert config.to_dict()["min_group_size"] == 50
        json.dumps(config.to_dict(), allow_nan=False)


# ---------------------------------------------------------------------------
# 6. Plain lists on the gate, the monitor and the suite
# ---------------------------------------------------------------------------


def _list_rows():
    rng = np.random.default_rng(3)
    group = ["a"] * 200 + ["b"] * 200
    y_pred = rng.integers(0, 2, 400).tolist()
    y_true = rng.integers(0, 2, 400).tolist()
    arr = np.array(group)
    expected = abs(np.mean(np.array(y_pred)[arr == "a"]) - np.mean(np.array(y_pred)[arr == "b"]))
    return y_true, y_pred, group, expected


class TestPlainLists:
    def test_the_gate_measures_a_list_attribute(self):
        y_true, y_pred, group, expected = _list_rows()
        from_list = ModelFairnessGate().evaluate(y_true, y_pred, group)
        from_array = ModelFairnessGate().evaluate(
            np.array(y_true), np.array(y_pred), np.array(group)
        )
        assert from_list.metric_evaluations[0].value == pytest.approx(expected)
        assert from_list.metric_evaluations[0].verdict == from_array.metric_evaluations[0].verdict
        assert from_list.metric_evaluations[0].verdict != "could_not_check"

    def test_the_hierarchy_measures_list_attributes(self):
        g1 = ["m"] * 500 + ["f"] * 500
        g2 = ["x", "y"] * 500
        y = [0, 1] * 500
        decision = ModelFairnessGate().evaluate_hierarchical(y, y, {"sex": g1, "race": g2})
        values = {k: v.metric_evaluations[0].value for k, v in decision.level_results.items()}
        assert values["attr:sex"] == pytest.approx(0.0)
        assert values["attr:race"] == pytest.approx(1.0)
        assert values["overall"] == pytest.approx(0.0)

    def test_the_monitor_measures_a_list_attribute(self):
        y_true, y_pred, group, expected = _list_rows()
        monitor = BiasMonitor(baseline_metrics={"demographic_parity_difference": expected})
        result = monitor.log_batch(y_pred, None, group)
        assert result.metrics["demographic_parity_difference"] == pytest.approx(expected)
        assert result.could_not_check == []

    def test_the_suite_measures_a_list_attribute(self):
        y_true, y_pred, group, expected = _list_rows()
        suite = FairnessTestSuite(["g"], thresholds={"demographic_parity_difference": 0.5})
        (result,) = suite.test_predictions(y_true, y_pred, group, raise_on_failure=False)
        assert result.actual_value == pytest.approx(expected)
        assert result.status is SuiteStatus.PASSED


# ---------------------------------------------------------------------------
# 7. FairnessTestSuite / assert_fairness: a bound no value can breach
# ---------------------------------------------------------------------------


def _max_gap_rows():
    group = np.array(["a"] * 200 + ["b"] * 200)
    y = np.r_[np.ones(200), np.zeros(200)].astype(int)
    gap = y[group == "a"].mean() - y[group == "b"].mean()
    assert gap == pytest.approx(1.0)
    return y, y.copy(), group


class TestAVacuousSuiteBound:
    @pytest.mark.parametrize("threshold", [1.0, 1.5, 10])
    def test_the_suite_does_not_pass_a_bound_no_gap_can_exceed(self, threshold):
        y_true, y_pred, group = _max_gap_rows()
        suite = FairnessTestSuite(["g"], thresholds={"demographic_parity_difference": threshold})
        (result,) = suite.test_predictions(y_true, y_pred, group, raise_on_failure=False)
        assert result.status is SuiteStatus.SKIPPED
        assert result.actual_value == pytest.approx(1.0)
        assert "not graded" in result.message
        assert suite.get_summary()["status"] != "passed"

    @pytest.mark.parametrize("threshold", [1.0, 1.5, 10])
    def test_assert_fairness_refuses_it(self, threshold):
        with pytest.raises(AssertionError, match="NOT MEASURABLE"):
            assert_fairness(*_max_gap_rows(), threshold=threshold)

    def test_healthy_control_reachable_bounds_still_grade(self):
        y_true, y_pred, group = _max_gap_rows()
        with pytest.raises(AssertionError, match="exceeds threshold"):
            assert_fairness(y_true, y_pred, group, threshold=0.1)
        fair = np.tile([0, 1], 200)
        assert assert_fairness(fair, fair, group, threshold=0.1) is None
        suite = FairnessTestSuite(["g"], thresholds={"demographic_parity_difference": 0.999})
        (result,) = suite.test_predictions(fair, fair, group, raise_on_failure=False)
        assert result.status is SuiteStatus.PASSED


# ---------------------------------------------------------------------------
# 8. DataBiasValidator.validate: a mean is a rate only over 0/1
# ---------------------------------------------------------------------------


def _coded_frame(code_good, code_bad):
    rng = np.random.default_rng(11)
    a = rng.permutation([code_good] * 210 + [code_bad] * 90)
    b = rng.permutation([code_good] * 90 + [code_bad] * 210)
    return pd.DataFrame({"g": ["a"] * 300 + ["b"] * 300, "y": np.r_[a, b], "row": np.arange(600)})


class TestANonBinaryOutcome:
    def test_a_one_two_coded_label_is_not_read_as_rates(self):
        result = DataBiasValidator(["g"]).validate(_coded_frame(1, 2), outcome_column="y")
        types = {i.issue_type for i in result.issues}
        assert "outcome_not_binary" in types
        assert "disparity_not_measurable" in types
        assert "outcome_disparity" not in types
        g = result.metrics["outcome_disparity"]["g"]
        assert g["disparity_measured"] is False
        assert g["outcome_ratio"] is None
        assert result.passed is False
        json.dumps(result.to_dict(), allow_nan=False)

    def test_scores_are_not_read_as_rates(self):
        rng = np.random.default_rng(5)
        df = pd.DataFrame(
            {
                "g": ["a"] * 300 + ["b"] * 300,
                "y": np.r_[rng.uniform(0.51, 0.6, 300), rng.uniform(0.40, 0.49, 300)],
            }
        )
        result = DataBiasValidator(["g"]).validate(df, outcome_column="y")
        assert "outcome_not_binary" in {i.issue_type for i in result.issues}
        assert result.passed is False

    def test_declaring_the_favourable_value_measures_the_real_rates(self):
        df = _coded_frame(1, 2)
        result = DataBiasValidator(["g"]).validate(
            df, outcome_column="y", outcome_favourable_value=1
        )
        expected = {grp: float((df.y[df.g == grp] == 1).mean()) for grp in ("a", "b")}
        g = result.metrics["outcome_disparity"]["g"]
        assert g["outcome_rates"] == pytest.approx(expected)
        assert g["outcome_ratio"] == pytest.approx(expected["a"] / expected["b"])
        assert "outcome_disparity" in {i.issue_type for i in result.issues}
        with pytest.raises(ValueError, match="not one of"):
            DataBiasValidator(["g"]).validate(df, outcome_column="y", outcome_favourable_value=3)

    def test_healthy_control_the_same_rows_coded_zero_one(self):
        df = _coded_frame(1, 0)
        result = DataBiasValidator(["g"]).validate(df, outcome_column="y")
        expected = {grp: float(df.y[df.g == grp].mean()) for grp in ("a", "b")}
        g = result.metrics["outcome_disparity"]["g"]
        assert g["outcome_rates"] == pytest.approx(expected)
        assert g["outcome_ratio"] == pytest.approx(0.7 / 0.3)
        types = {i.issue_type for i in result.issues}
        assert "outcome_disparity" in types and "outcome_not_binary" not in types

    def test_the_quality_report_never_puts_a_pass_tile_beside_it(self):
        from vfairness.operations.cicd.quality_report import build_quality_report

        report = build_quality_report(_coded_frame(1, 2), ["g"], outcome_column="y")
        keys = {c["key"]: c["status"] for c in report["checks"]}
        assert keys.get("vf_outcome_not_binary") == "critical"
        assert "vf_outcome" not in keys
        clean = pd.DataFrame({"g": ["a"] * 300 + ["b"] * 300, "y": [0, 1] * 300, "row": range(600)})
        keys = {c["key"]: c["status"] for c in build_quality_report(clean, ["g"], "y")["checks"]}
        assert keys.get("vf_outcome") == "pass"


# ---------------------------------------------------------------------------
# 9. Zero attributes: the NOT RUN cause names what is true
# ---------------------------------------------------------------------------


class TestZeroAttributes:
    def test_the_cause_is_that_no_attribute_was_supplied(self):
        y = np.tile([0, 1], 100)
        decision = ModelFairnessGate().evaluate_hierarchical(y, y, {})
        assert decision.hierarchical_config.check_single_attributes is True
        report = decision.to_markdown_report()
        card = FairnessReportCard(decision).to_markdown()
        for page in (report, card):
            assert "no protected attribute was supplied" in page
            assert "check_single_attributes is off" not in page

    def test_healthy_control_the_switch_is_named_when_it_is_the_cause(self):
        y = np.tile([0, 1], 100)
        group = np.array(["a"] * 100 + ["b"] * 100)
        decision = ModelFairnessGate().evaluate_hierarchical(
            y,
            y,
            {"g": group},
            hierarchical_config=HierarchicalGateConfig(check_single_attributes=False),
        )
        assert decision.small_sample_check_ran is False
        for page in (decision.to_markdown_report(), FairnessReportCard(decision).to_markdown()):
            assert "check_single_attributes is off" in page


# ---------------------------------------------------------------------------
# 10. A refused string threshold is rendered, not a crash
# ---------------------------------------------------------------------------


class TestARefusedStringThreshold:
    def _decision(self, threshold):
        rng = np.random.default_rng(0)
        group = np.array(["a"] * 200 + ["b"] * 200)
        y_true, y_pred = rng.integers(0, 2, 400), rng.integers(0, 2, 400)
        gate = ModelFairnessGate(thresholds={"demographic_parity_difference": threshold})
        return gate, gate.evaluate(y_true, y_pred, group)

    def test_every_renderer_shows_the_refusal(self):
        gate, decision = self._decision("0.1")
        assert decision.approved is False
        assert decision.metric_evaluations[0].verdict == "could_not_check"
        check = gate.create_github_check(decision)
        assert check["conclusion"] == "failure"
        for page in (
            decision.to_markdown_report(),
            FairnessReportCard(decision).to_markdown(),
            check["output"]["text"],
        ):
            assert "unusable (not a number (str))" in page
        hierarchical = gate.evaluate_hierarchical(
            *self._hierarchical_rows(),
            hierarchical_config=HierarchicalGateConfig(check_intersections=False),
        )
        for page in (
            hierarchical.to_markdown_report(),
            FairnessReportCard(hierarchical).to_markdown(),
            gate.create_github_check(hierarchical)["output"]["text"],
        ):
            assert "unusable (not a number (str))" in page

    def _hierarchical_rows(self):
        group = np.array(["a"] * 200 + ["b"] * 200)
        y = np.tile([0, 1], 200)
        return y, y, {"g": group}

    def test_healthy_control_a_numeric_threshold_prints_as_a_number(self):
        gate, decision = self._decision(0.1)
        rows = [
            line
            for line in decision.to_markdown_report().splitlines()
            if line.startswith("| demographic")
        ]
        assert len(rows) == 1 and "| 0.1000 |" in rows[0]
        assert re.search(r"\| 0\.1000 \|", FairnessReportCard(decision).to_markdown())
