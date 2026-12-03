"""Fix wave P2-11: threshold analysis and fairness-aware training.

Each class pins one audit finding with the defect's own input, a healthy control
that proves real data is still measured, and expected values recomputed here
rather than copied from the output.

1. ThresholdAnalyzer.__init__ read no labels: probability-valued y_true was
   truncated to 0 and 1/2-coded labels scored label 1 as positive.
2. analyze_threshold(5.0) approved nobody and reported parity satisfied.
3. find_feasible_region / find_optimal_threshold / full_analysis accepted a
   tolerance no disparity can exceed.
4. The NOT A SEARCH caveat fired only for one decision; identical scores give
   two (approve-all, reject-all) and the report and the explanation said
   nothing.
5. The range registry lacked false_positive_parity (and the in-processing
   names), so ThresholdConstraint graded a tolerance of 2.0 on an FPR gap.
6. The in-processing constraint layer had no vacuity check at all.
7. FeasibleThresholds: pop, copy, | and the JSON form lost not_assessable.
8. FairnessTrainingAnalyzer.evaluate_baseline scored probabilities and 1/2
   labels as a measured accuracy.
9. generate_recommendation dropped a numpy.bool_(True) satisfying method.
10. baseline_comparison_summary compared different metrics on the two sides
    and scored probabilities as a measured accuracy of 0.0.
11. Small renderers: FairnessTrainingReport.summary truncation, the NaN line
    in ThresholdResult.summary, MethodComparison.to_dict.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import warnings

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics._metric_direction import (
    BoundRole,
    metric_value_range,
    vacuous_bound_reason,
)
from vfairness.exceptions import ConfigurationError, InvalidDataError
from vfairness.in_processing.analyzer import (
    FairnessTrainingAnalyzer,
    FairnessTrainingReport,
    MethodComparison,
    TrainingRecommendation,
    baseline_comparison_summary,
)
from vfairness.in_processing.constraints import base as inproc_base
from vfairness.post_processing.threshold_optimization.analyzer import ThresholdAnalyzer
from vfairness.post_processing.threshold_optimization.constraints import (
    FairnessConstraintType,
    FeasibleThresholds,
    compute_constraint_violation,
)
from vfairness.post_processing.threshold_optimization.optimizer import (
    GroupThresholdOptimizer,
    ThresholdConstraint,
    ThresholdResult,
)


def _caught(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(w.message) for w in rec]


def _scored_groups(n=200, seed=3):
    """Labels, continuous scores and two equal groups, with A scored higher."""
    rng = np.random.default_rng(seed)
    groups = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
    probs = np.concatenate([rng.uniform(0.3, 0.99, n // 2), rng.uniform(0.01, 0.7, n // 2)])
    labels = (rng.uniform(size=n) < probs).astype(int)
    return labels, probs, groups


def _separated(n=200, seed=5):
    """Every A score in [0.6, 0.99], every B score in [0.01, 0.4]."""
    rng = np.random.default_rng(seed)
    groups = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
    probs = np.concatenate([rng.uniform(0.6, 0.99, n // 2), rng.uniform(0.01, 0.4, n // 2)])
    labels = rng.integers(0, 2, n)
    return labels, probs, groups


# ── 1. labels that are not labels ──────────────────────────────────────────


class TestTheAnalyzerReadsItsLabels:
    @pytest.mark.parametrize("seed", [0, 1])
    def test_probability_valued_labels_are_refused_as_a_swap(self, seed):
        labels, probs, groups = _scored_groups(seed=seed)
        soft = np.random.default_rng(seed).uniform(0.0, 0.99, len(labels))
        with pytest.raises(ValueError, match="non-integral"):
            ThresholdAnalyzer(soft, probs, groups)
        # One soft label among integers is enough.
        one_soft = labels.astype(float)
        one_soft[7] = 0.5
        with pytest.raises(ValueError, match="non-integral"):
            ThresholdAnalyzer(one_soft, probs, groups)

    @pytest.mark.parametrize(
        "recode",
        [
            lambda y: y + 1,
            lambda y: np.where(y == 1, 1, -1),
            lambda y: np.where(y == 1, "yes", "no"),
        ],
        ids=["1/2", "-1/1", "yes/no"],
    )
    def test_labels_off_the_0_1_scale_are_refused(self, recode):
        labels, probs, groups = _scored_groups()
        with pytest.raises(InvalidDataError, match="not a 0 or 1"):
            ThresholdAnalyzer(recode(labels), probs, groups)

    def test_an_object_column_with_a_missing_label_is_refused(self):
        labels, probs, groups = _scored_groups()
        with_none = labels.astype(object)
        with_none[4] = None
        with pytest.raises(InvalidDataError, match="not a finite label"):
            ThresholdAnalyzer(with_none, probs, groups)

    def test_control_every_spelling_of_0_1_measures_the_same_matrix(self):
        labels, probs, groups = _scored_groups()
        pred = (probs >= 0.5).astype(int)
        expected = {
            "tp": int(((labels == 1) & (pred == 1)).sum()),
            "tn": int(((labels == 0) & (pred == 0)).sum()),
            "fp": int(((labels == 0) & (pred == 1)).sum()),
            "fn": int(((labels == 1) & (pred == 0)).sum()),
        }
        for spelling in (labels, labels.astype(float), labels.astype(bool), labels.astype(str)):
            result = ThresholdAnalyzer(spelling, probs, groups).analyze_threshold(0.5)
            assert result.confusion_matrix == expected


# ── 2. a cut that puts every row on one side ───────────────────────────────


class TestAConstantDecisionIsNotParity:
    @pytest.mark.parametrize(
        "threshold,side", [(5.0, "rejects"), (1.01, "rejects"), (-1.0, "approves")]
    )
    def test_rate_gap_verdicts_are_withdrawn_and_the_reason_is_said(self, threshold, side):
        labels, probs, groups = _scored_groups()
        result, messages = _caught(
            lambda: ThresholdAnalyzer(labels, probs, groups).analyze_threshold(
                threshold,
                [
                    "demographic_parity",
                    "equalized_odds",
                    "equal_opportunity",
                    "false_positive_parity",
                ],
            )
        )
        assert any(f"{side} every row" in m for m in messages), messages
        for name, violation in result.constraint_violations.items():
            assert violation.is_satisfied is None, name
            assert math.isnan(violation.violation), name
        # What IS true of this decision stays: nobody (or everybody) approved.
        approved = result.confusion_matrix["tp"] + result.confusion_matrix["fp"]
        assert approved == (0 if side == "rejects" else len(labels))

    def test_predictive_parity_at_approve_all_is_the_base_rate_gap_and_stays(self):
        labels, probs, groups = _scored_groups()
        result, _ = _caught(
            lambda: ThresholdAnalyzer(labels, probs, groups).analyze_threshold(
                0.0, ["predictive_parity"]
            )
        )
        rate_a = labels[groups == "A"].mean()
        rate_b = labels[groups == "B"].mean()
        pp = result.constraint_violations["predictive_parity"]
        assert pp.violation == pytest.approx(abs(rate_a - rate_b))
        assert pp.is_satisfied is bool(abs(rate_a - rate_b) <= 0.05)

    def test_control_an_interior_threshold_is_measured(self):
        labels, probs, groups = _scored_groups()
        result, messages = _caught(
            lambda: ThresholdAnalyzer(labels, probs, groups).analyze_threshold(0.5)
        )
        assert not any("every row" in m for m in messages)
        dp = result.constraint_violations["demographic_parity"]
        sel = {g: (probs[groups == g] >= 0.5).mean() for g in ("A", "B")}
        assert dp.violation == pytest.approx(abs(sel["A"] - sel["B"]))
        assert dp.is_satisfied is False


# ── 3. a tolerance no disparity can exceed ─────────────────────────────────


GRADED = [
    "demographic_parity",
    "equalized_odds",
    "equal_opportunity",
    "predictive_parity",
    "false_positive_parity",
]


class TestTheAnalyzerRefusesAVacuousTolerance:
    @pytest.mark.parametrize("constraint", GRADED)
    @pytest.mark.parametrize("tolerance", [1.0, 2.0, 100.0])
    def test_every_sweep_entry_point_refuses(self, constraint, tolerance):
        labels, probs, groups = _separated()
        analyzer = ThresholdAnalyzer(labels, probs, groups)
        for call in (
            lambda: analyzer.find_feasible_region(constraint, tolerance=tolerance),
            lambda: analyzer.find_optimal_threshold(constraint, tolerance=tolerance),
            lambda: analyzer.full_analysis(constraints=[constraint], tolerance=tolerance),
        ):
            with pytest.raises(ValueError, match="cannot grade"):
                call()

    def test_control_a_breachable_tolerance_is_searched_and_measured(self):
        labels, probs, groups = _separated()
        analyzer = ThresholdAnalyzer(labels, probs, groups)
        # 0.999 can be exceeded by a gap of 1.0, so it is a real bound. At 0.05
        # the separated fixture is measured infeasible at every interior cut and
        # feasible only where every row falls on one side.
        region, _ = _caught(
            lambda: analyzer.find_feasible_region("demographic_parity", tolerance=0.999)
        )
        assert region.status == "feasible"
        result, _ = _caught(
            lambda: analyzer.find_optimal_threshold("demographic_parity", tolerance=0.05)
        )
        sel = {g: (probs[groups == g] >= result["optimal_threshold"]).mean() for g in ("A", "B")}
        assert abs(sel["A"] - sel["B"]) <= 0.05 + 1e-12


# ── 4. NOT A SEARCH on two all-or-nothing decisions ────────────────────────


class TestASweepThatSeparatesNothingSaysSo:
    @pytest.mark.parametrize(
        "scores",
        [
            lambda n: np.full(n, 0.5),
            lambda n: np.full(n, 0.37),
            lambda n: np.tile([0.3, 0.7], n // 2),
        ],
        ids=["all 0.5", "all 0.37", "two values"],
    )
    def test_summary_and_recommendations_carry_the_caveat(self, scores):
        labels, _, groups = _scored_groups()
        probs = scores(len(labels))
        report, _ = _caught(
            lambda: ThresholdAnalyzer(labels, probs, groups).full_analysis(
                constraints=["demographic_parity"]
            )
        )
        region = report.feasible_regions["demographic_parity"]
        assert region.score_resolution_sufficient is False
        assert region.n_distinct_decisions >= 2
        text = report.summary()
        regions_section = text.split("Feasible Regions:")[1].split("Recommendations:")[0]
        region_line = next(
            line
            for line in regions_section.splitlines()
            if line.strip().startswith("demographic_parity:")
        )
        assert "NOT A SEARCH" in region_line
        assert any("NOT A SEARCH" in rec for rec in report.recommendations)

    def test_explanation_carries_the_caveat_and_is_not_info(self):
        labels, _, groups = _scored_groups()
        expl, _ = _caught(
            lambda: ThresholdAnalyzer(labels, np.full(len(labels), 0.5), groups).get_explanation()
        )
        assert "NOT A SEARCH" in expl.summary
        assert expl.severity != "info"

    def test_control_continuous_scores_carry_no_caveat(self):
        labels, probs, groups = _scored_groups()
        analyzer = ThresholdAnalyzer(labels, probs, groups)
        report, _ = _caught(lambda: analyzer.full_analysis(constraints=["demographic_parity"]))
        assert report.feasible_regions["demographic_parity"].score_resolution_sufficient is True
        assert "NOT A SEARCH" not in report.summary()
        assert not any("NOT A SEARCH" in rec for rec in report.recommendations)
        expl, _ = _caught(lambda: analyzer.get_explanation(report))
        assert "NOT A SEARCH" not in expl.summary


# ── 5. every graded constraint name has a range ────────────────────────────


def _graded_threshold_constraints():
    """The constraint types compute_constraint_violation actually grades."""
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    pred = np.array([0, 1, 1, 1, 0, 0, 1, 1])
    s = np.array(["a"] * 4 + ["b"] * 4)
    graded, refused = [], []
    for ct in FairnessConstraintType:
        try:
            _caught(lambda: compute_constraint_violation(y, pred, s, ct))
        except ValueError:
            refused.append(ct.value)
        else:
            graded.append(ct.value)
    return graded, refused


class TestEveryGradedConstraintIsInTheRangeRegistry:
    def test_the_threshold_layer(self):
        graded, refused = _graded_threshold_constraints()
        # The two the module does not grade are refused downstream, so a range
        # is not needed for them; if one becomes graded it lands in `graded`.
        assert sorted(refused) == ["calibration", "custom"]
        for name in graded:
            assert metric_value_range(name) == (0.0, 1.0), name
            assert vacuous_bound_reason(name, 1.0, BoundRole.THRESHOLD) is not None, name
            assert vacuous_bound_reason(name, 0.999, BoundRole.THRESHOLD) is None, name
            with pytest.raises(ValueError, match="cannot grade"):
                ThresholdConstraint(FairnessConstraintType(name), 1.0)
            with pytest.raises(ValueError, match="cannot grade"):
                GroupThresholdOptimizer(constraint=name, tolerance=2.0)
            assert ThresholdConstraint(FairnessConstraintType(name), 0.5).tolerance == 0.5

    def test_the_in_processing_layer(self):
        difference_classes = [
            cls
            for cls in vars(inproc_base).values()
            if isinstance(cls, type)
            and issubclass(cls, inproc_base.BaseFairnessConstraint)
            and cls is not inproc_base.BaseFairnessConstraint
            and "difference" in cls.supported_bound_types
        ]
        assert len(difference_classes) == 4
        for cls in difference_classes:
            assert metric_value_range(cls.rate_gap_metric) == (0.0, 1.0), cls
            for tolerance in (1.0, 2.0):
                with pytest.raises(ConfigurationError, match="cannot grade"):
                    cls(tolerance=tolerance)
            assert cls(tolerance=0.999).tolerance == 0.999
        for name in (
            "demographic_parity",
            "equalized_odds",
            "equal_opportunity",
            "fpr_parity",
            "tpr_parity",
        ):
            with pytest.raises(ConfigurationError, match="cannot grade"):
                inproc_base.create_constraint(name, tolerance=2.0)
            assert inproc_base.create_constraint(name, tolerance=0.1).tolerance == 0.1
        # The ratio bound keeps its own rule: tolerance 1.0 there is a real bound.
        assert inproc_base.BoundedGroupLossConstraint(tolerance=1.0).tolerance == 1.0

    def test_false_positive_parity_end_to_end(self):
        labels, probs, groups = _separated()
        with pytest.raises(ValueError, match="cannot grade 'false_positive_parity'"):
            GroupThresholdOptimizer(constraint="false_positive_parity", tolerance=2.0)
        # Control: a real tolerance is measured, and 0.0 can fail.
        opt, _ = _caught(
            lambda: GroupThresholdOptimizer(constraint="false_positive_parity", tolerance=0.0).fit(
                y_true=labels, y_prob=probs, sensitive_attr=groups
            )
        )
        assert opt.result_.is_feasible in (True, False)


class TestTheTrainingAnalyzerRefusesAVacuousTolerance:
    @pytest.mark.parametrize(
        "constraint", ["demographic_parity", "equalized_odds", "equal_opportunity", "fpr_parity"]
    )
    def test_refused_at_construction(self, constraint):
        labels, _, groups = _scored_groups()
        X = np.random.default_rng(0).normal(size=(len(labels), 3))
        with pytest.raises(ConfigurationError, match="cannot grade"):
            FairnessTrainingAnalyzer(
                X, labels, groups, fairness_constraint=constraint, tolerance=2.0
            )

    def test_control_a_real_tolerance_measures_the_breach(self):
        labels, _, groups = _scored_groups()
        X = np.random.default_rng(0).normal(size=(len(labels), 3))
        pred = (groups == "A").astype(int)
        result = FairnessTrainingAnalyzer(X, labels, groups, tolerance=0.05).evaluate_baseline(
            y_pred=pred
        )
        assert result.fairness_violation == pytest.approx(1.0)
        assert result.constraint_satisfied is False


# ── 7. FeasibleThresholds keeps the groups it could not assess ─────────────


def _feasible():
    return FeasibleThresholds(
        {"a": [0.1, 0.2], "c": [0.3]},
        not_assessable={"b": "b has no negatives, so FPR is 0/0"},
        unmeasurable_thresholds={"a": 2},
    )


class TestFeasibleThresholdsDoors:
    def test_pop_of_an_unassessed_group_raises_the_could_not_check(self):
        ft = _feasible()
        with pytest.raises(KeyError, match="NOT assessed"):
            ft.pop("b", [])
        with pytest.raises(KeyError, match="NOT assessed"):
            ft.pop("b")
        assert ft.not_assessable == {"b": "b has no negatives, so FPR is 0/0"}

    def test_copy_and_or_keep_not_assessable(self):
        ft = _feasible()
        for clone in (ft.copy(), ft | {}, copy.copy(ft)):
            assert isinstance(clone, FeasibleThresholds)
            assert clone.not_assessable == ft.not_assessable
            with pytest.raises(KeyError, match="NOT assessed"):
                clone.get("b", [])
        # A copy is a copy: mutating it leaves the original alone.
        clone = ft.copy()
        clone["a"].append(0.9)
        clone.not_assessable["z"] = "x"
        assert ft["a"] == [0.1, 0.2] and "z" not in ft.not_assessable

    def test_the_json_form_carries_not_assessable(self):
        ft = _feasible()
        decoded = json.loads(json.dumps(ft.to_dict()))
        assert decoded["not_assessable"] == {"b": "b has no negatives, so FPR is 0/0"}
        assert decoded["feasible"] == {"a": [0.1, 0.2], "c": [0.3]}
        assert decoded["unmeasurable_thresholds"] == {"a": 2}
        assert decoded["all_groups_assessed"] is False

    def test_control_assessed_and_absent_keys_behave_as_a_dict(self):
        ft = _feasible()
        assert ft.pop("c") == [0.3]
        assert ft.pop("missing", "default") == "default"
        assert FeasibleThresholds({"a": [0.5]}).to_dict()["all_groups_assessed"] is True


# ── 8. evaluate_baseline reads predictions on the label scale ──────────────


class TestEvaluateBaselineScale:
    def _analyzer(self, labels=None):
        y, _, groups = _scored_groups()
        X = np.random.default_rng(1).normal(size=(len(y), 3))
        return FairnessTrainingAnalyzer(X, y if labels is None else labels, groups), y

    @pytest.mark.parametrize(
        "make_pred",
        [
            lambda y, rng: rng.uniform(size=len(y)),
            lambda y, rng: np.where(y == 1, 0.8, 0.2),
            lambda y, rng: np.where(y == 1, "yes", "no"),
        ],
        ids=["probabilities", "two-valued scores", "yes/no"],
    )
    def test_predictions_off_the_scale_are_refused(self, make_pred):
        analyzer, y = self._analyzer()
        with pytest.raises(ValueError, match="not a 0 or 1"):
            analyzer.evaluate_baseline(y_pred=make_pred(y, np.random.default_rng(2)))

    def test_labels_coded_1_2_against_0_1_predictions_are_refused(self):
        y, _, groups = _scored_groups()
        analyzer, _ = self._analyzer(labels=y + 1)
        with pytest.raises(ValueError, match="y holds"):
            analyzer.evaluate_baseline(y_pred=y)

    def test_control_0_1_predictions_are_measured(self):
        analyzer, y = self._analyzer()
        rng = np.random.default_rng(4)
        pred = np.where(rng.uniform(size=len(y)) < 0.8, y, 1 - y)
        for spelling in (pred, pred.astype(float), pred.astype(bool)):
            result = analyzer.evaluate_baseline(y_pred=spelling)
            assert result.accuracy == pytest.approx(float(np.mean(pred == y)))
            assert result.parameters["accuracy_measured"] is True


# ── 9. a numpy boolean is a set flag ───────────────────────────────────────


class TestGenerateRecommendationReadsNumpyFlags:
    def _analyzer(self):
        y, _, groups = _scored_groups()
        X = np.zeros((len(y), 2))
        return FairnessTrainingAnalyzer(X, y, groups)

    @pytest.mark.parametrize("flag", [np.bool_(True), True])
    def test_the_better_satisfying_method_wins_whatever_its_flag_type(self, flag):
        rec, _ = _caught(
            lambda: self._analyzer().generate_recommendation(
                [MethodComparison("A", 0.9, 0.01, flag), MethodComparison("B", 0.7, 0.03, True)]
            )
        )
        assert rec.recommended_method == "A"
        assert rec.priority == "high"
        assert rec.alternative_methods == ["B"]
        assert rec.expected_tradeoff["accuracy"] == pytest.approx(0.9)

    def test_control_unset_and_unknown_flags_do_not_satisfy(self):
        rec, _ = _caught(
            lambda: self._analyzer().generate_recommendation(
                [
                    MethodComparison("A", 0.9, 0.2, np.bool_(False)),
                    MethodComparison("B", 0.95, None, None),
                    MethodComparison("C", 0.6, 0.03, np.bool_(True)),
                ]
            )
        )
        assert rec.recommended_method == "C"

    def test_a_numpy_degenerate_flag_is_excluded(self):
        rec, messages = _caught(
            lambda: self._analyzer().generate_recommendation(
                [
                    MethodComparison(
                        "Collapsed",
                        0.95,
                        0.0,
                        True,
                        parameters={"degenerate_constant_predictions": np.bool_(True)},
                    ),
                    MethodComparison("Real", 0.8, 0.02, True),
                ]
            )
        )
        assert rec.recommended_method == "Real"
        assert any("collapsed" in m for m in messages)


# ── 10. baseline_comparison_summary compares one metric ────────────────────


_YT = np.array([0, 1] * 20)
_SENS = {"g": np.array(["f", "m"] * 20)}


class TestBaselineComparisonComparesOneMetric:
    def test_a_nan_first_metric_does_not_switch_metrics(self):
        before = {
            "accuracy": 0.8,
            "demographic_parity_difference": float("nan"),
            "equalized_odds_difference": 0.40,
        }
        after = {
            "accuracy": 0.78,
            "demographic_parity_difference": 0.10,
            "equalized_odds_difference": 0.50,
        }
        out, _ = _caught(lambda: baseline_comparison_summary(_YT, _YT, _YT, _SENS, before, after))
        assert out["violation_metric"] == "equalized_odds_difference"
        assert out["fairness_gain"] == pytest.approx(0.40 - 0.50)
        assert out["fairness_improved"] is False
        assert "increased disparity" in out["verdict"]
        assert "equalized_odds_difference" in out["verdict"]

    def test_key_order_does_not_change_the_answer(self):
        before = {
            "accuracy": 0.8,
            "demographic_parity_difference": 0.30,
            "equalized_odds_difference": 0.20,
        }
        after = {
            "accuracy": 0.78,
            "equalized_odds_difference": 0.25,
            "demographic_parity_difference": 0.35,
        }
        out, _ = _caught(lambda: baseline_comparison_summary(_YT, _YT, _YT, _SENS, before, after))
        assert out["violation_metric"] == "demographic_parity_difference"
        assert out["fairness_gain"] == pytest.approx(0.30 - 0.35)
        assert out["fairness_improved"] is False

    def test_no_metric_on_both_sides_is_not_assessed(self):
        before = {"accuracy": 0.8, "demographic_parity_difference": 0.30}
        after = {"accuracy": 0.78, "equalized_odds_difference": 0.10}
        out, messages = _caught(
            lambda: baseline_comparison_summary(_YT, _YT, _YT, _SENS, before, after)
        )
        assert out["violation_metric"] is None
        assert out["fairness_improved"] is None
        assert math.isnan(out["fairness_gain"])
        assert "NOT ASSESSED" in out["verdict"]
        assert any("BOTH sides" in m for m in messages)

    def test_control_the_same_metric_on_both_sides_is_measured(self):
        before = {
            "accuracy": 0.8,
            "demographic_parity_difference": 0.30,
            "equalized_odds_difference": 0.20,
        }
        after = {
            "accuracy": 0.78,
            "demographic_parity_difference": 0.10,
            "equalized_odds_difference": 0.15,
        }
        out, _ = _caught(lambda: baseline_comparison_summary(_YT, _YT, _YT, _SENS, before, after))
        assert out["violation_metric"] == "demographic_parity_difference"
        assert out["fairness_gain"] == pytest.approx(0.20)
        assert out["fairness_improved"] is True
        assert out["baseline"]["violation"] == pytest.approx(0.30)
        assert out["fair"]["violation"] == pytest.approx(0.10)


class TestBaselineComparisonScoresOnTheLabelScale:
    @pytest.mark.parametrize(
        "labels,fair",
        [
            (_YT, np.random.default_rng(0).uniform(size=40)),
            (_YT, np.where(_YT == 1, "yes", "no")),
            (_YT + 1, _YT),
            (np.where(_YT == 1, "approved", "denied"), np.where(_YT == 1, "approved", "maybe")),
        ],
        ids=["probabilities", "yes/no", "1/2 labels", "a third value"],
    )
    def test_off_scale_predictions_are_not_a_measured_accuracy(self, labels, fair):
        out, messages = _caught(lambda: baseline_comparison_summary(labels, labels, fair, _SENS))
        assert out["accuracy_measured"] is False
        assert math.isnan(out["fair"]["accuracy"])
        assert all(entry["acc_measured"] is False for entry in out["per_group_impact"])
        assert any("coincidences" in m for m in messages)

    def test_control_text_labels_with_text_predictions_are_measured(self):
        labels = np.where(_YT == 1, "approved", "denied")
        rng = np.random.default_rng(1)
        flip = rng.uniform(size=40) < 0.25
        fair = np.where(flip, np.where(labels == "approved", "denied", "approved"), labels)
        out, _ = _caught(lambda: baseline_comparison_summary(labels, labels, fair, _SENS))
        assert out["accuracy_measured"] is True
        assert out["fair"]["accuracy"] == pytest.approx(float(np.mean(fair == labels)))
        assert out["accuracy_cost"] == pytest.approx(1.0 - float(np.mean(fair == labels)))


# ── 11. small renderers ────────────────────────────────────────────────────


def _report(n_issues, n_actions=1):
    return FairnessTrainingReport(
        timestamp="2026-11-29T00:00:00",
        data_info={"n_samples": 90, "n_groups": 6},
        task_type="classification",
        baseline_metrics={
            "accuracy": 0.8,
            "fairness_violation": 0.3,
            "constraint_satisfied": False,
        },
        fairness_analysis={},
        method_comparisons=[],
        recommendation=TrainingRecommendation("N/A", "low", "none"),
        tradeoff_analysis={},
        critical_issues=[
            {"type": "Small Group", "description": f"group {i} is small"} for i in range(n_issues)
        ],
        action_items=[f"action {i}" for i in range(n_actions)],
    )


class TestSmallRenderers:
    @pytest.mark.parametrize("n_issues", [6, 8, 12])
    def test_truncated_critical_issues_are_counted(self, n_issues):
        text = _report(n_issues, n_actions=7).summary()
        assert f"and {n_issues - 5} more critical issue(s)" in text
        assert "and 2 more action item(s)" in text
        assert f"group {n_issues - 1} is small" not in text

    def test_control_a_short_list_has_no_more_line(self):
        text = _report(5, n_actions=5).summary()
        assert "more critical issue" not in text and "more action item" not in text
        assert "group 4 is small" in text

    def test_threshold_result_summary_says_not_measured_for_nan(self):
        result = ThresholdResult(
            global_threshold=0.5,
            group_thresholds={},
            constraint_violations=[],
            performance_metrics={"accuracy": 0.8123, "recall": float("nan")},
            is_feasible=True,
        )
        text = result.summary()
        assert "recall: NOT MEASURED" in text
        assert "nan" not in text
        assert "accuracy: 0.8123" in text

    def test_method_comparison_to_dict_drops_nothing_and_substitutes_nothing(self):
        params = {
            "accuracy_measured": False,
            "accuracy_not_measured_reason": "why",
            "constraint_evaluated": False,
        }
        unmeasured = MethodComparison("x", float("nan"), None, None, parameters=params).to_dict()
        assert unmeasured["fairness_violation"] is None
        assert unmeasured["constraint_satisfied"] is None
        assert unmeasured["parameters"] == params
        assert set(unmeasured) == {f.name for f in dataclasses.fields(MethodComparison)}
        # Control: a measured 0.0 stays 0.0 and a measured verdict stays.
        measured = MethodComparison("y", 0.9, 0.0, True, parameters={"k": 1}).to_dict()
        assert measured["fairness_violation"] == 0.0 and measured["fairness_violation"] is not None
        assert measured["constraint_satisfied"] is True
        assert measured["parameters"] == {"k": 1}
