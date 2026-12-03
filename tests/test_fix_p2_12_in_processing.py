"""Fix wave P2-12: in-processing constraints, ensembles, losses and diagnostics.

Each class pins one audit finding with the defect's own input, a healthy
control that proves real data is still measured, and expected values recomputed
here (numpy, by hand) rather than copied from the output.

 0. BaseFairnessConstraint: a tolerance of 1.0 or more on a rate gap (closed
    by the P2-11 wave; reproduced and pinned here as well).
 1. TrainableGroupCalibrator.calibration_loss: (n, 1) logits broadcast against
    (n,) labels; labels {1, 2} and {-1, 1} averaged as outcome frequencies.
 2. BoundedGroupLossConstraint.compute_violation: labels {-1, 1} against 0/1
    decisions scored a perfect classifier as a breach.
 3. The rate constraints read y_true == 1 / == 0 on labels coded {1, 2}.
 4. EnsembleClassifier.predict / ReductionResult.predict: a coalition of
    members carried the vote on the weight scale alone.
 5. EnsembleClassifier.predict_proba / ReductionResult.predict_proba: a
    three-class or {1, 2} member's second column, and off-scale scores.
 6. adversarial_convergence_diagnostics: an omitted majority_share read as 0.5;
    accuracies outside [0, 1] classified.
 7. sklearn_adversarial_debiasing: a protected group of a handful of rows read
    as converged; a negative learning_rate accepted.
 8. Adversary: zero-width layers, dropout -0.5 and 1.0.
 9. AdversarialDebiasingLoss.get_adversary_accuracy: an adversary that cannot
    vary read as a measurement.
10. CounterfactualFairnessLoss.forward: a non-finite counterfactual published
    as an assessed NaN or inf penalty.
11. IndividualFairnessLoss.forward: a negative lipschitz_constant.
12. RegularizerMetrics: measured defaulted to True beside a NaN.
13. CorrelationPenalty.forward: 0.0 measured on predictions near 1e30.
14. BaseRegularizer: a tensor strength; get_history returned shared records.
15. FairClassifier.fit: group names spread over the settings; no collapse flag.
16. reductions.ThresholdOptimizer: an unknown objective scored as balanced
    accuracy.
17. BaseFairnessLoss: warmup_epochs NaN or negative skipped the warmup.
18. OptimizationResult / ReductionResult to_dict: null for an unmeasured
    number.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from vfairness.exceptions import ConfigurationError  # noqa: E402
from vfairness.in_processing.calibrators.group_calibrators import (  # noqa: E402
    TrainableGroupCalibrator,
)
from vfairness.in_processing.constraints.base import (  # noqa: E402
    BoundedGroupLossConstraint,
    DemographicParityConstraint,
    EqualizedOddsConstraint,
    EqualOpportunityConstraint,
    FalsePositiveRateParityConstraint,
    OptimizationResult,
)
from vfairness.in_processing.constraints.reductions import (  # noqa: E402
    EnsembleClassifier,
    ReductionResult,
    ThresholdOptimizer,
)
from vfairness.in_processing.diagnostics import (  # noqa: E402
    adversarial_convergence_diagnostics,
    sklearn_adversarial_debiasing,
)
from vfairness.in_processing.loss_functions.adversarial import (  # noqa: E402
    AdversarialDebiasingLoss,
    Adversary,
)
from vfairness.in_processing.loss_functions.counterfactual import (  # noqa: E402
    CounterfactualFairnessLoss,
    IndividualFairnessLoss,
)
from vfairness.in_processing.loss_functions.fairness_losses import (  # noqa: E402
    DemographicParityLoss,
)
from vfairness.in_processing.regularizers.fairness_regularizers import (  # noqa: E402
    CorrelationPenalty,
    HilbertSchmidtRegularizer,
    RegularizerMetrics,
    StatisticalParityRegularizer,
)
from vfairness.in_processing.wrappers.sklearn_wrappers import FairClassifier  # noqa: E402


def _record(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(w.message) for w in caught if "zero-element" not in str(w.message)]


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

GROUPS = np.array(["a"] * 30 + ["b"] * 30)
# a: 15 negatives then 15 positives; b: 3 negatives then 27 positives.
Y01 = np.array([0] * 15 + [1] * 15 + [0] * 3 + [1] * 27)


def _rate_predictions():
    """a: 3 of 15 negatives and 12 of 15 positives accepted; b: 0 of 3 and 27 of 27.

    By hand: TPR a 0.8, b 1.0 (gap 0.2); FPR a 0.2, b 0.0 (gap 0.2).
    """
    pred = np.zeros(60, dtype=int)
    pred[0:3] = 1  # a negatives accepted
    pred[15:27] = 1  # a positives accepted (12 of 15)
    pred[33:60] = 1  # every b positive accepted
    return pred


class _Const:
    def __init__(self, label):
        self.label = label

    def predict(self, X):
        return np.full(len(X), self.label)


class _Proba:
    """A member with predict_proba; ``classes`` sets classes_ when given."""

    def __init__(self, p, classes=None):
        self.p = np.asarray(p, dtype=float)
        if classes is not None:
            self.classes_ = np.asarray(classes)

    def predict(self, X):
        return (np.broadcast_to(self.p, (len(X),)) >= 0.5).astype(int)

    def predict_proba(self, X):
        p = np.broadcast_to(self.p, (len(X),)).astype(float)
        if getattr(self, "classes_", None) is not None and list(self.classes_) == [1, 0]:
            return np.column_stack([p, 1.0 - p])
        return np.column_stack([1.0 - p, p])


X6 = np.zeros((6, 1))
OPT = OptimizationResult(converged=True, n_iterations=1, final_violation=0.0, best_gap=0.0)


# ===========================================================================
# 0. BaseFairnessConstraint, the vacuous tolerance (closed in the P2-11 wave)
# ===========================================================================


class TestRow0AVacuousToleranceIsRefused:
    RATE_CLASSES = (
        DemographicParityConstraint,
        EqualizedOddsConstraint,
        EqualOpportunityConstraint,
        FalsePositiveRateParityConstraint,
    )

    @pytest.mark.parametrize("cls", RATE_CLASSES)
    @pytest.mark.parametrize("tolerance", [1.0, 10.0, 1e300])
    def test_a_tolerance_no_rate_gap_can_exceed_is_refused(self, cls, tolerance):
        """MEASURED on the audit fixture before the P2-11 fix: tolerance 1.0,
        10.0 and 1e300 each gave is_satisfied True on a disparity of 1.0."""
        with pytest.raises(ConfigurationError, match="cannot grade"):
            cls(tolerance=tolerance)

    @pytest.mark.parametrize("cls", RATE_CLASSES)
    def test_control_a_tolerance_below_one_still_grades_a_maximal_gap(self, cls):
        """Group a accepted entirely, group b rejected entirely: every rate gap
        is 1 - 0 = 1.0 by construction, which 0.99 cannot allow."""
        pred = np.array([1] * 30 + [0] * 30)
        labels = np.array([0, 1] * 30)
        v = cls(tolerance=0.99).compute_violation(pred, labels, GROUPS)
        assert float(v.overall_violation) == pytest.approx(1.0)
        assert v.is_satisfied is False
        assert v.could_not_evaluate is False


# ===========================================================================
# 1. TrainableGroupCalibrator.calibration_loss
# ===========================================================================


def _soft_ece(p, y, n_bins=10):
    """The soft-binned ECE the docstring describes, written again in numpy."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
    ece = 0.0
    for i in range(n_bins):
        w = sig((p - edges[i]) * 10) * sig((edges[i + 1] - p) * 10)
        if w.sum() > 1e-8:
            conf = (w * p).sum() / (w.sum() + 1e-8)
            acc = (w * y).sum() / (w.sum() + 1e-8)
            ece += w.sum() * abs(conf - acc) / len(p)
    return ece


def _expected_calibration_loss(logits, labels, groups, weight=0.1):
    p = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=float).reshape(-1)))
    y = np.asarray(labels, dtype=float).reshape(-1)
    g = np.asarray(groups).reshape(-1)
    per_group = [_soft_ece(p[g == k], y[g == k]) for k in np.unique(g)]
    return weight * float(np.mean(per_group))


def _cal_batch():
    torch.manual_seed(0)
    logits = torch.randn(60)
    labels = (torch.rand(60) < torch.sigmoid(logits)).float()
    groups = torch.tensor([0] * 30 + [1] * 30)
    return logits, labels, groups


class TestCalibrationLossReadsOneLogitAndOneLabelPerRow:
    def test_a_column_of_logits_is_read_row_for_row(self):
        """MEASURED before: 2.309335 for the (n, 1) column against 0.005304
        for the same numbers flat, zero warnings."""
        logits, labels, groups = _cal_batch()
        expected = _expected_calibration_loss(logits.numpy(), labels.numpy(), groups.numpy())
        cal = TrainableGroupCalibrator(2)
        col, msgs = _record(
            lambda: float(cal.calibration_loss(logits.reshape(-1, 1), labels, groups).detach())
        )
        assert col == pytest.approx(expected, rel=1e-4)
        assert not msgs

    def test_column_labels_and_column_group_ids_are_read_the_same_way(self):
        logits, labels, groups = _cal_batch()
        expected = _expected_calibration_loss(logits.numpy(), labels.numpy(), groups.numpy())
        cal = TrainableGroupCalibrator(2)
        value = float(
            cal.calibration_loss(
                logits.reshape(-1, 1), labels.reshape(-1, 1), groups.reshape(-1, 1)
            )
        )
        assert value == pytest.approx(expected, rel=1e-4)

    @pytest.mark.parametrize(
        "recode", [lambda y: y + 1, lambda y: 2 * y - 1, lambda y: 2 * y, lambda y: y * 0.7]
    )
    def test_labels_that_are_not_zero_one_are_refused(self, recode):
        """MEASURED before: {1, 2} -> 0.151304 and {-1, 1} -> 0.067955, silent."""
        logits, labels, groups = _cal_batch()
        cal = TrainableGroupCalibrator(2)
        with pytest.raises(ValueError, match="not 0 or 1"):
            cal.calibration_loss(logits, recode(labels), groups)

    def test_more_than_one_logit_per_row_is_refused(self):
        logits, labels, groups = _cal_batch()
        cal = TrainableGroupCalibrator(2)
        with pytest.raises(ValueError, match="one binary logit"):
            cal.calibration_loss(torch.stack([logits, logits], dim=1), labels, groups)

    def test_control_flat_inputs_measure_the_independent_value(self):
        logits, labels, groups = _cal_batch()
        expected = _expected_calibration_loss(logits.numpy(), labels.numpy(), groups.numpy())
        cal = TrainableGroupCalibrator(2)
        for spelled in (labels, labels.bool(), labels.double()):
            assert float(cal.calibration_loss(logits, spelled, groups)) == pytest.approx(
                expected, rel=1e-4
            )

    def test_control_the_legacy_fixture_value_is_the_independent_one(self):
        """tests/test_bgl5_in_processing_1.py re-pins 0.020227879285812378 for its
        (n, 1) fixture; this recomputes it from scratch."""
        torch.manual_seed(0)
        TrainableGroupCalibrator(n_groups=2, method="temperature")
        logits = torch.randn(60, 1)
        y = (torch.arange(60) % 2).float()
        groups = np.array([0] * 30 + [1] * 30)
        assert _expected_calibration_loss(logits.numpy(), y.numpy(), groups) == pytest.approx(
            0.020227879285812378, rel=1e-4
        )

    def test_control_a_missing_label_is_excluded_not_refused(self):
        logits, labels, groups = _cal_batch()
        labels = labels.clone()
        labels[0] = float("nan")
        cal = TrainableGroupCalibrator(2)
        value, msgs = _record(lambda: float(cal.calibration_loss(logits, labels, groups).detach()))
        keep = np.arange(60) != 0
        expected = _expected_calibration_loss(
            logits.numpy()[keep], labels.numpy()[keep], groups.numpy()[keep]
        )
        assert value == pytest.approx(expected, rel=1e-4)
        assert any("1 of 60 row(s) carry no usable number" in m for m in msgs)


# ===========================================================================
# 2. BoundedGroupLossConstraint.compute_violation
# ===========================================================================


class TestBoundedGroupLossReadsOneCoding:
    SCORES = np.where(Y01 == 1, 0.9, 0.1)

    def test_signed_labels_against_scores_are_refused(self):
        """MEASURED before: a perfect classifier, labels 2y-1 -> group losses
        {a: 0.5, b: 0.1}, overall_violation 0.17, is_satisfied False, silent."""
        c = BoundedGroupLossConstraint(0.1)
        with pytest.raises(ValueError, match="decisions are 0/1"):
            c.compute_violation(self.SCORES, 2 * Y01 - 1, GROUPS)
        with pytest.raises(ValueError, match="decisions are 0/1"):
            c.signed_constraint_value(self.SCORES, 2 * Y01 - 1, GROUPS, "a")

    def test_zero_one_predictions_against_signed_labels_are_refused(self):
        with pytest.raises(ValueError, match="decisions are 0/1"):
            BoundedGroupLossConstraint(0.1).compute_violation(Y01, 2 * Y01 - 1, GROUPS)

    def test_one_two_predictions_against_zero_one_labels_are_refused(self):
        with pytest.raises(ValueError, match="y_true is 0/1"):
            BoundedGroupLossConstraint(0.1).compute_violation(Y01 + 1, Y01, GROUPS)

    def test_control_a_perfect_zero_one_classifier_is_a_measured_pass(self):
        v, msgs = _record(
            lambda: BoundedGroupLossConstraint(0.1).compute_violation(self.SCORES, Y01, GROUPS)
        )
        assert float(v.overall_violation) == pytest.approx(0.0)
        assert v.is_satisfied is True and v.could_not_evaluate is False
        assert msgs == []

    def _breach(self):
        """a wrong on 6 of 30, b wrong on none. By hand: losses 0.2 and 0.0,
        overall 0.1, bound 1.1 * 0.1 = 0.11, violation 0.2 - 0.11 = 0.09."""
        pred = Y01.copy()
        pred[0:6] = 1
        return pred

    def test_control_a_real_breach_is_measured_in_either_shared_coding(self):
        pred = self._breach()
        for p, y in ((pred, Y01), (2 * pred - 1, 2 * Y01 - 1)):
            v = BoundedGroupLossConstraint(0.1).compute_violation(p, y, GROUPS)
            assert v.details["group_losses"]["a"] == pytest.approx(0.2)
            assert float(v.overall_violation) == pytest.approx(0.09)
            assert v.is_satisfied is False

    def test_control_a_custom_loss_owns_its_coding(self):
        def miss_rate(y_pred, y_true):
            return float(np.mean(np.sign(y_pred - 0.5) != y_true))

        v = BoundedGroupLossConstraint(0.1, loss_fn=miss_rate).compute_violation(
            self.SCORES, 2 * Y01 - 1, GROUPS
        )
        assert float(v.overall_violation) == pytest.approx(0.0)


# ===========================================================================
# 3. The rate constraints read their labels as 0/1
# ===========================================================================


class TestRateConstraintsReadZeroOneLabels:
    CASES = (
        (EqualOpportunityConstraint, 0.2),
        (EqualizedOddsConstraint, 0.2),
        (FalsePositiveRateParityConstraint, 0.2),
    )

    @pytest.mark.parametrize("cls,_gap", CASES)
    @pytest.mark.parametrize("recode", [lambda y: y + 1, lambda y: 2 * y - 1])
    def test_another_coding_is_refused(self, cls, _gap, recode):
        """MEASURED before: EqualOpportunityConstraint on labels {1, 2} with
        scores matching the labels exactly -> overall_violation 0.0, satisfied."""
        with pytest.raises(ValueError, match="not a 0 or 1"):
            cls(0.05).compute_violation(_rate_predictions(), recode(Y01), GROUPS)

    @pytest.mark.parametrize("cls,gap", CASES)
    def test_control_every_spelling_of_zero_one_measures_the_hand_computed_gap(self, cls, gap):
        pred = _rate_predictions()
        for labels in (Y01, Y01.astype(float), Y01.astype(bool), Y01.astype(str)):
            v = cls(0.05).compute_violation(pred, labels, GROUPS)
            assert float(v.overall_violation) == pytest.approx(gap)
            assert v.is_satisfied is False

    def test_control_a_missing_label_is_neither_class(self):
        labels = Y01.astype(float)
        labels[15] = np.nan  # an a-positive that was accepted: drop it
        v = EqualOpportunityConstraint(0.05).compute_violation(_rate_predictions(), labels, GROUPS)
        # a: 11 of the 14 remaining positives accepted.
        assert v.details["group_tprs"]["a"] == pytest.approx(11 / 14)

    def test_the_post_processing_optimiser_refuses_too(self):
        """Out of batch, traced: ThresholdOptimizer with EO on labels {1, 2}
        reported a satisfied constraint (fv 0.0215, 0 warnings)."""
        scores = np.where(Y01 == 1, 0.8, 0.2)
        with pytest.raises(ValueError, match="not a 0 or 1"):
            ThresholdOptimizer("equal_opportunity", grid_size=5).fit(
                scores, Y01 + 1, sensitive_attr=GROUPS
            )


# ===========================================================================
# 4. The ensemble vote and the weight scale
# ===========================================================================

TWO_OF_FIVE = [_Const(1), _Const(1), _Const(0), _Const(0), _Const(0)]
TWO_OF_THREE = [_Const(1), _Const(1), _Const(0)]


def _both_predicts(members, weights):
    w = np.asarray(weights, dtype=float)
    return (
        lambda: EnsembleClassifier(members, w).predict(X6),
        lambda: ReductionResult(members, w, OPT, 0.0, 1.0).predict(X6),
    )


class TestAVoteTheWeightScaleCannotDecide:
    @pytest.mark.parametrize(
        "members,weights",
        [(TWO_OF_FIVE, [0.3] * 5), (TWO_OF_FIVE, [0.4] * 5), (TWO_OF_THREE, [0.2] * 3)],
    )
    def test_a_coalition_carried_by_the_scale_is_refused(self, members, weights):
        """MEASURED before: (1,1,0,0,0) at [0.3]*5 -> all 1 and (1,1,0) at
        [0.2]*3 -> all 0, each with a warning only."""
        for call in _both_predicts(members, weights):
            with pytest.raises(ValueError, match="decided by\\s+the SCALE"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    call()

    @pytest.mark.parametrize(
        "members,weights,want",
        [
            (TWO_OF_FIVE, [0.2] * 5, 0),  # 2 of 5: a minority
            (TWO_OF_THREE, [1 / 3] * 3, 1),  # 2 of 3: a majority
            (TWO_OF_THREE, [0.34] * 3, 1),  # total 1.02: same verdict, disclosed
            ([_Const(0), _Const(1)], [0.25, 0.75], 1),
        ],
    )
    def test_control_a_majority_keeps_its_verdict(self, members, weights, want):
        for call in _both_predicts(members, weights):
            labels, msgs = _record(call)
            assert labels.tolist() == [want] * 6
            assert all("SCALE" not in m for m in msgs)


# ===========================================================================
# 5. The ensemble's probability column
# ===========================================================================


def _xy(seed=0, classes=(0, 1)):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(90, 2))
    y = np.array(list(classes) * (90 // len(classes)))
    return X, y


def _both_probas(members, weights):
    w = np.asarray(weights, dtype=float)
    return (
        lambda X: EnsembleClassifier(members, w).predict_proba(X),
        lambda X: ReductionResult(members, w, OPT, 0.0, 1.0).predict_proba(X),
    )


class TestTheProbabilityColumnIsPClassOne:
    @pytest.mark.parametrize("classes", [(0, 1, 2), (1, 2)])
    def test_a_member_outside_the_label_domain_is_refused(self, classes):
        """MEASURED before: a three-class member returned its P(class 1)
        column and a {1, 2} member its P(2) column, zero warnings, while predict
        refused both."""
        X, y = _xy(classes=classes)
        member = LogisticRegression(max_iter=1000).fit(X, y)
        for call in _both_probas([member], [1.0]):
            with pytest.raises(ValueError, match="outside the \\[0, 1\\]"):
                call(X[:5])

    @pytest.mark.parametrize("p", [1.5, -0.5])
    def test_a_score_off_the_probability_scale_is_refused(self, p):
        for call in _both_probas([_Proba(p)], [1.0]):
            with pytest.raises(ValueError, match="outside\\s+\\[0, 1\\]"):
                call(X6)

    def test_a_hard_member_with_labels_outside_zero_one_is_refused(self):
        for call in _both_probas([_Const(2)], [1.0]):
            with pytest.raises(ValueError, match="outside the \\[0, 1\\]"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    call(X6)

    def test_control_a_zero_one_member_returns_its_own_p_class_one(self):
        X, y = _xy()
        member = LogisticRegression(max_iter=1000).fit(X, y)
        expected = member.predict_proba(X[:7])[:, list(member.classes_).index(1)]
        for call in _both_probas([member], [1.0]):
            assert call(X[:7]) == pytest.approx(expected)

    def test_control_the_column_follows_classes_not_position(self):
        """A member declaring classes_ [1, 0] keeps P(1) in column 0; a mix of
        0.25 * 0.2 + 0.75 * 0.8 is 0.65 by hand."""
        reversed_member = _Proba(0.8, classes=[1, 0])
        plain = _Proba(0.2, classes=[0, 1])
        for call in _both_probas([plain, reversed_member], [0.25, 0.75]):
            assert call(X6) == pytest.approx([0.65] * 6)

    def test_control_a_member_that_never_saw_class_one_gives_it_zero(self):
        member = DummyClassifier(strategy="most_frequent").fit(np.zeros((4, 1)), [0, 0, 0, 0])
        for call in _both_probas([member, _Proba(0.6)], [0.5, 0.5]):
            assert call(X6) == pytest.approx([0.3] * 6)


# ===========================================================================
# 6. adversarial_convergence_diagnostics
# ===========================================================================


class TestConvergenceNeedsItsBaseline:
    def test_an_omitted_majority_share_is_not_assessed(self):
        """MEASURED before: acd([0.5]*5, [0.75]*5) -> 'diverged', skill 0.5,
        'against a 50.0% majority-class baseline', 0 warnings."""
        out, msgs = _record(lambda: adversarial_convergence_diagnostics([0.5] * 5, [0.75] * 5))
        assert out["classification"] == "not_assessed"
        assert out["adversary_skill"] is None
        assert out["majority_share"] is None
        assert any("majority_share was not supplied" in m for m in msgs)

    def test_control_the_share_decides_the_verdict(self):
        """skill = (0.75 - p) / (1 - p): 0.0 at p 0.75, 0.5 at p 0.5."""
        at_75, _ = _record(
            lambda: adversarial_convergence_diagnostics([0.5] * 5, [0.75] * 5, None, 0.75)
        )
        at_50, _ = _record(
            lambda: adversarial_convergence_diagnostics([0.5] * 5, [0.75] * 5, None, 0.5)
        )
        assert at_75["classification"] == "converged"
        assert at_75["adversary_skill"] == pytest.approx(0.0)
        assert at_50["classification"] == "diverged"
        assert at_50["adversary_skill"] == pytest.approx(0.5)

    @pytest.mark.parametrize("acc", [-0.2, 1.7, 52.0])
    def test_an_accuracy_outside_zero_one_is_refused(self, acc):
        """MEASURED before: -0.2 -> 'converged', 52.0 -> 'diverged' at 5200%."""
        with pytest.raises(ValueError, match="outside \\[0, 1\\]"):
            adversarial_convergence_diagnostics([0.5] * 5, [acc] * 5, None, 0.5)

    @pytest.mark.parametrize("acc,want", [(0.0, "converged"), (1.0, "diverged")])
    def test_control_the_ends_of_the_scale_are_classified(self, acc, want):
        out, _ = _record(
            lambda: adversarial_convergence_diagnostics([0.5] * 5, [acc] * 5, None, 0.5)
        )
        assert out["classification"] == want

    def test_the_games_own_withdrawal_withholds_the_verdict(self):
        out, msgs = _record(
            lambda: adversarial_convergence_diagnostics(
                [0.5] * 5, [0.5] * 5, None, 0.5, False, True
            )
        )
        assert out["classification"] == "not_assessed"
        assert "Debiasing converged" not in out["verdict"]


# ===========================================================================
# 7. sklearn_adversarial_debiasing
# ===========================================================================


def _game_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    return X, y


class TestAGroupTooSmallToPredict:
    @pytest.mark.parametrize("k", [1, 2, 5])
    def test_a_handful_of_protected_rows_is_insufficient_data(self, k):
        """MEASURED before: a minority of 1, 2 or 5 rows in 400 gave
        insufficient_data False and, handed on, 'Debiasing converged'."""
        X, y = _game_data()
        s = np.array([1] * k + [0] * (400 - k))
        res, msgs = _record(lambda: sklearn_adversarial_debiasing(X, y, s, n_rounds=3))
        assert res["insufficient_data"] is True
        assert "min_group_size=30" in res["not_assessed_reason"]
        diag, _ = _record(
            lambda: adversarial_convergence_diagnostics(
                res["adversary_loss_history"],
                res["adversary_acc_history"],
                None,
                res["majority_share"],
                res["degenerate_constant_predictions"],
                res["insufficient_data"],
            )
        )
        assert diag["classification"] == "not_assessed"

    def test_control_two_real_groups_are_assessed(self):
        X, y = _game_data()
        s = (X[:, 1] > 0).astype(int)
        res, msgs = _record(lambda: sklearn_adversarial_debiasing(X, y, s, n_rounds=3))
        assert res["insufficient_data"] is False
        assert res["majority_share"] == pytest.approx(np.bincount(s).max() / 400)
        assert all(0.0 <= a <= 1.0 for a in res["adversary_acc_history"])

    @pytest.mark.parametrize("rate", [-0.5, -1.0, float("nan"), float("inf"), True, "1.0"])
    def test_a_learning_rate_that_reverses_or_breaks_the_reweighting_is_refused(self, rate):
        """MEASURED before: learning_rate -0.9 raised adversary accuracy
        0.6525 -> 0.6625 over 20 rounds with zero warnings."""
        X, y = _game_data()
        s = (X[:, 1] > 0).astype(int)
        with pytest.raises(ConfigurationError, match="learning_rate"):
            sklearn_adversarial_debiasing(X, y, s, n_rounds=2, learning_rate=rate)

    def test_control_a_zero_rate_plays_without_reweighting(self):
        X, y = _game_data()
        s = (X[:, 1] > 0).astype(int)
        res, _ = _record(
            lambda: sklearn_adversarial_debiasing(X, y, s, n_rounds=3, learning_rate=0.0)
        )
        hist = res["adversary_acc_history"]
        assert hist[0] == pytest.approx(hist[-1])

    @pytest.mark.parametrize("floor", [0, -3, 2.5, True])
    def test_a_floor_that_is_not_a_positive_integer_is_refused(self, floor):
        X, y = _game_data()
        s = (X[:, 1] > 0).astype(int)
        with pytest.raises(ConfigurationError, match="min_group_size"):
            sklearn_adversarial_debiasing(X, y, s, n_rounds=2, min_group_size=floor)


# ===========================================================================
# 8. Adversary architecture
# ===========================================================================


class TestAnAdversaryThatCannotVaryIsNotBuilt:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"hidden_dims": [0, 16]},
            {"hidden_dims": [16, 0]},
            {"hidden_dims": [-1]},
            {"hidden_dims": [2.5]},
            {"input_dim": 0},
        ],
    )
    def test_a_zero_width_layer_is_refused(self, kwargs):
        with pytest.raises(ValueError, match="must be a positive integer"):
            Adversary(**kwargs)

    @pytest.mark.parametrize("dropout", [-0.5, 1.0, 1.5])
    def test_a_dropout_outside_zero_one_is_refused(self, dropout):
        """MEASURED before: -0.5 built no Dropout layer; 1.0 gave a constant
        train-mode output tensor([0.4965] * 5)."""
        with pytest.raises(ValueError, match="dropout must be in \\[0, 1\\)"):
            Adversary(dropout=dropout)

    def test_the_public_loss_refuses_a_zero_width_adversary(self):
        """MEASURED before: AdversarialDebiasingLoss(adversary_hidden_dims=[0,
        16]) read accuracy 0.5 where the default adversary reads 0.883."""
        with pytest.raises(ValueError, match="hidden_dims\\[0\\]"):
            AdversarialDebiasingLoss(n_groups=2, adversary_hidden_dims=[0, 16])

    def test_control_valid_architectures_build_what_they_say(self):
        names = lambda adv: [type(m).__name__ for m in adv.network]  # noqa: E731
        assert names(Adversary(hidden_dims=[4], dropout=0.0)) == ["Linear", "ReLU", "Linear"]
        assert names(Adversary(hidden_dims=[4], dropout=0.3)) == [
            "Linear",
            "ReLU",
            "Dropout",
            "Linear",
        ]
        assert names(Adversary(input_dim=np.int64(3), hidden_dims=[np.int64(2)]))[0] == "Linear"


# ===========================================================================
# 9. get_adversary_accuracy
# ===========================================================================


def _leaking_batch(n=60, seed=0):
    torch.manual_seed(seed)
    s = torch.tensor([0.0] * (n // 2) + [1.0] * (n // 2))
    yp = torch.sigmoid(3 * (s - 0.5) + 0.3 * torch.randn(n))
    return yp, s


def _trained(yp, s, steps=200):
    torch.manual_seed(1)
    loss = AdversarialDebiasingLoss(n_groups=2)
    for _ in range(steps):
        loss.update_adversary(yp.detach(), s)
    return loss


class TestAnAdversaryOutputThatCannotVary:
    def test_a_network_that_ignores_its_input_is_not_measured(self):
        yp, s = _leaking_batch()
        loss = _trained(yp, s)
        first = loss.adversary.network[0]
        with torch.no_grad():
            first.weight.zero_()
            first.bias.fill_(-1.0)  # every ReLU unit dead: the output is a constant
        acc, msgs = _record(lambda: loss.get_adversary_accuracy(yp, s))
        assert math.isnan(acc)
        assert any("although its input varies" in m for m in msgs)

    def test_control_a_trained_adversary_measures_the_leak(self):
        """By construction the attribute is the side of 0.5 the prediction
        sits on for almost every row; a trained adversary recovers it."""
        yp, s = _leaking_batch()
        loss = _trained(yp, s)
        acc, msgs = _record(lambda: loss.get_adversary_accuracy(yp, s))
        by_threshold = float(((yp > 0.5).float() == s).float().mean())
        assert acc == pytest.approx(by_threshold, abs=0.05)
        assert msgs == []

    def test_control_constant_predictions_on_a_balanced_batch_stay_silent_chance(self):
        yp, s = _leaking_batch()
        loss = _trained(yp, s)
        acc, msgs = _record(lambda: loss.get_adversary_accuracy(torch.full((60,), 0.5), s))
        assert acc == pytest.approx(0.5)
        assert msgs == []

    def test_one_group_for_everybody_on_an_imbalanced_batch_is_disclosed(self):
        """MEASURED before: 59/1 batch, predictions carrying no information,
        0.98333 with adversary labels [0] only and 0 warnings."""
        s = torch.tensor([0.0] * 59 + [1.0])
        loss = _trained(*_leaking_batch())
        acc, msgs = _record(lambda: loss.get_adversary_accuracy(torch.full((60,), 0.2), s))
        assert acc == pytest.approx(59 / 60)
        assert any("by construction" in m and "majority-group share" in m for m in msgs)


# ===========================================================================
# 10. CounterfactualFairnessLoss.forward
# ===========================================================================


def _cf_batch():
    torch.manual_seed(0)
    yp = torch.rand(8)
    yt = (torch.rand(8) > 0.5).float()
    s = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    return yp, yt, s


def _cf(cf, metric="l2"):
    yp, yt, s = _cf_batch()
    loss = CounterfactualFairnessLoss(lambda_fairness=1.0, distance_metric=metric)
    (total, comp), msgs = _record(
        lambda: loss(yp, yt, s, y_pred_counterfactual=cf, return_components=True)
    )
    return total, comp, msgs


class TestANonFiniteCounterfactualIsNotAPenalty:
    @pytest.mark.parametrize("metric", ["l2", "l1"])
    @pytest.mark.parametrize("where", ["one_nan", "one_inf", "all_nan"])
    def test_a_non_finite_counterfactual_is_not_assessed(self, metric, where):
        """MEASURED before: one NaN -> fairness_loss nan assessed True; one
        inf -> inf assessed True; all NaN -> nan assessed True; zero warnings."""
        yp, _, _ = _cf_batch()
        cf = (yp + 0.3).clone()
        if where == "one_nan":
            cf[0] = float("nan")
        elif where == "one_inf":
            cf[0] = float("inf")
        else:
            cf[:] = float("nan")
        total, comp, msgs = _cf(cf, metric)
        assert comp.batch_metrics["fairness_penalty_assessed"] is False
        assert comp.batch_metrics["fairness_unassessable_reason"] == "penalty_not_finite"
        assert math.isfinite(float(total))
        assert msgs

    @pytest.mark.parametrize("metric,expected", [("l2", 0.09), ("l1", 0.3)])
    def test_control_a_finite_counterfactual_is_measured(self, metric, expected):
        """Every row moved by +0.3: mean squared distance 0.09, mean absolute 0.3."""
        yp, _, _ = _cf_batch()
        _, comp, _ = _cf(yp + 0.3, metric)
        assert comp.fairness_loss == pytest.approx(expected, rel=1e-5)
        assert comp.batch_metrics["fairness_penalty_assessed"] is True


# ===========================================================================
# 11. IndividualFairnessLoss.forward
# ===========================================================================


def _ind_batch():
    torch.manual_seed(0)
    yp = torch.rand(8)
    yt = (torch.rand(8) > 0.5).float()
    s = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    feats = torch.randn(8, 3)
    return yp, yt, s, feats


def _lipschitz_penalty(yp, feats, L):
    d = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=2)
    pd = np.abs(yp[:, None] - yp[None, :])
    iu = np.triu_indices(len(yp), k=1)
    return float(np.maximum(pd - L * d, 0.0)[iu].mean())


class TestTheLipschitzBoundIsNonNegative:
    @pytest.mark.parametrize("L", [-1.0, -1e-9, float("nan"), float("inf")])
    def test_a_negative_or_non_finite_bound_is_refused(self, L):
        """MEASURED before: L = -1.0 gave an assessed penalty of 2.70 on a batch
        that satisfies the condition at L = 1.0."""
        with pytest.raises(ConfigurationError, match="lipschitz_constant"):
            IndividualFairnessLoss(lambda_fairness=1.0, lipschitz_constant=L)

    def test_a_bound_reassigned_after_construction_is_checked_too(self):
        yp, yt, s, feats = _ind_batch()
        loss = IndividualFairnessLoss(lambda_fairness=1.0)
        loss.lipschitz_constant = -1.0
        with pytest.raises(ConfigurationError, match="lipschitz_constant"):
            loss(yp, yt, s, features=feats)

    @pytest.mark.parametrize("L", [1.0, 0.0, 0.05])
    def test_control_a_valid_bound_measures_the_hand_computed_penalty(self, L):
        yp, yt, s, feats = _ind_batch()
        loss = IndividualFairnessLoss(lambda_fairness=1.0, lipschitz_constant=L)
        _, comp = loss(yp, yt, s, features=feats, return_components=True)
        assert comp.fairness_loss == pytest.approx(
            _lipschitz_penalty(yp.numpy(), feats.numpy(), L), rel=1e-4, abs=1e-7
        )
        assert comp.batch_metrics["fairness_penalty_assessed"] is True


# ===========================================================================
# 12-14. Regularizers
# ===========================================================================


def _reg_batch(seed=0):
    torch.manual_seed(seed)
    s = torch.tensor([0.0] * 20 + [1.0] * 20)
    yp = torch.rand(40) * 0.5 + 0.5 * s
    return yp, s


class TestRegularizerMetricsDerivesMeasured:
    def test_a_non_finite_dependence_is_not_measured(self):
        """MEASURED before: RegularizerMetrics(0.0, nan).measured -> True."""
        for value in (float("nan"), float("inf")):
            rec, msgs = _record(lambda v=value: RegularizerMetrics(0.0, v))
            assert rec.measured is False
            assert rec.metadata["not_assessed"] == "dependence_measure_not_finite"
            assert msgs
        forced, _ = _record(lambda: RegularizerMetrics(0.0, float("nan"), measured=True))
        assert forced.measured is False

    def test_the_hsic_producer_inherits_it(self):
        """MEASURED before: HSIC on predictions of order 1e30 -> dependence nan
        with measured True."""
        yp, s = _reg_batch()
        (_, rec), _ = _record(
            lambda: HilbertSchmidtRegularizer(0.1)(yp * 1e30, s, return_metrics=True)
        )
        assert rec.measured is False
        assert rec.to_dict()["measured"] is False

    def test_control_a_finite_dependence_is_measured(self):
        for value in (0.0, 0.31, np.float32(0.25), -0.4):
            rec, msgs = _record(lambda v=value: RegularizerMetrics(0.1, v))
            assert rec.measured is True
            assert msgs == []
        refusal = RegularizerMetrics(
            0.0, float("nan"), metadata={"not_assessed": "single_group"}, measured=False
        )
        assert refusal.metadata == {"not_assessed": "single_group"}


class TestCorrelationPenaltyIsScaleFree:
    @pytest.mark.parametrize("scale", [1.0, 1e30, 1e-20])
    def test_the_correlation_is_the_same_at_any_scale(self, scale):
        """MEASURED before: 1e30 -> dependence 0.0 measured True, against 0.83
        at the natural scale. Pearson's r recomputed by numpy in float64."""
        yp, s = _reg_batch()
        expected = float(np.corrcoef(yp.numpy().astype(float), s.numpy().astype(float))[0, 1])
        (_, rec), msgs = _record(
            lambda: CorrelationPenalty(0.1)(yp * scale, s, return_metrics=True)
        )
        assert rec.dependence_measure == pytest.approx(expected, rel=1e-4)
        assert rec.measured is True

    def test_control_the_gradient_still_reaches_the_predictions(self):
        yp, s = _reg_batch()
        yp = yp.clone().requires_grad_(True)
        penalty = CorrelationPenalty(0.1)(yp, s)
        penalty.backward()
        assert yp.grad is not None and bool(torch.isfinite(yp.grad).all())
        assert float(yp.grad.abs().sum()) > 0.0


class TestBaseRegularizerSmallDoors:
    def test_get_history_returns_records_the_caller_cannot_rewrite(self):
        """MEASURED before: get_history()[0].dependence_measure = 0.0 rewrote the
        stored record."""
        yp, s = _reg_batch()
        reg = StatisticalParityRegularizer(0.1)
        reg(yp, s)
        true_value = reg.get_history()[0].dependence_measure
        h = reg.get_history()
        h[0].dependence_measure = 0.0
        h[0].measured = False
        h[0].metadata["tampered"] = True
        again = reg.get_history()[0]
        assert again.dependence_measure == pytest.approx(true_value)
        assert again.measured is True and "tampered" not in again.metadata

    @pytest.mark.parametrize(
        "strength,phrase",
        [(-0.5, "REVERSES"), (0.0, "APPLIES NO"), (float("nan"), "non-finite")],
    )
    def test_a_tensor_strength_is_judged_by_its_value(self, strength, phrase):
        """MEASURED before: torch.tensor(-0.5) got 'not a real number ... will
        raise' (false) and the reversal was never named."""
        _, msgs = _record(lambda: StatisticalParityRegularizer(torch.tensor(strength)))
        assert any(phrase in m for m in msgs)
        assert not any("will raise" in m for m in msgs)

    def test_control_a_healthy_tensor_strength_is_silent(self):
        _, msgs = _record(lambda: StatisticalParityRegularizer(torch.tensor(0.1)))
        assert msgs == []


# ===========================================================================
# 15. FairClassifier.fit
# ===========================================================================


def _fc_data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(200, 2))
    y = (X[:, 0] > 0).astype(int)
    return X, y


class TestFairClassifierKeepsGroupsOutOfItsSettings:
    @pytest.mark.parametrize("name", ["tolerance", "constraint_type", "insufficient_data"])
    def test_a_group_named_like_a_setting_does_not_overwrite_it(self, name):
        """MEASURED before: groups ['tolerance', 'b'] -> fairness_metrics
        ['tolerance'] -0.03 where 0.05 was configured."""
        X, y = _fc_data()
        s = np.array([name, "b"] * 100)
        clf, _ = _record(
            lambda: FairClassifier(LogisticRegression(), tolerance=0.05, max_iterations=5).fit(
                X, y, sensitive_attr=s
            )
        )
        m = clf.fairness_result_.fairness_metrics
        assert m["tolerance"] == pytest.approx(0.05)
        assert m["constraint_type"] == "demographic_parity"
        assert isinstance(m["insufficient_data"], bool)
        assert set(m["group_violations"]) == {name, "b"}

    @pytest.mark.parametrize("method", ["reductions", "threshold", "grid_search"])
    def test_a_collapsed_fit_carries_the_flag(self, method):
        """MEASURED before: DummyClassifier('most_frequent') -> violation 0.0,
        satisfied True, no degenerate field, grid_search silent."""
        X, y = _fc_data()
        s = np.array(["a", "b"] * 100)
        clf, msgs = _record(
            lambda: FairClassifier(
                DummyClassifier(strategy="most_frequent"), method=method, max_iterations=5
            ).fit(X, y, sensitive_attr=s)
        )
        m = clf.fairness_result_.fairness_metrics
        assert m["degenerate_constant_predictions"] is True
        assert m["n_prediction_classes"] == 1
        assert any("TRIVIALLY" in msg or "SAME" in msg or "single class" in msg for msg in msgs)

    @pytest.mark.parametrize("method", ["reductions", "threshold", "grid_search"])
    def test_control_a_model_that_decides_is_not_flagged(self, method):
        X, y = _fc_data()
        s = np.array(["a", "b"] * 100)
        clf, msgs = _record(
            lambda: FairClassifier(LogisticRegression(), method=method, max_iterations=5).fit(
                X, y, sensitive_attr=s
            )
        )
        m = clf.fairness_result_.fairness_metrics
        assert m["degenerate_constant_predictions"] is False
        assert m["n_prediction_classes"] == 2
        assert not any("FairClassifier: the fitted model gives" in msg for msg in msgs)


# ===========================================================================
# 16-17. ThresholdOptimizer objective, BaseFairnessLoss warmup
# ===========================================================================


class TestSettingsThatSilentlyMeantSomethingElse:
    @pytest.mark.parametrize("objective", ["banana", "Accuracy", "balanced-accuracy", None])
    def test_an_unknown_objective_is_refused(self, objective):
        with pytest.raises(ValueError, match="unknown objective"):
            ThresholdOptimizer("demographic_parity", objective=objective)

    @pytest.mark.parametrize("objective", ["accuracy", "balanced_accuracy"])
    def test_control_the_two_objectives_fit(self, objective):
        scores = np.where(Y01 == 1, 0.8, 0.2)
        opt, _ = _record(
            lambda: ThresholdOptimizer("demographic_parity", grid_size=5, objective=objective).fit(
                scores, Y01, sensitive_attr=GROUPS
            )
        )
        assert set(opt.get_thresholds()) == {"a", "b"}

    @pytest.mark.parametrize("warmup", [float("nan"), -5, -1, 2.5, float("inf"), True, "3"])
    def test_a_warmup_that_is_not_a_whole_count_is_refused(self, warmup):
        """MEASURED before: warmup nan and -5 applied effective_lambda 0.5 from
        the first batch, silently."""
        with pytest.raises(ValueError, match="warmup_epochs"):
            DemographicParityLoss(0.5, warmup_epochs=warmup)

    def test_control_a_configured_warmup_is_honoured(self):
        for warmup in (3, 3.0, np.int64(3)):
            loss = DemographicParityLoss(0.5, warmup_epochs=warmup)
            during, _ = _record(loss._get_effective_lambda)
            loss.set_epoch(3)
            after, _ = _record(loss._get_effective_lambda)
            assert during == 0.0 and after == pytest.approx(0.5)
        assert DemographicParityLoss(0.5, warmup_epochs=0)._get_effective_lambda() == 0.5


# ===========================================================================
# 18. to_dict writes null for an unmeasured number
# ===========================================================================


class TestToDictWritesNullForTheThirdState:
    def test_an_unmeasured_optimisation_result_is_null_and_valid_json(self):
        """MEASURED before: OptimizationResult(False, 0, nan, inf).to_dict()
        kept nan and inf, which json.dumps(allow_nan=False) refuses."""
        r = OptimizationResult(
            converged=False,
            n_iterations=2,
            final_violation=float("nan"),
            best_gap=float("inf"),
            loss_history=[0.3, float("nan")],
            violation_history=[float("nan"), 0.1],
        )
        d = r.to_dict()
        assert d["final_violation"] is None and d["best_gap"] is None
        assert d["loss_history"] == [pytest.approx(0.3), None]
        assert d["violation_history"] == [None, pytest.approx(0.1)]
        json.dumps(d, allow_nan=False)

    def test_an_unmeasured_reduction_result_is_null(self):
        r = ReductionResult(
            [_Const(1)],
            np.array([1.0]),
            OptimizationResult(False, 0, float("nan"), float("inf")),
            float("nan"),
            float("nan"),
        )
        d = r.to_dict()
        assert d["final_violation"] is None and d["accuracy"] is None
        assert d["optimization_result"]["final_violation"] is None
        json.dumps(d, allow_nan=False)

    def test_control_measured_numbers_are_kept_exactly(self):
        d = OptimizationResult(True, 5, 0.0, 0.012, loss_history=[0.2]).to_dict()
        assert d["final_violation"] == 0.0 and d["best_gap"] == pytest.approx(0.012)
        assert set(d) == {
            "converged",
            "n_iterations",
            "final_violation",
            "best_gap",
            "lambda_history",
            "loss_history",
            "violation_history",
            "final_weights",
            "metadata",
        }
        rr = ReductionResult([_Const(1)], np.array([1.0]), OPT, 0.04, 0.9).to_dict()
        assert rr["final_violation"] == pytest.approx(0.04) and rr["accuracy"] == pytest.approx(0.9)
