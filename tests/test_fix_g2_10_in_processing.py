"""G2-10 fix wave, in-processing constraints and reductions (2026-12-01).

The second examiner proved, by running, that the in-processing constraints read
``y_pred`` unread ({-1, 1} and {1, 2} codings were averaged into "rates", and a
decision_function margin was thresholded at 0.5 as a probability), that two
``to_dict`` boundaries wrote ``false`` for a verdict nobody measured, that the
ensembles returned "probabilities" above 1 with a warning only, and that
``reductions.ThresholdOptimizer`` never read its labels on the demographic
parity path. Each pin below has a healthy control computed independently of the
code under test.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from vfairness.in_processing.analyzer import FairnessTrainingAnalyzer
from vfairness.in_processing.constraints.base import (
    BoundedGroupLossConstraint,
    ConstraintViolation,
    DemographicParityConstraint,
    EqualizedOddsConstraint,
    EqualOpportunityConstraint,
    FalsePositiveRateParityConstraint,
    OptimizationResult,
    create_constraint,
)
from vfairness.in_processing.constraints.reductions import (
    EnsembleClassifier,
    ExponentiatedGradient,
    ReductionResult,
    ThresholdOptimizer,
)

RATE_CLASSES = [
    DemographicParityConstraint,
    EqualOpportunityConstraint,
    EqualizedOddsConstraint,
    FalsePositiveRateParityConstraint,
]


def _rate_data(seed=0):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 2, 120)
    groups = np.array(["a"] * 60 + ["b"] * 60)
    decided = np.r_[(rng.random(60) < 0.55), (rng.random(60) < 0.25)].astype(int)
    return decided, y_true, groups


def _hand_rates(decided, y_true, groups):
    """Selection rate, TPR and FPR per group, computed here, not by the library."""
    out = {}
    for g in ("a", "b"):
        m = groups == g
        d, t = decided[m], y_true[m]
        out[g] = {
            "sel": d.sum() / m.sum(),
            "tpr": d[t == 1].sum() / (t == 1).sum(),
            "fpr": d[t == 0].sum() / (t == 0).sum(),
        }
    return out


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _messages(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# y_pred is read before it is averaged
# ---------------------------------------------------------------------------


class TestPredictionsAreReadBeforeTheyAreRates:
    @pytest.mark.parametrize("cls", RATE_CLASSES)
    @pytest.mark.parametrize(
        "coding, match",
        [
            (lambda d: np.where(d == 1, 1, -1), r"not a 0 or 1 \(for example -1\)"),
            (lambda d: d + 1, r"not a 0 or 1 \(for example 2\)"),
            (
                lambda d: np.where(d == 1, 0.3, -2.0),
                r"outside \[0, 1\], so they are not probabilities",
            ),
            (lambda d: np.where(d == 1, "yes", "no"), r"not a 0 or 1"),
        ],
    )
    def test_another_coding_or_a_margin_is_refused(self, cls, coding, match):
        """Measured before: {-1, 1} gave selection rates 0.1 and -0.5 and a TPR of
        -0.5; {1, 2} gave rates 1.55 and 1.25; margins all below 0.5 read as
        rejections and every rate constraint answered 0.0, satisfied, in silence."""
        decided, y_true, groups = _rate_data()
        with pytest.raises(ValueError, match=match):
            cls(0.05).compute_violation(coding(decided), y_true, groups)

    @pytest.mark.parametrize("cls", RATE_CLASSES)
    def test_the_signed_push_is_refused_on_the_same_input(self, cls):
        decided, y_true, groups = _rate_data()
        with pytest.raises(ValueError, match="not a 0 or 1"):
            cls(0.05).signed_constraint_value(np.where(decided == 1, 1, -1), y_true, groups, "a")
        with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
            cls(0.05).signed_constraint_value(
                np.where(decided == 1, 0.3, -2.0), y_true, groups, "a"
            )

    @pytest.mark.parametrize(
        "as_given",
        [
            lambda d: d,
            lambda d: d.astype(bool),
            lambda d: np.where(d == 1, 0.8, 0.2),  # probabilities thresholded at 0.5
            lambda d: d.astype(float),
        ],
    )
    def test_control_0_1_decisions_and_probabilities_are_still_measured(self, as_given):
        decided, y_true, groups = _rate_data()
        hand = _hand_rates(decided, y_true, groups)
        pred = as_given(decided)
        dp = DemographicParityConstraint(0.05).compute_violation(pred, y_true, groups)
        assert dp.overall_violation == pytest.approx(abs(hand["a"]["sel"] - hand["b"]["sel"]))
        eo = EqualOpportunityConstraint(0.05).compute_violation(pred, y_true, groups)
        assert eo.overall_violation == pytest.approx(abs(hand["a"]["tpr"] - hand["b"]["tpr"]))
        fp = FalsePositiveRateParityConstraint(0.05).compute_violation(pred, y_true, groups)
        assert fp.overall_violation == pytest.approx(abs(hand["a"]["fpr"] - hand["b"]["fpr"]))
        odds = EqualizedOddsConstraint(0.05).compute_violation(pred, y_true, groups)
        assert odds.overall_violation == pytest.approx(
            max(abs(hand["a"]["tpr"] - hand["b"]["tpr"]), abs(hand["a"]["fpr"] - hand["b"]["fpr"]))
        )
        overall = decided.mean()
        assert DemographicParityConstraint(0.05).signed_constraint_value(
            pred, y_true, groups, "a"
        ) == pytest.approx(hand["a"]["sel"] - overall)

    def test_control_an_unscored_row_is_still_disclosed_not_refused(self):
        """A NaN score is the existing could-not-check (counted, verdict withdrawn),
        not a coding problem."""
        decided, y_true, groups = _rate_data()
        pred = decided.astype(float)
        pred[0] = np.nan
        v, msgs = _messages(
            lambda: DemographicParityConstraint(0.05).compute_violation(pred, y_true, groups)
        )
        assert v.details["n_unscored_rows"] == 1
        assert v.could_not_evaluate is True
        assert any("no usable score" in m for m in msgs)


class TestBoundedGroupLossReadsAProbability:
    def _data(self):
        rng = np.random.default_rng(1)
        y = np.r_[np.ones(60), rng.integers(0, 2, 60)].astype(int)
        s = np.array(["a"] * 60 + ["b"] * 60)
        margin = np.where(y == 1, 0.4, -3.0)  # a perfect classifier in margin units
        return margin, y, s

    def test_a_margin_is_refused_not_thresholded_as_a_probability(self):
        """Measured before: group losses {a 1.0, b 0.567}, violation 0.138,
        is_satisfied False, and a push of 0.138 on group a, for a classifier
        that makes no error."""
        margin, y, s = self._data()
        with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
            BoundedGroupLossConstraint(0.1).compute_violation(margin, y, s)
        with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
            BoundedGroupLossConstraint(0.1).signed_constraint_value(margin, y, s, "a")

    def test_control_the_same_model_as_probabilities_has_no_loss(self):
        margin, y, s = self._data()
        prob = 1.0 / (1.0 + np.exp(-margin))
        v = BoundedGroupLossConstraint(0.1).compute_violation(prob, y, s)
        assert v.details["group_losses"] == {"a": pytest.approx(0.0), "b": pytest.approx(0.0)}
        assert v.overall_violation == pytest.approx(0.0)

    def test_control_a_custom_loss_owns_its_own_scale(self):
        margin, y, s = self._data()

        def squared(pred, truth):
            return float(
                np.mean((np.asarray(pred, dtype=float) - np.asarray(truth, dtype=float)) ** 2)
            )

        v = BoundedGroupLossConstraint(0.1, loss_fn=squared).compute_violation(margin, y, s)
        hand_a = float(np.mean((margin[:60] - y[:60]) ** 2))
        assert v.details["group_losses"]["a"] == pytest.approx(hand_a)


# ---------------------------------------------------------------------------
# to_dict: null, not false, for a verdict nobody measured
# ---------------------------------------------------------------------------


class TestTheJsonFormsWriteNullForAnUnmeasuredVerdict:
    def test_constraint_violation_dict(self):
        rng = np.random.default_rng(2)
        v = _quiet(
            lambda: DemographicParityConstraint(0.05).compute_violation(
                np.ones(200), rng.integers(0, 2, 200), ["a"] * 200
            )
        )
        assert v.could_not_evaluate is True and v.is_satisfied is False
        d = json.loads(json.dumps(v.to_dict(), allow_nan=False))
        assert d["is_satisfied"] is None
        assert d["could_not_evaluate"] is True

    def test_control_a_measured_verdict_is_written_as_it_is(self):
        decided, y_true, groups = _rate_data()
        for tol, expected in ((0.05, False), (0.9, True)):
            v = DemographicParityConstraint(tol).compute_violation(decided, y_true, groups)
            assert v.to_dict()["is_satisfied"] is expected

    def test_reduction_and_optimization_result_dicts(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(200, 3))
        y = (X[:, 0] + rng.normal(size=200) > 0).astype(int)
        result = _quiet(
            lambda: ExponentiatedGradient(
                LogisticRegression(), DemographicParityConstraint(0.05), max_iterations=10
            ).fit(X, y, sensitive_attr=np.array(["a"] * 200))
        )
        assert result.fairness_metrics["constraint_satisfied"] is False  # object: fail-closed
        payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
        assert payload["fairness_metrics"]["insufficient_data"] is True
        assert payload["fairness_metrics"]["constraint_satisfied"] is None
        assert payload["optimization_result"]["final_violation"] is None
        assert payload["optimization_result"]["converged"] is None
        assert result.optimization_result.converged is False

    def test_control_a_measured_fit_keeps_its_verdicts(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(300, 3))
        s = np.where(rng.random(300) < 0.5, "a", "b")
        y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)
        result = _quiet(
            lambda: ExponentiatedGradient(
                LogisticRegression(), DemographicParityConstraint(0.2), max_iterations=10
            ).fit(X, y, sensitive_attr=s)
        )
        payload = result.to_dict()
        assert payload["fairness_metrics"]["insufficient_data"] is False
        assert payload["fairness_metrics"]["constraint_satisfied"] is bool(
            result.fairness_metrics["constraint_satisfied"]
        )
        assert payload["optimization_result"]["converged"] is bool(
            result.optimization_result.converged
        )
        measured = OptimizationResult(
            converged=True, n_iterations=2, final_violation=0.01, best_gap=0.01
        )
        assert measured.to_dict()["converged"] is True


# ---------------------------------------------------------------------------
# Ensembles: a probability is a mixture
# ---------------------------------------------------------------------------


class _P:
    def __init__(self, p):
        self.p = p
        self.classes_ = np.array([0, 1])

    def predict(self, X):
        return np.full(len(X), int(self.p >= 0.5))

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def _result(members, weights):
    return ReductionResult(
        members,
        np.asarray(weights, dtype=float),
        OptimizationResult(converged=True, n_iterations=1, final_violation=0.0, best_gap=0.0),
        0.0,
        1.0,
        {},
    )


BUILDERS = [lambda m, w: EnsembleClassifier(m, np.asarray(w, dtype=float)), _result]


class TestAnEnsembleProbabilityIsAMixture:
    @pytest.mark.parametrize("build", BUILDERS)
    @pytest.mark.parametrize(
        "weights, total", [([2.5, 2.5], "5"), ([0.3, 0.3], "0.6"), ([0.6, 0.42], "1.02")]
    )
    def test_weights_off_the_probability_scale_are_refused(self, build, weights, total):
        """Measured before: 5.0 under [2.5, 2.5] and 0.6 for two members that both
        say 1.0 under [0.3, 0.3], returned with one warning each."""
        X = np.zeros((4, 2))
        with pytest.raises(ValueError, match=rf"weights total {total}, not 1"):
            build([_P(1.0), _P(1.0)], weights).predict_proba(X)

    @pytest.mark.parametrize("build", BUILDERS)
    def test_control_a_mixture_returns_the_weighted_probability(self, build):
        X = np.zeros((4, 2))
        out, msgs = _messages(lambda: build([_P(0.9), _P(0.3)], [0.25, 0.75]).predict_proba(X))
        np.testing.assert_allclose(out, np.full(4, 0.25 * 0.9 + 0.75 * 0.3))
        assert msgs == []

    @pytest.mark.parametrize("build", BUILDERS)
    def test_control_predict_keeps_its_own_rule(self, build):
        """predict votes on labels and refuses only rows the scale decides; a
        unanimous ensemble under [2.5, 2.5] still predicts 1."""
        X = np.zeros((3, 2))
        labels = _quiet(lambda: build([_P(1.0), _P(1.0)], [2.5, 2.5]).predict(X))
        np.testing.assert_array_equal(labels, np.ones(3, dtype=int))


class TestCollapsedFitDisclosureOnPredictProba:
    """SEMI-PROVEN to pinned: the flag branch on ExponentiatedGradient.predict_proba is
    the only disclosure that can see a constant 0.2 'prior' column, and removing it
    left every test green."""

    def _data(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(120, 2))
        s = np.where(rng.random(120) < 0.5, "a", "b")
        y = (rng.random(120) < 0.2).astype(int)
        return X, y, s

    def test_a_collapsed_fit_warns_from_predict_proba_itself(self):
        X, y, s = self._data()
        eg = ExponentiatedGradient(
            DummyClassifier(strategy="prior"), DemographicParityConstraint(0.05), max_iterations=5
        )
        _quiet(lambda: eg.fit(X, y, sensitive_attr=s))
        assert eg.get_result().fairness_metrics["degenerate_constant_predictions"] is True
        scores, msgs = _messages(lambda: eg.predict_proba(X))
        # The value is an ordinary looking probability, so only the flag can say it.
        assert np.unique(scores).size == 1 and 0.0 < float(scores[0]) < 1.0
        assert any(
            m.startswith("ExponentiatedGradient.predict_proba:") and "single class" in m
            for m in msgs
        ), msgs

    def test_control_a_fit_that_separates_rows_does_not_warn(self):
        rng = np.random.default_rng(6)
        X = rng.normal(size=(300, 2))
        s = np.where(rng.random(300) < 0.5, "a", "b")
        y = (X[:, 0] + 0.3 * rng.normal(size=300) > 0).astype(int)
        eg = ExponentiatedGradient(
            LogisticRegression(), DemographicParityConstraint(0.3), max_iterations=5
        )
        _quiet(lambda: eg.fit(X, y, sensitive_attr=s))
        assert eg.get_result().fairness_metrics["degenerate_constant_predictions"] is False
        _scores, msgs = _messages(lambda: eg.predict_proba(X))
        assert not [m for m in msgs if "single class" in m]


# ---------------------------------------------------------------------------
# create_constraint: the factory's own choice of class
# ---------------------------------------------------------------------------


class TestCreateConstraintBuildsTheNamedConstraint:
    """SEMI-PROVEN to pinned: mapping a name to the wrong class left the tests green."""

    @pytest.mark.parametrize(
        "name, cls",
        [
            ("demographic_parity", DemographicParityConstraint),
            ("equalized_odds", EqualizedOddsConstraint),
            ("equal_opportunity", EqualOpportunityConstraint),
            ("tpr_parity", EqualOpportunityConstraint),
            ("fpr_parity", FalsePositiveRateParityConstraint),
            ("bounded_group_loss", BoundedGroupLossConstraint),
        ],
    )
    def test_each_name_builds_its_class(self, name, cls):
        assert type(create_constraint(name, tolerance=0.1)) is cls

    def test_and_measures_what_its_name_says(self):
        decided, y_true, groups = _rate_data()
        hand = _hand_rates(decided, y_true, groups)
        tpr_gap = abs(hand["a"]["tpr"] - hand["b"]["tpr"])
        sel_gap = abs(hand["a"]["sel"] - hand["b"]["sel"])
        fpr_gap = abs(hand["a"]["fpr"] - hand["b"]["fpr"])
        assert not math.isclose(tpr_gap, sel_gap)  # the fixture tells them apart
        for name, gap in (
            ("tpr_parity", tpr_gap),
            ("demographic_parity", sel_gap),
            ("fpr_parity", fpr_gap),
        ):
            v = create_constraint(name, tolerance=0.1).compute_violation(decided, y_true, groups)
            assert v.overall_violation == pytest.approx(gap), name


# ---------------------------------------------------------------------------
# reductions.ThresholdOptimizer reads its labels on every path
# ---------------------------------------------------------------------------


class TestTheReductionsThresholdOptimizerReadsItsLabels:
    def _data(self):
        rng = np.random.default_rng(7)
        x0 = rng.normal(size=400)
        p = 1.0 / (1.0 + np.exp(-2.0 * x0))
        y = (rng.random(400) < p).astype(int)
        g = np.where(rng.random(400) < 0.5, "a", "b")
        return p, y, g

    @pytest.mark.parametrize("cls", [DemographicParityConstraint, EqualOpportunityConstraint])
    def test_a_1_2_coding_is_refused_on_every_constraint(self, cls):
        """Measured before (demographic parity): thresholds moved from
        {a 0.475, b 0.5} to {a 0.079, b 0.119}, satisfied, no warning."""
        p, y, g = self._data()
        with pytest.raises(ValueError, match="not a 0 or 1"):
            ThresholdOptimizer(cls(0.05)).fit(p, y + 1, sensitive_attr=g)

    def test_unlabelled_rows_are_refused(self):
        p, y, g = self._data()
        holed = y.astype(float)
        holed[::5] = np.nan
        with pytest.raises(ValueError, match="80 of 400 row"):
            ThresholdOptimizer(DemographicParityConstraint(0.05)).fit(p, holed, sensitive_attr=g)

    def test_control_0_1_labels_in_any_dtype_fit_identically(self):
        p, y, g = self._data()
        fits = []
        for labels in (y, y.astype(float), y.astype(bool)):
            opt = ThresholdOptimizer(DemographicParityConstraint(0.05))
            _quiet(lambda opt=opt, labels=labels: opt.fit(p, labels, sensitive_attr=g))
            fits.append(opt.get_thresholds())
            assert opt.constraint_satisfied_ is not None
        assert fits[0] == fits[1] == fits[2]


# ---------------------------------------------------------------------------
# The regression baseline (a caller traced): a margin is not a decision
# ---------------------------------------------------------------------------


class TestTheRegressionBaselineIsNotGivenARateVerdict:
    def test_regression_outputs_outside_0_1_leave_the_constraint_unevaluated(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(240, 2))
        y = X[:, 0] * 2.0 + rng.normal(scale=0.1, size=240)
        s = np.where(X[:, 1] > 0, "A", "B")
        analyzer = FairnessTrainingAnalyzer(X, y, s, task_type="regression")
        pred = LinearRegression().fit(X, y).predict(X)
        result, msgs = _messages(lambda: analyzer.evaluate_baseline(y_pred=pred))
        assert result.fairness_violation is None and result.constraint_satisfied is None
        assert result.parameters["constraint_evaluated"] is False
        assert any("NOT EVALUATED" in m for m in msgs)
        # The R^2 is a real measurement and stays.
        hand_r2 = 1 - np.mean((pred - y) ** 2) / np.var(y)
        assert result.accuracy == pytest.approx(hand_r2)

    def test_control_a_classification_baseline_is_still_graded(self):
        decided, y_true, groups = _rate_data()
        X = np.random.default_rng(9).normal(size=(120, 2))
        analyzer = FairnessTrainingAnalyzer(X, y_true, groups)
        result = _quiet(lambda: analyzer.evaluate_baseline(y_pred=decided))
        hand = _hand_rates(decided, y_true, groups)
        assert result.fairness_violation == pytest.approx(abs(hand["a"]["sel"] - hand["b"]["sel"]))


def test_constraint_violation_object_is_unchanged_by_the_dict_rule():
    """The JSON boundary changed; the object a caller steers on did not."""
    cv = ConstraintViolation(
        "demographic_parity", float("nan"), {}, False, 0.05, {"insufficient_data": True}
    )
    assert cv.is_satisfied is False and cv.to_dict()["is_satisfied"] is None
