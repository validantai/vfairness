"""G2-10 fix wave, xai.explainers (2026-12-01).

The second examiner proved, by running, that ``supports()`` said yes for models
``explain_local`` then crashed on or fabricated for (a regressor read as a class
by Anchors, predict-only models handed to DiCE's predict_proba backend, text
labels handed to LIME and KernelSHAP, a 3-class model to LinearSHAP, AdaBoost and
Bagging to TreeSHAP), that LIME explained each row's own argmax class without
saying which, that KernelSHAP published unselected features as exact zeros, that
LinearSHAP labelled every model log-odds, and that TreeSHAP read a one-class
forest as P(positive) = 1.0. Expected values are recomputed here.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor
from sklearn.svm import SVC, LinearSVC

pytest.importorskip("shap")
pytest.importorskip("lime")

from vfairness.exceptions import ConfigurationError  # noqa: E402
from vfairness.xai.explainers.lime_adapter import LimeExplainer  # noqa: E402
from vfairness.xai.explainers.shap_adapter import (  # noqa: E402
    KernelShapExplainer,
    LinearShapExplainer,
    TreeShapExplainer,
)

KW = dict(subject_id="s", model_hash="m", data_hash="d")


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _messages(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(w.message) for w in caught]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = (3 * X[:, 0] + rng.normal(size=300) > 0).astype(int)
    return X, y


@pytest.fixture(scope="module")
def text_svc(data):
    X, _ = data
    return LinearSVC().fit(X, np.where(X[:, 0] + X[:, 1] > 0, "approved", "denied"))


# ---------------------------------------------------------------------------
# supports() answers for the model it gets
# ---------------------------------------------------------------------------


def _anchors():
    from vfairness.xai.explainers.anchors_adapter import AnchorsExplainer

    try:
        return AnchorsExplainer()
    except ImportError as exc:  # pragma: no cover (optional extra)
        pytest.skip(f"anchor-exp not installed: {exc}")


def _dice():
    from vfairness.xai.explainers.dice_adapter import DiceCounterfactualExplainer

    try:
        return DiceCounterfactualExplainer()
    except ImportError as exc:  # pragma: no cover
        pytest.skip(f"dice-ml not installed: {exc}")


class _ProbaOnly:
    def __init__(self, m):
        self.m = m

    def predict_proba(self, a):
        return self.m.predict_proba(np.asarray(a, dtype=float))


class TestAnchorsNeedsAClass:
    def test_a_regressor_and_text_labels_are_declined_and_refused(self, data, text_svc):
        """Measured before: supports True for LinearRegression, then an output of 2.7
        published as prediction 2.0 / predicted_class '2'; text labels died in int()."""
        X, _ = data
        a = _anchors()
        reg = LinearRegression().fit(X, 3 * X[:, 0])
        for model, match in ((reg, "is a regressor"), (text_svc, "text labels")):
            with pytest.warns(UserWarning, match=match):
                assert a.supports(model, "blackbox") is False
            with pytest.raises(ValueError, match=match):
                a.explain_local(model, np.array([0.9, 0.0, 0.0]), X[:80], instance_id="i", **KW)

    def test_a_bare_callable_with_continuous_output_is_refused_at_run_time(self, data):
        X, _ = data
        reg = LinearRegression().fit(X, 3 * X[:, 0])
        with pytest.raises(ValueError, match="non-integer outputs"):
            _quiet(
                lambda: _anchors().explain_local(
                    lambda arr: reg.predict(arr),
                    np.array([0.9, 0.0, 0.0]),
                    X[:80],
                    instance_id="i",
                    **KW,
                )
            )

    def test_control_a_classifier_is_accepted_and_explained(self, data):
        X, y = data
        lr = LogisticRegression().fit(X, y)
        a = _anchors()
        _, msgs = _messages(lambda: a.supports(lr, "blackbox"))
        assert a.supports(lr, "blackbox") is True and msgs == []
        e = _quiet(lambda: a.explain_local(lr, X[0], X[:120], instance_id="i", **KW))
        assert e.prediction == float(lr.predict(X[:1])[0])


class TestDiceNeedsPredictProba:
    def test_predict_only_models_are_declined_and_refused(self, data):
        X, y = data
        d = _dice()
        lr = LogisticRegression().fit(X, y)
        for model in (LinearSVC().fit(X, y), lambda a: lr.predict(a)):
            with pytest.warns(UserWarning, match="no predict_proba"):
                assert d.supports(model, "blackbox") is False
        import pandas as pd

        df = pd.DataFrame(X, columns=["a", "b", "c"]).assign(y=y)
        with pytest.raises(ValueError, match="no predict_proba"):
            d.explain_local(
                LinearSVC().fit(X, y), X[0], instance_id="i", dataframe=df, outcome_name="y", **KW
            )

    def test_a_predict_proba_only_model_is_accepted(self, data):
        """Measured before: supports False while explain_local returned 2 counterfactuals."""
        X, y = data
        assert _dice().supports(_ProbaOnly(LogisticRegression().fit(X, y)), "blackbox") is True

    def test_control_a_fitted_classifier_is_accepted(self, data):
        X, y = data
        assert _dice().supports(LogisticRegression().fit(X, y), "blackbox") is True


class TestTextLabelsAreNotNumbers:
    @pytest.mark.parametrize("cls", [LimeExplainer, KernelShapExplainer])
    def test_a_text_labelled_hard_classifier_is_declined_and_refused(self, cls, data, text_svc):
        """Measured before: supports True, then lime 'could not convert string to
        float' and shap "ufunc 'multiply' did not contain a loop"."""
        X, _ = data
        adapter = cls()
        with pytest.warns(UserWarning, match="labels are text"):
            assert adapter.supports(text_svc, "blackbox") is False
        with pytest.raises(ValueError, match="labels are text"):
            adapter.explain_local(text_svc, X[0], X[:80], instance_id="i", **KW)

    @pytest.mark.parametrize("cls", [LimeExplainer, KernelShapExplainer])
    def test_control_numeric_hard_classifiers_and_proba_models_are_accepted(self, cls, data):
        X, y = data
        _, msgs = _messages(
            lambda: [
                cls().supports(m, "blackbox")
                for m in (LinearSVC().fit(X, y), LogisticRegression().fit(X, y))
            ]
        )
        assert msgs == []
        assert cls().supports(LinearSVC().fit(X, y), "blackbox") is True
        text_with_proba = LogisticRegression().fit(X, np.where(y == 1, "yes", "no"))
        assert cls().supports(text_with_proba, "blackbox") is True


class TestLinearAndTreeSupports:
    def test_a_multi_class_linear_model_is_declined_and_refused(self, data):
        X, _ = data
        m3 = LogisticRegression().fit(X, np.digitize(X[:, 0], [-0.5, 0.5]))
        with pytest.warns(UserWarning, match="3 coefficient rows"):
            assert LinearShapExplainer().supports(m3, "linear") is False
        with pytest.raises(ValueError, match="3 coefficient rows"):
            LinearShapExplainer().explain_local(m3, X[0], X[:50], instance_id="i", **KW)

    @pytest.mark.parametrize(
        "make",
        [
            lambda X, y: AdaBoostClassifier(n_estimators=5).fit(X, y),
            lambda X, y: BaggingClassifier(LogisticRegression(), n_estimators=3).fit(X, y),
            lambda X, y: BaggingClassifier(SVC(), n_estimators=3).fit(X, y),
            lambda X, y: VotingClassifier(
                [("lr", LogisticRegression()), ("rf", RandomForestClassifier(5, random_state=0))],
                voting="soft",
            ).fit(X, y),
        ],
    )
    def test_an_ensemble_shap_cannot_read_is_declined(self, make, data):
        """Measured before: True, then InvalidModelError inside explain_global."""
        X, y = data
        with pytest.warns(UserWarning, match="cannot read"):
            assert TreeShapExplainer().supports(make(X, y), "tree") is False

    def test_control_trees_shap_reads_are_accepted(self, data):
        X, y = data
        for m in (
            RandomForestClassifier(10, random_state=0).fit(X, y),
            HistGradientBoostingClassifier(max_iter=5).fit(X, y),
            RandomForestRegressor(10, random_state=0).fit(X, X[:, 0]),
        ):
            out, msgs = _messages(lambda m=m: TreeShapExplainer().supports(m, "tree"))
            assert out is True and msgs == []
        assert LinearShapExplainer().supports(LogisticRegression().fit(X, y), "linear") is True
        assert LinearShapExplainer().supports(LinearRegression().fit(X, X[:, 0]), "linear") is True


# ---------------------------------------------------------------------------
# LIME explains one declared class
# ---------------------------------------------------------------------------


class TestLimeExplainsADeclaredClass:
    def test_both_sides_of_the_boundary_are_explained_for_the_positive_class(self, data):
        """Measured before: the P(y=1)=0.0 row came back prediction 0.94, f0 +0.595,
        the same sign as the P(y=1)=1.0 row, no class named."""
        X, y = data
        lr = LogisticRegression().fit(X, y)
        rows = np.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
        out = _quiet(
            lambda: LimeExplainer().explain_global(lr, rows, X[:100], num_samples=500, **KW)
        )
        p1 = lr.predict_proba(rows)[:, 1]
        assert p1[0] > 0.9 and p1[1] < 0.1
        for e, prob in zip(out, p1):
            assert e.params["explained_class"] == 1
            assert e.params["explained_class_index"] == 1
            assert e.params["model_probability"] == pytest.approx(prob)
            assert e.scope == "global"
        # lime discretizes: f0 sits in its top bin on the first row (raising
        # P(y=1)) and in its bottom bin on the second (lowering it), so for ONE
        # class the signs are opposite. Before, both came back positive, because
        # the second row was explained for class 0. The surrogate's prediction
        # sits on the side of the model's own probability.
        assert out[0].attributions[0].contribution > 0 > out[1].attributions[0].contribution
        assert out[0].prediction > 0.5 > out[1].prediction

    def test_a_named_class_is_explained_and_recorded(self, data):
        X, y = data
        lr = LogisticRegression().fit(X, np.where(y == 1, "yes", "no"))
        e = _quiet(
            lambda: LimeExplainer().explain_local(
                lr,
                np.array([2.0, 0, 0]),
                X[:100],
                instance_id="i",
                num_samples=500,
                target_class="no",
                **KW,
            )
        )
        assert e.params["explained_class"] == "no"
        assert e.params["model_probability"] == pytest.approx(lr.predict_proba([[2.0, 0, 0]])[0, 0])
        assert e.attributions[0].contribution < 0  # f0 lowers P('no')

    def test_a_multi_class_model_must_name_its_class(self, data):
        X, _ = data
        m3 = LogisticRegression().fit(X, np.digitize(X[:, 0], [-0.5, 0.5]))
        with pytest.raises(ConfigurationError, match="target_class="):
            _quiet(
                lambda: LimeExplainer().explain_local(
                    m3, X[0], X[:100], instance_id="i", num_samples=500, **KW
                )
            )
        e = _quiet(
            lambda: LimeExplainer().explain_local(
                m3, X[0], X[:100], instance_id="i", num_samples=500, target_class=2, **KW
            )
        )
        assert e.params["explained_class"] == 2

    def test_control_regression_mode_names_no_class(self, data):
        X, _ = data
        reg = LinearRegression().fit(X, 2 * X[:, 0])
        e = _quiet(
            lambda: LimeExplainer().explain_local(
                reg, X[0], X[:100], instance_id="i", num_samples=500, **KW
            )
        )
        assert e.params["mode"] == "regression" and e.params["explained_class"] is None
        assert e.attributions[0].contribution > 0


# ---------------------------------------------------------------------------
# KernelSHAP explains every feature
# ---------------------------------------------------------------------------


class TestKernelShapExplainsEveryFeature:
    def test_fifteen_features_match_the_closed_form(self):
        """Measured before: five attributions exactly 0.0 against a closed form of
        1.80 .. 3.02 (shap's default feature selection)."""
        rng = np.random.default_rng(1)
        X = rng.normal(size=(200, 15))
        coef = np.linspace(1, 3, 15)
        model = LinearRegression().fit(X, X @ coef)
        x = np.full(15, 2.0)
        e = _quiet(
            lambda: KernelShapExplainer().explain_local(model, x, X[:40], instance_id="i", **KW)
        )
        got = np.array([a.contribution for a in e.attributions])
        exact = coef * (x - X[:40].mean(axis=0))
        assert int((got == 0.0).sum()) == 0
        np.testing.assert_allclose(got, exact, rtol=1e-6, atol=1e-6)
        assert e.params["l1_reg"] is False
        out = _quiet(lambda: KernelShapExplainer().explain_global(model, X[:2], X[:40], **KW))
        assert {r.scope for r in out} == {"global"}
        assert all(
            int((np.array([a.contribution for a in r.attributions]) == 0.0).sum()) == 0 for r in out
        )

    @pytest.mark.parametrize("nsamples", [1, 2, 5, 0, 3.5, True])
    def test_too_few_samples_are_refused(self, nsamples, data):
        """Measured before: nsamples=1 gave f1 exactly 0.0 for a true -0.0205."""
        X, _ = data
        model = LinearRegression().fit(X, X @ np.array([0.5, -0.2, 0.05]))
        with pytest.raises(ConfigurationError, match="at least 6"):
            KernelShapExplainer().explain_local(
                model, X[0], X[:40], instance_id="i", nsamples=nsamples, **KW
            )

    def test_a_feature_selection_request_is_refused(self, data):
        X, _ = data
        model = LinearRegression().fit(X, X[:, 0])
        with pytest.raises(ConfigurationError, match="l1_reg"):
            KernelShapExplainer().explain_local(
                model, X[0], X[:40], instance_id="i", l1_reg="num_features(2)", **KW
            )

    def test_control_the_exhaustive_floor_is_exact(self, data):
        X, _ = data
        coef = np.array([0.5, -0.2, 0.05])
        model = LinearRegression().fit(X, X @ coef)
        e = _quiet(
            lambda: KernelShapExplainer().explain_local(
                model, X[0], X[:40], instance_id="i", nsamples=6, **KW
            )
        )
        np.testing.assert_allclose(
            [a.contribution for a in e.attributions], coef * (X[0] - X[:40].mean(axis=0)), atol=1e-8
        )


# ---------------------------------------------------------------------------
# LinearSHAP labels the space the model is in; TreeSHAP has a positive class
# ---------------------------------------------------------------------------


class TestLinearShapUnits:
    def test_a_regressor_is_explained_in_target_units(self, data):
        X, _ = data
        m = LinearRegression().fit(X, 3 * X[:, 0] + 2 * X[:, 1] + 100)
        e, msgs = _messages(
            lambda: LinearShapExplainer().explain_local(m, X[0], X[:50], instance_id="i", **KW)
        )
        assert e.units == "raw" and e.params["units_verified"] is True
        assert "target's own units" in e.params["output_space"]
        assert e.prediction == pytest.approx(float(m.predict(X[:1])[0]))
        assert e.params["local_accuracy_ok"] is True and msgs == []

    def test_a_log_link_glm_is_explained_in_its_linear_predictor(self, data):
        X, _ = data
        rng = np.random.default_rng(2)
        m = PoissonRegressor().fit(X, rng.poisson(np.exp(0.3 * X[:, 0] + 0.5)))
        e = _quiet(
            lambda: LinearShapExplainer().explain_local(m, X[0], X[:50], instance_id="i", **KW)
        )
        assert e.units == "raw" and "log of the predicted mean" in e.params["output_space"]
        assert e.prediction == pytest.approx(float(np.log(m.predict(X[:1])[0])))
        assert e.params["local_accuracy_ok"] is True

    def test_a_margin_classifier_is_not_labelled_log_odds(self, data):
        X, y = data
        m = LinearSVC().fit(X, y)
        e = _quiet(
            lambda: LinearShapExplainer().explain_local(m, X[0], X[:50], instance_id="i", **KW)
        )
        assert e.units == "raw" and "decision-function margin" in e.params["output_space"]

    def test_control_logistic_regression_stays_log_odds(self, data):
        X, y = data
        m = LogisticRegression().fit(X, y)
        e, msgs = _messages(
            lambda: LinearShapExplainer().explain_local(m, X[0], X[:50], instance_id="i", **KW)
        )
        assert e.units == "log-odds" and e.params["units_verified"] is True
        assert e.prediction == pytest.approx(float(m.decision_function(X[:1])[0]))
        assert msgs == []
        out = _quiet(lambda: LinearShapExplainer().explain_global(m, X[:2], X[:50], **KW))
        assert {r.scope for r in out} == {"global"}


class TestTreeShapHasAPositiveClass:
    def test_a_forest_fitted_on_one_negative_outcome_is_refused(self, data):
        """Measured before: every row prediction 1.0, units 'probability',
        units_verified True, while P(y=1) is 0 by construction."""
        X, _ = data
        rf0 = RandomForestClassifier(10, random_state=0).fit(X, np.zeros(300, dtype=int))
        with pytest.raises(ValueError, match="single outcome"):
            TreeShapExplainer().explain_global(rf0, X[:3], **KW)
        with pytest.raises(ValueError, match="single outcome"):
            TreeShapExplainer().explain_local(rf0, X[0], instance_id="i", **KW)
        with pytest.warns(UserWarning, match="single outcome"):
            assert TreeShapExplainer().supports(rf0, "tree") is False

    def test_control_a_forest_fitted_on_the_positive_outcome_alone_is_true(self, data):
        X, _ = data
        rf1 = RandomForestClassifier(10, random_state=0).fit(X, np.ones(300, dtype=int))
        out = _quiet(lambda: TreeShapExplainer().explain_global(rf1, X[:2], **KW))
        assert [e.prediction for e in out] == [pytest.approx(1.0)] * 2
        assert {e.params["explained_class"] for e in out} == {1}

    def test_control_a_binary_forest_names_its_class_and_scope(self, data):
        X, y = data
        rf = RandomForestClassifier(10, random_state=0).fit(X, y)
        out = _quiet(lambda: TreeShapExplainer().explain_global(rf, X[:3], **KW))
        for e, p in zip(out, rf.predict_proba(X[:3])[:, 1]):
            assert e.prediction == pytest.approx(p, abs=1e-6)
            assert e.params["explained_class"] == 1 and e.scope == "global"
