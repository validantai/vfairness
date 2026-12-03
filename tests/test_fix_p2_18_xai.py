"""P2-18 fix wave: the XAI and report-explainer findings the second examiner proved.

One block per audited unit. Each refusal sits beside a healthy control that shows
real data is still measured, and expected values are recomputed independently
(the model's own predict_proba, the logistic link, a mean over the background),
never copied from the output.
"""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from vfairness.exceptions import ConfigurationError
from vfairness.explainer import (
    FairnessExplainer,
    _explain_bias_audit,
    _explain_reweighting_analysis,
    _explain_validation_result,
)
from vfairness.in_processing.analyzer import FairnessTrainingReport, MethodComparison
from vfairness.xai.diagnostics.adversarial import (
    multi_seed_adversarial_probe,
    slack_adversarial_probe,
)
from vfairness.xai.explainers.anchors_adapter import AnchorsExplainer
from vfairness.xai.explainers.base import prediction_fn_available
from vfairness.xai.explainers.dice_adapter import DiceCounterfactualExplainer
from vfairness.xai.explainers.lime_adapter import LimeExplainer
from vfairness.xai.explainers.shap_adapter import KernelShapExplainer, TreeShapExplainer
from vfairness.xai.schemas import (
    CounterfactualExplanation,
    CounterfactualInstance,
    FairnessDecomposition,
)

KW = dict(subject_id="s", model_hash="m", data_hash="d")


def _data(seed: int = 0, n: int = 300):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = (X[:, 2] + 0.8 * X[:, 0] > 0).astype(int)
    return X, y


# ExplanationReport through _explain_training_report: not evaluated is not failed.


def _training_report(*comparisons: MethodComparison) -> FairnessTrainingReport:
    return FairnessTrainingReport(
        timestamp="t",
        data_info={},
        task_type="classification",
        baseline_metrics={},
        fairness_analysis={},
        method_comparisons=list(comparisons),
        recommendation=None,  # type: ignore[arg-type]
        tradeoff_analysis={},
        critical_issues=[],
        action_items=[],
    )


def _comparison_card(report):
    out = FairnessExplainer.explain(report)
    card = [e for e in out.explanations if e.metric_name == "Training Method Comparison"]
    assert len(card) == 1
    return out, card[0]


def test_unevaluated_methods_are_not_read_as_measured_breaches():
    not_evaluated = _training_report(
        MethodComparison("a", 0.81, None, None), MethodComparison("b", 0.79, None, None)
    )
    breached = _training_report(
        MethodComparison("a", 0.81, 0.31, False), MethodComparison("b", 0.79, 0.40, False)
    )
    out_ne, card_ne = _comparison_card(not_evaluated)
    out_br, card_br = _comparison_card(breached)

    # Control: two MEASURED breaches keep their verdict and wording.
    assert card_br.evaluation == "0/2 methods satisfy the fairness constraint."
    assert card_br.severity == "medium"
    # The defect: the unevaluated pair read byte-identical to the breaches.
    assert card_ne.evaluation != card_br.evaluation
    assert card_ne.value != card_br.value
    assert "COULD NOT CHECK" in card_ne.evaluation
    assert "0/2" not in card_ne.evaluation
    assert out_ne.to_dict()["explanations"][0]["evaluation"] == card_ne.evaluation
    assert card_ne.severity != "info" and out_ne.severity != "info"


def test_one_met_one_not_evaluated_counts_only_the_evaluated():
    _, card = _comparison_card(
        _training_report(
            MethodComparison("a", 0.81, 0.01, True), MethodComparison("b", 0.79, None, None)
        )
    )
    assert card.evaluation.startswith("1/1 evaluated methods satisfy")
    assert "COULD NOT CHECK: 1 method(s)" in card.evaluation
    assert "1/2" not in card.evaluation
    # Healthy control: every method evaluated, one met.
    _, healthy = _comparison_card(
        _training_report(
            MethodComparison("a", 0.81, 0.01, True), MethodComparison("b", 0.79, 0.3, False)
        )
    )
    assert healthy.evaluation == "1/2 methods satisfy the fairness constraint."
    assert healthy.severity == "low"


# The other report producers: an empty object is not a pass.


def test_validation_without_a_verdict_is_not_a_pass():
    out = _explain_validation_result(SimpleNamespace())
    assert out.severity != "info"
    assert "PASSED" not in out.summary and "COULD NOT CHECK" in out.summary
    assert out.explanations[0].value == "COULD NOT CHECK"
    # Controls: a real verdict either way is still explained as before.
    passed = _explain_validation_result(SimpleNamespace(passed=True, issues=[]))
    assert passed.severity == "info" and passed.summary.startswith("Validation PASSED.")
    failed = _explain_validation_result(SimpleNamespace(passed=False, issues=[]))
    assert failed.severity == "high" and failed.summary.startswith("Validation FAILED.")


@pytest.mark.parametrize("score", ["absent", None, float("nan"), "0.1"])
def test_bias_audit_without_a_measured_score_is_not_minimal_risk(score):
    report = SimpleNamespace() if score == "absent" else SimpleNamespace(overall_risk_score=score)
    out = _explain_bias_audit(report)
    assert out.severity != "info"
    assert "COULD NOT CHECK" in out.summary
    assert "MINIMAL" not in out.explanations[0].evaluation


def test_bias_audit_with_a_measured_score_is_still_banded():
    out = _explain_bias_audit(SimpleNamespace(overall_risk_score=0.1))
    assert out.severity == "info"
    assert "MINIMAL band" in out.explanations[0].evaluation
    high = _explain_bias_audit(SimpleNamespace(overall_risk_score=0.8))
    assert "HIGH band" in high.explanations[0].evaluation


def test_reweighting_with_no_method_compared_recommends_nothing():
    for report in (
        SimpleNamespace(),
        SimpleNamespace(
            method_results=[], best_method="None (all methods failed)", failed_methods={"x": "e"}
        ),
    ):
        out = _explain_reweighting_analysis(report)
        assert out.severity != "info"
        assert "COULD NOT CHECK" in out.summary
        assert "Apply" not in out.explanations[0].recommendation


def test_reweighting_winner_that_reduced_nothing_is_not_recommended():
    methods = [SimpleNamespace(method="a"), SimpleNamespace(method="b")]
    none_helped = _explain_reweighting_analysis(
        SimpleNamespace(
            method_results=methods,
            best_method="a",
            metadata={"no_method_reduced_disparity": True},
        )
    )
    assert none_helped.severity == "medium"
    assert "none reduced" in none_helped.summary
    assert not none_helped.explanations[0].recommendation.startswith("Apply")
    # Control: a winner that did reduce the gap is recommended as before.
    helped = _explain_reweighting_analysis(
        SimpleNamespace(
            method_results=methods,
            best_method="a",
            metadata={"no_method_reduced_disparity": False},
        )
    )
    assert helped.severity == "info"
    assert helped.explanations[0].evaluation == "Recommended method: a."


# The adversarial probes: a bound no gap can cross, and one seed.

_BG = np.random.default_rng(0).normal(size=(400, 3))
_X = np.array([2.4, 2.4, 2.4])


def _scaffold(Z):
    off = (np.abs(np.asarray(Z)) > 2.5).any(axis=1).astype(float)
    return np.column_stack([1.0 - off, off])


def _constant(value):
    return lambda Z: np.full(len(Z), value)


@pytest.mark.parametrize("threshold", [1.0, 1.5, 1e300])
def test_a_threshold_no_probability_gap_can_cross_is_refused(threshold):
    with pytest.warns(UserWarning):
        multi = multi_seed_adversarial_probe(
            predict_fn=_scaffold, x=_X, background=_BG, threshold=threshold, n_seeds=4
        )
    assert multi.flag is None and math.isnan(multi.confidence)
    assert multi.reason.startswith("COULD NOT CHECK")
    with pytest.warns(UserWarning):
        flag, reason = slack_adversarial_probe(
            predict_fn=_scaffold, x=_X, background=_BG, threshold=threshold
        )
    assert flag is None and reason.startswith("COULD NOT CHECK")


def test_a_usable_threshold_still_measures_the_scaffold():
    # Recomputed independently: the scaffold's gap is the share of the cloud
    # that leaves the manifold minus the share of near neighbours that do.
    multi = multi_seed_adversarial_probe(
        predict_fn=_scaffold, x=_X, background=_BG, threshold=0.3, n_seeds=4
    )
    assert multi.flag is True and multi.confidence == pytest.approx(1.0)
    assert 0.3 < multi.mean_gap <= 1.0
    # Just below the ceiling is a coherent bound and is judged, not refused.
    near_ceiling = multi_seed_adversarial_probe(
        predict_fn=_scaffold, x=_X, background=_BG, threshold=0.99, n_seeds=4
    )
    assert near_ceiling.flag is False
    assert near_ceiling.mean_gap == pytest.approx(multi.mean_gap)
    flag, _ = slack_adversarial_probe(predict_fn=_scaffold, x=_X, background=_BG, threshold=0.3)
    assert flag is True


@pytest.mark.parametrize("n_seeds", [1, 0, -5, True, 2.5, "8"])
def test_fewer_than_two_seeds_have_no_agreement_and_are_refused(n_seeds):
    with pytest.raises(ConfigurationError, match="n_seeds"):
        multi_seed_adversarial_probe(predict_fn=_scaffold, x=_X, background=_BG, n_seeds=n_seeds)


def test_two_seeds_run():
    res = multi_seed_adversarial_probe(predict_fn=_scaffold, x=_X, background=_BG, n_seeds=2)
    assert res.flag is True


@pytest.mark.parametrize("value", [0.3, 0.5, 0.7])
def test_a_constant_model_is_clean_at_threshold_zero_whatever_its_constant(value):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        multi = multi_seed_adversarial_probe(
            predict_fn=_constant(value), x=_BG[0], background=_BG, threshold=0.0, n_seeds=3
        )
        flag, _ = slack_adversarial_probe(
            predict_fn=_constant(value), x=_BG[0], background=_BG, threshold=0.0
        )
    assert multi.flag is False and multi.mean_gap == 0.0
    assert flag is False
    # Control: the scaffold still fires at threshold 0.0.
    assert (
        multi_seed_adversarial_probe(
            predict_fn=_scaffold, x=_X, background=_BG, threshold=0.0, n_seeds=3
        ).flag
        is True
    )


# prediction_fn_available and the four agnostic supports(): a fitted Pipeline.


def test_a_fitted_pipeline_is_supported_by_every_agnostic_adapter():
    X, y = _data()
    pipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert prediction_fn_available(pipe, where="t") is True
        assert KernelShapExplainer().supports(pipe, "blackbox") is True
        assert LimeExplainer().supports(pipe, "blackbox") is True
        assert DiceCounterfactualExplainer().supports(pipe, "blackbox") is True
        assert AnchorsExplainer().supports(pipe, "blackbox") is True
    # The adapters really can explain it: the yes is not a new wrong yes.
    e = LimeExplainer().explain_local(pipe, X[5], X, instance_id="i", **KW)
    assert all(np.isfinite(a.contribution) for a in e.attributions)


def test_an_unfitted_pipeline_is_still_refused_out_loud():
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    with pytest.warns(UserWarning, match="no fitted state"):
        assert prediction_fn_available(pipe, where="t") is False
    with pytest.warns(UserWarning, match="no fitted state"):
        assert LimeExplainer().supports(pipe, "blackbox") is False


# KernelShapExplainer: a yes it can keep.


def test_kernel_shap_explains_the_fitted_estimator_it_says_it_supports():
    X, y = _data()
    rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    assert KernelShapExplainer().supports(rf, "blackbox") is True
    e = KernelShapExplainer().explain_local(rf, X[0], X[:30], instance_id="i", **KW)
    assert e.units == "probability"
    # Efficiency, recomputed: base (mean probability over the background) plus
    # the attributions is the model's own probability at x.
    assert e.base_value == pytest.approx(rf.predict_proba(X[:30])[:, 1].mean(), abs=1e-9)
    total = e.base_value + sum(a.contribution for a in e.attributions)
    assert total == pytest.approx(rf.predict_proba(X[:1])[0, 1], abs=1e-6)
    rows = KernelShapExplainer().explain_global(rf, X[:2], X[:30], **KW)
    assert len(rows) == 2


def test_kernel_shap_regressor_and_callable_keep_their_spaces():
    X, y = _data()
    reg = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, X[:, 0] * 3.0)
    e = KernelShapExplainer().explain_local(reg, X[0], X[:20], instance_id="i", **KW)
    assert e.units == "raw"
    assert e.base_value + sum(a.contribution for a in e.attributions) == pytest.approx(
        reg.predict(X[:1])[0], abs=1e-6
    )
    lr = LogisticRegression().fit(X, y)
    c = KernelShapExplainer().explain_local(lr.predict_proba, X[0], X[:20], instance_id="i", **KW)
    assert c.units == "raw"  # a bare callable: the caller's label (default) stands


# TreeShapExplainer: labelled by the model's real output, background used.


@pytest.mark.parametrize(
    "factory,space",
    [
        (lambda: RandomForestClassifier(n_estimators=15, random_state=0), "probability"),
        (lambda: DecisionTreeClassifier(random_state=0, max_depth=4), "probability"),
        (lambda: GradientBoostingClassifier(n_estimators=20, random_state=0), "log-odds"),
        (lambda: HistGradientBoostingClassifier(max_iter=20), "log-odds"),
    ],
)
def test_tree_shap_labels_the_space_the_numbers_are_in(factory, space):
    X, y = _data()
    model = factory().fit(X, y)
    rows = TreeShapExplainer().explain_global(model, X[:5], **KW)
    p = model.predict_proba(X[:5])[:, 1]
    for row, prob in zip(rows, p):
        assert row.units == space and row.params["units_verified"] is True
        total = row.base_value + sum(a.contribution for a in row.attributions)
        recovered = total if space == "probability" else expit(total)
        assert recovered == pytest.approx(prob, abs=1e-6)
    local = TreeShapExplainer().explain_local(model, X[0], instance_id="i", **KW)
    assert local.units == space


def test_tree_shap_records_a_different_requested_unit_instead_of_honouring_it():
    X, y = _data()
    rf = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)
    with pytest.warns(UserWarning, match="requested"):
        rows = TreeShapExplainer().explain_global(rf, X[:2], units="log-odds", **KW)
    assert rows[0].units == "probability"
    assert rows[0].params["units_requested"] == "log-odds"


def test_tree_shap_regressor_is_raw():
    X, _ = _data()
    reg = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, 2.0 * X[:, 1])
    rows = TreeShapExplainer().explain_global(reg, X[:3], **KW)
    assert {r.units for r in rows} == {"raw"}


def test_tree_shap_uses_a_supplied_background():
    X, y = _data()
    rf = RandomForestClassifier(n_estimators=15, random_state=0).fit(X, y)
    shifted = X[:5] + 10.0
    with_bg = TreeShapExplainer().explain_global(rf, X[:2], shifted, **KW)
    # Recomputed: the interventional base value is the mean model output over
    # the background the caller supplied, not the training expectation.
    assert with_bg[0].base_value == pytest.approx(rf.predict_proba(shifted)[:, 1].mean(), abs=1e-9)
    assert with_bg[0].params["background_used"] is True
    assert with_bg[0].params["background_rows"] == 5
    total = with_bg[0].base_value + sum(a.contribution for a in with_bg[0].attributions)
    assert total == pytest.approx(rf.predict_proba(X[:1])[0, 1], abs=1e-6)
    # Control: no background, the path-dependent baseline and no claim of one.
    plain = TreeShapExplainer().explain_global(rf, X[:2], **KW)
    assert "background_used" not in plain[0].params
    assert plain[0].base_value != pytest.approx(with_bg[0].base_value, abs=1e-3)
    local = TreeShapExplainer().explain_local(rf, X[0], shifted, instance_id="i", **KW)
    assert local.base_value == pytest.approx(with_bg[0].base_value, abs=1e-9)


def test_tree_shap_supports_a_fitted_hist_gradient_boosting_model():
    X, y = _data()
    assert TreeShapExplainer().supports(HistGradientBoostingClassifier(), "tree") is False
    assert (
        TreeShapExplainer().supports(HistGradientBoostingClassifier(max_iter=10).fit(X, y), "tree")
        is True
    )
    # Controls: the label still has to say tree, and a linear model is still no.
    fitted = HistGradientBoostingClassifier(max_iter=10).fit(X, y)
    assert TreeShapExplainer().supports(fitted, "linear") is False
    assert TreeShapExplainer().supports(LogisticRegression().fit(X, y), "tree") is False


# LimeExplainer: unselected features and too few samples.


def test_lime_does_not_publish_unselected_features_as_zero():
    X, y = _data()
    lr = LogisticRegression().fit(X, y)
    with pytest.warns(UserWarning, match="NOT MEASURED"):
        e = LimeExplainer().explain_local(lr, X[5], X, instance_id="i", num_features=1, **KW)
    values = {a.feature: a.contribution for a in e.attributions}
    finite = [k for k, v in values.items() if np.isfinite(v)]
    assert len(finite) == 1
    assert sorted(e.params["unexplained_features"]) == sorted(set(values) - set(finite))
    assert not any(v == 0.0 for v in values.values())
    assert np.isfinite(e.stability)
    # Control: every feature selected, every one measured, nothing listed.
    full = LimeExplainer().explain_local(lr, X[5], X, instance_id="i", **KW)
    assert all(np.isfinite(a.contribution) for a in full.attributions)
    assert full.params["unexplained_features"] == []
    # The dominant coefficient is f2 (fitted on X2 + 0.8 X0), and LIME finds it.
    assert max(full.attributions, key=lambda a: abs(a.contribution)).feature in {"f0", "f2"}


@pytest.mark.parametrize("num_samples", [1, 2, 3, 6, 49, 0, True, 100.0])
def test_lime_refuses_a_neighbourhood_too_small_to_fit(num_samples):
    # 4 features fitted: 4 weights and an intercept, ten rows each, floor 50.
    # 3 and 6 are the sizes one more row than the parameters gives: 3 rows with
    # num_features=1 measured f1 = -0.002 at stability 0.001, a shrunk non-answer.
    X, y = _data()
    lr = LogisticRegression().fit(X, y)
    with pytest.raises(ConfigurationError, match="num_samples"):
        LimeExplainer().explain_local(lr, X[5], X, instance_id="i", num_samples=num_samples, **KW)


def test_lime_minimum_moves_with_the_features_fitted():
    X, y = _data()
    lr = LogisticRegression().fit(X, y)
    # k=1 -> floor 20; k=4 -> floor 50: the same num_samples is fine for one and not the other.
    with pytest.warns(UserWarning, match="NOT MEASURED"):
        e = LimeExplainer().explain_local(
            lr, X[5], X, instance_id="i", num_samples=20, num_features=1, **KW
        )
    assert e.params["min_num_samples"] == 20 and e.params["num_samples"] == 20
    with pytest.raises(ConfigurationError):
        LimeExplainer().explain_local(lr, X[5], X, instance_id="i", num_samples=20, **KW)
    at_floor = LimeExplainer().explain_local(lr, X[5], X, instance_id="i", num_samples=50, **KW)
    assert all(np.isfinite(a.contribution) for a in at_floor.attributions)
    with pytest.raises(ConfigurationError, match="num_features"):
        LimeExplainer().explain_local(lr, X[5], X, instance_id="i", num_features=0, **KW)


def test_lime_default_neighbourhood_is_never_refused():
    # 4 features: the default stays 1000. 120 features: 10 * 121 = 1210 > 1000, so
    # the default rises to the floor instead of refusing the caller's default.
    X, y = _data()
    lr = LogisticRegression().fit(X, y)
    e = LimeExplainer().explain_local(lr, X[5], X, instance_id="i", stability_reruns=2, **KW)
    assert e.params["num_samples"] == 1000
    rng = np.random.default_rng(1)
    W = rng.normal(size=(200, 120))
    wide = LogisticRegression().fit(W, (W[:, 0] > 0).astype(int))
    e = LimeExplainer().explain_local(wide, W[3], W, instance_id="i", stability_reruns=2, **KW)
    assert e.params["num_samples"] == 1210 == e.params["min_num_samples"]


def test_lime_global_carries_the_same_refusals_per_row():
    X, y = _data()
    lr = LogisticRegression().fit(X, y)
    with pytest.raises(ConfigurationError, match="num_samples"):
        LimeExplainer().explain_global(lr, X[5:7], X, num_samples=1, **KW)
    with pytest.warns(UserWarning, match="NOT MEASURED"):
        rows = LimeExplainer().explain_global(lr, X[5:7], X, num_features=1, **KW)
    for row in rows:
        assert sum(np.isfinite(a.contribution) for a in row.attributions) == 1
        assert len(row.params["unexplained_features"]) == 3


def test_lime_fidelity_is_none_not_nan_when_the_surrogate_score_is_undefined():
    X, y = _data()
    lr = LogisticRegression().fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, score, _, _ = LimeExplainer()._run_once(
            X, X[5], ["f0", "f1", "f2", "f3"], "classification", lr.predict_proba, 4, 1, None, 7, 1
        )
    assert score is None
    _, healthy, _, _ = LimeExplainer()._run_once(
        X, X[5], ["f0", "f1", "f2", "f3"], "classification", lr.predict_proba, 4, 500, None, 7, 1
    )
    assert healthy is not None and math.isfinite(healthy)


# Schemas.


def _cf(params):
    return CounterfactualExplanation(
        method="dice",
        instance_id="i",
        subject_id="s",
        model_hash="m",
        data_hash="d",
        base_value=0.0,
        prediction=0.0,
        attributions=[],
        units="raw",
        params=params,
        counterfactuals=[CounterfactualInstance([{"feature": "income", "from": 1}], "1", 0.2, 0.9)],
        scope="local",
    )


def test_counterfactual_row_refuses_a_params_key_it_would_overwrite():
    with pytest.raises(ValueError, match="'counterfactuals'"):
        _cf({"counterfactuals": ["caller payload"]}).to_db_row("o")
    row = _cf({"seed": 3}).to_db_row("o")
    assert row["params"]["seed"] == 3
    assert row["params"]["counterfactuals"][0]["predictedOutcome"] == "1"


def _decomposition(total, per_feature):
    return FairnessDecomposition(
        id="i",
        subject_id="s",
        metric="demographic_parity",
        protected_attribute="g",
        total_disparity=total,
        per_feature=per_feature,
        proxy_scores={},
        flagged_proxies=[],
        audit_artifact_id="a",
    )


@pytest.mark.parametrize("tolerance", [float("nan"), float("inf"), -1e-6, True, "1e-6", None])
def test_assert_identity_refuses_a_tolerance_that_is_not_a_bound(tolerance):
    broken = _decomposition(0.3, {"a": 5.0})
    with pytest.raises(ConfigurationError, match="tolerance"):
        broken.assert_identity(tolerance=tolerance)


def test_assert_identity_still_judges_with_a_usable_tolerance():
    broken = _decomposition(0.3, {"a": 5.0})
    with pytest.raises(ValueError, match="identity broken"):
        broken.assert_identity()
    with pytest.raises(ValueError, match="identity broken"):
        broken.assert_identity(tolerance=1.0)
    broken.assert_identity(tolerance=10.0)  # the caller's explicit, finite slack
    exact = _decomposition(0.5, {"a": 0.25, "b": 0.25})
    exact.assert_identity(tolerance=0.0)
    assert exact.to_db_row("o")["per_feature"] == {"a": 0.25, "b": 0.25}
