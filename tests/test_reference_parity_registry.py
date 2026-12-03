"""Check 1 of the beta gate: correct on normal data, against an outside reference.

WHAT THIS ANSWERS. Of the capabilities the registry marks as measuring
(``pipeline_stage == "evaluation"``, 110 on 2026-10-01), which ones compute a
number that an established, independently written library also computes, and do
the two agree on clean data? Each row below names the registry capability, the
vfairness call, the reference call and the tolerance.

WHY A SECOND FILE. ``test_cross_library_parity.py`` pins four metrics against
fairlearn and AIF360 with the min_group_size floor lowered. This file covers
every evaluation capability that HAS a reference, called with its shipped
defaults, so the parity a user gets is the parity tested.

WHAT IT CANNOT SAY. The other evaluation capabilities have no installed library
that computes the same number (LLM, agent, multi-agent, ranking and vision
measures, the bin-based calibration measures, CDD, recourse and the explanation
diagnostics). They are not in this
file, and ``test_every_evaluation_capability_is_accounted_for`` makes that list
explicit instead of letting it be silently shorter. Their correctness on normal
data is NOT established here. Check 2 (honest on broken data) is the one that
applies to them, and where the quantity has a closed form,
tests/test_hand_computed_oracles.py checks it against a case worked out by hand.

EVERY ROW MUST BE ABLE TO DISAGREE. Agreement within a tolerance proves nothing if
the tolerance would also accept a wrong answer, so each row also asserts that
the vfairness value moved by three tolerances (at least 0.003) is REFUSED by the
same comparison. A row that cannot fail is a row that is not checking anything.

Monte Carlo rows (permutation p-value, bootstrap interval, permutation
importance) compare two random procedures, so their tolerance is 0.02 at 20,000
resamples (300 repeats for permutation importance), about four standard errors
of the Monte Carlo noise.

ADAPTER ROWS (added 2026-11-29, P4 outside references). The SHAP, LIME, Integrated
Gradients, DiCE and Anchors explainers WRAP the library they are compared with, so
their rows check the adapter, not the algorithm: the class and base value it picks,
the row and feature mapping, the seed and settings it passes, and, for TreeSHAP,
LinearSHAP and IG, the prediction it reports against the model's own output. The
algorithm itself is backed independently by tests/test_hand_computed_oracles.py
(exact Shapley values by enumeration, the linear closed forms). A row whose library
is not installed is skipped here and written as could-not-check by
scripts/emit_gate_checks.py, never as a pass.
"""

from __future__ import annotations

import numpy as np
import pytest

fl = pytest.importorskip("fairlearn.metrics")
sm = pytest.importorskip("statsmodels.api")
from scipy import stats  # noqa: E402
from sklearn.calibration import calibration_curve as sk_calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    roc_auc_score,
)
from statsmodels.stats.multitest import multipletests  # noqa: E402
from statsmodels.stats.proportion import proportion_effectsize  # noqa: E402

import vfairness.evaluation.vfairness_metrics as M  # noqa: E402
import vfairness.evaluation.vfairness_metrics.classification as C  # noqa: E402
import vfairness.evaluation.vfairness_metrics.regression as R  # noqa: E402
import vfairness.post_processing.calibration as P  # noqa: E402
from vfairness._registry import CAPABILITY_REGISTRY  # noqa: E402
from vfairness.evaluation.vfairness_metrics import FairnessAnalyzer  # noqa: E402


def _fixture(seed, groups, sizes):
    """Clean data with a real, unequal disparity between every pair of groups."""
    rng = np.random.default_rng(seed)
    s = np.concatenate([[g] * n for g, n in zip(groups, sizes)])
    idx = np.array([groups.index(g) for g in s])
    y = (rng.random(len(s)) < 0.25 + 0.15 * idx).astype(int)
    prob = np.clip(0.5 * y + 0.1 * idx + rng.normal(0.2, 0.2, len(s)), 0.01, 0.99)
    yr = rng.normal(10, 3, len(s)) + idx
    return {
        "s": s,
        "y": y,
        "p": (prob > 0.5).astype(int),
        "prob": prob,
        "yr": yr,
        "yr_hat": yr + rng.normal(0, 1 + 0.5 * idx, len(s)),
    }


# Two groups, and three groups of unequal size: max-minus-min spreads and
# pairwise definitions coincide for two groups and part ways for three.
FIXTURES = {
    "two_groups_600_400": _fixture(1, ["A", "B"], [600, 400]),
    "three_groups_700_250_120": _fixture(2, ["A", "B", "C"], [700, 250, 120]),
}


def _mf(fn, y, p, s):
    return fl.MetricFrame(metrics=fn, y_true=y, y_pred=p, sensitive_features=s)


def _npv(y, p):
    tn = ((y == 0) & (p == 0)).sum()
    fn_ = ((y == 1) & (p == 0)).sum()
    return tn / (tn + fn_)


def _rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def _logit(p):
    return np.log(p / (1 - p))


def _first_pair(d):
    return next(iter(M.compute_effect_sizes(d["y"], d["p"], d["s"]).values()))


def _effect_reference(d):
    g = list(dict.fromkeys(d["s"]))[:2]
    r = [d["p"][d["s"] == x].mean() for x in g]
    n = [(d["s"] == x).sum() for x in g]
    e = [d["p"][d["s"] == x].sum() for x in g]
    odds = (e[0] / (n[0] - e[0])) / (e[1] / (n[1] - e[1]))
    return [proportion_effectsize(r[0], r[1]), r[0] / r[1], odds]


_PV = np.array([0.001, 0.008, 0.012, 0.03, 0.04, 0.2, 0.5, 0.049])


def _fl(name):
    return lambda d: getattr(fl, name)(d["y"], d["p"], sensitive_features=d["s"])


def _lib(name):
    """The optional library a row needs. Missing: the row is SKIPPED in pytest and
    could-not-check in scripts/emit_gate_checks.py, never a pass."""
    return pytest.importorskip(name)


def _parity(d):
    """A second, balanced attribute (row parity), for the intersectional rows."""
    return np.where(np.arange(len(d["s"])) % 2 == 0, "x", "z")


def _net_benefit(y, prob, threshold=0.5):
    # Vickers and Elkin (2006): TP/n - FP/n * p_t / (1 - p_t), counts from sklearn.
    tn, fp, fn_, tp = confusion_matrix(y, prob >= threshold, labels=[0, 1]).ravel()
    return tp / len(y) - fp / len(y) * threshold / (1 - threshold)


def _ols_group_gap(d):
    # The joint fit pricing_disparity documents: price on a full set of group
    # indicators plus the control, no intercept; the max pairwise coefficient gap.
    groups = sorted(set(d["s"]))
    D = np.column_stack([(d["s"] == g).astype(float) for g in groups])
    coef = sm.OLS(d["yr"], np.column_stack([D, d["prob"]])).fit().params[: len(groups)]
    return coef.max() - coef.min()


def _logit_ame_gap(d):
    # The MLE of the same joint logistic model, then each group's average marginal
    # effect by counterfactual prediction (everyone placed in that group).
    groups = sorted(set(d["s"]))
    D = np.column_stack([(d["s"] == g).astype(float) for g in groups])
    fit = sm.Logit(d["p"], np.column_stack([D, d["yr"]])).fit(disp=0, method="newton", tol=1e-12)
    ames = []
    for j in range(len(groups)):
        Dg = np.zeros_like(D)
        Dg[:, j] = 1.0
        ames.append(fit.predict(np.column_stack([Dg, d["yr"]])).mean())
    return max(ames) - min(ames)


def _nw_ici(y, prob, h):
    # Nadaraya-Watson (local constant, Gaussian kernel) at every prediction, exactly,
    # from statsmodels; vfairness evaluates it on a 101-point grid and interpolates.
    from statsmodels.nonparametric.kernel_regression import KernelReg

    g, _ = KernelReg(y.astype(float), prob, var_type="c", reg_type="lc", bw=[h]).fit(prob)
    return float(np.mean(np.abs(prob - g)))


def _ici_reference(d):
    h = P.integrated_calibration_index(d["y"], d["prob"]).bandwidth
    by_group = {
        g: _nw_ici(d["y"][d["s"] == g], d["prob"][d["s"] == g], h) for g in sorted(set(d["s"]))
    }
    vals = list(by_group.values())
    return [_nw_ici(d["y"], d["prob"], h), *vals, max(vals) - min(vals)]


def _ici_ours(d):
    r = P.integrated_calibration_index(d["y"], d["prob"], d["s"])
    return [r.overall_ici, *[r.group_ici[g] for g in sorted(r.group_ici)], r.ici_disparity]


_SCAN_METRICS = (
    "demographic_parity_difference",
    "equal_opportunity_difference",
    "equalized_odds_difference",
    "predictive_parity_difference",
)


def _scan_frame(d):
    import pandas as pd

    return pd.DataFrame({"grp": d["s"], "parity": _parity(d)})


def _scan_ours(d):
    found = M.scan_fairness_violations(
        _scan_frame(d),
        d["p"],
        d["y"],
        protected_columns=["grp", "parity"],
        auto_detect=False,
        metrics=list(_SCAN_METRICS),
        threshold=0.0,
    )
    got = {(v.attribute, v.metric): v.value for v in found}
    return [got.get((c, m), np.nan) for c in ("grp", "parity") for m in _SCAN_METRICS]


def _scan_reference(d):
    out = []
    for col in (d["s"], _parity(d)):
        for m in _SCAN_METRICS:
            if m == "predictive_parity_difference":
                out.append(_mf(precision_score, d["y"], d["p"], col).difference())
            else:
                out.append(getattr(fl, m)(d["y"], d["p"], sensitive_features=col))
    return out


def _error_rate(y, p):
    return float(np.mean(y != p))


_AUDIT_METRICS = (
    ("positive_rate", fl.selection_rate),
    ("tpr", fl.true_positive_rate),
    ("fpr", fl.false_positive_rate),
    ("error_rate", _error_rate),
)


def _audit_ours(d):
    attrs = {"grp": d["s"], "parity": _parity(d)}
    return [
        abs(M.subgroup_robustness_audit(d["p"], attrs, y_true=d["y"], metric=m).worst_disparity)
        for m, _ in _AUDIT_METRICS
    ]


def _audit_reference(d):
    sf = _scan_frame(d)
    return [
        fl.MetricFrame(metrics=f, y_true=d["y"], y_pred=d["p"], sensitive_features=sf).difference(
            method="to_overall"
        )
        for _, f in _AUDIT_METRICS
    ]


_CFT_METRICS = ("demographic_parity", "equal_opportunity", "predictive_parity")


def _cft_ours(d):
    r = M.comprehensive_fairness_test(d["y"], d["p"], d["s"], n_permutations=20000, random_state=0)
    return [r["metric_tests"][m]["p_value"] for m in _CFT_METRICS]


def _cft_reference(d):
    # The same null: the group labels shuffled among the rows each rate reads
    # (every row for the selection rate, the positives for the TPR, the
    # selected rows for the precision), so each group keeps its own count of
    # those rows (P4 CB-03, 2026-11-29). scipy's Monte Carlo p-value
    # convention (count + 1) / (n + 1).
    y, p = d["y"], d["p"]
    codes = np.unique(d["s"], return_inverse=True)[1]
    levels = np.unique(codes)

    def spread(values):
        return lambda sc: (
            max(values[sc == g].mean() for g in levels)
            - min(values[sc == g].mean() for g in levels)
        )

    rows_and_values = (
        (np.ones(len(y), dtype=bool), p),
        (y == 1, p),
        (p == 1, y),
    )
    return [
        stats.permutation_test(
            (codes[rows],),
            spread(values[rows]),
            permutation_type="pairings",
            n_resamples=20000,
            alternative="greater",
            random_state=0,
        ).pvalue
        for rows, values in rows_and_values
    ]


_ID = {"instance_id": "i", "subject_id": "s", "model_hash": "m", "data_hash": "d"}
_XAI: dict = {}


def _xai(d):
    """Features, models and the explained instance, built once per fixture.

    The instance is the LAST row, which sits in the smallest group, and the
    background is every 25th row, so every group is in it and the group feature of
    the instance differs from most of the background (its attribution is not zero
    by construction).
    """
    key = id(d)
    if key not in _XAI:
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.linear_model import LinearRegression, LogisticRegression

        idx = np.unique(d["s"], return_inverse=True)[1].astype(float)
        X = np.column_stack([d["prob"], (d["yr"] - 10) / 3, idx])
        X2 = X[:, :2]
        Xr = np.column_stack([d["prob"], d["yr_hat"], np.arange(len(idx)) % 3])
        _XAI[key] = {
            "X": X,
            "x": X[-1],
            "bg": X[::25],
            "gbc": GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=0).fit(
                X, d["y"]
            ),
            "lr": LogisticRegression().fit(X, d["y"]),
            "X2": X2,
            "lr2": LogisticRegression().fit(X2, d["y"]),
            "Xr": Xr,
            "ols": LinearRegression().fit(Xr, d["yr"]),
        }
    return _XAI[key]


def _shap_values_1(values, expected):
    """Positive-class SHAP values and base value, for shap's list or 3-D return."""
    v = np.asarray(values)
    ev = np.asarray(expected).reshape(-1)
    if v.ndim == 3:
        return v[0, :, -1], float(ev[-1])
    if isinstance(values, list):
        return np.asarray(values[-1]).reshape(-1), float(ev[-1])
    return v.reshape(-1), float(ev[0])


def _explained(e):
    return [a.contribution for a in e.attributions] + [e.base_value, e.prediction]


def _tree_ours(d):
    from vfairness.xai.explainers.shap_adapter import TreeShapExplainer

    _lib("shap")
    m = _xai(d)
    return _explained(TreeShapExplainer().explain_local(m["gbc"], m["x"], **_ID))


def _tree_reference(d):
    shap = _lib("shap")
    m = _xai(d)
    te = shap.TreeExplainer(m["gbc"])
    v, base = _shap_values_1(te.shap_values(m["x"].reshape(1, -1)), te.expected_value)
    # The prediction is the MODEL's own margin, not base + sum(values).
    return [*v, base, float(m["gbc"].decision_function(m["x"].reshape(1, -1))[0])]


def _linear_ours(d):
    from vfairness.xai.explainers.shap_adapter import LinearShapExplainer

    _lib("shap")
    m = _xai(d)
    return _explained(
        LinearShapExplainer().explain_local(m["lr"], m["x"], background=m["bg"], **_ID)
    )


def _linear_reference(d):
    shap = _lib("shap")
    m = _xai(d)
    le = shap.LinearExplainer(m["lr"], m["bg"])
    v, base = _shap_values_1(le.shap_values(m["x"].reshape(1, -1)), le.expected_value)
    return [*v, base, float(m["lr"].decision_function(m["x"].reshape(1, -1))[0])]


def _kernel_ours(d):
    from vfairness.xai.explainers.shap_adapter import KernelShapExplainer

    _lib("shap")
    m = _xai(d)
    e = KernelShapExplainer().explain_local(m["gbc"], m["x"], background=m["bg"], **_ID)
    return [a.contribution for a in e.attributions] + [e.base_value]


def _kernel_reference(d):
    shap = _lib("shap")
    m = _xai(d)
    # Three features, so nsamples='auto' enumerates every coalition: deterministic.
    ke = shap.KernelExplainer(m["gbc"].predict_proba, m["bg"])
    v, base = _shap_values_1(
        ke.shap_values(m["x"].reshape(1, -1), nsamples="auto", silent=True), ke.expected_value
    )
    return [*v, base]


def _lime_ours(d):
    from vfairness.xai.explainers.lime_adapter import LimeExplainer

    _lib("lime")
    m = _xai(d)
    e = LimeExplainer().explain_local(
        m["lr"], m["x"], background=m["X"][::5], num_samples=1000, **_ID
    )
    return _explained(e) + [e.fidelity]


def _lime_reference(d):
    lime_tabular = _lib("lime.lime_tabular")
    m = _xai(d)
    x = m["x"]
    # lime's neighbourhood is random: the adapter's default seed (7) is passed to
    # lime's own random_state. The explained label is the positive class, column 1,
    # which the adapter declares (G2 audit, 2026-12-01); it used to be this row's
    # argmax, which mixed classes across rows.
    ex = lime_tabular.LimeTabularExplainer(
        m["X"][::5],
        feature_names=["f0", "f1", "f2"],
        mode="classification",
        discretize_continuous=True,
        random_state=7,
    )
    label = 1
    exp = ex.explain_instance(
        x, m["lr"].predict_proba, labels=(label,), num_features=3, num_samples=1000
    )
    w = np.full(3, np.nan)
    for i, v in exp.as_map()[label]:
        w[i] = v
    return [*w, exp.intercept[label], exp.local_pred[0], exp.score]


def _ig_net():
    torch = _lib("torch")
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))


def _ig_ours(d):
    from vfairness.xai.explainers.ig_adapter import IntegratedGradientsExplainer

    _lib("captum")
    m = _xai(d)
    return _explained(
        IntegratedGradientsExplainer().explain_local(_ig_net(), m["x"], background=m["bg"], **_ID)
    )


def _ig_reference(d):
    torch = _lib("torch")
    attr = _lib("captum.attr")
    m = _xai(d)
    net = _ig_net()
    x = torch.tensor(m["x"].reshape(1, -1), dtype=torch.float32)
    base = torch.tensor(m["bg"].mean(axis=0, keepdims=True), dtype=torch.float32)
    v = attr.IntegratedGradients(net).attribute(x, baselines=base, n_steps=50)
    with torch.no_grad():
        return [*v.detach().numpy().reshape(-1), float(net(base)), float(net(x))]


def _dice_frame(d):
    import pandas as pd

    X2 = _xai(d)["X2"]
    return pd.DataFrame({"a": X2[:, 0], "b": X2[:, 1], "y": d["y"]})


def _dice_ours(d):
    from vfairness.xai.explainers.dice_adapter import DiceCounterfactualExplainer

    _lib("dice_ml")
    m = _xai(d)
    x = m["X2"][-1]
    e = DiceCounterfactualExplainer().explain_local(
        m["lr2"], x, dataframe=_dice_frame(d), outcome_name="y", **_ID
    )
    rows = []
    for cf in e.counterfactuals:
        row = dict(zip(("a", "b"), x))
        row.update({f["feature"]: f["to"] for f in cf.flipped_features})
        rows += [row["a"], row["b"]]
    return rows


def _dice_reference(d):
    dice_ml = _lib("dice_ml")
    import pandas as pd

    m = _xai(d)
    x = m["X2"][-1]
    data = dice_ml.Data(dataframe=_dice_frame(d), continuous_features=["a", "b"], outcome_name="y")
    engine = dice_ml.Dice(data, dice_ml.Model(model=m["lr2"], backend="sklearn"), method="random")
    out = engine.generate_counterfactuals(
        pd.DataFrame([{"a": x[0], "b": x[1]}]),
        total_CFs=4,
        desired_class="opposite",
        random_seed=7,
    )
    return out.cf_examples_list[0].final_cfs_df[["a", "b"]].to_numpy(dtype=float).reshape(-1)


def _rule_numbers(rule):
    import re

    return [float(t) for r in rule for t in re.findall(r"-?\d+\.?\d*", r)]


def _anchors_ours(d):
    from vfairness.xai.explainers.anchors_adapter import AnchorsExplainer

    _lib("anchor.anchor_tabular")
    m = _xai(d)
    # anchor-exp draws from numpy's GLOBAL generator and takes no seed, so both
    # sides seed it identically before the search.
    np.random.seed(0)
    e = AnchorsExplainer().explain_local(
        m["lr2"], m["X2"][-1], background=m["X2"][:300], feature_names=["a", "b"], **_ID
    )
    return [e.params["precision"], e.params["coverage"], *_rule_numbers(e.params["rule"])]


def _anchors_reference(d):
    anchor_tabular = _lib("anchor.anchor_tabular")
    m = _xai(d)
    np.random.seed(0)
    ex = anchor_tabular.AnchorTabularExplainer(
        class_names=["0", "1"],
        feature_names=["a", "b"],
        train_data=m["X2"][:300],
        categorical_names={},
    )
    exp = ex.explain_instance(m["X2"][-1], m["lr2"].predict, threshold=0.95)
    return [exp.precision(), exp.coverage(), *_rule_numbers(exp.names())]


def _perm_importance_ours(d):
    from vfairness.evaluation.vfairness_metrics.attribution import FeatureAttributionExplainer

    m = _xai(d)
    r = FeatureAttributionExplainer(m["ols"].predict).global_importance(
        m["Xr"], d["yr"], n_repeats=300
    )
    # sklearn's importances_mean is the SIGNED mean drop; ``importance`` is its
    # magnitude and ``signed_value`` the drop itself.
    return [c.signed_value for c in r.contributions]


def _perm_importance_reference(d):
    from sklearn.inspection import permutation_importance

    m = _xai(d)
    return permutation_importance(
        m["ols"], m["Xr"], d["yr"], scoring="r2", n_repeats=300, random_state=0
    ).importances_mean


# (registry capability name, vfairness value, reference value, reference, tolerance)
ROWS = [
    (
        "demographic_parity_difference",
        lambda d: C.demographic_parity_difference(d["y"], d["p"], d["s"]),
        _fl("demographic_parity_difference"),
        "fairlearn",
        1e-9,
    ),
    (
        "demographic_parity_ratio",
        lambda d: C.demographic_parity_ratio(d["y"], d["p"], d["s"]),
        _fl("demographic_parity_ratio"),
        "fairlearn",
        1e-9,
    ),
    (
        "disparate_impact_ratio",
        lambda d: C.disparate_impact_ratio(d["y"], d["p"], d["s"]),
        _fl("demographic_parity_ratio"),
        "fairlearn min/max selection rate",
        1e-9,
    ),
    (
        "equal_opportunity_difference",
        lambda d: C.equal_opportunity_difference(d["y"], d["p"], d["s"]),
        _fl("equal_opportunity_difference"),
        "fairlearn",
        1e-9,
    ),
    (
        "equalized_odds_difference",
        lambda d: C.equalized_odds_difference(d["y"], d["p"], d["s"]),
        _fl("equalized_odds_difference"),
        "fairlearn",
        1e-9,
    ),
    (
        "fpr_parity_difference",
        lambda d: C.fpr_parity_difference(d["y"], d["p"], d["s"]),
        _fl("false_positive_rate_difference"),
        "fairlearn",
        1e-9,
    ),
    (
        "fnr_parity_difference",
        lambda d: C.fnr_parity_difference(d["y"], d["p"], d["s"]),
        _fl("false_negative_rate_difference"),
        "fairlearn",
        1e-9,
    ),
    (
        "accuracy_parity_difference",
        lambda d: C.accuracy_parity_difference(d["y"], d["p"], d["s"]),
        lambda d: _mf(accuracy_score, d["y"], d["p"], d["s"]).difference(),
        "fairlearn MetricFrame + sklearn",
        1e-9,
    ),
    (
        "predictive_parity_difference",
        lambda d: C.predictive_parity_difference(d["y"], d["p"], d["s"]),
        lambda d: _mf(precision_score, d["y"], d["p"], d["s"]).difference(),
        "fairlearn MetricFrame + sklearn",
        1e-9,
    ),
    (
        "negative_predictive_value_difference",
        lambda d: C.negative_predictive_value_difference(d["y"], d["p"], d["s"]),
        lambda d: _mf(_npv, d["y"], d["p"], d["s"]).difference(),
        "fairlearn MetricFrame, NPV from counts",
        1e-9,
    ),
    (
        "worst_group_accuracy",
        lambda d: C.worst_group_accuracy(d["y"], d["p"], d["s"]),
        lambda d: _mf(accuracy_score, d["y"], d["p"], d["s"]).group_min(),
        "fairlearn MetricFrame group_min",
        1e-9,
    ),
    (
        "auroc_parity",
        lambda d: C.auroc_parity(d["y"], d["prob"], d["s"]),
        lambda d: _mf(roc_auc_score, d["y"], d["prob"], d["s"]).difference(),
        "fairlearn MetricFrame + sklearn",
        1e-9,
    ),
    (
        "mae_parity_difference",
        lambda d: R.mae_parity_difference(d["yr"], d["yr_hat"], d["s"]),
        lambda d: _mf(mean_absolute_error, d["yr"], d["yr_hat"], d["s"]).difference(),
        "fairlearn MetricFrame + sklearn",
        1e-9,
    ),
    (
        "rmse_parity_difference",
        lambda d: R.rmse_parity_difference(d["yr"], d["yr_hat"], d["s"]),
        lambda d: _mf(_rmse, d["yr"], d["yr_hat"], d["s"]).difference(),
        "fairlearn MetricFrame + sklearn",
        1e-9,
    ),
    (
        "r2_parity_difference",
        lambda d: R.r2_parity_difference(d["yr"], d["yr_hat"], d["s"]),
        lambda d: _mf(r2_score, d["yr"], d["yr_hat"], d["s"]).difference(),
        "fairlearn MetricFrame + sklearn",
        1e-9,
    ),
    (
        "mean_prediction_difference",
        lambda d: R.mean_prediction_difference(d["yr"], d["yr_hat"], d["s"]),
        lambda d: _mf(fl.mean_prediction, d["yr"], d["yr_hat"], d["s"]).difference(),
        "fairlearn mean_prediction",
        1e-9,
    ),
    (
        "demographic_parity_difference_with_ci",
        lambda d: (
            M.demographic_parity_difference_with_ci(
                d["y"], d["p"], d["s"], n_bootstrap=200
            ).point_estimate
        ),
        _fl("demographic_parity_difference"),
        "fairlearn, point estimate",
        1e-9,
    ),
    (
        "disparate_impact_ratio_with_ci",
        lambda d: (
            M.disparate_impact_ratio_with_ci(d["y"], d["p"], d["s"], n_bootstrap=200).point_estimate
        ),
        _fl("demographic_parity_ratio"),
        "fairlearn, point estimate",
        1e-9,
    ),
    (
        "equal_opportunity_difference_with_ci",
        lambda d: (
            M.equal_opportunity_difference_with_ci(
                d["y"], d["p"], d["s"], n_bootstrap=200
            ).point_estimate
        ),
        _fl("equal_opportunity_difference"),
        "fairlearn, point estimate",
        1e-9,
    ),
    (
        "equalized_odds_difference_with_ci",
        lambda d: (
            M.equalized_odds_difference_with_ci(
                d["y"], d["p"], d["s"], n_bootstrap=200
            ).point_estimate
        ),
        _fl("equalized_odds_difference"),
        "fairlearn, point estimate",
        1e-9,
    ),
    (
        "fpr_parity_difference_with_ci",
        lambda d: (
            M.fpr_parity_difference_with_ci(d["y"], d["p"], d["s"], n_bootstrap=200).point_estimate
        ),
        _fl("false_positive_rate_difference"),
        "fairlearn, point estimate",
        1e-9,
    ),
    (
        "predictive_parity_difference_with_ci",
        lambda d: (
            M.predictive_parity_difference_with_ci(
                d["y"], d["p"], d["s"], n_bootstrap=200
            ).point_estimate
        ),
        lambda d: _mf(precision_score, d["y"], d["p"], d["s"]).difference(),
        "fairlearn MetricFrame, point estimate",
        1e-9,
    ),
    (
        "negative_predictive_value_difference_with_ci",
        lambda d: (
            M.negative_predictive_value_difference_with_ci(
                d["y"], d["p"], d["s"], n_bootstrap=200
            ).point_estimate
        ),
        lambda d: _mf(_npv, d["y"], d["p"], d["s"]).difference(),
        "fairlearn MetricFrame, point estimate",
        1e-9,
    ),
    # A class: its three headline methods, each against fairlearn.
    (
        "FairnessAnalyzer",
        lambda d: [
            getattr(v, "value", v)
            for v in (
                FairnessAnalyzer(d["y"], d["p"], d["s"]).demographic_parity_difference(),
                FairnessAnalyzer(d["y"], d["p"], d["s"]).equal_opportunity_difference(),
                FairnessAnalyzer(d["y"], d["p"], d["s"]).equalized_odds_difference(),
            )
        ],
        lambda d: [
            _fl(n)(d)
            for n in (
                "demographic_parity_difference",
                "equal_opportunity_difference",
                "equalized_odds_difference",
            )
        ],
        "fairlearn, three methods",
        1e-9,
    ),
    (
        "brier_score",
        lambda d: P.brier_score(d["y"], d["prob"]).overall_value,
        lambda d: brier_score_loss(d["y"], d["prob"]),
        "sklearn brier_score_loss",
        1e-12,
    ),
    (
        "calibration_curve",
        lambda d: (lambda c: np.concatenate([c.prob_true, c.prob_pred]))(
            P.calibration_curve(d["y"], d["prob"])
        ),
        lambda d: np.concatenate(sk_calibration_curve(d["y"], d["prob"], n_bins=10)),
        "sklearn calibration_curve",
        1e-12,
    ),
    (
        "calibration_slope",
        lambda d: P.calibration_slope(d["y"], d["prob"]).overall_value,
        lambda d: sm.Logit(d["y"], sm.add_constant(_logit(d["prob"]))).fit(disp=0).params[1],
        "statsmodels logistic recalibration slope",
        1e-5,
    ),
    (
        "calibration_in_the_large",
        lambda d: P.calibration_in_the_large(d["y"], d["prob"]).metadata["signed"],
        lambda d: (
            sm.GLM(
                d["y"],
                np.ones(len(d["y"])),
                family=sm.families.Binomial(),
                offset=_logit(d["prob"]),
            )
            .fit()
            .params[0]
        ),
        "statsmodels intercept with logit offset",
        1e-5,
    ),
    (
        "bayesian_proportion_ci",
        lambda d: (lambda r: [r.point_estimate, r.lower_bound, r.upper_bound])(
            M.bayesian_proportion_ci(int(d["p"].sum()), len(d["p"]))
        ),
        lambda d: (
            lambda a, b: [a / (a + b), stats.beta.ppf(0.025, a, b), stats.beta.ppf(0.975, a, b)]
        )(d["p"].sum() + 1, len(d["p"]) - d["p"].sum() + 1),
        "scipy beta posterior, uniform prior",
        1e-9,
    ),
    (
        "bonferroni_correction",
        lambda d: (lambda r: np.r_[r.adjusted_p_values, r.rejection_mask])(
            M.bonferroni_correction(_PV)
        ),
        lambda d: (lambda r: np.r_[r[1], r[0]])(multipletests(_PV, 0.05, "bonferroni")),
        "statsmodels multipletests",
        1e-12,
    ),
    (
        "benjamini_hochberg_correction",
        lambda d: (lambda r: np.r_[r.adjusted_p_values, r.rejection_mask])(
            M.benjamini_hochberg_correction(_PV)
        ),
        lambda d: (lambda r: np.r_[r[1], r[0]])(multipletests(_PV, 0.05, "fdr_bh")),
        "statsmodels multipletests",
        1e-12,
    ),
    (
        "compute_effect_sizes",
        lambda d: (lambda e: [e["cohens_h_positive_rate"], e["risk_ratio"][0], e["odds_ratio"][0]])(
            _first_pair(d)
        ),
        _effect_reference,
        "statsmodels Cohen's h, risk and odds ratio from counts",
        1e-9,
    ),
    (
        "permutation_test",
        lambda d: (
            M.permutation_test(
                d["p"][np.isin(d["s"], ["A", "B"])],
                d["s"][np.isin(d["s"], ["A", "B"])],
                lambda yp, sa: abs(yp[sa == "A"].mean() - yp[sa == "B"].mean()),
                n_permutations=20000,
                random_state=0,
            ).p_value
        ),
        lambda d: (
            stats.permutation_test(
                (d["p"][d["s"] == "A"], d["p"][d["s"] == "B"]),
                lambda a, b: abs(a.mean() - b.mean()),
                n_resamples=20000,
                alternative="greater",
                random_state=0,
            ).pvalue
        ),
        "scipy permutation_test, Monte Carlo",
        0.02,
    ),
    (
        "bootstrap_ci",
        lambda d: (lambda r: [r.lower_bound, r.upper_bound])(
            M.bootstrap_ci(d["yr"], np.mean, n_bootstrap=20000, random_state=0)
        ),
        lambda d: (lambda r: [r.confidence_interval.low, r.confidence_interval.high])(
            stats.bootstrap(
                (d["yr"],), np.mean, n_resamples=20000, method="percentile", random_state=0
            )
        ),
        "scipy bootstrap percentile, Monte Carlo",
        0.02,
    ),
    # P4 outside references (2026-11-29). Each row states its convention.
    (
        "net_benefit_parity",
        lambda d: C.net_benefit_parity(d["y"], d["prob"], d["s"]),
        lambda d: fl.MetricFrame(
            metrics=_net_benefit, y_true=d["y"], y_pred=d["prob"], sensitive_features=d["s"]
        ).difference(),
        "fairlearn MetricFrame, net benefit at p_t=0.5 from sklearn confusion_matrix",
        1e-9,
    ),
    (
        "residual_bias",
        lambda d: (lambda r: [r[g] for g in sorted(r)])(
            R.residual_bias(d["yr"], d["yr_hat"], d["s"])
        ),
        lambda d: list(
            fl.MetricFrame(
                metrics=lambda a, b: float(np.mean(a - b)),
                y_true=d["yr"],
                y_pred=d["yr_hat"],
                sensitive_features=d["s"],
            ).by_group.sort_index()
        ),
        "fairlearn MetricFrame by_group, mean of y_true - y_pred",
        1e-9,
    ),
    (
        "pricing_disparity",
        lambda d: R.pricing_disparity(d["yr"], d["s"], d["prob"]),
        _ols_group_gap,
        "statsmodels OLS on group indicators plus the control, max coefficient gap",
        1e-9,
    ),
    (
        "pricing_disparity_with_ci",
        lambda d: (
            R.pricing_disparity_with_ci(
                d["yr"], d["s"], d["prob"], n_bootstrap=50, random_state=0
            ).point_estimate
        ),
        _ols_group_gap,
        "statsmodels OLS, point estimate",
        1e-9,
    ),
    (
        "conditional_adverse_impact",
        lambda d: C.conditional_adverse_impact(d["p"], d["s"], d["yr"]),
        _logit_ame_gap,
        "statsmodels Logit MLE on group indicators plus the covariate, AME gap",
        1e-6,
    ),
    (
        "identify_privileged_groups",
        lambda d: (lambda r: [r["max_disparity"], r["max_ground_truth_disparity"]])(
            M.identify_privileged_groups(d["y"], d["p"], d["s"])
        ),
        lambda d: [
            _mf(fl.selection_rate, d["y"], d["p"], d["s"]).difference(),
            _mf(fl.selection_rate, d["y"], d["y"], d["s"]).difference(),
        ],
        "fairlearn selection_rate spread, on predictions and on labels",
        1e-9,
    ),
    (
        "intersectional_disparity_analysis",
        lambda d: (
            lambda r: [
                r["intersectional_analysis"]["max_disparity"],
                r["single_attribute_analyses"]["g"]["max_disparity"],
                r["single_attribute_analyses"]["h"]["max_disparity"],
            ]
        )(
            M.intersectional_disparity_analysis(
                d["y"],
                d["p"],
                np.char.add(np.char.add(d["s"].astype(str), "|"), _parity(d)),
                single_attributes={"g": d["s"], "h": _parity(d)},
            )
        ),
        lambda d: [
            fl.demographic_parity_difference(d["y"], d["p"], sensitive_features=_scan_frame(d)),
            fl.demographic_parity_difference(d["y"], d["p"], sensitive_features=d["s"]),
            fl.demographic_parity_difference(d["y"], d["p"], sensitive_features=_parity(d)),
        ],
        "fairlearn, two sensitive features crossed, and each alone",
        1e-9,
    ),
    (
        "classification_fairness_report",
        lambda d: (
            lambda r: [
                r["metrics"][k]
                for k in (
                    "demographic_parity_difference",
                    "demographic_parity_ratio",
                    "equalized_odds_difference",
                    "equal_opportunity_difference",
                    "predictive_parity_difference",
                )
            ]
        )(M.classification_fairness_report(d["y"], d["p"], d["s"])),
        lambda d: [
            _fl("demographic_parity_difference")(d),
            _fl("demographic_parity_ratio")(d),
            _fl("equalized_odds_difference")(d),
            _fl("equal_opportunity_difference")(d),
            _mf(precision_score, d["y"], d["p"], d["s"]).difference(),
        ],
        "fairlearn, the five headline metrics",
        1e-9,
    ),
    (
        "scan_fairness_violations",
        _scan_ours,
        _scan_reference,
        "fairlearn, four metrics on each of two columns, threshold 0 so all are listed",
        1e-9,
    ),
    (
        "discover_intersectional_groups",
        lambda d: [
            r["disparity"]
            for r in M.discover_intersectional_groups(
                _scan_frame(d), ["grp", "parity"], d["p"], min_disparity=0.0
            )
        ],
        lambda d: [
            fl.demographic_parity_difference(d["y"], d["p"], sensitive_features=_scan_frame(d))
        ],
        "fairlearn selection_rate spread over the crossed cells",
        1e-9,
    ),
    (
        "subgroup_robustness_audit",
        _audit_ours,
        _audit_reference,
        "fairlearn MetricFrame difference(method='to_overall'), crossed cells, four rates",
        1e-9,
    ),
    (
        "comprehensive_fairness_test",
        _cft_ours,
        _cft_reference,
        "scipy permutation_test (group labels shuffled among the rows each rate reads), Monte Carlo p-values",
        0.02,
    ),
    (
        "integrated_calibration_index",
        _ici_ours,
        _ici_reference,
        "statsmodels KernelReg Nadaraya-Watson at each prediction; ours on a 101-point grid",
        1e-4,
    ),
    (
        # The interval's point estimate is the DEBIASED gap, which no reference
        # library computes (docs/DIVERGENCES.md, ICI); the plug-in gap it is
        # debiased from travels in metadata and is what is compared here.
        "integrated_calibration_index_with_ci",
        lambda d: P.integrated_calibration_index_with_ci(
            d["y"], d["prob"], d["s"], n_bootstrap=20, random_state=0
        ).metadata["plug_in_disparity"],
        lambda d: _ici_reference(d)[-1],
        "statsmodels KernelReg Nadaraya-Watson, plug-in group gap (metadata plug_in_disparity)",
        1e-4,
    ),
    (
        "FeatureAttributionExplainer",
        _perm_importance_ours,
        _perm_importance_reference,
        "sklearn permutation_importance, R^2 drop, 300 repeats, Monte Carlo",
        0.02,
    ),
    # Adapter rows: the library the adapter wraps, called directly with the same
    # settings (see the module docstring).
    (
        "TreeShapExplainer",
        _tree_ours,
        _tree_reference,
        "shap.TreeExplainer called directly; prediction against the model's own margin",
        1e-9,
    ),
    (
        "LinearShapExplainer",
        _linear_ours,
        _linear_reference,
        "shap.LinearExplainer called directly; prediction against decision_function",
        1e-9,
    ),
    (
        "KernelShapExplainer",
        _kernel_ours,
        _kernel_reference,
        "shap.KernelExplainer called directly, every coalition enumerated",
        1e-9,
    ),
    (
        "LimeExplainer",
        _lime_ours,
        _lime_reference,
        "lime LimeTabularExplainer called directly, same random_state and label",
        1e-9,
    ),
    (
        "IntegratedGradientsExplainer",
        _ig_ours,
        _ig_reference,
        "captum IntegratedGradients called directly, background-mean baseline, float32",
        1e-6,
    ),
    (
        "DiceCounterfactualExplainer",
        _dice_ours,
        _dice_reference,
        "dice-ml random method called directly, same random_seed",
        1e-9,
    ),
    (
        "AnchorsExplainer",
        _anchors_ours,
        _anchors_reference,
        "anchor-exp called directly, numpy's global generator seeded identically",
        1e-9,
    ),
]


def _agree(a, b, tol):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return (
        a.shape == b.shape
        and bool(np.all(np.isfinite(a)))
        and bool(np.allclose(a, b, atol=tol, rtol=0))
    )


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
@pytest.mark.parametrize("name,ours,ref,source,tol", ROWS, ids=[r[0] for r in ROWS])
def test_matches_the_reference_on_clean_data(name, ours, ref, source, tol, fixture):
    d = FIXTURES[fixture]
    mine = ours(d)
    theirs = ref(d)
    assert _agree(mine, theirs, tol), f"{name} vs {source} on {fixture}: {mine!r} != {theirs!r}"
    # The same comparison must REFUSE a wrong answer, or this row checks nothing.
    nudged = np.asarray(mine, dtype=float) + max(3 * tol, 1e-3)
    assert not _agree(nudged, theirs, tol), f"{name}: tolerance {tol} would accept a wrong value"


def test_every_row_names_a_registered_evaluation_capability():
    evaluation = {
        e["name"] for e in CAPABILITY_REGISTRY.values() if e["pipeline_stage"] == "evaluation"
    }
    named = [r[0] for r in ROWS]
    assert len(named) == len(set(named)), "a capability is listed twice"
    assert set(named) <= evaluation, sorted(set(named) - evaluation)


# The evaluation capabilities with NO installed reference, listed by name so the
# split is a recorded decision. A capability added to the registry fails the test
# below until it is put on one side or the other.
NO_REFERENCE = {
    "ActionBiasAnalyzer",
    "AdversarialCollusionDetector",
    "BenchmarkRunner",
    "CausalFairnessGraph",
    "CoTFaithfulnessAnalyzer",
    "CompositionalityAnalyzer",
    "CorrespondenceTester",
    "CounterfactualTester",
    "DecodingTrustRunner",
    "DelegationRoutingAuditor",
    "EmbeddingBiasDetector",
    "EmergentBiasDetector",
    "FairExplAIner",
    "FairnessExplainer",
    "GroupthinkDetector",
    "IntersectionalAnalyzer",
    "NegotiationFairnessTracker",
    "NonDeterminismAnalyzer",
    "OutputAnalyzer",
    "PipelineTracker",
    "RAGBiasAnalyzer",
    "TemporalTracker",
    "TextFairnessAnalyzer",
    "ToolBiasAuditor",
    "attention_weighted_rank_fairness",
    "bias_amplification",
    "brier_score_decomposition",
    "calibration_disparity",
    "conditional_demographic_disparity",
    "conditional_demographic_disparity_with_ci",
    "counterfactual_fairness",
    "detect_protected_attributes",
    "diagnose_local_attribution",
    "expected_calibration_error",
    "exposure_parity_difference",
    "exposure_parity_ratio",
    "fairness_decomposition",
    "generate_recourse",
    "group_calibration_metrics",
    "judge_is_subject",
    "lundberg_fairness_decomposition",
    "maximum_calibration_error",
    "multicalibration",
    "multicalibration_with_ci",
    "ndkl",
    "noise_floor_from_runs",
    "normalized_discounted_kl_divergence",
    "proxy_score",
    "representation_severity",
    "route_explainer",
    "sensitivity_analysis",
    "skew",
    "stress_test_fairness",
}


def test_every_evaluation_capability_is_accounted_for():
    evaluation = {
        e["name"] for e in CAPABILITY_REGISTRY.values() if e["pipeline_stage"] == "evaluation"
    }
    checked = {r[0] for r in ROWS}
    assert not (checked & NO_REFERENCE), sorted(checked & NO_REFERENCE)
    assert evaluation == checked | NO_REFERENCE, {
        "registered but on neither list": sorted(evaluation - checked - NO_REFERENCE),
        "listed but no longer registered": sorted((checked | NO_REFERENCE) - evaluation),
    }
