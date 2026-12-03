"""
vfairness.xai.explainers.shap_adapter
=====================================

Thin adapters around the ``shap`` library that normalise into the
``Explanation`` contract. We never propagate matplotlib figures or the
shap Explanation object upward; only arrays + dataclasses cross the
boundary. The frontend renders.

Phase 1 adapters (covered):

* :class:`TreeShapExplainer` -- TreeSHAP exact for XGBoost / LightGBM /
  CatBoost / sklearn trees.
* :class:`LinearShapExplainer` -- closed-form for linear / GLM models.
* :class:`KernelShapExplainer` -- model-agnostic, async-eligible.

Phase 2 (stubs in __init__): DeepExplainer, GradientExplainer.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np

from ...evaluation.vfairness_metrics._validation import value_key
from ...exceptions import ConfigurationError
from ..schemas import Attribution, Explanation
from .base import (
    Explainer,
    ExplainerCapabilities,
    _declined,
    _model_outputs,
    _numeric_output_probe,
    _numeric_output_refusal,
    prediction_fn_available,
)


def _build_attributions(values: np.ndarray, feature_names: list[str]) -> list[Attribution]:
    """Pair every attributed value with its name, or refuse to pair any.

    BGL3 xai-1, 2026-09-27. This was a bare ``zip``, and zip STOPS AT THE
    SHORTER SEQUENCE without a word. Measured on a 3-feature random forest with
    ``feature_names=["a", "b"]``, TreeShapExplainer.explain_local returned two
    attributions summing to 0.50906 beside ``base_value`` 0.41250 and
    ``prediction`` 1.00000: 0.07844 of the movement, 13 percent of it, sat on a
    feature that had been deleted from the returned explanation, which therefore
    did not add up to its own prediction and said nothing about why. The same
    mismatch through KernelShapExplainer returned 2 of 3 values with
    ``prediction`` 0.0 over ``base_value`` 0.39375.

    A name list of the wrong length is a caller-side mismatch, and raw column
    names against a one-hot encoded matrix is the usual way it arises. There is
    no honest repair here: once the counts disagree nothing in this function
    knows which value belongs to which name, and guessing would mislabel every
    attribution after the first gap. Fail loudly, naming both counts, rather
    than publish a decomposition that is missing a term.
    """
    n_values = int(np.asarray(values).size)
    if len(feature_names) != n_values:
        raise ValueError(
            f"feature_names carries {len(feature_names)} name(s) for {n_values} attributed "
            f"value(s). Pairing them would silently drop the surplus on the longer side and "
            f"return an explanation whose attributions do not sum to its own prediction. "
            f"Supply one name per feature, in the order the model was fitted on."
        )
    return [
        Attribution(feature=name, contribution=float(v)) for name, v in zip(feature_names, values)
    ]


def _one_instance(x: Any, where: str) -> np.ndarray:
    """The single instance *where* was asked to explain, as ``(1, n_features)``.

    G07 2026-09-30. Every ``explain_local`` in this module reaches its numbers
    through ``np.asarray(shap_values).flatten()``, and FLATTEN DOES NOT KNOW
    ABOUT ROWS. Measured on a 3-feature LogisticRegression with ``x`` of shape
    ``(5, 3)`` and no ``feature_names``: ``LinearShapExplainer.explain_local``
    returned ONE Explanation carrying 15 attributions named ``f0 .. f14``, the
    row axis interleaved into the feature axis, so row 0's value on the first
    feature (8.75575) and row 1's value on the SAME feature (2.44833) were
    published as two DIFFERENT features of one instance, with
    ``params['attributions_complete']`` True and no warning about the shape.
    Supplying real ``feature_names`` raised in ``_build_attributions`` on the
    count, so the defect was reachable exactly when the caller had no names to
    give and the fabricated ``f0 .. fN`` labels were used instead.

    The same call with ``x`` of shape ``(0, 3)`` returned an Explanation with
    ``attributions=[]`` and ``attributions_complete=True``: a complete-looking
    explanation of an instance that was never examined. That is the BGL3 xai-1
    shape, which ``TreeShapExplainer.explain_local`` refuses after its own
    ``shap_values`` call; the refusal is hoisted here so it covers the three
    adapters that share the flatten, and so it fires BEFORE the shap explainer
    is built rather than after.

    There is no honest repair for more than one row: silently taking row 0
    would drop the rest, and ``explain_global`` is the method that returns one
    Explanation per row. Refuse and name it.
    """
    arr = np.asarray(x)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim > 2:
        raise ValueError(
            f"{where}: x has shape {np.asarray(x).shape}, which is not a single tabular "
            f"instance. Pass one row of shape (n_features,) or (1, n_features)."
        )
    # Emptiness FIRST, and in these words. An empty x is the BGL3 xai-1 case
    # that tests/test_bgl3_xai_1.py pins by matching "nothing to attribute";
    # shape (0, 3) is also zero ROWS, so deciding the row count first would
    # have answered that call with a different sentence and reddened a control
    # whose subject is still exactly right.
    if arr.size == 0:
        raise ValueError(
            f"{where}: x has shape {np.asarray(x).shape}, so there is nothing to "
            f"attribute. Returning an Explanation would publish an empty attribution "
            f"list, which reads as a complete explanation of an instance whose features "
            f"all contributed nothing rather than as an instance that was never examined."
        )
    n_rows = int(arr.shape[0])
    if n_rows != 1:
        raise ValueError(
            f"{where}: x has shape {np.asarray(x).shape}, which is {n_rows} instance(s), "
            f"and this method attributes ONE. The SHAP values are flattened before they "
            f"are named, so {n_rows} rows would be published as a single explanation with "
            f"{arr.size} attributions, the row axis interleaved into the feature axis and "
            f"the same feature appearing once per row under a different name. Use "
            f"explain_global for a matrix; it returns one Explanation per row."
        )
    return arr


def _linear_width(model: Any, background: Any) -> int | None:
    """How many features a linear model takes, or None when nothing says.

    Read from the fitted model first (``n_features_in_``, else the last axis of
    ``coef_``), and from a two-dimensional background when the model carries
    neither.
    """
    n_in = getattr(model, "n_features_in_", None)
    if isinstance(n_in, (int, np.integer)) and not isinstance(n_in, bool):
        return int(n_in)
    coef = getattr(model, "coef_", None)
    if coef is not None and np.ndim(coef) >= 1:
        return int(np.shape(coef)[-1])
    shape = np.shape(background)
    return int(shape[1]) if len(shape) == 2 else None


def _check_width(x: np.ndarray, width: int | None, where: str) -> None:
    """Refuse an instance holding a different number of values than the model takes.

    P2 re-audit R-05, 2026-11-30. ``_one_instance`` turns a scalar or a one-value
    row into shape ``(1, 1)``, and numpy broadcasts a width-1 row across every
    feature, so ``LinearShapExplainer.explain_local`` on a three-feature model
    with ``x=1.0`` (or ``[1.0]``, or ``[[1.0]]``) published three finite
    attributions, ``coef * (1.0 - background mean)``, with
    ``attributions_complete`` True: values for two features the caller never
    supplied. Two or four values already raised inside shap; only width one
    minted. A one-feature model still takes a scalar.
    """
    if width is None or x.shape[1] == width:
        return
    raise ValueError(
        f"{where}: x holds {x.shape[1]} value(s) but the model takes {width} feature(s). "
        f"An attribution needs one value per feature: a single value would be broadcast "
        f"across every feature and published as attributions for features that were never "
        f"supplied. Pass one value per feature."
    )


#: Relative tolerance the SHAP local accuracy axiom is CHECKED against.
#: LinearExplainer's closed form is exact, so a healthy run lands at machine
#: epsilon (measured 4.4e-16); anything above this is a real disagreement
#: between the attributions and the model.
LOCAL_ACCURACY_TOL = 1e-6

#: Float rounding allowed on top of it, as a share of the largest number in
#: the sum (the prediction, the base value, the attribution mass): a thousand
#: units in the last place. Measured on 240 healthy linear explanations (2 to
#: 200 features, outputs from 1e-9 to 1e8, the background mean included), the
#: residual never exceeded the relative tolerance alone; this keeps a model
#: that did not move at all from failing on its last bit.
_LOCAL_ACCURACY_ROUNDING = 1e3 * float(np.finfo(float).eps)


def _unattributed(values: np.ndarray, feature_names: list[str]) -> list[str]:
    """The features whose SHAP value is not a number.

    A non-finite SHAP value is not a small contribution; it is a feature this
    run could not attribute. Emitted as an ordinary entry it is worse than
    invisible: every ranker in this package orders by ``abs(contribution)``
    and ``abs(nan) > x`` is False for every x, so the unattributable feature
    is sorted LAST and read as the least influential driver. Measured
    2026-09-16 on a logistic model whose strongest coefficient was ``income``
    (-5.60, about 3.6 times the next): with ``income`` NaN the documented
    public diagnostic ``vfairness.xai.diagnostics.removal_curve_auc`` returned
    a finite faithfulness score of 0.3600 over the ranking
    ``['zip', 'age', 'income']``, with no warning anywhere.
    """
    return [str(n) for n, v in zip(feature_names, values) if not np.isfinite(v)]


def _model_margin(model: Any, x: np.ndarray) -> float:
    """The model's own output at *x*, in the space SHAP attributes in.

    NaN when the model exposes no usable scoring function or the call fails:
    that is a could-not-check, and the caller is told so by
    ``params['prediction_measured']`` rather than being handed the identity
    ``base + sum(values)``, which agrees with the attributions by construction
    and therefore can never contradict them.
    """
    row = np.asarray(x, dtype=float).reshape(1, -1)
    fn = getattr(model, "decision_function", None)
    if fn is None and not hasattr(model, "classes_"):
        # A regressor: predict IS the margin. A CLASSIFIER without
        # decision_function is not scored here, because its predict returns a
        # class LABEL, and comparing a 0/1 label with a log-odds sum would
        # manufacture a local-accuracy failure out of a unit mismatch.
        fn = getattr(model, "predict", None)
    if fn is None:
        return float("nan")
    try:
        return float(np.asarray(fn(row)).flatten()[0])
    except Exception:  # noqa: BLE001 -- a scoring failure is a refusal, not a crash
        return float("nan")


#: What each output space ``_linear_output`` can read means, for params['output_space'].
_LINEAR_SPACE_TEXT: dict[str | None, str] = {
    "log-odds": "the log-odds of the positive class (the logistic of the margin is "
    "the model's own probability)",
    "margin": "the decision-function margin, which is not a log-odds: the model's "
    "probability (if any) is not the logistic of it",
    "target": "the target's own units (the model's prediction is its linear predictor)",
    "log-link": "the log of the predicted mean (the model's log link); the prediction "
    "below is log(predict)",
}


def _is_classifier(model: Any) -> bool:
    return _model_outputs(model).kind == "classifier"


def _multi_output_linear_refusal(model: Any) -> str | None:
    """Why a linear model has more than one output for LinearExplainer to attribute."""
    coef = getattr(model, "coef_", None)
    if coef is None or np.ndim(coef) < 2 or np.shape(coef)[0] <= 1:
        return None
    return (
        f"{type(model).__name__} has {np.shape(coef)[0]} coefficient rows (one per class "
        f"of a multi-class model), and this adapter explains a single output. Explain "
        f"each class with a binary one-vs-rest model, or use KernelShapExplainer."
    )


def _linear_output(model: Any, x: np.ndarray) -> tuple[float, str | None]:
    """The model's own output at *x* in its linear predictor's space, and that space.

    A classifier is scored by ``decision_function`` (see ``_model_margin``); the
    space is 'log-odds' when the logistic of that margin IS the model's
    predict_proba, else 'margin'. A regressor's ``predict`` is compared with its
    linear predictor ``x . coef_ + intercept_``: equal is 'target' (identity
    link), equal after a log is 'log-link' (Poisson, Gamma, Tweedie GLMs), and
    the measured output is then ``log(predict)``, in the space the attributions
    are in. None when none of these reproduces, so the label cannot be verified.
    """
    row = np.asarray(x, dtype=float).reshape(1, -1)
    if _is_classifier(model):
        margin = _model_margin(model, row)
        if not math.isfinite(margin):
            return margin, None
        proba_fn = getattr(model, "predict_proba", None)
        if proba_fn is not None:
            try:
                proba = np.asarray(proba_fn(row), dtype=float).reshape(-1)
                with np.errstate(over="ignore"):
                    linked = 1.0 / (1.0 + math.exp(-margin)) if margin > -700 else 0.0
                if proba.size >= 2 and math.isclose(linked, float(proba[1]), abs_tol=1e-6):
                    return margin, "log-odds"
            except Exception:  # noqa: BLE001 (an unscorable probability leaves 'margin')
                pass
        return margin, "margin"
    pred = _model_margin(model, row)
    if not math.isfinite(pred):
        return pred, None
    coef = getattr(model, "coef_", None)
    intercept = getattr(model, "intercept_", 0.0)
    try:
        lp = float((row @ np.asarray(coef, dtype=float).reshape(-1))[0]) + float(
            np.asarray(intercept, dtype=float).reshape(-1)[0]
        )
    except Exception:  # noqa: BLE001 (no readable linear predictor: unverified)
        return pred, None
    if math.isclose(pred, lp, rel_tol=1e-7, abs_tol=1e-9):
        return pred, "target"
    if pred > 0 and math.isclose(math.log(pred), lp, rel_tol=1e-7, abs_tol=1e-9):
        return math.log(pred), "log-link"
    return pred, None


def _kernel_prediction_fn(model: Any) -> tuple[Any, str | None]:
    """The function shap.KernelExplainer calls, and the units it returns, if known.

    KernelExplainer takes a FUNCTION; an sklearn estimator is not callable, so
    passing the object raised "'RandomForestClassifier' object is not callable"
    inside shap after ``supports`` had said yes (P2 audit, 2026-11-29). A callable
    is used as given, units unknown (None: the caller's label stands). Otherwise
    the estimator's ``predict_proba`` is preferred, so a classifier is explained in
    probability rather than through a 0/1 label, and ``predict`` is the fallback,
    which for a regressor is its output in the target's own units.
    """
    if callable(model):
        return model, None
    if hasattr(model, "predict_proba"):
        return model.predict_proba, "probability"
    if hasattr(model, "predict"):
        return model.predict, "raw"
    raise TypeError(
        f"KernelShapExplainer: {type(model).__name__} is neither callable nor exposes "
        f"predict_proba or predict, so there is no prediction function to explain."
    )


def _class_consistent(shap_values: Any, expected_value: Any, cls: int = 1) -> tuple:
    """Pick ONE class index for both the attributions and the base value.

    For classifiers shap returns per-class outputs. The previous code combined
    class-``1`` attributions with the class-``0`` expected value, making
    ``base_value`` describe a different class than the attributions and
    ``prediction`` (base + sum(values)) a meaningless hybrid. Here both are
    taken from the same class: the positive class (index 1) when per-class
    outputs exist.

    Two return conventions exist and are detected by inspecting the returned
    OBJECT, never the version string:

    * shap < 0.45: a Python list of per-class ``(n_samples, n_features)``
      arrays; ``expected_value`` is a per-class array.
    * shap >= 0.45 (0.45.0 changelog, "shap_values" unified return): one
      ``(n_samples, n_features, n_outputs)`` ndarray with the class axis
      LAST; ``expected_value`` is still a per-class array. Without the
      3-D branch the class axis stays interleaved into the feature axis
      downstream, which silently mislabels attributions and drops half
      the features.

    Single-output models (regression / margin output) return a 2-D array and
    a scalar expected value; those pass through unchanged.
    """
    ev = expected_value

    def _base_from(idx: int) -> float:
        if isinstance(ev, (list, np.ndarray)) and np.size(ev) > 1:
            return float(np.asarray(ev).flatten()[min(idx, np.size(ev) - 1)])
        if isinstance(ev, (list, np.ndarray)):
            return float(np.asarray(ev).flatten()[0])
        return float(ev)

    if isinstance(shap_values, list):
        # Legacy convention (shap < 0.45): list of per-class arrays.
        idx = min(cls, len(shap_values) - 1)
        return shap_values[idx], _base_from(idx)

    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        # Modern convention (shap >= 0.45): (n_samples, n_features, n_outputs)
        # with the class/output axis last. Select the requested class on that
        # axis so values stay (n_samples, n_features).
        idx = min(cls, arr.shape[2] - 1)
        return arr[:, :, idx], _base_from(idx)

    # Single-output (regression / margin): nothing to select.
    return shap_values, _base_from(0)


def _single_class_refusal(model: Any) -> str | None:
    """Why a classifier fitted on ONE outcome has no positive class to explain, or None.

    G2 audit, 2026-12-01. ``_class_consistent`` picks ``min(1, n_outputs - 1)``,
    so with a single output it falls back to column 0 without a word. Measured on
    a random forest fitted on y all 0 (classes_ [0]): every row was published
    prediction 1.0, units 'probability', units_verified True, which reads as
    P(positive) = 1.0 where it is 0 by construction; the 1.0 is P(class 0). A
    model whose single class IS the positive label 1 reports P(1) = 1.0 truly
    and is explained; any other single class is refused.
    """
    classes = _model_outputs(model).classes
    if classes is None or len(classes) != 1:
        return None
    if value_key(classes[0]) == 1.0:
        return None
    return (
        f"{type(model).__name__} was fitted on a single outcome (classes_ = "
        f"{list(classes)!r}), so there is no positive class: its only output is the "
        f"probability of {classes[0]!r}, which is 1.0 everywhere, and publishing it as "
        f"the explained prediction would read as P(positive) = 1.0. Fit the model on "
        f"data holding both outcomes."
    )


def _refuse_single_class(model: Any, where: str) -> None:
    reason = _single_class_refusal(model)
    if reason is not None:
        raise ValueError(f"{where}: {reason}")


def _explained_class(model: Any, expected_value: Any) -> dict[str, Any]:
    """``{'explained_class': label}`` for the column ``_class_consistent`` picks.

    Recorded so a reader can see WHICH class's probability or margin the numbers
    are (for a three-class forest it is classes_[1], not "the positive class").
    Empty when the model declares no classes.
    """
    classes = _model_outputs(model).classes
    if not classes:
        return {}
    n_outputs = int(np.size(expected_value)) if expected_value is not None else 1
    if n_outputs > 1:
        label = classes[min(1, n_outputs - 1)] if len(classes) == n_outputs else None
    else:
        label = classes[-1] if len(classes) <= 2 else None
    if isinstance(label, np.generic):
        label = label.item()
    return {"explained_class": label} if label is not None else {}


#: Absolute agreement, on the model's own output scale, at which the attribution
#: sum is said to BE that output. TreeSHAP is exact, so a healthy run agrees to
#: float rounding; the margin covers boosters that store float32 leaves.
_TREE_UNITS_TOL = 1e-5


def _tree_explainer(shap: Any, model: Any, background: Any) -> tuple[Any, dict[str, Any]]:
    """Build the TreeExplainer, using the caller's background when one is given.

    P2 audit, 2026-11-29: a supplied background was IGNORED without a word.
    Measured on a random forest with ``background = X[:5] + 10``: base_value stayed
    0.4573, the training mean, while the mean prediction over that background was
    0.9333, and params was ``{}``. A caller who passes a reference population is
    asking what moved the prediction away from THAT population, so it is used
    (shap's interventional mode, whose base value is the mean model output over
    the background) and the row says which mode produced it.
    """
    if background is None:
        return shap.TreeExplainer(model), {}
    bg = np.asarray(background, dtype=float)
    if bg.ndim == 1:
        bg = bg.reshape(1, -1)
    if bg.ndim != 2 or bg.shape[0] == 0:
        raise ValueError(
            f"TreeShapExplainer: the background has shape {np.asarray(background).shape}, "
            f"which holds no reference row to attribute against. Pass rows of shape "
            f"(n, n_features), or no background for the tree's own path-dependent baseline."
        )
    explainer = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional")
    return explainer, {
        "background_used": True,
        "background_rows": int(bg.shape[0]),
        "feature_perturbation": "interventional",
    }


def _tree_units(
    model: Any, X: Any, base_value: float, values: np.ndarray, params: dict[str, Any]
) -> tuple[Any, dict[str, Any]]:
    """The space TreeSHAP's numbers are in, MEASURED, and the params that say so.

    P2 audit, 2026-11-29: every TreeShap explanation was labelled ``log-odds``
    unless the caller said otherwise, and that is right only for boosters. shap
    attributes an sklearn RandomForest or DecisionTree classifier in PROBABILITY,
    because those trees store class probabilities in their leaves: measured,
    base_value 0.4573 equal to the mean predict_proba, prediction 1.0 equal to
    predict_proba 1.0, labelled log-odds. LinearShapExplainer was fixed for
    exactly this mislabel; the pattern is the same here, a label stating the space
    the numbers are in, with a different request recorded rather than honoured.

    The space is read off the model, not off its type: ``base_value`` plus the
    attributions is compared with the model's own positive-class probability
    (equal: probability; equal after the logistic link: log-odds) or, for a model
    without predict_proba, with ``predict`` (equal: raw). When none agrees, which
    is a multi-class booster's per-class margin, the space is NOT KNOWN:
    ``params['units_verified']`` is False and the caller's label, or ``raw``, is
    kept with a note, never a guess presented as a finding.
    """
    out: dict[str, Any] = dict(params)
    requested = params.get("units")
    measured = _tree_output_space(model, X, base_value, values)
    out["units_verified"] = measured is not None
    if measured is None:
        units = requested if requested is not None else "raw"
        out["units_note"] = (
            f"the attributions did not reproduce the model's probability, its log-odds "
            f"or its prediction, so their space could not be verified; labelled "
            f"{units!r} {'as the caller asked' if requested is not None else 'by default'}."
        )
        warnings.warn(
            f"TreeShapExplainer: {out['units_note']} See params['units_verified'].",
            UserWarning,
            stacklevel=3,
        )
        return units, out
    if requested is not None and requested != measured:
        out["units_requested"] = requested
        out["units_note"] = (
            f"units {requested!r} was requested but base_value plus the attributions "
            f"reproduces the model's output in {measured!r}, so they are labelled as such."
        )
        warnings.warn(
            f"TreeShapExplainer: units {requested!r} was requested, but these SHAP values "
            f"are in {measured!r}. The explanation is labelled {measured!r}.",
            UserWarning,
            stacklevel=3,
        )
    return measured, out


def _tree_output_space(model: Any, X: Any, base_value: float, values: np.ndarray) -> str | None:
    """'probability', 'log-odds' or 'raw' when the attribution sum reproduces it."""
    identity = float(base_value) + np.asarray(values, dtype=float).reshape(len(values), -1).sum(
        axis=1
    )
    if identity.size == 0 or not np.all(np.isfinite(identity)):
        return None
    rows = np.asarray(X, dtype=float).reshape(len(identity), -1)
    try:
        if hasattr(model, "predict_proba"):
            proba = np.asarray(model.predict_proba(rows), dtype=float)
            col = proba[:, min(1, proba.shape[1] - 1)] if proba.ndim == 2 else proba.reshape(-1)
            if np.allclose(identity, col, rtol=0.0, atol=_TREE_UNITS_TOL):
                return "probability"
            # Compared in probability space, where the link is numerically tame:
            # a logit of a saturated probability is not.
            with np.errstate(over="ignore"):
                linked = 1.0 / (1.0 + np.exp(-identity))
            if np.allclose(linked, col, rtol=0.0, atol=_TREE_UNITS_TOL):
                return "log-odds"
            return None
        if hasattr(model, "predict"):
            pred = np.asarray(model.predict(rows), dtype=float).reshape(-1)
            scale = max(1.0, float(np.max(np.abs(pred)))) if pred.size else 1.0
            if pred.shape == identity.shape and np.allclose(
                identity, pred, rtol=0.0, atol=_TREE_UNITS_TOL * scale
            ):
                return "raw"
    except Exception:  # noqa: BLE001 (a model that cannot be scored leaves the space unverified)
        return None
    return None


class TreeShapExplainer(Explainer):
    """TreeSHAP. Exact, polynomial-time, synchronous.

    THE GENERATED BLOCK BELOW IS OUT OF DATE for explain_global. BGL5 A-xai-1
    (2026-09-27) closed a grade whose named test executed none of that method's body and
    pinned the refusal and the row labelling on that path in tests/test_bgl5_xai_1.py,
    sabotage-checked, so "nothing in the suite holds it there" no longer describes it.
    That sentence is RENDERED by scripts/stamp_proof_status.py from
    src/vfairness/_proof_status.py and docs/capability-status.json, which this batch
    does not own: editing it here is reverted by the next stamp run and reported STALE
    by that script's own check pass (measured: 1 stale stamp at this line), which
    tests/test_beta_go_live_proof_ledger.py::test_no_docstring_stamp_is_stale asserts
    must be zero. The ledger regeneration is recorded as a hand-back.

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. An independent
    check has argued with that judgement and upheld it. The pin was sabotage-
    checked: it was shown to go red when the defect is reintroduced, so it can fail.
    This does NOT establish that its statistics are accurate, nor that the pin
    covers every scenario.

    Ledger row: tree_shap. See docs/BETA_GO_LIVE_PLAN.md for the batch definitions.
    (end Beta Go-Live proof status)
    """

    capabilities = ExplainerCapabilities(
        method="shap.TreeExplainer",
        supported_model_types=("tree",),
        supports_local=True,
        supports_global=True,
        is_async_eligible=False,
        requires_background=False,
        component_id="tree_shap",
    )

    def __init__(self) -> None:
        try:
            import shap  # noqa: F401
        except ImportError as exc:  # pragma: no cover -- declared as extra
            raise ImportError(
                "vfairness.xai.explainers.TreeShapExplainer requires the optional `shap` extra: "
                "`pip install vfairness[xai]`."
            ) from exc

    def supports(self, model: Any, model_type: str) -> bool:
        """Whether this adapter can explain *model*, judged from the model too.

        This was ``return model_type == "tree"``, which answered a question about a
        model object by reading a STRING THE CALLER SUPPLIED and never looking at the
        object at all. Measured before the fix::

            TreeShapExplainer().supports("not a model", "tree")   -> True

        It claimed it could explain a str. The label and the model are two separate
        pieces of evidence and they can disagree, which is exactly when an answer
        matters: a caller who mislabels a linear model as a tree got True here and a
        failure later inside shap.TreeExplainer, at a point where the cause is no
        longer visible.

        The model side is duck-typed on purpose, so xgboost, lightgbm and catboost
        pass without this module importing any of them, and it stays as cheap as the
        base class asks for. IntegratedGradientsExplainer.supports in this same
        package already checked both, which is what made the omission here visible.

        ``_predictors`` is where sklearn's HistGradientBoosting models keep their
        fitted trees, and they carry none of the other attributes: a fitted
        HistGradientBoostingClassifier was refused here while explain_global
        explained it exactly (P2 audit, 2026-11-29, sigmoid of the attribution sum
        0.929 against predict_proba 0.929).
        """
        if model_type != "tree":
            return False
        looks_like_trees = hasattr(model, "predict") and any(
            hasattr(model, attr)
            for attr in (
                "estimators_",
                "tree_",
                "_predictors",
                "get_booster",
                "booster_",
                "feature_importances_",
            )
        )
        if not looks_like_trees:
            return False
        # G2 audit, 2026-12-01: the duck type above is True for ensembles shap
        # cannot read. AdaBoost, Bagging(LogisticRegression), Bagging(SVC) and a
        # soft Voting(LR, RF) all carry ``estimators_``, all answered True, and
        # explain_global then raised InvalidModelError "Model type not yet
        # supported by TreeExplainer". shap's own constructor is the only
        # complete list of what it reads, so it is asked; it is cheap next to
        # the explanation it gates. And a classifier fitted on one outcome has
        # no positive class (see _single_class_refusal).
        reason = _single_class_refusal(model)
        if reason is not None:
            return _declined("TreeShapExplainer.supports", reason)
        import shap

        try:
            shap.TreeExplainer(model)
        except Exception as exc:  # noqa: BLE001 (any refusal by shap is a no)
            return _declined(
                "TreeShapExplainer.supports",
                f"shap.TreeExplainer cannot read {type(model).__name__} "
                f"({type(exc).__name__}: {str(exc)[:160]}), so explain_local and "
                f"explain_global would fail on it. KernelShapExplainer is model agnostic.",
            )
        return True

    def explain_local(
        self,
        model: Any,
        x: np.ndarray,
        background: np.ndarray | None = None,
        *,
        instance_id: str,
        subject_id: str,
        model_hash: str,
        data_hash: str,
        feature_names: list[str] | None = None,
        **params: Any,
    ) -> Explanation:
        import shap

        # One instance, checked before shap is built (see _one_instance).
        x = _one_instance(x, "TreeShapExplainer.explain_local")
        _refuse_single_class(model, "TreeShapExplainer.explain_local")
        explainer, bg_params = _tree_explainer(shap, model, background)
        shap_values = explainer.shap_values(x)
        # Class-consistent selection: attributions AND base value from the
        # same class (positive class for classifiers).
        shap_values, base_value = _class_consistent(shap_values, explainer.expected_value)
        values = np.asarray(shap_values).flatten()
        # BGL3 xai-1, 2026-09-27. Nothing to attribute is not an explanation.
        # Measured on x of shape (0, 3), a real fitted random forest and no other
        # change: this returned an Explanation with ``prediction`` 0.41250,
        # ``base_value`` 0.41250, ``attributions`` [] and no warning at all, which
        # a reader cannot tell from a genuine explanation whose features all
        # happened to contribute nothing. There is no instance here to explain, so
        # there is no Explanation to return.
        if values.size == 0:
            raise ValueError(
                "TreeShapExplainer.explain_local: shap produced no values for this input "
                f"(x has shape {np.asarray(x).shape}), so there is nothing to attribute. "
                "Returning an Explanation would publish prediction == base_value with an "
                "empty attribution list, which reads as a complete explanation of an "
                "instance that was never examined."
            )
        names = feature_names or [f"f{i}" for i in range(values.shape[0])]
        pred = float(base_value + np.sum(values))
        units, out_params = _tree_units(model, x, base_value, values.reshape(1, -1), params)
        out_params.update(bg_params)
        out_params.update(_explained_class(model, explainer.expected_value))
        return Explanation(
            method="shap.TreeExplainer",
            instance_id=instance_id,
            subject_id=subject_id,
            model_hash=model_hash,
            data_hash=data_hash,
            base_value=base_value,
            prediction=pred,
            attributions=_build_attributions(values, names),
            units=units,
            params=out_params,
            library_versions={"shap": _shap_version()},
        )

    def explain_global(
        self,
        model: Any,
        X: np.ndarray,
        background: np.ndarray | None = None,
        *,
        subject_id: str,
        model_hash: str,
        data_hash: str,
        feature_names: list[str] | None = None,
        **params: Any,
    ) -> list[Explanation]:
        import shap

        # One Explanation per row, so zero rows in is zero out. Answered here
        # rather than by shap: the declared shap floor runs its additivity
        # check on the empty output and raises "zero-size array to reduction
        # operation maximum" from np.max, where newer shap returns no rows.
        if np.asarray(X).shape[0] == 0:
            return []

        _refuse_single_class(model, "TreeShapExplainer.explain_global")
        explainer, bg_params = _tree_explainer(shap, model, background)
        shap_values = explainer.shap_values(X)
        # Class-consistent selection (see _class_consistent).
        shap_values, base_value = _class_consistent(shap_values, explainer.expected_value)
        names = feature_names or [f"f{i}" for i in range(np.asarray(shap_values).shape[1])]
        # One label for the batch, measured over every row (see _tree_units).
        units, out_params = _tree_units(model, X, base_value, np.asarray(shap_values), params)
        out_params.update(bg_params)
        out_params.update(_explained_class(model, explainer.expected_value))
        explanations: list[Explanation] = []
        for i, row in enumerate(np.asarray(shap_values)):
            explanations.append(
                Explanation(
                    method="shap.TreeExplainer",
                    instance_id=f"{subject_id}#row-{i}",
                    subject_id=subject_id,
                    model_hash=model_hash,
                    data_hash=data_hash,
                    base_value=base_value,
                    prediction=base_value + float(row.sum()),
                    attributions=_build_attributions(row, names),
                    units=units,
                    params=dict(out_params),
                    library_versions={"shap": _shap_version()},
                    scope="global",
                )
            )
        return explanations


class LinearShapExplainer(Explainer):
    """LinearExplainer: closed-form SHAP for linear / GLM models.

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. An independent
    check has argued with that judgement and upheld it. The pin was sabotage-
    checked: it was shown to go red when the defect is reintroduced, so it can fail.
    This does NOT establish that its statistics are accurate, nor that the pin
    covers every scenario.

    Ledger row: linear_explainer. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """

    capabilities = ExplainerCapabilities(
        method="shap.LinearExplainer",
        supported_model_types=("linear",),
        is_async_eligible=False,
        requires_background=True,
        component_id="linear_explainer",
    )

    def __init__(self) -> None:
        try:
            import shap  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError("LinearShapExplainer requires `shap`.") from exc

    def supports(self, model: Any, model_type: str) -> bool:
        """Whether this adapter can explain *model*, judged from the model too.

        This was ``return model_type == "linear"``. Measured before the fix,
        ``LinearShapExplainer().supports(RandomForestClassifier(), "linear")`` and
        ``.supports("not a model", "linear")`` both returned True. See the note on
        TreeShapExplainer.supports; shap.LinearExplainer needs the fitted
        coefficients, so their presence is the real precondition and a caller's label
        is not.
        """
        if model_type != "linear":
            return False
        if not hasattr(model, "coef_"):
            return False
        # G2 audit, 2026-12-01: coef_ is also how a MULTI-CLASS linear model
        # declares itself, one row per class, and explain_local explains one
        # output: a fitted 3-class LogisticRegression answered True here and
        # explain_local died on "only 0-dimensional arrays can be converted to
        # Python scalars" from float() of the per-class expected value.
        reason = _multi_output_linear_refusal(model)
        if reason is not None:
            return _declined("LinearShapExplainer.supports", reason)
        return True

    def explain_local(
        self,
        model,
        x,
        background=None,
        *,
        instance_id,
        subject_id,
        model_hash,
        data_hash,
        feature_names=None,
        **params,
    ):
        import shap

        if background is None:
            raise ValueError("LinearExplainer requires a background sample.")
        # One instance, checked before shap is built (see _one_instance).
        x = _one_instance(x, "LinearShapExplainer.explain_local")
        _check_width(x, _linear_width(model, background), "LinearShapExplainer.explain_local")
        multi_output = _multi_output_linear_refusal(model)
        if multi_output is not None:
            raise ValueError(f"LinearShapExplainer.explain_local: {multi_output}")
        explainer = shap.LinearExplainer(model, background)
        shap_values = explainer.shap_values(x)
        values = np.asarray(shap_values).flatten()
        names = feature_names or [f"f{i}" for i in range(values.shape[0])]

        # A single output whatever its shape (G2-R re-audit, 2026-12-01): a binary
        # RidgeClassifier has a 1-D coef_ and a shape-(1,) intercept_, so shap's
        # expected_value is a one-element array and float() of it died with "only
        # 0-dimensional arrays can be converted", after supports had said yes.
        ev = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
        if ev.size != 1:
            raise ValueError(
                f"LinearShapExplainer.explain_local: shap returned {ev.size} base values "
                f"for {type(model).__name__}, one per output, and this adapter explains a "
                f"single output. Explain each output with its own model, or use "
                f"KernelShapExplainer."
            )
        base_value = float(ev[0])
        unattributed = _unattributed(values, names)

        # The model's OWN output, not base + sum(values). The identity
        # base + sum(values) satisfies the SHAP local-accuracy axiom by
        # construction, so it agreed with the attributions no matter what they
        # were: an empty background produced base=nan and three nan values and
        # the "prediction" inherited the nan without a word, and a healthy run
        # could never have disagreed with its own attributions either, which is
        # what a local-accuracy check is FOR. Measuring it separately makes the
        # residual a real check.
        #
        # And read in the space the model's linear predictor is in, which is not
        # always log-odds (G2 audit, 2026-12-01): see _linear_output.
        measured, space = _linear_output(model, x)
        prediction_measured = math.isfinite(measured)
        identity = base_value + float(values.sum())
        residual = abs(measured - identity)

        out_params: dict[str, Any] = dict(params)
        out_params["unattributed_features"] = unattributed
        out_params["attributions_complete"] = not unattributed
        out_params["prediction_measured"] = prediction_measured
        out_params["base_value_measured"] = math.isfinite(base_value)
        out_params["local_accuracy_identity"] = identity
        # None, not 0.0: an unmeasurable prediction leaves local accuracy
        # UNCHECKED, and 0.0 there would read as a perfect agreement.
        out_params["local_accuracy_residual"] = residual if math.isfinite(residual) else None
        # And the residual is GRADED, not merely recorded. A number in params
        # that is compared with nothing is the same defect one step later: the
        # sibling adapter recorded an IG completeness residual of 1.0, a
        # prediction 100 percent unexplained, and nothing read it. Relative to
        # what has to be explained: the model's movement from the base value,
        # with no floor. A floor of 1.0 sat here and made the tolerance an
        # ABSOLUTE 1e-6 for every model whose output moves less than 1: a model
        # in a small unit that moved by 5e-7, all of it unattributed, was
        # graded True (the IG adapter removed the same floor on 2026-09-17,
        # see ig_adapter.completeness_scale). The closed form is exact, so the
        # only other allowance is float rounding at the size of the numbers
        # added up, which keeps a model that did not move from failing on its
        # last bit. Three states: True within tolerance, False outside it,
        # None when it could not be computed.
        scale = abs(measured - base_value) if prediction_measured else float("nan")
        magnitude = max(abs(measured), abs(base_value), float(np.abs(values).sum()))
        rounding = _LOCAL_ACCURACY_ROUNDING * magnitude
        local_accuracy_ok: bool | None
        if not all(math.isfinite(v) for v in (residual, scale, rounding)):
            local_accuracy_ok = None
        else:
            local_accuracy_ok = residual <= LOCAL_ACCURACY_TOL * scale + rounding
        out_params["local_accuracy_tol"] = LOCAL_ACCURACY_TOL
        # Published so a reader can recompute the verdict without this source.
        out_params["local_accuracy_scale"] = scale if math.isfinite(scale) else None
        out_params["local_accuracy_rounding"] = rounding if math.isfinite(rounding) else None
        out_params["local_accuracy_ok"] = local_accuracy_ok

        # ``units`` describes the space the ATTRIBUTIONS are in, and
        # LinearExplainer attributes in the model's margin space. Echoing back
        # whatever the caller asked for labelled a log-odds explanation
        # "probability": measured 2026-09-16, prediction -3.3766 (log-odds)
        # against a real predict_proba of 0.0330, under units='probability'.
        # The label now states the space the numbers are actually in, and the
        # request is preserved in params rather than silently honoured.
        #
        # THE MARGIN SPACE IS THE MODEL'S, NOT ALWAYS LOG-ODDS (G2 audit,
        # 2026-12-01). The label was the literal 'log-odds' for every model
        # supports() accepts. Measured: a LinearRegression explanation with
        # prediction 100.11, the target in its own units, was labelled log-odds;
        # a PoissonRegressor was labelled log-odds and its prediction read from
        # predict (the mean, 2.824) against an attribution sum in the log of the
        # mean (1.038), so local accuracy failed on a unit mismatch. The space is
        # now READ off the model by _linear_output: log-odds only where the
        # model's own probability is the logistic of its margin, 'raw' with the
        # space named in params['output_space'] otherwise.
        units = "log-odds" if space == "log-odds" else "raw"
        if space is None and _is_classifier(model):
            units = "log-odds"  # unverified; units_verified says so
        out_params["output_space"] = _LINEAR_SPACE_TEXT.get(space)
        out_params["units_verified"] = space is not None
        requested_units = params.get("units", units)
        if requested_units != units:
            shown = _LINEAR_SPACE_TEXT.get(space) or f"'{units}'"
            out_params["units_requested"] = requested_units
            out_params["units_note"] = (
                f"units '{requested_units}' was requested but LinearExplainer attributes "
                f"in the model's margin space ({shown}); the attributions, base_value and "
                f"prediction below are in that space and are labelled '{units}'."
            )
            warnings.warn(
                f"LinearShapExplainer: units '{requested_units}' was requested, but these "
                + (
                    "SHAP values are in the model's log-odds margin space. The explanation "
                    "is labelled 'log-odds'; converting it would not make the attributions "
                    "additive in probability space."
                    if units == "log-odds"
                    else f"SHAP values are in {shown}. The explanation is labelled '{units}'."
                ),
                UserWarning,
                stacklevel=2,
            )

        if unattributed:
            warnings.warn(
                "LinearShapExplainer: no SHAP value could be computed for "
                f"{', '.join(unattributed)}. Those contributions are NaN, not small, so "
                "the explanation is INCOMPLETE and any ranking by magnitude sorts them "
                "LAST rather than omitting them. See params['unattributed_features'].",
                UserWarning,
                stacklevel=2,
            )
        if not prediction_measured:
            warnings.warn(
                "LinearShapExplainer: the model could not be scored at this instance, so "
                "prediction is NaN and local accuracy is UNCHECKED. "
                "params['local_accuracy_residual'] is None, which is not a pass.",
                UserWarning,
                stacklevel=2,
            )
        elif local_accuracy_ok is None:
            warnings.warn(
                "LinearShapExplainer: the local accuracy residual could not be computed, "
                "so it is UNCHECKED. params['local_accuracy_ok'] is None, which is not a "
                "pass.",
                UserWarning,
                stacklevel=2,
            )
        elif local_accuracy_ok is False:
            warnings.warn(
                "LinearShapExplainer: the SHAP local accuracy axiom does not hold for "
                f"this explanation. base_value plus the attributions gives {identity:.6g} "
                f"while the model scores {measured:.6g} (residual {residual:.4g}, "
                f"tolerance {LOCAL_ACCURACY_TOL:.4g} relative). The attributions are not "
                "a faithful decomposition of this prediction.",
                UserWarning,
                stacklevel=2,
            )

        return Explanation(
            method="shap.LinearExplainer",
            instance_id=instance_id,
            subject_id=subject_id,
            model_hash=model_hash,
            data_hash=data_hash,
            base_value=base_value,
            prediction=measured,
            attributions=_build_attributions(values, names),
            units=units,
            params=out_params,
            library_versions={"shap": _shap_version()},
        )

    def explain_global(
        self,
        model,
        X,
        background=None,
        *,
        subject_id,
        model_hash,
        data_hash,
        feature_names=None,
        **params,
    ):
        out: list[Explanation] = []
        for i, x in enumerate(X):
            exp = self.explain_local(
                model,
                x,
                background,
                instance_id=f"{subject_id}#row-{i}",
                subject_id=subject_id,
                model_hash=model_hash,
                data_hash=data_hash,
                feature_names=feature_names,
                **params,
            )
            # Recorded, not left for to_db_row to guess 'local' from the per-row
            # instance_id (G2 audit, 2026-12-01).
            exp.scope = "global"
            out.append(exp)
        return out


#: Neighbourhood rows KernelSHAP's weighted regression needs per coefficient it
#: fits, the same ten-per-parameter floor LIME's surrogate is held to.
_KERNEL_SAMPLES_PER_FEATURE = 10


def _kernel_nsamples(nsamples: Any, n_features: int) -> Any:
    """``nsamples`` checked against what the regression needs, or 'auto'.

    G2 audit, 2026-12-01: ``nsamples=1`` on a 3-feature model returned
    [0.0762, 0.0, 0.0016] against the exact [0.0945, -0.0205, 0.0037], one
    feature reading exactly 0.0, with no warning. The floor is ten coalitions per
    feature plus one, or every coalition there is (``2**n - 2``, an exact
    enumeration) when that is fewer. 'auto' is shap's own ``2n + 2048``, raised
    to the floor where that is fewer (above about 255 features).
    """
    exhaustive = 2**n_features - 2 if n_features < 62 else float("inf")
    floor = int(min(_KERNEL_SAMPLES_PER_FEATURE * (n_features + 1), exhaustive))
    floor = max(floor, 1)
    if isinstance(nsamples, str) and nsamples == "auto":
        # 'auto' is resolved here, not left to shap (G2-R re-audit, 2026-12-01):
        # shap's 2n + 2048 falls under the floor above about 255 features (2,568
        # against 2,610 at 260), so the default call ran below the minimum this
        # adapter refuses from a caller. It is shap's count, raised to the floor.
        return int(max(2 * n_features + 2048, floor))
    whole = isinstance(nsamples, (int, np.integer)) and not isinstance(nsamples, (bool, np.bool_))
    if not whole or int(nsamples) < floor:
        raise ConfigurationError(
            f"KernelShapExplainer: nsamples must be 'auto' or a whole number of at least "
            f"{floor} for {n_features} feature(s) ({_KERNEL_SAMPLES_PER_FEATURE} coalitions "
            f"per feature, or every coalition when there are fewer), got {nsamples!r}. "
            f"Measured with nsamples=1: a feature whose exact SHAP value is -0.0205 came "
            f"back as exactly 0.0."
        )
    return int(nsamples)


def _refuse_feature_selection(params: dict[str, Any]) -> None:
    """Refuse a caller's l1_reg that would leave features unexplained.

    shap does not say which features its selection kept, so an unselected
    feature's 0.0 cannot be told from a measured 0.0 and cannot be reported as
    not measured. Only l1_reg False (or 0) is accepted.
    """
    if "l1_reg" not in params:
        return
    value = params["l1_reg"]
    if value is False or (
        isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0
    ):
        return
    raise ConfigurationError(
        f"KernelShapExplainer: l1_reg={value!r} asks shap to keep only some features, "
        f"and a feature it drops comes back as exactly 0.0 with no record of which ones "
        f"were dropped, so such a 0.0 looks the same as a measured one. This "
        f"adapter explains every feature (l1_reg=False); omit l1_reg."
    )


class KernelShapExplainer(Explainer):
    """KernelSHAP: model-agnostic, async-eligible.

    THE GENERATED BLOCK BELOW IS OUT OF DATE for explain_global. BGL5 A-xai-1
    (2026-09-27) closed a grade whose named test never called that method at all and
    pinned the per-row mapping, the caller's feature names and the refusal in
    tests/test_bgl5_xai_1.py, sabotage-checked, so "nothing in the suite holds it there"
    no longer describes it. That sentence is RENDERED by scripts/stamp_proof_status.py
    from src/vfairness/_proof_status.py and docs/capability-status.json, which this
    batch does not own: editing it here is reverted by the next stamp run and reported
    STALE by that script's own check pass (measured: 1 stale stamp at this line), which
    tests/test_beta_go_live_proof_ledger.py::test_no_docstring_stamp_is_stale asserts
    must be zero. The ledger regeneration is recorded as a hand-back.

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: kernel_shap. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """

    capabilities = ExplainerCapabilities(
        method="shap.KernelExplainer",
        supported_model_types=("blackbox", "tree", "linear", "deep"),
        is_async_eligible=True,
        requires_background=True,
        component_id="kernel_shap",
    )

    def __init__(self) -> None:
        try:
            import shap  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError("KernelShapExplainer requires `shap`.") from exc

    def supports(self, model: Any, model_type: str) -> bool:
        """Any model exposing a prediction function, which is what agnostic means.

        This was ``return callable(model)``, and NO sklearn estimator is callable:
        ``callable(RandomForestClassifier())`` is False. So KernelSHAP, the one
        explainer here that is model agnostic by construction, declined every sklearn
        model in the library, while LimeExplainer, DiceCounterfactualExplainer and
        AnchorsExplainer all accepted the same object. A wrong no is less dangerous
        than a wrong yes and it is still a wrong answer: it makes a capability that
        exists read as absent, and nothing in the package calls supports(), so
        nothing contradicted it.

        shap.KernelExplainer takes a prediction FUNCTION, so predict or
        predict_proba is the real precondition and being callable is only one way to
        satisfy it.

        G07 2026-09-30: that precondition now goes through
        ``prediction_fn_available``, because ``hasattr(model, "predict")`` is True
        for an UNFITTED estimator, and this returned True for
        ``RandomForestClassifier()`` while its own siblings TreeShapExplainer and
        LinearShapExplainer declined the same object. See that helper.

        P2 audit, 2026-11-29: that yes was still a wrong yes for a FITTED
        estimator, because ``explain_local`` handed the object itself to
        ``shap.KernelExplainer``, which needs a function: measured on a fitted
        random forest, supports True, then "TypeError: 'RandomForestClassifier'
        object is not callable" inside shap. The adapter now takes the estimator's
        own prediction function (see ``_kernel_prediction_fn``), so every model
        this answers True for is one ``explain_local`` can call.

        G2 audit, 2026-12-01: callable is not explainable when the output is text.
        A LinearSVC fitted on 'approved'/'denied' answered True and shap then died
        multiplying the label strings. Declined out loud now; see
        ``base._numeric_output_refusal``.
        """
        if not prediction_fn_available(model, where="KernelShapExplainer.supports"):
            return False
        reason = _numeric_output_refusal(model)
        if reason is not None:
            return _declined("KernelShapExplainer.supports", reason)
        # A classifier fitted on one outcome other than 1 has no positive class,
        # the rule TreeShapExplainer applies (G2-R re-audit, 2026-12-01): KernelSHAP
        # published P(class 0) = 1.0 as the explained prediction, disclosed only by
        # explained_class 0, where the tree adapter refuses the same forest.
        reason = _single_class_refusal(model)
        if reason is not None:
            return _declined("KernelShapExplainer.supports", reason)
        return True

    def explain_local(
        self,
        model,
        x,
        background=None,
        *,
        instance_id,
        subject_id,
        model_hash,
        data_hash,
        feature_names=None,
        **params,
    ):
        import shap

        if background is None:
            raise ValueError(
                "KernelExplainer requires a background sample (use shap.sample if large)."
            )
        refusal = _numeric_output_refusal(model)
        if refusal is not None:
            raise ValueError(f"KernelShapExplainer.explain_local: {refusal}")
        _refuse_single_class(model, "KernelShapExplainer.explain_local")
        # One instance, checked before shap is built (see _one_instance).
        x = _one_instance(x, "KernelShapExplainer.explain_local")
        nsamples = _kernel_nsamples(params.get("nsamples", "auto"), x.shape[1])
        _refuse_feature_selection(params)
        # One value per background column (leftovers wave, 2026-11-30). shap
        # itself happens to raise a bare IndexError for a width-1 instance
        # against a wider background today, where LinearExplainer broadcast the
        # value across every feature; the refusal is said here rather than left
        # to a library internal.
        bg_shape = np.shape(background)
        if len(bg_shape) == 2 and x.shape[1] != bg_shape[1]:
            raise ValueError(
                f"KernelShapExplainer.explain_local: x holds {x.shape[1]} value(s) but the "
                f"background has {bg_shape[1]} feature column(s). An attribution needs one "
                f"value per feature."
            )
        fn, fn_units = _kernel_prediction_fn(model)
        # A bare callable declares nothing: its output is read once, here, so a
        # lambda around a text classifier is refused with the reason rather than
        # inside shap (G2-R re-audit, 2026-12-01; see base._numeric_output_probe).
        # The function handed to shap is the probe's: an object array of real
        # numbers comes back as float64 (G2-R2 re-audit, 2026-12-01).
        fn = _numeric_output_probe(fn, background, "KernelShapExplainer.explain_local")
        explainer = shap.KernelExplainer(fn, background)
        # EVERY FEATURE IS EXPLAINED (G2 audit, 2026-12-01). shap's KernelExplainer
        # selects features by default (l1_reg 'num_features(10)', and 'auto' on
        # older releases), and a feature it does not select comes back as exactly
        # 0.0 while the selected ones absorb its mass. Measured on a 15-feature
        # linear model: five attributions exactly 0.0 against a closed form of
        # 1.80 .. 3.02, params {}, no warning: the LIME defect P2-18 fixed, here
        # unguarded. l1_reg=False fits every varying feature; a feature equal to
        # every background row still gets its exact 0.0, which is its true value.
        shap_values = explainer.shap_values(x, nsamples=nsamples, l1_reg=False)
        # Class-consistent selection (see _class_consistent).
        shap_values, base_value = _class_consistent(shap_values, explainer.expected_value)
        values = np.asarray(shap_values).flatten()
        names = feature_names or [f"f{i}" for i in range(values.shape[0])]
        out_params: dict[str, Any] = dict(params)
        # How the attributions were estimated, so a reader need not trust a default.
        out_params["l1_reg"] = False
        out_params["nsamples_used"] = nsamples
        if fn_units == "probability":
            out_params.update(_explained_class(model, explainer.expected_value))
        requested = params.get("units", "raw")
        units = requested if fn_units is None else fn_units
        if fn_units is not None and "units" in params and requested != fn_units:
            # Same rule as LinearShapExplainer: the label states the space the
            # numbers are in, and a different request is kept, not honoured.
            out_params["units_requested"] = requested
            out_params["units_note"] = (
                f"units '{requested}' was requested but the model was explained through "
                f"its own {'predict_proba' if fn_units == 'probability' else 'predict'}, "
                f"so the attributions are labelled '{fn_units}'."
            )
            warnings.warn(
                f"KernelShapExplainer: units '{requested}' was requested, but these SHAP "
                f"values attribute the model's own output, labelled '{fn_units}'.",
                UserWarning,
                stacklevel=2,
            )
        return Explanation(
            method="shap.KernelExplainer",
            instance_id=instance_id,
            subject_id=subject_id,
            model_hash=model_hash,
            data_hash=data_hash,
            base_value=base_value,
            prediction=float(base_value + values.sum()),
            attributions=_build_attributions(values, names),
            units=units,
            params=out_params,
            library_versions={"shap": _shap_version()},
        )

    def explain_global(
        self,
        model,
        X,
        background=None,
        *,
        subject_id,
        model_hash,
        data_hash,
        feature_names=None,
        **params,
    ):
        out: list[Explanation] = []
        for i, x in enumerate(X):
            exp = self.explain_local(
                model,
                x,
                background,
                instance_id=f"{subject_id}#row-{i}",
                subject_id=subject_id,
                model_hash=model_hash,
                data_hash=data_hash,
                feature_names=feature_names,
                **params,
            )
            # Recorded, not left for to_db_row to guess 'local' from the per-row
            # instance_id (G2 audit, 2026-12-01).
            exp.scope = "global"
            out.append(exp)
        return out


def _shap_version() -> str:
    try:
        import shap

        return shap.__version__
    except Exception:  # pragma: no cover
        return "unknown"
