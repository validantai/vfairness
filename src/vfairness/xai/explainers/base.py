"""
vfairness.xai.explainers.base
=============================

ABC for explainer adapters. Each concrete adapter wraps one underlying
library (shap, lime, dice) and normalises its native output into the
``Explanation`` contract from ``vfairness.xai.schemas``.

Concrete adapters MUST:
* implement ``supports(model, model_type)``. NOTE: no dispatch path calls
  it today (see ``Explainer.supports``); it is a pre-flight check for a
  caller holding the model object, not the router's selection step.
* implement ``explain_local()`` and ``explain_global()`` returning
  ``Explanation`` / ``list[Explanation]`` respectively.
* record their library version in ``library_versions`` on every
  returned Explanation, so the AuditArtifact can replay byte-stably.

The base class does NOT import shap, lime or dice; concrete adapters
declare those as optional extras. This keeps a base install lightweight
and lets the package fall back gracefully when an adapter is missing.
"""

from __future__ import annotations

import numbers
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Optional, SupportsFloat, Tuple, cast

import numpy as np

from ..schemas import ExplainerMethod, Explanation, ModelType


def prediction_fn_available(
    model: Any,
    *,
    where: str,
    accept_predict_proba: bool = True,
) -> bool:
    """Whether *model* can be called as a prediction function RIGHT NOW.

    The shared precondition of every model-agnostic adapter here (KernelSHAP,
    LIME, DiCE, Anchors), decided in ONE place because each of the four
    answered it with its own copy of ``callable(model) or hasattr(model,
    "predict")`` and every copy was wrong in the same direction.

    ``hasattr(model, "predict")`` is TRUE FOR AN UNFITTED sklearn estimator:
    the method exists, and calling it raises. Measured 2026-09-30, before this
    helper existed::

        KernelShapExplainer().supports(RandomForestClassifier(), "blackbox")  -> True
        LimeExplainer().supports(RandomForestClassifier(), "blackbox")        -> True
        DiceCounterfactualExplainer().supports(...)                           -> True
        AnchorsExplainer().supports(...)                                      -> True

    and the ``explain_local`` that followed on the same object died inside shap
    with "Provided model function fails when applied to the provided data set"
    and ``TypeError: 'RandomForestClassifier' object is not callable``: the
    failure-far-from-the-cause that the sibling ``TreeShapExplainer.supports``
    fix in this package was written against. True is the DANGEROUS direction
    for this predicate, because the base class documents ``supports`` as the
    guard a caller runs BEFORE explaining. ``TreeShapExplainer`` and
    ``LinearShapExplainer`` already declined an unfitted model, as a side
    effect of needing ``estimators_`` / ``coef_``, so the four agnostic
    adapters disagreed with their own siblings in the same file.

    Fitted-ness is read off the sklearn convention that a fitted estimator
    carries at least one public attribute ending in a single underscore, which
    is the rule ``sklearn.utils.validation.check_is_fitted`` itself uses. No
    import is needed, so this stays as cheap as the base class asks, and ONLY
    an object that declares itself an estimator (both ``get_params`` and
    ``fit``) is judged that way: a plain callable, a bound ``predict_proba``,
    an xgboost booster or a custom predictor has no ``get_params`` and reaches
    the same answer as before.

    A False for an unfitted estimator is a determination, not a
    could-not-check, and it is still SAID OUT LOUD, because a bare False is
    indistinguishable from "your model is the wrong kind" and only one of those
    is something the caller can fix. Same reasoning as
    ``IntegratedGradientsExplainer.supports`` on a missing torch.

    P2 audit, 2026-11-29: the attribute test above is only HALF of what
    ``check_is_fitted`` does, and the half it skipped is the one a fitted
    ``Pipeline`` answers through. A pipeline keeps its fitted state in its steps
    (its own ``__dict__`` is ``steps``, ``memory``, ``verbose``,
    ``transform_input``) and declares it with ``__sklearn_is_fitted__``. Measured
    on ``make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)``: this
    returned False with the warning "carries no fitted state", and all four
    adapters' ``supports`` said no, while ``check_is_fitted`` passed and LIME,
    DiCE and Anchors each explained the same object. So sklearn's own
    ``check_is_fitted`` now decides, imported only for an object that declares
    itself an estimator; the attribute rule stays as the fallback for an
    environment without scikit-learn, where it is the same test.
    """
    has_interface = callable(model) or hasattr(model, "predict")
    if accept_predict_proba:
        has_interface = has_interface or hasattr(model, "predict_proba")
    if not has_interface:
        return False
    if hasattr(model, "get_params") and hasattr(model, "fit"):
        if not _is_fitted(model):
            warnings.warn(
                f"{where}: {type(model).__name__} exposes a prediction method but carries "
                f"no fitted state (sklearn's check_is_fitted refuses it), so it CANNOT be "
                f"called as a prediction function yet and this adapter cannot explain it. "
                f"Returning False. This is a not-fitted-yet, not a wrong kind of model: "
                f"fit it and ask again.",
                UserWarning,
                stacklevel=3,
            )
            return False
    return True


def _is_fitted(model: Any) -> bool:
    """sklearn's own fitted-ness verdict for *model*, or its attribute rule.

    ``check_is_fitted`` consults ``__sklearn_is_fitted__`` first (how a Pipeline
    answers) and then the trailing-underscore attributes. Without scikit-learn
    installed only the second half can be asked, and an object outside sklearn's
    protocol that makes check_is_fitted raise anything but NotFittedError gets the
    same attribute rule rather than a crash in a cheap pre-flight check.
    """
    try:
        from sklearn.exceptions import NotFittedError
        from sklearn.utils.validation import check_is_fitted
    except ImportError:  # pragma: no cover (sklearn ships with every xai extra)
        pass
    else:
        try:
            check_is_fitted(model)
        except NotFittedError:
            return False
        except Exception:  # noqa: BLE001 (not sklearn's protocol: use the attribute rule)
            pass
        else:
            return True
    state = getattr(model, "__dict__", None) or {}
    return any(k.endswith("_") and not k.startswith("__") for k in state)


@dataclass(frozen=True)
class _ModelOutputs:
    """What a model's prediction functions return, read off the object uncalled.

    G2 audit, 2026-12-01. ``prediction_fn_available`` answers "can this be
    called", and every agnostic adapter treated that as "can this be
    explained". It cannot answer the second question, because the adapters
    differ in what they need the output to BE: Anchors casts it to an integer
    class, DiCE's sklearn backend calls ``predict_proba``, KernelSHAP and LIME
    regress on it as numbers. Measured, each saying yes and then failing or
    fabricating: Anchors on a LinearRegression published output 2.7 as class
    '2'; DiCE accepted LinearSVC and died on the missing predict_proba; LIME
    and KernelSHAP accepted a LinearSVC with text labels and died converting
    'approved' to a number. This record is the shared reading those
    ``supports`` answers are built from.

    ``kind`` is "classifier" (the object carries ``classes_`` or declares
    itself one), "regressor" (sklearn's ``is_regressor``) or "unknown" (a bare
    callable, a booster), and an unknown kind is never refused on the strength
    of this record alone.
    """

    kind: str
    classes: Optional[Tuple[Any, ...]]
    has_proba: bool

    @property
    def text_labels(self) -> bool:
        """True when the classifier's labels are not numbers ('approved', 'denied')."""
        if not self.classes:
            return False
        return not all(isinstance(c, (numbers.Number, np.number, np.bool_)) for c in self.classes)


def _model_outputs(model: Any) -> _ModelOutputs:
    """Read :class:`_ModelOutputs` off *model* without calling it."""
    classes: Optional[Tuple[Any, ...]] = None
    try:
        raw = getattr(model, "classes_", None)
    except Exception:  # noqa: BLE001 (a property that raises reads as "not declared")
        raw = None
    if raw is not None:
        try:
            classes = tuple(np.asarray(raw).reshape(-1).tolist())
        except Exception:  # noqa: BLE001
            classes = None
    kind = "unknown"
    if classes is not None:
        kind = "classifier"
    else:
        try:
            from sklearn.base import is_classifier, is_regressor

            if is_classifier(model):
                kind = "classifier"
            elif is_regressor(model):
                kind = "regressor"
        except Exception:  # noqa: BLE001 (outside sklearn's protocol: unknown)
            kind = "unknown"
    try:
        has_proba = hasattr(model, "predict_proba")
    except Exception:  # noqa: BLE001
        has_proba = False
    return _ModelOutputs(kind=kind, classes=classes, has_proba=has_proba)


def _numeric_output_refusal(model: Any, *, reads_predict: Optional[bool] = None) -> Optional[str]:
    """Why a model's output cannot be regressed on as numbers, or None.

    KernelSHAP and LIME explain a numeric output: predict_proba when the model
    has it, otherwise predict. A classifier WITHOUT predict_proba whose labels
    are text hands them strings, and both died inside their library (shap:
    "ufunc 'multiply' did not contain a loop", lime: "could not convert string
    to float: 'approved'") after ``supports`` had said yes.

    G2-R re-audit, 2026-12-01: numbers are not enough either. A hard classifier's
    output is a class CODE, and attributions to a code measure the coding: the
    same three-class LinearSVC fitted on {0, 1, 2} and on a relabelling of it
    gave LIME predictions 1.679 and 1.554 and different attributions for every
    feature, and KernelSHAP 2.0 and 1.0; LIME in classification mode read labels
    1/2 as columns (0, 1) and published model_probability 2.0. Only a 0/1 coding
    is invariant (its output IS the indicator of class 1, the class every adapter
    here explains), so a classifier without predict_proba is accepted only when
    its classes are exactly 0 and 1.

    ``reads_predict`` says whether the adapter will read ``predict()`` rather
    than ``predict_proba``; by default, exactly when the model has no
    predict_proba. G2-R2 re-audit, 2026-12-01: LIME with ``mode='regression'``
    reads ``predict()`` of a classifier that HAS predict_proba, and the class
    codes were explained: a LogisticRegression fitted on labels 1/2 and on the
    same data relabelled 5/9 gave attributions [0.215, -0.110, 0.044] and
    [0.860, -0.441, 0.177], four times each other, so that case is refused too.
    """
    out = _model_outputs(model)
    reads = (not out.has_proba) if reads_predict is None else bool(reads_predict)
    if out.kind != "classifier" or not reads:
        return None
    what = (
        "a classifier without predict_proba"
        if not out.has_proba
        else "a classifier explained through predict() (mode='regression')"
    )
    remedy = (
        "pass a model exposing predict_proba"
        if not out.has_proba
        else "explain it in classification mode, which reads predict_proba"
    )
    if out.text_labels:
        shown = ", ".join(repr(c) for c in (out.classes or ())[:3])
        return (
            f"{type(model).__name__} is {what} whose labels are text ({shown}), so its "
            f"output is a string and there is no number to attribute. Encode the labels "
            f"as 0/1, or {remedy}."
        )
    if out.classes is not None:
        codes = sorted({_class_code(c) for c in out.classes}, key=str)
        if codes != [0.0, 1.0]:
            shown = ", ".join(
                repr(c.item() if isinstance(c, np.generic) else c) for c in out.classes[:4]
            )
            return (
                f"{type(model).__name__} is {what} whose classes are coded "
                f"{shown}{', ...' if len(out.classes) > 4 else ''}, so its output is a class "
                f"code and attributions to it would change with how the classes are "
                f"numbered, not with the model. Only a 0/1 coding is explained (its output is "
                f"the indicator of class 1): refit with labels 0/1 for a two-class model, or "
                f"{remedy}."
            )
    return None


def _class_code(value: Any) -> Any:
    """A class label as a number when it is one (True is 1.0), else the label itself."""
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (numbers.Number, np.number)):
        return float(cast(SupportsFloat, value))
    return value


class _OutputRefusedError(ValueError):
    """An adapter's own refusal of a prediction output, raised from inside its wrapper.

    :func:`_numeric_output_probe` reports any other exception as the prediction
    function's own error; this one is already the reason and passes through.
    """


def _as_numbers(output: Any) -> Optional[np.ndarray]:
    """A prediction output as a numeric array, or None when it is not numbers.

    G2-R2 re-audit, 2026-12-01: the test was the dtype alone, so an object-dtype
    array of float probabilities, which lime explains exactly as its float64
    copy (prediction 0.5843, attributions [0.2105, -0.0944, 0.0252] either way),
    was refused as "not numbers". The rule is now positive: every element a real
    number. Such an array is returned as float64, because shap cannot read the
    object form ("'float' object has no attribute 'shape'").
    """
    arr = np.asarray(output)
    if arr.dtype.kind in "biuf":
        return arr
    if arr.dtype.kind != "O":
        return None
    flat = arr.reshape(-1)
    if not all(isinstance(v, (numbers.Real, np.number, np.bool_)) for v in flat):
        return None
    return arr.astype(float)


def _numeric_output_probe(fn: Any, background: Any, where: str) -> Callable[[Any], Any]:
    """Refuse, before the library runs, a prediction function whose output is not numbers.

    A model that declares nothing (a bare callable, a lambda around a text
    classifier) passes ``supports``, which reads the object uncalled, and shap
    then died multiplying label strings ("ufunc 'multiply' did not contain a
    loop", G2-R re-audit, 2026-12-01). One call on a few background rows tells,
    and the reason is said here. A callable returning integer class codes cannot
    be told from a regressor's integer output this way; that limit is stated in
    the adapters' docstrings.

    Returns the function to hand the library: *fn*, its output read as a float
    array when that output is an object array of real numbers (see
    :func:`_as_numbers`). A function that raises on the background is reported
    here with its own error (G2-R2 re-audit, 2026-12-01): the probe used to
    swallow it, and shap then said only "Provided model function fails when
    applied to the provided data set".
    """

    def _numbers_out(arr: Any) -> Any:
        out = fn(arr)
        read = _as_numbers(out)
        return out if read is None else read

    try:
        rows = np.asarray(background)[:5]
    except Exception:  # noqa: BLE001 (an unreadable background is the caller's to see)
        return _numbers_out
    try:
        out = fn(rows)
    except _OutputRefusedError:
        raise
    except Exception as exc:  # noqa: BLE001 (re-raised with the function's own error)
        raise ValueError(
            f"{where}: the prediction function raised {type(exc).__name__}: {exc} when "
            f"called on {len(rows)} background row(s), so nothing could be explained."
        ) from exc
    if _as_numbers(out) is None:
        shown = ", ".join(repr(v) for v in np.asarray(out).reshape(-1)[:3].tolist())
        raise ValueError(
            f"{where}: the prediction function returned {shown} ({np.asarray(out).dtype}), "
            f"not numbers, so there is nothing to attribute. Pass a function returning "
            f"probabilities or 0/1 decisions, or encode the labels as numbers."
        )
    return _numbers_out


def _declined(where: str, reason: str) -> bool:
    """Answer ``supports`` False OUT LOUD, as ``prediction_fn_available`` does.

    A bare False cannot tell "wrong kind of model" from "this model, as given,
    cannot be explained by this adapter", and only the reason lets a caller act.
    """
    warnings.warn(f"{where}: {reason} Returning False.", UserWarning, stacklevel=3)
    return False


@dataclass(frozen=True)
class ExplainerCapabilities:
    """Describes what an adapter can handle.

    Two fields are load-bearing. ``route_explainer`` resolves
    ``component_id`` through the registry (``router._component_id_for``),
    so the catalogue id on a RouteDecision comes from the adapter that
    will run the job, and ``method`` is checked there against the key the
    adapter is registered under.

    The rest are DESCRIPTIVE metadata: ``supported_model_types``,
    ``supports_local``, ``supports_global``, ``is_async_eligible`` and
    ``requires_background`` document the adapter and no dispatch path
    consults them. The router does NOT pick from them and cannot: five
    adapters declare ``tree``, the dataclass carries no priority, and both
    KernelSHAP and LIME declare ``requires_background=True``, so neither
    the primary nor the background downgrade is derivable here. The
    preference order lives in ``router.py``. Changing a descriptive field
    documents the adapter; it does not change which adapter runs.
    """

    method: ExplainerMethod
    supported_model_types: tuple[ModelType, ...]
    supports_local: bool = True
    supports_global: bool = True
    is_async_eligible: bool = False
    requires_background: bool = False
    component_id: str = ""  # natural id in catalog_algorithmic_components


class Explainer(ABC):
    """Abstract base for one explainer adapter."""

    capabilities: ExplainerCapabilities

    @abstractmethod
    def supports(self, model: Any, model_type: ModelType) -> bool:
        """Return True if this adapter can explain *model* on its own.

        Implementations should be cheap (e.g. ``isinstance``).

        NOT WIRED: nothing in ``vfairness`` calls this. ``route_explainer``
        selects on ``model_type`` alone and never sees the model object;
        ``worker.runner`` resolves the routed method through
        ``get_explainer`` without consulting this method (its execute step
        is still a stub). An adapter answering False is therefore never
        filtered out by the package: call it yourself before
        ``explain_local`` / ``explain_global`` if you need that guard.
        """

    @abstractmethod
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
        **params: Any,
    ) -> Explanation:
        """Return a per-instance Explanation."""

    @abstractmethod
    def explain_global(
        self,
        model: Any,
        X: np.ndarray,
        background: np.ndarray | None = None,
        *,
        subject_id: str,
        model_hash: str,
        data_hash: str,
        **params: Any,
    ) -> list[Explanation]:
        """Return one Explanation per row in X."""
