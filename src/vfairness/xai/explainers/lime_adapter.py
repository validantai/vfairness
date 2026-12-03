"""
vfairness.xai.explainers.lime_adapter
=====================================

Adapter around the ``lime`` library (Ribeiro, Singh & Guestrin 2016)
that normalises a LIME tabular explanation into the ``Explanation``
contract. Phase 2 item #P2-02.

LIME fits a sparse linear surrogate to the model's behaviour in a local
neighbourhood of the instance. The router selects it for black-box
models, and as the downgrade target when the background is scarce or
out-of-distribution (KernelSHAP -> LIME with a wider kernel; see
``router.py``).

Every returned Explanation records:

* **fidelity**: the local surrogate R^2 (``lime``'s own ``exp.score``),
  i.e. how well the simple stand-in matched the real model locally.
* **stability**: the mean per-feature sigma of the attribution vector
  across repeated runs with different seeds
  (``diagnostics.attribution_stability``). Perturbation-based methods
  are seed-sensitive; this quantifies it.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Optional

import numpy as np

from ...evaluation.vfairness_metrics._validation import value_key
from ...exceptions import ConfigurationError
from ..diagnostics.stability import attribution_stability
from ..schemas import Attribution, Explanation
from .base import (
    Explainer,
    ExplainerCapabilities,
    _as_numbers,
    _declined,
    _model_outputs,
    _numeric_output_probe,
    _numeric_output_refusal,
    _OutputRefusedError,
    prediction_fn_available,
)

#: Spread a background column must carry, RELATIVE to that column's own
#: magnitude, before ``lime_tabular`` can be said to have varied it.
#:
#: Relative, and never an equality with zero. BGL5 A-xai-1, 2026-09-27: this test
#: was ``float(np.ptp(finite)) == 0.0``, and a background one part in 1e12 away
#: from constant is not exactly zero. Measured on 50 copies of one instance plus
#: a 1e-12 jitter, against a LogisticRegression whose prediction moves from
#: 0.9999996 to 6.3e-07 when feature 'c' flips sign:
#:     per-column peak-to-peak spread   4.0e-12 .. 5.3e-12
#:     per-column magnitude             1.32 .. 2.49
#:     spread relative to magnitude     1.6e-12 .. 3.3e-12
#: so the exact test answered "this background has spread", the refusal below did
#: not fire, every attribution came back at 1e-17 and
#: ``params['unperturbable_features']`` was ``[]``, which is the key a machine
#: reader is told to branch on POSITIVELY asserting that every feature was
#: measured. A healthy sample clears this floor by twelve orders of magnitude:
#: the same 300-row fixture measures 1.2 .. 2.4 relative spread.
_MIN_RELATIVE_SPREAD = 1e-9

#: Relative spread below which an attribution's MAGNITUDE is disclosed as
#: uninterpretable, even though the column was varied and the refusal above did
#: not fire.
#:
#: BGL6 F12, 2026-09-29. Raising :data:`_MIN_RELATIVE_SPREAD` from an exact
#: equality to 1e-9 moved the knife edge; it did not remove it, because the
#: DISCLOSURE had only two states. ``params['unperturbable_features']`` is a list:
#: a column is either in it (not measured) or absent from it, and absent is read
#: as measured. There was no third state for "varied, but by so little that the
#: number returned is not a statement about this feature". Measured on 50 copies of
#: one instance plus a 1e-8 jitter, three orders ABOVE the 1e-12 the BGL5 fix
#: pinned:
#:     per-column relative spread   1.8e-08 .. 4.5e-08   (clears 1e-9)
#: and against the LogisticRegression whose prediction moves 0.9999996 to 6.3e-07
#: when feature 'c' flips sign, every attribution came back at 1e-15 or below with
#: ``unperturbable_features == []`` and ZERO warnings; the global path over the same
#: background returned three explanations the same way. A reader was told every
#: feature was measured and handed four numbers that read as "no influence".
#:
#: What removes the knife edge is not a different number here: it is that the
#: measured spread is now PUBLISHED per column in
#: ``params['background_relative_spread']``, so no reader has to trust where this
#: floor sits. The floor only decides whether the warning fires, and it is placed
#: with four orders of margin on both sides: the failing background measures
#: 1.8e-08, and the healthy 300-row fixture measures 1.2 .. 2.4. A dataset that is
#: simply recorded in tiny units is NOT caught, because the test is relative: the
#: whole fixture scaled by 1e-12 still measures 2.4.
_MIN_INTERPRETABLE_RELATIVE_SPREAD = 1e-4


#: Neighbourhood rows the surrogate needs per parameter it fits (k weights and an
#: intercept): the usual ten-observations-per-parameter floor for a regression.
_SAMPLES_PER_PARAMETER = 10

#: The adapter's own default neighbourhood size, raised to the floor above when a
#: wide model needs more.
_DEFAULT_NUM_SAMPLES = 1000


def _check_lime_sizes(num_features: Any, num_samples: Any, n_features: int) -> tuple[int, int]:
    """``(k, num_samples)``: the features the surrogate fits and the rows it gets.

    P2 audit, 2026-11-29. ``num_samples=1`` gave lime ONE row, the instance
    itself: every attribution came back 0.0, the stability 0.0 ("perfectly
    stable"), the fidelity NaN and both disclosure lists empty, with no warning
    from this adapter. A floor of one row more than the surrogate's ``k + 1``
    parameters was tried first and is not enough: lime fits a ridge regression
    (alpha 1), and on 3 rows with ``num_features=1`` the shrinkage returned
    ``f1 = -0.002`` with stability 0.001 for a model driven by f0 and f2 (a
    20000-row run measures f0 0.155, f2 0.199), the same near-zero, near-stable
    non-answer one step up. The floor is therefore ten rows per fitted parameter,
    ``10 * (k + 1)``, published as ``params['min_num_samples']``; above it the
    remaining noise is what ``stability`` measures and publishes. The default is
    raised to that floor for a model wide enough to need it, so the default
    itself is never refused.

    ``num_features`` above the feature count is clamped, since lime can select no
    more features than exist, and the value used is published.
    """

    def _whole(value: Any) -> bool:
        return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))

    if num_features is None:
        k = n_features
    elif not _whole(num_features) or int(num_features) < 1:
        raise ConfigurationError(
            f"LimeExplainer: num_features must be a whole number of at least 1, got "
            f"{num_features!r}; with no feature selected there is no surrogate to read."
        )
    else:
        k = min(int(num_features), n_features)
    floor = _SAMPLES_PER_PARAMETER * (k + 1)
    if num_samples is None:
        return k, max(_DEFAULT_NUM_SAMPLES, floor)
    if not _whole(num_samples) or int(num_samples) < floor:
        raise ConfigurationError(
            f"LimeExplainer: num_samples must be a whole number of at least {floor} "
            f"({_SAMPLES_PER_PARAMETER} neighbourhood rows for each of the {k + 1} parameters "
            f"the surrogate fits: {k} weight(s) and an intercept), got {num_samples!r}. "
            f"Measured with num_samples=1: every attribution 0.0, stability 0.0 and "
            f"fidelity NaN, which reads as a perfectly stable finding of no influence."
        )
    return k, int(num_samples)


def _background_relative_spread(background: np.ndarray, names: list[str]) -> dict[str, float]:
    """Measured spread of each examined background column, relative to that
    column's own magnitude.

    The quantity both floors are compared against, returned so it can be published
    rather than only consulted. NaN for a column with no finite value at all: that
    is a could-not-check and must not be read as 0.0 spread, which is a measurement.

    Keyed on the same ``min(n_columns, n_names)`` columns
    :func:`_unperturbable_features` examines, so the two can never disagree about
    which columns were looked at.
    """
    if background.ndim != 2 or background.shape[0] == 0:
        return {}
    out: dict[str, float] = {}
    for j in range(min(background.shape[1], len(names))):
        col = background[:, j]
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            out[names[j]] = float("nan")
            continue
        # np.ptp, matching _unperturbable_features: max minus min is a subtraction
        # of two values really in the data, where an accumulated statistic is
        # exactly 0.0 only for some n and some values.
        spread = float(np.ptp(finite))
        magnitude = float(np.max(np.abs(finite)))
        out[names[j]] = spread / max(magnitude, np.finfo(float).tiny)
    return out


def _unperturbable_features(background: np.ndarray, names: list[str]) -> list[str]:
    """Feature names whose background column carries NO USABLE spread.

    ``lime_tabular`` builds the neighbourhood by scaling a normal draw with each
    column's standard deviation taken from the background, so a column with zero
    spread is never varied and the surrogate weight it comes back with is not a
    measurement of the model at all. Non-finite columns count as unperturbable
    for the same reason: a NaN scale perturbs nothing usable.

    "No usable spread" is judged RELATIVE to the column's own magnitude, so the
    answer does not depend on the units the feature is recorded in: a column
    living at 1e-12 with a spread of 5e-13 IS perturbable, and a column living at
    2.5 with a spread of 5e-12 is not.
    """
    if background.ndim != 2 or background.shape[0] == 0:
        return []
    out: list[str] = []
    for j in range(min(background.shape[1], len(names))):
        col = background[:, j]
        finite = col[np.isfinite(col)]
        # np.ptp, not a variance: max - min is a subtraction of two values that
        # are really in the data, where an accumulated sum is exactly 0.0 only
        # for some n and some values.
        if finite.size == 0:
            out.append(names[j])
            continue
        spread = float(np.ptp(finite))
        magnitude = float(np.max(np.abs(finite)))
        # An all-zero column has magnitude 0.0, and then this is `spread <= 0.0`,
        # which is the exact test, correctly, for the one case where exact is
        # what the data says.
        if spread <= _MIN_RELATIVE_SPREAD * max(magnitude, np.finfo(float).tiny):
            out.append(names[j])
    return out


class LimeExplainer(Explainer):
    """LIME tabular: local sparse-linear surrogate. Async-eligible.

    THE GENERATED BLOCK BELOW IS OUT OF DATE for explain_local and explain_global. BGL5
    A-xai-1 (2026-09-27) closed an all-zero explanation reported as fully measured, for
    a background whose spread is only numerical noise and pinned both in
    tests/test_bgl5_xai_1.py, sabotage-checked, so "nothing in the suite holds it there"
    no longer describes them. That sentence is RENDERED by scripts/stamp_proof_status.py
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

    Ledger row: lime. See docs/BETA_GO_LIVE_PLAN.md for the batch definitions.
    (end Beta Go-Live proof status)
    """

    capabilities = ExplainerCapabilities(
        method="lime",
        supported_model_types=("blackbox", "tree", "linear", "deep"),
        supports_local=True,
        supports_global=True,
        is_async_eligible=True,
        requires_background=True,  # needs training stats for the neighbourhood
        component_id="lime",
    )

    def __init__(self) -> None:
        try:
            import lime  # noqa: F401
            import lime.lime_tabular  # noqa: F401
        except ImportError as exc:  # pragma: no cover -- declared as extra
            raise ImportError(
                "vfairness.xai.explainers.LimeExplainer requires the optional `lime` "
                "extra: `pip install vfairness[xai]`."
            ) from exc

    def supports(self, model: Any, model_type: str) -> bool:
        """LIME is model agnostic: a usable prediction function is the whole test.

        G07 2026-09-30. This was ``callable(model) or hasattr(model, "predict") or
        hasattr(model, "predict_proba")``, and ``hasattr`` is True for an UNFITTED
        sklearn estimator, so it answered True for ``RandomForestClassifier()``.
        The fitted-ness half now lives in ``prediction_fn_available``; see the
        measurement there.

        G2 audit, 2026-12-01: a hard classifier with TEXT labels answered True and
        ``explain_local`` then ran lime in regression mode on the labels and died
        on "could not convert string to float: 'approved'". Declined out loud now;
        see ``base._numeric_output_refusal``. Numeric 0/1 hard classifiers are
        still accepted, and explained.
        """
        if not prediction_fn_available(model, where="LimeExplainer.supports"):
            return False
        reason = _numeric_output_refusal(model)
        if reason is not None:
            return _declined("LimeExplainer.supports", reason)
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
        mode: str | None = None,
        num_samples: int | None = None,
        num_features: int | None = None,
        kernel_width: float | None = None,
        stability_reruns: int = 5,
        target_class: Any = None,
        **params: Any,
    ) -> Explanation:
        """Explain one instance with a LIME surrogate.

        In classification mode the surrogate explains ONE declared class:
        ``target_class`` (a label in the model's ``classes_``, or a column index
        for a model without them), by default the positive class, column 1 of a
        two-column ``predict_proba``, which is the class the SHAP adapters here
        explain. A model with more than two classes must name it. The class is
        recorded in ``params['explained_class']``.

        A model without ``predict_proba`` (a hard classifier, a bare callable) is
        read in classification mode as returning the probability of class 1, or
        a 0/1 decision; an output outside [0, 1] is a class code, not a
        probability, and is refused. In regression mode a classifier is
        explained through ``predict()`` only when its classes are coded 0/1.
        """
        if background is None or len(background) == 0:
            raise ValueError(
                "LimeExplainer requires a background sample for the local neighbourhood. "
                "LIME tolerates a scarcer / more out-of-distribution background than "
                "KernelSHAP, but it cannot run with none."
            )
        # Text labels with no predict_proba leave lime nothing numeric to regress
        # on (G2 audit, 2026-12-01; see supports). Asked of what this run will
        # READ (G2-R2 re-audit, 2026-12-01): mode='regression' reads predict() even
        # of a classifier that has predict_proba, and its class codes are refused
        # as they are for a classifier without one.
        run_mode = mode or ("classification" if hasattr(model, "predict_proba") else "regression")
        refusal = _numeric_output_refusal(
            model,
            reads_predict=run_mode == "regression" or not hasattr(model, "predict_proba"),
        )
        if refusal is not None:
            raise ValueError(f"LimeExplainer.explain_local: {refusal}")
        x = np.asarray(x, dtype=float).flatten()
        n_features = x.shape[0]
        names = feature_names or [f"f{i}" for i in range(n_features)]

        # A feature LIME cannot perturb gets a surrogate weight of exactly 0.0,
        # and 0.0 is the strongest all-clear an attribution can give ("this
        # feature did not influence the decision"). Measured 2026-09-27 against
        # a LogisticRegression whose only live coefficient is on feature "c"
        # (5.80 against <= 0.06 on the rest), explaining the row with the
        # largest c: with a background that varies in c, LIME reported
        # c = 0.5508, the dominant attribution; with the SAME model, the same
        # row and c frozen in the background, it reported c = 0.0000 exactly,
        # while the model's prediction still moves from 1.000000 to 0.000001
        # when c flips sign. The zero is not a finding about the model, it is
        # the absence of a measurement, so it is named rather than left to read
        # as one. This is NOT the SHAP case in
        # tests/test_xai_degenerate_attribution.py: SHAP attributes a DEVIATION
        # from the background, where zero is the correct answer for an instance
        # equal to its own background, while LIME regresses on a sampled
        # neighbourhood that here does not exist.
        bg_arr = np.asarray(background, dtype=float)
        if bg_arr.ndim == 1:
            bg_arr = bg_arr.reshape(1, -1)
        unperturbable = _unperturbable_features(bg_arr, names)
        # Count the columns that were actually EXAMINED, not the names supplied.
        # BGL5 A-xai-1, 2026-09-27: _unperturbable_features only looks at
        # min(n_columns, n_names) columns, so `len(unperturbable) == len(names)`
        # is 4 == 5 for a caller who passes one name too many. Measured on an
        # EXACTLY constant 50-row 4-column background with
        # feature_names=['a','b','c','d','e']: before, the refusal was skipped and
        # an Explanation was returned with a warning only; now the same input
        # raises, as it does with four names.
        n_examined = min(bg_arr.shape[1], len(names)) if bg_arr.ndim == 2 else 0
        if n_examined and len(unperturbable) == n_examined:
            raise ValueError(
                "LimeExplainer COULD NOT MEASURE any attribution for "
                f"{instance_id!r}: none of the {n_examined} background column(s) has "
                f"any usable spread ({bg_arr.shape[0]} row(s) supplied), and LIME samples "
                "its neighbourhood from the background's per-feature scale, so every draw "
                "equals the instance and the surrogate has nothing to regress on. "
                "Measured on a 50-row background of one repeated row: every "
                "attribution came back exactly 0.0 with fidelity 0.0 and no warning, "
                "which reads as 'no feature influenced this decision'. Measured again "
                "on that background plus a 1e-12 jitter, which an exact spread test "
                "reads as varying: every attribution came back at 1e-17 with "
                "unperturbable_features == [], which asserts the opposite. Supply a "
                "background whose columns vary by more than "
                f"{_MIN_RELATIVE_SPREAD:.0e} of their own magnitude, or use a "
                "deviation-based explainer, which can answer this input."
            )
        if unperturbable:
            warnings.warn(
                f"LimeExplainer: {len(unperturbable)} of {n_examined} background "
                f"column(s) have no spread {unperturbable}, so LIME never varied them "
                "and the 0.0 contribution reported for each was NOT measured. See "
                "params['unperturbable_features'].",
                UserWarning,
                stacklevel=2,
            )

        # THE THIRD STATE, BGL6 F12, 2026-09-29. Everything above has two states:
        # a column is in unperturbable_features or it is not, and "not" is read as
        # measured. So a background sitting just above the refusal floor published
        # four attributions of 1e-15, unperturbable_features == [] and no warning,
        # for a model whose prediction moves 0.9999996 to 6.3e-07 when one of those
        # features flips sign. Measured relative spread on that background:
        # 1.8e-08 .. 4.5e-08, four orders above _MIN_RELATIVE_SPREAD.
        #
        # These columns WERE varied, so calling them unperturbable would be false.
        # What could not be measured is the MAGNITUDE: the window lime explored is
        # 1.8e-08 of the feature's own size, so a contribution near zero is a
        # could-not-check about that feature's influence, not a finding of none.
        # Published as its own list plus the measured numbers, so the verdict does
        # not depend on where the floor sits.
        spreads = _background_relative_spread(bg_arr, names)
        barely = [
            name
            for name in list(spreads)
            if name not in unperturbable
            and not (spreads[name] >= _MIN_INTERPRETABLE_RELATIVE_SPREAD)
        ]
        if barely:
            shown = ", ".join(f"{name}={spreads[name]:.1e}" for name in barely)
            warnings.warn(
                f"LimeExplainer: {len(barely)} of {n_examined} background column(s) vary "
                f"by less than {_MIN_INTERPRETABLE_RELATIVE_SPREAD:.0e} of their own "
                f"magnitude ({shown}), so lime explored a window that small around the "
                "instance. They WERE perturbed, so they are not in "
                "unperturbable_features, but the MAGNITUDE of the attribution reported "
                "for each is not a statement about that feature's influence: a "
                "contribution near zero here is a COULD NOT CHECK, not a finding of no "
                "influence. See params['barely_perturbable_features'] and "
                "params['background_relative_spread'].",
                UserWarning,
                stacklevel=2,
            )

        # num_samples None is the adapter default, 1000 or the floor if higher.
        k, num_samples = _check_lime_sizes(num_features, num_samples, n_features)
        predict_fn = self._predict_fn(model, run_mode)
        # A bare callable declares nothing; its output is read once, before lime
        # runs (G2-R re-audit, 2026-12-01; see base._numeric_output_probe), and lime
        # is handed the probe's function, which reads an object array of real
        # numbers as float64 (G2-R2 re-audit, 2026-12-01).
        predict_fn = _numeric_output_probe(predict_fn, bg_arr, "LimeExplainer.explain_local")
        seed = int(params.get("seed", 7))

        # ONE DECLARED CLASS, NOT EACH ROW'S ARGMAX (G2 audit, 2026-12-01). The
        # explained label was argmax of the model's output, so a row the model
        # scores P(y=1) = 0.0 was explained for class 0 and published as
        # prediction 0.94 with f0 +0.595, the same sign and scale as a row at
        # P(y=1) = 1.0 (prediction 0.998, f0 +0.729), and nothing in the
        # Explanation said which class either number was about; across a global
        # batch the class flipped from row to row in silence.
        target = (
            self._target(model, predict_fn, x, target_class)
            if run_mode == "classification"
            else None
        )

        vector, score, intercept, local_pred = self._run_once(
            np.asarray(background, dtype=float),
            x,
            names,
            run_mode,
            predict_fn,
            k,
            num_samples,
            kernel_width,
            seed,
            None if target is None else target["index"],
        )

        # Stability: rerun with perturbed seeds and measure the spread.
        reruns = [vector]
        for i in range(1, max(1, stability_reruns)):
            v, *_ = self._run_once(
                np.asarray(background, dtype=float),
                x,
                names,
                run_mode,
                predict_fn,
                k,
                num_samples,
                kernel_width,
                seed + i,
                None if target is None else target["index"],
            )
            reruns.append(v)

        # A FEATURE LIME DID NOT SELECT WAS NOT EXPLAINED (P2 audit, 2026-11-29).
        # With num_features below the feature count, lime fits its surrogate on the
        # k features it selects and says nothing about the rest, and this vector
        # used to be np.zeros with only those k written: measured with
        # num_features=1 on a model whose prediction moves 0.027 -> 0.899 when f2
        # flips sign, the row read f0 0.2211, f1 0.0, f2 0.0, f3 0.0 with both
        # disclosure lists empty, a published "f2 had no influence" for a feature
        # nobody measured. Unselected features are NaN, named in
        # params['unexplained_features'], and the stability is taken over the
        # selected ones only, so constant fill values cannot read as stability. A
        # selected feature that a rerun dropped counts as 0.0 in that rerun, which
        # can only make the reported spread larger, never smaller.
        selected = np.isfinite(vector)
        unexplained = [n for n, keep in zip(names, selected) if not keep]
        if unexplained:
            warnings.warn(
                f"LimeExplainer: num_features={k} of {n_features}, so lime did not select "
                f"{len(unexplained)} feature(s) {unexplained} and their contribution was "
                "NOT MEASURED. They are reported as NaN, not 0.0. See "
                "params['unexplained_features'].",
                UserWarning,
                stacklevel=2,
            )
        stability = attribution_stability(
            [np.nan_to_num(np.asarray(r)[selected], nan=0.0) for r in reruns]
        )

        return Explanation(
            method="lime",
            instance_id=instance_id,
            subject_id=subject_id,
            model_hash=model_hash,
            data_hash=data_hash,
            base_value=float(intercept),
            prediction=float(local_pred),
            attributions=[
                Attribution(feature=n, contribution=float(v)) for n, v in zip(names, vector)
            ],
            units=params.get("units", "raw"),
            fidelity=None if score is None else float(score),
            stability=float(stability),
            params={
                "surrogate": "sparse_linear",
                "mode": run_mode,
                # Which class prediction, base_value and every attribution are
                # about (classification mode), and why that one; None in
                # regression mode, where the model's own output is explained.
                # model_probability is the model's probability of that class at
                # this instance, beside the surrogate's prediction.
                "explained_class": None if target is None else target["label"],
                "explained_class_index": None if target is None else target["index"],
                "explained_class_source": None if target is None else target["source"],
                "model_probability": None if target is None else target["model_probability"],
                "num_samples": num_samples,
                "num_features": k,
                "min_num_samples": _SAMPLES_PER_PARAMETER * (k + 1),
                # Features lime did not select at num_features < n: NaN in the
                # attributions, not measured. Empty when every feature was fitted.
                "unexplained_features": unexplained,
                "kernel_width": kernel_width,
                "seed": seed,
                "stability_reruns": stability_reruns,
                # Explicit not-assessed list, empty when every feature was
                # perturbable. A machine reader branches on this key rather
                # than trying to tell a measured 0.0 from an unmeasured one.
                #
                # It is not the whole answer on its own: a column can be varied by
                # so little that the attribution's magnitude still means nothing,
                # and that is the SIBLING key below, not this one. Read both.
                # BGL6 F12, 2026-09-29.
                "unperturbable_features": unperturbable,
                # The third state: varied, but across a window too small for the
                # attribution's magnitude to be a statement about the feature. A
                # near-zero contribution for a name in this list is a
                # could-not-check, not a finding of no influence.
                "barely_perturbable_features": barely,
                # The measured numbers both lists are derived from, per examined
                # column, so nothing here depends on trusting where a floor sits.
                # NaN for a column with no finite value, which is a could-not-check
                # and not a spread of 0.0.
                "background_relative_spread": spreads,
            },
            library_versions={"lime": _lime_version()},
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
        out: list[Explanation] = []
        for i, row in enumerate(np.asarray(X)):
            exp = self.explain_local(
                model,
                row,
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

    # helpers
    @staticmethod
    def _target(
        model: Any, predict_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, target_class: Any
    ) -> dict[str, Any]:
        """The one class a classification run explains: its column, label and source.

        Default: the positive class, column 1 of a two-column output, which is
        the class ``shap_adapter._class_consistent`` explains. ``target_class``
        names another, as a label in the model's ``classes_`` (matched by
        value, so 1, 1.0 and "1" are one label) or, for a model without
        ``classes_``, as a column index. A model with more than two classes has
        no positive class to default to and must name one; a single column has
        no second class at all.
        """
        probs = np.asarray(predict_fn(x.reshape(1, -1)), dtype=float)
        n_cols = int(probs.shape[-1]) if probs.ndim == 2 else 1
        declared = _model_outputs(model).classes if hasattr(model, "predict_proba") else (0, 1)
        classes = tuple(declared) if declared is not None and len(declared) == n_cols else None
        if n_cols < 2:
            raise ValueError(
                f"LimeExplainer: the model's probability output has {n_cols} column(s), so "
                f"there is no second class and no class whose probability could move. A "
                f"model fitted on one outcome cannot be explained in classification mode."
            )
        if target_class is None:
            if n_cols != 2:
                raise ConfigurationError(
                    f"LimeExplainer: the model has {n_cols} classes"
                    + (f" {list(classes)}" if classes else "")
                    + ", so there is no positive class to explain by default. Pass "
                    "target_class= the class whose probability the attributions should "
                    "explain; explaining each row's own predicted class would mix classes "
                    "across rows without saying so."
                )
            index, source = 1, "default: the positive class, column 1 of predict_proba"
        else:
            index = -1
            if classes is not None:
                wanted = value_key(target_class)
                matches = [i for i, c in enumerate(classes) if value_key(c) == wanted]
                index = matches[0] if matches else -1
            elif isinstance(target_class, (int, np.integer)) and not isinstance(
                target_class, (bool, np.bool_)
            ):
                index = int(target_class) if 0 <= int(target_class) < n_cols else -1
            if index < 0:
                raise ConfigurationError(
                    f"LimeExplainer: target_class={target_class!r} is not one of the model's "
                    f"classes ({list(classes) if classes else f'columns 0..{n_cols - 1}'})."
                )
            source = "target_class"
        label = classes[index] if classes is not None else index
        if isinstance(label, np.generic):
            label = label.item()
        return {
            "index": index,
            "label": label,
            "source": source,
            "model_probability": float(probs.reshape(-1)[index]),
        }

    @staticmethod
    def _predict_fn(model: Any, run_mode: str) -> Callable[[np.ndarray], np.ndarray]:
        if run_mode == "classification":
            if hasattr(model, "predict_proba"):
                return model.predict_proba

            # Wrap a hard classifier / callable into a 2-col proba. Its output IS
            # read as the probability of class 1 (a 0/1 decision is one), so a
            # value outside [0, 1] is refused here, on every call lime makes, not
            # only on the rows a probe sampled (G2-R2 re-audit, 2026-12-01): a
            # callable around a LinearSVC coded 1/2 was wrapped as [1 - 2, 2] and
            # published explained_class 1 with model_probability 2.0, per row of a
            # global batch as well.
            def _proba(arr: np.ndarray) -> np.ndarray:
                raw = np.asarray(model(arr) if callable(model) else model.predict(arr)).reshape(-1)
                read = _as_numbers(raw)
                if read is None:
                    return raw  # not numbers: the output probe says so, by name
                vals = read.astype(float)
                outside = vals[~((vals >= 0.0) & (vals <= 1.0))]
                if outside.size:
                    shown = ", ".join(repr(float(v)) for v in outside[:3])
                    raise _OutputRefusedError(
                        "LimeExplainer.explain_local: classification mode reads this "
                        "model's output as the probability of class 1, and it returned "
                        f"{shown}, which is not a probability: a class code or a score. "
                        "Pass a function returning P(class 1) or 0/1 decisions, a model "
                        "exposing predict_proba, or mode='regression' to explain the "
                        "output as a number."
                    )
                return np.column_stack([1 - vals, vals])

            return _proba
        if hasattr(model, "predict"):
            return lambda arr: np.asarray(model.predict(arr)).reshape(-1)
        return lambda arr: np.asarray(model(arr)).reshape(-1)

    def _run_once(
        self,
        background,
        x,
        names,
        run_mode,
        predict_fn,
        k,
        num_samples,
        kernel_width,
        seed,
        label=None,
        # score is Optional[float] BY DESIGN: a surrogate R^2 of 0.0 means the
        # stand-in explained none of the model, so it may never stand in for
        # "lime reported no score". The annotation said float while the body
        # returned None, which mypy caught only once the refusal landed.
    ) -> tuple[np.ndarray, Optional[float], float, float]:
        import lime.lime_tabular

        explainer = lime.lime_tabular.LimeTabularExplainer(
            background,
            feature_names=names,
            mode=run_mode,
            discretize_continuous=True,
            kernel_width=kernel_width,
            random_state=seed,
        )
        if run_mode == "classification":
            # The declared class from _target, never this row's argmax.
            if label is None:
                raise ValueError(
                    "LimeExplainer: classification mode needs a declared class to explain."
                )
            label = int(label)
            exp = explainer.explain_instance(
                x,
                predict_fn,
                labels=(label,),
                num_features=k,
                num_samples=num_samples,
            )
            key = label
        else:
            exp = explainer.explain_instance(
                x,
                predict_fn,
                num_features=k,
                num_samples=num_samples,
            )
            # lime keeps the regression weights under ``local_exp[dummy_label]``
            # (== 1) and OVERWRITES ``local_exp[0]`` with the NEGATED copy
            # (lime_tabular.py: `local_exp[0] = [(i, -1 * j) for i, j in
            # local_exp[1]]`). Reassigning an existing key preserves insertion
            # order, so `next(iter(exp.as_map()))` deterministically picked 0,
            # the negated copy, and EVERY attribution came back with its sign
            # inverted: a feature that drove the prediction up was reported as
            # driving it down, and base_value + sum(attributions) no longer
            # approached the reported prediction. lime's own as_list()/HTML use
            # dummy_label, so the adapter disagreed with lime about the sign of
            # every feature. Regression is the DEFAULT run_mode for any model
            # without predict_proba, including a classifier served as a bare
            # callable, so the inversion was total, not intermittent.
            key = getattr(exp, "dummy_label", 1)

        amap = exp.as_map()
        pairs = amap.get(key, next(iter(amap.values())))
        # NaN, not zeros: a feature lime did not select has no weight, and 0.0 is
        # a weight (see the unexplained_features note in explain_local).
        vector = np.full(x.shape[0], np.nan)
        for idx, weight in pairs:
            vector[int(idx)] = float(weight)
        # fidelity/base_value are MEASUREMENTS or they are nothing. A surrogate
        # R^2 of 0.0 means "the stand-in explained none of the model", and an
        # intercept of 0.0 is a base value on the output scale: neither may
        # stand in for "lime reported none". Explanation.fidelity is Optional,
        # so None says could-not-check there; base_value is a float, so NaN does.
        # A NaN score is the same could-not-check and gets the same None: the
        # audit of 2026-11-29 measured fidelity nan (a float) on a run whose R^2
        # was undefined, beside this module's own None convention.
        _score = getattr(exp, "score", None)
        score = None if _score is None or not np.isfinite(float(_score)) else float(_score)
        intercept = (
            float(exp.intercept.get(key, list(exp.intercept.values())[0]))
            if getattr(exp, "intercept", None)
            else float("nan")
        )
        local_pred = float(np.asarray(getattr(exp, "local_pred", [intercept])).reshape(-1)[0])
        return vector, score, intercept, local_pred


def _lime_version() -> str:
    try:
        import lime

        return getattr(lime, "__version__", "unknown")
    except Exception:  # pragma: no cover
        return "unknown"
