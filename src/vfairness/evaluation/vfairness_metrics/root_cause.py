"""Why does a model err more for one group? Variance, model class or noise (G-29).

Chen, Johansson and Sontag (NeurIPS 2018) split a gap in error between groups
into three parts with different remedies:

* **variance**: the gap a model of this class would lose with more training
  data. Read from per-group learning curves: the audited model class is refit
  on growing shares of the training rows and each group's held-out error is
  fitted as ``error(n) = floor + a * n ** -exponent``; the part is the observed
  gap minus the gap between the two floors. Remedy: collect data.
* **model class**: the gap between the audited class's floors that a more
  flexible class (default gradient-boosted trees) does not have. Read from the
  same learning curves of the flexible class. Remedy: change the model.
* **noise**: the gap between the flexible class's floors, which no model on
  these features removes. Remedy: collect features that predict the outcome
  for this group (or audit its labels, which the data alone cannot separate).

The three parts add up to the observed gap. Each carries a bootstrap interval
over the held-out rows (the fitted models are fixed; their seed-to-seed spread
is averaged and reported separately); a share of the gap is given only when
the gap's own interval excludes zero. Following Cooper et al. (AAAI 2024), the
gap's spread across retrained seeds is reported too: a gap whose sign changes
between seeds is not a stable property of the model class.

:func:`disparity_root_cause` returns, per compared group, the three parts with
intervals, the dominant part and its remedy family (``collect_data``,
``change_model``, ``collect_features``) with the diagnosis class of the remedy
map (``data_collection``, ``model_or_threshold``, ``measurement_repair``).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ._refit import _bootstrap_indices, _make_learner, _prepare_frame, _stratified_split

STATUS_MEASURED = "measured"
STATUS_COULD_NOT_CHECK = "could_not_check"

#: Part to remedy family and to the remedy map's diagnosis class.
REMEDY = {
    "variance": ("collect_data", "data_collection"),
    "model_class": ("change_model", "model_or_threshold"),
    "noise": ("collect_features", "measurement_repair"),
}

ERRORS = {
    "error_rate": "share of decisions that disagree with the recorded label",
    "fnr": "share of favourable labels decided unfavourable (false negative rate)",
    "fpr": "share of unfavourable labels decided favourable (false positive rate)",
}

LIMITS = [
    "The noise part is what the flexible model class leaves; if that class is also "
    "too simple for the group, part of the model-class gap is read as noise.",
    "Learning curves are extrapolated with a fixed exponent; the variance part is an "
    "estimate of what more data of the same kind would close, not a promise.",
    "Missing features and noisier labels for a group look the same in the data; the "
    "noise part points at both.",
    "Errors are measured against the recorded labels: if the labels carry past "
    "decisions, an error gap may be a label gap.",
]


def _rows_for(error: str, y: np.ndarray) -> np.ndarray:
    if error == "fnr":
        return y == 1
    if error == "fpr":
        return y == 0
    return np.ones(len(y), dtype=bool)


def _floor(n: np.ndarray, err: np.ndarray, exponent: float) -> Tuple[float, float]:
    """``(floor, a)`` of ``err = floor + a * n ** -exponent`` with ``a >= 0``."""
    from scipy.optimize import nnls

    x = np.asarray(n, dtype=float) ** -exponent
    A = np.column_stack([np.ones_like(x), x])
    ok = np.isfinite(err)
    if ok.sum() < 2:
        return float("nan"), float("nan")
    # nnls keeps both terms non-negative: an error floor below zero is not a rate,
    # and an error that falls as data is removed has no variance part to read.
    coef, _res = nnls(A[ok], np.asarray(err, dtype=float)[ok])
    return float(coef[0]), float(coef[1])


def _refuse(reason: str, **extra: Any) -> Dict[str, Any]:
    out = {"status": STATUS_COULD_NOT_CHECK, "reason": reason, "limits": list(LIMITS)}
    out.update(extra)
    return out


def disparity_root_cause(
    df: pd.DataFrame,
    *,
    label: str,
    protected_attribute: str,
    features: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    estimator: Any = None,
    train: Optional[Callable[..., Any]] = None,
    flexible_estimator: Any = None,
    flexible_train: Optional[Callable[..., Any]] = None,
    error: str = "error_rate",
    reference_group: Optional[Any] = None,
    favourable_values: Optional[Mapping[str, Any]] = None,
    fractions: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0),
    n_seeds: int = 3,
    holdout_fraction: float = 0.3,
    learning_curve_exponent: float = 0.5,
    data_multiple: Optional[float] = None,
    n_bootstrap: int = 500,
    confidence_level: float = 0.95,
    min_group_size: int = 30,
    random_state: int = 0,
) -> Dict[str, Any]:
    """Split each group's error gap into variance, model class and noise.

    Args:
        df: One row per person with the label, the protected attribute and the
            model's features.
        label: The recorded outcome, two-valued; favourable value declared via
            ``favourable_values`` or assumed to be 1.
        protected_attribute: The groups compared; never a model feature.
        features: Model features; default every other column but ``exclude``.
        estimator: The audited model class (a scikit-learn estimator, cloned).
        train: Instead, ``train(X, y, seed=, params=)`` returning a model with
            ``predict`` or a callable.
        flexible_estimator: The more flexible class; default
            ``HistGradientBoostingClassifier``.
        flexible_train: Instead, a training callable for the flexible class.
        error: ``error_rate``, ``fnr`` or ``fpr``.
        reference_group: The group compared against; default the largest.
        fractions: Shares of the training rows for the learning curves; the
            last must be 1.0 (the observed model).
        n_seeds: Refits per fraction and class (their errors are averaged);
            at least 1.
        holdout_fraction: Share of rows held out for every error reading.
        learning_curve_exponent: The fixed exponent of the learning curve.
        data_multiple: Read the curves at this multiple of the training rows
            (a finite number of at least 1) instead of at their floors.
        n_bootstrap: Bootstrap draws over the held-out rows.
        confidence_level: Interval level.
        min_group_size: Held-out rows (of the error's rows) a group needs;
            at least 1.
        random_state: Seed of the split, the fits and the bootstrap.

    Returns:
        ``status`` measured | could_not_check, ``comparisons`` (one per group
        against the reference: ``gap``, ``parts`` {variance, model_class,
        noise} each {value, ci, share{value, ci}}, ``state`` attributed |
        not_attributed | no_gap_shown | gap_not_estimated (fewer than 10
        bootstrap draws gave a finite gap, so nothing about the gap was
        checked), ``dominant``, ``remedy_family``,
        ``diagnosis_class``, ``seed_spread``), ``learning_curves``, ``split``,
        ``statement`` and ``limits``.
    """
    from ._statistics import validate_confidence_level, validate_parameter

    if error not in ERRORS:
        raise ValueError(f"error must be one of {', '.join(ERRORS)}, not {error!r}")
    # data_multiple=NaN made every part NaN and every interval None, and the
    # result read "not_attributed ... No single part is shown apart from zero."
    # although nothing was decomposed (P2 audit, 2026-11-29). The horizon is a
    # multiple of the training rows the curves extrapolate to, so it is at least
    # the rows observed; the exponent of the curve is positive.
    fn = "disparity_root_cause"
    if data_multiple is not None:
        data_multiple = validate_parameter(
            data_multiple, "data_multiple", low=1.0, high=None, low_inclusive=True, fn=fn
        )
    learning_curve_exponent = validate_parameter(
        learning_curve_exponent, "learning_curve_exponent", high=None, fn=fn
    )
    holdout_fraction = validate_parameter(holdout_fraction, "holdout_fraction", fn=fn)
    # n_seeds 0 fitted no curve at all, and min_group_size 0 admitted a group
    # with no row of the error's rows, yet both read status measured with a gap
    # of NaN, the sentence "B's error rate is nan below A's" blaming too few
    # bootstrap draws, and a result that fails strict JSON (G2 audit,
    # 2026-12-01). Both are counts of at least 1.
    for count_name, count in (("n_seeds", n_seeds), ("min_group_size", min_group_size)):
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, float, np.integer, np.floating))
            or not float(count).is_integer()
            or count < 1
        ):
            raise ValueError(f"{fn}: {count_name} is a whole number of at least 1, not {count!r}")
    n_seeds, min_group_size = int(n_seeds), int(min_group_size)
    confidence_level = validate_confidence_level(confidence_level)
    fr = [float(f) for f in fractions]
    if len(fr) < 3 or abs(fr[-1] - 1.0) > 1e-9 or any(not 0 < f <= 1 for f in fr):
        raise ValueError("fractions needs at least three shares in (0, 1], the last 1.0")
    if fr != sorted(fr):
        raise ValueError("fractions must be increasing")
    if estimator is None and train is None:
        return _refuse(
            "a root-cause reading refits the audited model class: pass the estimator "
            "(a scikit-learn model) or a training callable with the training data"
        )
    prep = _prepare_frame(
        df,
        label=label,
        protected_attribute=protected_attribute,
        features=features,
        exclude=exclude,
        favourable_values=favourable_values,
    )
    if "refusal" in prep:
        return _refuse(prep["refusal"])
    X, y, g = prep["X"], prep["y"], prep["g"]
    strata = np.array([f"{a}|{b}" for a, b in zip(g, y)], dtype=object)
    tr, ho = _stratified_split(strata, [1.0 - holdout_fraction, holdout_fraction], random_state)
    y_h, g_h = y[ho], g[ho]
    rows = _rows_for(error, y_h)
    sizes = {str(k): int(np.sum((g_h == k) & rows)) for k in sorted(pd.unique(g_h), key=str)}
    eligible = [k for k, v in sizes.items() if v >= min_group_size]
    below = [{"group": k, "n_rows": v} for k, v in sizes.items() if v < min_group_size]
    split = {
        "method": "stratified by group and label",
        "seed": int(random_state),
        "train_rows": int(len(tr)),
        "holdout_rows": int(len(ho)),
    }
    common = {
        "label_column": label,
        "protected_attribute": protected_attribute,
        "favourable_value": prep["favourable_value"],
        "direction_basis": prep["direction_basis"],
        "error": error,
        "error_definition": ERRORS[error],
        "features_used": prep["features_used"],
        "features_skipped": prep["features_skipped"],
        "n_rows_used": prep["n_rows_used"],
        "n_rows_dropped": prep["n_rows_dropped"],
        "split": split,
        "groups_below_minimum": below,
    }
    if reference_group is not None:
        ref = str(reference_group)
        if ref not in eligible:
            return _refuse(
                f"the reference group '{ref}' has fewer than {min_group_size} held-out rows "
                "for this error",
                **common,
            )
        ref_basis = "declared"
    else:
        if not eligible:
            return _refuse(f"no group holds {min_group_size} held-out rows", **common)
        ref = max(eligible, key=lambda k: (sizes[k], k))
        ref_basis = "largest group"
    focal = [k for k in eligible if k != ref]
    if not focal:
        return _refuse(
            f"fewer than two groups hold {min_group_size} held-out rows for this error",
            **common,
        )
    if flexible_estimator is None and flexible_train is None:
        from sklearn.ensemble import HistGradientBoostingClassifier

        flexible_estimator = HistGradientBoostingClassifier(max_iter=200)
    learners = {
        "audited": _make_learner(estimator, train),
        "flexible": _make_learner(flexible_estimator, flexible_train),
    }
    names = {
        "audited": type(estimator).__name__ if train is None else "training callable",
        "flexible": (
            type(flexible_estimator).__name__ if flexible_train is None else "training callable"
        ),
    }
    cols = prep["features_used"]
    X_h = X.iloc[ho].reset_index(drop=True)
    n_train: List[int] = []
    # err[model][fraction index] = per held-out row error averaged over seeds
    err: Dict[str, List[np.ndarray]] = {"audited": [], "flexible": []}
    seed_gaps: List[Dict[str, float]] = []

    def errors_of(model: str, rows_f: np.ndarray, seed: int) -> np.ndarray:
        X_f = X.iloc[rows_f].reset_index(drop=True)
        predict = learners[model](X_f, y[rows_f], int(seed), {}, cols)
        dec = predict(X_h)
        if dec.shape[0] != len(ho):
            raise ValueError("the model returned a different number of decisions than rows")
        return ((dec >= 0.5).astype(int) != y_h).astype(float)

    for fi, f in enumerate(fr):
        n_train.append(int(round(f * len(tr))) if f < 1.0 else int(len(tr)))
        for model in ("audited", "flexible"):
            acc = np.zeros(len(ho))
            for s in range(int(n_seeds)):
                if f < 1.0:
                    # A fresh subsample per seed, so the curve averages over which rows
                    # were drawn as well as over the model's own randomness.
                    sub = _stratified_split(
                        strata[tr], [f, 1.0 - f], random_state + 1000 * (fi + 1) + s
                    )[0]
                    rows_f = tr[sub]
                else:
                    rows_f = tr
                acc += errors_of(model, rows_f, random_state + s)
            err[model].append(acc / float(n_seeds))
    # Cooper et al.: the gap of the audited class refitted on bootstrap resamples of
    # the training rows, read on the same held-out rows.
    boot_rng = np.random.default_rng(random_state + 7)
    for s in range(max(int(n_seeds), 2)):
        rows_b = tr[boot_rng.integers(0, len(tr), len(tr))]
        wrong = errors_of("audited", rows_b, random_state + s)
        base = float(wrong[(g_h == ref) & rows].mean())
        seed_gaps.append({k: float(wrong[(g_h == k) & rows].mean()) - base for k in focal})
    nt = np.asarray(n_train, dtype=float)
    beta = float(learning_curve_exponent)

    horizon = None if data_multiple is None else float(data_multiple) * float(nt[-1])

    def at_horizon(errs: np.ndarray) -> float:
        """The fitted curve at the horizon (its floor when the horizon is infinite)."""
        fl, slope = _floor(nt, errs, beta)
        return fl if horizon is None else fl + slope * horizon**-beta

    def parts_on(idx: np.ndarray) -> Dict[str, Dict[str, float]]:
        gi, ri = g_h[idx], rows[idx]
        out: Dict[str, Dict[str, float]] = {}
        curves: Dict[str, Dict[str, np.ndarray]] = {}
        for model in ("audited", "flexible"):
            curves[model] = {}
            for k in [ref, *focal]:
                m = (gi == k) & ri
                curves[model][k] = np.array(
                    [float(e[idx][m].mean()) if m.any() else np.nan for e in err[model]]
                )
        for k in focal:
            obs = curves["audited"][k][-1] - curves["audited"][ref][-1]
            d_aud = at_horizon(curves["audited"][k]) - at_horizon(curves["audited"][ref])
            d_flex = at_horizon(curves["flexible"][k]) - at_horizon(curves["flexible"][ref])
            out[k] = {
                "gap": float(obs),
                "variance": float(obs - d_aud),
                "model_class": float(d_aud - d_flex),
                "noise": float(d_flex),
            }
        return out

    full_idx = np.arange(len(ho))
    point = parts_on(full_idx)
    hstrata = np.array([f"{a}|{b}" for a, b in zip(g_h, y_h)], dtype=object)
    draws = [parts_on(idx) for idx in _bootstrap_indices(hstrata, n_bootstrap, random_state + 1)]
    a = (1.0 - confidence_level) / 2.0

    def ci(vals: List[float]) -> Optional[List[float]]:
        v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
        if v.size < 10:
            return None
        return [float(np.quantile(v, a)), float(np.quantile(v, 1.0 - a))]

    comparisons = []
    curves_out: Dict[str, Any] = {}
    for model in ("audited", "flexible"):
        per = {}
        for k in [ref, *focal]:
            m = (g_h == k) & rows
            errs = [float(e[m].mean()) for e in err[model]]
            fl, slope = _floor(nt, np.asarray(errs), beta)
            per[k] = {"error": errs, "floor": fl, "slope": slope}
        curves_out[model] = {"model_class": names[model], "groups": per}
    for k in focal:
        p = point[k]
        gap_ci = ci([d[k]["gap"] for d in draws])
        gap_shown = gap_ci is not None and (gap_ci[0] > 0 or gap_ci[1] < 0)
        sign = 1.0 if p["gap"] >= 0 else -1.0
        parts: Dict[str, Any] = {}
        for part in ("variance", "model_class", "noise"):
            pci = ci([d[k][part] for d in draws])
            share_val: Optional[float] = None
            share_ci: Optional[List[float]] = None
            share_reason: Optional[str] = None
            if gap_shown and p["gap"] != 0:
                share_val = float(p[part] / p["gap"])
                share_ci = ci([d[k][part] / d[k]["gap"] for d in draws if d[k]["gap"] * sign > 0])
            elif gap_ci is None:
                # No interval is not an interval that reaches zero (P4, 2026-11-29):
                # ci() returns None when fewer than 10 draws gave a finite gap.
                share_reason = (
                    f"the gap's interval was not estimated (fewer than 10 of the "
                    f"{len(draws)} bootstrap draws gave a finite gap), so a share of it is "
                    f"not defined"
                )
            else:
                share_reason = "the gap's interval reaches zero, so a share of it is not defined"
            parts[part] = {
                "value": float(p[part]),
                "ci": pci,
                # Shown when the interval lies wholly on the gap's side of zero.
                "shown": bool(pci is not None and (pci[0] > 0 if sign > 0 else pci[1] < 0)),
                "share": {"value": share_val, "ci": share_ci, "reason": share_reason},
            }
        if gap_ci is None:
            state, dominant = "gap_not_estimated", None
        elif not gap_shown:
            state, dominant = "no_gap_shown", None
        else:
            shown = [x for x in parts if parts[x]["shown"]]
            if shown:
                state = "attributed"
                dominant = max(shown, key=lambda x: sign * parts[x]["value"])
            else:
                state, dominant = "not_attributed", None
        gaps_by_seed = [sg[k] for sg in seed_gaps]
        fam, dcls = REMEDY[dominant] if dominant else (None, None)
        comparisons.append(
            {
                "group": k,
                "reference_group": ref,
                "n_group": sizes[k],
                "n_reference": sizes[ref],
                "gap": {
                    "value": float(p["gap"]),
                    "ci": gap_ci,
                    "definition": f"{error} of the group minus the reference's, audited class",
                },
                "parts": parts,
                "state": state,
                "dominant": dominant,
                "remedy_family": fam,
                "diagnosis_class": dcls,
                "diagnosis_alternatives": ["label_audit"] if dominant == "noise" else [],
                "seed_spread": {
                    "gaps": gaps_by_seed,
                    "sd": float(np.std(gaps_by_seed, ddof=1)) if len(gaps_by_seed) > 1 else None,
                    "low": float(min(gaps_by_seed)),
                    "high": float(max(gaps_by_seed)),
                    "sign_stable": bool(
                        all(x > 0 for x in gaps_by_seed) or all(x < 0 for x in gaps_by_seed)
                    ),
                },
                "plain": _plain(k, ref, error, p, state, dominant),
            }
        )
    return {
        "status": STATUS_MEASURED,
        "reason": None,
        **common,
        "method": "learning-curve decomposition (Chen, Johansson and Sontag 2018)",
        "reference_group": ref,
        "reference_basis": ref_basis,
        "models": names,
        "fractions": fr,
        "n_train": n_train,
        "n_seeds": int(n_seeds),
        "learning_curve": {
            "form": "error(n) = floor + a * n ** -exponent, a >= 0, floor >= 0",
            "exponent": beta,
        },
        "learning_curves": curves_out,
        "comparisons": comparisons,
        "confidence_level": float(confidence_level),
        "n_bootstrap": int(n_bootstrap),
        "interval_method": (
            "percentile bootstrap over the held-out rows, stratified by group and label; "
            "the refitted models are held fixed"
        ),
        "statement": (
            "Each group's error gap is split into the part more data would close, the part "
            "a more flexible model class would close and the part neither closes; the "
            "parts add up to the gap."
        ),
        "limits": list(LIMITS),
    }


def _plain(
    k: str, ref: str, error: str, p: Dict[str, float], state: str, dominant: Optional[str]
) -> str:
    gap = p["gap"]
    head = f"{k}'s {error.replace('_', ' ')} is {abs(gap):.3f} {'above' if gap >= 0 else 'below'} {ref}'s."
    if state == "gap_not_estimated":
        return (
            head + " No interval of that gap was estimated (too few bootstrap draws gave a "
            "finite gap), so no part is attributed."
        )
    if state == "no_gap_shown":
        return head + " The interval of that gap reaches zero, so no part is attributed."
    if state == "not_attributed":
        return head + " No single part is shown apart from zero."
    words = {
        "variance": "more training data of the same kind would close most of it",
        "model_class": "a more flexible model class would close most of it",
        "noise": (
            "neither more data nor a more flexible model closes most of it: the features "
            "do not predict the outcome as well for this group (or its labels are noisier)"
        ),
    }
    text = words[str(dominant)]
    return head + " " + text[0].upper() + text[1:] + "."
