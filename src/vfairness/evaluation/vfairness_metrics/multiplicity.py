"""Predictive multiplicity and a search for a less discriminatory alternative (G-28).

Many models fit a frame about equally well and still decide individual people
differently (predictive multiplicity, Marx, Calmon and Ustun, ICML 2020). Among
those near-optimal models some may show a smaller gap between groups at the
same accuracy: a less discriminatory alternative, which US employment rules
prefer among substantially equally valid procedures (29 CFR 1607.3(B); Black et
al., Georgetown LJ 2024; Gillis, Meursault and Ustun, FAccT 2024).

:func:`alternative_model_probe` searches for one and measures the multiplicity
on the way. Two routes:

* ``route="retrain"`` refits the audited model class (a scikit-learn estimator
  or a training callable) over seeds, bootstrap resamples of the training rows,
  a small declared hyperparameter grid and declared feature subsets. Needs the
  training data and the model class.
* ``route="outputs"`` searches only over the outputs of a fixed model: one
  moved threshold for everyone (attribute-blind) and one threshold per group
  (attribute-aware, which uses the protected attribute at decision time).
  Needs the scores and the labels. It cannot show whether the model class
  admits a less discriminatory fit.

How the search is kept honest (Black, Gillis and Hall, FAccT 2024, on
"d-hacking"): the rows are split once by group and label. Models are fitted on
the training part only. The near-optimal set (accuracy within ``tolerance`` of
the reference) and the least disparate member are chosen on the selection
part. The gap reduction and the accuracy are then tested on the confirmation
part, which no choice has seen: the reduction must exceed ``min_improvement``
and the accuracy loss must stay inside ``tolerance``, each one-sided at
``alpha`` (with two families in the outputs route, Bonferroni over the two).
Every metric computed is listed for the reference and the alternative, so a
reduction that holds only on the declared metric is visible. A search that
finds nothing says so in those words: none was found in this search, which
does not show that none exists.

Multiplicity is read on the confirmation rows: ambiguity (the share of people
whose decision differs from the reference's under at least one model of the
near-optimal set) and discrepancy (the largest share any single member
changes), with the range of the declared gap across the set.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ...exceptions import ConfigurationError
from ._refit import (
    _bootstrap_indices,
    _grid,
    _make_learner,
    _prepare_frame,
    _stratified_split,
)

STATUS_MEASURED = "measured"
STATUS_COULD_NOT_CHECK = "could_not_check"

VERDICT_FOUND = "less_discriminatory_alternative_found"
VERDICT_NONE = "none_found_in_this_search"

#: The gap measures the probe computes; the declared one decides.
METRICS = (
    "selection_rate_difference",
    "selection_rate_ratio",
    "tpr_difference",
    "fpr_difference",
)

LIMITS = [
    "A search that finds nothing does not show that no less discriminatory model "
    "exists: it covers only the seeds, resamples, settings, feature subsets or "
    "thresholds listed under search.",
    "Accuracy here is agreement with the recorded labels. If the labels carry past "
    "decisions, an equally accurate model can repeat the same gap.",
    "Group-specific thresholds use the protected attribute at decision time. In US "
    "employment adjusting scores or cut-offs by group is prohibited (42 U.S.C. "
    "2000e-2(l)); in the EU it is direct differential treatment that needs its own "
    "justification. The attribute-blind family does not have this problem.",
    "Whether a less discriminatory alternative must be searched for is settled in US "
    "employment law (29 CFR 1607.3(B)); its relevance in EU and Swiss law has not "
    "been established.",
]


def _codes(g: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    groups = sorted(pd.unique(g).tolist(), key=str)
    lookup = {k: i for i, k in enumerate(groups)}
    return np.array([lookup[v] for v in g], dtype=int), [str(x) for x in groups]


def _metrics(
    dec: np.ndarray, y: np.ndarray, gc: np.ndarray, k: int, keep: np.ndarray
) -> Dict[str, Optional[float]]:
    """Every gap measure for one decision vector, over the groups in ``keep``."""
    out: Dict[str, Optional[float]] = {}
    for name, rows in (
        ("selection", np.ones(len(y), dtype=bool)),
        ("tpr", y == 1),
        ("fpr", y == 0),
    ):
        n = np.bincount(gc[rows], minlength=k).astype(float)
        s = np.bincount(gc[rows], weights=dec[rows], minlength=k)
        ok = keep & (n > 0)
        if ok.sum() < 2:
            if name == "selection":
                out["selection_rate_difference"] = None
                out["selection_rate_ratio"] = None
            else:
                out[f"{name}_difference"] = None
            continue
        r = s[ok] / n[ok]
        if name == "selection":
            out["selection_rate_difference"] = float(r.max() - r.min())
            out["selection_rate_ratio"] = float(r.min() / r.max()) if r.max() > 0 else None
        else:
            out[f"{name}_difference"] = float(r.max() - r.min())
    return out


def _rates(dec: np.ndarray, gc: np.ndarray, groups: List[str]) -> Dict[str, Optional[float]]:
    n = np.bincount(gc, minlength=len(groups)).astype(float)
    s = np.bincount(gc, weights=dec, minlength=len(groups))
    return {grp: (float(s[i] / n[i]) if n[i] > 0 else None) for i, grp in enumerate(groups)}


def _gap(values: Dict[str, Optional[float]], metric: str) -> Optional[float]:
    """The declared metric as a gap: larger is worse (a ratio becomes 1 - ratio)."""
    v = values.get(metric)
    if v is None:
        return None
    return float(1.0 - v) if metric == "selection_rate_ratio" else float(v)


def _levels(
    dec: np.ndarray, y: np.ndarray, gc: np.ndarray, k: int, keep: np.ndarray, metric: str
) -> np.ndarray:
    """Per-group level of the declared metric (NaN outside ``keep``).

    A rate for the difference metrics, the log rate for the ratio metric, so
    that the gap is always the largest level minus the smallest.
    """
    rows = {"tpr_difference": y == 1, "fpr_difference": y == 0}.get(
        metric, np.ones(len(y), dtype=bool)
    )
    n = np.bincount(gc[rows], minlength=k).astype(float)
    s = np.bincount(gc[rows], weights=dec[rows], minlength=k)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = s / n
        if metric == "selection_rate_ratio":
            r = np.log(r)
    r[~(keep & (n > 0))] = np.nan
    return r


def _paired_test(
    ref: np.ndarray,
    alt: np.ndarray,
    y: np.ndarray,
    gc: np.ndarray,
    k: int,
    keep: np.ndarray,
    metric: str,
    draws: List[np.ndarray],
    level: float,
    orient: Tuple[int, int],
) -> Dict[str, Any]:
    """Is the alternative's gap smaller than the reference's? An intersection-union test.

    ``orient`` = (h, l), the reference's most and least favoured groups, read on
    the selection rows. With d the reference's level difference h minus l and
    a_ij the alternative's for every pair, the claim |a_ij| < d for every pair is
    the intersection of d - a_ij > 0 and d + a_ij > 0; each component gets a
    one-sided paired bootstrap bound and the claim holds when all do. Testing
    the components separately keeps the pairing of d - a_hl (same rows, same
    groups), which a bootstrap of the absolute gaps loses when the alternative's
    gap is near zero.
    """
    h, lo = orient
    idx_pairs = [(i, j) for i in range(k) for j in range(i + 1, k) if keep[i] and keep[j]]
    comps: List[List[float]] = []
    acc: List[float] = []
    for idx in draws:
        vr = _levels(ref[idx], y[idx], gc[idx], k, keep, metric)
        va = _levels(alt[idx], y[idx], gc[idx], k, keep, metric)
        d = vr[h] - vr[lo]
        row = []
        for i, j in idx_pairs:
            aij = va[i] - va[j]
            row += [d - aij, d + aij]
        if not np.all(np.isfinite(row)):
            continue
        comps.append(row)
        acc.append(float((alt[idx] == y[idx]).mean() - (ref[idx] == y[idx]).mean()))
    vr0 = _levels(ref, y, gc, k, keep, metric)
    va0 = _levels(alt, y, gc, k, keep, metric)
    gr0 = float(np.nanmax(vr0) - np.nanmin(vr0)) if np.isfinite(vr0).sum() >= 2 else None
    ga0 = float(np.nanmax(va0) - np.nanmin(va0)) if np.isfinite(va0).sum() >= 2 else None
    C = np.asarray(comps, dtype=float)
    acc_a = np.asarray(acc, dtype=float)
    q = 1.0 - level
    return {
        "reduction": None if gr0 is None or ga0 is None else float(gr0 - ga0),
        "component_lower_bounds": (
            [float(x) for x in np.quantile(C, q, axis=0)] if C.shape[0] >= 10 else None
        ),
        "components": C,
        "accuracy_difference": float((alt == y).mean() - (ref == y).mean()),
        "accuracy_draws": acc_a,
        "accuracy_difference_lower_bound": (
            float(np.quantile(acc_a, q)) if acc_a.size >= 10 else None
        ),
        "n_bootstrap_used": int(C.shape[0]),
    }


def _wilson(k: int, n: int, level: float) -> Optional[List[float]]:
    from scipy.stats import norm

    if n <= 0:
        return None
    z = float(norm.ppf(1 - (1 - level) / 2))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def _multiplicity(
    ref: np.ndarray,
    members: List[np.ndarray],
    y: np.ndarray,
    gc: np.ndarray,
    groups: List[str],
    keep: np.ndarray,
    metric: str,
    draws: List[np.ndarray],
    level: float,
) -> Dict[str, Any]:
    """Ambiguity, discrepancy and the gap range over the near-optimal set."""
    k = len(groups)
    if not members:
        flip = np.zeros(len(ref), dtype=bool)
        disc = 0.0
    else:
        stack = np.vstack(members)
        diff = stack != ref[None, :]
        flip = diff.any(axis=0)
        disc = float(diff.mean(axis=1).max())
    stack_all = np.vstack([ref, *members])
    rows = {"tpr_difference": y == 1, "fpr_difference": y == 0}.get(
        metric, np.ones(len(y), dtype=bool)
    ).astype(float)
    onehot = np.zeros((len(gc), k))
    onehot[np.arange(len(gc)), gc] = 1.0

    def gaps_for(weights: np.ndarray) -> np.ndarray:
        """Declared gap of every model at once, rows weighted (a bootstrap draw)."""
        w = weights * rows
        n = w @ onehot
        s = stack_all @ (onehot * w[:, None])
        ok = keep & (n > 0)
        if ok.sum() < 2:
            return np.full(stack_all.shape[0], np.nan)
        r = s[:, ok] / n[ok]
        if metric == "selection_rate_ratio":
            hi = r.max(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(hi > 0, 1.0 - r.min(axis=1) / hi, np.nan)
        return r.max(axis=1) - r.min(axis=1)

    g0 = gaps_for(np.ones(len(gc)))
    vals = [float(x) for x in g0 if np.isfinite(x)]
    lo_d: List[float] = []
    hi_d: List[float] = []
    if len(members):
        for idx in draws:
            gd = gaps_for(np.bincount(idx, minlength=len(gc)).astype(float))
            gd = gd[np.isfinite(gd)]
            if gd.size:
                lo_d.append(float(gd.min()))
                hi_d.append(float(gd.max()))
    q = (1 - level) / 2
    by_group = {}
    for i, grp in enumerate(groups):
        m = gc == i
        if m.any():
            by_group[grp] = {
                "n": int(m.sum()),
                "ambiguity": float(flip[m].mean()),
            }
    return {
        "set_size": int(len(members) + 1),
        "ambiguity": {
            "value": float(flip.mean()),
            "ci": _wilson(int(flip.sum()), int(len(flip)), level),
            "definition": "share of people whose decision differs from the reference's "
            "under at least one model of the near-optimal set",
        },
        "discrepancy": {
            "value": disc,
            "definition": "the largest share of decisions any single member of the set "
            "changes against the reference (a maximum, so it grows with the set)",
        },
        "by_group": by_group,
        "metric_range": {
            "metric": metric,
            "low": float(min(vals)) if vals else None,
            "high": float(max(vals)) if vals else None,
            "low_ci": (
                [float(np.quantile(lo_d, q)), float(np.quantile(lo_d, 1 - q))]
                if len(lo_d) >= 10
                else None
            ),
            "high_ci": (
                [float(np.quantile(hi_d, q)), float(np.quantile(hi_d, 1 - q))]
                if len(hi_d) >= 10
                else None
            ),
            "scale": "1 - ratio" if metric == "selection_rate_ratio" else "difference",
        },
    }


#: Route outputs: threshold combinations evaluated at most, and near-optimal
#: members whose decisions are read for the multiplicity (a seeded sample above).
_MAX_COMBINATIONS = 250_000
_MAX_MEMBERS_READ = 1000


def _cartesian(sizes: Sequence[int]) -> np.ndarray:
    """Every index combination, one row each (the first column varies slowest)."""
    grids = np.meshgrid(*[np.arange(s) for s in sizes], indexing="ij")
    return np.column_stack([g_.ravel() for g_ in grids])


def _count_table(s: np.ndarray, y: np.ndarray, thresholds: np.ndarray) -> Dict[str, Any]:
    """Counts the rule ``s >= t`` produces in one group, for every threshold."""
    pos = np.sort(s[y == 1])
    neg = np.sort(s[y == 0])
    pos_sel = len(pos) - np.searchsorted(pos, thresholds, side="left")
    neg_sel = len(neg) - np.searchsorted(neg, thresholds, side="left")
    return {
        "sel": (pos_sel + neg_sel).astype(float),
        "pos_sel": pos_sel.astype(float),
        "neg_sel": neg_sel.astype(float),
        "correct": (pos_sel + (len(neg) - neg_sel)).astype(float),
        "n": float(len(s)),
        "n_pos": float(len(pos)),
        "n_neg": float(len(neg)),
    }


def _evaluate(
    tables: List[Dict[str, Any]],
    combo: np.ndarray,
    metric: str,
    n_total: int,
    const_correct: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Accuracy and declared gap of every threshold combination at once.

    Group rates depend only on that group's own threshold and accuracy is a sum
    over groups, so both come from per-group count tables; the result equals
    ``_gap(_metrics(...))`` on the decisions (inf where it is undefined).
    """
    correct = np.full(combo.shape[0], const_correct)
    for p, t in enumerate(tables):
        correct = correct + t["correct"][combo[:, p]]
    acc = correct / float(n_total)
    num, den = {
        "selection_rate_difference": ("sel", "n"),
        "selection_rate_ratio": ("sel", "n"),
        "tpr_difference": ("pos_sel", "n_pos"),
        "fpr_difference": ("neg_sel", "n_neg"),
    }[metric]
    cols = [t[num][combo[:, p]] / t[den] for p, t in enumerate(tables) if t[den] > 0]
    if len(cols) < 2:
        return acc, np.full(combo.shape[0], np.inf)
    r = np.column_stack(cols)
    hi, lo = r.max(axis=1), r.min(axis=1)
    if metric == "selection_rate_ratio":
        with np.errstate(divide="ignore", invalid="ignore"):
            gap = np.where(hi > 0, 1.0 - lo / hi, np.inf)
    else:
        gap = hi - lo
    return acc, gap


def _refuse(reason: str, **extra: Any) -> Dict[str, Any]:
    out = {
        "status": STATUS_COULD_NOT_CHECK,
        "reason": reason,
        "verdict": None,
        "limits": list(LIMITS),
    }
    out.update(extra)
    return out


def _undecided_text(reasons: List[str]) -> str:
    return (
        "The search could not decide whether an equally accurate, less discriminatory "
        "model exists in it: " + "; ".join(reasons) + ". No verdict is given."
    )


def _orientation_refusal(
    dec: np.ndarray,
    y: np.ndarray,
    gc: np.ndarray,
    groups: List[str],
    keep: np.ndarray,
    metric: str,
) -> str:
    """Why the reference's gap could not be oriented on the selection rows."""
    k = len(groups)
    v = _levels(dec, y, gc, k, keep, metric)
    zero = [groups[i] for i in range(k) if keep[i] and np.isneginf(v[i])]
    if metric == "selection_rate_ratio" and zero:
        return (
            f"the reference never selects group(s) {', '.join(zero)} on the selection rows, so "
            "its selection-rate ratio is 0 and the log-rate test has no finite gap to test a "
            "reduction against; selection_rate_difference can be tested on the same rows"
        )
    return (
        f"fewer than two groups have a {metric} on the selection rows under the reference "
        "decisions, so there is no gap to reduce"
    )


def _confirmation_undecided(least: Dict[str, Any]) -> str:
    return (
        f"the least disparate candidate kept {least.get('n_bootstrap_used', 0)} usable "
        "bootstrap draws on the confirmation rows, fewer than the 10 a one-sided bound needs, "
        "so it was neither confirmed nor rejected"
    )


def _verdict_text(found: bool, route: str) -> str:
    if found:
        return (
            "An equally accurate, less discriminatory model was found in this search and "
            "confirmed on rows no choice had seen."
        )
    tail = (
        " Searching only the outputs of a fixed model cannot show whether the model "
        "class admits a less discriminatory fit."
        if route == "outputs"
        else ""
    )
    return (
        "No equally accurate, less discriminatory model was found in this search, which "
        "does not show that none exists." + tail
    )


def alternative_model_probe(
    df: pd.DataFrame,
    *,
    label: str,
    protected_attribute: str,
    features: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    estimator: Any = None,
    train: Optional[Callable[..., Any]] = None,
    param_grid: Optional[Mapping[str, Sequence[Any]]] = None,
    feature_sets: Optional[Sequence[Sequence[str]]] = None,
    scores: Optional[str] = None,
    decisions: Optional[str] = None,
    reference_threshold: float = 0.5,
    route: str = "auto",
    metric: str = "selection_rate_difference",
    favourable_values: Optional[Mapping[str, Any]] = None,
    tolerance: float = 0.01,
    min_improvement: float = 0.01,
    n_seeds: int = 5,
    n_resamples: int = 5,
    holdout_fraction: float = 0.4,
    n_thresholds: int = 41,
    max_models: int = 200,
    alpha: float = 0.05,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    min_group_size: int = 30,
    random_state: int = 0,
) -> Dict[str, Any]:
    """Measure predictive multiplicity and search for a less discriminatory alternative.

    Args:
        df: One row per person, with the label, the protected attribute and the
            features (route retrain) or the score (route outputs).
        label: The recorded outcome; two-valued. Its favourable value is
            declared through ``favourable_values`` or assumed to be 1.
        protected_attribute: The groups compared. Never a model feature.
        features: Model features (route retrain); default every other column
            but ``exclude``.
        estimator: The audited model class, a scikit-learn estimator (cloned and
            refitted; a bare estimator is wrapped with imputation, scaling and
            one-hot coding, a ``Pipeline`` is used as given).
        train: Instead of ``estimator``, ``train(X, y, seed=, params=)``
            returning an object with ``predict`` or a callable, deciding 1 for
            the favourable label.
        param_grid: A small declared grid ``{param: [values]}`` searched besides
            seeds and resamples; the reference uses the estimator's own settings.
        feature_sets: Declared feature subsets searched as well (each a list of
            columns); the reference uses ``features``.
        scores: Route outputs: the column with the fixed model's score (higher
            means more favourable).
        decisions: Route outputs: the reference decisions; default the score at
            ``reference_threshold``.
        route: ``"retrain"``, ``"outputs"`` or ``"auto"`` (retrain when a model
            class is given, else outputs when a score is given).
        metric: The gap that decides: ``selection_rate_difference`` (largest
            minus smallest group rate), ``selection_rate_ratio``,
            ``tpr_difference`` or ``fpr_difference``. All are computed and
            listed whichever decides.
        tolerance: Accuracy loss still counted as equally accurate (absolute,
            0.01 = one point).
        min_improvement: The gap reduction a confirmed alternative must exceed.
        n_seeds, n_resamples: Route retrain: seeds and bootstrap resamples of
            the training rows per grid point (resample 0 is the training part
            itself).
        holdout_fraction: Route retrain: the share of rows held out, split
            equally into selection and confirmation rows. Route outputs uses
            half the rows for each.
        n_thresholds: Route outputs: thresholds per group (quantiles of that
            group's scores on the selection rows).
        max_models: Route retrain: the fitting budget; the grid is cut there
            and ``budget_exhausted`` says so.
        alpha: One-sided level of each confirmation test.
        confidence_level: Level of the multiplicity intervals.
        n_bootstrap: Paired bootstrap draws on the confirmation rows.
        min_group_size: Groups with fewer confirmation rows are left out of the
            gap and listed.
        random_state: Seed of the split, the fits and the bootstrap.

    Returns:
        A dict: ``status`` (measured | could_not_check), ``verdict``
        (less_discriminatory_alternative_found | none_found_in_this_search, or
        None with ``verdict_reason`` when the search could not decide: a
        reference gap that cannot be oriented, or a best candidate the
        confirmation test could neither confirm nor reject), ``statement``,
        ``reference``, ``least_disparate`` (with
        ``reduction`` and ``accuracy_difference`` confirmed on held-out rows),
        ``multiplicity`` (ambiguity, discrepancy, metric_range), ``search``
        (the full budget), ``split`` and ``limits``. Route outputs reports one
        entry per family under ``families``.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {', '.join(METRICS)}, not {metric!r}")
    if route not in ("auto", "retrain", "outputs"):
        raise ValueError("route must be 'auto', 'retrain' or 'outputs'")
    from ._statistics import validate_alpha, validate_confidence_level, validate_parameter

    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must lie strictly between 0 and 1")
    # A NaN tolerance passed "tolerance < 0" and emptied the near-optimal set; a
    # NaN min_improvement made every confirmation fail; both were published as
    # "none found in this search" (P2 audit, 2026-11-29). An accuracy loss lies
    # in [0, 1); a reduction is a gap difference, so only its sign is bounded.
    fn = "alternative_model_probe"
    tolerance = validate_parameter(tolerance, "tolerance", low_inclusive=True, fn=fn)
    min_improvement = validate_parameter(
        min_improvement, "min_improvement", high=None, low_inclusive=True, fn=fn
    )
    alpha = validate_alpha(alpha, fn=fn)
    confidence_level = validate_confidence_level(confidence_level)
    # A score is unbounded, so the threshold has no range, only finiteness: NaN
    # compared False and selected nobody (G2 audit, 2026-12-01).
    if (
        isinstance(reference_threshold, (bool, np.bool_))
        or not isinstance(reference_threshold, (int, float, np.integer, np.floating))
        or not np.isfinite(float(reference_threshold))
    ):
        raise ConfigurationError(
            f"{fn}: reference_threshold must be a finite number, got {reference_threshold!r}"
        )
    has_model = estimator is not None or train is not None
    if route == "auto":
        route = "retrain" if has_model else ("outputs" if scores is not None else "retrain")
    basis = {
        "retrain": "refits the audited model class on the training rows",
        "outputs": "moves thresholds on the fixed model's scores",
    }[route]
    if route == "retrain" and not has_model:
        return _refuse(
            "a retraining search needs the model class (a scikit-learn estimator) or a "
            "training callable, with the training data; with only the model's scores, "
            "use route='outputs'",
            route=route,
        )
    if route == "outputs" and (scores is None or scores not in getattr(df, "columns", [])):
        return _refuse("a search over a fixed model's outputs needs its score column", route=route)
    excl = list(exclude or [])
    if route == "outputs":
        excl += [c for c in (scores, decisions) if c]
        feats: Optional[Sequence[str]] = [scores] if scores else None
    else:
        feats = features
    prep = _prepare_frame(
        df,
        label=label,
        protected_attribute=protected_attribute,
        features=feats,
        exclude=excl,
        favourable_values=favourable_values,
    )
    if "refusal" in prep:
        return _refuse(prep["refusal"], route=route)
    y, g = prep["y"], prep["g"]
    gc, groups = _codes(g)
    common = {
        "route": route,
        "route_basis": basis,
        "label_column": label,
        "protected_attribute": protected_attribute,
        "favourable_value": prep["favourable_value"],
        "direction_basis": prep["direction_basis"],
        "metric": metric,
        "metrics_computed": list(METRICS),
        "tolerance": float(tolerance),
        "min_improvement": float(min_improvement),
        "alpha": float(alpha),
        "confidence_level": float(confidence_level),
        "n_rows_used": prep["n_rows_used"],
        "n_rows_dropped": prep["n_rows_dropped"],
    }
    strata = np.array([f"{a}|{b}" for a, b in zip(g, y)], dtype=object)
    if route == "retrain":
        return _retrain(
            prep,
            y,
            gc,
            groups,
            strata,
            common,
            learner=_make_learner(estimator, train),
            model_class=(
                type(estimator).__name__ if estimator is not None else "training callable"
            ),
            features=prep["features_used"],
            param_grid=param_grid,
            feature_sets=feature_sets,
            metric=metric,
            tolerance=tolerance,
            min_improvement=min_improvement,
            n_seeds=n_seeds,
            n_resamples=n_resamples,
            holdout_fraction=holdout_fraction,
            max_models=max_models,
            alpha=alpha,
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
            min_group_size=min_group_size,
            random_state=random_state,
        )
    s_all = pd.to_numeric(df[scores], errors="coerce")
    keep_rows = _kept_rows(df, label, protected_attribute, prep)
    s = s_all.to_numpy(dtype=float)[keep_rows]
    if np.isnan(s).any():
        return _refuse(
            f"{int(np.isnan(s).sum())} row(s) carry no numeric score; drop them first (an "
            "unscored row is not a decision)",
            **common,
        )
    if decisions is not None:
        from vfairness.preprocessing.bias_detection.model_error import _coded

        if decisions not in df.columns:
            return _refuse(f"the decision column '{decisions}' is not in the data", **common)
        # The shared coder words its refusal for an error rate; these are the
        # reference decisions, read for a selection rate as much as an error
        # rate, so a column that is not two-valued is refused in their own
        # words (leftovers wave, 2026-11-30; fix-r02 did the same in
        # absent_attributes).
        n_values = len(pd.unique(df[decisions].dropna()))
        if n_values != 2:
            return _refuse(
                f"'{decisions}' holds {n_values} distinct value(s); the reference "
                "decisions need two (favourable or not) before any group rate is read",
                **common,
            )
        fav = {decisions: prep["favourable_value"]}
        fav.update(dict(favourable_values or {}))
        coded, _f, _b, refusal = _coded(df[decisions], decisions, fav)
        if coded is None:
            return _refuse(refusal or "the decisions could not be coded", **common)
        ref = coded[keep_rows]
        if np.isnan(ref).any():
            return _refuse("some rows carry no reference decision", **common)
        ref_desc = f"the recorded decisions in '{decisions}'"
    else:
        ref = (s >= reference_threshold).astype(float)
        ref_desc = f"the score at threshold {reference_threshold:g}"
        # THE THRESHOLD DOOR TO A CONSTANT REFERENCE (G2 audit, 2026-12-01). A
        # threshold above every score selects nobody (below every score,
        # everybody); the reference gap is then 0.0 by construction and the probe
        # published "none found in this search". A constant decisions column is
        # refused just above; these reference decisions are refused the same way.
        n_values = len(np.unique(ref))
        if n_values != 2:
            return _refuse(
                f"the score at threshold {reference_threshold:g} gives {n_values} distinct "
                f"decision value(s) (it selects {'everybody' if ref.all() else 'nobody'} of "
                f"the {len(ref)} rows); the reference decisions need two (favourable or not) "
                "before any group rate is read",
                **common,
            )
    return _outputs(
        s,
        ref,
        ref_desc,
        y,
        gc,
        groups,
        strata,
        common,
        metric=metric,
        tolerance=tolerance,
        min_improvement=min_improvement,
        n_thresholds=n_thresholds,
        alpha=alpha,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        min_group_size=min_group_size,
        random_state=random_state,
    )


def _kept_rows(df: pd.DataFrame, label: str, attr: str, prep: Dict[str, Any]) -> np.ndarray:
    from vfairness.preprocessing.bias_detection.model_error import _coded

    coded, _f, _b, refusal = _coded(df[label], label, {label: prep["favourable_value"]})
    if coded is None:
        raise ValueError(refusal or "the label could not be coded a second time")
    return np.flatnonzero(~np.isnan(coded) & df[attr].notna().to_numpy())


def _group_keep(gc: np.ndarray, k: int, min_group_size: int) -> np.ndarray:
    return np.bincount(gc, minlength=k) >= int(min_group_size)


def _summary(
    dec: np.ndarray, y: np.ndarray, gc: np.ndarray, groups: List[str], keep: np.ndarray
) -> Dict[str, Any]:
    return {
        "accuracy": float((dec == y).mean()),
        "group_rates": _rates(dec, gc, groups),
        "metrics": _metrics(dec, y, gc, len(groups), keep),
    }


def _orientation(
    dec: np.ndarray, y: np.ndarray, gc: np.ndarray, k: int, keep: np.ndarray, metric: str
) -> Optional[Tuple[int, int]]:
    v = _levels(dec, y, gc, k, keep, metric)
    if np.isfinite(v).sum() < 2:
        return None
    return int(np.nanargmax(v)), int(np.nanargmin(v))


def _confirm(
    ref_c: np.ndarray,
    alt_c: np.ndarray,
    y_c: np.ndarray,
    gc_c: np.ndarray,
    k: int,
    keep: np.ndarray,
    metric: str,
    draws: List[np.ndarray],
    level: float,
    tolerance: float,
    min_improvement: float,
    orient: Tuple[int, int],
) -> Dict[str, Any]:
    t = _paired_test(ref_c, alt_c, y_c, gc_c, k, keep, metric, draws, level, orient)
    lbs = t["component_lower_bounds"]
    acc_lb = t["accuracy_difference_lower_bound"]
    C = t["components"]
    A = t["accuracy_draws"]
    if lbs is None or acc_lb is None:
        confirmed: Optional[bool] = None
        pvalue: Optional[float] = None
    else:
        confirmed = bool(min(lbs) > min_improvement and acc_lb > -tolerance)
        nb = C.shape[0]
        p_comp = [
            (1 + int(np.sum(C[:, c] <= min_improvement))) / (1 + nb) for c in range(C.shape[1])
        ]
        p_acc = (1 + int(np.sum(A <= -tolerance))) / (1 + A.size)
        pvalue = float(max(p_comp + [p_acc]))
    return {
        "reduction": {
            "value": t["reduction"],
            "lower_bound": float(min(lbs)) if lbs else None,
            "pvalue": pvalue,
            "test": (
                "intersection-union test on the confirmation rows: every pair of the "
                "alternative's groups lies inside the reference's gap, and the accuracy "
                "loss inside the tolerance, each by a one-sided paired stratified bootstrap"
            ),
            "orientation": None,
            "definition": (
                "reference gap minus alternative gap (largest minus smallest group rate; "
                "log rates for the ratio metric); positive means the alternative is less "
                "disparate. lower_bound is the smallest one-sided bound of the components"
            ),
        },
        "accuracy_difference": {
            "value": t["accuracy_difference"],
            "lower_bound": acc_lb,
            "definition": "alternative accuracy minus reference accuracy",
        },
        "n_bootstrap_used": t["n_bootstrap_used"],
        "confirmed": confirmed,
    }


def _retrain(
    prep: Dict[str, Any],
    y: np.ndarray,
    gc: np.ndarray,
    groups: List[str],
    strata: np.ndarray,
    common: Dict[str, Any],
    *,
    learner: Any,
    model_class: str,
    features: List[str],
    param_grid: Optional[Mapping[str, Sequence[Any]]],
    feature_sets: Optional[Sequence[Sequence[str]]],
    metric: str,
    tolerance: float,
    min_improvement: float,
    n_seeds: int,
    n_resamples: int,
    holdout_fraction: float,
    max_models: int,
    alpha: float,
    confidence_level: float,
    n_bootstrap: int,
    min_group_size: int,
    random_state: int,
) -> Dict[str, Any]:
    X = prep["X"]
    k = len(groups)
    half = holdout_fraction / 2.0
    tr, se, co = _stratified_split(strata, [1.0 - holdout_fraction, half, half], random_state)
    keep = _group_keep(gc[co], k, min_group_size)
    below = [
        {"group": groups[i], "n_confirmation_rows": int(np.sum(gc[co] == i))}
        for i in range(k)
        if not keep[i]
    ]
    split = {
        "method": "stratified by group and label",
        "seed": int(random_state),
        "train_rows": int(len(tr)),
        "selection_rows": int(len(se)),
        "confirmation_rows": int(len(co)),
    }
    if keep.sum() < 2:
        return _refuse(
            f"fewer than two groups hold {min_group_size} confirmation rows; raise the data "
            "or lower min_group_size",
            split=split,
            groups_below_minimum=below,
            **common,
        )
    sets: List[List[str]] = [list(features)]
    skipped_sets: List[Dict[str, Any]] = []
    for fs in feature_sets or []:
        cols = [str(c) for c in fs]
        bad = [c for c in cols if c not in features]
        if bad or not cols:
            skipped_sets.append(
                {
                    "features": cols,
                    "reason": "columns not among the usable features: " + ", ".join(bad)
                    if bad
                    else "empty",
                }
            )
        elif cols not in sets:
            sets.append(cols)
    combos = _grid(param_grid)
    plan: List[Tuple[int, Dict[str, Any], int, int]] = []
    for fi, _cols in enumerate(sets):
        for params in combos:
            for seed in range(int(n_seeds)):
                for rs in range(int(n_resamples)):
                    if fi == 0 and not params and seed == 0 and rs == 0:
                        continue
                    plan.append((fi, params, seed, rs))
    exhausted = len(plan) > max_models
    plan = plan[: int(max_models)]

    def fit(fi: int, params: Dict[str, Any], seed: int, rs: int) -> np.ndarray:
        rows = tr
        if rs > 0:
            local = np.random.default_rng([random_state, fi, seed, rs])
            rows = tr[local.integers(0, len(tr), len(tr))]
        predict = learner(
            X.iloc[rows].reset_index(drop=True),
            y[rows],
            int(random_state + seed),
            params,
            sets[fi],
        )
        out = predict(X.iloc[np.concatenate([se, co])].reset_index(drop=True))
        if out.shape[0] != len(se) + len(co):
            raise ValueError("the model returned a different number of decisions than rows")
        return (out >= 0.5).astype(float) if set(np.unique(out)) - {0.0, 1.0} else out

    ref_all = fit(0, {}, 0, 0)
    fitted = [(spec, fit(*spec)) for spec in plan]
    ns = len(se)
    y_s, y_c = y[se], y[co]
    gc_s, gc_c = gc[se], gc[co]
    ref_s, ref_c = ref_all[:ns], ref_all[ns:]
    acc_ref_s = float((ref_s == y_s).mean())
    members = [
        (spec, dec)
        for spec, dec in fitted
        if float((dec[:ns] == y_s).mean()) >= acc_ref_s - tolerance
    ]
    draws = _bootstrap_indices(
        np.array([f"{a}|{b}" for a, b in zip(gc_c, y_c)]), n_bootstrap, random_state + 1
    )
    mult = _multiplicity(
        ref_c,
        [dec[ns:] for _s, dec in members],
        y_c,
        gc_c,
        groups,
        keep,
        metric,
        draws,
        confidence_level,
    )
    ref_gap_s = _gap(_metrics(ref_s, y_s, gc_s, k, keep), metric)
    best = None
    best_key: Optional[Tuple[float, float]] = None
    for spec, dec in members:
        gs = _gap(_metrics(dec[:ns], y_s, gc_s, k, keep), metric)
        if gs is None:
            continue
        key = (gs, -float((dec[:ns] == y_s).mean()))
        if best_key is None or key < best_key:
            best, best_key = (spec, dec), key

    def describe(spec: Tuple[int, Dict[str, Any], int, int]) -> Dict[str, Any]:
        fi, params, seed, rs = spec
        return {
            "features": list(sets[fi]),
            "params": dict(params),
            "seed": int(random_state + seed),
            "resample": int(rs),
        }

    reference = {
        "description": f"{model_class} with its own settings, refitted on the training rows",
        **describe((0, {}, 0, 0)),
        "accuracy_selection": acc_ref_s,
        "gap_selection": ref_gap_s,
        "confirmation": _summary(ref_c, y_c, gc_c, groups, keep),
    }
    least: Optional[Dict[str, Any]] = None
    found = False
    undecided: List[str] = []
    orient = _orientation(ref_s, y_s, gc_s, k, keep, metric)
    if ref_gap_s is None or orient is None:
        # THE SEARCH WAS SKIPPED, NOT EMPTY (P2 audit, 2026-11-29). Without an
        # oriented reference gap no candidate can be tested, and the verdict
        # used to read "none found in this search" all the same.
        undecided.append(_orientation_refusal(ref_s, y_s, gc_s, groups, keep, metric))
    if (
        best is not None
        and best_key is not None
        and ref_gap_s is not None
        and orient is not None
        and best_key[0] < ref_gap_s
    ):
        spec, dec = best
        conf = _confirm(
            ref_c,
            dec[ns:],
            y_c,
            gc_c,
            k,
            keep,
            metric,
            draws,
            1.0 - alpha,
            tolerance,
            min_improvement,
            orient,
        )
        conf["reduction"]["orientation"] = {"higher": groups[orient[0]], "lower": groups[orient[1]]}
        found = conf["confirmed"] is True
        if conf["confirmed"] is None:
            undecided.append(_confirmation_undecided(conf))
        least = {
            **describe(spec),
            "accuracy_selection": float((dec[:ns] == y_s).mean()),
            "gap_selection": best_key[0],
            "confirmation": _summary(dec[ns:], y_c, gc_c, groups, keep),
            **conf,
        }
    verdict: Optional[str] = VERDICT_FOUND if found else (None if undecided else VERDICT_NONE)
    return {
        "status": STATUS_MEASURED,
        "reason": None,
        **common,
        "verdict": verdict,
        "verdict_reason": "; ".join(undecided) if verdict is None else None,
        "statement": (
            _undecided_text(undecided) if verdict is None else _verdict_text(found, "retrain")
        ),
        "split": split,
        "search": {
            "model_class": model_class,
            "param_grid": {k_: list(v) for k_, v in (param_grid or {}).items()},
            "feature_sets": [list(s_) for s_ in sets],
            "feature_sets_skipped": skipped_sets,
            "n_seeds": int(n_seeds),
            "n_resamples": int(n_resamples),
            "max_models": int(max_models),
            "n_models_fitted": int(len(fitted) + 1),
            "budget_exhausted": bool(exhausted),
        },
        "rashomon_set": {
            "size": int(len(members) + 1),
            "rule": (f"selection-row accuracy at least the reference's minus {tolerance:g}"),
        },
        "reference": reference,
        "least_disparate": least,
        "multiplicity": mult,
        "groups": list(groups),
        "groups_below_minimum": below,
        "features_used": prep["features_used"],
        "features_skipped": prep["features_skipped"],
        "limits": list(LIMITS),
    }


def _outputs(
    s: np.ndarray,
    ref: np.ndarray,
    ref_desc: str,
    y: np.ndarray,
    gc: np.ndarray,
    groups: List[str],
    strata: np.ndarray,
    common: Dict[str, Any],
    *,
    metric: str,
    tolerance: float,
    min_improvement: float,
    n_thresholds: int,
    alpha: float,
    confidence_level: float,
    n_bootstrap: int,
    min_group_size: int,
    random_state: int,
) -> Dict[str, Any]:
    k = len(groups)
    se, co = _stratified_split(strata, [0.5, 0.5], random_state)
    keep = _group_keep(gc[co], k, min_group_size) & _group_keep(gc[se], k, min_group_size)
    below = [{"group": groups[i]} for i in range(k) if not keep[i]]
    split = {
        "method": "stratified by group and label",
        "seed": int(random_state),
        "selection_rows": int(len(se)),
        "confirmation_rows": int(len(co)),
    }
    if keep.sum() < 2:
        return _refuse(
            f"fewer than two groups hold {min_group_size} rows in each half",
            split=split,
            groups_below_minimum=below,
            **common,
        )
    s_s, s_c, y_s, y_c, gc_s, gc_c = s[se], s[co], y[se], y[co], gc[se], gc[co]
    ref_s, ref_c = ref[se], ref[co]
    acc_ref = float((ref_s == y_s).mean())
    qs = np.linspace(0.0, 1.0, int(n_thresholds) + 2)[1:-1]
    draws = _bootstrap_indices(
        np.array([f"{a}|{b}" for a, b in zip(gc_c, y_c)]), n_bootstrap, random_state + 1
    )
    level = 1.0 - alpha / 2.0  # Bonferroni over the two families

    idx = [i for i in range(k) if keep[i]]
    # Groups outside the search keep the reference decision; they count towards
    # accuracy but not towards the gap (as in _metrics).
    out_rows = ~np.isin(gc_s, idx)
    const_correct = float((ref_s[out_rows] == y_s[out_rows]).sum())

    def thresholds_aware() -> Tuple[List[np.ndarray], Optional[str]]:
        per = [np.unique(np.quantile(s_s[gc_s == i], qs)) for i in idx]
        size = int(np.prod([len(t) for t in per]))
        if size > _MAX_COMBINATIONS:
            return [], (
                f"{size} threshold combinations over {len(idx)} groups exceed the budget "
                f"of {_MAX_COMBINATIONS:,}; declare fewer groups or fewer thresholds"
            )
        return per, None

    def decide(thr: np.ndarray, sc: np.ndarray, gcs: np.ndarray, rf: np.ndarray) -> np.ndarray:
        t = thr[gcs]
        d = (sc >= t).astype(float)
        # A group outside the search keeps the reference decision.
        return np.where(np.isinf(t), rf, d)

    families = []
    any_found = False
    for name, label_, attribute_aware in (
        ("attribute_blind", "one threshold for everyone", False),
        ("attribute_aware", "one threshold per group", True),
    ):
        reason = None
        if attribute_aware:
            per, reason = thresholds_aware()
        else:
            ts = np.unique(np.quantile(s_s, qs))
            per = [ts for _ in idx]
        if reason is not None:
            families.append(
                {
                    "family": name,
                    "description": label_,
                    "status": STATUS_COULD_NOT_CHECK,
                    "reason": reason,
                    "uses_protected_attribute": attribute_aware,
                }
            )
            continue
        if attribute_aware:
            combo = _cartesian([len(t) for t in per])
        else:
            combo = np.repeat(np.arange(len(per[0]))[:, None], len(idx), axis=1)
        tables = [
            _count_table(s_s[gc_s == i], y_s[gc_s == i], per[pos]) for pos, i in enumerate(idx)
        ]
        acc_s, gap_s = _evaluate(tables, combo, metric, len(y_s), const_correct)

        def thresholds_of(j: int) -> np.ndarray:
            t = np.full(k, np.inf)
            for pos, i in enumerate(idx):
                t[i] = per[pos][combo[j, pos]]
            return t

        n_cands = int(combo.shape[0])
        in_set = np.flatnonzero(acc_s >= acc_ref - tolerance)
        if len(in_set) > _MAX_MEMBERS_READ:
            pick = np.random.default_rng(random_state).choice(
                len(in_set), _MAX_MEMBERS_READ, replace=False
            )
            read = in_set[np.sort(pick)]
            sampled = True
        else:
            read, sampled = in_set, False
        members_mult = [decide(thresholds_of(int(j)), s_c, gc_c, ref_c) for j in read]
        mult = _multiplicity(
            ref_c, members_mult, y_c, gc_c, groups, keep, metric, draws, confidence_level
        )
        mult["set_size"] = int(len(in_set) + 1)
        mult["members_read"] = int(len(members_mult))
        mult["members_sampled"] = sampled
        if sampled:
            mult["sampling_note"] = (
                f"ambiguity, discrepancy and the gap range are read on a seeded sample of "
                f"{len(read)} of the {len(in_set)} near-optimal threshold choices, so they "
                "can only be lower than over the whole set"
            )
        ref_gap = _gap(_metrics(ref_s, y_s, gc_s, k, keep), metric)
        least = None
        found = False
        orient = _orientation(ref_s, y_s, gc_s, k, keep, metric)
        if ref_gap is None or orient is None:
            # THE SEARCH WAS SKIPPED, NOT EMPTY (P2 audit, 2026-11-29). With the
            # ratio metric a group the reference never selects has log rate
            # -inf, the orientation is None and the search was skipped with no
            # reason while the family read "none found in this search"; the
            # difference metric on the same rows found and confirmed an
            # alternative with a 0.73 reduction.
            families.append(
                {
                    "family": name,
                    "description": label_,
                    "status": STATUS_COULD_NOT_CHECK,
                    "reason": _orientation_refusal(ref_s, y_s, gc_s, groups, keep, metric),
                    "uses_protected_attribute": attribute_aware,
                    "verdict": None,
                    "n_candidates": n_cands,
                    "multiplicity": mult,
                }
            )
            continue
        verdict_reason = None
        if len(in_set):
            # Smallest gap first, then the higher accuracy.
            j = int(in_set[np.lexsort((-acc_s[in_set], gap_s[in_set]))[0]])
            if gap_s[j] < ref_gap:
                thr_j = thresholds_of(int(j))
                alt_c = decide(thr_j, s_c, gc_c, ref_c)
                conf = _confirm(
                    ref_c,
                    alt_c,
                    y_c,
                    gc_c,
                    k,
                    keep,
                    metric,
                    draws,
                    level,
                    tolerance,
                    min_improvement,
                    orient,
                )
                conf["reduction"]["orientation"] = {
                    "higher": groups[orient[0]],
                    "lower": groups[orient[1]],
                }
                found = conf["confirmed"] is True
                if conf["confirmed"] is None:
                    verdict_reason = _confirmation_undecided(conf)
                least = {
                    "thresholds": {
                        groups[i]: (None if np.isinf(thr_j[i]) else float(thr_j[i]))
                        for i in range(k)
                    },
                    "accuracy_selection": float(acc_s[j]),
                    "gap_selection": float(gap_s[j]),
                    "confirmation": _summary(alt_c, y_c, gc_c, groups, keep),
                    **conf,
                }
        any_found = any_found or found
        families.append(
            {
                "family": name,
                "description": label_,
                "status": STATUS_MEASURED,
                "uses_protected_attribute": attribute_aware,
                "n_candidates": n_cands,
                "verdict": (VERDICT_FOUND if found else (None if verdict_reason else VERDICT_NONE)),
                "verdict_reason": verdict_reason,
                "least_disparate": least,
                "multiplicity": mult,
            }
        )
    found_in = [f["family"] for f in families if f.get("verdict") == VERDICT_FOUND]
    # Three states, never two: "none found" only when every family searched and
    # tested what it found. A family that could not be searched or whose best
    # candidate could not be confirmed either way leaves the search undecided.
    undecided = [
        f"{f['family']}: {f.get('reason') or f.get('verdict_reason')}"
        for f in families
        if f.get("verdict") is None
    ]
    top: Optional[str] = VERDICT_FOUND if any_found else (None if undecided else VERDICT_NONE)
    statement = _undecided_text(undecided) if top is None else _verdict_text(any_found, "outputs")
    return {
        "status": STATUS_MEASURED,
        "reason": None,
        **common,
        "verdict": top,
        "verdict_reason": "; ".join(undecided) if top is None else None,
        "found_in": found_in,
        "statement": statement
        + (
            " It was found only by using the protected attribute at decision time."
            if found_in == ["attribute_aware"]
            else ""
        ),
        "split": split,
        "correction": "bonferroni over the two families",
        "family_size": 2,
        "search": {
            "n_thresholds": int(n_thresholds),
            "threshold_grid": "quantiles of the selection-row scores",
        },
        "reference": {
            "description": ref_desc,
            "accuracy_selection": acc_ref,
            "confirmation": _summary(ref_c, y_c, gc_c, groups, keep),
        },
        "rashomon_rule": f"selection-row accuracy at least the reference's minus {tolerance:g}",
        "families": families,
        "groups": list(groups),
        "groups_below_minimum": below,
        "limits": list(LIMITS),
    }
