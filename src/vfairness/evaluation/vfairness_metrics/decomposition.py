"""Explained and unexplained parts of a gap, over declared legitimate factors (G-21).

A gap between two groups can come from differences in the factors the
decision may legitimately use (composition) or from the groups being treated
differently at the same factors. :func:`disparity_decomposition` splits the
gap into the two with one of three methods:

* ``"kitagawa"`` (Kitagawa 1955) for a rate over categorical cells: the
  composition component (the groups are spread differently over the cells)
  and the rate component (the groups' rates differ within the cells), each
  weighted symmetrically, summing exactly to the gap on the cells both groups
  occupy.
* ``"oaxaca"`` (Oaxaca 1973; Blinder 1973) for a mean, continuous or 0/1:
  the two-fold decomposition against a reference coefficient vector (by
  default the pooled regression with a group indicator, as Jann 2008
  recommends), with the explained part split per covariate in own code
  (statsmodels' ``OaxacaBlinder`` reports totals only), or the three-fold
  decomposition (endowments, coefficients, interaction) on request.
* ``"risk_adjusted"`` (Jung, Corbett-Davies, Shroff and Goel, preprint): a
  model of legitimate risk (the outcome the decision should track) is fitted
  on the factors with cross-fitting, and the decision is regressed on the
  group and a spline of the estimated risk only, so factors that do not bear
  on risk cannot absorb the gap (included-variable bias).

Every part carries a bootstrap interval (resampled within each group). The
unexplained part is a bound on discrimination, not a measurement of it: it
also holds every factor that was not declared, and a declared factor can
itself carry discrimination. A factor declared a mediator and not resolving
raises an included-variable warning (Gaebler et al. 2022): conditioning on it
can hide the discrimination that runs through it.

References:
    - Kitagawa, E. M. (1955). Components of a difference between two rates.
      JASA 50(272).
    - Oaxaca, R. (1973). Male-female wage differentials in urban labor
      markets. International Economic Review 14(3).
    - Blinder, A. S. (1973). Wage discrimination: reduced form and structural
      estimates. Journal of Human Resources 8(4).
    - Jann, B. (2008). The Blinder-Oaxaca decomposition for linear regression
      models. The Stata Journal 8(4).
    - Jung, J., Corbett-Davies, S., Shroff, R., & Goel, S. Omitted and
      included variable bias in tests for disparate impact. arXiv:1809.05651
      (preprint).
    - Gaebler, J., et al. (2022). A causal framework for observational
      studies of discrimination. Statistics and Public Policy 9(1).
"""

from __future__ import annotations

import hashlib
import math
import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ._stats_engine import finite_or_none

Values = Union[Sequence[Any], np.ndarray, pd.Series]

METHODS = ("kitagawa", "oaxaca", "risk_adjusted")

#: The sentence every result carries.
BOUND_STATEMENT = (
    "The unexplained part bounds discrimination and does not measure it: it also holds the "
    "effect of every factor that was not declared, and a declared factor can itself carry "
    "discrimination."
)


def _design(cov: pd.DataFrame) -> Tuple[np.ndarray, List[str], Dict[str, List[int]]]:
    """Numeric design matrix with a constant, column names and, per covariate,
    the columns it became (a categorical covariate becomes its dummies)."""
    parts: List[np.ndarray] = [np.ones((len(cov), 1))]
    names = ["(intercept)"]
    owner: Dict[str, List[int]] = {}
    for c in cov.columns:
        v = cov[c]
        if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v):
            owner[str(c)] = [len(names)]
            parts.append(v.to_numpy(dtype=float)[:, None])
            names.append(str(c))
        else:
            d = pd.get_dummies(v.astype(str), prefix=str(c), drop_first=True, dtype=float)
            owner[str(c)] = list(range(len(names), len(names) + d.shape[1]))
            parts.append(d.to_numpy())
            names.extend(d.columns.astype(str))
    return np.column_stack(parts), names, owner


def _ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return np.asarray(beta, dtype=float)


def _oaxaca(
    y: np.ndarray,
    X: np.ndarray,
    is_f: np.ndarray,
    reference: str,
    three_fold: bool,
) -> Dict[str, Any]:
    """Point decomposition; gap = mean(focal) - mean(comparison)."""
    Xf, Xc = X[is_f], X[~is_f]
    bf, bc = _ols(y[is_f], Xf), _ols(y[~is_f], Xc)
    mf, mc = Xf.mean(axis=0), Xc.mean(axis=0)
    gap = float(y[is_f].mean() - y[~is_f].mean())
    if three_fold:
        endow = (mf - mc) * bc
        coefs = mc * (bf - bc)
        inter = (mf - mc) * (bf - bc)
        return {
            "gap": gap,
            "explained": float(endow.sum()),
            "unexplained": float(coefs.sum() + inter.sum()),
            "coefficients": float(coefs.sum()),
            "interaction": float(inter.sum()),
            "detail": endow,
        }
    if reference == "pooled":
        Xp = np.column_stack([X, is_f.astype(float)])
        bstar = _ols(y, Xp)[: X.shape[1]]
    elif reference == "focal":
        bstar = bf
    else:
        bstar = bc
    detail = (mf - mc) * bstar
    explained = float(detail.sum())
    return {"gap": gap, "explained": explained, "unexplained": gap - explained, "detail": detail}


def _kitagawa(y: np.ndarray, codes: np.ndarray, is_f: np.ndarray, n_cells: int) -> Dict[str, Any]:
    """Composition and rate components over the cells both groups occupy.

    ``codes`` numbers each row's cell from 0 to ``n_cells - 1``; counts and
    sums per cell come from ``np.bincount``, so a bootstrap draw costs one
    pass over the rows.
    """
    nf_k = np.bincount(codes[is_f], minlength=n_cells).astype(float)
    nc_k = np.bincount(codes[~is_f], minlength=n_cells).astype(float)
    sf_k = np.bincount(codes[is_f], weights=y[is_f], minlength=n_cells)
    sc_k = np.bincount(codes[~is_f], weights=y[~is_f], minlength=n_cells)
    both = (nf_k > 0) & (nc_k > 0)
    nf, nc = float(nf_k[both].sum()), float(nc_k[both].sum())
    if nf and nc:
        cf, cc = nf_k[both] / nf, nc_k[both] / nc
        rf, rc = sf_k[both] / nf_k[both], sc_k[both] / nc_k[both]
        comp = float(np.sum((cf - cc) * (rf + rc) / 2.0))
        rate = float(np.sum((rf - rc) * (cf + cc) / 2.0))
        gap_cs = float(sf_k[both].sum() / nf - sc_k[both].sum() / nc)
    else:
        # No cell holds both groups: there is nothing to decompose, so both parts
        # are unmeasured, never a measured 0.0 (P2 audit, 2026-11-29).
        comp = rate = float("nan")
        gap_cs = float("nan")
    return {
        "gap": gap_cs,
        "explained": comp,
        "unexplained": rate,
        "cells": int(np.sum((nf_k + nc_k) > 0)),
        "cells_common": int(both.sum()),
        "off_support": {
            "focal": float(1 - nf / max(int(is_f.sum()), 1)),
            "comparison": float(1 - nc / max(int((~is_f).sum()), 1)),
        },
    }


def _collinear_with_group(
    X: np.ndarray, is_f: np.ndarray, owner: Mapping[str, List[int]]
) -> Optional[str]:
    """Why the group indicator lies in the span of the design, or None.

    When the factors reproduce the group exactly, the regression cannot tell a
    factor's effect from the group's, least squares picks one split out of
    infinitely many, and the explained share is whatever that pick happens to
    be.
    """
    d = is_f.astype(float)
    rank = np.linalg.matrix_rank(X)
    if np.linalg.matrix_rank(np.column_stack([X, d])) > rank:
        return None
    named = [
        c
        for c, cols in owner.items()
        if np.linalg.matrix_rank(np.column_stack([X[:, [0] + list(cols)], d]))
        == np.linalg.matrix_rank(X[:, [0] + list(cols)])
    ]
    which = f"the factor(s) {named} reproduce" if named else "the factors together reproduce"
    return (
        f"{which} the group indicator exactly (perfect collinearity), so the gap cannot "
        "be split between the factors and the group: least squares would pick one split "
        "out of infinitely many, and the explained share would depend on how the factor "
        "is coded. Remove the factor, or use one that is not a relabelling of the group"
    )


def _risk_basis(r: np.ndarray) -> np.ndarray:
    from sklearn.preprocessing import SplineTransformer

    if np.std(r) == 0:
        return np.ones((len(r), 1))
    st = SplineTransformer(n_knots=5, degree=3, include_bias=True)
    return np.asarray(st.fit_transform(r[:, None]), dtype=float)


RISK_MODELS = ("logistic", "boosting")


def _cross_fitted_risk(
    target: np.ndarray, X: np.ndarray, n_folds: int, random_state: int, model: str = "logistic"
) -> np.ndarray:
    """Out-of-fold estimate of E[target | factors].

    ``"logistic"`` (linear regression for a numeric target) on standardised
    factors, or ``"boosting"`` (histogram gradient boosting) for a risk that
    is not linear in the factors. A noisy risk estimate leaves part of the
    factors' effect unadjusted, and the group term absorbs it, so the
    smoother model is the default.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    binary = set(np.unique(target).tolist()) <= {0.0, 1.0}
    out = np.empty(len(target))
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    for tr, te in kf.split(X):
        if binary:
            clf = (
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                if model == "logistic"
                else HistGradientBoostingClassifier(max_iter=100, random_state=random_state)
            )
            clf.fit(X[tr], target[tr])
            out[te] = clf.predict_proba(X[te])[:, 1]
        else:
            reg = (
                make_pipeline(StandardScaler(), LinearRegression())
                if model == "logistic"
                else HistGradientBoostingRegressor(max_iter=100, random_state=random_state)
            )
            reg.fit(X[tr], target[tr])
            out[te] = reg.predict(X[te])
    return out


def _adjusted_gap(y: np.ndarray, basis: np.ndarray, is_f: np.ndarray) -> Dict[str, Any]:
    gap = float(y[is_f].mean() - y[~is_f].mean())
    X = np.column_stack([basis, is_f.astype(float)])
    beta = _ols(y, X)
    adj = float(beta[-1])
    return {"gap": gap, "explained": gap - adj, "unexplained": adj}


def _ci(res: Any) -> Optional[List[float]]:
    lo, hi = float(res.lower_bound), float(res.upper_bound)
    return [lo, hi] if math.isfinite(lo) and math.isfinite(hi) else None


def _why_no_interval(res: Any, n_bootstrap: int) -> str:
    """Why ``stratified_bootstrap_ci`` returned no bounds, in words. Each cause
    is one of its NaN exits, recognised by the note it leaves in metadata."""
    meta = getattr(res, "metadata", None) or {}
    note = str(meta.get("warning", ""))
    if "identical" in note:
        return "every bootstrap replicate gave the same gap, so no sampling variation was observed"
    if "one row" in note:
        return "every resampling stratum holds a single row, so no resampling variation is possible"
    # Too few replicates, or replicates that are not finite numbers: the bootstrap
    # family's one rule states its own reason, with the counts (G2-R2, 2026-12-01).
    if meta.get("could_not_check_reason"):
        return str(meta["could_not_check_reason"])
    return "no interval was estimated for the gap"


def disparity_decomposition(
    outcome: Values,
    group: Values,
    covariates: Union[pd.DataFrame, Mapping[str, Values]],
    *,
    focal: Any,
    comparison: Any,
    method: str = "oaxaca",
    reference: str = "pooled",
    three_fold: bool = False,
    risk_target: Optional[Values] = None,
    risk_model: str = "logistic",
    roles: Optional[Mapping[str, Mapping[str, Any]]] = None,
    n_bootstrap: int = 999,
    confidence: float = 0.95,
    n_folds: int = 5,
    random_state: int = 0,
    min_group_size: int = 30,
) -> Dict[str, Any]:
    """Split the gap ``mean(focal) - mean(comparison)`` into explained and unexplained.

    Args:
        outcome: The outcome or decision per row (0/1 or numeric).
        group: The group per row; only ``focal`` and ``comparison`` rows are read.
        covariates: The declared legitimate factors, one column each.
        focal: The group whose gap is decomposed.
        comparison: The group it is compared with.
        method: ``"kitagawa"`` (categorical cells; a numeric factor is cut
            into quintiles), ``"oaxaca"`` or ``"risk_adjusted"``.
        reference: For Oaxaca, whose coefficients price the factors:
            ``"pooled"`` (default, the pooled regression with a group
            indicator), ``"focal"`` or ``"comparison"``.
        three_fold: For Oaxaca, the endowments, coefficients and interaction
            parts instead of the two-fold split.
        risk_target: For ``risk_adjusted``, the outcome the decision should
            track (repayment, recidivism), one value per row; required.
        risk_model: For ``risk_adjusted``, the cross-fitted risk model:
            ``"logistic"`` (default) or ``"boosting"``. The adjusted gap is
            only as good as the risk estimate: what the model misses of the
            factors' effect stays in the group term.
        roles: Per covariate, its causal role as declared (``{"role":
            "mediator", "resolving": False}``); a mediator that is not
            resolving raises an included-variable warning in the result.
        n_bootstrap: Resamples (within each group) behind every interval.
        confidence: Level of the intervals.
        n_folds: Cross-fitting folds of the risk model.
        random_state: Seed of the resamples and the risk model.
        min_group_size: Each group needs at least this many rows.

    Returns:
        A dict with ``available``, ``status`` (``unexplained_shown`` when the
        unexplained interval excludes zero, ``not_shown`` when it does not,
        ``could_not_check``), ``method``, ``n``, ``n_per_group``, ``gap``,
        ``explained`` and ``unexplained`` (each value and interval),
        ``explained_share`` (value and interval, None where the gap is too
        close to zero for a share to mean anything), method details
        (``by_covariate`` for Oaxaca, ``coefficients`` and ``interaction``
        for three-fold, ``cells`` and ``off_support`` for Kitagawa, the risk
        model for risk-adjusted), ``warnings`` (included-variable bias),
        ``reading`` and ``statement`` (the bound sentence).
    """
    from ._statistics import stratified_bootstrap_ci
    from .stratified import stratum_labels

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if risk_model not in RISK_MODELS:
        raise ValueError(f"risk_model must be one of {RISK_MODELS}")
    if reference not in ("pooled", "focal", "comparison"):
        raise ValueError("reference must be 'pooled', 'focal' or 'comparison'")
    cov = covariates if isinstance(covariates, pd.DataFrame) else pd.DataFrame(dict(covariates))
    cov = cov.reset_index(drop=True)
    y_all = pd.to_numeric(pd.Series(outcome).reset_index(drop=True), errors="coerce")
    g_all = pd.Series(group).reset_index(drop=True).map(lambda v: None if pd.isna(v) else str(v))
    if not (len(y_all) == len(g_all) == len(cov)):
        raise ValueError("outcome, group and covariates must have the same length")
    if method == "risk_adjusted" and risk_target is None:
        raise ValueError("method 'risk_adjusted' needs risk_target, the outcome risk is read on")
    f_s, c_s = str(focal), str(comparison)
    if f_s == c_s:
        raise ValueError("focal and comparison must be two different groups")
    keep = g_all.isin([f_s, c_s]) & y_all.notna() & cov.notna().all(axis=1)
    rt: Optional[pd.Series] = None
    if risk_target is not None:
        rt = pd.to_numeric(pd.Series(risk_target).reset_index(drop=True), errors="coerce")
        keep &= rt.notna()
    n_dropped = int((g_all.isin([f_s, c_s]) & ~keep).sum())
    y = y_all[keep].to_numpy(dtype=float)
    is_f = (g_all[keep] == f_s).to_numpy()
    covk = cov[keep].reset_index(drop=True)

    flags: List[str] = []
    for c, r in (roles or {}).items():
        if str(r.get("role", "")).lower() == "mediator" and not r.get("resolving", False):
            if c in cov.columns:
                flags.append(
                    f"included-variable bias: '{c}' is declared a mediator and not resolving; "
                    "conditioning on it can hide discrimination that runs through it "
                    "(Gaebler et al. 2022), so the unexplained part may understate it"
                )
    base: Dict[str, Any] = {
        "test": "disparity_decomposition",
        "method": method,
        "focal_group": f_s,
        "comparison_group": c_s,
        "covariates": [str(c) for c in cov.columns],
        "n": int(len(y)),
        "n_dropped": n_dropped,
        "n_per_group": {f_s: int(is_f.sum()), c_s: int((~is_f).sum())},
        "warnings": flags,
        "statement": BOUND_STATEMENT,
        "confidence": float(confidence),
    }
    if is_f.sum() < min_group_size or (~is_f).sum() < min_group_size:
        return {
            "available": False,
            "status": "could_not_check",
            "reason": f"each group needs at least {min_group_size} rows with every factor",
            **base,
        }

    point: Dict[str, Any]
    stat: Callable[[np.ndarray, str], float]
    extra: Dict[str, Any] = {}
    if method == "oaxaca":
        X, names, owner = _design(covk)
        # A FACTOR THAT IS THE GROUP UNDER ANOTHER NAME (P2 audit, 2026-11-29).
        # With x equal to the group indicator, the pooled reference published an
        # explained share of 0.50, the comparison reference and the three-fold
        # split 0.0, and 5x + 3 gave 0.685 on the same rows, each as a measured
        # 'unexplained_shown' with no warning.
        collinear = _collinear_with_group(X, is_f, owner)
        if collinear is not None:
            return {
                "available": False,
                "status": "could_not_check",
                "reason": collinear,
                **base,
            }
        point = _oaxaca(y, X, is_f, reference, three_fold)

        def stat(idx: np.ndarray, part: str) -> float:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return float(_oaxaca(y[idx], X[idx], is_f[idx], reference, three_fold)[part])

        detail = point["detail"]
        extra["by_covariate"] = {
            c: float(sum(detail[i] for i in cols)) for c, cols in owner.items()
        }
        extra["reference"] = "comparison (three-fold)" if three_fold else reference
        extra["decomposition"] = "three-fold" if three_fold else "two-fold"
        extra["by_covariate_basis"] = (
            "the explained part per covariate (its mean difference priced at the reference "
            "coefficients); the unexplained part is not split per covariate, because for a "
            "categorical factor that split depends on the omitted category"
        )
        extra["design_columns"] = names
    elif method == "kitagawa":
        parts = []
        bases = []
        for c in covk.columns:
            lab, how = stratum_labels(covk[c])
            parts.append(lab.astype(str).to_numpy())
            bases.append(f"'{c}' {how}")
        cells = np.array(["|".join(t) for t in zip(*parts)], dtype=object)
        _keys, codes = np.unique(cells, return_inverse=True)
        n_cells = len(_keys)
        point = _kitagawa(y, codes, is_f, n_cells)
        if point["cells_common"] == 0:
            # Nothing was decomposed. This returned available True, status
            # not_shown and explained and unexplained 0.0 with intervals [0, 0]
            # for 200 rows in each group that share no cell (P2 audit,
            # 2026-11-29); off_support 1.0 for both groups said so in a warning
            # line only.
            return {
                "available": False,
                "status": "could_not_check",
                "reason": (
                    "no cell of the factors holds rows of both groups, so there is no "
                    "common support to compare the groups on and nothing to decompose"
                ),
                **base,
                "cells": point["cells"],
                "cells_common": 0,
                "off_support": point["off_support"],
            }

        def stat(idx: np.ndarray, part: str) -> float:
            return float(_kitagawa(y[idx], codes[idx], is_f[idx], n_cells)[part])

        extra.update(
            {
                "cells": point["cells"],
                "cells_common": point["cells_common"],
                "off_support": point["off_support"],
                "cell_basis": "; ".join(bases),
                "weights": "symmetric (Kitagawa 1955): each component weighted by the mean of "
                "the two groups' rates or shares",
            }
        )
        if point["off_support"]["focal"] > 0 or point["off_support"]["comparison"] > 0:
            flags.append(
                "some rows sit in cells only one group occupies; the decomposition covers the "
                "common cells, and gap is the gap on those cells"
            )
    else:
        X, names, _owner = _design(covk)
        assert rt is not None
        target = rt[keep].to_numpy(dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            risk = _cross_fitted_risk(target, X[:, 1:], n_folds, random_state, risk_model)
        basis = _risk_basis(risk)
        point = _adjusted_gap(y, basis, is_f)

        def stat(idx: np.ndarray, part: str) -> float:
            return float(_adjusted_gap(y[idx], basis[idx], is_f[idx])[part])

        fit_quality: Dict[str, Any] = {}
        if set(np.unique(target).tolist()) <= {0.0, 1.0} and len(np.unique(target)) == 2:
            from sklearn.metrics import roc_auc_score

            fit_quality = {
                "out_of_fold_auc": float(roc_auc_score(target, risk)),
                "out_of_fold_brier": float(np.mean((risk - target) ** 2)),
            }
        extra["risk_model"] = {
            "estimator": (
                "logistic regression on standardised factors"
                if risk_model == "logistic"
                else "histogram gradient boosting"
            )
            + ", cross-fitted",
            "fit": fit_quality,
            "folds": int(n_folds),
            "factors": [str(c) for c in cov.columns],
            "adjustment": "cubic spline of the estimated risk (5 knots)",
            "interval_note": "intervals resample the second stage with the estimated risk held "
            "fixed, so they leave out the risk model's own uncertainty",
            "caveat": "what the risk model misses of the factors' effect stays in the "
            "unexplained part",
        }

    # Every interval below is drawn with the same seed, so each part sees the
    # same resamples; a draw's parts are computed once and reused.
    seen: Dict[bytes, Dict[str, float]] = {}

    def cached(idx: np.ndarray, part: str) -> float:
        key = hashlib.sha1(np.ascontiguousarray(idx).tobytes(), usedforsecurity=False).digest()
        if key not in seen:
            seen[key] = {p: stat(idx, p) for p in ("gap", "explained", "unexplained")}
        return seen[key][part]

    idx = np.arange(len(y))
    strata = np.where(is_f, f_s, c_s)
    ci: Dict[str, Optional[List[float]]] = {}
    gap_res: Any = None

    def _part(name: str) -> Callable[[np.ndarray, np.ndarray], float]:
        return lambda d, _g: cached(d, name)

    for part in ("gap", "explained", "unexplained"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = stratified_bootstrap_ci(
                idx,
                strata,
                _part(part),
                n_bootstrap=n_bootstrap,
                confidence_level=confidence,
                random_state=random_state,
            )
        ci[part] = _ci(res)
        if part == "gap":
            gap_res = res

    gap = float(point["gap"])
    expl = float(point["explained"])
    unex = float(point["unexplained"])
    out: Dict[str, Any] = {
        "available": True,
        **base,
        **extra,
        "gap": {"value": gap, "ci": ci["gap"]},
        "explained": {"value": expl, "ci": ci["explained"]},
        "unexplained": {"value": unex, "ci": ci["unexplained"]},
    }
    if three_fold and method == "oaxaca":
        out["coefficients"] = {"value": finite_or_none(point["coefficients"])}
        out["interaction"] = {"value": finite_or_none(point["interaction"])}
    gap_ci = ci["gap"]
    if gap_ci is not None and (gap_ci[0] > 0 or gap_ci[1] < 0):
        share = expl / gap

        def share_stat(d: np.ndarray, _g: np.ndarray) -> float:
            gg = cached(d, "gap")
            return cached(d, "explained") / gg if gg != 0 else float("nan")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sres = stratified_bootstrap_ci(
                idx,
                strata,
                share_stat,
                n_bootstrap=n_bootstrap,
                confidence_level=confidence,
                random_state=random_state,
            )
        out["explained_share"] = {"value": share, "ci": _ci(sres)}
    else:
        # TWO DIFFERENT REASONS FOR NO SHARE (P4, 2026-11-29). "The gap's interval
        # reaches zero" was said for both, and it is false when there is no
        # interval at all: a gap of exactly 1.0 between a focal group whose
        # outcome is always 1 and a comparison group whose outcome is always 0
        # resamples to 1.0 every time, and it was reported as an interval that
        # reaches zero. Each cause of a missing interval now says its own name.
        out["explained_share"] = {
            "value": None,
            "ci": None,
            "reason": (
                f"the gap's interval was not estimated ({_why_no_interval(gap_res, n_bootstrap)}), "
                f"so no share of the gap is defined"
                if gap_ci is None
                else "the gap's interval reaches zero, so a share of it would mean nothing"
            ),
        }
    uci = ci["unexplained"]
    if uci is None:
        status = "could_not_check"
    elif uci[0] > 0 or uci[1] < 0:
        status = "unexplained_shown"
    else:
        status = "not_shown"
    out["status"] = status
    out["available"] = status != "could_not_check"
    words = {
        "unexplained_shown": "a part the declared factors do not explain is shown",
        "not_shown": "no part beyond the declared factors is shown",
        "could_not_check": "the parts could not be read",
    }[status]
    out["reading"] = (
        f"The gap between '{f_s}' and '{c_s}' is {gap:+.4g}; the declared factors explain "
        f"{expl:+.4g} and {unex:+.4g} is unexplained ({method}): {words}. {BOUND_STATEMENT}"
    )
    return out
