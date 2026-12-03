"""A disparity split into direct, indirect and spurious parts from declared roles.

G-26b (2026-11-25). The other functions of this package need a full causal
graph. This one needs only what an analyst can usually say: which columns are
confounders (Z: they are not caused by the protected attribute, and they act on
the outcome) and which are mediators (W: the attribute may act on them). That is
the standard fairness model (SFM) of Plecko and Bareinboim, over a binary
attribute X, Z, W and the outcome Y, with no hidden confounding between the
groups of variables and no structure assumed inside Z or inside W.

The observed gap between the focal group x1 and the reference group x0,
``TV = E[Y | x1] - E[Y | x0]``, is returned as three parts that add up to it,
each a contrast of the x-specific counterfactual means (Plecko and Bareinboim,
Definition 33 and Theorem 34 of arXiv:2207.11385v1, where
``TV = x-DE_{x0,x1}(y|x0) - x-IE_{x1,x0}(y|x0) - x-SE_{x1,x0}(y)``):

* direct ``= E[Y_{x1, W_x0} | x0] - E[Y_x0 | x0]`` (x-DE): the reference
  group's outcome if the attribute alone were switched to the focal value, its
  mediators kept as they are;
* indirect ``= E[Y_x1 | x0] - E[Y_{x1, W_x0} | x0]`` (minus x-IE): the part
  that runs through the mediators;
* spurious ``= E[Y | x1] - E[Y_x1 | x0]`` (minus x-SE): the part that comes
  from the groups differing in their confounders.

Under the SFM the counterfactual means are identified by the mediation formula
(Pearl, 2001): ``E[Y_{x1, W_x0} | x0]`` is the mean, over the reference
group's rows, of ``E[Y | x1, z, w]`` at each row's own z and w, and
``E[Y_x1 | x0]`` the mean over the same rows of ``E[Y | x1, z]``. Both
regressions are fitted on the focal group's rows only, so every interaction
with the attribute is kept. Each part carries a bootstrap interval (rows
resampled within each group, both models refitted).

Sensitivity to an unmeasured confounder: each part's E-value (VanderWeele and
Ding, 2017) on its risk ratio, the ratio of the two counterfactual means it
contrasts (a 0/1 outcome), or exp(0.91 d) for a numeric outcome. It is read as
for a total effect; bounds made for path-specific effects (Wu, Zhang and Wu,
2019) are not implemented. Mediators declared ``resolving`` (a legitimate
pathway, business necessity) are named on the indirect part; the indirect part
is not split between resolving and other mediators, which would need the order
among the mediators.

Reference:
    Plecko, D., & Bareinboim, E. (2024). Causal fairness analysis. Foundations
    and Trends in Machine Learning (arXiv:2207.11385).
    Zhang, J., & Bareinboim, E. (2018). Fairness in decision-making: the causal
    explanation formula. AAAI.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .graph_tests import _count_setting, e_value_from_risk_ratio

ESTIMATORS = ("linear", "boosting")
METHOD = "standard_fairness_model_plug_in"
PARTS = ("total", "direct", "indirect", "spurious")

_DEFINITIONS = {
    "total": "E[Y | focal] - E[Y | reference]: the observed gap",
    "direct": (
        "E[Y_(focal, W_reference) | reference] - E[Y | reference]: the reference group's "
        "outcome with the attribute alone switched, its mediators kept"
    ),
    "indirect": (
        "E[Y_focal | reference] - E[Y_(focal, W_reference) | reference]: the part through "
        "the mediators"
    ),
    "spurious": (
        "E[Y | focal] - E[Y_focal | reference]: the part from the groups differing in "
        "their confounders"
    ),
}
_NOTATION = {
    "total": "TV_{x0,x1}(y)",
    "direct": "x-DE_{x0,x1}(y|x0)",
    "indirect": "-x-IE_{x1,x0}(y|x0)",
    "spurious": "-x-SE_{x1,x0}(y)",
}


def _design(frame: pd.DataFrame, cols: Sequence[str], reference: pd.DataFrame) -> np.ndarray:
    """Numeric columns as they are, other columns one-hot over the levels in ``reference``."""
    return _design_owned(frame, cols, reference)[0]


def _design_owned(
    frame: pd.DataFrame, cols: Sequence[str], reference: pd.DataFrame
) -> Tuple[np.ndarray, List[str]]:
    """The design of :func:`_design` and, per design column, the column it comes from."""
    parts: List[np.ndarray] = []
    owners: List[str] = []
    for c in cols:
        s = frame[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            parts.append(s.to_numpy(dtype=float)[:, None])
            owners.append(c)
        else:
            levels = sorted(reference[c].astype(str).unique())
            v = s.astype(str).to_numpy()
            parts.append(
                np.column_stack([(v == lv).astype(float) for lv in levels[1:]])
                if len(levels) > 1
                else np.zeros((len(s), 0))
            )
            owners.extend([c] * max(len(levels) - 1, 0))
    if not parts:
        return np.zeros((len(frame), 0)), owners
    return np.column_stack(parts), owners


def _tied(
    rows: pd.DataFrame, cols: Sequence[str], is_focal: np.ndarray, levels_from: pd.DataFrame
) -> Tuple[List[str], int]:
    """The columns whose effect in the focal group the reference rows ask about and the
    focal rows cannot show, and how many reference rows ask; ([], 0) when there are none.

    G2 audit (2026-12-01): with a mediator the group fully determines (W = 1 in every
    focal row, 0 in every reference row) the focal fit cannot see W move, so
    E[Y | focal, W = 0] is whatever the fit's arbitrary choice gives: the direct
    part read the whole gap (2.495 with a tight interval and an E-value) and the
    indirect part 0.0, where the true split 1.0 / 1.5 cannot be told from the data.
    A reference row's prediction is determined only when its design row lies in the
    row space of the focal rows' design (with the intercept); a column constant in
    the focal group, or columns tied to each other there, leave a direction that the
    focal rows never move along, and a reference row that moves along it is the
    question no fit can answer.
    """
    if not cols:
        return [], 0
    X, owners = _design_owned(rows, cols, levels_from)
    if X.shape[1] == 0 or not is_focal.any() or is_focal.all():
        return [], 0
    focal = X[is_focal]
    mu, sd = focal.mean(axis=0), focal.std(axis=0)
    sd[sd == 0] = 1.0
    A = np.column_stack([np.ones(len(focal)), (focal - mu) / sd])
    B = np.column_stack([np.ones(int((~is_focal).sum())), (X[~is_focal] - mu) / sd])
    # Economy size when the rows outnumber the columns: vt is then square and its
    # trailing rows span the null space, and no rows-by-rows U is built.
    _, s, vt = np.linalg.svd(A, full_matrices=A.shape[0] < A.shape[1])
    tol = (s.max() if s.size else 0.0) * max(A.shape) * np.finfo(float).eps
    null = vt[int((s > tol).sum()) :]
    if not len(null):
        return [], 0
    load = np.abs(B @ null.T)
    asked = load > 1e-8 * np.maximum(1.0, np.linalg.norm(B, axis=1))[:, None]
    n_rows = int(asked.any(axis=1).sum())
    if not n_rows:
        return [], 0
    directions = null[asked.any(axis=0)]
    named = {owners[j] for j in range(X.shape[1]) if np.abs(directions[:, j + 1]).max() > 1e-8}
    return [c for c in cols if c in named], n_rows


def _tied_reason(focal: str, names: Sequence[str], n_rows: int) -> str:
    return (
        f"not identified: in the focal group '{focal}' the values of {list(names)} are constant "
        f"or tied to each other, and {n_rows} reference row(s) hold values of them that no "
        f"focal row holds together (as when the group fully determines a mediator), so the "
        f"focal group's rows cannot show how the outcome would move there; not reported"
    )


def _fit_predict(
    X_fit: np.ndarray, y_fit: np.ndarray, X_new: np.ndarray, binary: bool, estimator: str, seed: int
) -> np.ndarray:
    """Fitted E[Y | covariates] on ``X_fit`` rows, predicted at ``X_new``."""
    if X_fit.shape[1] == 0:
        return np.full(len(X_new), float(np.mean(y_fit)))
    if binary and len(np.unique(y_fit)) < 2:
        return np.full(len(X_new), float(np.mean(y_fit)))
    if estimator == "boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        if binary:
            clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
            clf.fit(X_fit, y_fit.astype(int))
            return clf.predict_proba(X_new)[:, 1]
        reg = HistGradientBoostingRegressor(max_iter=200, random_state=seed)
        reg.fit(X_fit, y_fit)
        return reg.predict(X_new)
    mu = X_fit.mean(axis=0)
    sd = X_fit.std(axis=0)
    sd[sd == 0] = 1.0
    A, B = (X_fit - mu) / sd, (X_new - mu) / sd
    if binary:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=1e4, max_iter=2000)
        clf.fit(A, y_fit.astype(int))
        return clf.predict_proba(B)[:, 1]
    from sklearn.linear_model import LinearRegression

    return LinearRegression().fit(A, y_fit).predict(B)


def _means(
    rows: pd.DataFrame,
    y: np.ndarray,
    is_focal: np.ndarray,
    Z: Sequence[str],
    W: Sequence[str],
    binary: bool,
    estimator: str,
    seed: int,
    levels_from: pd.DataFrame,
) -> Dict[str, float]:
    f, r = is_focal, ~is_focal
    XZW = _design(rows, list(Z) + list(W), levels_from)
    XZ = _design(rows, list(Z), levels_from)
    m_cross = float(np.mean(_fit_predict(XZW[f], y[f], XZW[r], binary, estimator, seed)))
    m_switch = (
        float(np.mean(_fit_predict(XZ[f], y[f], XZ[r], binary, estimator, seed)))
        if W or Z
        else float(np.mean(y[f]))
    )
    if not W:
        m_cross = m_switch
    return {
        "focal": float(np.mean(y[f])),
        "reference": float(np.mean(y[r])),
        "focal_switched_with_reference_mediators": m_cross,
        "focal_switched": m_switch,
    }


def _parts(m: Dict[str, float]) -> Dict[str, float]:
    return {
        "total": m["focal"] - m["reference"],
        "direct": m["focal_switched_with_reference_mediators"] - m["reference"],
        "indirect": m["focal_switched"] - m["focal_switched_with_reference_mediators"],
        "spurious": m["focal"] - m["focal_switched"],
    }


def _e_value(num: float, den: float, binary: bool, sd: float) -> Optional[float]:
    return _e_value_with_reason(num, den, binary, sd)[0]


def _e_value_with_reason(
    num: float, den: float, binary: bool, sd: float
) -> Tuple[Optional[float], Optional[str]]:
    """The E-value of a part, or None and why it is not defined."""
    if binary:
        # A risk of exactly 1 (a group whose rows are all favourable) is a risk, and
        # the ratio is defined: G2 audit (2026-12-01), it was refused with no reason
        # while e_value_for_estimate accepts it (0.6 against 1.0 is E 2.72).
        if not (0.0 < num <= 1.0 and 0.0 < den <= 1.0):
            return None, (
                f"the two risks contrasted are {num:.4g} and {den:.4g}; a risk ratio needs "
                f"both above 0 and at most 1, so no E-value is defined"
            )
        value = e_value_from_risk_ratio(num / den)
        if value is None:
            return None, f"the risk ratio {num / den:.4g} gives no E-value a float can hold"
        return value, None
    if sd <= 0 or not math.isfinite(sd):
        return None, "the outcome has no spread, so the standardised difference is not defined"
    # exp() raises OverflowError above about 709.78 and gives 0.0 below about
    # -745, so an extreme standardised difference escaped as an exception
    # (leftovers wave, 2026-11-30). The bounds e_value_for_estimate uses: no
    # risk ratio a float can hold, so no E-value.
    exponent = 0.91 * (num - den) / sd
    if not -745.0 < exponent < 709.0:
        return None, (
            "the standardised difference is too large for a risk ratio a float can hold, "
            "so no E-value is defined"
        )
    value = e_value_from_risk_ratio(math.exp(exponent))
    if value is None:
        return None, "the risk ratio gives no E-value a float can hold"
    return value, None


def decompose_disparity_by_roles(
    df: pd.DataFrame,
    outcome: str,
    attribute: str,
    *,
    confounders: Sequence[str] = (),
    mediators: Sequence[str] = (),
    resolving: Sequence[str] = (),
    focal: Any = None,
    reference: Any = None,
    favourable_value: Any = None,
    estimator: str = "linear",
    n_bootstrap: int = 400,
    confidence_level: float = 0.95,
    min_group_size: int = 30,
    random_state: int = 0,
) -> Dict[str, Any]:
    """The gap between two groups as direct, indirect and spurious parts.

    Args:
        df: The rows.
        outcome: A two-valued outcome (read as the favourable share) or a numeric one.
        attribute: The protected attribute; two of its groups are compared.
        confounders: Columns the attribute does not cause that act on the outcome (Z).
        mediators: Columns the attribute may act on (W).
        resolving: Mediators declared a legitimate pathway; named, never removed.
        focal, reference: The compared groups. Default: the reference is the
            largest group and the focal group the one with the lowest mean
            outcome among the others; the result says which basis was used.
        favourable_value: The favourable value of a two-valued outcome; without
            it a 0/1 outcome reads 1 as favourable and says so.
        estimator: ``"linear"`` (logistic regression for a two-valued outcome,
            least squares otherwise) or ``"boosting"`` (gradient-boosted trees).
        n_bootstrap: Resamples for the intervals (0: none). Below 20 usable
            resamples no interval is computed: ``shown`` is then None, not False,
            and the statement says the interval was not computed.
        confidence_level: Of the intervals.
        min_group_size: Fewest complete rows each compared group needs (an
            integer of at least 2).
        random_state: Seed of the resampling and of the boosted trees.

    Returns:
        A dict with ``status`` (``measured`` or ``could_not_check``), ``reason``,
        ``focal_group``, ``reference_group`` and their basis, ``parts`` (``total``,
        ``direct``, ``indirect``, ``spurious``; each with ``value``, ``ci``,
        ``shown`` (the interval excludes 0), ``share`` of the total where the
        total's interval excludes 0, ``definition``, ``notation`` and, for direct
        and indirect, ``e_value``, with ``e_value_reason`` when it is None),
        ``counterfactual_means``, ``roles``, ``warnings``, ``statement`` and
        ``limits``. A part whose counterfactual mean the focal group's rows cannot
        determine (a confounder or mediator constant in the focal group, or tied
        to another there, at values the reference rows do not share, as when the
        group fully determines a mediator) has ``value`` None and a ``reason``,
        and so does its counterfactual mean; the total gap is always reported.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}, not {estimator!r}")
    if not 0.0 < float(confidence_level) < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1")
    # P2 audit (2026-11-29): a NaN or 0 floor measured a 3-row group (``n < nan``
    # is False), and a negative or fractional resample count reached range().
    min_group_size = _count_setting(
        min_group_size, "min_group_size", 2, "decompose_disparity_by_roles"
    )
    n_bootstrap = _count_setting(n_bootstrap, "n_bootstrap", 0, "decompose_disparity_by_roles")
    Z = [str(c) for c in confounders]
    W = [str(c) for c in mediators]
    R = [str(c) for c in resolving]
    out: Dict[str, Any] = {
        "method": METHOD,
        "outcome": str(outcome),
        "attribute": str(attribute),
        "roles": {"confounders": Z, "mediators": W, "resolving": R},
        "estimator": estimator,
        "confidence_level": float(confidence_level),
        "limits": [
            "The split holds only if the declared roles are right: every common cause of the "
            "attribute's groups and the outcome is a declared confounder, there is no hidden "
            "confounding between the groups of variables, and no confounder is caused by the "
            "attribute.",
            "The E-value is read as for a total effect; it is an approximate guide for a direct "
            "or indirect part, not a bound for path-specific effects.",
            "The intervals are percentile bootstrap intervals with both outcome models refitted; "
            "on planted data the direct part's 95% interval held the true value in about 93% "
            "of runs at 4,000 rows, so read a part whose interval only just excludes 0 with care.",
            "A protected attribute is not a manipulable cause; the counterfactual means are a "
            "way of splitting a measured gap, not a claim about what a person would have been.",
        ],
    }

    def refuse(reason: str) -> Dict[str, Any]:
        out.update(status="could_not_check", reason=reason)
        return out

    needed = [str(outcome), str(attribute)] + Z + W
    absent = [c for c in needed if c not in df.columns]
    if absent:
        return refuse(f"column(s) {absent} are not in the frame")
    overlap = sorted(set(Z) & set(W))
    if overlap:
        return refuse(f"{overlap} are declared both confounder and mediator")
    if str(attribute) in Z + W or str(outcome) in Z + W:
        return refuse("the attribute and the outcome cannot also be a confounder or a mediator")
    not_mediators = [c for c in R if c not in W]
    if not_mediators:
        return refuse(f"resolving {not_mediators} must be declared mediators")
    rows = df[needed].copy()
    # An infinite value is left out as an empty cell is, and counted: kept, an inf
    # outcome was published as a measured total gap of inf (P2 audit, 2026-11-29).
    infinite: Dict[str, int] = {}
    for c in needed:
        if pd.api.types.is_numeric_dtype(rows[c]) and not pd.api.types.is_bool_dtype(rows[c]):
            cells = np.isinf(rows[c].to_numpy(dtype=float, na_value=np.nan))
            if cells.any():
                infinite[c] = int(cells.sum())
                rows.loc[cells, c] = np.nan
    rows = rows.dropna()
    out["n_rows_dropped"] = int(len(df) - len(rows))
    yraw = rows[str(outcome)]
    values = pd.unique(yraw)
    if len(values) == 2:
        binary = True
        if favourable_value is None:
            if set(pd.to_numeric(pd.Series(values), errors="coerce").tolist()) == {0.0, 1.0}:
                favourable_value, basis = 1, "assumed: 1 is favourable"
            else:
                return refuse(
                    "a two-valued outcome that is not 0/1 needs its favourable_value declared"
                )
        else:
            basis = "declared"
        if not any(str(v) == str(favourable_value) for v in values):
            return refuse(f"favourable_value {favourable_value!r} is not a value of '{outcome}'")
        y_all = (yraw.astype(str) == str(favourable_value)).to_numpy(dtype=float)
        out.update(
            outcome_kind="favourable share",
            favourable_value=favourable_value,
            direction_basis=basis,
        )
    elif pd.api.types.is_numeric_dtype(yraw) and len(values) > 2:
        binary = False
        y_all = yraw.to_numpy(dtype=float)
        out.update(outcome_kind="mean")
    else:
        return refuse(f"'{outcome}' has one value, or is text with more than two values")
    groups = rows[str(attribute)].astype(str)
    counts = groups.value_counts()
    if reference is None:
        reference, ref_basis = str(counts.index[0]), "the largest group"
    else:
        reference, ref_basis = str(reference), "declared"
    if focal is None:
        others = [g for g in counts.index if g != reference and counts[g] >= min_group_size]
        if not others:
            return refuse("no other group holds enough rows to compare with the reference")
        means = {g: float(np.mean(y_all[(groups == g).to_numpy()])) for g in others}
        focal, focal_basis = min(means, key=lambda g: (means[g], g)), "the lowest mean outcome"
    else:
        focal, focal_basis = str(focal), "declared"
    if focal == reference:
        return refuse("the focal and the reference group are the same group")
    out.update(
        focal_group=focal,
        reference_group=reference,
        focal_basis=focal_basis,
        reference_basis=ref_basis,
    )
    keep = groups.isin([focal, reference]).to_numpy()
    rows, y = rows.loc[keep].reset_index(drop=True), y_all[keep]
    is_focal = (rows[str(attribute)].astype(str) == focal).to_numpy()
    n_f, n_r = int(is_focal.sum()), int((~is_focal).sum())
    out["n_per_group"] = {focal: n_f, reference: n_r}
    out["n"] = int(len(rows))
    if min(n_f, n_r) < min_group_size:
        return refuse(
            f"a compared group has fewer than {min_group_size} complete rows ({focal}: {n_f}, "
            f"{reference}: {n_r})"
        )
    warnings_: List[str] = []
    if infinite:
        warnings_.append(
            "rows holding an infinite value were left out as missing: "
            + ", ".join(f"'{c}' ({k} row(s))" for c, k in sorted(infinite.items()))
        )
    # Which counterfactual means the focal rows determine (see _tied). The direct
    # part reads E[Y | focal, z, w] at the reference rows, the spurious part
    # E[Y | focal, z]; the indirect part is their difference, 0 by construction
    # without a mediator. The total gap is observed and always reported.
    switch_tied, n_switch = _tied(rows, Z, is_focal, rows)
    cross_tied, n_cross = _tied(rows, Z + W, is_focal, rows) if W else (switch_tied, n_switch)
    unidentified: Dict[str, str] = {}
    if cross_tied:
        reason = _tied_reason(focal, cross_tied, n_cross)
        unidentified["direct"] = reason
        if W:
            unidentified["indirect"] = reason
    if switch_tied:
        reason = _tied_reason(focal, switch_tied, n_switch)
        unidentified.setdefault("spurious", reason)
        if W:
            unidentified.setdefault("indirect", reason)
    tied_columns = set(cross_tied) | set(switch_tied)
    focal_rows = rows.loc[is_focal]
    for c in Z + W:
        if c in tied_columns:
            continue  # not extrapolated: those parts are not reported (warned below)
        s = rows[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            lo, hi = float(focal_rows[c].min()), float(focal_rows[c].max())
            outside = int(((s[~is_focal] < lo) | (s[~is_focal] > hi)).sum())
        else:
            seen = set(focal_rows[c].astype(str))
            outside = int((~s[~is_focal].astype(str).isin(seen)).sum())
        if outside:
            warnings_.append(
                f"{outside} reference row(s) have a value of '{c}' outside the focal group's "
                "range or levels; their counterfactual means are extrapolated"
            )
    for reason in dict.fromkeys(unidentified.values()):
        named = [k for k in ("direct", "indirect", "spurious") if unidentified.get(k) == reason]
        warnings_.append(f"the {' and '.join(named)} part(s) are {reason}")
    try:
        means = _means(rows, y, is_focal, Z, W, binary, estimator, random_state, rows)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return refuse(f"the outcome models could not be fitted: {exc}")
    point = _parts(means)
    out["counterfactual_means"] = {
        k: (
            None
            if (k == "focal_switched_with_reference_mediators" and "direct" in unidentified)
            or (k == "focal_switched" and "spurious" in unidentified)
            else v
        )
        for k, v in means.items()
    }
    rng = np.random.default_rng(random_state)
    draws: List[Dict[str, float]] = []
    idx_f, idx_r = np.flatnonzero(is_focal), np.flatnonzero(~is_focal)
    for b in range(int(n_bootstrap)):
        idx = np.concatenate([rng.choice(idx_f, len(idx_f)), rng.choice(idx_r, len(idx_r))])
        sub = rows.iloc[idx].reset_index(drop=True)
        try:
            m = _means(sub, y[idx], is_focal[idx], Z, W, binary, estimator, random_state + b, rows)
        except (ValueError, np.linalg.LinAlgError):
            continue
        d = _parts(m)
        d.update({f"m_{k}": v for k, v in m.items()})
        draws.append(d)
    out["n_bootstrap"] = int(n_bootstrap)
    out["n_bootstrap_used"] = len(draws)
    lo_q, hi_q = (1 - confidence_level) / 2, 1 - (1 - confidence_level) / 2

    ci_floor = max(20, int(0.9 * max(n_bootstrap, 1)))

    def ci(key: str) -> Optional[List[float]]:
        vals = np.array([d[key] for d in draws if math.isfinite(d[key])])
        if len(vals) < ci_floor:
            return None
        return [float(np.quantile(vals, lo_q)), float(np.quantile(vals, hi_q))]

    sd = float(np.std(y, ddof=1))
    total_ci = ci("total")
    total_shown = bool(total_ci is not None and (total_ci[0] > 0 or total_ci[1] < 0))
    parts: Dict[str, Dict[str, Any]] = {}
    for k in PARTS:
        if k in unidentified:
            # Key kept, nothing measured: the value would be the fit's arbitrary
            # choice, and so would every resample's.
            parts[k] = {
                "value": None,
                "ci": None,
                "shown": None,
                "reason": unidentified[k],
                "definition": _DEFINITIONS[k],
                "notation": _NOTATION[k],
                "share": {"value": None, "reason": unidentified[k]},
            }
            continue
        interval = ci(k)
        entry: Dict[str, Any] = {
            "value": float(point[k]),
            "ci": interval,
            # THREE STATES (P2 audit, 2026-11-29). With n_bootstrap 0 or 10 there is
            # no interval, and False here read "not shown to differ from 0" word for
            # word like a measured null on a 3,000-row frame with a clear gap. None:
            # nothing was checked.
            "shown": (None if interval is None else bool(interval[0] > 0 or interval[1] < 0)),
            "definition": _DEFINITIONS[k],
            "notation": _NOTATION[k],
        }
        if k != "total":
            if total_ci is None:
                entry["share"] = {
                    "value": None,
                    "reason": "the total gap's interval was not computed, so no share is defined",
                }
            elif total_shown and abs(point["total"]) > 1e-12:
                shares = np.array([d[k] / d["total"] for d in draws if abs(d["total"]) > 1e-12])
                entry["share"] = {
                    "value": float(point[k] / point["total"]),
                    "ci": (
                        [float(np.quantile(shares, lo_q)), float(np.quantile(shares, hi_q))]
                        if len(shares) >= 20
                        else None
                    ),
                }
            else:
                entry["share"] = {
                    "value": None,
                    "reason": "the total gap's interval reaches 0, so no share is defined",
                }
        parts[k] = entry
    for k, (num, den) in (
        ("direct", (means["focal_switched_with_reference_mediators"], means["reference"])),
        ("indirect", (means["focal_switched"], means["focal_switched_with_reference_mediators"])),
    ):
        why: Optional[str]
        if k in unidentified:
            value, why = None, unidentified[k]
        else:
            value, why = _e_value_with_reason(num, den, binary, sd)
        parts[k]["e_value"] = value
        if why is not None:
            parts[k]["e_value_reason"] = why
    if not W:
        parts["indirect"]["note"] = "no mediator declared, so this part is 0 by construction"
    if not Z:
        parts["spurious"]["note"] = "no confounder declared, so this part is 0 by construction"
    if R:
        parts["indirect"]["resolving"] = R
        parts["indirect"]["resolving_reading"] = (
            "every declared mediator is resolving: the indirect part runs through pathways "
            "declared legitimate"
            if set(R) == set(W)
            else "the indirect part runs through resolving and other mediators together; it is "
            "not split between them"
        )
    out["parts"] = parts
    out["warnings"] = warnings_
    out["status"] = "measured"
    out["statement"] = _statement(parts, focal, reference, len(draws), ci_floor)
    return out


def _statement(
    parts: Dict[str, Dict[str, Any]],
    focal: str,
    reference: str,
    n_used: int = 0,
    needed: int = 20,
) -> str:
    if parts["total"]["ci"] is None:
        return (
            f"The gap between '{focal}' and '{reference}' is {parts['total']['value']:.4g}. Its "
            f"interval was not computed ({n_used} usable resample(s), at least {needed} needed), "
            f"so whether it or any part differs from 0 was not checked."
        )
    shown = [k for k in ("direct", "indirect", "spurious") if parts[k]["shown"]]
    head = (
        f"The gap between '{focal}' and '{reference}' is "
        + ("shown" if parts["total"]["shown"] else "not shown to differ from 0")
        + "."
    )
    if not shown:
        return head + " No part is shown to differ from 0 with its interval."
    return head + " Parts shown to differ from 0 with their intervals: " + ", ".join(shown) + "."
