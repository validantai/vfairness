"""Proxy use in a linear model: the program of Yeom, Datta and Fredrikson.

G-25b (2026-11-25). ``assess_proxy_use`` reads proxy use feature by feature on
any model through an additive decomposition. For a model whose score is linear
in its inputs, Yeom, Datta and Fredrikson (NeurIPS 2018) give an exact search
over every COMPONENT of the model: a weighted part of its terms,
``P = a1 b1 X1 + ... + an bn Xn`` with each ``ai`` in [0, 1] (Definition 1). A
proxy may therefore be a mix of several inputs, none of which is a proxy on its
own. The definitions, as the paper states them:

* association ``Asc(P, Z) = Cov(P, Z)^2 / (Var(P) Var(Z))``, the squared
  Pearson correlation with the protected attribute (Definition 2);
* influence ``Infl(P) = Var(P) / Var(Y_hat)``, the share of the score's
  variance the component carries; it can exceed 1 (Definition 3);
* the model has (epsilon, delta)-proxy use of Z when some component has
  ``Asc >= epsilon`` and ``Infl >= delta`` (Definition 4).

The search follows Section 3. Problem 2 (maximise ``c'a`` with ``ci`` the
standard deviation of the term ``bi Xi``, over the box and the second-order cone
``Asc >= epsilon`` of one sign) is convex, and its optimum bounds the influence
from above (Theorem 2): when ``c'a < sqrt(delta Var(Y_hat))`` for both signs,
NO component is a proxy, which is how ``not_used`` is decided. Problem 1 (the
exact influence) is not convex; it is searched from several starts, and a
component it returns that passes both thresholds is a witness. A business-
necessity exemption follows Section 4: a proxy is non-exempt when a proxy
remains with every exempt input's weight set to 0 (Theorem 3), or when its
association exceeds the exempt inputs' own association by ``tolerance``
(Definition 6; the paper names one exempt variable, here the strongest of the
declared ones is used).

Beyond the paper. The paper works on population covariances and has no test.
Here the witness is searched on one half of the rows and confirmed on the
other: its association and influence (and, with exemptions, its margin over
the exempt inputs) must clear the thresholds with a one-sided bootstrap lower
bound on the held-out rows, Bonferroni-corrected over the attribute's levels.
Only a confirmed witness is reported as ``used_by_model``. A logistic model is
read on its linear predictor (the log-odds), an extension the paper does not
make. The paper has no removal step; ``association_without_component`` (the
model's association after the component is taken out) is a description, not a
repair. The states are those of ``assess_proxy_use``.

Reference:
    Yeom, S., Datta, A., & Fredrikson, M. (2018). Hunting for discriminatory
    proxies in linear regression models. NeurIPS. arXiv:1810.07155.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from vfairness import _association as _assoc

from ._encoding import _complete_rows
from .proxy_use import (
    STATE_COULD_NOT_CHECK,
    STATE_NOT_USED,
    STATE_USED,
    STATE_USED_DECLARED_LEGITIMATE,
    STATUS_COULD_NOT_CHECK,
    STATUS_MEASURED,
)

#: The thresholds the paper recommends not to exceed much (Section 5).
DEFAULT_EPSILON = 0.05
DEFAULT_DELTA = 0.05
#: Association tolerance of the exemption (Definition 6); the paper gives no value.
DEFAULT_EXEMPTION_TOLERANCE = 0.01

LINKS = ("identity", "logit")
METHOD = "yeom_datta_fredrikson_2018_linear_proxy_program"
_TOL = 1e-9
_STATE_ORDER = (STATE_USED, STATE_USED_DECLARED_LEGITIMATE, STATE_COULD_NOT_CHECK, STATE_NOT_USED)


def _coefficients(model_or_coefficients: Any) -> Dict[str, float]:
    """Feature to coefficient, from a mapping or a fitted linear estimator.

    A coefficient that is not a finite number is refused: it made every term and
    every covariance NaN, and the result read status ``measured`` beside a NaN
    ``model_association`` (G2 consolidation, 2026-12-01).
    """
    coefs = _coefficients_as_read(model_or_coefficients)
    bad = [k for k, v in coefs.items() if not np.isfinite(v)]
    if bad:
        raise ValueError(
            f"the coefficient of {bad} is not a finite number, so the model's scores, and "
            "every association and influence read from them, are undefined"
        )
    return coefs


def _coefficients_as_read(model_or_coefficients: Any) -> Dict[str, float]:
    if isinstance(model_or_coefficients, Mapping):
        return {str(k): float(v) for k, v in model_or_coefficients.items()}
    coef = getattr(model_or_coefficients, "coef_", None)
    names = getattr(model_or_coefficients, "feature_names_in_", None)
    if coef is None or names is None:
        raise ValueError(
            "coefficients must be a mapping of feature to coefficient, or a fitted linear "
            "estimator with coef_ and feature_names_in_ (fitted on a DataFrame)"
        )
    arr = np.asarray(coef, dtype=float)
    if arr.ndim == 2:
        if arr.shape[0] != 1:
            raise ValueError("a multi-class linear model has no single score; pass one row")
        arr = arr[0]
    return {str(n): float(c) for n, c in zip(names, arr)}


class _Moments:
    """Sample moments of the model's terms and one coded attribute."""

    def __init__(self, terms: np.ndarray, z: np.ndarray):
        n = terms.shape[0]
        tc = terms - terms.mean(axis=0)
        zc = z - z.mean()
        self.M = (tc.T @ tc) / (n - 1)
        self.g = (tc.T @ zc) / (n - 1)
        self.var_z = float(zc @ zc) / (n - 1)
        self.c = np.sqrt(np.clip(np.diag(self.M), 0.0, None))
        ones = np.ones(terms.shape[1])
        self.var_y = float(ones @ self.M @ ones)

    def association(self, a: np.ndarray) -> Optional[float]:
        vp = float(a @ self.M @ a)
        if vp <= 1e-300 or self.var_z <= 0:
            return None
        return float((a @ self.g) ** 2 / (vp * self.var_z))

    def influence(self, a: np.ndarray) -> Optional[float]:
        if self.var_y <= 0:
            return None
        return float(a @ self.M @ a) / self.var_y


def _cone(m: _Moments, s: int, eps: float):
    """The convex constraint s a'g / (sqrt(eps) sd_z) - sqrt(a'Ma) >= 0 and its gradient."""
    k = s / (np.sqrt(eps) * np.sqrt(m.var_z))
    tiny = 1e-14 * max(float(np.max(np.diag(m.M))), 1e-300)

    def fun(a: np.ndarray) -> float:
        return float(k * (a @ m.g) - np.sqrt(a @ m.M @ a + tiny))

    def jac(a: np.ndarray) -> np.ndarray:
        return k * m.g - (m.M @ a) / np.sqrt(a @ m.M @ a + tiny)

    return fun, jac


def _starts(n: int, fixed_zero: Sequence[int], n_random: int, rng: np.random.Generator):
    free = [i for i in range(n) if i not in set(fixed_zero)]
    out = [np.ones(n), np.full(n, 0.5)]
    for i in free:
        e = np.zeros(n)
        e[i] = 1.0
        out.append(e)
    out.extend(rng.random(n) for _ in range(n_random))
    for a in out:
        a[list(fixed_zero)] = 0.0
    return out


def _solve(
    m: _Moments,
    s: int,
    eps: float,
    fixed_zero: Sequence[int],
    exact: bool,
    n_random: int,
    rng: np.random.Generator,
) -> Tuple[float, Optional[np.ndarray]]:
    """Best feasible value and its weights for Problem 2 (exact=False) or Problem 1."""
    n = m.M.shape[0]
    bounds = [(0.0, 0.0) if i in set(fixed_zero) else (0.0, 1.0) for i in range(n)]
    cfun, cjac = _cone(m, s, eps)
    if exact:

        def obj(a: np.ndarray) -> float:
            return -float(a @ m.M @ a)

        def grad(a: np.ndarray) -> np.ndarray:
            return -2.0 * (m.M @ a)

    else:

        def obj(a: np.ndarray) -> float:
            return -float(m.c @ a)

        def grad(a: np.ndarray) -> np.ndarray:
            return -m.c

    best_val, best_a = 0.0, None
    for a0 in _starts(n, fixed_zero, n_random, rng):
        res = minimize(
            obj,
            a0,
            jac=grad,
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": cfun, "jac": cjac}],
            method="SLSQP",
            options={"maxiter": 300, "ftol": 1e-12},
        )
        a = np.clip(np.asarray(res.x, dtype=float), 0.0, 1.0)
        a[list(fixed_zero)] = 0.0
        asc = m.association(a)
        if asc is None or asc < eps - 1e-7 or s * float(a @ m.g) < 0:
            continue
        val = float(a @ m.M @ a) if exact else float(m.c @ a)
        if val > best_val:
            best_val, best_a = val, a
    return best_val, best_a


def _bound_rules_out(
    m: _Moments, eps: float, delta: float, fixed_zero: Sequence[int], rng: np.random.Generator
) -> Dict[str, Any]:
    """Theorem 2: Problem 2's optimum under sqrt(delta Var(Y_hat)) for both signs."""
    need = float(np.sqrt(delta * m.var_y))
    signs = {}
    for s in (1, -1):
        v, _a = _solve(m, s, eps, fixed_zero, exact=False, n_random=2, rng=rng)
        signs["positive" if s == 1 else "negative"] = {
            "bound": v,
            "rules_out": bool(v < need * (1 - 1e-9)),
        }
    return {
        "threshold": need,
        "signs": signs,
        "rules_out": all(x["rules_out"] for x in signs.values()),
    }


def _witness(
    m: _Moments, eps: float, delta: float, fixed_zero: Sequence[int], rng: np.random.Generator
) -> Optional[Dict[str, Any]]:
    """The proxy component to confirm, or None when the search finds none.

    Problem 1 at the threshold itself returns the most influential component,
    which sits on the association boundary and could never be confirmed on
    other rows. So the search climbs a ladder of association levels (epsilon
    times 1.25^k) and keeps, of every component passing both thresholds, the
    one whose weaker margin, min(Asc / epsilon, Infl / delta), is largest.
    """
    best: Optional[Dict[str, Any]] = None
    level = eps
    # The cone of one sign only narrows as the level rises: a sign with no
    # passing component at one level has none at any higher level.
    signs = [1, -1]
    while level <= 1.0 and signs:
        found_here = False
        for s in list(signs):
            _v2, a2 = _solve(m, s, level, fixed_zero, exact=False, n_random=0, rng=rng)
            if a2 is None or (m.influence(a2) or 0.0) <= 0.0:
                signs.remove(s)
                continue
            _v1, a1 = _solve(m, s, level, fixed_zero, exact=True, n_random=4, rng=rng)
            passed = False
            for a in (a1, a2):
                if a is None:
                    continue
                infl, asc = m.influence(a), m.association(a)
                if infl is None or asc is None or infl < delta or asc < eps:
                    continue
                found_here = passed = True
                margin = min(asc / eps, infl / delta)
                if best is None or margin > best["margin"]:
                    best = {
                        "alpha": a,
                        "sign": s,
                        "influence": infl,
                        "association": asc,
                        "margin": margin,
                    }
            if not passed:
                signs.remove(s)
        if not found_here:
            break
        level *= 1.25
    return best


def _component(names: List[str], beta: np.ndarray, a: np.ndarray) -> List[Dict[str, Any]]:
    return [
        {"feature": names[i], "alpha": float(a[i]), "coefficient": float(beta[i])}
        for i in np.argsort(-a)
        if a[i] > 1e-6
    ]


def _lower(values: np.ndarray, level: float) -> Optional[float]:
    v = values[np.isfinite(values)]
    if len(v) < max(20, int(0.9 * len(values))):
        return None
    return float(np.quantile(v, level))


def _confirm(
    terms: np.ndarray,
    z: np.ndarray,
    a: np.ndarray,
    exempt_idx: Sequence[int],
    eps: float,
    delta: float,
    margin: Optional[float],
    level: float,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """The fixed component's association and influence on held-out rows, with lower bounds."""

    def stats(t: np.ndarray, zz: np.ndarray) -> Tuple[float, float, float]:
        if np.std(zz) == 0:
            return np.nan, np.nan, np.nan
        mm = _Moments(t, zz)
        asc = mm.association(a)
        infl = mm.influence(a)
        ex = (
            max((mm.association(_unit(len(a), i)) or 0.0) for i in exempt_idx)
            if exempt_idx
            else 0.0
        )
        return (
            np.nan if asc is None else asc,
            np.nan if infl is None else infl,
            np.nan if asc is None else asc - ex,
        )

    asc, infl, gap = stats(terms, z)
    n = len(z)
    draws = np.full((n_bootstrap, 3), np.nan)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        draws[b] = stats(terms[idx], z[idx])
    lo_asc, lo_infl, lo_gap = (_lower(draws[:, j], level) for j in range(3))
    ok = (
        lo_asc is not None
        and lo_infl is not None
        and lo_asc >= eps
        and lo_infl >= delta
        and (margin is None or (lo_gap is not None and lo_gap >= margin))
    )
    out: Dict[str, Any] = {
        "n": int(n),
        "association": {"value": _f(asc), "lower_bound": lo_asc},
        "influence": {"value": _f(infl), "lower_bound": lo_infl},
        "confirmed": bool(ok),
        "bound_level": float(level),
    }
    if margin is not None:
        out["association_above_exempt"] = {"value": _f(gap), "lower_bound": lo_gap}
    return out


def _unit(n: int, i: int) -> np.ndarray:
    e = np.zeros(n)
    e[i] = 1.0
    return e


def _f(x: Any) -> Optional[float]:
    return float(x) if x is not None and np.isfinite(x) else None


def linear_proxy_use(
    df: pd.DataFrame,
    protected_attribute: str,
    coefficients: Any,
    *,
    link: str = "identity",
    epsilon: float = DEFAULT_EPSILON,
    delta: float = DEFAULT_DELTA,
    exempt: Optional[Mapping[str, str]] = None,
    exemption_tolerance: float = DEFAULT_EXEMPTION_TOLERANCE,
    holdout: float = 0.5,
    alpha: float = 0.05,
    n_bootstrap: int = 500,
    min_rows: int = 100,
    random_state: int = 0,
) -> Dict[str, Any]:
    """Whether a linear (or logistic) model has proxy use of one protected attribute.

    Args:
        df: Rows with ``protected_attribute`` and every input named in ``coefficients``.
        protected_attribute: The attribute Z. Two values: one coded reading. More
            values: one reading per value against the rest (Bonferroni over them).
            A numeric column with more than ten values is read as a number.
        coefficients: Feature to coefficient (the intercept left out), or a fitted
            scikit-learn linear model with ``coef_`` and ``feature_names_in_``.
            Every feature must be a numeric column (one-hot columns as they were fed).
        link: ``"identity"`` (linear regression) or ``"logit"`` (logistic
            regression, read on the log-odds; the paper covers only the first).
        epsilon, delta: The association and influence thresholds (Definition 4).
        exempt: Feature to the user's stated basis for using it (business
            necessity, Section 4 of the paper).
        exemption_tolerance: The paper's association tolerance epsilon'.
        holdout: Share of rows the witness is confirmed on; the rest search.
        alpha: One-sided level of the held-out lower bounds, before Bonferroni.
        n_bootstrap: Draws of the held-out bootstrap.
        min_rows: Fewest complete rows to run at all.
        random_state: Seed of the split, the search starts and the bootstrap.

    Returns:
        A dict with ``status`` (``measured`` or ``could_not_check``), ``reason``,
        ``state`` (the worst reading: ``used_by_model``, ``used_declared_legitimate``,
        ``could_not_check`` or ``not_used``), ``readings`` (one per coded value of
        the attribute, each with its ``state``, ``reason``, the Theorem 2
        ``bound``, the ``component`` found and its ``holdout`` confirmation),
        ``model_association``, the thresholds, the split and ``limits``.
    """
    if link not in LINKS:
        raise ValueError(f"link must be one of {LINKS}, not {link!r}")
    for name, v in (("epsilon", epsilon), ("delta", delta)):
        if not 0.0 < float(v) <= 1.0:
            raise ValueError(f"{name} must lie in (0, 1], not {v!r}")
    if not 0.0 < float(holdout) < 1.0:
        raise ValueError("holdout must lie strictly between 0 and 1")
    # A NaN row floor let 30 rows through to a 'not_used' clearance (len < NaN
    # is False), and a NaN alpha failed deep inside np.quantile (P2 audit).
    from vfairness.evaluation.vfairness_metrics._statistics import (
        validate_alpha,
        validate_parameter,
    )

    validate_parameter(
        min_rows, "min_rows", low=1.0, high=None, low_inclusive=True, fn="linear_proxy_use"
    )
    validate_alpha(alpha, fn="linear_proxy_use")
    # An association tolerance lies in [0, 1]; a NaN one was accepted and echoed
    # as a bare NaN (G2 audit, 2026-12-01).
    exemption_tolerance = validate_parameter(
        exemption_tolerance,
        "exemption_tolerance",
        low_inclusive=True,
        high_inclusive=True,
        fn="linear_proxy_use",
    )
    exempt_map = {str(k): str(v) for k, v in (exempt or {}).items()}
    out: Dict[str, Any] = {
        "method": METHOD,
        "protected_attribute": str(protected_attribute),
        "link": link,
        "scale": "score" if link == "identity" else "linear predictor (log-odds)",
        "epsilon": float(epsilon),
        "delta": float(delta),
        "exempt": exempt_map,
        "exemption_tolerance": float(exemption_tolerance),
        "alpha": float(alpha),
        "limits": [
            "Association and influence are measured on these rows' covariances; the program finds "
            "proxies of the model as it scores this population, not of the model everywhere.",
            "A component that is not found is not shown to be absent unless the Theorem 2 bound "
            "rules it out; only 'not_used' says that.",
            "Influence is variance-based: a component that shifts every score by the same amount "
            "has no influence under this definition.",
        ]
        + (
            [
                "A logistic model is read on its log-odds; the paper defines the measures for "
                "linear regression only."
            ]
            if link == "logit"
            else []
        ),
    }

    def refuse(reason: str) -> Dict[str, Any]:
        out.update(status=STATUS_COULD_NOT_CHECK, state=STATE_COULD_NOT_CHECK, reason=reason)
        out.setdefault("readings", [])
        return out

    try:
        coefs = _coefficients(coefficients)
    except ValueError as exc:
        return refuse(str(exc))
    coefs = {k: v for k, v in coefs.items() if v != 0.0}
    names = list(coefs)
    out["model_features"] = names
    if protected_attribute not in df.columns:
        return refuse(f"'{protected_attribute}' is not a column")
    if protected_attribute in coefs:
        return refuse(
            f"the model takes '{protected_attribute}' itself; that is direct use (the "
            "counterfactual flip), not a proxy"
        )
    missing = [c for c in names if c not in df.columns]
    if not names or missing:
        return refuse(
            "the model has no nonzero coefficient"
            if not names
            else f"model input(s) {missing} are not columns of the frame"
        )
    non_numeric = [
        c
        for c in names
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])
    ]
    if non_numeric:
        return refuse(
            f"input(s) {non_numeric} are not numeric; pass the columns the model was fitted on "
            "(one-hot columns as numbers)"
        )
    unknown_exempt = [e for e in exempt_map if e not in coefs]
    out["exempt_not_in_model"] = unknown_exempt
    # NON-FINITE DATA IS NO VALUE (G2-R2 re-audit, 2026-12-01). dropna kept a row
    # holding an infinity, which made every covariance NaN: five infinite cells
    # in 400 rows read status 'measured' beside a NaN model_association and a
    # NaN bound, and broke strict JSON. The shared reader of the proxy
    # functions leaves those rows out and counts them, by column.
    rows, n_inf, inf_by_column = _complete_rows(df[names + [protected_attribute]])
    out["n_rows"] = int(len(rows))
    out["n_rows_dropped"] = int(len(df) - len(rows))
    out["n_rows_dropped_non_finite"] = n_inf
    out["non_finite_cells_by_column"] = inf_by_column
    if n_inf:
        warnings.warn(
            f"linear_proxy_use: {n_inf} row(s) hold an infinite value ({inf_by_column}) and "
            "are left out; every association below is read over the other rows.",
            UserWarning,
            stacklevel=2,
        )
    if len(rows) < min_rows:
        return refuse(f"only {len(rows)} complete rows; at least {min_rows} are needed")
    beta = np.array([coefs[c] for c in names], dtype=float)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        terms = rows[names].to_numpy(dtype=float) * beta
    # Finite values and coefficients can still overflow: a value of 1e300, or a
    # coefficient of 1e200, gave the same NaN association as an infinity. The
    # mirror case underflows (G2-R3 re-audit, 2026-12-01): terms at 1e-155
    # square below the smallest normal float, every association came back
    # None, and the bound read "not used" for a 0.71 association. One rule for
    # both, the one association_strength applies.
    scale = {c: _assoc.spread_out_of_range(terms[:, j]) for j, c in enumerate(names)}
    overflow = [c for c, v in scale.items() if v == "overflows"]
    if overflow:
        return refuse(
            f"the model's term (value times coefficient) of {overflow} overflows floating "
            "point on these rows, so its variance, and every association and influence read "
            "from it, is undefined"
        )
    underflow = [c for c, v in scale.items() if v == "underflows"]
    if underflow:
        return refuse(
            f"the model's term (value times coefficient) of {underflow} varies by less than "
            "floating point can square without losing its digits, so its variance, and every "
            "association and influence read from it, is undefined; rescale the input (both "
            "measures are scale-free)"
        )
    raw = rows[protected_attribute]
    codings: List[Tuple[str, np.ndarray]] = []
    if pd.api.types.is_numeric_dtype(raw) and raw.nunique() > 10:
        z_num = raw.to_numpy(dtype=float)
        z_scale = _assoc.spread_out_of_range(z_num)
        if z_scale is not None:
            return refuse(
                f"the variance of '{protected_attribute}' {z_scale} floating point on these "
                "rows, so no association with it is defined"
            )
        codings.append((str(protected_attribute), z_num))
        z_kind = "numeric"
    else:
        levels = sorted(raw.astype(str).unique())
        if len(levels) < 2:
            return refuse(f"'{protected_attribute}' has one value in the complete rows")
        z_kind = "binary" if len(levels) == 2 else "one_vs_rest"
        for lv in levels[1:] if len(levels) == 2 else levels:
            codings.append((lv, (raw.astype(str) == lv).to_numpy(dtype=float)))
    out["attribute_coding"] = z_kind
    family = len(codings)
    out["family_size"] = family
    out["correction"] = "bonferroni" if family > 1 else "none"
    level = float(alpha) / family

    rng = np.random.default_rng(random_state)
    perm = rng.permutation(len(rows))
    n_hold = int(round(holdout * len(rows)))
    hold, search = perm[:n_hold], perm[n_hold:]
    out["split"] = {
        "method": "random",
        "holdout": float(holdout),
        "seed": int(random_state),
        "search_rows": int(len(search)),
        "holdout_rows": int(len(hold)),
    }
    ex_idx = [names.index(e) for e in exempt_map if e in coefs]
    full_y = terms.sum(axis=1)
    readings: List[Dict[str, Any]] = []
    for label, z in codings:
        readings.append(
            _reading(
                label,
                terms,
                full_y,
                z,
                names,
                beta,
                ex_idx,
                exempt_map,
                float(epsilon),
                float(delta),
                float(exemption_tolerance),
                search,
                hold,
                level,
                int(n_bootstrap),
                rng,
            )
        )
    out["readings"] = readings
    states = [r["state"] for r in readings]
    out["state"] = next(s for s in _STATE_ORDER if s in states)
    out["status"] = STATUS_MEASURED
    zc = codings[0][1]
    m_all = _Moments(terms, zc)
    out["model_association"] = (
        m_all.association(np.ones(len(names))) if z_kind != "one_vs_rest" else None
    )
    out["statement"] = _statement(out["state"], str(protected_attribute))
    return out


def _reading(
    label: str,
    terms: np.ndarray,
    full_y: np.ndarray,
    z: np.ndarray,
    names: List[str],
    beta: np.ndarray,
    ex_idx: List[int],
    exempt_map: Mapping[str, str],
    eps: float,
    delta: float,
    tol: float,
    search: np.ndarray,
    hold: np.ndarray,
    level: float,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    r: Dict[str, Any] = {"value": label}
    if np.std(z) == 0 or np.std(z[search]) == 0 or np.std(z[hold]) == 0:
        r.update(state=STATE_COULD_NOT_CHECK, reason="the attribute does not vary in one half")
        return r
    m_all = _Moments(terms, z)
    if m_all.var_y <= 0:
        r.update(state=STATE_COULD_NOT_CHECK, reason="the model's score does not vary")
        return r
    bound = _bound_rules_out(m_all, eps, delta, [], rng)
    r["bound"] = bound
    if bound["rules_out"]:
        r.update(
            state=STATE_NOT_USED,
            reason=(
                f"no component of the model reaches association {eps} and influence {delta} "
                "(the Theorem 2 bound rules it out for both signs, on all rows)"
            ),
        )
        return r
    m_s = _Moments(terms[search], z[search])
    ex_asc = max(((m_s.association(_unit(len(names), i)) or 0.0) for i in ex_idx), default=0.0)
    programs: List[Tuple[str, float, List[int], Optional[float]]] = [("base", eps, [], None)]
    if ex_idx:
        programs = [
            ("exempt_inputs_removed", eps, ex_idx, None),
            ("above_exempt_association", max(eps, ex_asc + tol), [], tol),
        ]
    tried: List[Dict[str, Any]] = []
    for name, e, zeros, margin in programs:
        w = _witness(m_s, e, delta, zeros, rng)
        entry: Dict[str, Any] = {"program": name, "epsilon_used": float(e)}
        if w is None:
            entry.update(found=False)
            tried.append(entry)
            continue
        entry.update(
            found=True,
            component=_component(names, beta, w["alpha"]),
            association=w["association"],
            influence=w["influence"],
            sign="positive" if w["sign"] == 1 else "negative",
            holdout=_confirm(
                terms[hold],
                z[hold],
                w["alpha"],
                ex_idx if margin else [],
                eps,
                delta,
                margin,
                level,
                n_bootstrap,
                rng,
            ),
        )
        p_all = terms @ w["alpha"]
        entry["association_without_component"] = _assoc_vec(full_y - p_all, z)
        tried.append(entry)
    r["programs"] = tried
    confirmed = [t for t in tried if t.get("found") and t["holdout"]["confirmed"]]
    if confirmed:
        best = max(confirmed, key=lambda t: t["influence"])
        r.update(
            state=STATE_USED,
            component=best["component"],
            reason=(
                f"a component of {', '.join(x['feature'] for x in best['component'])} has "
                f"association {best['association']:.3f} and influence {best['influence']:.3f} "
                f"(thresholds {eps}, {delta}), confirmed on held-out rows"
                + (" and not exempt" if ex_idx else "")
            ),
        )
        return r
    if ex_idx:
        bases = [exempt_map[names[i]] for i in ex_idx]
        w0 = _witness(m_s, eps, delta, [], rng)
        base: Dict[str, Any] = {"program": "base", "epsilon_used": eps, "found": w0 is not None}
        if w0 is not None:
            base.update(
                component=_component(names, beta, w0["alpha"]),
                association=w0["association"],
                influence=w0["influence"],
                holdout=_confirm(
                    terms[hold],
                    z[hold],
                    w0["alpha"],
                    [],
                    eps,
                    delta,
                    None,
                    level,
                    n_bootstrap,
                    rng,
                ),
            )
        r["programs"].append(base)
        if w0 is not None and base["holdout"]["confirmed"]:
            ruled = [
                _bound_rules_out(m_all, eps, delta, ex_idx, rng)["rules_out"],
                _bound_rules_out(
                    m_all,
                    max(
                        eps,
                        max(m_all.association(_unit(len(names), i)) or 0.0 for i in ex_idx) + tol,
                    ),
                    delta,
                    [],
                    rng,
                )["rules_out"],
            ]
            if all(ruled):
                r.update(
                    state=STATE_USED_DECLARED_LEGITIMATE,
                    component=base["component"],
                    reason=(
                        "a proxy component was confirmed, and every proxy needs the exempt "
                        f"input(s) and no more association than they carry; declared: "
                        f"{'; '.join(bases)}"
                    ),
                )
                return r
            r.update(
                state=STATE_COULD_NOT_CHECK,
                reason=(
                    "a proxy component was confirmed; whether one exists without the exempt "
                    "input(s) is not ruled out and none was confirmed"
                ),
            )
            return r
    r.update(
        state=STATE_COULD_NOT_CHECK,
        reason=(
            "the Theorem 2 bound does not rule out a proxy, and no component was confirmed on "
            "held-out rows; use is not settled"
        ),
    )
    return r


def _assoc_vec(p: np.ndarray, z: np.ndarray) -> Optional[float]:
    if np.std(p) == 0 or np.std(z) == 0:
        return None
    return float(np.corrcoef(p, z)[0, 1] ** 2)


def _statement(state: str, attr: str) -> str:
    if state == STATE_USED:
        return (
            f"The model has proxy use of '{attr}': a part of its score both tracks '{attr}' and "
            "carries a material share of the score's variance, confirmed on held-out rows."
        )
    if state == STATE_USED_DECLARED_LEGITIMATE:
        return (
            f"The model's only proxy use of '{attr}' runs through inputs declared legitimate; "
            "it is reported, not cleared."
        )
    if state == STATE_NOT_USED:
        return f"No part of the model's score reaches the thresholds for '{attr}' on these rows."
    return f"Whether the model has proxy use of '{attr}' is not settled on these rows."
