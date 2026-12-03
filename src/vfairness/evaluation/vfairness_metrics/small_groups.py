"""Small-group rates by partial pooling, always beside the raw rate (G-04).

A group or intersection cell below the minimum size used to be dropped from
the audit with no number at all. Dropping it hides the group; grading it on
its own raw rate overstates what a handful of rows can say. Partial pooling
sits between the two: each cell's rate is pulled towards the rate of the cells
like it, by an amount that falls as the cell's own rows grow (Fay and Herriot
1979; Foulds et al. 2020; Evans et al. 2018).

Two routes:

``method="beta_binomial"`` (the default, Route A). A beta-binomial model: the
rates of the cells of one depth (single attributes, pairs, triples) are taken
as draws from a Beta prior whose mean and concentration are learnt from those
cells. Each cell's pooled rate is its posterior mean, and the shrinkage weight
is the share of it that comes from the prior, ``kappa / (kappa + n)``.

The prior is not plugged in at its best fit. Measured on simulated cells
(eight cells of 3 to 300 rows, 200 data sets per spread), the plug-in
empirical-Bayes interval covered the true rate of the cells under 30 rows only
50% to 85% of the time at 95%, because a prior fitted on eight cells is
uncertain and is treated as known; the Laird and Louis (1987) bootstrap
correction raised that to 80% to 85% and took seconds. So the prior's mean and
concentration get a posterior of their own on a grid (hyperprior uniform on
the mean and on ``kappa ** -0.5``, Gelman et al., BDA3 5.3) and each cell's
posterior is the mixture over it: on the same data sets 92% to 99%, in a
fraction of a second. numpy and scipy only.

``method="maihda"`` (Route B). A multilevel logistic model in the MAIHDA
design (Evans et al. 2018): the attributes enter as fixed main effects and the
intersection cell as a random intercept, fitted by variational Bayes through
statsmodels' ``BinomialBayesMixedGLM``. This carries information the beta
prior cannot, namely that a cell's rate is near what its attributes' main
effects predict, which matters for three-way cells. Needs statsmodels
(BSD-3-Clause), an optional dependency.

A pooled rate is context. It is never a test and never passes or fails a
bound: shrinkage pulls a truly extreme small group towards the others, so the
raw rate and its own interval are always returned beside it.

References:
    Fay RE, Herriot RA (1979). Estimates of income for small places: an
    application of James-Stein procedures to census data. JASA 74:269-277.
    Laird NM, Louis TA (1987). Empirical Bayes confidence intervals based on
    bootstrap samples. JASA 82:739-750.
    Gelman A, Carlin JB, Stern HS, Dunson DB, Vehtari A, Rubin DB (2013).
    Bayesian Data Analysis, 3rd ed., section 5.3.
    Evans CR, Williams DR, Onnela JP, Subramanian SV (2018). A multilevel
    approach to modeling health inequalities at the intersection of multiple
    social identities. Social Science and Medicine 203:64-73.
    Foulds JR, Islam R, Keya KN, Pan S (2020). Bayesian modeling of
    intersectional fairness: the variance of bias. SDM 2020.
"""

from __future__ import annotations

import math
import warnings
from itertools import combinations
from numbers import Integral
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ...exceptions import ConfigurationError
from ._statistics import validate_confidence_level, wilson_score_interval
from ._validation import matches_value, read_as_numbers, value_key, value_label

__all__ = [
    "pooled_group_rates",
    "intersection_cell_counts",
    "POOLED_ESTIMATE_USE",
]

#: Said with every pooled estimate, wherever it is shown.
POOLED_ESTIMATE_USE = (
    "context only: a pooled rate is never used to pass or fail a bound, and the raw "
    "rate with its own interval is shown beside it"
)

#: Fewest cells a prior is fitted over. With two cells the between-cell spread
#: is one difference and the concentration is not identified.
MIN_CELLS_FOR_PRIOR = 3

#: Range of the prior's concentration ``kappa = a + b`` on the grid. The upper
#: end is near-complete pooling (no spread between the cells was detectable);
#: the lower end, below the uniform prior's 2, is next to no pooling. The grid is
#: uniform in ``kappa ** -0.5``, so both ends are resolved.
_KAPPA_RANGE = (0.5, 1e5)
_LOGIT_RANGE = (-12.0, 12.0)

_METHODS = ("beta_binomial", "maihda")


def _cell_label(key: Any) -> str:
    if isinstance(key, tuple):
        return " + ".join(str(k) for k in key)
    if isinstance(key, Mapping):
        return " + ".join(f"{a}={v}" for a, v in key.items())
    return str(key)


def _whole_count(value: Any) -> int:
    """One count as an int, refusing a number that is not a whole number.

    ``int()`` truncates, so a weighted or rescaled tally used to be published
    as a count nobody supplied (R-02 re-audit, 2026-11-30): 2.5 events of 10
    read 2 of 10, (9.9, 10.9) read 9 of 10 and (0.6, 0.9) became an empty
    cell, all as measured, while NaN was already refused. A float that is a
    whole number (3.0, as a frame with a missing cell stores it) is a count.

    The test is exact equality with the truncated value, not membership of
    ``numbers.Real`` (G2 audit, 2026-12-01): ``decimal.Decimal``, what a SQL
    SUM over a NUMERIC column returns, is not a ``Real``, so Decimal("2.5")
    fell through to ``int()`` and was published as 2 of 10. Any value that is
    not an integer type or a numeric string must equal its whole part.
    """
    if isinstance(value, (Integral, str, bytes)):
        return int(value)
    try:
        whole = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{value!r} is not a whole number ({exc})") from exc
    if whole != value:
        raise ValueError(
            f"{value!r} is not a whole number; a weighted or fractional tally is not a "
            "count and truncating it would publish a rate the data does not hold"
        )
    return whole


def _read_counts(counts: Any) -> List[Dict[str, Any]]:
    """Normalise the accepted input shapes to a list of cell dicts."""
    rows: List[Dict[str, Any]] = []
    if isinstance(counts, pd.DataFrame):
        missing = {"events", "n"} - set(counts.columns)
        if missing:
            raise ConfigurationError(
                f"pooled_group_rates: the counts frame lacks the column(s) {sorted(missing)}"
            )
        records = counts.to_dict("records")
        items: List[Tuple[Any, Any]] = [(r.get("cell", i), r) for i, r in enumerate(records)]
    elif isinstance(counts, Mapping):
        items = list(counts.items())
    elif isinstance(counts, Sequence) and not isinstance(counts, (str, bytes)):
        items = [
            (r.get("cell", i) if isinstance(r, Mapping) else i, r) for i, r in enumerate(counts)
        ]
    else:
        raise ConfigurationError(
            "pooled_group_rates: counts must be a mapping {cell: (events, n)}, a list of "
            "{cell, events, n} dicts or a frame with events and n columns"
        )
    for key, value in items:
        depth: Optional[int] = None
        levels: Optional[Dict[str, Any]] = None
        if isinstance(value, Mapping):
            events, n = value.get("events"), value.get("n")
            depth = value.get("depth")
            if isinstance(value.get("levels"), Mapping):
                levels = dict(value["levels"])
            cell = value.get("cell", key)
        elif isinstance(value, Sequence) and len(value) == 2:
            events, n = value
            cell = key
        else:
            raise ConfigurationError(
                f"pooled_group_rates: cell {key!r} has {value!r}, not (events, n)"
            )
        if isinstance(cell, Mapping):
            levels = dict(cell)
        try:
            events_i, n_i = _whole_count(events), _whole_count(n)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ConfigurationError(
                f"pooled_group_rates: cell {key!r} has events={events!r}, n={n!r}, which "
                f"are not counts ({exc})"
            ) from exc
        if n_i < 0 or events_i < 0 or events_i > n_i:
            raise ConfigurationError(
                f"pooled_group_rates: cell {key!r} has events={events_i}, n={n_i}, which "
                "is not a valid count pair (need 0 <= events <= n)"
            )
        if depth is None:
            if isinstance(cell, tuple):
                depth = len(cell)
            elif levels is not None:
                depth = len(levels)
            else:
                depth = 1
        rows.append(
            {
                "key": cell,
                "cell": _cell_label(cell),
                "levels": levels,
                "depth": int(depth),
                "events": events_i,
                "n": n_i,
            }
        )
    return rows


#: Grid points per hyperparameter axis of the hierarchical posterior.
_GRID = 64


def _hyper_posterior(k: np.ndarray, n: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posterior of the Beta prior's (a, b) over the cells, on a grid.

    The hyperprior is uniform on the prior mean and on ``kappa ** -0.5`` with
    ``kappa = a + b`` (Gelman et al., Bayesian Data Analysis, 3rd ed., 5.3),
    which is flat over the scale on which the cells' spread is read and leaves
    the posterior proper. The mean axis is a logit grid around the pooled rate,
    weighted by the Jacobian, so a rare event (a rate of 1%) is resolved as
    finely as a common one. Returns (a, b, weight) of the grid points that
    carry any weight.
    """
    from scipy.special import betaln, expit, logit

    pooled = float(np.clip(k.sum() / n.sum(), 1e-4, 1.0 - 1e-4)) if n.sum() > 0 else 0.5
    centre = float(logit(pooled))
    eta = np.linspace(max(_LOGIT_RANGE[0], centre - 6.0), min(_LOGIT_RANGE[1], centre + 6.0), _GRID)
    mu = expit(eta)
    u = np.linspace(_KAPPA_RANGE[1] ** -0.5, _KAPPA_RANGE[0] ** -0.5, _GRID)
    kappa = 1.0 / u**2
    mu_g, kappa_g = np.meshgrid(mu, kappa, indexing="ij")
    a = (mu_g * kappa_g).ravel()
    b = ((1.0 - mu_g) * kappa_g).ravel()
    log_jac = np.log(mu_g * (1.0 - mu_g)).ravel()
    ll = np.sum(betaln(a[:, None] + k, b[:, None] + n - k) - betaln(a, b)[:, None], axis=1)
    ll = ll + log_jac
    w = np.exp(ll - ll.max())
    keep = w > 1e-7 * w.max()
    w = w[keep]
    return a[keep], b[keep], w / w.sum()


def _mixture_quantiles(
    a: np.ndarray, b: np.ndarray, w: np.ndarray, k: np.ndarray, n: np.ndarray, q: float
) -> np.ndarray:
    """Quantile q of each cell's posterior, a weighted mixture of Betas, by bisection."""
    from scipy.special import betainc

    lo = np.zeros(len(k))
    hi = np.ones(len(k))
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        cdf = (w[:, None] * betainc(a[:, None] + k, b[:, None] + n - k, mid)).sum(axis=0)
        below = cdf < q
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def _beta_binomial_block(
    cells: List[Dict[str, Any]],
    *,
    confidence_level: float,
    prior: Optional[Tuple[float, float]],
    hyper: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Pool one group of cells under one prior. Mutates the cell dicts.

    With ``prior`` the Beta prior is fixed. Otherwise its mean and concentration
    are given a posterior over these cells (or ``hyper``, a posterior already
    computed over other cells, for a depth with too few cells of its own), and
    each cell's posterior is the mixture over it, so the uncertainty of the
    fitted prior widens the interval instead of being ignored.
    """
    k = np.array([c["events"] for c in cells], dtype=float)
    n = np.array([c["n"] for c in cells], dtype=float)
    tail = (1.0 - confidence_level) / 2.0
    if prior is not None:
        a_g, b_g, w = np.array([prior[0]]), np.array([prior[1]]), np.array([1.0])
        fit = "supplied by the caller"
    else:
        a_g, b_g, w = hyper if hyper is not None else _hyper_posterior(k, n)
        fit = (
            "hierarchical Bayes: the prior's mean and concentration integrated over their "
            "posterior on a grid (hyperprior uniform on the mean and on "
            "concentration^-1/2, Gelman et al. BDA3 5.3)"
        )
    kappa_g = a_g + b_g
    mu_g = a_g / kappa_g
    pooled = (w[:, None] * (a_g[:, None] + k) / (kappa_g[:, None] + n)).sum(axis=0)
    weight = (w[:, None] * kappa_g[:, None] / (kappa_g[:, None] + n)).sum(axis=0)
    lo = _mixture_quantiles(a_g, b_g, w, k, n, tail)
    hi = _mixture_quantiles(a_g, b_g, w, k, n, 1.0 - tail)
    for i, c in enumerate(cells):
        c["pooled_rate"] = float(pooled[i])
        c["pooled_interval"] = [float(lo[i]), float(hi[i])]
        c["shrinkage_weight"] = float(weight[i])
    mean = float(np.sum(w * mu_g))
    order = np.argsort(kappa_g)
    cum = np.cumsum(w[order])
    kappa_median = float(kappa_g[order][int(np.searchsorted(cum, 0.5))])
    between_sd = float(np.sum(w * np.sqrt(mu_g * (1.0 - mu_g) / (kappa_g + 1.0))))
    return {
        "mean": mean,
        "concentration": kappa_median,
        "between_cell_sd": between_sd,
        "fit": fit,
        "interval_method": (
            "equal-tailed posterior interval of the cell's rate"
            + ("" if prior is not None else ", mixed over the prior's posterior")
        ),
    }


def _maihda_block(
    cells: List[Dict[str, Any]],
    attributes: List[str],
    *,
    confidence_level: float,
) -> Dict[str, Any]:
    """MAIHDA: fixed main effects, random intercept per cell. Mutates the cells."""
    from statistics import NormalDist

    from scipy.special import expit
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    rows: List[Dict[str, Any]] = []
    for i, c in enumerate(cells):
        levels = c["levels"]
        base: Dict[str, Any] = {f"_a{j}": str(levels[a]) for j, a in enumerate(attributes)}
        base["_cell"] = i
        if c["events"]:
            rows.append({**base, "_y": 1, "_w": c["events"]})
        if c["n"] - c["events"]:
            rows.append({**base, "_y": 0, "_w": c["n"] - c["events"]})
    data = pd.DataFrame(rows)
    data = data.loc[data.index.repeat(data["_w"])].reset_index(drop=True)
    formula = "_y ~ " + " + ".join(f"C(_a{j})" for j in range(len(attributes)))
    model = BinomialBayesMixedGLM.from_formula(formula, {"cell": "0 + C(_cell)"}, data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit_vb()
    exog = model.exog
    first_row = data.drop_duplicates("_cell").set_index("_cell").sort_index()
    idx = [int(data.index[data["_cell"] == i][0]) for i in first_row.index]
    x = exog[idx]
    fe_mean = np.asarray(fit.fe_mean)
    fe_sd = np.asarray(fit.fe_sd)
    eta_fixed = x @ fe_mean
    var_fixed = (x**2) @ (fe_sd**2)
    names = list(model.vc_names)
    re_mean = np.zeros(len(cells))
    re_sd = np.zeros(len(cells))
    for pos, name in enumerate(names):
        # names look like "C(_cell)[3]"
        cell_index = int(name.rsplit("[", 1)[1].rstrip("]"))
        re_mean[cell_index] = float(fit.vc_mean[pos])
        re_sd[cell_index] = float(fit.vc_sd[pos])
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence_level) / 2.0)
    eta = eta_fixed + re_mean
    se = np.sqrt(var_fixed + re_sd**2)
    sigma_u = float(np.exp(fit.vcp_mean[0]))
    for i, c in enumerate(cells):
        c["pooled_rate"] = float(expit(eta[i]))
        c["pooled_interval"] = [float(expit(eta[i] - z * se[i])), float(expit(eta[i] + z * se[i]))]
        c["main_effects_rate"] = float(expit(eta_fixed[i]))
        # The MAIHDA reading of shrinkage: the share of the cell's own
        # deviation from its main-effects prediction that is NOT kept, from the
        # reliability of the cell (between-cell variance against the cell's
        # sampling variance on the log-odds scale, at the predicted rate).
        p_hat = float(expit(eta_fixed[i]))
        v_i = 1.0 / max(c["n"] * p_hat * (1.0 - p_hat), 1e-12)
        c["shrinkage_weight"] = float(v_i / (sigma_u**2 + v_i))
    return {
        "fixed_effects": [str(n) for n in model.exog_names],
        "random_effect_sd": sigma_u,
        "fit": "variational Bayes (statsmodels BinomialBayesMixedGLM.fit_vb)",
        "interval_method": (
            "normal interval on the log-odds from the variational posterior of the fixed "
            "effects and the cell's random effect, treated as independent"
        ),
    }


def pooled_group_rates(
    counts: Any,
    *,
    depth_prior: bool = True,
    method: str = "beta_binomial",
    attributes: Optional[Sequence[str]] = None,
    confidence_level: float = 0.95,
    min_group_size: Optional[int] = None,
    prior: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Raw and partially pooled rate of every cell, side by side (G-04).

    Args:
        counts: The cells, as ``{cell: (events, n)}``, ``{cell: {"events", "n",
            "depth"}}``, a list of ``{"cell", "events", "n"}`` dicts (the shape
            :func:`intersection_cell_counts` returns) or a frame with ``events``
            and ``n`` columns. A tuple key, or a ``{attribute: level}`` cell, has
            the depth of its length; any other key has depth 1.
        depth_prior: Fit one prior per depth (single attributes apart from
            pairs apart from triples), as the cells of one depth are alike.
            False fits one prior over every cell. A depth with fewer than three
            cells borrows the prior fitted over all cells, and says so.
        method: ``"beta_binomial"`` (empirical Bayes, numpy and scipy) or
            ``"maihda"`` (multilevel logistic model with the attributes as
            fixed main effects and the cell as a random intercept; needs
            statsmodels and cells that name their levels per attribute).
        attributes: For ``"maihda"``, the attributes in the cells; read from
            the cells when not given.
        confidence_level: Level of the raw (Wilson) and the pooled intervals.
        min_group_size: The size below which a cell is not graded on its own.
            Recorded per cell as ``below_minimum``; it does not change any
            estimate.
        prior: A fixed Beta prior ``(a, b)`` instead of a fitted one (for
            example ``(0.5, 0.5)``, the smoothing of Foulds et al. with
            concentration 1). The interval is then the plain posterior one.

    Returns:
        ``status`` (``measured`` or ``could_not_check``), ``reason``,
        ``method``, ``use`` (context only), ``confidence_level``,
        ``priors`` (one per depth for ``beta_binomial``: depth, cells, mean,
        concentration, alpha, beta, between_cell_sd, fit, interval_method,
        borrowed), ``model`` (for ``maihda``), ``cells`` (cell, levels,
        depth, n, events, raw_rate, raw_interval, pooled_rate,
        pooled_interval, shrinkage_weight, below_minimum), ``n_cells``,
        ``statement`` and ``limits``.

    Raises:
        ConfigurationError: on an unknown method, an invalid count pair
            (including a count that is not a whole number, such as a weighted
            tally), a confidence level outside (0, 1) or a prior that is not
            two positive numbers.
    """
    if method not in _METHODS:
        raise ConfigurationError(f"pooled_group_rates: method={method!r} must be one of {_METHODS}")
    confidence_level = validate_confidence_level(confidence_level)
    if prior is not None:
        try:
            pa, pb = float(prior[0]), float(prior[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise ConfigurationError(
                f"pooled_group_rates: prior={prior!r} must be two positive numbers (a, b)"
            ) from exc
        if not (pa > 0 and pb > 0 and math.isfinite(pa) and math.isfinite(pb)):
            raise ConfigurationError(
                f"pooled_group_rates: prior={prior!r} must be two positive numbers (a, b)"
            )
        prior = (pa, pb)
    cells = _read_counts(counts)
    method_name = (
        "empirical_bayes_beta_binomial" if method == "beta_binomial" else "maihda_logistic"
    )
    out: Dict[str, Any] = {
        "status": "could_not_check",
        "reason": None,
        "method": method_name,
        "use": POOLED_ESTIMATE_USE,
        "confidence_level": confidence_level,
        "depth_prior": bool(depth_prior),
        "priors": [],
        "model": None,
        "cells": [],
        "n_cells": len(cells),
        "statement": None,
        "limits": [
            "Shrinkage pulls a truly extreme small group towards the others: read the "
            "pooled rate beside the raw rate, never instead of it.",
            "The pooled rate assumes the cells pooled together are alike; a cell that "
            "differs for a reason the model does not see is pulled the wrong way.",
        ],
    }
    for c in cells:
        if c["n"] > 0:
            w = wilson_score_interval(c["events"], c["n"], confidence_level)
            c["raw_rate"] = float(c["events"] / c["n"])
            c["raw_interval"] = [float(w.lower_bound), float(w.upper_bound)]
        else:
            c["raw_rate"] = None
            c["raw_interval"] = None
        c["pooled_rate"] = None
        c["pooled_interval"] = None
        c["shrinkage_weight"] = None
        c["below_minimum"] = bool(c["n"] < int(min_group_size)) if min_group_size else None
    usable = [c for c in cells if c["n"] > 0]
    if len(usable) < MIN_CELLS_FOR_PRIOR and prior is None:
        out["reason"] = (
            f"{len(usable)} cell(s) hold any rows, and a prior needs at least "
            f"{MIN_CELLS_FOR_PRIOR} cells to be fitted"
        )
        out["cells"] = [_public_cell(c) for c in cells]
        return out
    if method == "maihda":
        try:
            import statsmodels  # noqa: F401
        except ImportError:
            out["reason"] = (
                "method='maihda' needs statsmodels (BSD-3-Clause), which is not installed: "
                "pip install statsmodels; method='beta_binomial' needs nothing extra"
            )
            out["cells"] = [_public_cell(c) for c in cells]
            return out
        if any(c["levels"] is None for c in usable):
            out["reason"] = (
                "method='maihda' needs every cell to name its level per attribute "
                "({attribute: level}); intersection_cell_counts returns that shape"
            )
            out["cells"] = [_public_cell(c) for c in cells]
            return out
        attrs = list(attributes) if attributes else list(usable[0]["levels"].keys())
        depth = len(attrs)
        top = [c for c in usable if c["depth"] == depth and set(c["levels"]) == set(attrs)]
        if len(top) < MIN_CELLS_FOR_PRIOR or depth < 2:
            out["reason"] = (
                "method='maihda' needs at least two attributes and "
                f"{MIN_CELLS_FOR_PRIOR} full-depth cells; got {depth} attribute(s) and "
                f"{len(top)} cell(s)"
            )
            out["cells"] = [_public_cell(c) for c in cells]
            return out
        try:
            out["model"] = _maihda_block(top, attrs, confidence_level=confidence_level)
        except Exception as exc:  # noqa: BLE001 (a failed fit is a could-not-check)
            out["reason"] = f"the MAIHDA model did not fit ({type(exc).__name__}: {exc})"
            out["cells"] = [_public_cell(c) for c in cells]
            return out
        out["model"]["attributes"] = attrs
        out["model"]["cells"] = len(top)
        out["status"] = "measured"
        out["cells"] = [_public_cell(c) for c in top]
        out["n_cells"] = len(top)
    else:
        groups: Dict[Any, List[Dict[str, Any]]] = {}
        for c in usable:
            groups.setdefault(c["depth"] if depth_prior else "all", []).append(c)
        fallback: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        for depth_key in sorted(groups, key=str):
            block = groups[depth_key]
            borrowed = prior is None and len(block) < MIN_CELLS_FOR_PRIOR
            hyper = None
            if borrowed:
                # Too few cells at this depth for a prior of their own: use the
                # prior's posterior over every cell, and say so.
                if fallback is None:
                    fallback = _hyper_posterior(
                        np.array([c["events"] for c in usable], dtype=float),
                        np.array([c["n"] for c in usable], dtype=float),
                    )
                hyper = fallback
            info = _beta_binomial_block(
                block, confidence_level=confidence_level, prior=prior, hyper=hyper
            )
            if borrowed:
                info["fit"] = (
                    f"borrowed: {len(block)} cell(s) at this depth are too few for a prior "
                    "of their own, so the prior fitted over every cell is used"
                )
            info["depth"] = depth_key
            info["cells"] = len(block)
            info["borrowed"] = borrowed
            out["priors"].append(info)
        out["status"] = "measured"
        out["cells"] = [_public_cell(c) for c in cells]
    measured = [c for c in out["cells"] if c["pooled_rate"] is not None]
    small = [c for c in measured if c["below_minimum"]]
    out["statement"] = (
        f"Pooled rates for {len(measured)} cell(s)"
        + (f", {len(small)} of them below the minimum size of {min_group_size}" if small else "")
        + ". Each pooled rate borrows strength from the cells like it and is shown beside "
        "the raw rate; it is context, not a test, and decides no bound."
    )
    return out


def _public_cell(c: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "cell": c["cell"],
        "levels": c["levels"],
        "depth": c["depth"],
        "n": c["n"],
        "events": c["events"],
        "raw_rate": c.get("raw_rate"),
        "raw_interval": c.get("raw_interval"),
        "pooled_rate": c.get("pooled_rate"),
        "pooled_interval": c.get("pooled_interval"),
        "shrinkage_weight": c.get("shrinkage_weight"),
        "below_minimum": c.get("below_minimum"),
    }
    if "main_effects_rate" in c:
        out["main_effects_rate"] = c["main_effects_rate"]
    return out


def intersection_cell_counts(
    df: pd.DataFrame,
    outcome: str,
    attributes: Sequence[str],
    *,
    favourable_value: Any = None,
    max_depth: Optional[int] = None,
) -> Dict[str, Any]:
    """Events and rows of every cell of every depth, ready for pooling.

    Args:
        df: The data.
        outcome: A binary outcome column.
        attributes: The protected attributes to cross.
        favourable_value: The value counted as an event. Without it a 0/1 or
            True/False column counts 1 (True), and ``direction_basis`` says it
            was assumed; any other column needs it.
        max_depth: Deepest cross (default: every attribute at once).

    Returns:
        ``status``, ``reason``, ``outcome``, ``favourable_value``,
        ``direction_basis``, ``attributes``, ``n_rows_used``,
        ``n_rows_dropped`` (rows missing the outcome or an attribute) and
        ``cells``: one ``{cell, levels, depth, events, n}`` per observed cell
        of each depth from 1 to ``max_depth``.
    """
    attrs = [str(a) for a in attributes]
    missing = [c for c in [outcome, *attrs] if c not in df.columns]
    out: Dict[str, Any] = {
        "status": "could_not_check",
        "reason": None,
        "outcome": outcome,
        "favourable_value": None,
        "direction_basis": None,
        "attributes": attrs,
        "n_rows_used": 0,
        "n_rows_dropped": 0,
        "cells": [],
    }
    if missing:
        out["reason"] = f"column(s) not in the frame: {missing}"
        return out
    if not attrs:
        out["reason"] = "no attribute was given"
        return out
    data = df[[outcome, *attrs]].dropna()
    out["n_rows_dropped"] = int(len(df) - len(data))
    # NO ROW, NO CELL (G2 audit, 2026-12-01): an attribute missing on every row
    # left zero rows and zero cells under status measured.
    if data.empty:
        out["reason"] = (
            f"none of the {len(df)} row(s) holds a value in '{outcome}' and in every "
            "attribute, so there is no cell to count"
        )
        return out
    y = data[outcome]
    if favourable_value is None:
        # Booleans and numeric strings read as numbers (_validation): "1"/"0"
        # text is the same 0/1 column as 1/0 integers.
        values = set(read_as_numbers(y).tolist())
        if values <= {0.0, 1.0}:
            favourable_value = 1
            out["direction_basis"] = "assumed: 1 is favourable"
        else:
            out["reason"] = (
                f"'{outcome}' is not a 0/1 column ({sorted(map(str, set(pd.unique(y))))[:5]}), "
                "so the favourable value must be given"
            )
            return out
    else:
        out["direction_basis"] = "declared"
        # A DECLARED VALUE DOES NOT MAKE A COLUMN TWO-VALUED (G2 audit,
        # 2026-12-01). Only an undeclared outcome was checked to be 0/1: with
        # favourable_value=1, probability scores counted only an exact 1.0 as an
        # event (6 of 600 rows, 0.97 a non-event), a third code 2 and a third
        # word "pending" were counted as non-events, all under status measured.
        # The sibling readings (stratified_disparity, poststratified_disparity)
        # refuse such an outcome; this one now does too. Values that spell the
        # same number (1, 1.0, "1", True) are one value.
        distinct = {value_key(v) for v in pd.unique(y)}
        if len(distinct) > 2:
            shown = ", ".join(value_label(k) for k in sorted(distinct, key=str)[:4])
            out["reason"] = (
                f"'{outcome}' holds {len(distinct)} distinct values (for example {shown}); an "
                "event count needs a two-valued outcome, so probability scores have to be "
                "thresholded and other codes mapped to the event or not first"
            )
            return out
    out["favourable_value"] = favourable_value
    # A DECLARED VALUE THAT NEVER OCCURS IS NOT ZERO EVENTS (P2 audit,
    # 2026-11-29). favourable_value=1 on an "approved"/"denied" column (or on
    # "1"/"0" text, compared as objects) gave status measured and 0 events in
    # every cell, which pooled_group_rates then pooled to rates near 0. The value
    # is matched by text or by number, and one that occurs in no row refuses, as
    # outcome_test refuses the same input. The exception is a 0/1 column whose
    # declared value is 0 or 1: a model that selected nobody has 0 events, and
    # that is a measurement.
    hit = matches_value(y, favourable_value)
    numbers = read_as_numbers(y)
    zero_events_measured = bool(
        np.isin(numbers, (0.0, 1.0)).all() and matches_value([0, 1], favourable_value).any()
    )
    if len(y) and not hit.any() and not zero_events_measured:
        out["reason"] = (
            f"the favourable value {favourable_value!r} does not occur in '{outcome}' (it "
            f"holds {sorted(map(str, set(pd.unique(y))))[:5]}); name the value that marks an "
            "event"
        )
        return out
    event = pd.Series(hit.astype(int), index=y.index)
    depth = len(attrs) if max_depth is None else max(1, min(int(max_depth), len(attrs)))
    cells: List[Dict[str, Any]] = []
    for d in range(1, depth + 1):
        for combo in combinations(attrs, d):
            grouped = event.groupby([data[a] for a in combo], observed=True)
            sums = grouped.sum()
            sizes = grouped.size()
            for key in sizes.index:
                key_t = key if isinstance(key, tuple) else (key,)
                levels = {a: (v.item() if hasattr(v, "item") else v) for a, v in zip(combo, key_t)}
                cells.append(
                    {
                        "cell": _cell_label(levels),
                        "levels": levels,
                        "depth": d,
                        "events": int(sums.loc[key]),
                        "n": int(sizes.loc[key]),
                    }
                )
    out["cells"] = cells
    out["n_rows_used"] = int(len(data))
    out["status"] = "measured"
    return out
