"""Weights, clusters and post-stratification for group rates (G-06).

Audit data are often a convenience sample or a decision log: some people
appear more than once (several decisions per person or per branch), and the
rows do not mirror the population the system serves. Treating every row as an
independent draw from that population then gives intervals that are too
narrow and rates that describe the sample, not the people. This module gives:

* :func:`kish_effective_n`: Kish's effective sample size of a set of weights,
  ``(sum w)^2 / sum w^2``.
* :func:`design_group_rates`: each group's Hajek (ratio) estimate of its rate,
  ``sum w y / sum w``, with a cluster-robust linearised (sandwich) variance:
  per row the influence value ``w (y - p_g) / W_g``, summed within clusters,
  ``V = sum_c U_c U_c'`` over the C clusters, each cluster's total scaled by
  the Bell-McCaffrey (CR2-type) bias reduction, with Student t quantiles on
  Bell-McCaffrey degrees of freedom taken from the clusters that hold the
  groups read; without clusters, rows are their own clusters,
  ``V = n / (n - 1) sum_i U_i U_i'`` and the quantiles are normal. Intervals
  are Wilson intervals at the design-effective count ``p (1 - p) / V`` (Kott
  and Carr 1997); differences use a Wald interval on the same covariance, and
  the equality of all groups is tested by the adjusted Wald F (Korn and
  Graubard 1990) on those degrees of freedom.
* :func:`rake`: raking ratio weights by iterative proportional fitting
  (Deville and Sarndal, JASA 1992), so the weighted rows match known
  population margins, given in the shape the platform sends as ``benchmarks``
  (attribute, then value, then share).
* :func:`poststratified_disparity`: one outcome's group rates and gaps in the
  sample and in the served population side by side, the second from raked
  weights with a bootstrap (rows or clusters resampled and re-raked in every
  draw).

Everything here is own code after the papers named; no dependency is added.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from ...exceptions import ConfigurationError
from ._validation import value_key, value_label

DESIGN_LIMITS = [
    "Weights describe how many people a row stands for; they correct for who is in the "
    "sample only as far as the weighting variables explain who is in it.",
    "A cluster-robust variance needs enough clusters: with fewer than about 30 the "
    "intervals rest on a t approximation with few degrees of freedom and can still be "
    "too narrow.",
]

POSTSTRAT_LIMITS = [
    "The population figures are what the sample says once its rows are reweighted to the "
    "stated margins; they are right only if, within the weighting cells, the sampled "
    "people decide and are decided like the unsampled ones.",
    "Raking matches each margin separately, not their joint distribution; a strong "
    "interaction between the raking variables is not corrected.",
    "Large raking weights cost precision: kish_n_effective says how many independent "
    "rows the reweighted sample is worth.",
]


def _label(v: Any) -> str:
    return str(getattr(v, "item", lambda: v)())


def _key(v: Any) -> str:
    """How a margin category and a row's value are matched.

    A value that spells a number is matched as that number (so a margin keyed
    ``1`` matches a float column holding ``1.0``, P2 audit 2026-11-29: it was
    refused as "the population holds categories no row of the sample has");
    anything else case-insensitively, as its text.
    """
    k = value_key(v)
    return value_label(k) if isinstance(k, float) else _label(v).strip().lower()


def kish_effective_n(weights: Any) -> float:
    """Kish's effective sample size, ``(sum w)^2 / sum w^2``; 0.0 for no weight.

    Every weight must be a finite number of at least 0 (P2 audit, 2026-11-29).
    An infinite weight used to be dropped without a word (``[1, inf, 1]`` read
    2.0 effective rows), all-NaN weights read 0.0 and negative weights returned
    a number (``[2, -1]`` read 0.2); ``design_group_rates`` already refused a
    negative weight. Each of these now raises ConfigurationError. The callers
    in this module pass only the positive finite weights they kept.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    if not np.all(np.isfinite(w)):
        raise ConfigurationError(
            f"kish_effective_n: {int(np.sum(~np.isfinite(w)))} weight(s) are NaN or infinite; "
            "leave out the rows without a usable weight first"
        )
    if np.any(w < 0):
        raise ConfigurationError("kish_effective_n: a weight is negative")
    s2 = float(np.sum(w * w))
    return float(np.sum(w) ** 2 / s2) if s2 > 0 else 0.0


def _wilson_at(p: float, n_star: float, q: float) -> Tuple[float, float]:
    """Wilson interval at an effective count n_star with quantile q."""
    if n_star <= 0:
        return 0.0, 1.0
    den = 1 + q * q / n_star
    centre = (p + q * q / (2 * n_star)) / den
    half = q * math.sqrt(max(p * (1 - p), 0.0) / n_star + q * q / (4 * n_star * n_star)) / den
    # Pinned at the edge, where the closed form equals 0 or 1 analytically but
    # floating point can land a hair inside (0.9999999999999999 for a rate of 1).
    lo = 0.0 if p <= 0 else max(0.0, centre - half)
    hi = 1.0 if p >= 1 else min(1.0, centre + half)
    return lo, hi


def _small_sample_basis(
    c_a: np.ndarray, j_a: np.ndarray, w_a: np.ndarray, totals: np.ndarray, sigma2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The Bell-McCaffrey correction of a clustered design: ``(factor, tau, gram)``.

    With ``r = w / W_g`` per row, ``pi[c, g]`` cluster c's share of group g's
    weight and ``S[c, g]`` the sum of r^2 over its rows, cluster c's total for
    group g is scaled by ``factor[c, g]``, chosen so that its expected square
    under the working model (rows independent, group g's outcomes of variance
    sigma2[g]) equals the cluster's true share of the variance: the square
    root of ``S / (S (1 - 2 pi) + pi^2 S_g)``, with equal weights
    ``1 / sqrt(1 - pi)``, the CR2 leverage adjustment; 0 where the cluster
    holds none of the group or all of it.

    Under the same model the corrected variance of any contrast ``c`` is a
    quadratic form in the residuals with cluster Gram matrix
    ``B = sum_g c_g^2 sigma2_g beta_g``, ``beta_g`` a diagonal plus a matrix of
    rank two (``beta_g[c, d] = f_cg f_dg (delta_cd S_cg - pi_dg S_cg - pi_cg
    S_dg + pi_cg pi_dg S_g)``), whose trace is ``sum_g c_g^2 tau_g``. Every
    degree of freedom below needs only ``tau_g = sigma2_g S_g`` (the working
    variance of group g's rate) and ``gram[g, h] = sigma2_g sigma2_h
    <beta_g, beta_h>`` (Frobenius), so the C x C matrices are never formed.
    """
    n_cl, k = int(c_a.max()) + 1, len(totals)
    r = w_a / totals[j_a]
    share = np.zeros((n_cl, k))
    sq = np.zeros((n_cl, k))
    np.add.at(share, (c_a, j_a), r)
    np.add.at(sq, (c_a, j_a), r * r)
    sq_total = sq.sum(axis=0)
    expected = sq * (1 - 2 * share) + share**2 * sq_total
    with np.errstate(divide="ignore", invalid="ignore"):
        f2 = np.where(expected > 1e-15 * sq_total, sq / expected, 0.0)
    factor = np.sqrt(np.where(sq > 0, f2, 0.0))
    # beta_g = diag(dm_g) + P_g Q_g P_g', P_g = [x_g, y_g], Q_g = [[0, -1], [-1, S_g]].
    x = factor * sq
    yv = factor * share
    dm = factor * factor * sq
    pqp_diag = -2 * x * yv + sq_total * yv * yv
    m = np.empty((k, k, 2, 2))
    m[:, :, 0, 0] = x.T @ x
    m[:, :, 0, 1] = x.T @ yv
    m[:, :, 1, 0] = yv.T @ x
    m[:, :, 1, 1] = yv.T @ yv
    q = np.zeros((k, 2, 2))
    q[:, 0, 1] = q[:, 1, 0] = -1.0
    q[:, 1, 1] = sq_total
    inner = (
        dm.T @ dm
        + dm.T @ pqp_diag
        + pqp_diag.T @ dm
        + np.einsum("gab,ghbc,hcd,hgda->gh", q, m, q, m)
    )
    tau = sigma2 * sq_total
    gram = np.outer(sigma2, sigma2) * inner
    return factor, tau, gram


def _bm_df(contrast: np.ndarray, tau: np.ndarray, gram: np.ndarray) -> Optional[float]:
    """Bell-McCaffrey (Satterthwaite) degrees of freedom of one contrast: tr(B)^2 / tr(B^2)."""
    s = contrast**2
    tr1 = float(s @ tau)
    tr2 = float(s @ gram @ s)
    if not (tr1 > 0 and tr2 > 0 and math.isfinite(tr1) and math.isfinite(tr2)):
        return None
    return tr1 * tr1 / tr2


def _htz_df(cmat: np.ndarray, tau: np.ndarray, gram: np.ndarray) -> Optional[float]:
    """Degrees of freedom of the HTZ Wald test of q contrasts (Pustejovsky and Tipton 2018).

    The corrected covariance of the q contrasts is approximated by a Wishart
    whose total variance, standardised by the working covariance
    ``Omega = C diag(tau) C'``, matches: ``eta = q (q + 1) / sum_{g,h}
    gram[g, h] (a_gh^2 + a_gg a_hh)``, ``a = C' Omega^-1 C``. With one contrast
    it is :func:`_bm_df`.
    """
    q = cmat.shape[0]
    omega = cmat @ np.diag(tau) @ cmat.T
    try:
        a = cmat.T @ np.linalg.solve(omega, cmat)
    except np.linalg.LinAlgError as exc:
        warnings.warn(
            f"the working covariance of the {q} contrasts is singular ({exc}), so the "
            "small-sample degrees of freedom could not be computed and no test is reported",
            UserWarning,
            stacklevel=2,
        )
        return None
    da = np.diag(a)
    denom = float(np.sum(gram * (a * a + np.outer(da, da))))
    if not (denom > 0 and math.isfinite(denom)):
        return None
    return q * (q + 1) / denom


def _design_arrays(
    y: Any, group: Any, weights: Any, clusters: Any
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], List[str]]:
    y_a = np.asarray(y, dtype=float)
    g_a = np.asarray([None if pd.isna(v) else _label(v) for v in group], dtype=object)
    n = len(y_a)
    if len(g_a) != n:
        raise ConfigurationError("design_group_rates: y and group differ in length")
    w_a = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if len(w_a) != n:
        raise ConfigurationError("design_group_rates: weights differ in length")
    if np.any(np.isfinite(w_a) & (w_a < 0)):
        raise ConfigurationError("design_group_rates: a weight is negative")
    keep = np.isfinite(y_a) & np.isfinite(w_a) & (w_a > 0) & (g_a != None)  # noqa: E711
    c_a = None
    if clusters is not None:
        c_raw = pd.Series(list(clusters))
        if len(c_raw) != n:
            raise ConfigurationError("design_group_rates: clusters differ in length")
        keep &= c_raw.notna().to_numpy()
        c_a = pd.factorize(c_raw.where(c_raw.notna(), "__none__"))[0]
    names = sorted({str(v) for v in g_a[keep]})
    return y_a[keep], g_a[keep], w_a[keep], None if c_a is None else c_a[keep], names


def design_group_rates(
    y: Any,
    group: Any,
    *,
    weights: Any = None,
    clusters: Any = None,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Hajek rate per group with a cluster-robust linearised covariance.

    Args:
        y: 0/1 outcome per row (nan rows are left out).
        group: the group label per row.
        weights: a nonnegative weight per row (rows of weight 0 are left out);
            None for equal weights.
        clusters: a cluster label per row (several decisions per person or
            branch); None for independent rows.
        confidence_level: of the per-group intervals.

    Returns:
        ``groups`` {g: {n, weight_total, rate, se, n_effective (Kish, within
        the group, from the weights alone), design_effect (variance over the
        simple-random-sampling variance), n_effective_design (rows over the
        design effect: what the clustering and weights leave), interval,
        df (the Bell-McCaffrey degrees of freedom of the interval's t
        quantile when clusters are named; None otherwise), variance_reason
        (why se is None for a group whose outcome does not vary; None
        otherwise)}}, ``covariance`` (rows and columns in ``names`` order;
        None where a variance is not estimable), ``names``, ``n_rows``,
        ``n_clusters``, ``df`` (clusters - 1, None without clusters),
        ``pairwise_df`` ({group: {other: degrees of freedom of their
        difference}} when clusters are named, None otherwise),
        ``small_sample_basis`` (``tau`` and ``gram``, from which
        :func:`design_wald_test` forms its degrees of freedom; None without
        clusters),
        ``kish_n_effective`` (all rows), ``confidence_level`` and ``method``.
    """
    if not (0.0 < float(confidence_level) < 1.0):
        raise ConfigurationError("design_group_rates: confidence_level lies in (0, 1)")
    y_a, g_a, w_a, c_a, names = _design_arrays(y, group, weights, clusters)
    n = len(y_a)
    k = len(names)
    rates = np.zeros(k)
    totals = np.zeros(k)
    infl = np.zeros((n, k))
    for j, g in enumerate(names):
        m = g_a == g
        totals[j] = float(w_a[m].sum())
        rates[j] = float((w_a[m] * y_a[m]).sum() / totals[j]) if totals[j] > 0 else float("nan")
        infl[m, j] = w_a[m] * (y_a[m] - rates[j]) / totals[j]
    # A GROUP IN FEW CLUSTERS OF ITS OWN IS READ ON ITS OWN CLUSTERS (G2-R2
    # re-audit, 2026-12-01). The CR1 variance C / (C - 1) sum_c U_c U_c' and a t
    # quantile on C - 1 degrees of freedom count every cluster of the sample, but
    # a group's variance is estimated only from the clusters that hold it: with
    # 20 rows in 2 clusters of its own and 400 rows in 40 others, its variance
    # rested on one degree of freedom and about half its expected size (design
    # effect 0.24 for independent rows), read with t(39), and a test of a true
    # null rejected in 20% of samples at a stated 5%. Two standard corrections
    # replace it (Bell and McCaffrey 2002; Imbens and Kolesar 2016, who
    # recommend them together; Pustejovsky and Tipton 2018). Each cluster's
    # total for each group is scaled by the factor that makes its expected
    # square, with rows independent, equal to the cluster's true share of the
    # variance (with equal weights 1 / (1 - pi_cg), the CR2 leverage
    # adjustment), so every group's variance is unbiased under that working
    # model. Each reading then takes its own Satterthwaite (Bell-McCaffrey)
    # degrees of freedom from the clusters that carry it: a group's interval
    # from the clusters holding the group, a difference from those holding
    # either group, so a group in 2 clusters of its own reads about 1 degree of
    # freedom whatever the number of clusters elsewhere. Without clusters the
    # rows-as-clusters variance and the normal quantile are kept.
    basis: Optional[Dict[str, Any]] = None
    group_df: Dict[str, Optional[float]] = {}
    pair_df: Dict[str, Dict[str, Optional[float]]] = {}
    if c_a is None:
        u = infl
        n_cl = n
        dof: Optional[int] = None
        cov = (n_cl / (n_cl - 1)) * (u.T @ u) if n_cl > 1 else np.full((k, k), np.nan)
    else:
        n_cl = int(c_a.max()) + 1 if len(c_a) else 0
        dof = max(1, n_cl - 1)
        if n_cl > 1:
            pos = {g: j for j, g in enumerate(names)}
            j_a = np.fromiter((pos[v] for v in g_a), dtype=int, count=n)
            factor, tau, gram = _small_sample_basis(c_a, j_a, w_a, totals, rates * (1 - rates))
            u = np.zeros((n_cl, k))
            np.add.at(u, c_a, infl)
            u = u * factor
            cov = u.T @ u
            basis = {"tau": tau.tolist(), "gram": gram.tolist()}
            for j, g in enumerate(names):
                group_df[g] = _bm_df(np.eye(k)[j], tau, gram)
            for i, g in enumerate(names):
                pair_df[g] = {
                    h: _bm_df(np.eye(k)[i] - np.eye(k)[j], tau, gram)
                    for j, h in enumerate(names)
                    if j != i
                }
        else:
            cov = np.full((k, k), np.nan)
    level = float(confidence_level)
    z_q = float(stats.norm.ppf(0.5 + level / 2))
    # ONE CLUSTER LEAVES THE VARIANCE UNDEFINED (P2 audit, 2026-11-29). With a
    # single cluster (or a single row) C / (C - 1) has no value and every
    # covariance entry is NaN, yet each group still got an interval, built from
    # the row-based Kish size with a t(1) quantile under a method string that
    # says cluster-robust, and se and covariance went into JSON as bare NaN. An
    # undefined variance now gives se, interval and covariance None, and
    # ``variance_reason`` says why.
    variance_reason: Optional[str] = None
    if n_cl < 2:
        variance_reason = (
            f"{'one cluster' if c_a is not None else 'one row'} cannot give a "
            f"{'cluster-robust ' if c_a is not None else ''}variance (it needs at least two "
            f"{'clusters' if c_a is not None else 'rows'})"
        )
    # A GROUP WHOSE OUTCOME DOES NOT VARY HAS NO VARIANCE ESTIMATE (G2 audit,
    # 2026-12-01). Its influence values are all zero, so the linearised variance
    # is 0 and was published as se 0.0, a measured zero sampling error from as
    # few as 3 rows; design_difference and design_wald_test read it as exact and
    # gave p 1.26e-120 for 3 of 3 against 167 of 397, where Fisher's exact test
    # on the same table gives 0.076. A sample that happens to be all 0 or all 1
    # says the rate is near the edge, not that it is known: the group keeps its
    # Wilson interval at its Kish size (the score interval, which holds its level
    # there: [0.44, 1.0] for 3 of 3), but its se is None, its row and column of
    # the covariance are None, and ``variance_reason`` on the group says why, so
    # no Wald interval or test is built on it.
    groups: Dict[str, Any] = {}
    flat: List[int] = []
    for j, g in enumerate(names):
        m = g_a == g
        v = float(cov[j, j])
        p = float(rates[j])
        n_g = int(m.sum())
        srs = p * (1 - p) / n_g if n_g else float("nan")
        interval: Optional[List[float]] = None
        # The group's own degrees of freedom; a group with no variance estimate
        # (constant outcome) keeps its Kish-size interval on clusters - 1.
        df_g = group_df.get(g) if group_df.get(g) is not None else dof
        q = float(stats.t.ppf(0.5 + level / 2, df_g)) if df_g is not None else z_q
        if math.isfinite(v):
            n_star = p * (1 - p) / v if v > 0 else kish_effective_n(w_a[m])
            if n_star > 0:
                lo, hi = _wilson_at(p, n_star, q)
                interval = [float(lo), float(hi)]
        group_reason: Optional[str] = None
        if n_g and math.isfinite(v) and np.ptp(y_a[m]) == 0:
            flat.append(j)
            group_reason = (
                f"the outcome is {y_a[m][0]:g} on all {n_g} rows of {g!r}, so its "
                "sampling variance cannot be estimated from them (a variance of zero would claim "
                "a precision the sample does not give)"
            )
            v = float("nan")
        elif n_g and math.isfinite(v) and c_a is not None:
            # NOR DOES A GROUP THE CLUSTERS CANNOT VARY (G2-R re-audit, 2026-12-01).
            # The cluster-robust variance sums a group's influence values within
            # each cluster, and those sum to 0 inside any cluster that holds the
            # group's rows at the group's own rate. A group filling ONE cluster
            # (or clusters equal to the groups) is that case exactly: se 6e-17,
            # interval [0.7, 0.7], read as exact, and design_difference tested on
            # the other group's variance alone (p 1e-13; Wald F 5.4e30 with one
            # cluster per group). The constant-outcome rule above was the other
            # half of the same class. A variance at rounding level of the simple
            # random sampling variance is no estimate: se, interval and the
            # covariance row are None, with the reason.
            n_cl_g = int(np.unique(c_a[m]).size)
            if n_cl_g < 2 or not (v > 1e-12 * srs):
                flat.append(j)
                group_reason = (
                    f"all {n_g} rows of {g!r} sit in one cluster, so the cluster-robust "
                    "variance has a single cluster total, which is zero by construction, and "
                    "the group's sampling variance cannot be estimated (it needs the group in "
                    "at least two clusters)"
                    if n_cl_g < 2
                    else f"the {n_cl_g} clusters holding {g!r} each hold it at the same "
                    "rate, so the cluster-robust variance is zero to rounding and the group's "
                    "sampling variance cannot be estimated from them"
                )
                v = float("nan")
                interval = None
        groups[g] = {
            "n": n_g,
            "weight_total": float(totals[j]),
            "rate": p,
            "se": math.sqrt(v) if (math.isfinite(v) and v >= 0) else None,
            "n_effective": kish_effective_n(w_a[m]),
            "design_effect": (v / srs) if (srs and srs > 0 and v >= 0) else None,
            "n_effective_design": (n_g * srs / v) if (srs and srs > 0 and v > 0) else None,
            "interval": interval,
            "df": None if group_reason or c_a is None else group_df.get(g),
            "variance_reason": group_reason,
        }
    if flat:
        cov = cov.copy()
        cov[flat, :] = np.nan
        cov[:, flat] = np.nan
        flat_names = {names[j] for j in flat}
        for g in pair_df:
            for h in pair_df[g]:
                if g in flat_names or h in flat_names:
                    pair_df[g][h] = None
    return {
        "groups": groups,
        "names": names,
        "covariance": [[float(x) if math.isfinite(x) else None for x in row] for row in cov],
        "variance_reason": variance_reason,
        "n_rows": int(n),
        "n_clusters": None if c_a is None else int(n_cl),
        "df": dof,
        "pairwise_df": pair_df if c_a is not None else None,
        "small_sample_basis": basis,
        "kish_n_effective": kish_effective_n(w_a),
        "confidence_level": level,
        "method": (
            "Hajek ratio estimate per group; linearised variance summed within "
            + (
                "clusters (cluster-robust sandwich with the Bell-McCaffrey bias reduction, "
                "t on Bell-McCaffrey degrees of freedom from the clusters holding the groups "
                "read)"
                if c_a is not None
                else "rows"
            )
            + "; Wilson interval at the design-effective count"
        ),
    }


def design_difference(est: Mapping[str, Any], group: str, reference: str) -> Dict[str, Any]:
    """``rate_group - rate_reference`` with its Wald interval and p-value.

    A Wald interval and test need a positive variance (P2 audit, 2026-11-29).
    When the variance of the difference was 0 or NaN this returned se 0.0, a
    zero-width interval and p 0.0, significant for any non-zero gap: the NaN
    covariance of one cluster (the could-not-check state of
    :func:`design_group_rates`) became p 0.0, and so did two single-row
    groups. Now ``se``, ``ci`` and ``pvalue`` are None with ``reason``; the
    difference itself is still the measured ``value``. The same holds when
    only ONE of the two groups has an outcome that does not vary (G2 audit,
    2026-12-01): its variance is not estimable (see :func:`design_group_rates`),
    so the difference is not tested on the other group's variance alone.
    """
    names = list(est["names"])
    i, r = names.index(group), names.index(reference)
    cov = np.asarray(est["covariance"], dtype=float)
    d = est["groups"][group]["rate"] - est["groups"][reference]["rate"]
    var = float(cov[i, i] + cov[r, r] - 2 * cov[i, r])
    level = est["confidence_level"]
    dof = est["df"]
    if not math.isfinite(var):
        flat = [
            est["groups"][k].get("variance_reason")
            for k in (group, reference)
            if est["groups"][k].get("variance_reason")
        ]
        return {
            "value": float(d),
            "se": None,
            "ci": None,
            "pvalue": None,
            "df": None,
            "reason": (
                "; ".join(flat) + "; so no Wald interval or test of the difference is formed"
                if flat
                else est.get("variance_reason") or "the variance of the difference is undefined"
            ),
        }
    if var <= 0:
        return {
            "value": float(d),
            "se": None,
            "ci": None,
            "pvalue": None,
            "df": None,
            "reason": (
                "the linearised variance of the difference is zero, so no Wald interval or "
                "test can be formed"
            ),
        }
    # The difference is read on the degrees of freedom of the clusters that
    # hold the two groups (G2-R2 re-audit, 2026-12-01; see
    # :func:`design_group_rates`), not on clusters - 1. An estimate made before
    # the pairwise degrees of freedom were kept is read on its ``df``.
    pair = est.get("pairwise_df")
    if pair is not None:
        dof = (pair.get(group) or {}).get(reference)
        if dof is None:
            return {
                "value": float(d),
                "se": None,
                "ci": None,
                "pvalue": None,
                "df": None,
                "reason": (
                    "the degrees of freedom of the difference could not be formed from the "
                    "clusters holding the two groups, so no Wald interval or test is formed"
                ),
            }
    se = math.sqrt(var)
    z = d / se
    if dof is not None:
        q = float(stats.t.ppf(0.5 + level / 2, dof))
        p = float(2 * stats.t.sf(abs(z), dof))
    else:
        q = float(stats.norm.ppf(0.5 + level / 2))
        p = float(2 * stats.norm.sf(abs(z)))
    # A difference of two rates lies in [-1, 1]; on about one degree of freedom
    # (a group in two clusters) the t quantile is near 12 and the Wald limits
    # would leave that range, so they are cut to it (coverage is unchanged).
    ci = [max(-1.0, float(d - q * se)), min(1.0, float(d + q * se))]
    return {
        "value": float(d),
        "se": se,
        "ci": ci,
        "pvalue": p,
        "df": None if dof is None else float(dof),
        "reason": None,
    }


def design_wald_test(est: Mapping[str, Any], reference: Optional[str] = None) -> Dict[str, Any]:
    """Adjusted Wald F test that every group's rate equals the reference's.

    ``F = (nu - K + 2) / (nu (K - 1)) * W`` on (K - 1, nu - K + 2) degrees of
    freedom (Korn and Graubard 1990, with nu the HTZ degrees of freedom of the
    differences, Pustejovsky and Tipton 2018, in place of C - 1),
    W the Wald statistic of the K - 1 differences on the cluster-robust
    covariance; without clusters the chi-squared form on K - 1 degrees of
    freedom.

    A SINGULAR COVARIANCE IS NO TEST (P2 audit, 2026-11-29). The covariance of
    the differences was pseudo-inverted whatever it was, and a zero matrix
    pseudo-inverts to zero: one group always favoured and the other never
    (the largest disparity there is) gave W 0 and p 1.0, "no difference", and
    through ``analyze_statistical_disparities`` with a weight column the
    finding was ledgered clean and dropped (the row test gave p 6e-28). A
    covariance that is not finite or not of full rank K - 1 now gives
    ``pvalue`` None with ``reason``.
    """
    names = list(est["names"])
    k = len(names)
    if k < 2:
        return {
            "statistic": None,
            "pvalue": None,
            "df": None,
            "test": None,
            "reason": f"{k} group(s) hold a usable row; a test of equal rates needs two",
        }
    ref = reference if reference in names else names[0]
    r = names.index(ref)
    cov = np.asarray(est["covariance"], dtype=float)
    rates = np.array([est["groups"][g]["rate"] for g in names])
    others = [j for j in range(k) if j != r]
    c = np.zeros((k - 1, k))
    for row, j in enumerate(others):
        c[row, j], c[row, r] = 1.0, -1.0
    d = c @ rates
    v = c @ cov @ c.T
    n_cl = est["n_clusters"]
    if n_cl is not None and n_cl - k + 1 < 1:
        return {
            "statistic": None,
            "pvalue": None,
            "df": None,
            "test": f"too few clusters ({n_cl}) for {k} groups",
            "reason": (
                f"{n_cl} cluster(s) leave no denominator degrees of freedom for {k} groups "
                f"(the adjusted F needs at least {k} clusters)"
            ),
        }
    singular: Optional[str] = None
    # A group whose outcome does not vary has no variance estimate (G2 audit,
    # 2026-12-01): one such group gave p 1.26e-120 on 3 rows, so its NaN row of
    # the covariance now refuses the test with the group named.
    flat = [
        est["groups"][g]["variance_reason"]
        for g in names
        if est["groups"][g].get("variance_reason")
    ]
    if not np.all(np.isfinite(v)):
        singular = (
            "; ".join(flat) + "; so no Wald test of the groups is formed"
            if flat
            else est.get("variance_reason") or "the covariance of the differences is undefined"
        )
    else:
        eig = np.linalg.eigvalsh(v)
        top = float(eig.max()) if eig.size else 0.0
        if top <= 0 or int(np.sum(eig > top * 1e-10)) < k - 1:
            singular = (
                "the covariance of the group differences is singular (the outcome does not "
                "vary within some group), so no Wald test can be formed"
            )
    if singular is not None:
        return {
            "statistic": None,
            "pvalue": None,
            "df": None,
            "test": "singular covariance",
            "reason": singular,
        }
    try:
        w = float(d @ np.linalg.pinv(v) @ d)
    except np.linalg.LinAlgError as exc:
        warnings.warn(
            f"design_wald_test: the covariance of the group differences could not be "
            f"inverted ({exc}); no test was run and the p-value is None, not a measurement.",
            UserWarning,
            stacklevel=2,
        )
        return {"statistic": None, "pvalue": None, "df": None, "test": "singular covariance"}
    if n_cl is not None:
        # THE DENOMINATOR DEGREES OF FREEDOM COME FROM THE CLUSTERS HOLDING THE
        # GROUPS (G2-R2 re-audit, 2026-12-01). Korn and Graubard's adjustment on
        # C - 1 let a group in 2 clusters of its own be tested as if all 42
        # clusters informed its variance (20% rejections of a true null at 5%).
        # nu is now the HTZ degrees of freedom of the K - 1 differences
        # (Pustejovsky and Tipton 2018) from the Bell-McCaffrey basis of
        # :func:`design_group_rates`; with two groups it is the difference's
        # own, so F is the square of design_difference's t and gives its
        # p-value. An estimate made without the basis is read on C - 1.
        basis = est.get("small_sample_basis")
        nu: Optional[float] = float(n_cl - 1)
        if basis is not None:
            nu = _htz_df(c, np.asarray(basis["tau"]), np.asarray(basis["gram"]))
        if nu is None or nu - k + 2 <= 0:
            return {
                "statistic": None,
                "pvalue": None,
                "df": None,
                "test": "too few effective degrees of freedom",
                "reason": (
                    "the degrees of freedom of the group differences could not be formed from "
                    "the clusters holding them"
                    if nu is None
                    else f"the clusters holding the groups give the differences {nu:.2g} "
                    f"effective degree(s) of freedom, too few for an adjusted F over {k} groups"
                ),
            }
        d2 = nu - k + 2
        f = w * d2 / (nu * (k - 1))
        return {
            "statistic": float(f),
            "pvalue": float(stats.f.sf(f, k - 1, d2)),
            "df": [k - 1, float(d2)],
            "test": (
                "adjusted Wald F (Korn and Graubard), cluster-robust covariance with the "
                "Bell-McCaffrey correction"
            ),
        }
    return {
        "statistic": w,
        "pvalue": float(stats.chi2.sf(w, k - 1)),
        "df": [k - 1],
        "test": "Wald chi-squared, linearised covariance of the Hajek rates",
    }


def _positions(keys: Any, lookup: Mapping[str, int]) -> np.ndarray:
    """Each element's position in ``lookup`` (-1 for a missing value or an unknown one).

    The keys are factorised and looked up once per distinct key, so the cost
    per row is array indexing, not a Python call.
    """
    kc, uniques = pd.factorize(np.asarray(keys, dtype=object), use_na_sentinel=True)
    table = np.array([lookup.get(u, -1) for u in uniques] + [-1], dtype=np.intp)
    return table[kc]


def _match_margins(
    df: pd.DataFrame, margins: Mapping[str, Mapping[Any, Any]]
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray], Dict[str, Any]]:
    """Margins normalised to 1 and each row's category per margin, plus problems.

    ``codes[attr][i]`` is the position of row i's category in
    ``targets[attr]``, -1 for a missing value or one the margin does not name.
    Each row is matched once here; the bootstrap of
    :func:`poststratified_disparity` indexes these codes in every draw instead
    of matching again.
    """
    targets: Dict[str, Dict[str, float]] = {}
    codes: Dict[str, np.ndarray] = {}
    info: Dict[str, Any] = {"unmatched_values": {}, "absent_categories": {}, "margin_totals": {}}
    for attr, shares in margins.items():
        if attr not in df.columns:
            raise ConfigurationError(f"rake: margin {attr!r} is not a column of the frame")
        # EVERY SHARE IS READ OR REFUSED (P2 audit, 2026-11-29). Only Python
        # int and float shares were kept: a numpy float32, a numeric string or a
        # NaN share was dropped without a word, the others were rescaled to 1,
        # 315 of 400 rows got weight 0 and the result still said raked and
        # measured, naming the dropped category an "unmatched value" of the
        # sample. Any real number (numpy included) is a share; anything else,
        # NaN, infinity or a negative share raises.
        clean: Dict[str, float] = {}
        for k, v in shares.items():
            if isinstance(v, (bool, np.bool_)) or not isinstance(
                v, (int, float, np.integer, np.floating)
            ):
                raise ConfigurationError(
                    f"rake: margin {attr!r} gives {k!r} the share {v!r} "
                    f"({type(v).__name__}); a share is a number of at least 0"
                )
            if not math.isfinite(float(v)) or float(v) < 0:
                raise ConfigurationError(
                    f"rake: margin {attr!r} gives {k!r} the share {v!r}; a share is a finite "
                    "number of at least 0"
                )
            clean[_key(k)] = float(v)
        total = sum(clean.values())
        if total <= 0:
            raise ConfigurationError(f"rake: margin {attr!r} holds no positive share")
        info["margin_totals"][attr] = total
        targets[attr] = {k: v / total for k, v in clean.items() if v > 0}
        # Matched row by row, not by distinct raw value: values that compare
        # equal can print apart (1, 1.0 and True; 0.0 and -0.0), and the key
        # is what they print as.
        col = df[attr].map(lambda v: None if pd.isna(v) else _key(v))
        info["unmatched_values"][attr] = sorted(
            {_label(v) for v, k in zip(df[attr], col) if k is not None and k not in targets[attr]}
        )
        present = set(col.dropna())
        info["absent_categories"][attr] = sorted(set(targets[attr]) - present)
        codes[attr] = _positions(col, {k: j for j, k in enumerate(targets[attr])})
    return targets, codes, info


def _rake_keep(codes: Mapping[str, np.ndarray], w0: np.ndarray) -> np.ndarray:
    """Rows that can be raked: a usable starting weight and a named category in every margin."""
    keep = np.isfinite(w0) & (w0 > 0)
    for c in codes.values():
        keep &= c >= 0
    return keep


def _absent_in(codes: Mapping[str, np.ndarray], targets: Mapping[str, Mapping[str, float]]) -> bool:
    """True when some margin names a category no row carries."""
    for attr, c in codes.items():
        k = len(targets[attr])
        if np.bincount(c[c >= 0], minlength=k)[:k].min() == 0:
            return True
    return False


def _ipf(
    codes: Mapping[str, np.ndarray],
    targets: Mapping[str, Mapping[str, float]],
    keep: np.ndarray,
    w0: np.ndarray,
    max_iter: int,
    tol: float,
) -> Tuple[np.ndarray, float, int]:
    """Iterative proportional fitting on integer codes; returns weights, error, iterations.

    Each weighting cell's rows are found once, as an index array, before the
    iterations; a cell's sum and rescaling then touch the same elements in the
    same order as a boolean mask would, so the weights are the same to the bit.
    """
    w = np.where(keep, w0, 0.0).astype(float)
    total = w.sum()
    cells = [
        (np.flatnonzero(keep & (c == j)), share)
        for attr, c in codes.items()
        for j, share in enumerate(targets[attr].values())
    ]
    err = float("inf")
    it = 0
    for it in range(1, int(max_iter) + 1):
        for rows, share in cells:
            s = w[rows].sum()
            if s > 0:
                w[rows] *= share * total / s
        err = 0.0
        for rows, share in cells:
            err = max(err, abs(float(w[rows].sum()) / float(total) - share))
        if err < tol:
            break
    return w, float(err), it


def rake(
    df: pd.DataFrame,
    margins: Mapping[str, Mapping[Any, Any]],
    *,
    weight_column: Optional[str] = None,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> Dict[str, Any]:
    """Raking ratio weights so the weighted rows match the population margins.

    Args:
        df: the rows.
        margins: ``{attribute: {value: share}}``, the shape of the platform's
            ``benchmarks``; values are matched case-insensitively and the
            shares of each attribute are scaled to sum to 1.
        weight_column: starting (design) weights; equal weights otherwise.
        max_iter, tol: iterative proportional fitting stops when every
            weighted share is within ``tol`` (finite, above 0) of its target,
            after at most ``max_iter`` (at least 1) iterations.

    Returns:
        ``status`` (raked or could_not_check, the latter also when the fit
        did not converge), ``reason``, ``weights`` (one per row of ``df``; 0
        for rows left out; None unless raked), ``rows_used``, ``rows_left_out``
        (a value the margins do not name, or a missing value),
        ``unmatched_values``, ``absent_categories``, ``margins_used``,
        ``margin_totals``, ``converged``, ``iterations``,
        ``max_margin_error``, ``kish_n_effective``, ``weight_ratio`` (largest
        over smallest positive weight) and ``method``.
    """
    targets, codes, info = _match_margins(df, margins)
    w0 = np.ones(len(df)) if weight_column is None else df[weight_column].to_numpy(dtype=float)
    return _rake_matched(targets, codes, info, w0, max_iter=max_iter, tol=tol)


def _rake_matched(
    targets: Dict[str, Dict[str, float]],
    codes: Dict[str, np.ndarray],
    info: Dict[str, Any],
    w0: np.ndarray,
    *,
    max_iter: int,
    tol: float,
) -> Dict[str, Any]:
    """:func:`rake` on margins already matched by :func:`_match_margins`."""
    # The stopping rule is read, never guessed (G2 audit, 2026-12-01): tol NaN
    # made every iteration "not converged" with a margin error of 0.0, and
    # max_iter 0 ran no iteration at all; both are now refused.
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ConfigurationError(
            f"rake: max_iter is a whole number of at least 1, not {max_iter!r}"
        )
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float, np.integer, np.floating))
        or not (math.isfinite(float(tol)) and float(tol) > 0)
    ):
        raise ConfigurationError(f"rake: tol is a finite number above 0, not {tol!r}")
    n = len(w0)
    keep = _rake_keep(codes, w0)
    base: Dict[str, Any] = {
        **info,
        "margins_used": targets,
        "rows_used": int(keep.sum()),
        "rows_left_out": int(n - keep.sum()),
        "method": "raking ratio by iterative proportional fitting (Deville and Sarndal 1992)",
    }
    absent = {a: v for a, v in info["absent_categories"].items() if v}
    if absent:
        return {
            **base,
            "status": "could_not_check",
            "reason": (
                "the population holds categories no row of the sample has ("
                + "; ".join(f"{a}: {', '.join(v)}" for a, v in absent.items())
                + "); no reweighting of these rows can represent them"
            ),
            "weights": None,
        }
    if keep.sum() == 0:
        return {
            **base,
            "status": "could_not_check",
            "reason": "no row can be raked",
            "weights": None,
        }
    w, err, it = _ipf(codes, targets, keep, w0, max_iter, tol)
    pos = w[w > 0]
    if not err < tol:
        # NOT RAKED IS NOT "raked" (G2 audit, 2026-12-01). Weights that stop
        # short of the margins do not represent the population, and the result
        # used to say status raked beside converged False; poststratified_disparity
        # refused it, a direct caller had to know to look. The last iterate is
        # not handed out as raking weights.
        return {
            **base,
            "status": "could_not_check",
            "reason": (
                f"raking did not converge in {it} iterations (largest margin error "
                f"{err:.2g}); the margins may contradict each other"
            ),
            "weights": None,
            "converged": False,
            "iterations": int(it),
            "max_margin_error": float(err),
        }
    return {
        **base,
        "status": "raked",
        "reason": None,
        "weights": w,
        "converged": bool(err < tol),
        "iterations": int(it),
        "max_margin_error": float(err),
        "kish_n_effective": kish_effective_n(pos),
        "weight_ratio": float(pos.max() / pos.min()) if pos.size else None,
    }


def _favourable(series: pd.Series, column: str, favourable_value: Any):
    from ..._favourable import resolve_favourable_label

    labels = list(pd.unique(series.dropna()))
    if len(labels) > 2:
        return None, None, f"{column!r} holds {len(labels)} values; a rate needs two"
    return resolve_favourable_label(
        labels,
        column,
        None if favourable_value is None else {column: favourable_value},
        # The callers' parameter, so the refusal names a keyword they take.
        declare_with="favourable_value=<the favourable label>",
    )


def poststratified_disparity(
    df: pd.DataFrame,
    outcome: str,
    attribute: str,
    margins: Mapping[str, Mapping[Any, Any]],
    *,
    strata: Optional[Sequence[str]] = None,
    favourable_value: Any = None,
    reference_group: Any = None,
    weight_column: Optional[str] = None,
    cluster_column: Optional[str] = None,
    confidence_level: float = 0.95,
    n_bootstrap: int = 500,
    seed: int = 0,
    max_iter: int = 200,
) -> Dict[str, Any]:
    """An outcome's group rates and gaps in the sample and in the served population.

    The audit sample is raked to known population margins (``margins``, the
    platform's ``benchmarks`` shape, restricted to ``strata`` when given) and
    the disparity is reported twice, side by side: as the sample shows it
    (with the design weights in ``weight_column`` when given) and as the
    reweighted rows estimate it for the population.

    Raking on the compared attribute alone leaves every group's rate where it
    was: a Hajek rate does not move when one group's weights are scaled
    together. The population view moves through the other margins (age,
    region, or the other protected attributes of a reference population).

    Args:
        df: the audit rows.
        outcome: a two-valued outcome column.
        attribute: the protected attribute whose groups are compared.
        margins: ``{column: {value: share}}`` of the served population.
        strata: the margin columns to rake on (default: every margin).
        favourable_value: the favourable outcome; undeclared, a recognised
            label is assumed and ``direction_basis`` says so.
        reference_group: the group the gaps are taken against (default: the
            highest population rate).
        weight_column: design weights the sample already carries.
        cluster_column: clusters (several decisions per person or branch),
            resampled whole in the bootstrap and used by the sample's
            linearised variance.
        confidence_level, n_bootstrap, seed: the percentile bootstrap of the
            population figures (rows or clusters resampled and re-raked in
            every draw).
        max_iter: raking iterations.

    Returns:
        ``status`` (measured or could_not_check), ``reason``, ``outcome``,
        ``attribute``, ``favourable_value``, ``direction_basis``, ``strata``,
        ``raking`` {converged, iterations, max_margin_error,
        kish_n_effective, weight_ratio, margins_used, unmatched_values,
        rows_left_out}, ``reference_group``, ``reference_basis``, ``sample``
        and ``population`` (each {groups {g: {n, n_effective, rate,
        interval}}, comparisons [{group, reference_group, difference, ci,
        reason (why ci is None)}]}), ``constant_groups`` (groups whose outcome
        does not vary: Wilson interval at their Kish size on both sides, no
        interval for a gap to them), ``shift`` [{group, sample_difference,
        population_difference, change}], ``confidence_level``, ``n_bootstrap``, ``interval_method``,
        ``statement`` and ``limits``. Differences are group minus reference.
    """
    for col in [outcome, attribute, weight_column, cluster_column]:
        if col is not None and col not in df.columns:
            raise ConfigurationError(f"poststratified_disparity: {col!r} is not a column")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 100:
        raise ConfigurationError("poststratified_disparity: n_bootstrap is an integer >= 100")
    if not (0.0 < float(confidence_level) < 1.0):
        raise ConfigurationError("poststratified_disparity: confidence_level lies in (0, 1)")
    use = {k: v for k, v in margins.items() if strata is None or k in strata}
    if strata is not None and set(strata) - set(use):
        raise ConfigurationError(
            f"poststratified_disparity: strata {sorted(set(strata) - set(use))} have no margin"
        )
    base: Dict[str, Any] = {
        "outcome": outcome,
        "attribute": attribute,
        "strata": sorted(use),
        "confidence_level": float(confidence_level),
        "n_bootstrap": n_bootstrap,
        "interval_method": (
            "sample: Wilson / Wald on the linearised covariance; population: percentile "
            "bootstrap, " + ("clusters" if cluster_column else "rows") + " resampled and "
            "re-raked in every draw"
        ),
        "limits": POSTSTRAT_LIMITS,
    }

    def refuse(reason: str, **extra: Any) -> Dict[str, Any]:
        return {**base, **extra, "status": "could_not_check", "reason": reason}

    if not use:
        return refuse("no margin was given for the population")
    # One outcome on every row: the bootstrap and the linearised variance are
    # both zero, and the result read "measured" with intervals [0, 0] on both
    # sides (P2 audit, 2026-11-29), a certainty no sample gives. Asked before
    # the direction, which a lone code 1 no longer settles without a declaration:
    # the column itself is the reason nothing can be measured.
    if df[outcome].dropna().nunique() < 2:
        return refuse(
            f"{outcome!r} takes one value on every row, so no rate can differ between groups "
            "and no interval can be estimated"
        )
    fav, basis, why = _favourable(df[outcome], outcome, favourable_value)
    if fav is None:
        return refuse(why or "the favourable outcome could not be determined")
    base["favourable_value"] = _label(fav)
    base["direction_basis"] = basis
    y = np.where(df[outcome].isna(), np.nan, (df[outcome] == fav).astype(float))
    if np.unique(y[np.isfinite(y)]).size < 2:
        return refuse(
            f"{outcome!r} takes one value on every row, so no rate can differ between groups "
            "and no interval can be estimated"
        )
    grp = df[attribute]
    targets, codes, match_info = _match_margins(df, use)
    w_start = np.ones(len(df)) if weight_column is None else df[weight_column].to_numpy(dtype=float)
    rk = _rake_matched(targets, codes, match_info, w_start, max_iter=max_iter, tol=1e-8)
    raking = {k: rk.get(k) for k in (
        "converged", "iterations", "max_margin_error", "kish_n_effective", "weight_ratio",
        "margins_used", "unmatched_values", "absent_categories", "rows_left_out", "method",
    )}  # fmt: skip
    base["raking"] = raking
    if rk["status"] != "raked":
        # Non-convergence included: rake refuses it with its own reason.
        return refuse(rk["reason"])
    w_pop = rk["weights"]
    w_samp = w_start
    clusters = None if cluster_column is None else df[cluster_column]
    samp = design_group_rates(y, grp, weights=w_samp, clusters=clusters,
                              confidence_level=confidence_level)  # fmt: skip
    pop = design_group_rates(y, grp, weights=w_pop, clusters=clusters,
                             confidence_level=confidence_level)  # fmt: skip
    names = [g for g in pop["names"] if pop["groups"][g]["weight_total"] > 0]
    if len(names) < 2:
        return refuse(f"fewer than two groups of {attribute!r} keep a row after raking")
    if reference_group is not None:
        ref = _label(reference_group)
        if ref not in names:
            return refuse(f"the reference group {ref!r} has no row after raking")
        ref_basis = "declared"
    else:
        ref = max(names, key=lambda g: (pop["groups"][g]["rate"], g))
        ref_basis = "highest population rate"
    others = [g for g in names if g != ref]

    # Bootstrap of the population figures, re-raking in every draw. Rows are
    # matched to the margins and groups once, above and here; a draw indexes
    # those integer codes, so it costs array operations, not a Python call per
    # row, and draws the same random numbers in the same order as before.
    rng = np.random.default_rng(seed)
    if cluster_column is not None:
        cl_codes, cl_index = pd.factorize(df[cluster_column], use_na_sentinel=False)
        n_units = len(cl_index)
        # Rows of each cluster, in row order, laid end to end.
        cl_order = np.argsort(cl_codes, kind="stable")
        cl_size = np.bincount(cl_codes, minlength=n_units)
        cl_start = np.cumsum(cl_size) - cl_size
    else:
        cl_codes, n_units = None, len(df)
    g_labels = grp.map(lambda v: None if pd.isna(v) else _label(v))
    g_codes = _positions(g_labels, {g: j for j, g in enumerate(names)})
    draws: Dict[str, List[float]] = {g: [] for g in names}
    diffs: Dict[str, List[float]] = {g: [] for g in others}
    failed = 0
    for _ in range(n_bootstrap):
        picks = rng.integers(0, n_units, size=n_units)
        if cl_codes is None:
            idx = picks
        else:
            sizes = cl_size[picks]
            first = np.repeat(cl_start[picks] - (np.cumsum(sizes) - sizes), sizes)
            idx = cl_order[first + np.arange(int(sizes.sum()))]
        codes_b = {a: c[idx] for a, c in codes.items()}
        w0_b = w_start[idx]
        keep_b = _rake_keep(codes_b, w0_b)
        if _absent_in(codes_b, targets) or not keep_b.any():
            failed += 1
            continue
        wb, _err, _it = _ipf(codes_b, targets, keep_b, w0_b, max_iter, 1e-8)
        yb = y[idx]
        gb = g_codes[idx]
        usable = np.isfinite(yb) & (wb > 0)
        rates_b: Dict[str, float] = {}
        for j, g in enumerate(names):
            m = (gb == j) & usable
            s = wb[m].sum()
            rates_b[g] = float((wb[m] * yb[m]).sum() / s) if s > 0 else float("nan")
        if any(not np.isfinite(rates_b[g]) for g in names):
            failed += 1
            continue
        for g in names:
            draws[g].append(rates_b[g])
        for g in others:
            diffs[g].append(rates_b[g] - rates_b[ref])
    if failed > 0.1 * n_bootstrap:
        return refuse(
            f"{failed} of {n_bootstrap} bootstrap draws could not be raked or lost a group; "
            f"the sample is too thin in some weighting cell for an interval"
        )
    lo_q, hi_q = (1 - confidence_level) / 2, 1 - (1 - confidence_level) / 2

    # A GROUP WHOSE OUTCOME DOES NOT VARY IS NOT BOOTSTRAPPED (G2 audit,
    # 2026-12-01). Every resample of it has the same rate, so its percentile
    # interval was [1.0, 1.0] for about 20 rows all favourable, and a gap to it
    # carried only the other group's spread ([-1.0, -1.0] for two such groups):
    # the certainty no sample gives that the one-outcome refusal above names,
    # one level down. Such a group keeps the Wilson interval at its Kish size
    # under the raked weights (design_group_rates), and a gap to it gets no
    # interval, with the reason, on either side.
    constant = sorted(
        g
        for g in names
        if samp["groups"][g].get("variance_reason") or pop["groups"][g].get("variance_reason")
    )

    def side(est: Mapping[str, Any], boot: bool) -> Dict[str, Any]:
        groups = {}
        for g in names:
            row = est["groups"][g]
            interval = (
                [float(np.quantile(draws[g], lo_q)), float(np.quantile(draws[g], hi_q))]
                if boot and not row.get("variance_reason")
                else row["interval"]
            )
            groups[g] = {
                "n": row["n"],
                "n_effective": row["n_effective"],
                "rate": row["rate"],
                "interval": interval,
            }
        comps = []
        for g in others:
            d = design_difference(est, g, ref)
            ci, why = d["ci"], d["reason"]
            if boot:
                flat = [
                    est["groups"][k]["variance_reason"]
                    for k in (g, ref)
                    if est["groups"][k].get("variance_reason")
                ]
                if flat:
                    ci = None
                    why = "; ".join(flat) + "; so the bootstrap of the gap has no spread from it"
                else:
                    ci = [float(np.quantile(diffs[g], lo_q)), float(np.quantile(diffs[g], hi_q))]
                    why = None
            comps.append(
                {
                    "group": g,
                    "reference_group": ref,
                    "difference": d["value"],
                    "ci": ci,
                    "reason": why,
                }
            )
        return {"groups": groups, "comparisons": comps}

    sample_side = side(samp, False)
    pop_side = side(pop, True)
    shift = []
    for cs, cp in zip(sample_side["comparisons"], pop_side["comparisons"]):
        shift.append(
            {
                "group": cs["group"],
                "sample_difference": cs["difference"],
                "population_difference": cp["difference"],
                "change": cp["difference"] - cs["difference"],
            }
        )
    worst = max(shift, key=lambda s: abs(s["change"])) if shift else None
    return {
        **base,
        "status": "measured",
        "reason": None,
        "reference_group": ref,
        "reference_basis": ref_basis,
        "sample": sample_side,
        "population": pop_side,
        "shift": shift,
        "n_bootstrap_used": n_bootstrap - failed,
        "constant_groups": constant,
        "statement": (
            f"Raked to {len(use)} population margin(s), the reweighted rows are worth about "
            f"{rk['kish_n_effective']:.0f} independent rows. "
            + (
                f"The largest change is for {worst['group']}: a gap of "
                f"{worst['sample_difference']:+.3f} in the sample is "
                f"{worst['population_difference']:+.3f} in the population."
                if worst
                else ""
            )
        ),
    }


def _apply_design_to_disparity(
    result: Any,
    df: pd.DataFrame,
    weights: Optional[np.ndarray],
    clusters: Optional[pd.Series],
    *,
    alpha: float,
    weight_column: Optional[str] = None,
    cluster_column: Optional[str] = None,
    confidence_level: float = 0.95,
) -> None:
    """Make a binary outcome disparity result design-based, in place (G-06).

    Called by ``analyze_statistical_disparities`` when ``weight_column`` or
    ``cluster_column`` is declared. Group rates become Hajek estimates, the
    difference intervals and the test use the cluster-robust covariance, every
    group carries its Kish effective size, and the row-based values are kept
    under ``design["rows"]``. Results that are not a two-valued outcome get a
    ``design`` saying the declared design was not applied, and why.
    """
    gs = result.group_statistics or {}
    pos = result.positive_class_used
    binary = bool(gs) and all("positive_rate" in v for v in gs.values()) and pos is not None
    declared = {"weight_column": weight_column, "cluster_column": cluster_column}
    if (
        not binary
        or result.feature not in df.columns
        or result.protected_attribute not in df.columns
    ):
        result.design = {
            "applied": False,
            "reason": (
                "the declared weights and clusters are applied to two-valued outcomes only; "
                "this result is row-based"
            ),
        }
        return
    names = list(gs)
    a = df[result.protected_attribute].map(lambda v: None if pd.isna(v) else str(v))
    in_names = a.isin(names).to_numpy()
    yv = df[result.feature]
    y = np.where(yv.isna() | ~in_names, np.nan, (yv.map(str) == str(pos)).astype(float))
    est = design_group_rates(
        y,
        a,
        weights=weights,
        clusters=clusters,
        confidence_level=confidence_level,
    )
    names = [g for g in names if g in est["groups"]]
    if len(names) < 2:
        result.design = {"applied": False, "reason": "fewer than two groups keep a weighted row"}
        return
    rows_view = {
        "group_statistics": {g: dict(v) for g, v in gs.items()},
        "pvalue": result.pvalue,
        "test_name": result.test_name,
        "confidence_interval": result.confidence_interval,
        "privileged_group": result.privileged_group,
        "disadvantaged_group": result.disadvantaged_group,
        "effect_size": result.effect_size,
        "shortfall": result.shortfall,
    }
    rates = {g: est["groups"][g]["rate"] for g in names}
    ref = result.reference_group if result.reference_group in names else None
    if ref is None or (result.reference_basis or "") != "declared":
        if result.direction_not_determined_reason is None:
            ref = max(names, key=lambda g: (rates[g], g))
        else:
            ref = max(names, key=lambda g: (est["groups"][g]["weight_total"], g))
    new_gs: Dict[str, Dict[str, Any]] = {}
    for g in names:
        e = est["groups"][g]
        row: Dict[str, Any] = {
            "positive_rate": e["rate"],
            "n": e["n"],
            "weight_total": e["weight_total"],
            "n_effective": e["n_effective"],
            "design_effect": e["design_effect"],
            "n_effective_design": e["n_effective_design"],
            "rate_interval": e["interval"],
        }
        if g != ref:
            d = design_difference(est, g, ref)
            row["difference_vs_reference"] = d["value"]
            row["difference_ci"] = d["ci"]
            if result.direction_not_determined_reason is None:
                row["shortfall"] = float((rates[ref] - rates[g]) * e["n"])
                row["shortfall_ci"] = (
                    [-d["ci"][1] * e["n"], -d["ci"][0] * e["n"]] if d["ci"] else None
                )
            ratio = rates[g] / rates[ref] if rates[ref] > 0 else None
            row["ratio_vs_reference"] = ratio
        new_gs[g] = row
    test = design_wald_test(est, ref)
    result.group_statistics = new_gs
    result.reference_group = ref
    if test["pvalue"] is not None:
        result.pvalue = float(test["pvalue"])
        result.test_statistic = float(test["statistic"])
        result.test_name = test["test"]
    else:
        # The declared design could not be tested (one cluster, or a covariance
        # with no variance in it). The row-based p-value answers a different
        # question (rows as independent, unweighted draws), so it is not kept
        # under the design: the comparison is not testable, with the reason,
        # never "clean" and never the row test passed off as the design's.
        result.pvalue = float("nan")
        result.test_statistic = float("nan")
        result.test_name = "design-based Wald test (not run)"
        result.not_testable_reason = (
            "the declared weights and clusters could not be tested: "
            + str(test.get("reason") or test.get("test") or "no test could be formed")
        )
    others = [g for g in names if g != ref]
    result.disparity_magnitude = float(max(abs(rates[g] - rates[ref]) for g in others))
    if len(names) == 2:
        dci = new_gs[others[0]]["difference_ci"]
        result.confidence_interval = (None, None) if dci is None else (float(dci[0]), float(dci[1]))
        result.interval_method = "Wald on the linearised design covariance (group minus reference)"
    if result.direction_not_determined_reason is None:
        ordered = sorted(names, key=lambda g: (rates[g], g))
        result.privileged_group, result.disadvantaged_group = ordered[-1], ordered[0]
        worst = sorted(others, key=lambda g: (-new_gs[g]["shortfall"], g))[0]
        result.shortfall = new_gs[worst]["shortfall"]
        sc = new_gs[worst]["shortfall_ci"]
        result.shortfall_ci = None if sc is None else (float(sc[0]), float(sc[1]))
        total_w = sum(est["groups"][g]["weight_total"] for g in names)
        result.affected_share = float(
            est["groups"][worst]["weight_total"] / total_w * (rates[ref] - rates[worst])
        )
    # Cramer's V of the weighted 2 x K table of shares (no bias correction).
    tab = np.array(
        [[est["groups"][g]["weight_total"] * r, est["groups"][g]["weight_total"] * (1 - r)]
         for g, r in ((g, rates[g]) for g in names)]
    )  # fmt: skip
    exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = float(np.nansum((tab - exp) ** 2 / exp))
    v = math.sqrt(chi / tab.sum()) if tab.sum() > 0 else float("nan")
    result.effect_size = float(v)
    result.effect_size_ci = None
    result.effect_size_ci_method = None
    result.spread = None
    from ...preprocessing.bias_detection import statistical as _st

    result.significance = _st._interpret_significance(result.pvalue, alpha)
    result.effect_interpretation = _st._interpret_effect_size(result.effect_size, "Cramér's V")
    result.design = {
        "applied": True,
        **declared,
        "n_rows": est["n_rows"],
        "n_clusters": est["n_clusters"],
        "kish_n_effective": est["kish_n_effective"],
        "method": est["method"],
        "test": test,
        "not_recomputed": [
            "effect_size_ci (row bootstrap; dropped)",
            "spread (dropped)",
            "secondary_tests",
            "missing_demographic_bounds",
        ],
        "rows": rows_view,
        "limits": DESIGN_LIMITS,
    }


def _apply_design_to_representation(
    result: Any,
    df: pd.DataFrame,
    weights: Optional[np.ndarray],
    clusters: Optional[pd.Series],
    *,
    benchmark: Optional[Mapping[Any, float]],
    aliases: Optional[Mapping[str, str]],
    underrepresentation_threshold: float,
    overrepresentation_threshold: float,
    significance_level: float,
    weight_column: Optional[str] = None,
    cluster_column: Optional[str] = None,
) -> None:
    """Make a representation result describe the weighted rows, in place (G-06).

    Shares become weighted (Hajek) shares with design-based Wilson intervals
    and each group's Kish effective size; ratios and the severity are re-read
    from them with the same thresholds and grading; the goodness-of-fit test
    is divided by the mean design effect of the shares (Rao and Scott's
    first-order correction). The row-based values are kept under
    ``design["rows"]``.
    """
    from ...preprocessing.bias_detection import representation as _rp

    attr = result.attribute
    col = df[attr]
    present = col.notna().to_numpy()
    labels = [lab for lab in result.group_distributions]
    label_text = col.map(lambda v: None if pd.isna(v) else v)
    rows_view = {
        "group_distributions": dict(result.group_distributions),
        "group_distribution_ci": dict(result.group_distribution_ci),
        "representation_ratios": dict(result.representation_ratios),
        "underrepresented_groups": list(result.underrepresented_groups),
        "overrepresented_groups": list(result.overrepresented_groups),
        "severity": getattr(result.severity, "value", result.severity),
        "chi_squared_statistic": result.chi_squared_statistic,
        "chi_squared_pvalue": result.chi_squared_pvalue,
    }
    shares: Dict[Any, float] = {}
    cis: Dict[Any, Tuple[float, float]] = {}
    neff: Dict[str, float] = {}
    deffs: List[float] = []
    w_all = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    ok = present & np.isfinite(w_all) & (w_all > 0)
    n_rows = int(ok.sum())
    for lab in labels:
        y = np.where(ok, (label_text == lab).to_numpy(dtype=float), np.nan)
        est = design_group_rates(
            y,
            np.array(["all" if k else None for k in ok], dtype=object),
            weights=weights,
            clusters=clusters,
        )
        e = est["groups"].get("all")
        if e is None:
            continue
        shares[lab] = e["rate"]
        cis[lab] = (
            (float("nan"), float("nan"))
            if e["interval"] is None
            else (e["interval"][0], e["interval"][1])
        )
        m = ok & (label_text == lab).to_numpy()
        neff[str(lab)] = kish_effective_n(w_all[m])
        if e["design_effect"] is not None and np.isfinite(e["design_effect"]):
            deffs.append(float(e["design_effect"]))
    alias_map = {_rp._group_key(k): _rp._group_key(v) for k, v in (aliases or {}).items()}
    norm: Dict[str, float] = {}
    for lab, sh in shares.items():
        c = _rp._canonical_group(lab, alias_map)
        norm[c] = norm.get(c, 0.0) + sh
    result.group_distributions = shares
    result.group_distribution_ci = cis
    mean_deff = float(np.mean(deffs)) if deffs else 1.0
    graded = bool(benchmark) and result.not_graded_reason is None
    if benchmark:
        # The unweighted pass's reader, on the weighted shares (G2-R2 re-audit,
        # 2026-12-01): this re-read renormalised every benchmark, so one leaving an
        # observed group out was rescaled here even where the unweighted ratios
        # read it as given. The unweighted pass already warned.
        reading = _rp._read_reference_shares(benchmark, norm, key=_rp._group_key)
        bn = reading.shares if reading.readable else {}
        ratios = _rp._GroupRatios(aliases=alias_map)
        under: List[Dict[str, Any]] = []
        over: List[Dict[str, Any]] = []
        for g, actual in norm.items():
            exp_p = bn.get(g)
            if exp_p and exp_p > 0:
                r = actual / exp_p
                ratios[g] = r
                entry = {
                    "group": g,
                    "ratio": r,
                    "actual_proportion": actual,
                    "expected_proportion": exp_p,
                    "count": int(round(actual * n_rows)),
                    "n_effective": neff.get(g),
                    "weighted": True,
                }
                if r < underrepresentation_threshold:
                    under.append({**entry, "deficit": int((exp_p - actual) * n_rows)})
                elif r > overrepresentation_threshold:
                    over.append({**entry, "surplus": int((actual - exp_p) * n_rows)})
        # A benchmark group whose absence the unweighted pass could not state (the
        # unmatched labels may be it, G2-R3 re-audit 2026-12-01) gets no 0.0 here
        # either: the labels are the same rows, only weighted.
        absence_unknown = {
            e.get("group") for e in (getattr(result, "benchmark_groups_not_measured", None) or [])
        }
        for g, exp_p in bn.items():
            if exp_p and exp_p > 0 and g not in norm and g not in absence_unknown:
                ratios[g] = 0.0
                under.append(
                    {
                        "group": g,
                        "ratio": 0.0,
                        "actual_proportion": 0.0,
                        "expected_proportion": exp_p,
                        "count": 0,
                        "deficit": int(exp_p * n_rows),
                        "absent": True,
                    }
                )
        result.representation_ratios = ratios
        if graded:
            result.underrepresented_groups = under
            result.overrepresented_groups = over
            result.severity = _rp._determine_severity(under, ratios, over)
        stat, p, reason = _rp._chi_squared_representation_test(norm, bn, n_rows)
        if stat is not None and p is not None:
            stat = float(stat) / mean_deff
            k = sum(1 for v in bn.values() if v and v > 0)
            p = float(stats.chi2.sf(stat, max(1, k - 1)))
        result.chi_squared_statistic = stat
        result.chi_squared_pvalue = p
        result.chi_squared_not_run_reason = reason
        result.chi_squared_significant = None if p is None else bool(p < significance_level)
    result.design = {
        "applied": True,
        "weight_column": weight_column,
        "cluster_column": cluster_column,
        "n_rows": n_rows,
        "kish_n_effective": kish_effective_n(w_all[ok]),
        "n_effective": neff,
        "mean_design_effect": mean_deff,
        "test": (
            "goodness of fit on the weighted shares, divided by the mean design effect "
            "(Rao and Scott first-order correction)"
        ),
        "method": (
            "Hajek shares; linearised variance summed within "
            + ("clusters" if clusters is not None else "rows")
            + "; Wilson interval at the design-effective count"
        ),
        "rows": rows_view,
        "limits": DESIGN_LIMITS,
    }
