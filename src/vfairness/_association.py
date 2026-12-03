"""Shared association arithmetic for the bias screens (private).

One bias-corrected Cramér's V and one permutation null, so that the proxy
screen, the historical-pattern screen and ``association_strength`` cannot drift
apart. Before this module the library carried three copies of the Bergsma
correction (``evaluation.vfairness_metrics.discovery._cramers_v``,
``preprocessing.bias_detection.proxy._compute_all_correlations`` and the
feature-engineering correlation matrix), and two of them disagreed on a 2x2
table because one fed the correction a Yates-corrected chi-square.

The statistics here work on integer codes so that a permutation null of a few
hundred draws costs milliseconds per pair. The observed statistic is computed by
the same function as the permuted ones, so the p-value is a test of exactly the
number that is reported.

References:
    Bergsma, W. (2013). A bias-correction for Cramér's V and Tschuprow's T.
    Journal of the Korean Statistical Society, 42(3), 323-328.

    Besag, J. and Clifford, P. (1991). Sequential Monte Carlo p-values.
    Biometrika, 78(2), 301-304.

    Phipson, B. and Smyth, G. K. (2010). Permutation p-values should never be
    zero. Statistical Applications in Genetics and Molecular Biology, 9(1).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

#: Estimator names written into results, one per pairing of column types.
CRAMERS_V = "cramers_v_bergsma"
CORRELATION_RATIO = "correlation_ratio"
ABS_PEARSON = "abs_pearson"

#: Reasons ``bergsma_cramers_v`` and ``bergsma_v_from_chi2`` give for a value it could not identify.
EMPTY_TABLE = "empty_table"
SINGLE_LEVEL = "single_level"
TOO_FEW_ROWS = "too_few_rows"
CORRECTION_CONSUMED_TABLE = "correction_consumed_table"
NON_FINITE = "non_finite"


def bergsma_cramers_v(table: np.ndarray) -> Tuple[float, str]:
    """Bias-corrected Cramér's V of a contingency table (Bergsma 2013).

    Uses the uncorrected Pearson chi-square (no Yates continuity correction):
    Bergsma's correction already removes the small-sample inflation, and a
    Yates chi-square under it double-corrects a 2x2 table.

    Rows or columns that hold no observation are dropped first, so a level that
    a category dtype declares but the data never uses does not count as a
    dimension.

    Returns:
        ``(v, reason)``. ``v`` is NaN when the corrected statistic is not
        identified on this table, and ``reason`` is then one of
        :data:`EMPTY_TABLE`, :data:`SINGLE_LEVEL`, :data:`TOO_FEW_ROWS`,
        :data:`CORRECTION_CONSUMED_TABLE` or :data:`NON_FINITE`. ``reason`` is
        the empty string when ``v`` is a measurement. A clamped zero from a weak
        association is a measurement, not a refusal.
    """
    obs = np.asarray(table, dtype=float)
    if obs.ndim != 2 or obs.size == 0:
        return float("nan"), EMPTY_TABLE
    obs = obs[obs.sum(axis=1) > 0][:, obs.sum(axis=0) > 0]
    n = float(obs.sum())
    if obs.size == 0 or n <= 0:
        return float("nan"), EMPTY_TABLE
    r, k = obs.shape
    if r < 2 or k < 2:
        return float("nan"), SINGLE_LEVEL
    return bergsma_v_from_chi2(_pearson_chi2(obs), n, r, k)


def bergsma_v_from_chi2(chi2: float, n: float, rows: int, cols: int) -> Tuple[float, str]:
    """Bias-corrected Cramér's V (Bergsma 2013) from a chi-square already computed.

    The one place the correction is written. :func:`bergsma_cramers_v` calls
    it after dropping empty rows and columns; a caller that computes many
    chi-squares at once on tables of a fixed shape (the bootstrap of the
    disparity screen's V) passes them here with that shape. ``chi2`` must be
    the uncorrected Pearson chi-square.

    Returns:
        ``(v, reason)`` as :func:`bergsma_cramers_v` does: NaN with
        :data:`SINGLE_LEVEL`, :data:`TOO_FEW_ROWS`,
        :data:`CORRECTION_CONSUMED_TABLE` or :data:`NON_FINITE` when the value
        is not identified, else the measurement and the empty string.
    """
    r, k = int(rows), int(cols)
    if r < 2 or k < 2:
        return float("nan"), SINGLE_LEVEL
    n = float(n)
    if n <= 1:
        return float("nan"), TOO_FEW_ROWS
    if chi2 is None or not np.isfinite(chi2):
        return float("nan"), NON_FINITE
    phi2 = float(chi2) / n
    # np.maximum, not the builtin max: max(0.0, nan) is 0.0.
    phi2corr = float(np.maximum(0.0, phi2 - (k - 1) * (r - 1) / (n - 1)))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    if denom <= 0:
        return float("nan"), CORRECTION_CONSUMED_TABLE
    v = float(np.sqrt(phi2corr / denom))
    if not np.isfinite(v):
        return float("nan"), NON_FINITE
    return v, ""


def independence_pvalue(
    table: np.ndarray, min_expected: float = 5.0, n_permutations: int = 1999
) -> Tuple[Optional[float], str]:
    """P-value of the test of independence on a contingency table.

    The reference distribution is the one ``contingency_test`` chooses (P4,
    CB-03, 2026-11-29), so a table gets one p-value wherever it is tested:
    Pearson's chi-square on its chi-square reference when every expected count
    reaches ``min_expected``; Fisher's exact test for a sparse 2x2; and for a
    sparse larger table the permutation p-value of the same Pearson statistic
    with both margins fixed (``monte_carlo_chi2_pvalue``, seeded), because the
    chi-square reference over-rejects there. Bergsma's V is a function of that
    statistic for a given table shape, so this tests the V that is reported.
    Rows and columns without an observation are dropped first.
    ``n_permutations`` is the draw count of that permutation p-value, whose
    floor is ``1 / (n_permutations + 1)``: a caller correcting over a family
    raises it so a real association can reach the corrected level.

    Returns:
        ``(p, test)`` with ``test`` one of ``"chi_square"``,
        ``"fisher_exact"`` or ``"chi_square_monte_carlo"``. ``(None, reason)``
        when fewer than two observed levels remain on a side: no test ran,
        which is a could-not-check, never a p of 1.
    """
    from scipy import stats as _st

    from vfairness.evaluation.vfairness_metrics._statistics import monte_carlo_chi2_pvalue

    obs = np.asarray(table, dtype=float)
    if obs.ndim != 2 or obs.size == 0:
        return None, EMPTY_TABLE
    obs = obs[obs.sum(axis=1) > 0][:, obs.sum(axis=0) > 0]
    if obs.ndim != 2 or min(obs.shape) < 2:
        return None, SINGLE_LEVEL
    expected = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / obs.sum()
    if np.all(expected >= min_expected):
        return float(_st.chi2_contingency(obs)[1]), "chi_square"
    if obs.shape == (2, 2):
        return float(_st.fisher_exact(obs.astype(np.int64))[1]), "fisher_exact"
    _, p = monte_carlo_chi2_pvalue(obs.astype(np.int64), n_permutations=int(n_permutations))
    if not np.isfinite(p):
        return None, NON_FINITE
    return float(p), "chi_square_monte_carlo"


#: Confidence of the lower bound a proxy's severity tier is read from: the
#: one-sided 95 percent bound, so a bound above 0 matches a test at 0.05.
TIER_CONFIDENCE = 0.95


def _solve_noncentrality(sf, observed_tail: float, alpha: float) -> float:
    """The noncentrality ``lam`` at which ``sf(lam)`` (increasing in ``lam``)
    reaches ``alpha``; 0 when the central distribution already leaves at least
    ``alpha`` above the observed statistic (the association is not
    significant, so nothing above 0 is supported)."""
    from scipy.optimize import brentq

    if not observed_tail < alpha:
        return 0.0
    hi = 1.0
    while sf(hi) < alpha:
        hi *= 2.0
        if hi > 1e9:
            return hi
    return float(brentq(lambda lam: sf(lam) - alpha, 0.0, hi, xtol=1e-10, rtol=1e-10))


def cramers_v_lower_bound(
    table: np.ndarray, confidence: float = TIER_CONFIDENCE
) -> Optional[float]:
    """One-sided lower confidence bound of the population Cramer's V.

    Inverts the noncentral chi-square of the Pearson statistic (Smithson 2003):
    ``lam`` is the noncentrality at which the observed chi-square sits at the
    upper ``1 - confidence`` tail, and ``V_low = sqrt(lam / (n * (min(r, k) -
    1)))``. The bound is above 0 exactly when the chi-square test is
    significant at ``1 - confidence``, and it shrinks with the sample, which a
    point estimate does not. None when the table has fewer than two observed
    levels on a side.
    """
    from scipy import stats as _st

    obs = np.asarray(table, dtype=float)
    if obs.ndim != 2 or obs.size == 0:
        return None
    obs = obs[obs.sum(axis=1) > 0][:, obs.sum(axis=0) > 0]
    if obs.ndim != 2 or min(obs.shape) < 2:
        return None
    n = float(obs.sum())
    chi2 = _pearson_chi2(obs)
    df = (obs.shape[0] - 1) * (obs.shape[1] - 1)
    alpha = 1.0 - float(confidence)
    lam = _solve_noncentrality(
        lambda nc: float(_st.ncx2.sf(chi2, df, nc)), float(_st.chi2.sf(chi2, df)), alpha
    )
    return float(min(1.0, np.sqrt(lam / (n * (min(obs.shape) - 1)))))


def eta_squared_lower_bound(
    eta2: float, k: int, n: int, confidence: float = TIER_CONFIDENCE
) -> Optional[float]:
    """One-sided lower confidence bound of the population eta squared.

    Inverts the noncentral F of the one-way ANOVA (Steiger 2004) with
    ``k - 1`` and ``n - k`` degrees of freedom: ``eta2_low = lam / (lam + n)``.
    None when there are no residual degrees of freedom or fewer than two
    levels.
    """
    from scipy import stats as _st

    if k < 2 or n <= k or not np.isfinite(eta2):
        return None
    eta2 = float(min(max(eta2, 0.0), 1.0 - 1e-12))
    d1, d2 = k - 1, n - k
    f = (eta2 / d1) / ((1.0 - eta2) / d2)
    alpha = 1.0 - float(confidence)
    lam = _solve_noncentrality(
        lambda nc: float(_st.ncf.sf(f, d1, d2, nc)), float(_st.f.sf(f, d1, d2)), alpha
    )
    return float(lam / (lam + n))


def correlation_lower_bound(
    r: float, n: int, confidence: float = TIER_CONFIDENCE, spearman: bool = False
) -> Optional[float]:
    """One-sided lower confidence bound of ``|r|`` through Fisher's z.

    The standard error is ``1 / sqrt(n - 3)`` for Pearson and ``sqrt(1.06 /
    (n - 3))`` for Spearman (Fieller, Hartley and Pearson 1957). Clipped at 0.
    None below 4 rows.
    """
    from scipy import stats as _st

    if n < 4 or not np.isfinite(r):
        return None
    z = float(np.arctanh(min(abs(float(r)), 1.0 - 1e-12)))
    se = float(np.sqrt((1.06 if spearman else 1.0) / (n - 3)))
    return float(max(0.0, np.tanh(z - _st.norm.ppf(float(confidence)) * se)))


def _pearson_chi2(obs: np.ndarray) -> float:
    """Pearson chi-square of a table whose margins are all positive."""
    row = obs.sum(axis=1, keepdims=True)
    col = obs.sum(axis=0, keepdims=True)
    exp = row @ col / obs.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.nansum(np.where(exp > 0, (obs - exp) ** 2 / exp, 0.0)))


def is_numeric_side(series: pd.Series, nominal: bool = False) -> bool:
    """Whether a column enters the association as a number.

    The rule ``association_strength`` applies: a numpy numeric dtype is a
    number unless the caller declared the column nominal. Booleans are nominal.
    ``nominal=True`` is how an integer-coded race code, ZIP or occupation code
    is read as the category it is instead of as a quantity.
    """
    if nominal:
        return False
    try:
        if pd.api.types.is_bool_dtype(series.dtype):
            return False
        # A pandas nullable column (Float64, Int64) is a number too. numpy
        # cannot read its dtype, so it was taken as nominal: a healthy Float64
        # feature became a few hundred one-row categories, its association was
        # not defined, and a 0.73 proxy read could-not-measure (G2-R3 re-audit,
        # 2026-12-01).
        return bool(pd.api.types.is_numeric_dtype(series.dtype))
    except (TypeError, AttributeError):
        return False


#: The least mean squared deviation a numeric side may have. Below it the
#: squares that every variance, covariance and correlation adds up reach the
#: subnormal range of floating point (under 2.2e-308), where they lose their
#: digits and then vanish: a feature scaled by 1e-170 read |Pearson r| 1.0 for
#: a 0.73 association, and a model's terms at 1e-155 read "not used" (G2-R3
#: re-audit, 2026-12-01). A deviation of 1e-145 squares to 1e-290, well clear.
MIN_MEAN_SQUARE = 1e-290


def spread_out_of_range(values: np.ndarray) -> Optional[str]:
    """Why the spread of ``values`` cannot be computed in floating point, or None.

    ``"overflows"`` when a value or the sum of squared deviations is not finite
    (values of 1e160 square to infinity), ``"underflows"`` when the values vary but their
    mean squared deviation is below :data:`MIN_MEAN_SQUARE`. A constant column
    is neither (it has no spread to lose); the caller handles it.
    """
    x = np.asarray(values, dtype=float)
    if np.isinf(x).any():
        # A product that left the float range (a value times a coefficient).
        return "overflows"
    x = x[~np.isnan(x)]
    if x.size == 0 or float(x.max()) == float(x.min()):
        return None
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        d = x - x.mean()
        ss = float(np.sum(d * d))
    if not np.isfinite(ss):
        return "overflows"
    if ss / x.size < MIN_MEAN_SQUARE:
        return "underflows"
    return None


def aligned_pair(
    a: pd.Series, b: pd.Series, a_nominal: bool = False, b_nominal: bool = False
) -> Tuple[pd.Series, pd.Series, bool, bool]:
    """The rows both sides observed, and whether each side is numeric.

    A numeric side also loses its non-finite values (inf, -inf): an infinite
    cell has no place on any of the three scales, and kept in it turned the
    whole association into NaN, so ONE inf erased a near-perfect proxy (measured
    2026-09-10 on the proxy screen's own eta).
    """
    # Aligned on the index, as association_strength always has been.
    pair = pd.DataFrame({"_a": a, "_b": b}).dropna()
    av, bv = pair["_a"], pair["_b"]
    an, bn = is_numeric_side(av, a_nominal), is_numeric_side(bv, b_nominal)
    keep = np.ones(len(pair), dtype=bool)
    if an:
        keep &= np.isfinite(av.to_numpy(dtype=float))
    if bn:
        keep &= np.isfinite(bv.to_numpy(dtype=float))
    if not keep.all():
        av, bv = av[keep], bv[keep]
    return av, bv, an, bn


def estimator_for(a_numeric: bool, b_numeric: bool) -> str:
    """The estimator ``association_strength`` uses for this pairing of types."""
    if a_numeric and b_numeric:
        return ABS_PEARSON
    if not a_numeric and not b_numeric:
        return CRAMERS_V
    return CORRELATION_RATIO


def _codes(series: pd.Series) -> Tuple[np.ndarray, int]:
    codes, uniques = pd.factorize(series.astype("object"), sort=True)
    return codes.astype(np.int64), int(len(uniques))


def _cramers_from_codes(x: np.ndarray, kx: int, y: np.ndarray, ky: int) -> float:
    table = np.bincount(x * ky + y, minlength=kx * ky).reshape(kx, ky)
    return bergsma_cramers_v(table)[0]


def _eta_from_codes(values: np.ndarray, codes: np.ndarray, k: int, ss_total: float) -> float:
    counts = np.bincount(codes, minlength=k).astype(float)
    sums = np.bincount(codes, weights=values, minlength=k)
    used = counts > 0
    ss_between = float(np.sum(sums[used] ** 2 / counts[used]) - values.sum() ** 2 / len(values))
    return float(np.sqrt(np.maximum(0.0, ss_between) / ss_total))


def permutation_pvalue(
    a: pd.Series,
    b: pd.Series,
    *,
    a_nominal: bool = False,
    b_nominal: bool = False,
    n_permutations: int = 199,
    random_state: Optional[int] = 0,
) -> Tuple[Optional[float], int]:
    """Permutation p-value for the association ``association_strength`` reports.

    The rows of ``b`` are shuffled against ``a`` up to ``n_permutations`` times
    and the same statistic is recomputed each time, so the null is that of the
    reported number under independence, with both margins held fixed. The
    p-value is ``(1 + #{T_perm >= T_obs}) / (1 + n_permutations)`` (Phipson and
    Smyth 2010), which is never zero and is exact for that null. Ties count
    against the finding. The draws stop early once ten permuted statistics have
    reached the observed one, and the p-value is then ``10 / L`` for ``L``
    draws (Besag and Clifford 1991), which is also valid and only ever happens
    for a p-value far above any usual level.

    Rows where either side is missing are dropped first, as in
    ``association_strength``.

    Returns:
        ``(p, n_permutations)``. ``(None, 0)`` when no test ran: the observed
        statistic is not defined on this data, ``n_permutations`` is below 1, or
        fewer than 10 aligned rows remain. ``None`` is a could-not-check, never
        a p of 1.
    """
    if n_permutations < 1:
        return None, 0
    av, bv, an, bn = aligned_pair(a, b, a_nominal, b_nominal)
    if len(av) < 10:
        return None, 0
    rng = np.random.default_rng(random_state)

    stat = _statistic(av, bv, an, bn)
    if stat is None:
        return None, 0
    obs, draw = stat
    if not np.isfinite(obs):
        return None, 0
    # Sequential stopping (Besag and Clifford 1991): once `_STOP_AFTER`
    # permuted statistics have reached the observed one, the p-value is
    # already far above any usual level and further draws only refine a
    # number nobody acts on. It is then h / L, with L the draws taken. A strong
    # association never stops early and gets the full (1 + g) / (1 + B).
    # A tolerance so that float noise in a tie never counts in the finding's
    # favour.
    exceed = 0
    for i in range(1, n_permutations + 1):
        if draw(rng) >= obs - 1e-12:
            exceed += 1
            if exceed >= _STOP_AFTER:
                return exceed / i, i
    return (1 + exceed) / (1 + n_permutations), int(n_permutations)


#: Exceedances after which the sequential permutation test stops.
_STOP_AFTER = 10


def _statistic(av: pd.Series, bv: pd.Series, an: bool, bn: bool):
    """(observed statistic, one-draw function) for this pairing, or None."""
    for numeric, side in ((an, av), (bn, bv)):
        if numeric and spread_out_of_range(side.to_numpy(dtype=float)) is not None:
            return None
    if an and bn:
        x = av.to_numpy(dtype=float)
        y = bv.to_numpy(dtype=float)
        x = x - x.mean()
        y = y - y.mean()
        scale = float(np.sqrt(np.sum(x * x)) * np.sqrt(np.sum(y * y)))
        if not scale > 0:
            return None
        return (
            abs(float(np.dot(x, y))) / scale,
            lambda rng: abs(float(np.dot(x, rng.permutation(y)))) / scale,
        )
    if not an and not bn:
        xc, kx = _codes(av)
        yc, ky = _codes(bv)
        return (
            _cramers_from_codes(xc, kx, yc, ky),
            lambda rng: _cramers_from_codes(xc, kx, rng.permutation(yc), ky),
        )
    num, cat = (av, bv) if an else (bv, av)
    values = num.to_numpy(dtype=float)
    codes, k = _codes(cat)
    ss_total = float(np.sum((values - values.mean()) ** 2))
    if not ss_total > 0 or k < 2:
        return None
    return (
        _eta_from_codes(values, codes, k, ss_total),
        lambda rng: _eta_from_codes(values, rng.permutation(codes), k, ss_total),
    )
