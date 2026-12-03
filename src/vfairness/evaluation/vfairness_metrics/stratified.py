"""Stratified analysis of a selection gap, with a homogeneity test and a reversal flag (G-20).

A gap in selection rates between two groups can vanish, shrink, grow or change
sign once it is read within strata (department, site, period): the Berkeley
admissions data showed a pooled gap against women that was absent department
by department (Bickel, Hammel and O'Connell 1975). :func:`stratified_disparity`
builds one 2 by 2 table per stratum (group by selected) and returns, always
together:

* the pooled (crude) gap: the rates, their difference and ratio;
* the stratified gap: the Mantel-Haenszel risk difference (a stratified
  Newcombe score interval, Yan and Su 2010) and risk ratio (Greenland and
  Robins' variance), and the Mantel-Haenszel
  odds ratio, each with an interval;
* the Cochran-Mantel-Haenszel test of no association within strata and the
  Breslow-Day test (Tarone's adjustment) that the odds ratio is the same in
  every stratum;
* a reversal flag: ``sign_reversal`` when the pooled and the stratified gaps
  are both shown and point in opposite directions (Simpson's paradox), or
  ``masked_by_pooling`` when a gap shown within strata is not shown in the
  pool;
* the shortfall: how many more of the focal group would have been selected at
  the reference group's rate in each stratum.

The pooled and the stratified readings are never returned one without the
other, because the stratifier can itself carry discrimination (who is sent to
which department, who is graded into which band): conditioning on it can hide
a gap as easily as it can explain one.

:func:`stratified_disparity_screen` runs the same reading over several
candidate stratifiers, as Alipourfard, Fennell and Lerman (2018) search for
paradoxes by disaggregating on each candidate in turn, and corrects the
within-strata test and the homogeneity test across candidates.

statsmodels (``StratifiedTable``, BSD-3-Clause) computes the odds ratio, the
CMH test and the Breslow-Day test; the risk difference and ratio and their
variances are computed here. Without the ``stats`` extra both functions return
``available`` False with the reason.

References:
    - Bickel, P. J., Hammel, E. A., & O'Connell, J. W. (1975). Sex bias in
      graduate admissions: data from Berkeley. Science 187(4175).
    - Mantel, N., & Haenszel, W. (1959). Statistical aspects of the analysis of
      data from retrospective studies of disease. JNCI 22(4).
    - Breslow, N. E., & Day, N. E. (1980). Statistical Methods in Cancer
      Research I. IARC; Tarone, R. E. (1985). On heterogeneity tests based on
      efficient scores. Biometrika 72(1).
    - Greenland, S., & Robins, J. M. (1985). Estimation of a common effect
      parameter from sparse follow-up data. Biometrics 41(1).
    - Yan, X., & Su, X. G. (2010). Stratified Wilson and Newcombe confidence
      intervals for multiple binomial proportions. Statistics in
      Biopharmaceutical Research 2(3).
    - Alipourfard, N., Fennell, P. G., & Lerman, K. (2018). Can you trust the
      trend? Discovering Simpson's paradoxes in social data. WSDM.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._stats_engine import STATS_EXTRA_HINT, finite_or_none, statsmodels_available

Values = Union[Sequence[Any], np.ndarray, pd.Series]

#: Status words.
FOUND = "found"
NOT_SHOWN = "not_shown"
COULD_NOT_CHECK = "could_not_check"

#: Reversal kinds.
SIGN_REVERSAL = "sign_reversal"
MASKED_BY_POOLING = "masked_by_pooling"

#: Correction names, in the words of ``apply_multiple_testing_correction``.
CORRECTIONS: Dict[str, Literal["fdr", "bonferroni", "none"]] = {
    "benjamini_hochberg": "fdr",
    "bonferroni": "bonferroni",
    "none": "none",
}

#: A numeric stratifier with more distinct values than this is cut into bins.
MAX_STRATUM_LEVELS = 10

STRATIFIER_CAVEAT = (
    "The stratifier can itself carry discrimination (who is assigned to which stratum), so "
    "the pooled and the stratified results are both shown and neither replaces the other."
)


def _unavailable(reason: str, **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"available": False, "status": COULD_NOT_CHECK, "reason": reason}
    out.update(extra)
    return out


def _z(confidence: float) -> float:
    from scipy import stats

    return float(stats.norm.ppf(0.5 + confidence / 2))


def _interval(est: float, se: float, z: float) -> Optional[List[float]]:
    if not (math.isfinite(est) and math.isfinite(se)):
        return None
    return [est - z * se, est + z * se]


def _excludes_zero(ci: Optional[List[float]]) -> bool:
    return ci is not None and (ci[0] > 0 or ci[1] < 0)


# A difference of selection rates smaller than this is rounding, not a direction.
DIRECTION_TOLERANCE = 1e-9


def _direction(value: Optional[float]) -> int:
    """The sign of a rate difference read after rounding: -1, 0 or +1.

    THE ONE READER OF DIRECTION (G2-R3 re-audit, 2026-12-01). The
    Mantel-Haenszel difference is p1 - p0 of two separately weighted sums, so a
    gap that is exactly zero in every stratum came out -5.6e-17, and the raw
    sign product read that as a reversal of direction (Simpson's pattern)
    beside a CMH statistic of 0 and an odds ratio of 1.0: 375 of 4,000 designs
    with a pooled gap and none within strata. Every reader of direction
    (``estimates_reverse``, the reading, the corrected reading of
    :func:`correct_across`) goes through here, and a value within
    ``DIRECTION_TOLERANCE`` of 0 has no direction. A missing or non-finite value
    has none either.
    """
    if value is None or not math.isfinite(value) or abs(value) <= DIRECTION_TOLERANCE:
        return 0
    return 1 if value > 0 else -1


def _rounded(value: float) -> float:
    """``value``, or exactly 0.0 when it is rounding (see :func:`_direction`)."""
    return 0.0 if math.isfinite(value) and abs(value) <= DIRECTION_TOLERANCE else value


def _gap_status(pvalue: Optional[float], alpha: float) -> str:
    """Whether a gap is shown: the ONE decision the status and the reading share.

    THE STATUS AND THE READING CANNOT DISAGREE (G2-R2 re-audit, 2026-12-01).
    The status read the CMH test alone while the reversal reading also asked
    the Mantel-Haenszel interval to exclude 0, so on sparse strata, where the
    stratified Newcombe interval is the more cautious of the two, a result with
    status ``found`` (CMH p 0.0495) read "the pooled gap is not shown within
    strata (the strata account for it)": 168 of 7,075 found results over
    12,000 random sparse designs. A gap is shown when its CMH test rejects;
    the interval is reported beside it and the reading says when the two
    differ. The direction cannot differ: the CMH statistic, the
    Mantel-Haenszel difference and the Mantel-Haenszel odds ratio all have the
    sign of sum_k (a_k d_k - b_k c_k) / N_k, once rounding is read as no
    direction (:func:`_direction`). The pooled gap is decided the same way on
    its own table.
    """
    if pvalue is None:
        return COULD_NOT_CHECK
    return FOUND if pvalue < alpha else NOT_SHOWN


def _wilson(p: float, n: float, z: float) -> tuple[float, float]:
    """Wilson score limits for a proportion ``p`` on an (effective) sample size ``n``."""
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(max(p * (1.0 - p), 0.0) / n + z2 / (4.0 * n * n))
    lower = 0.0 if p <= 0.0 else max(0.0, center - half)
    upper = 1.0 if p >= 1.0 else min(1.0, center + half)
    return lower, upper


def _stratified_newcombe(
    a: np.ndarray, n1: np.ndarray, c: np.ndarray, n0: np.ndarray, z: float
) -> tuple[float, List[float]]:
    """The Mantel-Haenszel risk difference and its stratified Newcombe interval.

    THE STRATIFIED INTERVAL DOES NOT COLLAPSE AT A RATE OF 0 OR 1 (G2-R re-audit,
    2026-12-01). Sato's variance is a plug-in of the stratum rates, so with every
    stratum fully separated (focal all selected, reference none) it is 0, the
    difference got no interval, and the reversal reading took the missing
    interval for "not shown within strata (the strata account for it)" beside a
    CMH p of 7e-10 and a +1.000 gap in every stratum. The pooled difference had
    the same defect and moved to Newcombe's interval; this is its stratified form
    (Yan and Su 2010): each group's MH-weighted rate gets a Wilson interval on its
    effective size 1 / sum(w_k^2 / n_k), and the two are combined as Newcombe
    does. The weighted difference is exactly the MH difference, and over one
    stratum the interval is the pooled Newcombe interval. Measured (4,000
    replicates each, Monte Carlo se 0.003): coverage 0.93 to 1.00 across sparse
    and edge designs where Sato covered 0.45 to 0.95 and gave no interval in up
    to 55% of samples; 0.954 against Sato's 0.950 on 50 to 60 rows per cell.
    """
    N = n1 + n0
    w = n1 * n0 / N
    w = w / w.sum()
    p1 = float(np.sum(w * a / n1))
    p0 = float(np.sum(w * c / n0))
    l1, u1 = _wilson(p1, 1.0 / float(np.sum(w**2 / n1)), z)
    l0, u0 = _wilson(p0, 1.0 / float(np.sum(w**2 / n0)), z)
    # When every stratum's difference is zero within rounding, the weighted
    # difference is 0, not the -5.6e-17 the two separate sums leave.
    if all(_direction(x) == 0 for x in a / n1 - c / n0):
        d = 0.0
    else:
        d = _rounded(p1 - p0)
    lower = d - math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2)
    upper = d + math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
    return d, [float(lower), float(upper)]


def stratum_labels(values: pd.Series, *, bins: int = 5) -> tuple[pd.Series, str]:
    """Each row's stratum as text, and how the strata were formed.

    A numeric column with more than ``MAX_STRATUM_LEVELS`` values is cut into
    ``bins`` quantile bins; anything else is taken value by value. Missing
    values stay missing.

    TIED VALUES AND INFINITY (P2 audit, 2026-11-29). ``pd.qcut`` drops the
    edges that tie, so 95 zeros and the values 1 to 11 came back as ONE
    stratum while the basis still said "cut into 5 quantile bins", and the
    screen read that stratifier as measured with no reversal although nothing
    had been stratified. An infinite value made ``qcut`` raise a ValueError
    that aborted the whole screen. When the quantile cut does not give the
    bins asked for, the column is cut at its distinct interior quantiles, so a
    value that holds a whole quantile band becomes its own stratum, infinite
    values fall in the end bins, and the basis states how many bins there are.
    """
    v = values
    if pd.api.types.is_numeric_dtype(v) and v.nunique() > MAX_STRATUM_LEVELS:
        num = pd.to_numeric(v, errors="coerce").astype("float64")
        finite = num[np.isfinite(num)]
        if len(finite) == num.notna().sum():
            cut = pd.qcut(num, bins, duplicates="drop")
            if len(cut.cat.categories) == bins:
                return cut.astype(str).where(v.notna()), f"cut into {bins} quantile bins"
        inner = np.unique(np.quantile(finite, [i / bins for i in range(1, bins)]))
        edges = np.r_[-np.inf, inner, np.inf]
        for right in (True, False):
            cut = pd.cut(num, edges, right=right, include_lowest=True)
            k = int(cut.dropna().nunique())
            if k >= 2:
                break
        n_inf = int(np.isinf(num).sum())
        notes = [f"{bins} asked for; tied values share a bin"] if k < bins else []
        if n_inf:
            notes.append(f"{n_inf} infinite value(s) are in the end bins")
        basis = f"cut into {k} quantile bins ({'; '.join(notes)})"
        return cut.astype(str).where(v.notna()), basis
    return v.astype(str).where(v.notna()), "by value"


def stratified_disparity(
    decision: Values,
    group: Values,
    strata: Values,
    *,
    focal: Any,
    reference: Any,
    favourable: Any = 1,
    alpha: float = 0.05,
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """The focal group's selection gap, pooled and within strata.

    Args:
        decision: The decision per row (selected or not).
        group: The group per row; only ``focal`` and ``reference`` rows are read.
        strata: The stratum per row (a legitimate factor: job, site, period).
            Rows with no stratum are dropped and counted.
        focal: The group whose shortfall is measured.
        reference: The group it is compared with.
        favourable: The decision value that means selected (default 1).
        alpha: Significance level of the tests and of the reversal flag.
        confidence: Level of the intervals.

    Returns:
        A dict with ``available``, ``status`` (``found`` when the CMH test
        shows a gap within strata, ``not_shown`` when not,
        ``could_not_check``), ``n``, ``n_dropped``, ``strata_used``,
        ``strata_dropped`` (strata without both groups, with their rows),
        ``pooled`` (rates, ``difference`` and ``ratio`` with intervals),
        ``stratified`` (``risk_difference``, ``risk_ratio``, ``odds_ratio``
        Mantel-Haenszel with intervals), ``tests`` (``cmh``, ``homogeneity``,
        and ``pooled``, the same CMH test on the collapsed table, which with
        the pooled interval decides whether the pooled gap is shown),
        ``reversal`` (``flag``, ``kind``, ``estimates_reverse``,
        ``within_strata_shown``, ``pooled_shown``, ``reading``; a gap is
        shown when its test rejects, within strata the CMH test the status is
        read from and pooled the same test on the pooled table, and the
        reading says when an interval disagrees with its test;
        ``sign_reversal`` when both gaps are shown and point in opposite
        directions, ``masked_by_pooling`` when the stratified gap is shown and
        the pooled one is not; ``estimates_reverse`` is True whenever the two
        point estimates have opposite signs, shown or not), ``shortfall``
        (``stratified`` and ``pooled``, selections the focal group is short
        of the reference rate, with interval), ``per_stratum`` rows,
        ``reading`` and ``caveat``. Differences are focal minus reference.
    """
    from ._statistics import _newcombe_bounds, validate_alpha, validate_parameter
    from ._validation import matches_value, read_as_numbers, value_key, value_label

    alpha = validate_alpha(alpha, fn="stratified_disparity")
    confidence = validate_parameter(confidence, "confidence", fn="stratified_disparity")
    if not statsmodels_available():
        return _unavailable(STATS_EXTRA_HINT, test="stratified_disparity")
    from statsmodels.stats.contingency_tables import StratifiedTable

    d = pd.Series(decision).reset_index(drop=True)
    g = pd.Series(group).reset_index(drop=True).astype(object)
    s = pd.Series(strata).reset_index(drop=True)
    if not (len(d) == len(g) == len(s)):
        raise ValueError("decision, group and strata must have the same length")
    focal_s, ref_s = str(focal), str(reference)
    if focal_s == ref_s:
        raise ValueError("focal and reference must be two different groups")
    gs = g.map(lambda v: None if pd.isna(v) else str(v))
    in_pair = gs.isin([focal_s, ref_s])
    keep = in_pair & d.notna() & s.notna()
    n_dropped = int((in_pair & ~keep).sum())
    # The decision is matched by value, not by ``==`` (P2 audit, 2026-11-29): a
    # text column "1"/"0" against the default favourable 1 matched no row, so
    # both rates read 0.000 and the reading came back could_not_check with no
    # reason. A decision with more than two values (probability scores, or a
    # third code counted silently as not selected) is refused with the reason.
    values = {value_key(v) for v in d[keep]}
    sel = matches_value(d[keep], favourable).astype(int)
    is_f = (gs[keep] == focal_s).to_numpy()
    st = s[keep].astype(str).to_numpy()
    base: Dict[str, Any] = {
        "test": "stratified_disparity",
        "focal_group": focal_s,
        "reference_group": ref_s,
        "favourable": favourable,
        "n_dropped": n_dropped,
        "alpha": float(alpha),
        "confidence": float(confidence),
        "caveat": STRATIFIER_CAVEAT,
    }
    if is_f.sum() == 0 or (~is_f).sum() == 0:
        return _unavailable("the focal or the reference group has no rows", **base)
    if len(values) > 2:
        shown = ", ".join(value_label(k) for k in sorted(values, key=str)[:4])
        return _unavailable(
            f"the decision holds {len(values)} distinct values (for example {shown}); a "
            "selection rate needs a two-valued decision, so probability scores have to be "
            "thresholded into decisions first",
            **base,
        )
    # A favourable value that occurs in no row is a naming problem, not "no row
    # was selected" (G2 audit, 2026-12-01: a yes/no decision against the
    # default favourable 1 was refused with that reason). A 0/1 decision whose
    # favourable value is 0 or 1 can select nobody, and that is still read.
    numbers = read_as_numbers(d[keep])
    if (
        len(sel)
        and not sel.any()
        and not (np.isin(numbers, (0.0, 1.0)).all() and matches_value([0, 1], favourable).any())
    ):
        shown = ", ".join(value_label(k) for k in sorted(values, key=str)[:4])
        return _unavailable(
            f"the favourable value {favourable!r} does not occur in the decision (it holds "
            f"{shown}); name the value that means selected",
            **base,
        )

    rows: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    tables = []
    for k in sorted(pd.unique(st)):
        m = st == k
        nf, nr = int((m & is_f).sum()), int((m & ~is_f).sum())
        sf_, sr_ = int(sel[m & is_f].sum()), int(sel[m & ~is_f].sum())
        if nf == 0 or nr == 0:
            dropped.append({"stratum": k, "n_focal": nf, "n_reference": nr})
            continue
        tables.append(np.array([[sf_, nf - sf_], [sr_, nr - sr_]], dtype=float))
        rows.append(
            {
                "stratum": k,
                "n_focal": nf,
                "n_reference": nr,
                "selected_focal": sf_,
                "selected_reference": sr_,
                "rate_focal": sf_ / nf,
                "rate_reference": sr_ / nr,
                "difference": sf_ / nf - sr_ / nr,
            }
        )
    base.update(
        {
            "n": int(len(sel)),
            "strata_used": len(rows),
            "strata_dropped": dropped,
            "per_stratum": rows,
        }
    )
    z = _z(confidence)

    # Pooled (crude), always reported.
    #
    # THE POOLED DIFFERENCE IS A NEWCOMBE HYBRID SCORE INTERVAL (G2 audit,
    # 2026-12-01). The Wald variance p (1 - p) / n is 0 at a rate of 0 or 1, so
    # two focal rows both selected against two reference rows neither selected
    # gave the interval [1.0, 1.0] and the pooled shortfall [-2.0, -2.0], a
    # certainty four rows do not give, and that interval then read as a pooled
    # gap "shown" beside a CMH p of 0.083 on the same single table. Newcombe's
    # method 10 combines the two groups' Wilson limits, holds its level at the
    # edge and never collapses ([0.07, 1.0] there); the pooled shortfall is the
    # same interval times the focal rows.
    n1t, n0t = int(is_f.sum()), int((~is_f).sum())
    p1, p0 = float(sel[is_f].mean()), float(sel[~is_f].mean())
    rd = _rounded(p1 - p0)
    _, rd_lo, rd_hi = _newcombe_bounds(int(sel[is_f].sum()), n1t, int(sel[~is_f].sum()), n0t, z)
    pooled: Dict[str, Any] = {
        "n_focal": n1t,
        "n_reference": n0t,
        "rate_focal": p1,
        "rate_reference": p0,
        "difference": {
            "value": rd,
            "ci": [float(rd_lo), float(rd_hi)],
            "method": "Newcombe hybrid score (Wilson limits of each group)",
        },
    }
    if p1 > 0 and p0 > 0:
        lrr = math.log(p1 / p0)
        lrr_se = math.sqrt((1 - p1) / (n1t * p1) + (1 - p0) / (n0t * p0))
        # Zero when both rates are 1: no interval, as for the difference above.
        ci = _interval(lrr, lrr_se, z) if lrr_se > 0 else None
        pooled["ratio"] = {
            "value": p1 / p0,
            "ci": [math.exp(ci[0]), math.exp(ci[1])] if ci else None,
            "method": "log Wald",
        }
        if ci is None:
            pooled["ratio"]["reason"] = "every row of both groups was selected"
    else:
        pooled["ratio"] = {"value": None, "ci": None, "reason": "a group has no selections"}
    pooled_shortfall = n1t * (p0 - p1)
    base["pooled"] = pooled

    if not tables:
        return _unavailable("no stratum holds both groups", **base)

    T = np.stack(tables)  # K x 2 x 2
    a, b, c, dd = T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1]
    n1 = a + b
    n0 = c + dd
    N = n1 + n0
    # Mantel-Haenszel risk difference with a stratified Newcombe interval.
    rd_mh, rd_mh_ci = _stratified_newcombe(a, n1, c, n0, z)
    # Mantel-Haenszel risk ratio with Greenland and Robins' (1985) variance.
    R = a * n0 / N
    S = c * n1 / N
    rr: Dict[str, Any]
    if R.sum() > 0 and S.sum() > 0:
        rr_mh = float(R.sum() / S.sum())
        v = np.sum((n1 * n0 * (a + c) - a * c * N) / N**2) / (R.sum() * S.sum())
        lci = _interval(math.log(rr_mh), math.sqrt(v), z) if v > 0 else None
        rr = {
            "value": rr_mh,
            "ci": [math.exp(lci[0]), math.exp(lci[1])] if lci else None,
            "method": "Mantel-Haenszel, Greenland-Robins variance",
        }
    else:
        rr = {"value": None, "ci": None, "reason": "a group has no selections in any stratum"}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = StratifiedTable(np.transpose(T, (1, 2, 0)))
        cmh = tab.test_null_odds(correction=False)
        try:
            bd = tab.test_equal_odds(adjust=True)
            bd_stat, bd_p = finite_or_none(bd.statistic), finite_or_none(bd.pvalue)
        except (ZeroDivisionError, ValueError, FloatingPointError):
            bd_stat, bd_p = None, None
        or_mh = finite_or_none(tab.oddsratio_pooled)
        try:
            or_ci = [finite_or_none(x) for x in tab.oddsratio_pooled_confint(alpha=1 - confidence)]
        except (ZeroDivisionError, ValueError, FloatingPointError):
            or_ci = [None, None]
    cmh_p = finite_or_none(cmh.pvalue)
    # The pooled table tested the way the strata are (the CMH statistic on the
    # one collapsed table), so a pooled gap is called shown on the same footing
    # as a gap within strata: over a single stratum the two are the same table
    # and can no longer be read as contradicting each other (G2 audit,
    # 2026-12-01).
    pooled_table = np.array(
        [
            [float(sel[is_f].sum()), float(n1t - sel[is_f].sum())],
            [float(sel[~is_f].sum()), float(n0t - sel[~is_f].sum())],
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pooled_cmh = StratifiedTable(pooled_table[:, :, None]).test_null_odds(correction=False)
    usable_bd = int(np.sum((np.minimum(a + c, b + dd) > 0)))
    stratified = {
        "risk_difference": {
            "value": rd_mh,
            "ci": rd_mh_ci,
            "method": "Mantel-Haenszel weights, stratified Newcombe score interval",
        },
        "risk_ratio": rr,
        "odds_ratio": {
            "value": or_mh,
            "ci": or_ci if None not in or_ci else None,
            "method": "Mantel-Haenszel (statsmodels StratifiedTable)",
        },
    }
    tests = {
        "cmh": {
            "name": "Cochran-Mantel-Haenszel, no continuity correction",
            "question": "is selection associated with group within strata",
            "statistic": finite_or_none(cmh.statistic),
            "df": 1,
            "pvalue": cmh_p,
        },
        "homogeneity": {
            "name": "Breslow-Day with Tarone's adjustment",
            "question": "is the odds ratio the same in every stratum",
            "statistic": bd_stat,
            "df": max(usable_bd - 1, 0),
            "pvalue": bd_p,
            "reason": None
            if bd_p is not None
            else "the homogeneity test could not be computed on these tables",
        },
        "pooled": {
            "name": "Cochran-Mantel-Haenszel on the pooled table, no continuity correction",
            "question": "is selection associated with group when the strata are ignored",
            "statistic": finite_or_none(pooled_cmh.statistic),
            "df": 1,
            "pvalue": finite_or_none(pooled_cmh.pvalue),
        },
    }

    # Shortfall: selections the focal group is short of the reference rate,
    # stratum by stratum (positive means fewer than at the reference rate).
    p1k, p0k = a / n1, c / n0
    sf = float(np.sum(n1 * (p0k - p1k)))
    sf_var = float(np.sum(n1**2 * p0k * (1 - p0k) / n0 + n1 * p1k * (1 - p1k)))
    # The stratified shortfall keeps its Wald variance, refused when it is 0
    # (every stratum's rates are 0 or 1), as the Mantel-Haenszel difference's
    # is: a zero plug-in variance is not a measured precision.
    shortfall: Dict[str, Dict[str, Any]] = {
        "stratified": {
            "value": sf,
            "ci": _interval(sf, math.sqrt(sf_var), z) if sf_var > 0 else None,
            "definition": "sum over strata of focal rows times (reference rate minus focal rate)",
        },
        "pooled": {
            "value": pooled_shortfall,
            "ci": [-n1t * float(rd_hi), -n1t * float(rd_lo)],
            "definition": "focal rows times (pooled reference rate minus pooled focal rate)",
        },
    }
    if sf_var <= 0:
        shortfall["stratified"]["reason"] = (
            "every stratum's rates are 0 or 1, so the plug-in variance is zero and no "
            "interval is formed"
        )

    status = _gap_status(cmh_p, alpha)
    reversal = _reversal(pooled, stratified, tests, alpha)
    reason: Optional[str] = None
    if status == COULD_NOT_CHECK:
        n_sel = int(sel.sum())
        reason = "the Cochran-Mantel-Haenszel test could not be computed on these tables" + (
            " (no row of either group was selected)"
            if n_sel == 0
            else " (every row was selected)"
            if n_sel == len(sel)
            else ""
        )
    reading = _reading(pooled, stratified, tests, reversal, focal_s, ref_s, alpha)
    return {
        "available": status != COULD_NOT_CHECK,
        "status": status,
        "reason": reason,
        **base,
        "stratified": stratified,
        "tests": tests,
        "reversal": reversal,
        "shortfall": shortfall,
        "reading": reading,
    }


def _reversal(
    pooled: Dict[str, Any], stratified: Dict[str, Any], tests: Dict[str, Any], alpha: float
) -> Dict[str, Any]:
    """Whether the pooled and the stratified readings contradict each other."""
    crude = pooled["difference"]
    mh = stratified["risk_difference"]
    # Each side is shown by its test, the decision the status is read from
    # (_gap_status): the CMH test within strata, the same test on the pooled
    # table. A reading made before the pooled test was added (no "pooled"
    # entry) is read on its interval alone, as it was.
    pooled_test = tests.get("pooled")
    crude_shown = (
        _excludes_zero(crude["ci"])
        if pooled_test is None
        else _gap_status(pooled_test["pvalue"], alpha) == FOUND
    )
    within_shown = _gap_status(tests["cmh"]["pvalue"], alpha) == FOUND
    # The two point estimates point in opposite directions. Said whether or
    # not the tests show it, because a pooled gap against one group that turns
    # into a gap in that group's favour within strata is the pattern a reader
    # must see named; ``flag`` stays reserved for a reversal both tests show.
    # Read on rounded values (_direction), so rounding noise has no direction.
    estimates_reverse = _direction(crude["value"]) * _direction(mh["value"]) < 0
    kind: Optional[str] = None
    words: str
    if crude_shown and within_shown and estimates_reverse:
        kind = SIGN_REVERSAL
        words = (
            "the pooled gap and the gap within strata point in opposite directions "
            "(Simpson's paradox)"
        )
    elif within_shown and not crude_shown:
        kind = MASKED_BY_POOLING
        words = "a gap within strata is not shown in the pooled data"
    elif crude_shown and not within_shown and estimates_reverse:
        words = (
            "the pooled gap is not shown within strata (the strata account for it), and "
            "the estimate within strata points the other way: the direction reverses "
            "(Simpson's pattern) in the estimates, though the reversed gap is not shown"
        )
    elif crude_shown and not within_shown:
        words = "the pooled gap is not shown within strata (the strata account for it)"
    else:
        words = "the pooled and the stratified readings do not contradict each other"
    # Where a test and its interval differ (sparse strata), say so beside the
    # decision instead of letting the interval reverse it.
    notes = []
    for shown, ci, what in (
        (within_shown, mh["ci"], "within strata the Mantel-Haenszel"),
        (crude_shown if pooled_test is not None else None, crude["ci"], "the pooled"),
    ):
        if shown is None or ci is None or shown == _excludes_zero(ci):
            continue
        notes.append(
            f"{what} interval [{ci[0]:+.3f}, {ci[1]:+.3f}] "
            + (
                "still includes 0 although the test shows the gap, so its size is uncertain"
                if shown
                else "excludes 0 although the test does not show the gap"
            )
        )
    if notes:
        words += "; " + "; ".join(notes)
    return {
        "flag": kind is not None,
        "kind": kind,
        "estimates_reverse": estimates_reverse,
        "within_strata_shown": within_shown,
        "pooled_shown": crude_shown,
        "reading": words,
    }


def _reading(
    pooled: Dict[str, Any],
    stratified: Dict[str, Any],
    tests: Dict[str, Any],
    reversal: Dict[str, Any],
    focal: str,
    ref: str,
    alpha: float,
    correction: Optional[str] = None,
) -> str:
    """The reading in words; with ``correction``, read against the corrected p-values."""
    cr = pooled["difference"]["value"]
    mh = stratified["risk_difference"]["value"]
    p = tests["cmh"]["pvalue"]
    bd = tests["homogeneity"]["pvalue"]
    p_note = f" (CMH p {p:.3g})." if p is not None else "."
    if correction is not None:
        p_adj = tests["cmh"].get("adjusted_pvalue")
        bd = tests["homogeneity"].get("adjusted_pvalue")
        if p is not None and p_adj is not None:
            p_note = f" (CMH p {p:.3g}, {p_adj:.3g} after the {correction} correction)."
    parts = [
        f"Pooled, '{focal}' is selected at {pooled['rate_focal']:.3f} against "
        f"{pooled['rate_reference']:.3f} for '{ref}' (difference {cr:+.3f}); within strata "
        f"the Mantel-Haenszel difference is {mh:+.3f}" + p_note
    ]
    if bd is not None and bd < alpha:
        parts.append(
            f"The gap is not the same in every stratum (Breslow-Day p {bd:.3g}"
            + (" after the correction" if correction is not None else "")
            + "), so one pooled figure does not describe it: read the strata."
        )
    parts.append(reversal["reading"][0].upper() + reversal["reading"][1:] + ".")
    return " ".join(parts)


def correct_across(
    results: List[Dict[str, Any]], *, alpha: float = 0.05, correction: str = "benjamini_hochberg"
) -> List[Dict[str, Any]]:
    """Correct the CMH and Breslow-Day p-values across a family of readings.

    Each reading of :func:`stratified_disparity` in ``results`` that was made
    gains ``adjusted_pvalue`` and ``family_size`` on both tests, and its
    reversal flag is read again against the corrected CMH p-value, so that
    reading many stratifiers or many group pairs does not manufacture a
    paradox. Returns the readings that were made, changed in place.

    The reading's ``status`` and ``reading`` are re-read against the corrected
    p-values too (P2 audit, 2026-11-29). Only the reversal used to be: a
    withdrawn Simpson's paradox kept its top-level sentence "point in opposite
    directions (Simpson's paradox)" and status ``found`` beside ``flag`` False,
    and Pulse forwards that sentence. The uncorrected status is kept under
    ``status_uncorrected`` and ``status_basis`` says what the status is read
    against.
    """
    from ._statistics import apply_multiple_testing_correction, validate_alpha

    alpha = validate_alpha(alpha, fn="correct_across")
    if correction not in CORRECTIONS:
        raise ValueError("correction must be 'benjamini_hochberg', 'bonferroni' or 'none'")
    read = [r for r in results if r.get("available")]
    for key in ("cmh", "homogeneity"):
        pv = np.array(
            [
                np.nan if r["tests"][key]["pvalue"] is None else r["tests"][key]["pvalue"]
                for r in read
            ],
            dtype=float,
        )
        if len(pv):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adj = apply_multiple_testing_correction(
                    pv, method=CORRECTIONS[correction], alpha=alpha
                )
            for r, ap in zip(read, adj.adjusted_p_values):
                r["tests"][key]["adjusted_pvalue"] = finite_or_none(ap)
                r["tests"][key]["family_size"] = len(read)
    for r in read:
        # Only the CMH and homogeneity tests are corrected across the family;
        # the pooled test ignores the stratifier, so it is read as it is.
        adj_tests = {
            k: ({**v, "pvalue": v.get("adjusted_pvalue")} if k in ("cmh", "homogeneity") else v)
            for k, v in r["tests"].items()
        }
        r["reversal"] = _reversal(r["pooled"], r["stratified"], adj_tests, alpha)
        r["reversal"]["basis"] = f"read against the {correction}-corrected CMH p-value"
        p_adj = r["tests"]["cmh"].get("adjusted_pvalue")
        r.setdefault("status_uncorrected", r["status"])
        # The same decision the reversal above was read on (_gap_status).
        r["status"] = _gap_status(p_adj, alpha)
        if r["status"] == COULD_NOT_CHECK:
            r["reason"] = "the corrected CMH p-value could not be computed"
        r["status_basis"] = f"the {correction}-corrected CMH p-value against alpha {alpha:g}"
        r["reading"] = _reading(
            r["pooled"],
            r["stratified"],
            r["tests"],
            r["reversal"],
            str(r.get("focal_group")),
            str(r.get("reference_group")),
            alpha,
            correction=correction,
        )
    return read


def stratified_disparity_screen(
    df: pd.DataFrame,
    decision: str,
    group: str,
    candidates: Sequence[str],
    *,
    focal: Any,
    reference: Any,
    favourable: Any = 1,
    alpha: float = 0.05,
    correction: str = "benjamini_hochberg",
    bins: int = 5,
) -> Dict[str, Any]:
    """Run :func:`stratified_disparity` over each candidate stratifier.

    The CMH and the Breslow-Day p-values are each corrected across the
    candidates, and a candidate's reversal flag is read against the corrected
    CMH p-value, so searching many stratifiers does not manufacture a paradox.

    Returns:
        A dict with ``available`` (some candidate was read), ``status``
        (``found`` when any candidate carries a reversal after correction;
        otherwise ``could_not_check`` when any candidate could not be read,
        and ``not_shown`` only when every candidate was read), ``reason``
        (why it could not check), ``not_checked`` (those candidates), ``family_size``,
        ``correction``, ``candidates`` (one entry per stratifier with its
        full result, ``strata_basis``, ``adjusted_pvalues`` and the corrected
        reversal) and ``reversals`` (the candidates whose flag stands).
    """
    from ._statistics import validate_alpha

    alpha = validate_alpha(alpha, fn="stratified_disparity_screen")
    if not statsmodels_available():
        return _unavailable(STATS_EXTRA_HINT, test="stratified_disparity_screen")
    if correction not in CORRECTIONS:
        raise ValueError("correction must be 'benjamini_hochberg', 'bonferroni' or 'none'")
    missing = [c for c in [decision, group, *candidates] if c not in df.columns]
    if missing:
        raise ValueError(f"stratified_disparity_screen: {missing} are not columns of the frame")
    results: List[Dict[str, Any]] = []
    for cand in candidates:
        labels, basis = stratum_labels(df[cand], bins=bins)
        res = stratified_disparity(
            df[decision],
            df[group],
            labels,
            focal=focal,
            reference=reference,
            favourable=favourable,
            alpha=alpha,
        )
        res["stratifier"] = str(cand)
        res["strata_basis"] = basis
        results.append(res)
    read = correct_across(results, alpha=alpha, correction=correction)
    reversals = [r["stratifier"] for r in read if r["reversal"]["flag"]]
    # THREE STATES OVER THE CANDIDATES (G2 audit, 2026-12-01). A candidate that
    # could not be read was left out and the screen still said not_shown: with
    # 'site' equal to the group (no stratum holds both), whether it hides a
    # reversal was never checked. A reversal found stands; otherwise any
    # candidate not checked makes the screen could_not_check, as
    # subgroup_robustness_audit does for dropped subgroups, and the reason
    # names them (it was missing even when nothing was read).
    not_checked = [r["stratifier"] for r in results if not r.get("available")]
    reason: Optional[str] = None
    if reversals:
        status = FOUND
    elif not results:
        status, reason = COULD_NOT_CHECK, "no candidate stratifier was given"
    elif not_checked:
        status = COULD_NOT_CHECK
        why = "; ".join(
            f"{r['stratifier']}: {r.get('reason')}" for r in results if not r.get("available")
        )
        reason = (
            f"{len(not_checked)} of {len(results)} candidate(s) could not be checked ({why})"
            + (
                f", and none of the {len(read)} read shows a reversal, so one may hide in "
                "those not checked"
                if read
                else ""
            )
        )
    else:
        status = NOT_SHOWN
    return {
        "available": bool(read),
        "status": status,
        "reason": reason,
        "not_checked": not_checked,
        "test": "stratified_disparity_screen",
        "focal_group": str(focal),
        "reference_group": str(reference),
        "family_size": len(read),
        "correction": correction,
        "candidates": results,
        "reversals": reversals,
        "caveat": STRATIFIER_CAVEAT,
    }
