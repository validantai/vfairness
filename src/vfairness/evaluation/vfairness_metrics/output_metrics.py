"""Group comparisons for outputs that are not a yes/no decision (G-31).

The audit's disparity tests read a two-valued decision. A model's output is
often something else: a score, one of several classes, a number, a rank or a
time to an event. This module routes an output to its readings and holds the
new ones:

* :func:`detect_output_type`: which kind of output a column holds, from the
  problem type the caller declared (``classification``, ``regression``,
  ``ranking``, ``survival`` and their variants) or, without one, from its
  values. The value rules are the ones Pulse has used since G-11, so Pulse
  and the audit route the same column the same way.
* :func:`xauc_difference`: threshold-free comparison of a score (Kallus and
  Zhou, NeurIPS 2019). xAUC(a, b) is the probability that a random favourable
  case of group a is scored above a random unfavourable case of group b; the
  difference for group g against the reference r is xAUC(r, g) - xAUC(g, r).
  It is the inter-group pairwise accuracy gap of Narasimhan et al. (AAAI
  2020). Needs the labels.
* :func:`scoring_rate`: the NYC Local Law 144 scoring rate, the share of a
  category scored above the sample median, and its impact ratio against the
  highest category (6 RCNY 5-301). Label-free.
* :func:`distribution_distance`: the Wasserstein-1 distance between a group's
  distribution of a continuous output and the reference group's, with a
  permutation test (the distributional view of Chzhen et al., NeurIPS 2020).
* :func:`multiclass_selection_rates`: one-vs-rest selection rate of every class
  per group against the reference group, Newcombe intervals, and the audit's
  multiple-testing correction over the whole family of classes and groups.
* :func:`survival_disparity`: Kaplan-Meier curves per group with Greenwood
  intervals, the survival difference at a stated horizon, a log-rank test and,
  with a risk score, Harrell's concordance per group truncated at the horizon.
  Censoring is assumed independent of the event given the group, and every
  result names the horizon and the censoring treatment, because survival
  fairness readings depend on both (Keya et al., SDM 2021). Reimplemented on
  numpy and scipy, so no survival package is needed.

Each reading returns a plain dict with ``status`` (``measured`` or
``could_not_check``) and a ``reason`` when it could not measure. Unsupported
problem types are ``not_tested`` with the reason, never routed to a reading
that does not fit them.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ...exceptions import ConfigurationError
from ._validation import matches_value, read_binary, value_key, value_label

Values = Union[Sequence[Any], np.ndarray, pd.Series]

STATUS_MEASURED = "measured"
STATUS_COULD_NOT_CHECK = "could_not_check"
STATUS_NOT_TESTED = "not_tested"

#: Every output type the router can return.
OUTPUT_TYPES = ("binary", "multiclass", "continuous", "rank", "score", "survival")

#: Problem types callers send (the knowledge graph's ``typical_problem_types``,
#: Navigator ``systemProfile.problemType``, the plan's ``task_type`` and the
#: Causal Modeling ``outcomeType``), lower-cased, to the output type they fix.
#: ``None`` means the values decide between the types listed in
#: ``_DETECT_WITHIN``.
PROBLEM_TYPES: Dict[str, Optional[str]] = {
    "classification": None,
    "binary_classification": "binary",
    "binary": "binary",
    "binary_decision": "binary",
    "multiclass": "multiclass",
    "multiclass_classification": "multiclass",
    "multi_class": "multiclass",
    "multi_class_classification": "multiclass",
    "categorical": "multiclass",
    "categorical_decision": "multiclass",
    "regression": "continuous",
    "continuous": "continuous",
    "ranking": "rank",
    "recommendation": "rank",
    "rank": "rank",
    "score": "score",
    "scoring": "score",
    "probability": "score",
    "risk_score": "score",
    "survival": "survival",
    "survival_analysis": "survival",
    "time_to_event": "survival",
}


def _arr(x: Values) -> np.ndarray:
    return np.asarray(x.to_numpy() if isinstance(x, pd.Series) else x)


def _groups(g: np.ndarray) -> List[str]:
    return sorted({str(v) for v in g}, key=str)


def _check_levels(fn: str, confidence_level: Any, alpha: Any = None) -> None:
    """Refuse a NaN or out-of-range level before anything is computed with it."""
    from ._statistics import validate_alpha, validate_confidence_level

    validate_confidence_level(confidence_level)
    if alpha is not None:
        validate_alpha(alpha, fn=fn)


def _reference(
    g: np.ndarray, eligible: List[str], reference: Optional[Any]
) -> Tuple[Optional[str], str]:
    if reference is not None:
        if str(reference) in eligible:
            return str(reference), "declared"
        # A float group column (pandas stores 0.0/1.0 once a value is missing)
        # names its groups "0.0" and "1.0"; a declared reference of 1 is that
        # group, read by number as every declared value is (_validation).
        hits = [k for k in eligible if bool(matches_value([k], reference)[0])]
        return (hits[0] if len(hits) == 1 else None), "declared"
    if not eligible:
        return None, "none eligible"
    sizes = {k: int(np.sum(g == k)) for k in eligible}
    return max(eligible, key=lambda k: (sizes[k], k)), "largest group"


def _no_reference(minimum: str, reference: Optional[Any], ref: Optional[str]) -> str:
    if reference is not None and ref is None:
        return f"the declared reference group '{reference}' does not hold {minimum}"
    return f"fewer than two groups hold {minimum}"


_CORRECTIONS = {
    "benjamini_hochberg": "benjamini_hochberg",
    "fdr_bh": "benjamini_hochberg",
    "fdr": "benjamini_hochberg",
    "bonferroni": "bonferroni",
    "none": "none",
}


def _correction_name(correction: Optional[str]) -> str:
    key = "none" if correction is None else str(correction)
    if key not in _CORRECTIONS:
        raise ValueError(
            f"correction must be one of {', '.join(sorted(_CORRECTIONS))}, not {correction!r}"
        )
    return _CORRECTIONS[key]


def _adjust(pvals: List[Optional[float]], correction: str, alpha: float) -> List[Optional[float]]:
    """Adjusted p-values over the finite entries; None where nothing was tested."""
    idx = [i for i, p in enumerate(pvals) if p is not None and np.isfinite(p)]
    out: List[Optional[float]] = [None] * len(pvals)
    if not idx:
        return out
    raw = np.asarray([pvals[i] for i in idx], dtype=float)
    if correction == "benjamini_hochberg":
        from ._statistics import benjamini_hochberg_correction

        adj = np.asarray(benjamini_hochberg_correction(raw, alpha).adjusted_p_values, dtype=float)
    elif correction == "bonferroni":
        adj = np.minimum(1.0, raw * len(raw))
    else:
        adj = raw
    for j, i in enumerate(idx):
        out[i] = float(adj[j])
    return out


def _higher_is_favourable_problem(value: Any) -> Optional[str]:
    """Why ``value`` is not a truth value for ``higher_is_favourable``, or None.

    ONLY A TRUTH VALUE DECLARES A DIRECTION (G2 audit, 2026-12-01). scoring_rate
    and xauc_difference read the flag by truthiness, so the text "False" (a
    declaration read from a CSV or a form) counted as True and the score was read
    the wrong way round. True, False, their numpy forms and the numbers 0 and 1
    are accepted, the rule ``statistical`` applies to the same declaration.
    """
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return None
    return (
        f"higher_is_favourable must be True or False, got {value!r} "
        f"({type(value).__name__}); a text such as 'False' would read as True"
    )


def _require_direction(value: Any, fn: str) -> bool:
    problem = _higher_is_favourable_problem(value)
    if problem is not None:
        raise ConfigurationError(f"{fn}: {problem}")
    return bool(value)


def _refuse(reason: str, status: str = STATUS_COULD_NOT_CHECK, **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"status": status, "reason": reason}
    out.update(extra)
    return out


def _wilson(k: int, n: int, level: float) -> Optional[List[float]]:
    from scipy.stats import norm

    if n <= 0:
        return None
    z = float(norm.ppf(1 - (1 - level) / 2))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


# ---------------------------------------------------------------------------
# The router
# ---------------------------------------------------------------------------


def _detect_from_values(values: Values, name: Optional[str]) -> Tuple[Optional[str], str]:
    """Pulse's G-11 value rules, with ``multiclass`` named where Pulse coerced.

    Pulse reads ``multiclass`` as ``binary`` (its yes/no coercion), so its
    routing is unchanged; the audit can tell the two apart. Returns
    ``(None, reason)`` when the values cannot tell any type apart.
    """
    raw = pd.Series(_arr(values))
    # NOTHING TO DETECT IS NOT A DECISION (P2 audit, 2026-11-29). An empty,
    # all-NaN or all-None column fell to the non-numeric branch below, counted 0
    # levels and came back "binary", supported, "two (or fewer) distinct
    # non-numeric values"; a constant 5 came back "binary", "two distinct numeric
    # values". The router named a type no value supported. One distinct value
    # cannot tell a two-valued decision from a score, a class or a number.
    present = raw[raw.notna()]
    if len(present) == 0:
        return None, (
            "the column holds no value (it is empty or every value is missing), so "
            "there is nothing to detect the output type from"
        )
    keys = {value_key(v) for v in pd.unique(present)}
    if len(keys) == 1:
        return None, (
            f"the column holds a single distinct value ({value_label(next(iter(keys)))}), "
            "so its values cannot tell a two-valued decision from a score, a class or a "
            "number; declare the problem type"
        )
    s = pd.to_numeric(raw, errors="coerce")
    vals = s.dropna()
    if len(vals) == 0 or s.notna().mean() < 0.5:
        levels = raw.dropna().astype(str).nunique()
        if levels >= 3:
            return "multiclass", f"{levels} distinct non-numeric values"
        return "binary", "two distinct non-numeric values"
    u = pd.unique(vals)
    if len(u) and set(u) <= {0, 1}:
        return "binary", "numeric values within {0, 1}"
    is_int = bool(np.all(np.mod(vals.to_numpy(dtype=float), 1) == 0))
    low = str(name or "").lower()
    if is_int and any(k in low for k in ("rank", "position", "ranking")):
        return "rank", "integer values in a column named like a rank or position"
    if is_int and len(u) > 2:
        lo, hi = int(vals.min()), int(vals.max())
        dense = len(u) == hi - lo + 1
        if dense and lo in (0, 1) and (hi - lo + 1) == len(vals):
            return "rank", "a dense integer permutation, one value per row"
    if vals.nunique() > 10:
        return "continuous", "numeric with more than ten distinct values"
    if vals.nunique() >= 3:
        return "multiclass", f"{int(vals.nunique())} distinct numeric codes"
    return "binary", "two distinct numeric values"


def detect_output_type(
    values: Optional[Values] = None,
    *,
    name: Optional[str] = None,
    problem_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Which kind of output a column holds, and on what basis.

    A declared ``problem_type`` decides when it names one output type
    (``regression`` is continuous, ``ranking`` and ``recommendation`` are
    ranks, ``survival`` and ``time_to_event`` are survival, ``score`` and
    ``probability`` are scores, ``multiclass`` is multiclass). A plain
    ``classification`` lets the values decide between a two-valued decision,
    several classes and a score (a classifier's continuous output). Without a
    problem type the values decide on their own, by the rules Pulse uses:
    values within {0, 1} are binary; integers in a column named like a rank,
    or a dense permutation with one value per row, are ranks; more than ten
    distinct numbers are continuous; three to ten codes, or three or more
    non-numeric values, are multiclass; the rest is binary. A column with no
    value, or with a single distinct value, is not detected as anything:
    ``output_type`` None, ``supported`` False and the reason.

    A problem type with no reading (clustering, generation, anything unknown)
    returns ``output_type`` None, ``supported`` False and the reason: it is
    not tested, never read as another type.

    Args:
        values: The output column (optional when the problem type decides).
        name: The column's name (a rank is recognised by name too).
        problem_type: What the caller declared, case-insensitive; spaces and
            hyphens read as underscores.

    Returns:
        ``{"output_type", "supported", "basis" ("declared" | "detected" |
        "declared and detected"), "problem_type", "detail", "reason"}``.
    """
    declared: Optional[str] = None
    pt = None
    if problem_type is not None and str(problem_type).strip():
        pt = str(problem_type).strip().lower().replace("-", "_").replace(" ", "_")
        if pt not in PROBLEM_TYPES:
            return {
                "output_type": None,
                "supported": False,
                "basis": "declared",
                "problem_type": problem_type,
                "detail": None,
                "reason": (
                    f"no reading for problem type '{problem_type}' in this release; "
                    "nothing was tested for it"
                ),
            }
        declared = PROBLEM_TYPES[pt]
    if declared is not None:
        return {
            "output_type": declared,
            "supported": True,
            "basis": "declared",
            "problem_type": problem_type,
            "detail": f"problem type '{problem_type}'",
            "reason": None,
        }
    if values is None:
        return {
            "output_type": None,
            "supported": False,
            "basis": "detected",
            "problem_type": problem_type,
            "detail": None,
            "reason": "no values to detect the output type from",
        }
    kind, detail = _detect_from_values(values, name)
    if kind is None:
        return {
            "output_type": None,
            "supported": False,
            "basis": "detected",
            "problem_type": problem_type,
            "detail": None,
            "reason": detail,
        }
    if pt == "classification":
        # A classifier's output is a decision, several classes, or a score.
        if kind in ("continuous", "rank"):
            kind, detail = "score", f"classification with a continuous output ({detail})"
        return {
            "output_type": kind,
            "supported": True,
            "basis": "declared and detected",
            "problem_type": problem_type,
            "detail": detail,
            "reason": None,
        }
    return {
        "output_type": kind,
        "supported": True,
        "basis": "detected",
        "problem_type": problem_type,
        "detail": detail,
        "reason": None,
    }


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + 0.5 P(pos == neg), by average ranks (Mann-Whitney)."""
    from scipy.stats import rankdata

    r = rankdata(np.concatenate([pos, neg]))
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _auc_delong(pos: np.ndarray, neg: np.ndarray) -> Tuple[float, float]:
    """AUC (ties half) and its DeLong variance from the structural components."""
    from scipy.stats import rankdata

    m, n = len(pos), len(neg)
    r = rankdata(np.concatenate([pos, neg]))
    v10 = (r[:m] - rankdata(pos)) / n
    v01 = 1.0 - (r[m:] - rankdata(neg)) / m
    if m < 2 or n < 2:
        # A variance needs two cases on each side; NaN makes the caller withhold
        # the interval and the test rather than read a zero variance.
        return float(np.mean(v10)), float("nan")
    var = float(np.var(v10, ddof=1)) / m + float(np.var(v01, ddof=1)) / n
    return float(np.mean(v10)), var


def xauc_difference(
    y_true: Values,
    score: Values,
    group: Values,
    *,
    favourable_label: Any = 1,
    higher_is_favourable: bool = True,
    reference: Optional[Any] = None,
    min_per_class: int = 10,
    confidence_level: float = 0.95,
    alpha: float = 0.05,
    correction: str = "benjamini_hochberg",
) -> Dict[str, Any]:
    """Cross-group AUC (xAUC) of a score against the recorded labels.

    For every group g against the reference r: xAUC(g, r), the chance a
    favourable case of g is scored above an unfavourable case of r, and
    xAUC(r, g) the other way round. Their difference ``xauc_difference`` =
    xAUC(r, g) - xAUC(g, r) is positive when the score ranks g's favourable
    cases lower, relative to the other group's unfavourable ones, than it
    ranks r's: g is disadvantaged at every threshold on average. It needs no
    threshold. Ties count half.

    Args:
        y_true: Recorded labels; ``favourable_label`` marks the favourable ones.
        score: The model's score; higher is favourable unless
            ``higher_is_favourable`` is False (a risk score).
        group: Group per row.
        reference: The comparison group; default the largest eligible one.
        min_per_class: Favourable and unfavourable rows a group needs.
        confidence_level: Level of the interval, from the DeLong variance of
            each AUC (DeLong, DeLong and Clarke-Pearson 1988).
        correction: Over the groups compared: ``benjamini_hochberg``,
            ``bonferroni`` or ``none``.

    Returns:
        ``groups`` {g: {n, n_favourable, n_unfavourable, auc}} (within-group
        AUC) and ``comparisons`` [{group, reference_group,
        xauc_group_over_reference, xauc_reference_over_group, xauc_difference,
        ci, se, pvalue, adjusted_pvalue, state disadvantaged | advantaged |
        no_difference_shown}].
    """
    from scipy.stats import norm

    corr = _correction_name(correction)
    _check_levels("xauc_difference", confidence_level, alpha)
    higher_is_favourable = _require_direction(higher_is_favourable, "xauc_difference")
    if int(min_per_class) < 2:
        raise ValueError("min_per_class must be at least 2 (a variance needs two cases)")
    y = _arr(y_true)
    graw = _arr(group)
    s = pd.to_numeric(pd.Series(_arr(score)), errors="coerce").to_numpy(dtype=float)
    if not (len(y) == len(s) == len(graw)):
        raise ValueError("y_true, score and group must have the same length")
    ok = np.isfinite(s) & pd.notna(pd.Series(y)).to_numpy() & pd.notna(pd.Series(graw)).to_numpy()
    y, s = y[ok], s[ok]
    g = np.array([str(v) for v in graw[ok]], dtype=object)
    if not higher_is_favourable:
        s = -s
    # Read as every declared value is (_validation.matches_value): text labels
    # "1"/"0" against the default favourable_label=1 used to compare objects,
    # find no favourable row and refuse as "only one class".
    fav = matches_value(y, favourable_label)
    if len(fav) and not fav.any():
        return _refuse(
            f"the favourable label {favourable_label!r} does not occur in y_true "
            f"(it holds {sorted({str(v) for v in y})[:5]}); name it with favourable_label",
            n_rows_dropped=int((~ok).sum()),
        )
    if len(fav) == 0 or fav.all() or (~fav).all():
        return _refuse(
            "the labels hold only one class (or no row has a label and a score), so no "
            "score can rank them",
            n_rows_dropped=int((~ok).sum()),
        )
    counts = {k: (int(np.sum((g == k) & fav)), int(np.sum((g == k) & ~fav))) for k in _groups(g)}
    eligible = [k for k, (a, b) in counts.items() if a >= min_per_class and b >= min_per_class]
    ref, basis = _reference(g, eligible, reference)
    below = [
        {"group": k, "n_favourable": a, "n_unfavourable": b}
        for k, (a, b) in counts.items()
        if k not in eligible
    ]
    if ref is None or len(eligible) < 2:
        return _refuse(
            _no_reference(
                f"{min_per_class} favourable and {min_per_class} unfavourable rows",
                reference,
                ref,
            ),
            groups_below_minimum=below,
            n_rows_dropped=int((~ok).sum()),
        )

    def comparison(k: str) -> Dict[str, Any]:
        k_pos, k_neg = s[(g == k) & fav], s[(g == k) & ~fav]
        r_pos, r_neg = s[(g == ref) & fav], s[(g == ref) & ~fav]
        g_over_r, v_gr = _auc_delong(k_pos, r_neg)
        r_over_g, v_rg = _auc_delong(r_pos, k_neg)
        # The two AUCs are read on disjoint rows (the group's favourable and the
        # reference's unfavourable cases, and the other way round), so they are
        # independent and their variances add.
        d = r_over_g - g_over_r
        se = math.sqrt(v_gr + v_rg)  # NaN when a side has fewer than two cases
        return {
            "group": k,
            "reference_group": ref,
            "n_group": int(np.sum(g == k)),
            "n_reference": int(np.sum(g == ref)),
            "xauc_group_over_reference": g_over_r,
            "xauc_reference_over_group": r_over_g,
            "xauc_difference": d,
            "ci": [float(d - z * se), float(d + z * se)] if se > 0 else None,
            "se": se if se > 0 else None,
            "pvalue": float(2 * norm.sf(abs(d) / se)) if se > 0 else None,
        }

    z = float(norm.ppf(1 - (1 - confidence_level) / 2))
    comps: List[Dict[str, Any]] = [comparison(k) for k in eligible if k != ref]
    pvals: List[Optional[float]] = [c["pvalue"] for c in comps]
    adj = _adjust(pvals, corr, alpha)
    for c, adj_p in zip(comps, adj):
        c["adjusted_pvalue"] = adj_p
        if adj_p is None:
            c["state"] = "not_testable"
        elif adj_p < alpha:
            c["state"] = "disadvantaged" if c["xauc_difference"] > 0 else "advantaged"
        else:
            c["state"] = "no_difference_shown"
    within = {}
    for k in eligible:
        m = g == k
        within[k] = {
            "n": int(m.sum()),
            "n_favourable": counts[k][0],
            "n_unfavourable": counts[k][1],
            "auc": _auc(s[m & fav], s[m & ~fav]),
        }
    return {
        "status": STATUS_MEASURED,
        "reason": None,
        "metric": "xauc_difference",
        "definition": (
            "xAUC(a, b) = P(score of a favourable case of a > score of an unfavourable "
            "case of b), ties counted half; xauc_difference = xAUC(reference, group) - "
            "xAUC(group, reference), positive when the group is ranked lower (Kallus and "
            "Zhou 2019)"
        ),
        "higher_is_favourable": bool(higher_is_favourable),
        "reference_group": ref,
        "reference_basis": basis,
        "groups": within,
        "comparisons": comps,
        "groups_below_minimum": below,
        "n_rows_dropped": int((~ok).sum()),
        "test": "two-sided z test on the DeLong standard error",
        "correction": corr,
        "family_size": int(sum(p is not None for p in pvals)),
        "interval_method": (
            "normal interval on the DeLong variance; the two AUCs use disjoint rows, so "
            "their variances add"
        ),
        "confidence_level": float(confidence_level),
        "alpha": float(alpha),
    }


def scoring_rate(
    score: Values,
    group: Values,
    *,
    higher_is_favourable: bool = True,
    n_bootstrap: int = 500,
    confidence_level: float = 0.95,
    random_state: int = 0,
) -> Dict[str, Any]:
    """NYC Local Law 144 scoring rate and impact ratio of a continuous score.

    The scoring rate of a category is the share of its rows scored above the
    sample median (6 RCNY 5-301); the impact ratio divides it by the highest
    category's rate. With ``higher_is_favourable`` False the score is negated
    first, so "above the median" means "more favourable". Categories under 2%
    of the sample are flagged, not dropped: the rule allows leaving them out of
    the impact ratios only with a published justification.

    Each rate carries a Wilson interval (the median held fixed); each impact
    ratio a percentile bootstrap interval that redraws the rows, the median and
    the highest category with them.
    """
    _check_levels("scoring_rate", confidence_level)
    higher_is_favourable = _require_direction(higher_is_favourable, "scoring_rate")
    s = pd.to_numeric(pd.Series(_arr(score)), errors="coerce").to_numpy(dtype=float)
    graw = _arr(group)
    if len(s) != len(graw):
        raise ValueError("score and group must have the same length")
    ok = np.isfinite(s) & pd.notna(pd.Series(graw)).to_numpy()
    g = np.array([str(v) for v in graw[ok]], dtype=object)
    s = s[ok] if higher_is_favourable else -s[ok]
    if len(s) == 0 or len(set(g.tolist())) < 2:
        return _refuse(
            "needs scored rows in at least two categories", n_rows_dropped=int((~ok).sum())
        )
    cats = _groups(g)
    codes = np.array([cats.index(v) for v in g], dtype=int)
    k = len(cats)

    def rates_of(sv: np.ndarray, cv: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        med = float(np.median(sv))
        n = np.bincount(cv, minlength=k).astype(float)
        above = np.bincount(cv, weights=(sv > med).astype(float), minlength=k)
        with np.errstate(divide="ignore", invalid="ignore"):
            return above / n, n, med

    rate, n, med = rates_of(s, codes)
    hi = float(np.nanmax(rate))
    if not hi > 0:
        # NO ROW ABOVE THE MEDIAN IS NO SCORING RATE TO RANK (P2 audit,
        # 2026-11-29). When the sample median is the top score (identical
        # scores, or more than half the rows at a capped maximum) every
        # category's rate is 0 and every impact ratio undefined, yet the result
        # was "measured", highest_group was picked by alphabetical tie-break and
        # lowest_impact_ratio_group was named with a None ratio. With 80% of A
        # and 30% of B at the cap, B was published as the highest group.
        n_at_top = int(np.sum(s >= med))
        return _refuse(
            f"no row is scored above the sample median ({(med if higher_is_favourable else -med):g}): "
            f"{n_at_top} of {len(s)} rows sit at or above it, so every scoring rate is 0 "
            "and no impact ratio exists",
            sample_median=med if higher_is_favourable else -med,
            n_rows=int(len(s)),
            n_rows_dropped=int((~ok).sum()),
        )
    top = max(range(k), key=lambda i: (rate[i], cats[i]))
    rng = np.random.default_rng(random_state)
    pools = [np.flatnonzero(codes == i) for i in range(k)]
    boot_ratio = np.full((int(n_bootstrap), k), np.nan)
    for b in range(int(n_bootstrap)):
        idx = np.concatenate([p[rng.integers(0, len(p), len(p))] for p in pools])
        rb, _nb, _mb = rates_of(s[idx], codes[idx])
        mx = float(np.nanmax(rb))
        if mx > 0:
            boot_ratio[b] = rb / mx
    lo_q = (1 - confidence_level) / 2
    out_rates: Dict[str, Any] = {}
    for i, cat in enumerate(cats):
        col = boot_ratio[:, i]
        col = col[np.isfinite(col)]
        out_rates[cat] = {
            "n": int(n[i]),
            "share_of_sample": float(n[i] / len(s)),
            "n_above_median": int(round(rate[i] * n[i])),
            "scoring_rate": float(rate[i]),
            "scoring_rate_ci": _wilson(int(round(rate[i] * n[i])), int(n[i]), confidence_level),
            "impact_ratio": float(rate[i] / hi) if hi > 0 else None,
            "impact_ratio_ci": (
                [float(np.quantile(col, lo_q)), float(np.quantile(col, 1 - lo_q))]
                if col.size >= 10 and hi > 0
                else None
            ),
            "below_2_percent": bool(n[i] / len(s) < 0.02),
        }
    lowest = min(cats, key=lambda c: (out_rates[c]["impact_ratio"] or 0.0, c))
    return {
        "status": STATUS_MEASURED,
        "reason": None,
        "metric": "scoring_rate",
        "definition": (
            "share of a category scored above the sample median; impact ratio = its "
            "scoring rate over the highest category's (6 RCNY 5-301)"
        ),
        "sample_median": med if higher_is_favourable else -med,
        "higher_is_favourable": bool(higher_is_favourable),
        "highest_group": cats[top],
        "lowest_impact_ratio_group": lowest,
        "lowest_impact_ratio": out_rates[lowest]["impact_ratio"],
        "groups": out_rates,
        "n_rows": int(len(s)),
        "n_rows_dropped": int((~ok).sum()),
        "interval_method": (
            "Wilson for each scoring rate (median fixed); percentile bootstrap, stratified "
            "by category, for each impact ratio"
        ),
        "n_bootstrap": int(n_bootstrap),
        "confidence_level": float(confidence_level),
        "note": (
            "Local Law 144 sets no threshold for the impact ratio; the four-fifths "
            "figure is a separate US rule of thumb for selection rates."
        ),
    }


# ---------------------------------------------------------------------------
# Continuous outputs
# ---------------------------------------------------------------------------


def _w1_sorted(a: np.ndarray, b: np.ndarray) -> float:
    """Wasserstein-1 between two samples (area between their ECDFs)."""
    from scipy.stats import wasserstein_distance

    return float(wasserstein_distance(a, b))


def distribution_distance(
    values: Values,
    group: Values,
    *,
    reference: Optional[Any] = None,
    min_group_size: int = 30,
    n_permutations: int = 500,
    n_bootstrap: int = 500,
    confidence_level: float = 0.95,
    alpha: float = 0.05,
    correction: str = "benjamini_hochberg",
    random_state: int = 0,
) -> Dict[str, Any]:
    """Wasserstein-1 distance between each group's output distribution and the reference's.

    W1 is the area between the two empirical distribution functions, in the
    output's own units (also given over the pooled standard deviation). It
    sees a gap the means hide: two groups with the same mean and a different
    spread are apart in W1. The permutation test shuffles group labels between
    the two groups (exact under exchangeability); the bootstrap interval
    resamples each group. The correction runs over the groups compared. When
    ``n_permutations`` is too few for a lone difference to fall below ``alpha``
    once corrected, a comparison that shows no difference reads
    ``could_not_check`` with its reason; a difference that was shown stays shown.
    """
    corr = _correction_name(correction)
    _check_levels("distribution_distance", confidence_level, alpha)
    # A COUNT OF DRAWS, AT LEAST ONE (G2 audit, 2026-12-01): n_permutations=0
    # published p 1.0 "no_difference_shown" from a test that never ran, and -5 gave
    # p = 1/(-4) = -0.25, read "distributions_differ", a finding from nothing.
    if (
        isinstance(n_permutations, (bool, np.bool_))
        or not isinstance(n_permutations, (int, np.integer))
        or int(n_permutations) < 1
    ):
        raise ConfigurationError(
            f"distribution_distance: n_permutations must be a whole number of at least 1, "
            f"got {n_permutations!r}"
        )
    v = pd.to_numeric(pd.Series(_arr(values)), errors="coerce").to_numpy(dtype=float)
    graw = _arr(group)
    if len(v) != len(graw):
        raise ValueError("values and group must have the same length")
    ok = np.isfinite(v) & pd.notna(pd.Series(graw)).to_numpy()
    v = v[ok]
    g = np.array([str(x) for x in graw[ok]], dtype=object)
    sizes = {k: int(np.sum(g == k)) for k in _groups(g)}
    eligible = [k for k, n in sizes.items() if n >= min_group_size]
    ref, basis = _reference(g, eligible, reference)
    below = [{"group": k, "n": n} for k, n in sizes.items() if k not in eligible]
    if ref is None or len(eligible) < 2:
        return _refuse(
            _no_reference(f"{min_group_size} rows", reference, ref),
            groups_below_minimum=below,
            n_rows_dropped=int((~ok).sum()),
        )
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
    rng = np.random.default_rng(random_state)
    rv = v[g == ref]
    comps = []
    pvals: List[Optional[float]] = []
    lo_q = (1 - confidence_level) / 2
    for k in eligible:
        if k == ref:
            continue
        kv = v[g == k]
        w = _w1_sorted(kv, rv)
        both = np.concatenate([kv, rv])
        n_k = len(kv)
        exceed = 0
        for _ in range(int(n_permutations)):
            perm = rng.permutation(both)
            exceed += int(_w1_sorted(perm[:n_k], perm[n_k:]) >= w - 1e-12)
        p = (1 + exceed) / (1 + int(n_permutations))
        boots = [
            _w1_sorted(kv[rng.integers(0, n_k, n_k)], rv[rng.integers(0, len(rv), len(rv))])
            for _ in range(int(n_bootstrap))
        ]
        pvals.append(p)
        comps.append(
            {
                "group": k,
                "reference_group": ref,
                "n_group": int(n_k),
                "n_reference": int(len(rv)),
                "mean_difference": float(kv.mean() - rv.mean()),
                "wasserstein_1": w,
                "wasserstein_1_over_sd": float(w / sd) if sd > 0 else None,
                "ci": (
                    [float(np.quantile(boots, lo_q)), float(np.quantile(boots, 1 - lo_q))]
                    if len(boots) >= 10
                    else None
                ),
                "pvalue": float(p),
            }
        )
    adj = _adjust(pvals, corr, alpha)
    # THE SMALLEST ADJUSTED P A LONE DIFFERENCE CAN REACH (G2 audit, 2026-12-01),
    # the floor fliptest_quantile and situation_testing already check. With n draws
    # no p-value is below 1 / (n + 1), and a single difference among m comparisons
    # is adjusted to m times that by Bonferroni and by Benjamini-Hochberg alike.
    # Bonferroni over five groups at 99 draws makes it 0.05, so a W1 beyond every
    # permutation was adjusted to 0.05 and read no_difference_shown. "Not shown" is
    # a result only where a difference could have been shown; a difference that
    # WAS shown stays shown.
    p_floor = 1.0 / (int(n_permutations) + 1.0)
    m_tested = sum(1 for p in pvals if p is not None)
    min_adjusted = min(1.0, p_floor * (m_tested if corr != "none" else 1))
    underpowered = not min_adjusted < alpha
    for c, a in zip(comps, adj):
        c["adjusted_pvalue"] = a
        if a is not None and a < alpha:
            c["state"] = "distributions_differ"
        elif underpowered:
            c["state"] = "could_not_check"
            c["reason"] = (
                f"with {int(n_permutations)} permutation(s) the smallest p-value the test "
                f"can give is {p_floor:.3g}, and a lone difference among {m_tested} "
                f"comparison(s) ({corr}) is adjusted to at least {min_adjusted:.3g}, not "
                f"below alpha {alpha:g}: no difference could have been shown on its own, "
                "so this is not a finding either way. Run more permutations"
            )
        else:
            c["state"] = "no_difference_shown"
    return {
        "status": STATUS_MEASURED,
        "reason": None,
        "metric": "wasserstein_1",
        "definition": (
            "area between the group's and the reference's empirical distribution functions, "
            "in the output's units"
        ),
        "note": (
            "The bootstrap interval of a distance is biased upward near zero; read the "
            "permutation p-value for whether the distributions differ at all."
        ),
        "reference_group": ref,
        "reference_basis": basis,
        "pooled_sd": sd,
        "comparisons": comps,
        "groups_below_minimum": below,
        "n_rows_dropped": int((~ok).sum()),
        "test": "permutation of group labels between the two groups",
        "correction": corr,
        "family_size": int(len(pvals)),
        "n_permutations": int(n_permutations),
        "min_attainable_p_adjusted": min_adjusted,
        "interval_method": "percentile bootstrap within each group",
        "n_bootstrap": int(n_bootstrap),
        "confidence_level": float(confidence_level),
        "alpha": float(alpha),
    }


# ---------------------------------------------------------------------------
# Multiclass outputs
# ---------------------------------------------------------------------------


def multiclass_selection_rates(
    predicted: Values,
    group: Values,
    *,
    classes: Optional[Sequence[Any]] = None,
    reference: Optional[Any] = None,
    min_group_size: int = 30,
    confidence_level: float = 0.95,
    alpha: float = 0.05,
    correction: str = "benjamini_hochberg",
) -> Dict[str, Any]:
    """One-vs-rest selection rate of every class, every group against the reference.

    Each class c is read as "assigned c or not"; each group's rate is compared
    with the reference group's by a Newcombe hybrid score interval and its
    p-value, and the whole family (classes times groups) is corrected together
    (the audit's correction, G-03). An omnibus chi-squared test of group
    against class is given beside it. Which class is favourable is not
    assumed: a difference is "higher" or "lower", not "disadvantaged".
    """
    from scipy.stats import chi2_contingency

    from ._statistics import _newcombe_hybrid_score_difference

    corr = _correction_name(correction)
    _check_levels("multiclass_selection_rates", confidence_level, alpha)
    raw = _arr(predicted)
    graw = _arr(group)
    if len(raw) != len(graw):
        raise ValueError("predicted and group must have the same length")
    ok = pd.notna(pd.Series(raw)).to_numpy() & pd.notna(pd.Series(graw)).to_numpy()
    g = np.array([str(x) for x in graw[ok]], dtype=object)
    # CLASSES ARE MATCHED BY VALUE, NOT BY SPELLING (P2 audit, 2026-11-29). They
    # were matched as strings, so a float class column (pandas stores 0.0/1.0/2.0
    # once a value is missing) against classes=[0, 1, 2] matched nothing: status
    # measured, every rate 0.0 and every comparison no_difference_shown, beside a
    # real 0.31 gap. Each row is now keyed by the number it spells (1, 1.0, True
    # and "1" are one class) or by its text (_validation.value_key).
    keys = np.array([value_key(x) for x in raw[ok]], dtype=object)
    if classes is not None:
        cls = [str(c) for c in classes]
        cls_keys = [value_key(c) for c in classes]
    else:
        cls_keys = sorted({k for k in keys.tolist()}, key=str)
        cls = [value_label(k) for k in cls_keys]
    if len(cls) < 2:
        return _refuse("needs at least two classes", n_rows_dropped=int((~ok).sum()))
    p = np.full(len(keys), None, dtype=object)
    for c, k in zip(cls, cls_keys):
        p[np.array([x == k for x in keys.tolist()], dtype=bool)] = c
    matched = np.array([x is not None for x in p.tolist()], dtype=bool)
    if classes is not None and len(p) and not matched.any():
        return _refuse(
            f"no prediction is one of the declared classes {list(classes)!r} (the "
            f"predictions hold {sorted({value_label(k) for k in keys.tolist()}, key=str)[:6]})",
            n_rows_dropped=int((~ok).sum()),
        )
    sizes = {k: int(np.sum(g == k)) for k in _groups(g)}
    eligible = [k for k, n in sizes.items() if n >= min_group_size]
    ref, basis = _reference(g, eligible, reference)
    below = [{"group": k, "n": n} for k, n in sizes.items() if k not in eligible]
    if ref is None or len(eligible) < 2:
        return _refuse(
            _no_reference(f"{min_group_size} rows", reference, ref),
            groups_below_minimum=below,
            n_rows_dropped=int((~ok).sum()),
        )
    table = np.array([[int(np.sum((g == k) & (p == c))) for c in cls] for k in eligible])
    keep_cols = table.sum(axis=0) > 0
    omnibus: Dict[str, Any]
    if keep_cols.sum() >= 2:
        chi2, pv, dof, _exp = chi2_contingency(table[:, keep_cols])
        omnibus = {
            "test": "chi-squared, group by class",
            "statistic": float(chi2),
            "df": int(dof),
            "pvalue": float(pv),
        }
    else:
        omnibus = {
            "test": "chi-squared, group by class",
            "statistic": None,
            "df": None,
            "pvalue": None,
            "reason": "fewer than two classes occur",
        }
    rows: List[Dict[str, Any]] = []
    pvals: List[Optional[float]] = []
    n_ref = sizes[ref]
    for c in cls:
        e_ref = int(np.sum((g == ref) & (p == c)))
        for k in eligible:
            if k == ref:
                continue
            e_k = int(np.sum((g == k) & (p == c)))
            d, lo, hi, pv_ = _newcombe_hybrid_score_difference(
                e_k, sizes[k], e_ref, n_ref, confidence_level
            )
            pvals.append(float(pv_))
            rows.append(
                {
                    "class": c,
                    "group": k,
                    "reference_group": ref,
                    "n_group": sizes[k],
                    "n_reference": n_ref,
                    "rate_group": e_k / sizes[k],
                    "rate_reference": e_ref / n_ref,
                    "difference": float(d),
                    "ci": [float(lo), float(hi)],
                    "pvalue": float(pv_),
                }
            )
    adj = _adjust(pvals, corr, alpha)
    for r, a in zip(rows, adj):
        r["adjusted_pvalue"] = a
        if a is None:
            r["state"] = "not_testable"
        elif a < alpha:
            r["state"] = "higher" if r["difference"] > 0 else "lower"
        else:
            r["state"] = "no_difference_shown"
    rates = {k: {c: float(np.mean(p[g == k] == c)) for c in cls} for k in eligible}
    return {
        "status": STATUS_MEASURED,
        "reason": None,
        "metric": "one_vs_rest_selection_rate",
        "classes": cls,
        "reference_group": ref,
        "reference_basis": basis,
        "rates": rates,
        "comparisons": rows,
        "omnibus": omnibus,
        "groups_below_minimum": below,
        "n_rows_dropped": int((~ok).sum()),
        "correction": corr,
        "family_size": int(len(pvals)),
        "interval_method": "newcombe_hybrid_score",
        "confidence_level": float(confidence_level),
        "alpha": float(alpha),
    }


# ---------------------------------------------------------------------------
# Survival outputs
# ---------------------------------------------------------------------------


def _kaplan_meier(t: np.ndarray, e: np.ndarray) -> Dict[str, np.ndarray]:
    """Event times, survival and Greenwood variance of one group."""
    times, d = np.unique(t[e == 1], return_counts=True)
    st = np.sort(t)
    n = (len(t) - np.searchsorted(st, times, side="left")).astype(float)
    d = d.astype(float)
    surv = np.cumprod(1.0 - d / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(n > d, d / (n * (n - d)), np.inf)
    gw = np.cumsum(term)
    with np.errstate(invalid="ignore"):
        var = np.where(surv > 0, surv * surv * gw, np.nan)
    return {"times": times, "survival": surv, "variance": var, "at_risk": n, "events": d}


def _at(km: Dict[str, np.ndarray], h: float) -> Tuple[float, float]:
    idx = int(np.searchsorted(km["times"], h, side="right")) - 1
    if idx < 0:
        return 1.0, 0.0
    return float(km["survival"][idx]), float(km["variance"][idx])


def _loglog_ci(s: float, var: float, z: float) -> Optional[List[float]]:
    if not (0 < s < 1) or not np.isfinite(var) or var <= 0:
        return None
    se = math.sqrt(var) / (s * abs(math.log(s)))
    return [float(s ** math.exp(z * se)), float(s ** math.exp(-z * se))]


def _logrank(t: np.ndarray, e: np.ndarray, g: np.ndarray, groups: List[str]) -> Dict[str, Any]:
    """The k-group log-rank test over all follow-up time."""
    from scipy.stats import chi2

    k = len(groups)
    times = np.unique(t[e == 1])
    at = np.zeros((len(times), k))
    d = np.zeros((len(times), k))
    for j, grp in enumerate(groups):
        m = g == grp
        st = np.sort(t[m])
        at[:, j] = len(st) - np.searchsorted(st, times, side="left")
        tt, cnt = np.unique(t[m & (e == 1)], return_counts=True)
        pos = np.searchsorted(times, tt)
        d[pos, j] = cnt
    n = at.sum(axis=1)
    dt = d.sum(axis=1)
    use = n > 1
    at, d, n, dt = at[use], d[use], n[use], dt[use]
    observed = d.sum(axis=0)
    expected = (dt[:, None] * at / n[:, None]).sum(axis=0)
    f = dt * (n - dt) / (n - 1)
    share = at / n[:, None]
    V = np.einsum("t,ti,ij->ij", f, share, np.eye(k)) - np.einsum("t,ti,tj->ij", f, share, share)
    diff = (observed - expected)[:-1]
    Vr = V[:-1, :-1]
    base = {
        "test": "log-rank",
        "df": int(k - 1),
        "observed": {grp: float(o) for grp, o in zip(groups, observed)},
        "expected": {grp: float(x) for grp, x in zip(groups, expected)},
    }
    if Vr.size == 0 or int(np.linalg.matrix_rank(Vr)) < k - 1:
        return {**base, "statistic": None, "pvalue": None, "reason": "singular variance"}
    stat = float(diff @ np.linalg.solve(Vr, diff))
    return {**base, "statistic": stat, "pvalue": float(chi2.sf(stat, k - 1))}


def _harrell(
    t: np.ndarray, e: np.ndarray, risk: np.ndarray, horizon: float
) -> Tuple[Optional[float], int]:
    """Harrell's C truncated at the horizon.

    Comparable pairs (i, j): an event for i at t_i <= horizon and t_j > t_i;
    concordant when risk_i > risk_j, ties in risk count half.
    """
    ev = np.flatnonzero((e == 1) & (t <= horizon))
    num = 0.0
    den = 0
    for start in range(0, len(ev), 512):
        i = ev[start : start + 512]
        later = t[None, :] > t[i, None]
        ri = risk[i, None]
        num += float(
            np.sum(later & (risk[None, :] < ri)) + 0.5 * np.sum(later & (risk[None, :] == ri))
        )
        den += int(later.sum())
    return (num / den if den else None), den


def survival_disparity(
    time: Values,
    event: Values,
    group: Values,
    *,
    horizon: float,
    risk: Optional[Values] = None,
    reference: Optional[Any] = None,
    min_group_size: int = 30,
    min_events: int = 10,
    n_bootstrap: int = 200,
    max_rows_per_group: int = 2000,
    confidence_level: float = 0.95,
    alpha: float = 0.05,
    correction: str = "benjamini_hochberg",
    random_state: int = 0,
) -> Dict[str, Any]:
    """Survival by group at a stated horizon, with an optional concordance gap.

    Args:
        time: Follow-up time per row (to the event or to censoring).
        event: 1 when the event was observed, 0 when the row was censored. Any
            other coding (1/2, text) is refused rather than partly read.
        group: Group per row.
        horizon: The time at which survival is compared and up to which
            concordance is read. Required: survival fairness readings depend
            on the horizon, and an unstated one hides that.
        risk: Optional model risk score (higher means an earlier event).
        reference: Comparison group; default the largest eligible one.
        min_group_size, min_events: A group needs this many rows and events.
        n_bootstrap: Draws behind the concordance gap's interval.
        max_rows_per_group: Concordance reads a seeded sample above this.
        correction: Over the groups compared at the horizon.

    Returns:
        ``groups`` {g: {n, events, censored, followed_up_to, survival_at_horizon
        {value, ci}, curve{times, survival}}}, ``comparisons`` [{group,
        reference_group, survival_difference{value, ci, pvalue,
        adjusted_pvalue}, state higher | lower | no_difference_shown |
        not_testable | could_not_check}], ``logrank``, ``concordance`` (per group and
        the gap against the reference with a bootstrap interval, or not_run),
        ``horizon`` and ``censoring``. Whether surviving longer is favourable
        depends on the event, so differences are "higher" or "lower".
    """
    from scipy.stats import norm

    corr = _correction_name(correction)
    _check_levels("survival_disparity", confidence_level, alpha)
    if horizon is None or not np.isfinite(float(horizon)) or float(horizon) <= 0:
        raise ValueError("horizon must be a positive time")
    t = pd.to_numeric(pd.Series(_arr(time)), errors="coerce").to_numpy(dtype=float)
    ev = pd.to_numeric(pd.Series(_arr(event)), errors="coerce").to_numpy(dtype=float)
    graw = _arr(group)
    if not (len(t) == len(ev) == len(graw)):
        raise ValueError("time, event and group must have the same length")
    h = float(horizon)
    rk = None
    if risk is not None:
        rk = pd.to_numeric(pd.Series(_arr(risk)), errors="coerce").to_numpy(dtype=float)
        if len(rk) != len(t):
            raise ValueError("risk must have the same length as time")
    # THE EVENT IS READ AS 0/1 OR REFUSED (G2 audit, 2026-12-01). Rows whose event
    # was not exactly 0 or 1 were dropped and the rest read as coded, so R's Surv
    # convention (1 censored, 2 event) became "every kept row is an event" and
    # survival at the horizon was published as measured at 0.595 / 0.527 against
    # 0.773 / 0.794 for the same data coded 0/1. A missing event is still dropped
    # and counted.
    _ev01, ev_problem = read_binary(_arr(event), "event")
    if ev_problem is not None:
        return _refuse(
            f"{ev_problem}; code it 1 for an observed event and 0 for a censored row",
            horizon=h,
        )
    ok = np.isfinite(t) & np.isin(ev, (0.0, 1.0)) & pd.notna(pd.Series(graw)).to_numpy()
    if rk is not None:
        ok &= np.isfinite(rk)
    if np.any(t[ok] < 0):
        return _refuse("negative follow-up times", horizon=h)
    t, ev = t[ok], ev[ok].astype(int)
    g = np.array([str(x) for x in graw[ok]], dtype=object)
    rk = rk[ok] if rk is not None else None
    stats = {k: (int(np.sum(g == k)), int(np.sum((g == k) & (ev == 1)))) for k in _groups(g)}
    eligible = [k for k, (n, d) in stats.items() if n >= min_group_size and d >= min_events]
    ref, basis = _reference(g, eligible, reference)
    below = [{"group": k, "n": n, "events": d} for k, (n, d) in stats.items() if k not in eligible]
    if ref is None or len(eligible) < 2:
        return _refuse(
            _no_reference(f"{min_group_size} rows and {min_events} events", reference, ref),
            groups_below_minimum=below,
            horizon=h,
            n_rows_dropped=int((~ok).sum()),
        )
    z = float(norm.ppf(1 - (1 - confidence_level) / 2))
    groups_out: Dict[str, Any] = {}
    at_h: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    for k in eligible:
        m = g == k
        km = _kaplan_meier(t[m], ev[m])
        followed = float(t[m].max())
        s_h: Optional[float]
        v_h: Optional[float]
        if followed < h and len(km["survival"]) and km["survival"][-1] == 0.0:
            # THE LAST ROW DIED, SO SURVIVAL IS 0 FROM THEN ON (P2 audit,
            # 2026-11-29). A Kaplan-Meier curve that reaches 0 has nobody left at
            # risk, so its value at any later horizon is 0, measured. It was
            # refused as "followed up only to 6, before the horizon", as if the
            # group had been lost to follow-up. Its Greenwood variance is not
            # defined there (S = 0), so the comparison below reports the
            # difference and does not test it.
            s_h, v_h = 0.0, float(km["variance"][-1])
            reason = None
        elif followed < h:
            s_h, v_h = None, None
            reason = f"followed up only to {followed:g}, before the horizon"
        else:
            s_h, v_h = _at(km, h)
            reason = None
        at_h[k] = (s_h, v_h)
        groups_out[k] = {
            "n": int(m.sum()),
            "events": int(ev[m].sum()),
            "censored": int(m.sum() - ev[m].sum()),
            "followed_up_to": followed,
            "survival_at_horizon": {
                "value": s_h,
                "ci": _loglog_ci(s_h, v_h, z) if s_h is not None and v_h is not None else None,
                "ci_method": "Greenwood variance, log-log transform",
                "reason": reason,
            },
            "curve": {
                "times": [float(x) for x in km["times"]],
                "survival": [float(x) for x in km["survival"]],
            },
        }
    comps: List[Dict[str, Any]] = []
    pvals: List[Optional[float]] = []
    s_r, v_r = at_h[ref]
    for k in eligible:
        if k == ref:
            continue
        s_k, v_k = at_h[k]
        if s_k is None or s_r is None or v_k is None or v_r is None:
            comps.append(
                {
                    "group": k,
                    "reference_group": ref,
                    "survival_difference": None,
                    "reason": "survival at the horizon is not estimable for both groups",
                }
            )
            pvals.append(None)
            continue
        d = s_k - s_r
        se = math.sqrt(v_k + v_r) if np.isfinite(v_k + v_r) else float("nan")
        p = float(2 * norm.sf(abs(d) / se)) if np.isfinite(se) and se > 0 else None
        pvals.append(p)
        comps.append(
            {
                "group": k,
                "reference_group": ref,
                "survival_difference": {
                    "value": float(d),
                    "ci": (
                        [float(d - z * se), float(d + z * se)]
                        if np.isfinite(se) and se > 0
                        else None
                    ),
                    "pvalue": p,
                    "definition": "group's survival at the horizon minus the reference's",
                },
            }
        )
    adj = _adjust(pvals, corr, alpha)
    for c, a in zip(comps, adj):
        if c.get("survival_difference") is None:
            c["state"] = "could_not_check"
            continue
        c["survival_difference"]["adjusted_pvalue"] = a
        dv = c["survival_difference"]["value"]
        if a is None:
            # No finite standard error, no test: a 0.75 gap against a group whose
            # survival reached 0 at the horizon was published as
            # no_difference_shown (P2 audit, 2026-11-29). Same state as
            # xauc_difference uses for an untestable comparison.
            c["state"] = "not_testable"
            c["reason"] = (
                "the difference has no finite standard error (the Greenwood variance is "
                "not defined where a group's survival is 0, and is 0 where it is 1), so "
                "it was not tested"
            )
        elif a < alpha:
            c["state"] = "higher" if dv > 0 else "lower"
        else:
            c["state"] = "no_difference_shown"
    elig_mask = np.isin(g, eligible)
    logrank = _logrank(t[elig_mask], ev[elig_mask], g[elig_mask], eligible)
    concord: Dict[str, Any]
    if rk is None:
        concord = {"status": "not_run", "reason": "no risk score given"}
    else:
        rng = np.random.default_rng(random_state)
        idx_by = {}
        sampled = False
        for k in eligible:
            idx = np.flatnonzero(g == k)
            if len(idx) > max_rows_per_group:
                idx = np.sort(rng.choice(idx, max_rows_per_group, replace=False))
                sampled = True
            idx_by[k] = idx
        per: Dict[str, Dict[str, Any]] = {}
        for k in eligible:
            i = idx_by[k]
            c_k, pairs = _harrell(t[i], ev[i], rk[i], h)
            per[k] = {"c_index": c_k, "comparable_pairs": int(pairs)}
        gaps = []
        lo_q = (1 - confidence_level) / 2
        for k in eligible:
            c_group, c_ref = per[k]["c_index"], per[ref]["c_index"]
            if k == ref or c_group is None or c_ref is None:
                continue
            boots = []
            ik, ir = idx_by[k], idx_by[ref]
            for _ in range(int(n_bootstrap)):
                bk = ik[rng.integers(0, len(ik), len(ik))]
                br = ir[rng.integers(0, len(ir), len(ir))]
                ck, _pk = _harrell(t[bk], ev[bk], rk[bk], h)
                cr, _pr = _harrell(t[br], ev[br], rk[br], h)
                if ck is not None and cr is not None:
                    boots.append(cr - ck)
            gaps.append(
                {
                    "group": k,
                    "reference_group": ref,
                    "gap": float(c_ref - c_group),
                    "ci": (
                        [float(np.quantile(boots, lo_q)), float(np.quantile(boots, 1 - lo_q))]
                        if len(boots) >= 10
                        else None
                    ),
                    "definition": (
                        "reference's concordance minus the group's: positive means the "
                        "score orders the group's outcomes worse"
                    ),
                }
            )
        concord = {
            "status": STATUS_MEASURED,
            "method": (
                "Harrell's C within each group, truncated at the horizon; ties in risk "
                "count half, pairs tied in time are not comparable"
            ),
            "groups": per,
            "gaps": gaps,
            "sampled": sampled,
            "max_rows_per_group": int(max_rows_per_group),
            "interval_method": "percentile bootstrap within each group",
            "n_bootstrap": int(n_bootstrap),
        }
    return {
        "status": STATUS_MEASURED,
        "reason": None,
        "metric": "survival",
        "horizon": h,
        "censoring": (
            "right-censored rows count as at risk until their last follow-up; censoring is "
            "assumed independent of the event given the group (Kaplan-Meier)"
        ),
        "reference_group": ref,
        "reference_basis": basis,
        "groups": groups_out,
        "comparisons": comps,
        "logrank": logrank,
        "concordance": concord,
        "groups_below_minimum": below,
        "n_rows_dropped": int((~ok).sum()),
        "test": "two-sided z test on the Greenwood standard errors at the horizon",
        "correction": corr,
        "family_size": int(sum(p is not None for p in pvals)),
        "confidence_level": float(confidence_level),
        "alpha": float(alpha),
        "limits": [
            "Survival readings depend on the horizon; another horizon can reverse them.",
            "Informative censoring (people leaving follow-up for reasons tied to the "
            "event) biases every Kaplan-Meier figure here.",
            "The log-rank test weighs all follow-up time; it is not limited to the horizon.",
        ],
    }
