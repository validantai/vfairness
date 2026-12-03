"""Rank intervals and tie groups for a ranking of findings (G-51).

A list of findings sorted by one point score reads as "first, second, third",
yet two findings whose shortfalls differ by less than their sampling error
could equally be in the other order. League tables need rank intervals
(Goldstein and Spiegelhalter, JRSS A 1996), and a rank interval should cover
the true rank at its stated level (Mogstad, Romano, Shaikh and Wilhelm, REStud
2024). :func:`rank_intervals` returns both readings for every finding.

THE METHOD:

1. Each finding names a binary outcome, a protected attribute, its focal group
   and its reference group. Its effect is the shortfall of G-50,
   ``(rate_reference - rate_group) * n_group`` (the favourable decisions the
   group is short of the reference rate), or with ``measure="difference"`` the
   rate gap ``rate_reference - rate_group``. Larger is more severe; rank 1 is
   the most severe.
2. Rows (or whole clusters, with ``cluster_column``) are resampled ``n_boot``
   times and every finding's effect is recomputed on the same resample, so the
   dependence between findings measured on the same rows is kept.
3. Confidence sets for ranks (Mogstad et al. 2024): for finding j, a
   bootstrap max-t critical value over the studentised differences
   ``theta_k - theta_j`` (k other than j) gives intervals for every
   difference at once; the rank interval is ``[1 + #{k clearly larger},
   K - #{k clearly smaller}]``. With ``method="marginal"`` (default) the level
   holds for each finding's interval; with ``method="simultaneous"`` the max is
   taken over all pairs and the level holds for all intervals at once.
4. Beside it, ``bootstrap_rank_percentiles`` are Goldstein and Spiegelhalter's
   percentile intervals of each finding's rank across the resamples. They are
   descriptive: the bootstrap distribution of a rank is not consistent when
   effects are tied, and they can miss the true rank (measured in the
   planted-bias case ``rank_intervals``).
5. Tie groups: findings whose rank intervals overlap, chained in rank order,
   are presented as equal rather than as first and second.

Ties in the truth are covered as a range: when ``theta_j`` equals
``theta_k``, a correct interval contains every rank the tie could take.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ...exceptions import ConfigurationError

_MEASURES = ("shortfall", "difference")
_METHODS = ("marginal", "simultaneous", "percentile")

LIMITS = [
    "A rank interval says where a finding could sit among THESE findings; adding or "
    "removing a finding changes every interval.",
    "The intervals rest on the rows being a sample of the population the ranking is "
    "about (resampled as rows, or as clusters when cluster_column is given).",
    "bootstrap_rank_percentiles are descriptive and can miss the true rank when effects "
    "are tied; rank_interval is the reading with a coverage guarantee.",
]


def _label(v: Any) -> str:
    return str(getattr(v, "item", lambda: v)())


def _read_finding(f: Any, i: int) -> Dict[str, Any]:
    """A finding as {id, attribute, outcome, group, reference, favourable}."""
    if isinstance(f, Mapping):
        get = f.get
    else:
        d = f.to_dict() if hasattr(f, "to_dict") else vars(f)
        get = d.get
    attribute = get("attribute") or get("protected_attribute")
    outcome = get("outcome") or get("feature")
    group = get("group") if get("group") is not None else get("disadvantaged_group")
    reference = get("reference") if get("reference") is not None else get("reference_group")
    fav = get("favourable_value")
    if fav is None:
        fav = get("positive_class_used")
    fid = get("id") or f"{attribute}:{outcome}:{group}"
    return {
        "id": str(fid),
        "attribute": attribute,
        "outcome": outcome,
        "group": group,
        "reference": reference,
        "favourable": fav,
        "index": i,
    }


def _codes(
    df: pd.DataFrame, f: Dict[str, Any]
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    """Per row: 0 focal, 1 reference, -1 neither; y favourable 0/1. Or a reason."""
    for key in ("attribute", "outcome", "group", "reference"):
        if f[key] is None:
            return None, None, f"the finding names no {key}"
    if f["attribute"] not in df.columns or f["outcome"] not in df.columns:
        return None, None, "its attribute or outcome is not a column of the frame"
    a = df[f["attribute"]].map(_label)
    g, r = _label(f["group"]), _label(f["reference"])
    if g == r:
        return None, None, "its group and its reference group are the same"
    code = np.where(a == g, 0, np.where(a == r, 1, -1))
    out = df[f["outcome"]]
    values = list(pd.unique(out.dropna()))
    if f["favourable"] is not None:
        from ..._favourable import normalise_label

        want = normalise_label(f["favourable"])
        y = out.map(lambda v: np.nan if pd.isna(v) else float(normalise_label(v) == want))
    elif len(values) <= 2 and set(map(_label, values)) <= {"0", "1", "0.0", "1.0", "True", "False"}:
        y = out.astype(float)
    else:
        return (
            None,
            None,
            (
                "no favourable value is named and the outcome is not 0/1, so no selection rate "
                "can be counted"
            ),
        )
    y_arr = y.to_numpy(dtype=float)
    code = np.where(np.isnan(y_arr), -1, code)
    if (code == 0).sum() == 0 or (code == 1).sum() == 0:
        return None, None, "its group or its reference group has no row with an outcome"
    # ZERO VARIANCE IS NOT CERTAINTY (P2 audit, 2026-11-29). A group whose every
    # outcome is the same has nothing for the bootstrap to resample: each draw
    # repeats its rate, so 6 rows all 0 against 6 rows all 1 came back with the
    # interval [1.0, 1.0] and a stable rank, where a Wilson interval for 0 of 6
    # runs to about 0.39. The rank of such a finding cannot be read from the
    # bootstrap at all.
    y_obs = np.nan_to_num(y_arr)
    for which, label in ((0, "its group"), (1, "its reference group")):
        member = code == which
        if np.unique(y_obs[member]).size == 1:
            return (
                None,
                None,
                (
                    f"{label} ({int(member.sum())} row(s)) has the same outcome in every row, "
                    "so the bootstrap shows no sampling variation for its rate and would "
                    "read the estimate and its rank as certain"
                ),
            )
    return code.astype(int), y_obs, None


def _effects(
    codes: List[np.ndarray], ys: List[np.ndarray], w: np.ndarray, measure: str
) -> np.ndarray:
    out = np.empty(len(codes))
    for j, (c, y) in enumerate(zip(codes, ys)):
        n = np.bincount(c + 1, weights=w, minlength=3)  # -1, 0, 1 -> 0, 1, 2
        s = np.bincount(c + 1, weights=w * y, minlength=3)
        if n[1] <= 0 or n[2] <= 0:
            out[j] = np.nan
            continue
        gap = s[2] / n[2] - s[1] / n[1]
        out[j] = gap * n[1] if measure == "shortfall" else gap
    return out


def _ranks_from(theta: np.ndarray) -> np.ndarray:
    """Rank 1 = largest; ties share the best rank (1 + number strictly larger)."""
    return 1 + (theta[None, :] > theta[:, None]).sum(axis=1)


def rank_intervals(
    df: pd.DataFrame,
    findings: Sequence[Any],
    n_boot: int = 1000,
    seed: int = 0,
    *,
    level: float = 0.90,
    method: str = "marginal",
    measure: str = "shortfall",
    cluster_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Rank interval, bootstrap rank percentiles and tie group for each finding.

    Args:
        df: the rows the findings were measured on.
        findings: dicts with ``attribute``, ``outcome``, ``group`` (focal),
            ``reference`` and optional ``favourable_value`` and ``id``, or
            disparity results (``StatisticalDisparityResult`` or their
            ``to_dict()``: ``protected_attribute``, ``feature``,
            ``disadvantaged_group``, ``reference_group``,
            ``positive_class_used``).
        n_boot: bootstrap resamples (at least 200).
        seed: random seed.
        level: coverage of each rank interval (``marginal``) or of all at once
            (``simultaneous``); 0.90 by default.
        method: ``"marginal"``, ``"simultaneous"`` (Mogstad et al. 2024) or
            ``"percentile"`` (Goldstein and Spiegelhalter 1996; descriptive,
            no coverage guarantee under ties).
        measure: ``"shortfall"`` (G-50) or ``"difference"`` (rate gap).
        cluster_column: resample whole clusters (several decisions per person
            or branch) instead of rows.

    Returns:
        ``status`` (measured or could_not_check), ``reason``, ``method``,
        ``level``, ``measure``, ``n_boot``, ``seed``, ``n_rows``,
        ``cluster_column``, ``n_clusters``, ``findings`` (in point-rank order:
        ``id``, ``attribute``, ``outcome``, ``group``, ``reference_group``,
        ``status``, ``reason``, ``estimate``, ``estimate_ci`` (percentile, at
        ``level``), ``point_rank``, ``rank_interval`` [lower, upper],
        ``rank_interval_method``, ``bootstrap_rank_percentiles``, ``stable``
        (interval of one rank), ``tie_group``, ``indistinguishable_from``
        (ids whose difference interval holds 0)), ``tie_groups`` [{id,
        findings, ranks}], ``critical_values``, ``statement`` and ``limits``.
        Findings that cannot be measured are listed with ``status``
        ``not_rankable`` and take no rank. When no ranking can be made (fewer
        than two measurable findings, or resamples that leave a group empty),
        each measurable finding is still listed, with ``status``
        ``not_ranked``, its ``estimate`` and the reason.
    """
    if not isinstance(df, pd.DataFrame):
        raise ConfigurationError("rank_intervals: df must be a pandas DataFrame")
    if method not in _METHODS:
        raise ConfigurationError(f"rank_intervals: method is one of {_METHODS}")
    if measure not in _MEASURES:
        raise ConfigurationError(f"rank_intervals: measure is one of {_MEASURES}")
    if not (0.5 <= float(level) < 1.0):
        raise ConfigurationError("rank_intervals: level lies in [0.5, 1)")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 200:
        raise ConfigurationError("rank_intervals: n_boot is an integer of at least 200")
    if cluster_column is not None and cluster_column not in df.columns:
        raise ConfigurationError(f"rank_intervals: {cluster_column!r} is not a column")
    level = float(level)
    base: Dict[str, Any] = {
        "method": method,
        "rank_interval_method": {
            "marginal": "confidence set for each rank (Mogstad et al. 2024, marginal)",
            "simultaneous": "confidence sets for all ranks at once (Mogstad et al. 2024)",
            "percentile": "bootstrap rank percentiles (Goldstein and Spiegelhalter 1996)",
        }[method],
        "level": level,
        "measure": measure,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_rows": int(len(df)),
        "cluster_column": cluster_column,
        "limits": LIMITS,
    }
    read = [_read_finding(f, i) for i, f in enumerate(findings)]
    ids = [f["id"] for f in read]
    if len(set(ids)) != len(ids):
        for k, f in enumerate(read):
            f["id"] = f"{f['id']}#{k}"
    codes: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    usable: List[Dict[str, Any]] = []
    refused: List[Dict[str, Any]] = []
    for f in read:
        c, y, why = _codes(df, f)
        if why is not None or c is None or y is None:
            refused.append(
                {
                    "id": f["id"],
                    "attribute": f["attribute"],
                    "outcome": f["outcome"],
                    "group": None if f["group"] is None else _label(f["group"]),
                    "reference_group": None if f["reference"] is None else _label(f["reference"]),
                    "status": "not_rankable",
                    "reason": why,
                }
            )
            continue
        codes.append(c)
        ys.append(y)
        usable.append(f)
    k_total = len(usable)

    def _unranked(reason: str) -> List[Dict[str, Any]]:
        # A finding that WAS measurable is listed, not dropped (G2 audit,
        # 2026-12-01): with one finding left to rank, it vanished from the list
        # and only the refused ones were named. Its estimate is given; a rank
        # needs a second finding, so it has none.
        theta = _effects(codes, ys, np.ones(len(df)), measure)
        return [
            {
                "id": f["id"],
                "attribute": f["attribute"],
                "outcome": f["outcome"],
                "group": _label(f["group"]),
                "reference_group": _label(f["reference"]),
                "status": "not_ranked",
                "reason": reason,
                "estimate": float(theta[j]) if np.isfinite(theta[j]) else None,
                "estimate_ci": None,
                "point_rank": None,
                "rank_interval": None,
                "tie_group": None,
            }
            for j, f in enumerate(usable)
        ]

    if k_total < 2:
        reason = "fewer than two findings could be measured, so there is no ranking"
        return {
            **base,
            "status": "could_not_check",
            "reason": reason,
            "findings": _unranked(reason) + refused,
            "tie_groups": [],
        }

    n = len(df)
    rng = np.random.default_rng(seed)
    if cluster_column is not None:
        cl_codes, cl_index = pd.factorize(df[cluster_column], use_na_sentinel=False)
        n_cl = len(cl_index)
        base["n_clusters"] = int(n_cl)
    else:
        cl_codes, n_cl = None, n
        base["n_clusters"] = None
    theta_hat = _effects(codes, ys, np.ones(n), measure)
    boot = np.empty((int(n_boot), k_total))
    for b in range(int(n_boot)):
        counts = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl)).astype(float)
        w = counts if cl_codes is None else counts[cl_codes]
        boot[b] = _effects(codes, ys, w, measure)
    ok = np.all(np.isfinite(boot), axis=1)
    boot = boot[ok]
    if len(boot) < 0.9 * n_boot:
        reason = (
            f"{int(n_boot) - len(boot)} of {int(n_boot)} resamples left a group without "
            f"rows; the groups are too small to rank"
        )
        return {
            **base,
            "status": "could_not_check",
            "reason": reason,
            "findings": _unranked(reason) + refused,
            "tie_groups": [],
        }

    point_rank = _ranks_from(theta_hat)
    boot_ranks = np.array([_ranks_from(t) for t in boot])
    q = (1.0 - level) / 2.0
    pct_lo = np.floor(np.quantile(boot_ranks, q, axis=0, method="lower")).astype(int)
    pct_hi = np.ceil(np.quantile(boot_ranks, 1.0 - q, axis=0, method="higher")).astype(int)
    est_lo = np.quantile(boot, q, axis=0)
    est_hi = np.quantile(boot, 1.0 - q, axis=0)

    # Pairwise differences d_jk = theta_k - theta_j and their bootstrap spread.
    d_hat = theta_hat[None, :] - theta_hat[:, None]
    d_boot = boot[:, None, :] - boot[:, :, None]
    se = d_boot.std(axis=0, ddof=1)
    # A pair whose difference never moves across the resamples (se 0: the same
    # finding listed twice) has statistic 0, so it does not inflate the critical
    # value its finding uses against every other one; its half-width is 0 and
    # its difference 0, so the pair itself stays indistinguishable.
    with np.errstate(divide="ignore", invalid="ignore"):
        t_abs = np.where(se > 0, np.abs(d_boot - d_hat[None]) / se[None], 0.0)
    off = ~np.eye(k_total, dtype=bool)
    if method == "simultaneous":
        c_all = float(np.quantile(t_abs[:, off].max(axis=1), level))
        crit = np.full(k_total, c_all)
    else:
        crit = np.array(
            [float(np.quantile(t_abs[:, j, off[j]].max(axis=1), level)) for j in range(k_total)]
        )
    half = crit[:, None] * se
    # k clearly larger than j: the whole interval of theta_k - theta_j above 0.
    larger = off & (d_hat - half > 0)
    smaller = off & (d_hat + half < 0)
    mog_lo = 1 + larger.sum(axis=1)
    mog_hi = k_total - smaller.sum(axis=1)
    if method == "percentile":
        lo_r, hi_r = pct_lo, pct_hi
    else:
        lo_r, hi_r = mog_lo, mog_hi

    order = sorted(range(k_total), key=lambda j: (point_rank[j], usable[j]["id"]))
    # Tie groups: chain findings in point-rank order while their intervals overlap.
    groups: List[List[int]] = []
    reach = -1
    for j in order:
        if groups and lo_r[j] <= reach:
            groups[-1].append(j)
            reach = max(reach, int(hi_r[j]))
        else:
            groups.append([j])
            reach = int(hi_r[j])
    tie_of = {j: gi + 1 for gi, g in enumerate(groups) for j in g}

    rows = []
    for j in order:
        f = usable[j]
        indist = [usable[k]["id"] for k in order if k != j and not (larger[j, k] or smaller[j, k])]
        rows.append(
            {
                "id": f["id"],
                "attribute": f["attribute"],
                "outcome": f["outcome"],
                "group": _label(f["group"]),
                "reference_group": _label(f["reference"]),
                "status": "measured",
                "reason": None,
                "estimate": float(theta_hat[j]),
                "estimate_ci": [float(est_lo[j]), float(est_hi[j])],
                "point_rank": int(point_rank[j]),
                "rank_interval": [int(lo_r[j]), int(hi_r[j])],
                "rank_interval_method": base["rank_interval_method"],
                "bootstrap_rank_percentiles": [int(pct_lo[j]), int(pct_hi[j])],
                "stable": bool(lo_r[j] == hi_r[j]),
                "tie_group": tie_of[j],
                "indistinguishable_from": indist,
            }
        )
    tie_groups = [
        {
            "id": gi + 1,
            "findings": [usable[j]["id"] for j in g],
            "ranks": [int(min(lo_r[j] for j in g)), int(max(hi_r[j] for j in g))],
        }
        for gi, g in enumerate(groups)
    ]
    n_multi = sum(1 for g in groups if len(g) > 1)
    return {
        **base,
        "status": "measured",
        "reason": None,
        "n_boot_used": int(len(boot)),
        "findings": rows + refused,
        "tie_groups": tie_groups,
        "critical_values": {usable[j]["id"]: float(crit[j]) for j in order},
        "statement": (
            f"{k_total} findings ranked by {measure}; {len(groups)} tie group(s), "
            f"{n_multi} holding more than one finding. Findings in one tie group are "
            f"presented as equal: their rank intervals ({100 * level:.0f}%) overlap."
        ),
    }
