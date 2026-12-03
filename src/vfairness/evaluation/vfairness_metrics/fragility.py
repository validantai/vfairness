"""How much group-wise label error or selection would overturn a finding (G-15).

A disparity finding rests on recorded labels. When the labels of one group are
recorded with error in one direction, or when favourable cases of one group
never reached the data, the finding can be an artefact. Fogliato, G'Sell and
Chouldechova (2020) show that small, group-dependent label errors overturn
conclusions on criminal-justice data; Fawkes et al. (2024) report the same
fragility across standard fairness datasets.

:func:`finding_fragility` answers the question by exact arithmetic, not by
random draws: it recomputes the finding's interval for every number of flipped
labels (one group, one direction) and for added unobserved cases, and reports
the smallest number at which the interval reaches the bound. Two tipping
points come back:

* the smallest share of one group's labels of one kind that, flipped to the
  other kind, makes the finding no longer hold (the worst case over the two
  groups and the directions that weaken it);
* the smallest number of unobserved cases of the disadvantaged group, all
  favourable, whose absence from the data would explain the finding.

A tipping point is a sensitivity reading, not a test: it says how wrong the
data would have to be, never how wrong it is. The group-wise label noise
estimate (G-14, ``groupwise_label_noise``) and the selection diagnostics
(G-16, ``selection_diagnostics``) are the measurements to read it against.

References:
    Fogliato R, G'Sell M, Chouldechova A (2020). Fairness evaluation in
    presence of biased noisy labels. AISTATS 2020.
    Fawkes J, Fishman N, Andrews M, Lipton ZC (2024). The fragility of
    fairness: causal sensitivity analysis for fair machine learning.
    NeurIPS 2024.
    Newcombe RG (1998). Interval estimation for the difference between
    independent proportions. Statistics in Medicine 17:873-890.
    Katz D, Baptista J, Azen SP, Pike MC (1978). Obtaining confidence
    intervals for the risk ratio in cohort studies. Biometrics 34:469-474.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ...exceptions import ConfigurationError
from ._statistics import validate_confidence_level
from ._validation import matches_value

__all__ = ["finding_fragility", "FRAGILITY_METRICS"]

#: The metrics a finding can be read on, with the interval each uses.
FRAGILITY_METRICS = {
    "selection_rate_difference": "newcombe_hybrid_score",
    "selection_rate_ratio": "katz_log",
}

#: How far the unobserved-case search goes, as a multiple of the focal group.
_MAX_UNOBSERVED_FACTOR = 100


def _wilson(x: np.ndarray, n: np.ndarray, z: float) -> Tuple[np.ndarray, np.ndarray]:
    """Wilson limits for arrays of counts, pinned at 0 and n as the scalar form is."""
    p = x / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    lower = np.where(x == 0, 0.0, np.maximum(0.0, centre - half))
    upper = np.where(x == n, 1.0, np.minimum(1.0, centre + half))
    return lower, upper


def _interval(
    metric: str, xf: Any, nf: Any, xr: Any, nr: Any, z: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(estimate, lower, upper) of focal versus reference, element-wise.

    The same formulas as ``newcombe_difference_ci`` and ``katz_ratio_ci`` in
    ``_statistics``, vectorised so every candidate count is read exactly.
    """
    xf, nf, xr, nr = (np.asarray(a, dtype=float) for a in (xf, nf, xr, nr))
    if metric == "selection_rate_difference":
        pf, pr = xf / nf, xr / nr
        lf, uf = _wilson(xf, nf, z)
        lr, ur = _wilson(xr, nr, z)
        d = pf - pr
        lower = d - np.sqrt((pf - lf) ** 2 + (ur - pr) ** 2)
        upper = d + np.sqrt((uf - pf) ** 2 + (pr - lr) ** 2)
        return d, lower, upper
    # Katz log interval with the Haldane-Anscombe correction on a zero cell.
    with np.errstate(divide="ignore", invalid="ignore"):
        point = np.where(xr > 0, (xf / nf) / np.where(xr > 0, xr / nr, 1.0), np.inf)
        zero = (xf == 0) | (xf == nf) | (xr == 0) | (xr == nr)
        a = np.where(zero, xf + 0.5, xf)
        m1 = np.where(zero, nf + 1.0, nf)
        b = np.where(zero, xr + 0.5, xr)
        m2 = np.where(zero, nr + 1.0, nr)
        log_ratio = np.log((a / m1) / (b / m2))
        se = np.sqrt(1.0 / a - 1.0 / m1 + 1.0 / b - 1.0 / m2)
        lower = np.exp(log_ratio - z * se)
        upper = np.exp(log_ratio + z * se)
    both_zero = (xf == 0) & (xr == 0)
    lower = np.where(both_zero, np.nan, lower)
    upper = np.where(both_zero, np.nan, upper)
    return point, lower, upper


def _holds(side: str, lower: np.ndarray, upper: np.ndarray, bound: float) -> np.ndarray:
    """Whether the finding still holds: the interval stays on its side of the bound."""
    with np.errstate(invalid="ignore"):
        if side == "below":
            return np.isfinite(upper) & (upper < bound)
        return np.isfinite(lower) & (lower > bound)


def _first_failure(holds: np.ndarray) -> Optional[int]:
    idx = np.flatnonzero(~holds)
    return int(idx[0]) if idx.size else None


def _plain(value: Any) -> Any:
    """A numpy scalar as its Python value, for a reason string."""
    return value.item() if hasattr(value, "item") else value


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%" if x < 0.1 else f"{100.0 * x:.0f}%"


def finding_fragility(
    y: Any,
    group: Any,
    *,
    favourable: Any,
    bound: float,
    metric: str = "selection_rate_ratio",
    focal: Any = None,
    reference: Any = None,
    confidence_level: float = 0.95,
    max_unobserved_factor: int = _MAX_UNOBSERVED_FACTOR,
) -> Dict[str, Any]:
    """The label error and the selection that would overturn a finding (G-15).

    The finding is that the focal group's rate of ``favourable`` lies beyond
    ``bound`` relative to the reference group: below it when the observed
    value is below (the usual disadvantage finding), above it otherwise. It
    holds while the interval of ``metric`` stays on that side.

    Args:
        y: Recorded outcomes (labels or decisions), one per row.
        group: The group of each row.
        favourable: The favourable outcome value (G-57: declared, never
            assumed here).
        bound: The value the finding is read against, on the metric's scale:
            0 for a difference, 1 (parity) or 0.8 (four-fifths) for a ratio.
        metric: ``"selection_rate_ratio"`` (focal over reference, Katz
            interval) or ``"selection_rate_difference"`` (focal minus
            reference, Newcombe interval).
        focal: The group the finding is about. Default: the group with the
            lowest favourable rate.
        reference: The group it is compared with. Default: the group with the
            highest favourable rate.
        confidence_level: Level of the interval.
        max_unobserved_factor: The unobserved-case search stops at this
            multiple of the focal group's size and reports a lower bound.

    Returns:
        ``status`` (``measured``; ``not_a_finding`` when the interval already
        reaches the bound, so there is nothing to overturn; or
        ``could_not_check``), ``reason``, ``metric``, ``interval_method``,
        ``bound``, ``side`` (below or above), ``focal_group``,
        ``reference_group``, ``reference_basis``, ``favourable_value``,
        ``confidence_level``, ``observed`` (counts, rates, estimate and
        interval), ``label_flips`` (one entry per group and direction that
        weakens the finding: ``group``, ``from``, ``to``, ``n_labels``,
        ``tipping_count``, ``tipping_share`` of those labels,
        ``share_of_group``; tipping None when even flipping all of them
        leaves the finding standing), ``label_flip_tipping`` (the smallest of
        them by share), ``unobserved_cases`` (``group``, ``outcome``,
        ``tipping_count``, ``share_of_group``, ``capped``), ``statement`` and
        ``limits``.

    Raises:
        ConfigurationError: on an unknown metric, a non-finite bound, a
            confidence level outside (0, 1) or inputs of different lengths.
    """
    if metric not in FRAGILITY_METRICS:
        raise ConfigurationError(
            f"finding_fragility: metric={metric!r} must be one of {tuple(FRAGILITY_METRICS)}"
        )
    try:
        bound = float(bound)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"finding_fragility: bound={bound!r} is not a number") from exc
    if not np.isfinite(bound):
        raise ConfigurationError(f"finding_fragility: bound={bound!r} is not finite")
    confidence_level = validate_confidence_level(confidence_level)
    y_s = pd.Series(np.asarray(y, dtype=object))
    g_s = pd.Series(np.asarray(group, dtype=object))
    if len(y_s) != len(g_s):
        raise ConfigurationError(
            f"finding_fragility: y has {len(y_s)} rows and group {len(g_s)}; they must match"
        )
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence_level) / 2.0)
    out: Dict[str, Any] = {
        "status": "could_not_check",
        "reason": None,
        "metric": metric,
        "interval_method": FRAGILITY_METRICS[metric],
        "bound": bound,
        "side": None,
        "focal_group": None,
        "reference_group": None,
        "reference_basis": None,
        "favourable_value": favourable,
        "confidence_level": confidence_level,
        "observed": None,
        "label_flips": [],
        "label_flip_tipping": None,
        "unobserved_cases": None,
        "n_rows_dropped": None,
        "missing_outcomes_by_group": None,
        "statement": None,
        "limits": [
            "A tipping point says how wrong the data would have to be for the finding to "
            "fall, not how wrong it is: read it against a measurement of label noise "
            "(groupwise_label_noise) or of selection (selection_diagnostics).",
            "Each tipping point moves one group in one direction; errors in both groups "
            "at once can overturn the finding with fewer changes in each.",
        ],
    }
    keep = y_s.notna() & g_s.notna()
    # ROWS WITH NO RECORDED OUTCOME ARE COUNTED, NOT DROPPED IN SILENCE (P2 audit,
    # 2026-11-29). They are exactly the unobserved cases the search below goes on
    # to count, so a group with 120 of its 300 outcomes missing was measured on
    # 180 rows with nothing saying so, and a group with every outcome missing
    # vanished from the result.
    no_outcome = (y_s.isna() & g_s.notna()).to_numpy()
    out["n_rows_dropped"] = {
        "no_outcome": int(no_outcome.sum()),
        "no_group": int(g_s.isna().sum()),
    }
    missing_by_group = {
        (g.item() if hasattr(g, "item") else g): int(c)
        for g, c in g_s[no_outcome].value_counts(sort=False).items()
    }
    out["missing_outcomes_by_group"] = missing_by_group
    y_s, g_s = y_s[keep], g_s[keep]
    if y_s.empty:
        out["reason"] = "no row carries both an outcome and a group"
        return out
    # MATCHED BY VALUE, NOT BY PYTHON EQUALITY (G2 audit, 2026-12-01). Outcomes
    # read from a CSV are text ('0'/'1'), and '1' == 1 is False, so favourable=1
    # was refused as "does not occur" while bool outcomes with favourable=1 were
    # measured. The library's shared reader treats 1, 1.0, True and "1" as one
    # value, as xauc_difference and legitimate_factor_gap already do.
    is_fav = matches_value(y_s.to_numpy(), favourable)
    if not is_fav.any():
        values = sorted(map(str, pd.unique(y_s)))[:5]
        out["reason"] = (
            f"the favourable value {favourable!r} does not occur among the outcomes "
            f"({values}); check that it is spelt as the data spells it"
        )
        return out
    groups = pd.unique(g_s)
    stats = {g: (int(is_fav[(g_s == g).to_numpy()].sum()), int((g_s == g).sum())) for g in groups}
    rates = {g: x / n for g, (x, n) in stats.items() if n > 0}

    def _pick(given: Any, which: str) -> Tuple[Any, Optional[str]]:
        if given is None:
            chosen = (
                min(rates, key=lambda k: rates[k])
                if which == "focal"
                else max(rates, key=lambda k: rates[k])
            )
            return chosen, (
                "lowest favourable rate" if which == "focal" else "highest favourable rate"
            )
        match = next((g for g in groups if g == given or str(g) == str(given)), None)
        return match, "declared"

    focal_g, _ = _pick(focal, "focal")
    ref_g, ref_basis = _pick(reference, "reference")
    if reference is None and focal_g is not None and ref_g == focal_g:
        # TIED RATES ARE NOT ONE GROUP (G2 audit, 2026-12-01). With every group at
        # the same favourable rate (every row favourable, say) the lowest and the
        # highest rate are both the first group, and the result said "the focal
        # and the reference group are the same group" about two groups that were
        # both present. The reference is the highest rate among the OTHER groups.
        others = [k for k in rates if k != focal_g]
        if others:
            ref_g = max(others, key=lambda k: rates[k])
    if focal_g is None or ref_g is None:
        missing = focal if focal_g is None else reference
        out["reason"] = f"the group {missing!r} does not occur in the data"
        return out
    if focal_g == ref_g:
        out["reason"] = (
            f"only one group ({_plain(focal_g)!r}) occurs among the rows with an outcome, "
            "so there is no comparison to make fragile"
            if len(rates) < 2
            else "the focal and the reference group are the same group, so there is no "
            "comparison to make fragile"
        )
        return out
    xf, nf = stats[focal_g]
    xr, nr = stats[ref_g]
    out.update(
        focal_group=focal_g.item() if hasattr(focal_g, "item") else focal_g,
        reference_group=ref_g.item() if hasattr(ref_g, "item") else ref_g,
        reference_basis=ref_basis,
    )
    est, lo, hi = (float(a[0]) for a in _interval(metric, [xf], [nf], [xr], [nr], z))
    if xf == 0 and xr == 0 and metric == "selection_rate_ratio":
        # 0/0: neither group has a favourable outcome, so there is no ratio and no
        # interval. This returned estimate inf and 'not_a_finding' with the reason
        # "the 95% interval [nan, nan] already reaches the bound" (P2 audit,
        # 2026-11-29).
        out["observed"] = {
            "focal": {"favourable": xf, "n": nf, "rate": 0.0},
            "reference": {"favourable": xr, "n": nr, "rate": 0.0},
            "estimate": None,
            "interval": None,
        }
        out["reason"] = (
            f"neither group {out['focal_group']!r} nor group {out['reference_group']!r} has a "
            f"favourable outcome, so their ratio is 0/0 and there is no finding to make "
            f"fragile; the difference metric reads this case"
        )
        return out
    side = "below" if est < bound else "above"
    out["side"] = side
    out["observed"] = {
        "focal": {"favourable": xf, "n": nf, "rate": xf / nf},
        "reference": {"favourable": xr, "n": nr, "rate": xr / nr},
        "estimate": est,
        "interval": [lo, hi],
    }
    if not bool(_holds(side, np.array([lo]), np.array([hi]), bound)[0]):
        out["status"] = "not_a_finding"
        out["reason"] = (
            f"the {confidence_level:.0%} interval [{lo:.3f}, {hi:.3f}] already reaches the "
            f"bound {bound:g}, so there is no finding to overturn"
        )
        return out

    # Label flips, one group and one direction at a time, every count read.
    # Below the bound, the focal rate must rise or the reference rate fall:
    # the focal group's unfavourable labels were really favourable, or the
    # reference group's favourable ones were really unfavourable. Above it, the
    # mirror image.
    if side == "below":
        moves = [(focal_g, "unfavourable", "favourable"), (ref_g, "favourable", "unfavourable")]
    else:
        moves = [(focal_g, "favourable", "unfavourable"), (ref_g, "unfavourable", "favourable")]
    flips: List[Dict[str, Any]] = []
    for g, src, dst in moves:
        x, n = stats[g]
        n_src = x if src == "favourable" else n - x
        k = np.arange(n_src + 1)
        sign = 1 if dst == "favourable" else -1
        if g == focal_g:
            _, lo_k, hi_k = _interval(metric, xf + sign * k, np.full_like(k, nf), xr, nr, z)
        else:
            _, lo_k, hi_k = _interval(metric, xf, nf, xr + sign * k, np.full_like(k, nr), z)
        tip = _first_failure(_holds(side, lo_k, hi_k, bound))
        flips.append(
            {
                "group": g.item() if hasattr(g, "item") else g,
                "role": "focal" if g == focal_g else "reference",
                "from": src,
                "to": dst,
                "n_labels": int(n_src),
                "tipping_count": tip,
                "tipping_share": (tip / n_src if tip is not None and n_src else None),
                "share_of_group": (tip / n if tip is not None else None),
            }
        )
    out["label_flips"] = flips
    tipping = [f for f in flips if f["tipping_share"] is not None]
    if tipping:
        out["label_flip_tipping"] = min(tipping, key=lambda f: f["tipping_share"])

    # Unobserved cases of the focal group, all of the outcome that moves it
    # towards the bound: favourable ones below, unfavourable ones above.
    cap = int(max_unobserved_factor) * nf
    add_fav = side == "below"

    def _holds_with(m: np.ndarray) -> np.ndarray:
        xf_m = xf + (m if add_fav else 0)
        _, lo_m, hi_m = _interval(metric, xf_m, nf + m, xr, nr, z)
        return _holds(side, lo_m, hi_m, bound)

    m_hi = 1
    while m_hi <= cap and bool(_holds_with(np.array([m_hi]))[0]):
        m_hi *= 2
    if m_hi > cap and bool(_holds_with(np.array([cap]))[0]):
        tip_m: Optional[int] = None
    else:
        m_hi = min(m_hi, cap)
        m_range = np.arange(m_hi // 2, m_hi + 1)
        first = _first_failure(_holds_with(m_range))
        tip_m = int(m_range[first]) if first is not None else None
    out["unobserved_cases"] = {
        "group": out["focal_group"],
        "outcome": "favourable" if add_fav else "unfavourable",
        "tipping_count": tip_m,
        "share_of_group": (tip_m / nf if tip_m is not None else None),
        "capped": tip_m is None,
        "searched_up_to": cap,
    }
    out["status"] = "measured"
    out["statement"] = _statement(out)
    compared_missing = {
        g: missing_by_group[g]
        for g in (out["focal_group"], out["reference_group"])
        if missing_by_group.get(g)
    }
    if compared_missing:
        out["limits"].append(
            "Rows with no recorded outcome were left out of the counts above ("
            + ", ".join(f"group {g}: {k}" for g, k in compared_missing.items())
            + "); they are the kind of unobserved case the unobserved-case search counts, "
            "so read that tipping point against them."
        )
    return out


def _statement(out: Dict[str, Any]) -> str:
    parts: List[str] = []
    t = out["label_flip_tipping"]
    if t is not None:
        parts.append(
            f"{t['tipping_count']} or more ({_pct(t['tipping_share'])}) of group "
            f"{t['group']}'s {t['from']} labels should have been {t['to']}"
        )
    u = out["unobserved_cases"]
    if u and u["tipping_count"] is not None:
        parts.append(
            f"{u['tipping_count']} {u['outcome']} cases of group {u['group']} "
            f"({_pct(u['share_of_group'])} of its rows) are missing from the data"
        )
    if not parts:
        return (
            f"The finding about group {out['focal_group']} holds even if every label of one "
            "group in one direction were wrong, and with the unobserved cases searched."
        )
    return (
        f"The finding about group {out['focal_group']} against {out['reference_group']} holds "
        "unless " + ", or unless ".join(parts) + "."
    )
