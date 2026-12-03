"""Outcome test with an infra-marginality guard, for decisions made with a score (G-23).

Becker's outcome test (as used by Knowles, Persico and Todd 2001) reads the
success rate of the SELECTED: if approved loans of group A are repaid more often
than approved loans of group B, A's applicants had to clear a higher bar to be
approved. The test is simple and wrong in a known way. The success rate of the
selected averages over everyone above the bar, not over the people AT the bar,
so two groups held to the same bar show different success rates whenever their
risk distributions above it differ (infra-marginality; Ayres 2002, Simoiu,
Corbett-Davies and Goel 2017). The naive comparison can even name the wrong
group.

:func:`outcome_test` reports the naive comparison and then guards it with the
score the decisions were made with:

1. Naive: success rate among the selected per group, the difference to a
   reference group with a Newcombe interval, Benjamini-Hochberg across every
   comparison of every attribute. Never read as evidence of a different bar
   on its own.
2. Risk distribution: the mean score of the selected per group. A gap here is
   the infra-marginality warning made visible.
3. Success at equal score: the same comparison inside score bands (near the
   threshold when one is given), so a gap that only reflects different risk
   distributions is not counted. A group whose selected succeed more often AT
   THE SAME SCORE was selected on stronger other evidence: it faced a higher
   bar.
4. Selection at equal score: the selection rate inside score bands over every
   decided row. A group selected less often at the same score faced a higher
   bar on the score itself (a gap the success comparison cannot see when the
   decision maker uses nothing else).

Both guarded comparisons compare the groups at the same score inside each band
(one shared slope per band), are weighted by band size and corrected with
Benjamini-Hochberg in their own family. The reading names the group that faced
the higher bar only when a guarded comparison shows it, and says when the two
disagree.

For a model's own decisions the naive statistic is the predictive parity the
library already computes (``predictive_parity_difference``). This function is
aimed at FINAL HUMAN decisions made with a model's score (human in the loop),
where the bar the person applied is unknown. Every result carries the caveats
of Simoiu et al. (2017) and Canay, Mogstad and Mountjoy (2024): the guard is
only as good as the score's ability to capture risk the same way for every
group, and when the bar varies with characteristics nobody observed, no
outcome test identifies discrimination. The threshold test of Simoiu et al. (a
hierarchical Bayesian model over many decision makers) is not implemented.

References:
    - Knowles, J., Persico, N., Todd, P. (2001). Racial bias in motor vehicle
      searches: theory and evidence. Journal of Political Economy 109(1).
    - Simoiu, C., Corbett-Davies, S., Goel, S. (2017). The problem of
      infra-marginality in outcome tests for discrimination. Annals of Applied
      Statistics 11(3). doi:10.1214/17-AOAS1058.
    - Canay, I. A., Mogstad, M., Mountjoy, J. (2024). On the use of outcome
      tests for detecting bias in decision making. Review of Economic Studies.
    - Arnold, D., Dobbie, W., Hull, P. (2021). Measuring racial discrimination
      in algorithms. AEA Papers and Proceedings 111.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..._favourable import ABSENCE_SPELLINGS
from ._banded import _banded_gap, _bh_adjust, _score_bands

Values = Union[Sequence[Any], np.ndarray, pd.Series]

#: States of one comparison.
GAP_SHOWN = "gap_shown"
NO_GAP_SHOWN = "no_gap_shown"
COULD_NOT_CHECK = "could_not_check"

#: Readings of the bar, per comparison.
BAR_READINGS = (
    "different_bar_shown",
    "conflicting",
    "naive_gap_not_seen_at_equal_score",
    "no_different_bar_shown",
    "not_identified_without_score",
    "could_not_check",
)

OUTCOME_TEST_ADJUSTMENTS = ("within_band_linear", "none")

SCOPE = (
    "Aimed at final human decisions made with a model's score. For decisions a "
    "model takes on its own at a fixed threshold, the naive comparison is the "
    "predictive parity difference (predictive_parity_difference) and adds nothing."
)

CAVEATS = [
    "Infra-marginality (Simoiu, Corbett-Davies and Goel 2017): the success rate of "
    "the selected averages over everyone above the bar, so groups held to the same "
    "bar differ in it when their risk distributions differ. The naive comparison "
    "alone is not evidence of a different bar.",
    "Canay, Mogstad and Mountjoy (2024): when the bar varies with characteristics "
    "that are not observed, an outcome test can neither confirm nor rule out "
    "discrimination. The guard compares groups at equal score, so it holds only as "
    "far as the score captures risk in the same way for every group; a score that "
    "is miscalibrated for one group (see differential_prediction) moves the success "
    "comparison at equal score as well.",
    "Outcomes are observed only for the selected; nothing here says what the "
    "unselected would have done.",
]

LIMITS = [
    "The threshold test of Simoiu et al. (2017), which estimates each group's bar "
    "with a hierarchical Bayesian model over many decision makers, is not run.",
    "Quasi-random assignment of decision makers (Arnold, Dobbie and Hull 2021) "
    "would identify more; it needs a decision-maker field this test does not take.",
]


def _group_strings(group: pd.Series) -> pd.Series:
    text = group.astype("string").str.strip()
    absent = group.isna() | text.str.lower().isin(ABSENCE_SPELLINGS).fillna(False)
    return text.where(~absent, other=pd.NA)


def _as_attributes(group: Any) -> Dict[str, pd.Series]:
    if isinstance(group, pd.DataFrame):
        return {str(c): group[c].reset_index(drop=True) for c in group.columns}
    if isinstance(group, Mapping):
        return {str(k): pd.Series(list(v)).reset_index(drop=True) for k, v in group.items()}
    if isinstance(group, pd.Series):
        return {
            str(group.name) if group.name is not None else "group": group.reset_index(drop=True)
        }
    return {"group": pd.Series(list(group))}


def _coded(values: Values, positive: Any, name: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """1.0 where the value is ``positive``, 0.0 for any other recorded value, NaN when absent."""
    ser = pd.Series(list(values) if not isinstance(values, pd.Series) else values.to_numpy())
    absent = ser.isna() | ser.astype("string").str.strip().str.lower().isin(
        ABSENCE_SPELLINGS
    ).fillna(False)
    num = pd.to_numeric(ser, errors="coerce")
    if bool(num[~absent].notna().all()):
        vals = set(num[~absent].unique().tolist())
        # A declared value that is not a number cannot name a numeric level: say
        # so (no try/except, so nothing is swallowed).
        pos_num = pd.to_numeric(pd.Series([positive], dtype=object), errors="coerce").iloc[0]
        if pd.isna(pos_num):
            return None, f"{name}: the declared value {positive!r} is not among its numeric values"
        pos = float(pos_num)
        # A DECLARED VALUE NO ROW HOLDS IS NOT A COUNT OF ZERO (G2 audit,
        # 2026-12-01). success_value=5 on a 0/1 outcome made every selected person
        # a failure: success rates 0.0 in both groups, no_gap_shown at p 1.0, status
        # measured, while a text value that occurs nowhere was refused. On a 0/1
        # column the declared value must be 0 or 1 (a 0/1 column in which nobody
        # succeeded is still read); any other value must occur.
        if vals <= {0.0, 1.0} and pos not in (0.0, 1.0):
            return None, (
                f"{name}: the declared value {positive!r} does not occur; the column is "
                f"coded {sorted(vals)[:6]}"
            )
        if not vals <= {0.0, 1.0} and pos not in vals:
            return None, (
                f"{name} must be coded 0/1 (or name its positive value); it holds "
                f"{sorted(vals)[:6]}"
            )
        if not vals <= {0.0, 1.0} and len(vals) > 2:
            return None, f"{name} holds more than two values: {sorted(vals)[:6]}"
        out = np.where(absent, np.nan, (num == pos).astype(float))
        return out.astype(float), None
    text = ser.astype("string").str.strip()
    if str(positive) not in set(text[~absent].dropna().tolist()):
        return None, (
            f"{name} is text and its positive value {positive!r} does not occur; name it "
            "with selected_value / success_value"
        )
    if text[~absent].nunique() > 2:
        return None, f"{name} holds more than two values"
    out = np.where(absent, np.nan, (text == str(positive)).astype(float))
    return out.astype(float), None


def _near(s: np.ndarray, threshold: Optional[float], share: float) -> np.ndarray:
    """Rows whose score is among the ``share`` closest to the threshold (all without one)."""
    if threshold is None or len(s) == 0:
        return np.ones(len(s), dtype=bool)
    d = np.abs(s - float(threshold))
    return d <= np.quantile(d, share)


def _guarded(
    y: np.ndarray,
    s: np.ndarray,
    g: np.ndarray,
    grp: str,
    ref: str,
    *,
    threshold: Optional[float],
    share: float,
    n_bands: int,
    adjust: str,
    min_per_band: int,
    confidence_level: float,
    rows: str,
) -> Dict[str, Any]:
    pair = (g == grp) | (g == ref)
    yy, ss, gg = y[pair], s[pair], g[pair]
    near = _near(ss, threshold, share)
    yy, ss, gg = yy[near], ss[near], gg[near]
    if len(ss) == 0:
        return {"state": COULD_NOT_CHECK, "reason": "no rows", "pvalue": None, "value": None}
    band, ranges, method = _score_bands(ss, n_bands, cut_at=threshold)
    res = _banded_gap(
        yy,
        ss,
        band,
        gg == grp,
        gg == ref,
        ranges,
        adjust=adjust,
        min_per_band=min_per_band,
        binary=True,
        confidence_level=confidence_level,
    )
    out: Dict[str, Any] = {
        "rows": rows,
        "near_threshold": threshold is not None,
        "banding": method,
        "value": res["value"],
        "ci": res["ci"],
        "ci_method": "wald_band_weighted" if res["ci"] else None,
        "se": res["se"],
        "pvalue": res["pvalue"],
        "per_band": res["per_band"],
        "bands_used": res["bands_used"],
        "bands_dropped": res["bands_dropped"],
        "rows_compared": res["rows_compared"],
        "share_of_rows_in_used_bands": res["share_of_rows_in_used_bands"],
    }
    if res["value"] is None or res["pvalue"] is None:
        out["state"] = COULD_NOT_CHECK
        out["reason"] = (
            f"no score band holds {min_per_band} or more {rows} of both '{grp}' and '{ref}'"
        )
    return out


def outcome_test(
    decision: Values,
    outcome: Values,
    group: Any,
    *,
    score: Optional[Values] = None,
    threshold: Optional[float] = None,
    reference: Optional[Any] = None,
    selection_is_favourable: Optional[bool] = None,
    selected_value: Any = 1,
    success_value: Any = 1,
    n_bands: int = 5,
    near_threshold_share: float = 0.5,
    adjustment: str = "within_band_linear",
    min_per_band: int = 10,
    min_group_size: int = 30,
    alpha: float = 0.05,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Did one group face a higher bar? An outcome test, guarded against infra-marginality.

    Args:
        decision: The final decision per row (1, or ``selected_value``, when
            the case was selected: approved, hired, searched, flagged).
        outcome: Whether the selection succeeded (1, or ``success_value``:
            repaid, performed, contraband found), recorded for selected rows.
            Values on unselected rows are ignored.
        group: The group per row: one column (a Series or a sequence), or
            several protected attributes (a DataFrame or a dict of columns);
            the corrections then run across every attribute.
        score: The score the decision maker saw (a risk or a model's
            probability), one per row. Without it the bar is not identified
            and the result says so.
        threshold: The score cut-off the decision maker was given, if any.
            The guarded comparisons then use the rows nearest to it and never
            put a band across it.
        reference: The group the others are compared with (one value, or a
            dict per attribute); defaults to the largest group.
        selection_is_favourable: Whether being selected is good for the person
            (a loan) or not (a search). Declared, the result names the group
            disadvantaged by a higher or lower bar; ``None`` names only which
            group faced the higher bar.
        selected_value: The decision value meaning selected.
        success_value: The outcome value meaning success.
        n_bands: Score bands for the guarded comparisons.
        near_threshold_share: With a threshold, the share of rows (closest to
            it) that the guarded comparisons use.
        adjustment: ``"within_band_linear"`` compares the groups at the same
            score inside each band; ``"none"`` compares band means.
        min_per_band: Rows of each group a band needs to enter a comparison.
        min_group_size: Selected rows (with an outcome) a group needs.
        alpha: Level for the corrected p-values.
        confidence_level: Level of every interval.

    Returns:
        A dict with ``status`` (``measured`` or ``could_not_check`` with
        ``reason``), ``scope``, ``caveats`` and ``limits`` (always),
        ``selection_is_favourable`` and its basis, counts, ``score_given``,
        ``threshold``, the banding settings, ``attributes`` (per attribute:
        ``reference_group``, ``reference_basis``, ``groups`` with selection
        and success rates and Wilson intervals, ``groups_below_minimum``,
        ``comparisons``), ``comparisons`` (every comparison of every
        attribute, each with ``naive``, ``risk_distribution``,
        ``success_at_equal_score``, ``selection_at_equal_score`` and ``bar``
        with ``reading`` (one of ``BAR_READINGS``), ``higher_bar_group``,
        ``disadvantaged_group``, ``evidence`` and ``plain``),
        ``corrections`` (method and family size per family) and
        ``statement``.

    Raises:
        ValueError: on an unknown ``adjustment``, ``n_bands`` below 1, a
            ``near_threshold_share`` outside (0, 1], an ``alpha`` or
            ``confidence_level`` that is not a number strictly between 0 and 1
            (``ConfigurationError``), or inputs of different lengths.
    """
    from ._statistics import (
        newcombe_difference_ci,
        validate_alpha,
        validate_confidence_level,
        welch_mean_difference_ci,
        wilson_score_interval,
    )

    if adjustment not in OUTCOME_TEST_ADJUSTMENTS:
        raise ValueError(f"adjustment must be one of {OUTCOME_TEST_ADJUSTMENTS}")
    if int(n_bands) < 1:
        raise ValueError("n_bands must be at least 1")
    if not (0.0 < float(near_threshold_share) <= 1.0):
        raise ValueError("near_threshold_share must be in (0, 1]")
    confidence_level = validate_confidence_level(confidence_level)
    # alpha=NaN made every corrected comparison no_gap_shown ("ap < nan" is
    # False), so a planted higher bar was published as "No different bar was
    # shown at equal score" (P2 audit, 2026-11-29).
    alpha = validate_alpha(alpha, fn="outcome_test")
    adj = "linear" if adjustment == "within_band_linear" else "none"
    attrs = _as_attributes(group)
    d, d_err = _coded(decision, selected_value, "decision")
    o, o_err = _coded(outcome, success_value, "outcome") if d_err is None else (None, None)
    s: Optional[np.ndarray] = None
    if score is not None:
        s = pd.to_numeric(
            pd.Series(list(score) if not isinstance(score, pd.Series) else score.to_numpy()),
            errors="coerce",
        ).to_numpy(dtype=float)
    lengths = {len(v) for v in attrs.values()}
    if d is not None:
        lengths.add(len(d))
    if o is not None:
        lengths.add(len(o))
    if s is not None:
        lengths.add(len(s))
    if len(lengths) > 1:
        raise ValueError("decision, outcome, group and score must have the same length")

    sel_basis = (
        "declared"
        if selection_is_favourable is not None
        else "not declared: the higher-bar group is named, the disadvantaged one is not"
    )
    base: Dict[str, Any] = {
        "test": "outcome_test",
        "route": "A: outcome test with an infra-marginality guard at equal score",
        "scope": SCOPE,
        "caveats": list(CAVEATS),
        "limits": list(LIMITS),
        "selection_is_favourable": selection_is_favourable,
        "selection_basis": sel_basis,
        "score_given": s is not None,
        "threshold": None if threshold is None else float(threshold),
        "n_bands": int(n_bands),
        "near_threshold_share": float(near_threshold_share) if threshold is not None else None,
        "adjustment": adjustment,
        "alpha": alpha,
        "confidence_level": confidence_level,
    }
    if d_err or o_err:
        out = dict(base)
        out.update(
            {
                "status": COULD_NOT_CHECK,
                "reason": d_err or o_err,
                "attributes": {},
                "comparisons": [],
            }
        )
        return out
    assert d is not None and o is not None

    selected = d == 1.0
    has_out = selected & np.isfinite(o)
    comparisons: List[Dict[str, Any]] = []
    attributes: Dict[str, Any] = {}
    for attr, col in attrs.items():
        g_ser = _group_strings(col)
        known = g_ser.notna().to_numpy()
        g = np.array([str(v) if k else "" for v, k in zip(g_ser.tolist(), known)], dtype=object)
        decided = known & np.isfinite(d)
        n_sel_out = pd.Series(g[has_out & known]).value_counts()
        groups_info: Dict[str, Any] = {}
        for grp in sorted(set(g[decided].tolist())):
            m = decided & (g == grp)
            ms = has_out & (g == grp)
            n_d, n_s, n_ok = int(m.sum()), int((m & selected).sum()), int(o[ms].sum())
            wil = wilson_score_interval(n_ok, int(ms.sum()), confidence_level) if ms.any() else None
            groups_info[grp] = {
                "n": n_d,
                "n_selected": n_s,
                "selection_rate": (n_s / n_d) if n_d else None,
                "n_selected_with_outcome": int(ms.sum()),
                "n_success": n_ok,
                "success_rate": {
                    "value": (n_ok / int(ms.sum())) if ms.any() else None,
                    "ci": (
                        [float(wil.lower_bound), float(wil.upper_bound)]
                        if wil is not None and np.isfinite(wil.lower_bound)
                        else None
                    ),
                    "ci_method": "wilson",
                },
            }
        big = n_sel_out[n_sel_out >= min_group_size]
        small = [
            {"group": str(k), "n_selected_with_outcome": int(v)}
            for k, v in n_sel_out.items()
            if v < min_group_size
        ]
        ref_req = reference.get(attr) if isinstance(reference, Mapping) else reference
        block: Dict[str, Any] = {"groups": groups_info, "groups_below_minimum": small}
        if ref_req is not None:
            ref = str(ref_req)
            if ref not in big.index:
                block.update(
                    {
                        "status": COULD_NOT_CHECK,
                        "reason": f"the declared reference group {ref!r} has fewer than "
                        f"{min_group_size} selected rows with an outcome",
                        "reference_group": ref,
                        "reference_basis": "declared",
                        "comparisons": [],
                    }
                )
                attributes[attr] = block
                continue
            ref_basis = "declared"
        else:
            if len(big) == 0:
                block.update(
                    {
                        "status": COULD_NOT_CHECK,
                        "reason": f"no group has {min_group_size} or more selected rows "
                        "with an outcome",
                        "reference_group": None,
                        "reference_basis": None,
                        "comparisons": [],
                    }
                )
                attributes[attr] = block
                continue
            sizes = pd.Series({k: groups_info[k]["n"] for k in big.index})
            ref = str(sizes.idxmax())
            ref_basis = "assumed: the largest group"
        focal = [str(k) for k in big.index if str(k) != ref]
        block.update({"reference_group": ref, "reference_basis": ref_basis})
        attr_comps: List[Dict[str, Any]] = []
        for grp in sorted(focal):
            mf, mr = has_out & (g == grp), has_out & (g == ref)
            xf, nf = int(o[mf].sum()), int(mf.sum())
            xr, nr = int(o[mr].sum()), int(mr.sum())
            nc = newcombe_difference_ci(xf, nf, xr, nr, confidence_level)
            naive = {
                "success_rate_group": xf / nf,
                "success_rate_reference": xr / nr,
                "n_group": nf,
                "n_reference": nr,
                "difference": {
                    "value": float(nc.point_estimate),
                    "ci": [float(nc.lower_bound), float(nc.upper_bound)],
                    "method": "newcombe_hybrid_score",
                },
                "pvalue": nc.metadata.get("p_value"),
            }
            comp: Dict[str, Any] = {
                "attribute": attr,
                "group": grp,
                "reference_group": ref,
                "naive": naive,
                "risk_distribution": None,
                "success_at_equal_score": None,
                "selection_at_equal_score": None,
            }
            if s is not None:
                fin = np.isfinite(s)
                sf, sr = s[mf & fin], s[mr & fin]
                diff, lo, hi = welch_mean_difference_ci(sf, sr, confidence_level)
                comp["risk_distribution"] = {
                    "mean_score_selected_group": float(np.mean(sf)) if len(sf) else None,
                    "mean_score_selected_reference": float(np.mean(sr)) if len(sr) else None,
                    "difference": None if not np.isfinite(diff) else float(diff),
                    "ci": [float(lo), float(hi)] if np.isfinite(lo) and np.isfinite(hi) else None,
                    "ci_method": "welch",
                    "reading": (
                        "The selected of the two groups sit at different scores on "
                        "average; their success rates would differ at an equal bar."
                        if np.isfinite(lo) and (lo > 0 or hi < 0)
                        else "The selected of the two groups were not shown to sit at "
                        "different scores on average."
                    ),
                }
                rows_s = has_out & fin & known
                comp["success_at_equal_score"] = _guarded(
                    o[rows_s],
                    s[rows_s],
                    g[rows_s],
                    grp,
                    ref,
                    threshold=threshold,
                    share=float(near_threshold_share),
                    n_bands=int(n_bands),
                    adjust=adj,
                    min_per_band=int(min_per_band),
                    confidence_level=confidence_level,
                    rows="selected rows",
                )
                rows_d = decided & fin
                comp["selection_at_equal_score"] = _guarded(
                    d[rows_d],
                    s[rows_d],
                    g[rows_d],
                    grp,
                    ref,
                    threshold=threshold,
                    share=float(near_threshold_share),
                    n_bands=int(n_bands),
                    adjust=adj,
                    min_per_band=int(min_per_band),
                    confidence_level=confidence_level,
                    rows="decided rows",
                )
            attr_comps.append(comp)
        block["status"] = "measured"
        block["comparisons"] = attr_comps
        attributes[attr] = block
        comparisons.extend(attr_comps)

    corrections: Dict[str, Any] = {}
    # Two families. The naive comparisons are one; the two comparisons at equal
    # score (success of the selected, selection rate) are the other, corrected
    # TOGETHER, because the bar reading names a group when EITHER shows a gap:
    # corrected apart, two tests at alpha would raise a false bar about twice
    # as often as alpha.
    families = {
        "naive": [c["naive"] for c in comparisons],
        "at_equal_score": [
            c[k]
            for c in comparisons
            for k in ("success_at_equal_score", "selection_at_equal_score")
            if c[k] is not None
        ],
    }
    for fam, members in families.items():
        tested = [m for m in members if m.get("pvalue") is not None]
        for m, ap in zip(tested, _bh_adjust([m["pvalue"] for m in tested])):
            m["adjusted_pvalue"] = ap
            m["state"] = GAP_SHOWN if (ap is not None and ap < alpha) else NO_GAP_SHOWN
        for m in members:
            m.setdefault("adjusted_pvalue", None)
            m.setdefault("state", COULD_NOT_CHECK)
        corrections[fam] = {"method": "benjamini_hochberg", "family_size": len(tested)}

    for c in comparisons:
        c["bar"] = _bar(c, selection_is_favourable)

    measured = bool(comparisons)
    out = dict(base)
    out.update(
        {
            "status": "measured" if measured else COULD_NOT_CHECK,
            "reason": None
            if measured
            else "no attribute had two groups with enough selected rows with an outcome",
            "n_rows": int(len(d)),
            "n_selected": int(selected.sum()),
            "n_selected_with_outcome": int(has_out.sum()),
            "n_selected_without_outcome": int((selected & ~np.isfinite(o)).sum()),
            "attributes": attributes,
            "comparisons": comparisons,
            "corrections": corrections,
            "statement": _statement(comparisons, s is not None),
        }
    )
    return out


def _higher_bar_from(name: str, part: Optional[Dict[str, Any]], c: Dict[str, Any]) -> Optional[str]:
    if not part or part.get("state") != GAP_SHOWN or part.get("value") in (None, 0):
        return None
    v = float(part["value"])
    if name == "success_at_equal_score":
        return c["group"] if v > 0 else c["reference_group"]
    return c["reference_group"] if v > 0 else c["group"]


def _bar(c: Dict[str, Any], favourable: Optional[bool]) -> Dict[str, Any]:
    grp, ref = c["group"], c["reference_group"]
    naive = c["naive"]
    naive_higher = None
    if naive.get("state") == GAP_SHOWN:
        naive_higher = grp if naive["difference"]["value"] > 0 else ref
    if c["success_at_equal_score"] is None:
        plain = (
            "No score was given, so a success-rate gap among the selected cannot be told "
            "apart from different risk distributions (infra-marginality). "
        )
        if naive_higher:
            plain += (
                f"Read naively, '{naive_higher}' faced the higher bar; that reading is not "
                "evidence of a different bar."
            )
        else:
            plain += "The naive comparison did not show a gap either."
        return {
            "reading": "not_identified_without_score",
            "higher_bar_group": None,
            "disadvantaged_group": None,
            "naive_higher_bar_group": naive_higher,
            "evidence": [],
            "plain": plain,
        }
    evidence: List[Dict[str, Any]] = []
    for name in ("success_at_equal_score", "selection_at_equal_score"):
        hb = _higher_bar_from(name, c[name], c)
        if hb is not None:
            evidence.append({"comparison": name, "higher_bar_group": hb})
    checked = [
        c[n]["state"] != COULD_NOT_CHECK
        for n in ("success_at_equal_score", "selection_at_equal_score")
    ]
    groups = {e["higher_bar_group"] for e in evidence}
    higher: Optional[str] = None
    if len(groups) == 2:
        reading = "conflicting"
        plain = (
            "The two comparisons at equal score point at different groups: the success "
            "of the selected says one group faced the higher bar, the selection rate says "
            "the other. No group is named."
        )
    elif len(groups) == 1:
        reading = "different_bar_shown"
        higher = next(iter(groups))
        which = " and ".join(e["comparison"].replace("_", " ") for e in evidence)
        plain = f"At equal score, '{higher}' faced the higher bar (shown by {which})."
    elif not any(checked):
        reading = "could_not_check"
        plain = "The groups never meet at equal score in enough rows to compare them there."
    elif not all(checked):
        # ONE COMPARISON AT EQUAL SCORE WAS NOT RUN, so "neither shows a different
        # bar" claimed a check that did not happen (P2 audit, 2026-11-29: with 52
        # and 38 selected rows the success comparison was could_not_check while the
        # selection comparison showed no gap, and the text said neither the naive
        # comparison nor the comparisons at equal score showed a different bar).
        # The reading is the one the comparison that ran supports; the text names
        # the comparison that did not run.
        ran, missed = (
            ("selection rate", "success of the selected")
            if not checked[0]
            else ("success of the selected", "selection rate")
        )
        tail = (
            f"the {missed} could not be compared at equal score, so it neither shows nor "
            "rules out a different bar."
        )
        if naive_higher:
            reading = "naive_gap_not_seen_at_equal_score"
            plain = (
                f"The naive comparison has '{naive_higher}' facing the higher bar, but at "
                f"equal score the {ran} does not differ; {tail}"
            )
        else:
            reading = "no_different_bar_shown"
            plain = f"At equal score the {ran} shows no different bar; {tail}"
    elif naive_higher:
        reading = "naive_gap_not_seen_at_equal_score"
        plain = (
            f"The naive comparison has '{naive_higher}' facing the higher bar, but at equal "
            "score neither the success of the selected nor the selection rate differs: the "
            "naive gap is consistent with different risk distributions (infra-marginality) "
            "and is not evidence of a different bar."
        )
    else:
        reading = "no_different_bar_shown"
        plain = (
            "Neither the naive comparison nor the comparisons at equal score show a different bar."
        )
    disadvantaged: Optional[str] = None
    if higher is not None and favourable is not None:
        disadvantaged = higher if favourable else (ref if higher == grp else grp)
        plain += (
            f" Being selected is declared {'favourable' if favourable else 'adverse'}, so "
            f"'{disadvantaged}' is the group disadvantaged by it."
        )
    return {
        "reading": reading,
        "higher_bar_group": higher,
        "disadvantaged_group": disadvantaged,
        "naive_higher_bar_group": naive_higher,
        "evidence": evidence,
        "not_compared_at_equal_score": [
            n
            for n, ok in zip(("success_at_equal_score", "selection_at_equal_score"), checked)
            if not ok
        ],
        "plain": plain,
    }


def _statement(comps: List[Dict[str, Any]], scored: bool) -> str:
    if not comps:
        return "Nothing could be compared."
    shown = [c for c in comps if c["bar"]["reading"] == "different_bar_shown"]
    infra = [c for c in comps if c["bar"]["reading"] == "naive_gap_not_seen_at_equal_score"]
    if not scored:
        return (
            "Without the score the decisions were made with, an outcome test cannot tell a "
            "different bar from different risk distributions; the naive comparison is "
            "reported, not read as evidence."
        )
    parts = []
    if shown:
        parts.append(
            "A different bar at equal score: "
            + "; ".join(
                f"{c['attribute']}: '{c['bar']['higher_bar_group']}' faced the higher bar"
                for c in shown
            )
            + "."
        )
    if infra:
        parts.append(
            f"{len(infra)} naive success-rate gap(s) did not hold at equal score "
            "(infra-marginality), and are not evidence of a different bar."
        )
    if not parts:
        parts.append("No different bar was shown at equal score.")
    partial = [c for c in comps if len(c["bar"].get("not_compared_at_equal_score") or ()) == 1]
    if partial:
        parts.append(
            f"In {len(partial)} comparison(s) one of the two comparisons at equal score "
            "could not be run, and says nothing either way."
        )
    return " ".join(parts)
