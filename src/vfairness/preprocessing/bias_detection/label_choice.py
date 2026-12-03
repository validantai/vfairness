"""Label choice: test the training label against a second measure (G-13).

A model can be well calibrated to its label and still be unfair when the label
is the wrong target. The health-risk algorithm studied by Obermeyer et al.
(2019) predicted future health COST; at equal score, Black patients were
sicker than white patients, because less money had been spent on them at the
same level of need. No parity metric computed on the cost label could show
that: the label itself was the problem.

:func:`label_choice_test` is their design. Rows are put into bands of the
score (deciles by default). Within each band, the mean of a SECOND measure of
the construct the label stands for (number of chronic conditions beside cost,
actual loss beside default, conviction beside arrest) is compared across
groups. If the label measured the construct in the same way for every group,
people with the same score would fare the same on the second measure. A gap
at equal score says the label, and so the score, means something different
for one group.

Two refinements on the paper's plot, both stated in the result:

* Within a band, the groups can still sit at different scores (a decile has
  width). The default ``adjustment="within_bin_linear"`` compares the groups
  at the same score inside each band (one slope shared by both groups), so a
  plain score difference between the groups is not reported as a gap. Without
  it the false-alarm rate grows with n (measured in the planted benchmark).
* Each compared group gets one pooled gap, weighted by band size, with a
  bootstrap interval (``bootstrap_ci``) and a p-value corrected across groups
  with Benjamini-Hochberg.

What it cannot do: it reads the second measure as given. If the second
measure is itself recorded differently for one group, the gap is partly that.
A real difference between the groups on the construct is NOT a gap here
(groups may differ in the measure overall; the test compares them at equal
score). Without a second measure it returns ``could_not_check``: the name of
the label alone (the prompt in ``detect_specification_bias``) proves nothing.

References:
    - Obermeyer, Z., Powers, B., Vogeli, C., Mullainathan, S. (2019).
      Dissecting racial bias in an algorithm used to manage the health of
      populations. Science 366(6464): 447-453.
    - Jacobs, A. Z., Wallach, H. (2021). Measurement and fairness. FAccT 2021.
    - Mhasawade, V., D'Amour, A., Pfohl, S. R. (2024). A causal perspective
      on label bias. FAccT 2024. doi:10.1145/3630106.3658972.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..._favourable import ABSENCE_SPELLINGS
from ...evaluation.vfairness_metrics._banded import (
    _banded_gap,
    _bh_adjust,
    _pooled_value,
    _score_bands,
)

#: Adjustment names, as the caller passes them.
LABEL_CHOICE_ADJUSTMENTS = ("within_bin_linear", "none")

#: Per-comparison states.
GAP_SHOWN = "gap_shown"
NO_GAP_SHOWN = "no_gap_shown"
COULD_NOT_CHECK = "could_not_check"

LIMITS = [
    "The second measure is read as given: if it is recorded differently for one "
    "group, the gap is partly that.",
    "A gap at equal score says the label (and so the score) means something "
    "different for that group on this measure; it does not say which column is "
    "the right target, and it does not by itself say how decisions should change.",
    "Groups that differ on the construct overall are not a finding here; only a "
    "difference at the same score is.",
    "No gap shown is not proof that the label is a good target: the second "
    "measure may share the label's defect, and a small gap may be below what "
    "this sample can detect.",
]


def _unavailable(reason: str, **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "status": COULD_NOT_CHECK,
        "reason": reason,
        "comparisons": [],
        "limits": list(LIMITS),
    }
    out.update(extra)
    return out


def _group_text(col: pd.Series) -> pd.Series:
    text = col.astype("string").str.strip()
    absent = col.isna() | text.str.lower().isin(ABSENCE_SPELLINGS).fillna(False)
    return text.where(~absent, other=pd.NA)


def _fmt(x: float) -> str:
    return f"{x:.3g}"


def label_choice_test(
    df: pd.DataFrame,
    *,
    score: str,
    protected_attribute: str,
    construct_measure: Optional[str],
    n_bins: int = 10,
    higher_is_worse: Optional[bool] = None,
    reference_group: Optional[Any] = None,
    label: Optional[str] = None,
    adjustment: str = "within_bin_linear",
    min_per_bin: int = 10,
    min_group_size: int = 30,
    alpha: float = 0.05,
    confidence_level: float = 0.95,
    n_bootstrap: int = 999,
    random_state: Optional[int] = 0,
) -> Dict[str, Any]:
    """At equal score, do the groups fare the same on a second measure?

    The Obermeyer et al. (2019) test of the label choice: within bands of the
    score, the mean of a second measure of the construct is compared between
    each group and a reference group.

    Args:
        df: One row per person or case.
        score: The model's score column (numeric). The label it was trained
            on is not needed; name it in ``label`` to have it refused as the
            second measure.
        protected_attribute: The group column.
        construct_measure: A second measure of what the label stands for
            (numeric or 0/1), recorded for the same rows. ``None`` returns
            ``could_not_check``: nothing can be tested without one.
        n_bins: Score bands (pooled quantiles; a score with this many or
            fewer distinct values is banded by value).
        higher_is_worse: Whether a higher value of the second measure is
            worse for the person (more illness, more loss). Declared, it lets
            the result say which group does worse; ``None`` reports higher or
            lower only.
        reference_group: The group the others are compared with; defaults to
            the largest, and ``reference_basis`` says so.
        label: The training label's column, refused as the second measure.
        adjustment: ``"within_bin_linear"`` (default) compares the groups at
            the same score inside each band; ``"none"`` compares band means.
        min_per_bin: A band enters a comparison only with this many rows of
            each of the two groups.
        min_group_size: Groups with fewer rows are listed, not compared.
        alpha: Level for the corrected p-values.
        confidence_level: Level of the bootstrap interval.
        n_bootstrap: Bootstrap resamples for the pooled gap's interval.
        random_state: Seed of the bootstrap.

    Returns:
        A dict with ``status`` (``measured`` or ``could_not_check`` with
        ``reason``), the columns, ``higher_is_worse`` and ``direction_basis``,
        ``binning`` (method, bands requested and made, score ranges),
        ``adjustment``, ``reference_group`` and ``reference_basis``, ``groups``
        (n and the overall mean of the second measure, for context only),
        ``comparisons`` (per group: ``per_bin`` rows, ``bins_used``,
        ``bins_dropped``, ``share_of_rows_in_used_bins``, ``pooled_gap``
        with value, bootstrap interval and standard error, ``pvalue``,
        ``adjusted_pvalue``, ``state`` ``gap_shown`` / ``no_gap_shown`` /
        ``could_not_check``, ``direction`` higher or lower, ``worse_off``
        when ``higher_is_worse`` is declared, ``plain``), ``correction``,
        ``family_size``, ``groups_below_minimum``, ``n_rows_used``,
        ``n_rows_dropped``, ``statement`` and ``limits``.

    Raises:
        ValueError: on an unknown ``adjustment`` or a non-positive ``n_bins``.
    """
    from ...evaluation.vfairness_metrics._statistics import (
        bootstrap_ci,
        validate_alpha,
        validate_confidence_level,
    )

    if adjustment not in LABEL_CHOICE_ADJUSTMENTS:
        raise ValueError(f"adjustment must be one of {LABEL_CHOICE_ADJUSTMENTS}")
    if int(n_bins) < 1:
        raise ValueError("n_bins must be at least 1")
    confidence_level = validate_confidence_level(confidence_level)
    # A NaN, zero or negative alpha read every gap as not shown (p < NaN is
    # False), and alpha 2 read a gap on null data as shown (P2 audit).
    alpha = validate_alpha(alpha, fn="label_choice_test")
    base: Dict[str, Any] = {
        "score_column": score,
        "construct_measure": construct_measure,
        "protected_attribute": protected_attribute,
        "label_column": label,
        "higher_is_worse": higher_is_worse,
        "direction_basis": (
            "declared" if higher_is_worse is not None else "not declared: higher or lower only"
        ),
        "adjustment": adjustment,
        "test": "label_choice_at_equal_score",
    }
    if construct_measure is None:
        return _unavailable(
            "No second measure of the construct was named. The test compares groups "
            "at equal score on a second measure (for example health conditions beside "
            "cost, actual loss beside default, conviction beside arrest); the label's "
            "name alone proves nothing.",
            **base,
        )
    for role, col in (
        ("score", score),
        ("protected_attribute", protected_attribute),
        ("construct_measure", construct_measure),
    ):
        if col not in df.columns:
            return _unavailable(f"{role} column {col!r} is not in the frame.", **base)
    if construct_measure == score:
        return _unavailable("The second measure is the score itself.", **base)
    if label is not None and construct_measure == label:
        return _unavailable(
            "The second measure is the training label; it must be a different "
            "measure of the same construct.",
            **base,
        )

    s_all = pd.to_numeric(df[score], errors="coerce")
    raw_y = df[construct_measure]
    if raw_y.dtype == bool:
        raw_y = raw_y.astype(float)
    y_all = pd.to_numeric(raw_y, errors="coerce")
    g_all = _group_text(df[protected_attribute])
    recorded_y = raw_y.notna()
    if recorded_y.any() and float(y_all[recorded_y].notna().mean()) < 0.95:
        return _unavailable(
            f"The second measure {construct_measure!r} is not numeric "
            f"({float(y_all[recorded_y].notna().mean()):.0%} of its recorded values read "
            "as numbers). Encode it as a number or as 0/1.",
            **base,
        )
    keep = s_all.notna() & np.isfinite(s_all) & y_all.notna() & g_all.notna()
    n_dropped = int((~keep).sum())
    s = s_all[keep].to_numpy(dtype=float)
    y = y_all[keep].to_numpy(dtype=float)
    g = g_all[keep].astype(str).to_numpy()
    if len(s) == 0:
        return _unavailable("No row holds a score, a group and the second measure.", **base)
    binary = bool(set(np.unique(y).tolist()) <= {0.0, 1.0})
    counts = pd.Series(g).value_counts()
    small = [{"group": str(k), "n": int(v)} for k, v in counts.items() if v < min_group_size]
    big = counts[counts >= min_group_size]
    if reference_group is not None:
        ref = str(reference_group)
        if ref not in big.index:
            return _unavailable(
                f"The declared reference group {ref!r} has fewer than {min_group_size} rows "
                "with a score and the second measure.",
                **base,
                groups_below_minimum=small,
            )
        ref_basis = "declared"
    else:
        if len(big) == 0:
            return _unavailable(
                f"No group has {min_group_size} or more rows.", **base, groups_below_minimum=small
            )
        ref = str(big.idxmax())
        ref_basis = "assumed: the largest group"
    focal_groups = [str(k) for k in big.index if str(k) != ref]
    if not focal_groups:
        return _unavailable(
            f"Only one group has {min_group_size} or more rows; there is nothing to compare.",
            **base,
            groups_below_minimum=small,
            reference_group=ref,
        )

    band, ranges, method = _score_bands(s, int(n_bins))
    adj = "linear" if adjustment == "within_bin_linear" else "none"
    k = len(ranges)
    is_ref = g == ref
    comparisons: List[Dict[str, Any]] = []
    for grp in focal_groups:
        is_f = g == grp
        res = _banded_gap(
            y,
            s,
            band,
            is_f,
            is_ref,
            ranges,
            adjust=adj,
            min_per_band=int(min_per_bin),
            binary=binary,
            confidence_level=confidence_level,
        )
        entry: Dict[str, Any] = {
            "group": grp,
            "reference_group": ref,
            "n_group": int(is_f.sum()),
            "n_reference": int(is_ref.sum()),
            "per_bin": res["per_band"],
            "bins_used": res["bands_used"],
            "bins_dropped": res["bands_dropped"],
            "share_of_rows_in_used_bins": res["share_of_rows_in_used_bands"],
        }
        if res["value"] is None or res["pvalue"] is None:
            entry.update(
                {
                    "pooled_gap": None,
                    "pvalue": None,
                    "state": COULD_NOT_CHECK,
                    "reason": (
                        f"No score band holds {min_per_bin} or more rows of both "
                        f"'{grp}' and '{ref}', so the groups never meet at equal score."
                    ),
                }
            )
            comparisons.append(entry)
            continue
        idx = np.flatnonzero(is_f | is_ref)
        ci = None
        if n_bootstrap and n_bootstrap >= 10:

            def _stat(rows: np.ndarray) -> float:
                rows = rows.astype(int)
                return _pooled_value(
                    y[rows],
                    s[rows],
                    band[rows],
                    is_f[rows],
                    is_ref[rows],
                    k,
                    adjust=adj,
                    min_per_band=int(min_per_bin),
                    binary=binary,
                )

            boot = bootstrap_ci(
                idx,
                _stat,
                n_bootstrap=int(n_bootstrap),
                confidence_level=confidence_level,
                method="percentile",
                random_state=random_state,
            )
            if np.isfinite(boot.lower_bound) and np.isfinite(boot.upper_bound):
                ci = [float(boot.lower_bound), float(boot.upper_bound)]
        entry.update(
            {
                "pooled_gap": {
                    "value": float(res["value"]),
                    "ci": ci,
                    "ci_method": "bootstrap_percentile" if ci else None,
                    "se": res["se"],
                    "weights": "rows of the two groups per band",
                    "definition": f"mean of '{construct_measure}' for '{grp}' minus '{ref}' "
                    "at equal score",
                },
                "pvalue": res["pvalue"],
                "test": "normal test of the band-size-weighted gap",
            }
        )
        comparisons.append(entry)

    tested = [c for c in comparisons if c.get("pvalue") is not None]
    adjusted = _bh_adjust([c["pvalue"] for c in tested])
    for c, ap in zip(tested, adjusted):
        c["adjusted_pvalue"] = ap
        val = c["pooled_gap"]["value"]
        c["direction"] = "higher" if val > 0 else "lower" if val < 0 else "equal"
        shown = ap is not None and ap < alpha
        if shown:
            c["state"] = GAP_SHOWN
        elif ap is not None:
            c["state"] = NO_GAP_SHOWN
        else:
            c["state"] = COULD_NOT_CHECK
        worse: Optional[str] = None
        if shown and higher_is_worse is not None and val != 0:
            worse = c["group"] if (val > 0) == bool(higher_is_worse) else c["reference_group"]
        c["worse_off"] = worse
        c["plain"] = _plain(c, construct_measure, alpha, confidence_level, higher_is_worse)
    for c in comparisons:
        c.setdefault("adjusted_pvalue", None)
        c.setdefault("direction", None)
        c.setdefault("worse_off", None)
        c.setdefault("plain", c.get("reason"))

    measured = any(c["state"] != COULD_NOT_CHECK for c in comparisons)
    shown_groups = [c["group"] for c in comparisons if c["state"] == GAP_SHOWN]
    if not measured:
        statement = "No comparison could be made at equal score."
    elif shown_groups:
        statement = (
            f"At equal score, {', '.join(repr(x) for x in shown_groups)} "
            f"{'differs' if len(shown_groups) == 1 else 'differ'} from "
            f"'{ref}' on '{construct_measure}'. The label the score was built on measures "
            "this construct differently for these groups, or the score does."
        )
    else:
        statement = (
            f"At equal score, no group was shown to differ from '{ref}' on "
            f"'{construct_measure}'. That is not proof that the label is a good target."
        )
    out: Dict[str, Any] = dict(base)
    out.update(
        {
            "status": "measured" if measured else COULD_NOT_CHECK,
            "reason": None if measured else "No comparison could be made at equal score.",
            "binary_measure": binary,
            "binning": {
                "method": method,
                "n_bins_requested": int(n_bins),
                "n_bins": k,
                "ranges": ranges,
                "min_per_bin": int(min_per_bin),
            },
            "reference_group": ref,
            "reference_basis": ref_basis,
            "groups": {
                str(k_): {
                    "n": int(v),
                    "mean_measure": float(np.mean(y[g == str(k_)])),
                }
                for k_, v in counts.items()
            },
            "comparisons": comparisons,
            "correction": "benjamini_hochberg",
            "family_size": len(tested),
            "alpha": alpha,
            "confidence_level": confidence_level,
            "n_bootstrap": int(n_bootstrap or 0),
            "groups_below_minimum": small,
            "n_rows_used": int(len(s)),
            "n_rows_dropped": n_dropped,
            "statement": statement,
            "limits": list(LIMITS),
        }
    )
    return out


def _plain(
    c: Dict[str, Any],
    measure: str,
    alpha: float,
    confidence_level: float,
    higher_is_worse: Optional[bool],
) -> str:
    val = c["pooled_gap"]["value"]
    ci = c["pooled_gap"]["ci"]
    grp, ref = c["group"], c["reference_group"]
    ci_txt = f" ({confidence_level:.0%} interval {_fmt(ci[0])} to {_fmt(ci[1])})" if ci else ""
    word = "higher" if val > 0 else "lower"
    if c["state"] != GAP_SHOWN:
        return (
            f"At equal score, '{grp}' and '{ref}' were not shown to differ on '{measure}' "
            f"(gap {_fmt(val)}{ci_txt}, adjusted p {_fmt(c['adjusted_pvalue'])} at alpha "
            f"{alpha})."
        )
    text = (
        f"At equal score, '{grp}' is {_fmt(abs(val))} {word} than '{ref}' on '{measure}'{ci_txt}."
    )
    if c.get("worse_off"):
        text += (
            f" A higher value is declared worse, so at equal score group '{c['worse_off']}' "
            "does worse on the second measure."
        )
    elif higher_is_worse is None:
        text += " Whether higher is worse was not declared, so no group is named worse off."
    return text
