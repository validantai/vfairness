"""Selective labels: the labelled population against everyone decided on (G-16).

Outcomes are often recorded only for the cases an earlier decision let
through: repayment only for approved loans, performance only for hired
applicants. An audit on the labelled rows alone then measures the selected
population, not the one the system decides on, and the residual harm falls on
the group the earlier decision held back (Lakkaraju et al. 2017; Kallus and
Zhou 2018). When the earlier decision depends on the group and on something
related to the outcome, conditioning on it is conditioning on a common effect,
which creates an association between group and outcome among the selected
that need not exist in the population (Hernán, Hernández-Díaz and Robins
2004).

:func:`selection_diagnostics` reads data in which the outcome exists only for
the selected cases and reports, per protected attribute and group:

* the labelled share with its Wilson interval, and a test of whether it
  differs between the groups;
* the standardised difference of each feature between the labelled and the
  unlabelled rows within the group;
* a collider warning when selection depends on the group and on a feature
  that is related to the outcome among the labelled rows;
* worst-case bounds on the group's favourable rate over all decided cases,
  which need no assumption at all (Manski 1989): every unlabelled case
  unfavourable at one end, favourable at the other;
* an inverse-probability-of-selection weighted estimate of that rate from a
  logistic selection model, which is only as good as the assumption that the
  features explain who was selected (no unmeasured confounding of selection)
  and is labelled so.

The contraction design of Lakkaraju et al., which needs the identity of each
decision-maker and differing leniency, is not implemented.

References:
    Lakkaraju H, Kleinberg J, Leskovec J, Ludwig J, Mullainathan S (2017).
    The selective labels problem. KDD 2017.
    Kallus N, Zhou A (2018). Residual unfairness in fair machine learning from
    prejudiced data. ICML 2018.
    Coston A, Mishler A, Kennedy EH, Chouldechova A (2020). Counterfactual
    risk assessments, evaluation, and fairness. FAT* 2020.
    Hernán MA, Hernández-Díaz S, Robins JM (2004). A structural approach to
    selection bias. Epidemiology 15:615-625.
    Manski CF (1989). Anatomy of the selection problem. Journal of Human
    Resources 24:343-360.
    Austin PC (2009). Balance diagnostics for comparing the distribution of
    baseline covariates between treatment groups in propensity-score matched
    samples. Statistics in Medicine 28:3083-3107.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..._reference_shares import label_key as _label_key
from ...evaluation.vfairness_metrics._statistics import (
    benjamini_hochberg_correction,
    validate_confidence_level,
    validate_parameter,
    wilson_score_interval,
)
from ...evaluation.vfairness_metrics._statistics import (
    newcombe_difference_ci as _newcombe_difference_ci,
)

__all__ = ["selection_diagnostics", "SELECTION_IPW_ASSUMPTION"]

#: Said beside every weighted estimate.
SELECTION_IPW_ASSUMPTION = (
    "rests on no unmeasured confounding of selection: the features must explain who "
    "was selected, and every kind of case must have had some chance of selection; "
    "if the earlier decision used anything the data does not hold, this estimate is "
    "biased and only the worst-case bounds stand"
)

#: Austin (2009): an absolute standardised difference above 0.1 is imbalance.
DEFAULT_SMD_THRESHOLD = 0.1

_TRUTHY = {"1", "true", "yes", "y", "selected", "labelled", "labeled"}
_FALSY = {"0", "false", "no", "n", "not selected", "unselected", "unlabelled", "unlabeled"}


def _coerce_selected(series: pd.Series) -> Optional[pd.Series]:
    """0/1, True/False or a yes/no spelling, as booleans; None when unreadable."""
    s = series.dropna()
    if s.empty:
        return None
    if pd.api.types.is_bool_dtype(s) or set(pd.unique(s)) <= {0, 1, True, False}:
        return series.map(lambda v: None if pd.isna(v) else bool(v))
    text = series.map(lambda v: None if pd.isna(v) else str(v).strip().lower())
    known = set(text.dropna()) <= (_TRUTHY | _FALSY)
    if not known:
        return None
    return text.map(lambda v: None if v is None else v in _TRUTHY)


def _feature_matrix(
    df: pd.DataFrame, features: Sequence[str], max_levels: int
) -> tuple[pd.DataFrame, List[Dict[str, str]]]:
    """Numeric columns as they are, categoricals one-hot over their top levels."""
    cols: Dict[str, pd.Series] = {}
    skipped: List[Dict[str, str]] = []
    for f in features:
        s = df[f]
        if pd.api.types.is_bool_dtype(s):
            cols[f] = s.astype(float)
        elif pd.api.types.is_numeric_dtype(s):
            cols[f] = s.astype(float)
        else:
            levels = s.astype("string").value_counts()
            if len(levels) < 2:
                skipped.append({"column": f, "reason": "fewer than two levels"})
                continue
            for lev in levels.index[:max_levels]:
                cols[f"{f}={lev}"] = (s.astype("string") == lev).astype(float)
            if len(levels) > max_levels:
                skipped.append(
                    {
                        "column": f,
                        "reason": f"{len(levels)} levels; the {max_levels} most common are used",
                    }
                )
    return pd.DataFrame(cols, index=df.index), skipped


def _smd(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
    diff = float(np.mean(a) - np.mean(b))
    if pooled <= 0:
        return 0.0 if diff == 0 else None
    return diff / float(pooled)


def _association_p(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Two-sided p of a Spearman association; None when either side is constant."""
    from scipy.stats import spearmanr

    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = float(spearmanr(x, y).pvalue)
    return p if np.isfinite(p) else None


def _bh(pvals: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    keys = [k for k, p in pvals.items() if p is not None]
    out: Dict[str, Optional[float]] = {k: None for k in pvals}
    if not keys:
        return out
    res = benjamini_hochberg_correction(np.array([pvals[k] for k in keys], dtype=float))
    for k, adj in zip(keys, res.adjusted_p_values):
        out[k] = float(adj)
    return out


def _ipw_rates(
    X: np.ndarray,
    sel: np.ndarray,
    fav: np.ndarray,
    groups: np.ndarray,
    labels: List[Any],
    clip: float,
) -> Dict[Any, Optional[float]]:
    """Hájek estimate of each group's favourable rate over all rows."""
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=2000)
    model.fit(X, sel.astype(int))
    pi = np.clip(model.predict_proba(X)[:, 1], clip, 1.0)
    w = np.where(sel, 1.0 / pi, 0.0)
    out: Dict[Any, Optional[float]] = {}
    for g in labels:
        m = (groups == g) & sel
        denom = float(w[m].sum())
        out[g] = float((w[m] * fav[m]).sum() / denom) if denom > 0 else None
    return out


def selection_diagnostics(
    df: pd.DataFrame,
    *,
    protected_attributes: Sequence[str],
    selected: Optional[str],
    outcome: str,
    features: Optional[Sequence[str]] = None,
    favourable_values: Optional[Dict[str, Any]] = None,
    missing_outcome_means_unselected: bool = False,
    reference_groups: Optional[Dict[str, Any]] = None,
    alpha: float = 0.05,
    confidence_level: float = 0.95,
    smd_threshold: float = DEFAULT_SMD_THRESHOLD,
    n_bootstrap: int = 200,
    ipw_clip: float = 0.01,
    max_levels: int = 20,
    min_group_size: int = 30,
    random_state: Optional[int] = 0,
) -> Dict[str, Any]:
    """Compare the labelled cases with everyone decided on, and bound what selection hides.

    Args:
        df: Every case decided on, selected or not.
        protected_attributes: Attributes to read per group.
        selected: Column marking the cases whose outcome was observed (0/1,
            True/False or yes/no). None only with
            ``missing_outcome_means_unselected=True``.
        outcome: The outcome column, recorded for selected cases.
        features: Columns the earlier decision may have used. Default: every
            column other than the attributes, the outcome and ``selected``.
        favourable_values: ``{outcome: value}``; without it a 0/1 outcome
            reads 1 as favourable and says so.
        missing_outcome_means_unselected: Read a missing outcome as "not
            selected" when no selection column exists. Only when the user has
            confirmed that this is what the gap means.
        reference_groups: Per attribute, the group differences are taken
            against; default the group with the highest labelled favourable
            rate. A declared group is matched by value (1 is the float code
            1.0). A declared group that is not a group of the attribute, has no
            labelled row or is below ``min_group_size`` is not compared and not
            replaced: the attribute is could_not_check, saying which.
        alpha: Level of the tests behind the collider warning (each family
            corrected by Benjamini-Hochberg).
        confidence_level: Level of every interval.
        smd_threshold: Absolute standardised difference read as imbalance.
        n_bootstrap: Resamples of the weighted estimate's interval (the
            selection model is refitted on each).
        ipw_clip: Smallest selection probability a weight may use.
        max_levels: Most levels of a categorical feature that are used.
        min_group_size: Groups with fewer rows are reported but get no
            estimate.
        random_state: Seed of the bootstrap.

    Returns:
        ``status`` (``measured``, or ``could_not_check`` when no attribute has a
        group difference to read, with the reason), ``reason``,
        ``outcome``, ``selected_column``, ``selection_basis`` (``declared
        column`` or ``missing outcome read as not selected``),
        ``favourable_value``, ``direction_basis``, ``n_rows``,
        ``n_selected``, ``n_selected_without_outcome``, ``features_used``,
        ``features_skipped``, ``attributes`` (per attribute:
        ``reference_group``, ``reference_basis``, ``selection_by_group``
        test, ``groups`` with ``n``, ``n_labelled``, ``labelled_share``
        {value, ci}, ``labelled_rate`` {value, ci}, ``bounds`` {lower, upper,
        lower_ci, upper_ci}, ``weighted_estimate`` {value, ci, assumption},
        ``feature_balance`` [{feature, smd, imbalanced}], ``below_minimum``;
        ``differences`` against the reference with labelled, bounds and
        weighted readings; ``status`` and ``reason``, could_not_check with the
        groups the floor withheld when no difference was read;
        ``collider`` {warning, selection_depends_on_group,
        outcome_related_features_driving_selection, reason}),
        ``selection_model`` (min probability, share below 0.05, clip),
        ``statement`` and ``limits``.

    Raises:
        ConfigurationError: on a confidence level or alpha outside (0, 1), an
            ``smd_threshold`` that is not a positive finite number, an
            ``ipw_clip`` outside (0, 1), or a ``min_group_size`` that is not a
            finite number of at least 0.
    """
    confidence_level = validate_confidence_level(confidence_level)
    alpha = validate_confidence_level(alpha, "alpha")
    # A NaN threshold read every standardised difference as balanced (|d| > NaN
    # is False), and a clip above 1 flattened every weight to 1 (P2 audit).
    smd_threshold = validate_parameter(
        smd_threshold, "smd_threshold", high=None, fn="selection_diagnostics"
    )
    ipw_clip = validate_parameter(ipw_clip, "ipw_clip", fn="selection_diagnostics")
    # A NaN floor failed every `n >= min_group_size`, so no group was compared and
    # no reference chosen, under status measured (G2 consolidation, 2026-12-01).
    validate_parameter(
        min_group_size,
        "min_group_size",
        low=0.0,
        high=None,
        low_inclusive=True,
        fn="selection_diagnostics",
    )
    attrs = [str(a) for a in protected_attributes]
    out: Dict[str, Any] = {
        "status": "could_not_check",
        "reason": None,
        "outcome": outcome,
        "selected_column": selected,
        "selection_basis": None,
        "favourable_value": None,
        "direction_basis": None,
        "n_rows": int(len(df)),
        "n_selected": None,
        "n_selected_without_outcome": None,
        "features_used": [],
        "features_skipped": [],
        "attributes": {},
        "selection_model": None,
        "confidence_level": confidence_level,
        "alpha": alpha,
        "statement": None,
        "limits": [
            "The worst-case bounds need no assumption and are wide by design; a finding "
            "on the labelled rows that the bounds do not exclude may be an artefact of "
            "selection.",
            "The weighted estimate " + SELECTION_IPW_ASSUMPTION + ".",
            "Selection that depends on the outcome itself cannot be seen in these data; "
            "the collider warning only covers features that are recorded for everyone.",
        ],
    }
    missing = [c for c in [outcome, *attrs] if c not in df.columns]
    if selected is not None and selected not in df.columns:
        missing.append(selected)
    if missing:
        out["reason"] = f"column(s) not in the frame: {missing}"
        return out
    if selected is not None:
        sel_s = _coerce_selected(df[selected])
        if sel_s is None:
            out["reason"] = (
                f"'{selected}' is not a 0/1, True/False or yes/no column, so who was "
                "selected cannot be read from it"
            )
            return out
        out["selection_basis"] = "declared column"
    elif missing_outcome_means_unselected:
        sel_s = df[outcome].notna()
        out["selection_basis"] = "missing outcome read as not selected (confirmed by the caller)"
    else:
        out["reason"] = (
            "no selection column was named; name one, or confirm that a missing outcome "
            "means the case was not selected (missing_outcome_means_unselected=True)"
        )
        return out
    known = sel_s.notna()
    sel = sel_s.fillna(False).astype(bool).to_numpy() & known.to_numpy()
    y = df[outcome]
    labelled = sel & y.notna().to_numpy()
    out["n_selected"] = int(sel.sum())
    out["n_selected_without_outcome"] = int((sel & y.isna().to_numpy()).sum())
    if labelled.sum() == 0:
        out["reason"] = "no selected row carries an outcome"
        return out
    if (~sel).sum() == 0:
        out["reason"] = (
            "every row is selected, so the unselected population is not in the data; "
            "add the cases that were not selected (for example rejected applicants)"
        )
        return out
    fav_map = dict(favourable_values or {})
    if outcome in fav_map:
        fav_value = fav_map[outcome]
        out["direction_basis"] = "declared"
    else:
        vals = set(pd.unique(y[labelled]))
        if vals <= {0, 1, True, False}:
            fav_value = 1
            out["direction_basis"] = "assumed: 1 is favourable"
        else:
            out["reason"] = (
                f"'{outcome}' is not a 0/1 column, so the favourable value must be declared "
                "in favourable_values"
            )
            return out
    out["favourable_value"] = fav_value
    fav = (y == fav_value).to_numpy() & labelled
    if not (y[labelled] == fav_value).any():
        out["reason"] = f"no labelled row carries the favourable value {fav_value!r}"
        return out

    # Rows counted: a known selection status and every attribute present.
    # A selected row without an outcome is left out of the rates (its outcome
    # is unknown for a different reason than selection) and counted above.
    base = known.to_numpy() & ~(sel & y.isna().to_numpy())
    feats = (
        [str(f) for f in features]
        if features is not None
        else [c for c in df.columns if c not in {outcome, selected, *attrs}]
    )
    feats = [f for f in feats if f in df.columns and f not in {outcome, selected, *attrs}]
    Xf, skipped = _feature_matrix(df, feats, max_levels)
    out["features_skipped"] = skipped
    complete = base & Xf.notna().all(axis=1).to_numpy()
    out["features_used"] = sorted({c.split("=", 1)[0] for c in Xf.columns})
    z_cl = confidence_level

    # Selection model over the features and every attribute (one-hot), for the
    # weighted estimate. Fitted once on the complete rows; refitted per
    # bootstrap resample for the interval.
    design_parts = [Xf]
    for a in attrs:
        d = pd.get_dummies(df[a].astype("string"), prefix=a, dtype=float)
        design_parts.append(d.iloc[:, 1:] if d.shape[1] > 1 else d)
    design = pd.concat(design_parts, axis=1).loc[complete]
    if len(design):
        mu = design.mean()
        sd = design.std(ddof=0).replace(0, 1.0)
        Xd = ((design - mu) / sd).to_numpy()
    else:
        Xd = np.empty((0, 0))
    sel_c = sel[complete]
    fav_c = fav[complete]
    ipw_ok = Xd.shape[0] > 0 and Xd.shape[1] > 0 and 0 < sel_c.sum() < len(sel_c)
    if ipw_ok:
        from sklearn.linear_model import LogisticRegression

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pi_all = np.clip(
                LogisticRegression(max_iter=2000)
                .fit(Xd, sel_c.astype(int))
                .predict_proba(Xd)[:, 1],
                ipw_clip,
                1.0,
            )
        out["selection_model"] = {
            "model": "logistic regression on the standardised features and the attributes",
            "rows": int(len(sel_c)),
            "min_probability_selected": float(pi_all[sel_c].min()) if sel_c.any() else None,
            "share_below_0_05": float((pi_all < 0.05).mean()),
            "clip": ipw_clip,
            "assumption": SELECTION_IPW_ASSUMPTION,
        }
    else:
        out["selection_model"] = {
            "model": None,
            "reason": "no complete feature row, or selection constant on the complete rows",
        }
    rng = np.random.default_rng(random_state)
    boot_idx = (
        [rng.integers(0, len(sel_c), len(sel_c)) for _ in range(int(n_bootstrap))] if ipw_ok else []
    )

    any_collider = False
    any_selection_gap = False
    for a in attrs:
        g_all = df[a]
        rows = base & g_all.notna().to_numpy()
        g = g_all.to_numpy()
        labels = [lab for lab in pd.unique(g[rows])]
        groups_out: Dict[str, Any] = {}
        counts: Dict[Any, Dict[str, int]] = {}
        for lab in labels:
            m = rows & (g == lab)
            n = int(m.sum())
            n_lab = int((m & labelled).sum())
            n_fav = int((m & fav).sum())
            counts[lab] = {"n": n, "n_lab": n_lab, "n_fav": n_fav}
            share = wilson_score_interval(n_lab, n, z_cl) if n else None
            rate_lab = wilson_score_interval(n_fav, n_lab, z_cl) if n_lab else None
            lower_ci = wilson_score_interval(n_fav, n, z_cl) if n else None
            upper_ci = wilson_score_interval(n_fav + (n - n_lab), n, z_cl) if n else None
            balance = []
            mg = m & complete
            for col in Xf.columns:
                x = Xf[col].to_numpy()
                smd = _smd(x[mg & labelled], x[mg & ~sel])
                balance.append(
                    {
                        "feature": col,
                        "smd": smd,
                        "imbalanced": (abs(smd) > smd_threshold if smd is not None else None),
                    }
                )
            groups_out[str(lab)] = {
                "n": n,
                "n_labelled": n_lab,
                "n_unlabelled": n - n_lab,
                "labelled_share": {
                    "value": (n_lab / n if n else None),
                    "ci": ([share.lower_bound, share.upper_bound] if share else None),
                },
                "labelled_rate": {
                    "value": (n_fav / n_lab if n_lab else None),
                    "ci": ([rate_lab.lower_bound, rate_lab.upper_bound] if rate_lab else None),
                },
                "bounds": {
                    "lower": (n_fav / n if n else None),
                    "upper": ((n_fav + n - n_lab) / n if n else None),
                    "lower_ci": (lower_ci.lower_bound if lower_ci else None),
                    "upper_ci": (upper_ci.upper_bound if upper_ci else None),
                    "basis": "every unlabelled case unfavourable / favourable (no assumption)",
                },
                "weighted_estimate": None,
                "feature_balance": balance,
                # bool(): a numpy-integer floor makes the comparison a numpy bool,
                # which strict json.dumps refuses (G2-R2 re-audit, 2026-12-01).
                "below_minimum": bool(n < min_group_size),
            }
        # Weighted estimate per group, with a bootstrap interval.
        if ipw_ok:
            g_c = g[complete]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                point = _ipw_rates(Xd, sel_c, fav_c, g_c, labels, ipw_clip)
                draws: List[Dict[Any, Optional[float]]] = []
                for idx in boot_idx:
                    if sel_c[idx].all() or not sel_c[idx].any():
                        continue
                    draws.append(
                        _ipw_rates(Xd[idx], sel_c[idx], fav_c[idx], g_c[idx], labels, ipw_clip)
                    )
                boots: Dict[Any, List[float]] = {
                    lab: [float(v) for d in draws if (v := d.get(lab)) is not None]
                    for lab in labels
                }
            tail = (1.0 - confidence_level) / 2.0
            for lab in labels:
                gi = groups_out[str(lab)]
                if gi["below_minimum"] or point.get(lab) is None:
                    continue
                b = boots[lab]
                gi["weighted_estimate"] = {
                    "value": point[lab],
                    "ci": (
                        [float(np.quantile(b, tail)), float(np.quantile(b, 1 - tail))]
                        if len(b) >= 20
                        else None
                    ),
                    "assumption": SELECTION_IPW_ASSUMPTION,
                }
        else:
            draws = []
        # Does selection depend on the group?
        sel_test = _selection_by_group(counts)
        depends_on_group = sel_test["pvalue"] is not None and sel_test["pvalue"] < alpha
        any_selection_gap = any_selection_gap or depends_on_group

        # Reference group and differences.
        ref_given = (reference_groups or {}).get(a)
        eligible = [
            lab for lab in labels if counts[lab]["n_lab"] > 0 and counts[lab]["n"] >= min_group_size
        ]
        # A DECLARED REFERENCE IS COMPARED ONLY WHEN IT CAN BE (G2-R3 re-audit,
        # 2026-12-01). It bypassed both rules the default obeys: a reference with
        # no labelled row gave status measured with NaN differences (and a result
        # strict JSON refused), and one below the floor was compared anyway. And
        # matched as text, a declared 1 missed the float codes 1.0 and the highest
        # rate was used instead, in silence. Matched by value now (the exact text
        # first, so 'A' and 'a' stay two groups where the data has both); a
        # declared group that cannot be compared is not swapped for another.
        declared_problem: Optional[str] = None
        ref_declared = None
        if ref_given is not None:
            exact = [lab for lab in labels if str(lab) == str(ref_given)]
            by_value = [lab for lab in labels if _label_key(lab) == _label_key(ref_given)]
            if exact or len(by_value) == 1:
                ref_declared = (exact or by_value)[0]
            elif by_value:
                declared_problem = (
                    f"the declared reference group {ref_given!r} matches "
                    f"{sorted(str(lab) for lab in by_value)} by value, so which one is meant "
                    "is not known"
                )
            else:
                declared_problem = (
                    f"the declared reference group {ref_given!r} is not a group of this "
                    f"attribute ({sorted(str(lab) for lab in labels)[:10]})"
                )
            if ref_declared is not None and ref_declared not in eligible:
                c_ref = counts[ref_declared]
                declared_problem = (
                    f"the declared reference group {str(ref_declared)!r} has no labelled row"
                    if c_ref["n_lab"] == 0
                    else f"the declared reference group {str(ref_declared)!r} has "
                    f"{c_ref['n']} row(s), below min_group_size={min_group_size}"
                )
                ref_declared = None
        if ref_given is not None and ref_declared is None:
            ref, ref_basis = None, None
        elif ref_declared is not None:
            ref = ref_declared
            ref_basis = "declared"
        elif eligible:
            ref = max(eligible, key=lambda lab: counts[lab]["n_fav"] / counts[lab]["n_lab"])
            ref_basis = "highest labelled favourable rate"
        else:
            ref, ref_basis = None, None
        diffs = []
        if ref is not None:
            r = counts[ref]
            gr = groups_out[str(ref)]
            for lab in eligible:
                if lab == ref:
                    continue
                c = counts[lab]
                gi = groups_out[str(lab)]
                lab_d = _newcombe_difference_ci(
                    c["n_fav"], c["n_lab"], r["n_fav"], r["n_lab"], z_cl
                )
                b_lo = gi["bounds"]["lower"] - gr["bounds"]["upper"]
                b_hi = gi["bounds"]["upper"] - gr["bounds"]["lower"]
                w_g, w_r = gi["weighted_estimate"], gr["weighted_estimate"]
                diffs.append(
                    {
                        "group": str(lab),
                        "reference_group": str(ref),
                        "labelled": {
                            "value": float(lab_d.point_estimate),
                            "ci": [float(lab_d.lower_bound), float(lab_d.upper_bound)],
                            "excludes_zero": bool(lab_d.lower_bound > 0 or lab_d.upper_bound < 0),
                        },
                        "bounds": {
                            "lower": b_lo,
                            "upper": b_hi,
                            "sign_identified": bool(b_lo > 0 or b_hi < 0),
                        },
                        "weighted": (
                            {
                                "value": w_g["value"] - w_r["value"],
                                "ci": _paired_ci(draws, lab, ref, confidence_level),
                                "assumption": SELECTION_IPW_ASSUMPTION,
                            }
                            if w_g and w_r
                            else None
                        ),
                    }
                )
        # NO DIFFERENCE IS NOT "NO DIFFERENCE" (G2-R2 re-audit, 2026-12-01). With
        # the floor above every group, the attribute came back under status
        # measured with reference None and differences [], which reads as two
        # groups compared and found equal. Said here, per attribute, with the
        # groups the floor withheld; when no attribute has a comparison the whole
        # result is could_not_check.
        attr_status, attr_reason = "measured", None
        if not diffs:
            attr_status = "could_not_check"
            below = [str(lab) for lab in labels if counts[lab]["n"] < min_group_size]
            unlabelled = [
                str(lab)
                for lab in labels
                if counts[lab]["n_lab"] == 0 and counts[lab]["n"] >= min_group_size
            ]
            parts_r = [
                f"{len(eligible)} group(s) have at least min_group_size={min_group_size} "
                "rows and a labelled row, and a difference needs two"
            ]
            if below:
                parts_r.append(f"below the floor: {below}")
            if unlabelled:
                parts_r.append(f"no labelled row: {unlabelled}")
            if declared_problem is not None:
                parts_r = [declared_problem + ", so no group was compared against it"]
            attr_reason = "no group difference was read: " + "; ".join(parts_r)
        collider = _collider(Xf, sel, labelled, fav, complete, depends_on_group, sel_test, alpha)
        any_collider = any_collider or bool(collider["warning"])
        out["attributes"][a] = {
            "status": attr_status,
            "reason": attr_reason,
            "reference_group": (str(ref) if ref is not None else None),
            "reference_basis": ref_basis,
            "selection_by_group": sel_test,
            "groups": groups_out,
            "differences": diffs,
            "collider": collider,
        }
    compared = [a for a in attrs if out["attributes"][a]["status"] == "measured"]
    if compared:
        out["status"] = "measured"
    else:
        out["reason"] = "; ".join(f"{a}: {out['attributes'][a]['reason']}" for a in attrs)
    parts = []
    if any_selection_gap:
        parts.append("the labelled share differs between groups")
    if any_collider:
        parts.append(
            "selection depends on a group and on a feature related to the outcome, so the "
            "labelled rows can show a gap the population does not have, or hide one it has"
        )
    out["statement"] = (
        f"{out['n_selected']} of {out['n_rows']} decided cases carry an outcome. "
        + (("Warning: " + "; ".join(parts) + ". ") if parts else "")
        + "Each group's rate over everyone decided on lies between the worst-case bounds; "
        "the weighted estimate narrows that only under the assumption stated with it."
    )
    return out


def _paired_ci(
    draws: List[Dict[Any, Optional[float]]], lab: Any, ref: Any, confidence_level: float
) -> Optional[List[float]]:
    diffs = [
        float(a) - float(b)
        for d in draws
        if (a := d.get(lab)) is not None and (b := d.get(ref)) is not None
    ]
    if len(diffs) < 20:
        return None
    tail = (1.0 - confidence_level) / 2.0
    return [float(np.quantile(diffs, tail)), float(np.quantile(diffs, 1.0 - tail))]


def _selection_by_group(counts: Dict[Any, Dict[str, int]]) -> Dict[str, Any]:
    from scipy.stats import chi2_contingency

    table = np.array(
        [[c["n_lab"], c["n"] - c["n_lab"]] for c in counts.values() if c["n"] > 0], dtype=float
    )
    if table.shape[0] < 2 or (table.sum(axis=0) == 0).any():
        return {
            "test": "chi-squared test of independence",
            "statistic": None,
            "df": None,
            "pvalue": None,
            "reason": "fewer than two groups, or selection constant",
        }
    stat, p, dof, _e = chi2_contingency(table, correction=False)
    return {
        "test": "chi-squared test of independence",
        "statistic": float(stat),
        "df": int(dof),
        "pvalue": float(p),
        "reason": None,
    }


def _collider(
    Xf: pd.DataFrame,
    sel: np.ndarray,
    labelled: np.ndarray,
    fav: np.ndarray,
    complete: np.ndarray,
    depends_on_group: bool,
    sel_test: Dict[str, Any],
    alpha: float,
) -> Dict[str, Any]:
    """Selection on the group AND on an outcome-related feature: a collider."""
    p_out: Dict[str, Optional[float]] = {}
    p_sel: Dict[str, Optional[float]] = {}
    lab_rows = complete & labelled
    for col in Xf.columns:
        x = Xf[col].to_numpy()
        p_out[col] = _association_p(x[lab_rows], fav[lab_rows].astype(float))
        p_sel[col] = _association_p(x[complete], sel[complete].astype(float))
    adj_out = _bh(p_out)
    adj_sel = _bh(p_sel)
    drivers = []
    for col in Xf.columns:
        p_o, p_s = adj_out[col], adj_sel[col]
        if p_o is not None and p_s is not None and p_o < alpha and p_s < alpha:
            drivers.append(
                {
                    "feature": col,
                    "outcome_association_adjusted_p": p_o,
                    "selection_association_adjusted_p": p_s,
                }
            )
    warning = bool(depends_on_group and drivers)
    if warning:
        reason = (
            "selection depends on the group (labelled share test p="
            f"{sel_test['pvalue']:.3g}) and on "
            + ", ".join(d["feature"] for d in drivers[:5])
            + ", which is related to the outcome among the labelled rows: the labelled "
            "rows are conditioned on a common effect of group and outcome"
        )
    elif not depends_on_group:
        reason = "the labelled share does not differ between the groups at this alpha"
    else:
        reason = "no recorded feature both drives selection and relates to the outcome"
    return {
        "warning": warning,
        "selection_depends_on_group": bool(depends_on_group),
        "outcome_related_features_driving_selection": drivers,
        "test": "Spearman association, Benjamini-Hochberg over the features in each family",
        "reason": reason,
    }
