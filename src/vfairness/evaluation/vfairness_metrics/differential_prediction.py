"""Differential prediction and feature-level differential item functioning (G-18).

Marginal disparity asks whether groups receive different outcomes. These two
tests ask a different question, the one psychometrics asks: at the same level
of the construct, does the measurement behave the same for every group?

* :func:`differential_prediction` is Cleary's regression test (Cleary 1968):
  the outcome is fitted on the score, the group and their interaction
  (logistic for a binary outcome, linear otherwise), and likelihood-ratio
  tests (F tests for a linear outcome) ask whether one common line serves
  every group, whether the slopes differ and whether the intercepts differ.
  Per group it returns the intercept and slope differences with intervals
  and the direction in which the common line errs for that group (over- or
  under-prediction). Slope differences are hard to detect at realistic
  sample sizes (Aguinis, Culpepper and Pierce 2010), so every group carries
  the library's power warning and a slope that is not shown to differ is
  never read as equal.
* :func:`feature_dif` is logistic-regression DIF (Swaminathan and Rogers
  1990) for binary or ordinal features, with a linear variant for numeric
  ones: each feature is fitted on a matching variable (the label, or a
  total or rest score over the features), then the group is added, then
  the group by matching interaction. Uniform DIF is a group shift at every
  level of the matching variable, non-uniform DIF a group difference that
  changes with it. The total test is corrected across features with
  Benjamini-Hochberg, and the size of each DIF is the Nagelkerke R squared
  it adds, banded as Jodoin and Gierl (2001) propose.

Multi-group measurement invariance (factor models over several indicators of
one construct) is deliberately not here: it applies only to multi-item
assessments and its candidate base was not cleared.

statsmodels fits the models; without the ``stats`` extra both functions
return ``available`` False with the reason.

References:
    - Cleary, T. A. (1968). Test bias: prediction of grades of Negro and white
      students in integrated colleges. Journal of Educational Measurement 5(2).
    - Swaminathan, H., & Rogers, H. J. (1990). Detecting differential item
      functioning using logistic regression procedures. Journal of Educational
      Measurement 27(4).
    - Aguinis, H., Culpepper, S. A., & Pierce, C. A. (2010). Revival of test
      bias research in preemployment testing. Journal of Applied Psychology
      95(4).
    - Jodoin, M. G., & Gierl, M. J. (2001). Evaluating type I error and power
      rates using an effect size measure with the logistic regression
      procedure for DIF detection. Applied Measurement in Education 14(4).
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..._favourable import ABSENCE_SPELLINGS
from ._stats_engine import (
    LINEAR,
    LOGISTIC,
    ORDINAL,
    STATS_EXTRA_HINT,
    compare,
    finite_or_none,
    fit,
    nagelkerke,
    statsmodels_available,
)

Values = Union[Sequence[Any], np.ndarray, pd.Series]

#: The correction names this module takes, in the words of
#: ``apply_multiple_testing_correction``.
CORRECTION_METHODS: Dict[str, Literal["fdr", "bonferroni", "none"]] = {
    "benjamini_hochberg": "fdr",
    "bonferroni": "bonferroni",
    "none": "none",
}

#: Status words shared by both tests.
FOUND = "found"
NOT_SHOWN = "not_shown"
COULD_NOT_CHECK = "could_not_check"

#: Jodoin and Gierl (2001) bands on the Nagelkerke R squared a DIF adds.
DIF_BANDS = ((0.035, "negligible"), (0.070, "moderate"))

#: Most distinct values a feature may hold and still be read as ordinal.
MAX_ORDINAL_LEVELS = 10

#: Most purification rounds before the last flagged set is kept.
MAX_PURIFICATION_ROUNDS = 5


def _group_strings(group: Values) -> np.ndarray:
    """Each row's group as text, None where the row carries no group."""
    g = pd.Series(list(group) if not isinstance(group, pd.Series) else group.to_numpy())
    text = g.astype("string").str.strip()
    absent = g.isna() | text.str.lower().isin(ABSENCE_SPELLINGS).fillna(False)
    return np.array([None if a else str(v) for v, a in zip(g, absent)], dtype=object)


def _known(g: np.ndarray) -> np.ndarray:
    return np.array([v is not None for v in g], dtype=bool)


def _choose_reference(
    counts: pd.Series, reference: Optional[Any]
) -> tuple[Optional[str], str, Optional[str]]:
    """``(reference group, basis, refusal)``."""
    if reference is not None:
        ref = str(reference)
        if ref not in counts.index:
            return None, "declared", f"the declared reference group '{ref}' holds too few rows"
        return ref, "declared", None
    return str(counts.idxmax()), "assumed: the largest group", None


def _unavailable(reason: str, **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"available": False, "status": COULD_NOT_CHECK, "reason": reason}
    out.update(extra)
    return out


def _is_binary01(y: np.ndarray) -> bool:
    vals = np.unique(y[np.isfinite(y)])
    return len(vals) == 2 and set(vals.tolist()) <= {0.0, 1.0}


def differential_prediction(
    outcome: Values,
    score: Values,
    group: Values,
    *,
    reference: Optional[Any] = None,
    outcome_type: str = "auto",
    score_transform: str = "auto",
    alpha: float = 0.05,
    confidence: float = 0.95,
    min_group_size: int = 30,
) -> Dict[str, Any]:
    """Does the score predict the outcome with the same line for every group?

    Cleary's regression test. Three nested models are fitted: one common line
    (outcome on score), the group added (separate intercepts) and the group
    by score interaction added (separate slopes). The omnibus test compares
    the first with the third; the slope test the second with the third; the
    intercept test the first with the second.

    Args:
        outcome: What happened, one value per row. A 0/1 outcome is fitted
            with a logistic model (1 is the event the score predicts); any
            other numeric outcome with a linear one.
        score: The predictor whose fairness is tested (a model score, a test
            score), one value per row.
        group: The group of each row. Rows with no group are dropped and
            counted.
        reference: The group the others are compared with. Defaults to the
            largest group, and ``reference_basis`` says it was assumed.
        outcome_type: ``"auto"``, ``"binary"`` or ``"continuous"``.
        score_transform: ``"auto"`` reads a score in [0, 1] predicting a
            binary outcome on the logit scale (so a calibrated score has
            slope 1 and intercept 0); ``"logit"`` forces that, ``"none"``
            uses the score as given. The predictor is centred at its overall
            mean, so an intercept difference is the gap at the average score.
        alpha: Significance level of the three tests.
        confidence: Level of the coefficient intervals.
        min_group_size: Groups with fewer rows are left out and listed.

    Returns:
        A dict with ``available``, ``status`` (``found`` when the omnibus test
        rejects one common line, ``not_shown`` when it does not,
        ``could_not_check`` with ``reason``), ``model``, ``predictor``,
        ``n``, ``n_dropped``, ``reference_group`` and ``reference_basis``,
        ``groups_excluded``, ``tests`` (``omnibus``, ``slopes``,
        ``intercepts``: test name, statistic, df, p-value) and per compared
        group ``intercept_difference`` and ``slope_difference`` (value,
        interval, p-value), ``mean_residual`` (observed minus the common
        line's prediction, with interval), ``prediction_direction``
        (``over_predicted`` or ``under_predicted`` when the omnibus and the
        intercept tests reject, ``depends_on_score`` when only the slopes
        differ, ``not_shown`` otherwise),
        ``power_warning`` and, for the reference group, its own mean residual.
    """
    from ._statistics import power_warning, validate_alpha, validate_parameter

    alpha = validate_alpha(alpha, fn="differential_prediction")
    confidence = validate_parameter(confidence, "confidence", fn="differential_prediction")
    if not statsmodels_available():
        return _unavailable(STATS_EXTRA_HINT, test="differential_prediction")
    if outcome_type not in ("auto", "binary", "continuous"):
        raise ValueError("outcome_type must be 'auto', 'binary' or 'continuous'")
    if score_transform not in ("auto", "logit", "none"):
        raise ValueError("score_transform must be 'auto', 'logit' or 'none'")

    y = pd.to_numeric(pd.Series(outcome), errors="coerce").to_numpy(dtype=float)
    s = pd.to_numeric(pd.Series(score), errors="coerce").to_numpy(dtype=float)
    g = _group_strings(group)
    if not (len(y) == len(s) == len(g)):
        raise ValueError("outcome, score and group must have the same length")
    keep = np.isfinite(y) & np.isfinite(s) & _known(g)
    n_dropped = int((~keep).sum())
    y, s, g = y[keep], s[keep], g[keep]

    binary = _is_binary01(y) if outcome_type == "auto" else outcome_type == "binary"
    if binary and not _is_binary01(y):
        return _unavailable(
            "outcome_type 'binary' needs an outcome coded 0 and 1 with both values present",
            test="differential_prediction",
        )
    family = LOGISTIC if binary else LINEAR

    counts = pd.Series(g).value_counts()
    small = sorted(str(k) for k in counts[counts < min_group_size].index)
    counts = counts[counts >= min_group_size]
    base: Dict[str, Any] = {
        "test": "differential_prediction",
        "method": "Cleary regression test: nested models compared by "
        + ("likelihood ratio" if family == LOGISTIC else "F test"),
        "model": family,
        "n_dropped": n_dropped,
        "groups_excluded": small,
        "min_group_size": int(min_group_size),
        "alpha": float(alpha),
    }
    if len(counts) < 2:
        return _unavailable(
            f"fewer than two groups hold {min_group_size} rows with an outcome and a score",
            **base,
        )
    ref, ref_basis, refusal = _choose_reference(counts, reference)
    if ref is None:
        return _unavailable(str(refusal), **base)
    m = np.isin(g, counts.index.to_numpy(dtype=object))
    y, s, g = y[m], s[m], g[m]
    n = int(len(y))

    use_logit = score_transform == "logit" or (
        score_transform == "auto" and binary and s.min() >= 0.0 and s.max() <= 1.0
    )
    if use_logit:
        if s.min() < 0.0 or s.max() > 1.0:
            return _unavailable("score_transform 'logit' needs a score in [0, 1]", **base)
        sc = np.clip(s, 1e-6, 1 - 1e-6)
        x = np.log(sc / (1 - sc))
        predictor = "logit(score)"
    else:
        x = s.copy()
        predictor = "score"
    if np.std(x) == 0:
        return _unavailable("the score is constant, so it predicts nothing", **base)
    centre = float(np.mean(x))
    xc = x - centre

    others = [str(k) for k in counts.index if str(k) != ref]
    D = np.column_stack([(g == k).astype(float) for k in others])
    XD = D * xc[:, None]
    ones = np.ones(n)
    names0 = ["const", "x"]
    names1 = names0 + [f"group[{k}]" for k in others]
    names2 = names1 + [f"x:group[{k}]" for k in others]
    X0 = np.column_stack([ones, xc])
    X1 = np.column_stack([X0, D])
    X2 = np.column_stack([X1, XD])
    f0 = fit(y, X0, names0, family)
    f1 = fit(y, X1, names1, family)
    f2 = fit(y, X2, names2, family)
    base.update(
        {
            "predictor": predictor,
            "predictor_centred_at": centre,
            "n": n,
            "n_per_group": {str(k): int(v) for k, v in counts.items()},
            "reference_group": ref,
            "reference_basis": ref_basis,
        }
    )
    if not (f0.converged and f1.converged and f2.converged):
        return _unavailable(
            str(f2.reason or f1.reason or f0.reason or "a fit could not be read"), **base
        )

    tests = {
        "omnibus": {"question": "one common line for every group", **compare(f2, f0)},
        "slopes": {"question": "equal slopes", **compare(f2, f1)},
        "intercepts": {"question": "equal intercepts, slopes held common", **compare(f1, f0)},
    }
    if tests["omnibus"]["pvalue"] is None:
        # A COULD-NOT-CHECK CARRIES NO NUMBERS (G2 audit, 2026-12-01): this
        # status used to arrive with each group's Wald intercept and slope
        # differences, p-values included, read from the same unreadable fit.
        return _unavailable(
            str(tests["omnibus"].get("reason") or "the omnibus test could not be read"), **base
        )

    # Where the common line errs for each group: observed minus predicted.
    b = f0.params
    eta = b[0] + b[1] * xc
    pred0 = 1.0 / (1.0 + np.exp(-eta)) if family == LOGISTIC else eta
    resid = y - pred0
    from scipy import stats

    def _mean_ci(r: np.ndarray) -> Dict[str, Any]:
        k = len(r)
        mu = float(np.mean(r))
        se = float(np.std(r, ddof=1) / math.sqrt(k)) if k > 1 else float("nan")
        q = float(stats.t.ppf(0.5 + confidence / 2, k - 1)) if k > 1 else float("nan")
        ci = [mu - q * se, mu + q * se] if math.isfinite(se) else None
        return {"value": mu, "ci": ci}

    groups: Dict[str, Any] = {}
    p_omni = tests["omnibus"]["pvalue"]
    p_int = tests["intercepts"]["pvalue"]
    omni_found = p_omni is not None and p_omni < alpha
    intercepts_differ = p_int is not None and p_int < alpha
    for k in [ref] + others:
        mk = g == k
        mr = _mean_ci(resid[mk])
        # The direction is read only once a test has shown the lines differ:
        # with the intercepts apart, the common line errs on the side of each
        # group's mean residual; with only the slopes apart, the error changes
        # side along the score.
        if not omni_found:
            direction = "not_shown"
        elif intercepts_differ:
            direction = "under_predicted" if mr["value"] > 0 else "over_predicted"
        else:
            direction = "depends_on_score"
        entry: Dict[str, Any] = {
            "n": int(mk.sum()),
            "mean_residual": mr,
            "prediction_direction": direction,
            "power_warning": power_warning(int(mk.sum()), n, alpha=alpha),
        }
        if k != ref:
            ic = f2.wald(f"group[{k}]", confidence)
            sl = f2.wald(f"x:group[{k}]", confidence)
            entry["intercept_difference"] = ic
            entry["slope_difference"] = sl
        groups[k] = entry

    if p_omni is None:
        status = COULD_NOT_CHECK
    elif p_omni < alpha:
        status = FOUND
    else:
        status = NOT_SHOWN
    scale = "log-odds" if family == LOGISTIC else "outcome units"
    if status == FOUND:
        words = [
            f"{k} {groups[k]['prediction_direction'].replace('_', ' ')}"
            for k in groups
            if groups[k]["prediction_direction"] in ("over_predicted", "under_predicted")
        ]
        reading = f"One common line does not serve every group (p {p_omni:.3g}). " + (
            "The common line errs as follows: " + ", ".join(words) + "."
            if words
            else "No group's mean residual excludes zero on its own."
        )
    elif status == NOT_SHOWN:
        reading = (
            f"No difference in prediction was shown (p {p_omni:.3g}). This is not evidence of "
            "equal slopes: slope differences need large samples to detect, so read each "
            "group's power warning."
        )
    else:
        reading = "The test could not be read."
    return {
        "available": True,
        "status": status,
        **base,
        "scale": scale,
        "tests": tests,
        "groups": groups,
        "reading": reading,
        "caveat": (
            "Slope differences are hard to detect at realistic sample sizes (Aguinis, "
            "Culpepper and Pierce 2010); a slope test that is not significant does not show "
            "equal slopes. Differences in prediction are a property of the score and outcome "
            "as measured: a biased outcome makes an unbiased score look biased, and the reverse."
        ),
    }


def _feature_kind(v: pd.Series, max_levels: int) -> tuple[Optional[str], Optional[str]]:
    """``(family, refusal)`` for one feature column."""
    x = v.dropna()
    if len(x) == 0:
        return None, "the feature has no values"
    num = pd.to_numeric(x, errors="coerce")
    levels = pd.unique(x)
    if len(levels) < 2:
        return None, "the feature is constant"
    if len(levels) == 2:
        return LOGISTIC, None
    if isinstance(v.dtype, pd.CategoricalDtype) and v.cat.ordered:
        return (ORDINAL, None) if len(levels) <= max_levels else (None, "too many levels")
    if num.notna().all():
        return (ORDINAL, None) if len(levels) <= max_levels else (LINEAR, None)
    return None, (
        f"the feature holds {len(levels)} unordered text values; DIF needs a binary, ordinal "
        "or numeric feature"
    )


def _dif_band(delta: Optional[float]) -> Optional[str]:
    if delta is None:
        return None
    for cut, name in DIF_BANDS:
        if delta < cut:
            return name
    return "large"


def feature_dif(
    df: pd.DataFrame,
    features: Sequence[str],
    matching: str,
    group: str,
    *,
    reference: Optional[Any] = None,
    alpha: float = 0.05,
    correction: str = "benjamini_hochberg",
    min_group_size: int = 30,
    max_ordinal_levels: int = MAX_ORDINAL_LEVELS,
    purify: bool = True,
) -> Dict[str, Any]:
    """Logistic-regression DIF per feature, uniform apart from non-uniform.

    For each feature three nested models are fitted: the feature on the
    matching variable (M0), plus the group (M1), plus the group by matching
    interaction (M2). M1 against M0 tests uniform DIF, M2 against M1
    non-uniform DIF and M2 against M0 any DIF; the last is the one corrected
    across features.

    Args:
        df: The frame, one row per person or case.
        features: The features (items) to test. A two-valued feature is
            fitted with a logistic model (its larger value, or the second in
            sorted order, is the event), one with up to ``max_ordinal_levels``
            ordered values with an ordinal logistic model, a numeric one with
            more values with a linear model.
        matching: The variable people are matched on: a column (the label,
            a criterion score), or ``"total_score"`` (the sum of the
            features, each coded as its numeric value or 0/1) or
            ``"rest_score"`` (that sum without the tested feature). Prefer
            the total score: when the groups differ in the trait (impact), a
            rest score leaves part of that difference unmatched and clean
            features are flagged more often than alpha (Zwick, Donoghue and
            Grima 1993).
        group: The protected attribute column.
        reference: The comparison group; defaults to the largest.
        alpha: Significance level after correction.
        correction: ``"benjamini_hochberg"``, ``"bonferroni"`` or ``"none"``
            across the features tested.
        min_group_size: Groups with fewer rows are left out.
        max_ordinal_levels: Most values an ordinal feature may hold.
        purify: With a total or rest score, take the features found with DIF
            out of the score the others are matched on and test again, until
            the flagged set stops changing (iterative purification). A feature
            with DIF otherwise contaminates every other feature's matching
            score and makes clean features look biased.

    Returns:
        A dict with ``available``, ``status`` (``found`` when any feature
        shows DIF after correction, ``not_shown``, ``could_not_check``),
        ``n``, ``matching``, ``reference_group``, ``family_size``,
        ``correction`` and ``features``: one entry per feature with
        ``model``, ``n``, ``status``, ``dif_type`` (``uniform`` or
        ``non_uniform`` where DIF is found), ``tests`` (``uniform``,
        ``non_uniform``, ``total`` with ``adjusted_pvalue`` on the total),
        ``effect_size`` (Nagelkerke R squared added by the group terms, or
        the R squared for a linear model, with its band) and
        ``group_shift`` (each compared group's coefficient in M1: positive
        means a higher feature value than the reference at the same
        matching level).
    """
    from ._statistics import apply_multiple_testing_correction, validate_alpha

    alpha = validate_alpha(alpha, fn="feature_dif")
    if not statsmodels_available():
        return _unavailable(STATS_EXTRA_HINT, test="feature_dif")
    if correction not in ("benjamini_hochberg", "bonferroni", "none"):
        raise ValueError("correction must be 'benjamini_hochberg', 'bonferroni' or 'none'")
    features = [str(f) for f in features]
    missing = [c for c in features + [group] if c not in df.columns]
    if matching not in ("total_score", "rest_score") and matching not in df.columns:
        missing.append(matching)
    if missing:
        raise ValueError(f"feature_dif: {missing} are not columns of the frame")
    if group in features or matching in features:
        raise ValueError("feature_dif: the group and the matching column cannot be features")

    g_all = _group_strings(df[group])
    known = _known(g_all)
    counts = pd.Series(g_all[known]).value_counts()
    small = sorted(str(k) for k in counts[counts < min_group_size].index)
    counts = counts[counts >= min_group_size]
    base: Dict[str, Any] = {
        "test": "feature_dif",
        "method": "logistic-regression DIF (Swaminathan and Rogers 1990), nested models",
        "matching": matching,
        "groups_excluded": small,
        "alpha": float(alpha),
        "correction": correction,
    }
    if len(counts) < 2:
        return _unavailable(f"fewer than two groups hold {min_group_size} rows", **base)
    ref, ref_basis, refusal = _choose_reference(counts, reference)
    if ref is None:
        return _unavailable(str(refusal), **base)
    others = [str(k) for k in counts.index if str(k) != ref]
    in_groups = known & np.isin(g_all, counts.index.to_numpy(dtype=object))

    coded: Dict[str, pd.Series] = {}
    kinds: Dict[str, tuple[Optional[str], Optional[str]]] = {}
    for f in features:
        kinds[f] = _feature_kind(df[f], max_ordinal_levels)
        fam = kinds[f][0]
        col = df[f]
        if fam == LOGISTIC:
            lv = sorted(pd.unique(col.dropna()), key=lambda v: (str(type(v)), v))
            coded[f] = col.map(lambda v, top=lv[1]: np.nan if pd.isna(v) else float(v == top))
        elif fam == ORDINAL and isinstance(col.dtype, pd.CategoricalDtype):
            coded[f] = col.cat.codes.where(col.notna()).astype(float)
        elif fam is not None:
            coded[f] = pd.to_numeric(col, errors="coerce").astype(float)
    base.update(
        {
            "reference_group": ref,
            "reference_basis": ref_basis,
            "n_per_group": {str(k): int(v) for k, v in counts.items()},
        }
    )

    scored = [f for f in features if f in coded]

    def _run(excluded: set) -> List[Dict[str, Any]]:
        """One pass over the features, the matching score left without ``excluded``."""
        kept = [f for f in scored if f not in excluded]
        total = pd.Series(np.nan, index=df.index)
        if matching in ("total_score", "rest_score") and kept:
            total = pd.concat([coded[f] for f in kept], axis=1).sum(axis=1, min_count=len(kept))
        rows: List[Dict[str, Any]] = []
        for f in features:
            fam, refusal = kinds[f]
            if fam is None:
                rows.append({"feature": f, "status": COULD_NOT_CHECK, "reason": refusal})
                continue
            yv = coded[f]
            if matching == "total_score":
                # A flagged feature is matched on the clean features plus itself.
                mv = total + yv if f in excluded else total
            elif matching == "rest_score":
                mv = total - yv if f in kept else total
            else:
                mv = pd.to_numeric(df[matching], errors="coerce").astype(float)
            keep = in_groups & yv.notna().to_numpy() & mv.notna().to_numpy()
            yk = yv.to_numpy()[keep]
            mk = mv.to_numpy()[keep]
            gk = g_all[keep]
            if np.std(mk) == 0:
                rows.append(
                    {
                        "feature": f,
                        "status": COULD_NOT_CHECK,
                        "reason": "the matching variable is constant",
                    }
                )
                continue
            mz = (mk - mk.mean()) / mk.std()
            D = np.column_stack([(gk == k).astype(float) for k in others])
            cols0 = [mz[:, None]]
            names = ["match"]
            X0 = np.column_stack(cols0)
            X1 = np.column_stack([X0, D])
            X2 = np.column_stack([X1, D * mz[:, None]])
            n1 = names + [f"group[{k}]" for k in others]
            n2 = n1 + [f"match:group[{k}]" for k in others]
            yk_fit = yk
            if fam == ORDINAL and len(np.unique(yk)) < 3:
                # Two values left among the rows read: a binary feature after all.
                fam = LOGISTIC
                yk_fit = (yk == np.max(yk)).astype(float)
            if fam != ORDINAL:
                one = np.ones((len(yk), 1))
                X0, X1, X2 = (np.column_stack([one, X]) for X in (X0, X1, X2))
                names, n1, n2 = ["const"] + names, ["const"] + n1, ["const"] + n2
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f0 = fit(np.asarray(yk_fit), X0, names, fam)
                f1 = fit(np.asarray(yk_fit), X1, n1, fam)
                f2 = fit(np.asarray(yk_fit), X2, n2, fam)
            entry: Dict[str, Any] = {"feature": f, "model": fam, "n": int(len(yk))}
            if not (f0.converged and f1.converged and f2.converged):
                entry.update(
                    {
                        "status": COULD_NOT_CHECK,
                        "reason": str(f2.reason or f1.reason or f0.reason),
                    }
                )
                rows.append(entry)
                continue
            uni, non, tot = compare(f1, f0), compare(f2, f1), compare(f2, f0)
            if fam == LINEAR:
                delta = finite_or_none(f2.rsquared - f0.rsquared)
                measure = "R squared added by the group terms"
            else:
                delta = finite_or_none(nagelkerke(f2) - nagelkerke(f0))
                measure = "Nagelkerke R squared added by the group terms"
            entry.update(
                {
                    "tests": {"uniform": uni, "non_uniform": non, "total": tot},
                    "effect_size": {
                        "measure": measure,
                        "value": delta,
                        "band": _dif_band(delta) if fam != LINEAR else None,
                        "band_basis": "Jodoin and Gierl (2001): below 0.035 negligible, 0.035 to "
                        "0.070 moderate, 0.070 or more large"
                        if fam != LINEAR
                        else None,
                    },
                    "group_shift": {k: f1.wald(f"group[{k}]") for k in others},
                }
            )
            rows.append(entry)

        tested = [r for r in rows if "tests" in r and r["tests"]["total"]["pvalue"] is not None]
        family_size = len(tested)
        if tested:
            pv = np.array([r["tests"]["total"]["pvalue"] for r in tested], dtype=float)
            method = CORRECTION_METHODS[correction]
            adj = apply_multiple_testing_correction(pv, method=method, alpha=alpha)
            for r, a in zip(tested, adj.adjusted_p_values):
                r["tests"]["total"]["adjusted_pvalue"] = finite_or_none(a)
                r["tests"]["total"]["family_size"] = family_size
                if a < alpha:
                    r["status"] = FOUND
                    non_p = r["tests"]["non_uniform"]["pvalue"]
                    r["dif_type"] = (
                        "non_uniform" if non_p is not None and non_p < alpha else "uniform"
                    )
                else:
                    r["status"] = NOT_SHOWN
                    r["dif_type"] = None
        for r in rows:
            if "tests" in r and "status" not in r:
                r["status"] = COULD_NOT_CHECK
                r["reason"] = r["tests"]["total"].get("reason")
                # No numbers beside could not check (G2 audit, 2026-12-01): the
                # group shift and effect size came from the fit the test could
                # not read.
                for key in ("tests", "effect_size", "group_shift"):
                    r.pop(key, None)
        return rows

    rows = _run(set())
    purification: List[List[str]] = []
    purification_note: Optional[str] = None
    if purify and matching in ("total_score", "rest_score"):
        # Iterative purification: a feature with DIF contaminates the score
        # every other feature is matched on, so the flagged ones leave it and
        # the test is run again until the flagged set stops changing.
        flagged = {r["feature"] for r in rows if r.get("status") == FOUND}
        seen: List[set] = [set()]
        while flagged and flagged not in seen and len(seen) <= MAX_PURIFICATION_ROUNDS:
            if 2 * len(flagged) >= len(scored):
                # Half the features or more flagged: the score left over would
                # no longer measure the construct, so purification stops here.
                purification_note = (
                    f"purification stopped: {len(flagged)} of {len(scored)} features were "
                    "flagged, and a matching score without them would not measure the same "
                    "construct; the results are from the last round with a usable score"
                )
                break
            seen.append(flagged)
            purification.append(sorted(flagged))
            rows = _run(flagged)
            flagged = {r["feature"] for r in rows if r.get("status") == FOUND}
    tested = [r for r in rows if r.get("status") in (FOUND, NOT_SHOWN)]
    family_size = len(tested)
    found = [r["feature"] for r in rows if r.get("status") == FOUND]
    if not tested:
        status = COULD_NOT_CHECK
    elif found:
        status = FOUND
    else:
        status = NOT_SHOWN
    reading = (
        f"DIF found in {len(found)} of {family_size} features after {correction} correction: "
        + ", ".join(found)
        + ". DIF says the feature behaves differently for a group at the same matching level; "
        "it does not say which group is treated unfairly."
        if found
        else f"No DIF shown in {family_size} features tested (correction {correction})."
    )
    return {
        "available": bool(tested),
        "status": status,
        **base,
        "n": int(in_groups.sum()),
        "family_size": family_size,
        "purification_rounds": purification,
        "purification_note": purification_note,
        "features": rows,
        "reading": reading,
    }
