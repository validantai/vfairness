"""Group-wise label noise from out-of-fold probabilities (G-14).

A disparity screen reads the recorded labels as what happened. When one group's
labels were recorded with more errors (a favourable outcome entered as
unfavourable more often for one group), a model trained on them learns the
error, and a fairness constraint built on them can make things worse (Wang,
Liu and Levy, FAccT 2021). Confident learning (Northcutt, Jiang and Chuang,
JAIR 2021) estimates the joint distribution of recorded and likely true labels
from out-of-sample probabilities; :func:`groupwise_label_noise` reads it per
group and compares the groups.

THE METHOD, for a two-valued label (1 = favourable):

1. Out-of-fold probabilities ``p(favourable | x)``: a cross-validated logistic
   regression on the features, never on a protected attribute, so each row's
   probability comes from a model that did not see that row's label. A column
   of probabilities may be supplied instead, but only when the caller states
   that they are out of sample: a deployed model's probabilities on the rows it
   was trained on would read a learned bias as consistent, and are refused.
2. Per-class thresholds ``t_j``: the mean probability of class j among rows
   recorded as j.
3. The confident joint ``C[i][j]``: rows recorded as i whose probability of j
   reaches ``t_j`` (the larger one when both do), counted per group.
4. Calibrated per group so each recorded class keeps its count, then read as
   the noise rates ``P(recorded i | likely true j, group)``. Two are reported:
   favourable recorded as unfavourable (``favourable_recorded_unfavourable``)
   and the reverse.

Each rate carries a percentile bootstrap interval (rows resampled within each
group, thresholds and joint recomputed in every draw). Each group is compared
with the reference group (the largest, unless named) in both directions; a
two-sided bootstrap p-value per comparison and Benjamini-Hochberg across them
decide which gaps are shown.

THE LIMITS, carried in every result. Confident learning assumes the noise
depends on the true class alone within a group (class-conditional noise); a
group closer to the decision boundary has more hard rows and can read as
noisier without any recording error. It sees noise only through features that
predict the label (``model_auc`` is reported and a weak model is refused). And
a labelling bias the features themselves encode (a feature recorded with the
same bias) looks consistent to it. It is a screen, not proof.

References:
    - Northcutt, C., Jiang, L., & Chuang, I. (2021). Confident learning:
      Estimating uncertainty in dataset labels. JAIR 70:1373-1411.
    - Wang, J., Liu, Y., & Levy, C. (2021). Fair classification with
      group-dependent label noise. FAccT.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from vfairness.exceptions import ConfigurationError

from .model_error import STATUS_COULD_NOT_CHECK, STATUS_MEASURED
from .subgroups import _code

#: The two noise directions, in the words every result uses.
FAVOURABLE_RECORDED_UNFAVOURABLE = "favourable_recorded_unfavourable"
UNFAVOURABLE_RECORDED_FAVOURABLE = "unfavourable_recorded_favourable"
NOISE_DIRECTIONS = (FAVOURABLE_RECORDED_UNFAVOURABLE, UNFAVOURABLE_RECORDED_FAVOURABLE)

#: Below this out-of-fold AUROC the features say too little about the label for
#: its likely true value to be read.
DEFAULT_MIN_AUC = 0.6

#: The smallest difference in a noise rate shown as higher or lower. One shared
#: out-of-fold model serves every group, so heavy noise in one group moves the
#: model, and with it the other estimates, by a few points: measured on the
#: planted case label_noise (n=4000), favourable labels of one group lost at
#: 0.30 moved the reference group's opposite-direction rate by about 0.02,
#: significant at that size although no such error was planted. A significant
#: difference below this floor is reported as not_material.
DEFAULT_MIN_DIFFERENCE = 0.05

#: Categorical feature columns with more levels are left out of the model.
_MAX_CATEGORY_LEVELS = 50

LIMITS = (
    "Confident learning assumes that, within a group, label errors depend on the true "
    "class alone; a group with more borderline cases can read as noisier without any "
    "recording error. It sees errors only through features that predict the label, and a "
    "labelling bias the features share looks consistent to it. A screen, not proof."
)


def _confident_joint(p1: np.ndarray, y: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Per-row assignment of the confident joint: likely true class or -1.

    A row is counted under class j when its probability of j reaches t_j; when
    both classes do, under the one with the larger probability.
    """
    p0 = 1.0 - p1
    ok0 = p0 >= t0
    ok1 = p1 >= t1
    out = np.full(len(y), -1, dtype=np.int64)
    out[ok0 & ~ok1] = 0
    out[ok1 & ~ok0] = 1
    both = ok0 & ok1
    out[both] = np.where(p1[both] > p0[both], 1, 0)
    return out


def _thresholds(p1: np.ndarray, y: np.ndarray) -> Optional[tuple]:
    if not (y == 0).any() or not (y == 1).any():
        return None
    return float((1.0 - p1[y == 0]).mean()), float(p1[y == 1].mean())


def _noise_rates(assigned: np.ndarray, y: np.ndarray) -> Dict[str, Optional[float]]:
    """Calibrated noise rates of one group from its confident-joint assignment."""
    c = np.zeros((2, 2))
    for i in (0, 1):
        for j in (0, 1):
            c[i, j] = float(np.sum((y == i) & (assigned == j)))
    n_rec = np.array([np.sum(y == 0), np.sum(y == 1)], dtype=float)
    cal = np.zeros((2, 2))
    for i in (0, 1):
        row = c[i].sum()
        if row > 0:
            cal[i] = c[i] / row * n_rec[i]
        else:
            cal[i] = np.nan
    out: Dict[str, Optional[float]] = {}
    col1 = cal[0, 1] + cal[1, 1]
    col0 = cal[0, 0] + cal[1, 0]
    v = cal[0, 1] / col1 if col1 > 0 else float("nan")
    out[FAVOURABLE_RECORDED_UNFAVOURABLE] = float(v) if math.isfinite(v) else None
    v = cal[1, 0] / col0 if col0 > 0 else float("nan")
    out[UNFAVOURABLE_RECORDED_FAVOURABLE] = float(v) if math.isfinite(v) else None
    out["_c01"] = float(c[0, 1])
    out["_c10"] = float(c[1, 0])
    return out


def _oof_probabilities(
    frame: pd.DataFrame, y: np.ndarray, features: List[str], cv: int, random_state: int
) -> np.ndarray:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = [c for c in features if pd.api.types.is_numeric_dtype(frame[c])]
    categorical = [c for c in features if c not in numeric]
    parts = []
    if numeric:
        parts.append(
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric)
        )
    if categorical:
        parts.append(
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                categorical,
            )
        )
    model = Pipeline(
        [("prep", ColumnTransformer(parts)), ("lr", LogisticRegression(max_iter=1000))]
    )
    x = frame[features].copy()
    for c in categorical:
        x[c] = x[c].astype("string").astype(object).where(x[c].notna(), np.nan)
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proba = cross_val_predict(model, x, y, cv=folds, method="predict_proba")
    return np.asarray(proba[:, 1], dtype=float)


def groupwise_label_noise(
    df: pd.DataFrame,
    *,
    label: str,
    protected_attribute: str,
    features: Optional[Sequence[str]] = None,
    probabilities: Optional[Union[str, Sequence[float], np.ndarray]] = None,
    probabilities_out_of_sample: Optional[bool] = None,
    cv: int = 5,
    favourable_values: Optional[Mapping[str, Any]] = None,
    reference_group: Optional[Any] = None,
    exclude: Optional[Sequence[str]] = None,
    n_bootstrap: int = 500,
    alpha: float = 0.05,
    confidence_level: float = 0.95,
    min_group_size: int = 30,
    min_auc: float = DEFAULT_MIN_AUC,
    min_difference: float = DEFAULT_MIN_DIFFERENCE,
    random_state: int = 0,
) -> Dict[str, Any]:
    """Estimate label noise per group from out-of-fold probabilities (G-14).

    Args:
        df: The rows.
        label: The recorded label column (two values; which is favourable comes
            from ``favourable_values``, else 1 and the result says so).
        protected_attribute: The groups compared.
        features: Columns the out-of-fold model reads. Defaults to every column
            except the label, the protected attribute and ``exclude``. A
            protected attribute named here is left out (the model must not see
            the group whose labelling it judges) and the result says so.
        probabilities: A column name or array of out-of-sample probabilities of
            the favourable label, instead of the cross-validated model.
        probabilities_out_of_sample: Must be True with ``probabilities``: the
            caller's statement that no row's probability came from a model
            trained on that row's label. Anything else is refused.
        cv: Folds of the cross-validated model (default 5).
        favourable_values: Per column, the favourable label.
        reference_group: The group the others are compared with; default the
            largest (ties by name).
        exclude: Columns never used as features (for example the model's own
            decisions, other protected attributes, identifiers).
        n_bootstrap: Bootstrap draws for the intervals and the comparisons
            (default 500).
        alpha: False discovery rate of the comparisons (Benjamini-Hochberg).
        confidence_level: Of the intervals (default 0.95).
        min_group_size: Groups with fewer rows are listed and not compared.
        min_auc: Below this out-of-fold AUROC the result is could_not_check.
        min_difference: Smallest difference in a noise rate shown as higher or
            lower (default 0.05); a significant smaller one is not_material
            (see ``DEFAULT_MIN_DIFFERENCE`` for why).
        random_state: Seed of the folds and the bootstrap.

    Returns:
        A dict with ``status`` (``measured`` or ``could_not_check`` with the
        ``reason``), ``label_column``, ``protected_attribute``,
        ``favourable_value``, ``direction_basis``, ``probabilities`` (source,
        model, folds, features used and skipped, ``model_auc``),
        ``thresholds``, ``groups`` (per group: rows, recorded counts, both noise
        rates with intervals and the number of suspect labels in each
        direction), ``reference_group``, ``comparisons`` (per group and
        direction: difference from the reference, interval, p-value, adjusted
        p-value, ``state``: ``higher`` or ``lower`` when significant and at
        least ``min_difference``, ``not_material`` when significant and
        smaller, else ``no_difference_shown``),
        ``correction``, ``family_size``, ``groups_below_minimum``,
        ``n_rows_used``, ``n_rows_dropped``, ``limits`` and ``statement``.

    Raises:
        ConfigurationError: on a column that is not in the frame or a setting
            out of range.
    """
    for col in [label, protected_attribute, *(exclude or [])]:
        if col not in df.columns:
            raise ConfigurationError(f"groupwise_label_noise: {col!r} is not a column of the frame")
    if isinstance(probabilities, str) and probabilities not in df.columns:
        raise ConfigurationError(
            f"groupwise_label_noise: probabilities={probabilities!r} is not a column of the frame"
        )
    if not (0.0 <= float(min_difference) < 1.0):
        raise ConfigurationError("groupwise_label_noise: min_difference lies in [0, 1)")
    if not (0.0 < float(alpha) < 1.0) or not (0.0 < float(confidence_level) < 1.0):
        raise ConfigurationError("groupwise_label_noise: alpha and confidence_level lie in (0, 1)")
    # A NaN floor switched the AUROC check off (auc < NaN is False) and graded
    # noise from features that cannot predict the label (P2 audit).
    from vfairness.evaluation.vfairness_metrics._statistics import validate_parameter

    min_auc = validate_parameter(
        min_auc,
        "min_auc",
        low_inclusive=True,
        high_inclusive=True,
        fn="groupwise_label_noise",
    )
    for name, value, low in (
        ("cv", cv, 2),
        ("n_bootstrap", n_bootstrap, 50),
        ("min_group_size", min_group_size, 2),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
            raise ConfigurationError(
                f"groupwise_label_noise: {name}={value!r} must be an integer of at least {low}"
            )
    base: Dict[str, Any] = {
        "label_column": str(label),
        "protected_attribute": str(protected_attribute),
        "limits": LIMITS,
        "groups": {},
        "comparisons": [],
    }

    def refuse(reason: str, **extra: Any) -> Dict[str, Any]:
        return {**base, **extra, "status": STATUS_COULD_NOT_CHECK, "reason": reason}

    coded, fav, basis, refusal = _code(df[label], str(label), favourable_values)
    base["favourable_value"] = None if fav is None else getattr(fav, "item", lambda: fav)()
    base["direction_basis"] = basis
    if coded is None:
        return refuse(refusal or "the label could not be coded")
    group_raw = df[protected_attribute]
    keep = ~np.isnan(coded) & group_raw.notna().to_numpy()
    supplied: Optional[np.ndarray] = None
    if probabilities is not None:
        if probabilities_out_of_sample is not True:
            return refuse(
                "probabilities were supplied without the statement that they are out of "
                "sample (probabilities_out_of_sample=True); a model's probabilities on the "
                "rows it was trained on read a bias it learned from those labels as "
                "consistent, so they are not used"
            )
        supplied = (
            pd.to_numeric(df[probabilities], errors="coerce").to_numpy(dtype=float)
            if isinstance(probabilities, str)
            else np.asarray(probabilities, dtype=float)
        )
        if supplied.shape != (len(df),):
            raise ConfigurationError(
                "groupwise_label_noise: probabilities must hold one value per row"
            )
        keep &= np.isfinite(supplied)
        if np.any((supplied[keep] < 0.0) | (supplied[keep] > 1.0)):
            raise ConfigurationError("groupwise_label_noise: probabilities must lie in [0, 1]")
    frame = df.loc[keep].reset_index(drop=True)
    y = coded[keep].astype(int)
    groups = frame[protected_attribute].astype("string").to_numpy(dtype=object)
    base["n_rows_used"] = int(keep.sum())
    base["n_rows_dropped"] = int(len(df) - keep.sum())

    sizes = pd.Series(groups).value_counts()
    # Largest first, ties by name, so the default reference is repeatable.
    order = sorted(sizes.index, key=lambda g: (-int(sizes[g]), str(g)))
    big = [str(g) for g in order if sizes[g] >= min_group_size]
    base["groups_below_minimum"] = [
        {"group": str(g), "n": int(sizes[g])} for g in sizes.index if sizes[g] < min_group_size
    ]
    if len(big) < 2:
        return refuse(
            f"fewer than two groups of {protected_attribute!r} hold {min_group_size} rows "
            "with a recorded label; nothing can be compared"
        )
    if reference_group is not None:
        ref = str(reference_group)
        if ref not in big:
            return refuse(
                f"the reference group {ref!r} is not a group of {protected_attribute!r} with "
                f"{min_group_size} rows"
            )
    else:
        ref = big[0]
    base["reference_group"] = ref

    prob_info: Dict[str, Any]
    if supplied is not None:
        p1 = supplied[keep]
        prob_info = {"source": "supplied, stated out of sample", "model": None}
    else:
        excluded = {str(label), str(protected_attribute), *[str(c) for c in exclude or []]}
        skipped: List[Dict[str, str]] = []
        cand = [str(c) for c in (features if features is not None else frame.columns)]
        if features is not None:
            missing = [c for c in cand if c not in frame.columns]
            if missing:
                raise ConfigurationError(
                    f"groupwise_label_noise: features {missing} are not columns of the frame"
                )
        used: List[str] = []
        for c in cand:
            if c in excluded:
                if c == str(protected_attribute) and features is not None:
                    skipped.append(
                        {
                            "column": c,
                            "reason": "the protected attribute under test is not a "
                            "feature: the model must not see the group it judges",
                        }
                    )
                continue
            s = frame[c]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                if s.notna().any() and s.nunique(dropna=True) > 1:
                    used.append(c)
                else:
                    skipped.append({"column": c, "reason": "constant or empty"})
            else:
                k = int(s.nunique(dropna=True))
                if 2 <= k <= _MAX_CATEGORY_LEVELS:
                    used.append(c)
                else:
                    skipped.append(
                        {"column": c, "reason": f"{k} levels (needs 2 to {_MAX_CATEGORY_LEVELS})"}
                    )
        prob_info = {
            "source": "out_of_fold_model",
            "model": "logistic regression (numeric standardised, categories one-hot)",
            "cv": int(cv),
            "features_used": used,
            "features_skipped": skipped,
        }
        if not used:
            return refuse("no usable feature to predict the label from", probabilities=prob_info)
        if min(int((y == 0).sum()), int((y == 1).sum())) < cv:
            return refuse(
                f"one label value occurs fewer than cv={cv} times", probabilities=prob_info
            )
        p1 = _oof_probabilities(frame, y, used, int(cv), int(random_state))
    from sklearn.metrics import roc_auc_score

    if (y == 0).any() and (y == 1).any():
        auc = float(roc_auc_score(y, p1))
    else:
        auc = float("nan")
    prob_info["model_auc"] = auc if math.isfinite(auc) else None
    base["probabilities"] = prob_info
    if not math.isfinite(auc):
        return refuse("every recorded label has the same value; there is no noise to read")
    if auc < min_auc:
        return refuse(
            f"the probabilities separate the recorded labels weakly (AUROC {auc:.3f}, below "
            f"{min_auc}); the likely true label of a row cannot be read from them, so label "
            "noise was not estimated"
        )
    th = _thresholds(p1, y)
    assert th is not None
    t0, t1 = th
    base["thresholds"] = {"unfavourable": t0, "favourable": t1}
    assigned = _confident_joint(p1, y, t0, t1)
    point: Dict[str, Dict[str, Any]] = {}
    for g in big:
        m = groups == g
        rates = _noise_rates(assigned[m], y[m])
        point[g] = rates

    # Bootstrap: rows resampled within each group; thresholds and joint redone.
    rng = np.random.default_rng(int(random_state))
    idx_by_group = {g: np.flatnonzero(groups == g) for g in big}
    draws: Dict[str, Dict[str, List[float]]] = {g: {d: [] for d in NOISE_DIRECTIONS} for g in big}
    for _b in range(int(n_bootstrap)):
        sample = {g: rng.choice(ix, size=len(ix), replace=True) for g, ix in idx_by_group.items()}
        all_ix = np.concatenate(list(sample.values()))
        th_b = _thresholds(p1[all_ix], y[all_ix])
        if th_b is None:
            for g in big:
                for d in NOISE_DIRECTIONS:
                    draws[g][d].append(float("nan"))
            continue
        for g, ix in sample.items():
            a = _confident_joint(p1[ix], y[ix], th_b[0], th_b[1])
            r = _noise_rates(a, y[ix])
            for d in NOISE_DIRECTIONS:
                rate_d = r[d]
                draws[g][d].append(np.nan if rate_d is None else float(rate_d))
    lo_q, hi_q = (1.0 - confidence_level) / 2.0, 1.0 - (1.0 - confidence_level) / 2.0

    def interval(values: np.ndarray) -> Optional[List[float]]:
        v = values[np.isfinite(values)]
        if len(v) < 0.9 * len(values):
            return None
        return [float(np.quantile(v, lo_q)), float(np.quantile(v, hi_q))]

    for g in big:
        m = groups == g
        entry: Dict[str, Any] = {
            "n": int(m.sum()),
            "n_recorded_favourable": int((y[m] == 1).sum()),
            "n_recorded_unfavourable": int((y[m] == 0).sum()),
            "n_suspect_favourable_recorded_unfavourable": int(point[g]["_c01"]),
            "n_suspect_unfavourable_recorded_favourable": int(point[g]["_c10"]),
        }
        for d in NOISE_DIRECTIONS:
            entry[d] = {
                "value": point[g][d],
                "ci": interval(np.asarray(draws[g][d], dtype=float)),
            }
        base["groups"][g] = entry

    comparisons: List[Dict[str, Any]] = []
    pvals: List[float] = []
    for g in big:
        if g == ref:
            continue
        for d in NOISE_DIRECTIONS:
            a, b = point[g][d], point[ref][d]
            diffs = np.asarray(draws[g][d], dtype=float) - np.asarray(draws[ref][d], dtype=float)
            fin = diffs[np.isfinite(diffs)]
            row: Dict[str, Any] = {"group": g, "reference_group": ref, "direction": d}
            if a is None or b is None or len(fin) < 0.9 * len(diffs):
                row.update(
                    difference=None,
                    ci=None,
                    pvalue=None,
                    adjusted_pvalue=None,
                    state="could_not_check",
                    reason="the rate is undefined in one group or in too many bootstrap draws",
                )
                pvals.append(float("nan"))
            else:
                k_le = int(np.sum(fin <= 0.0))
                k_ge = int(np.sum(fin >= 0.0))
                p = min(1.0, 2.0 * (min(k_le, k_ge) + 1) / (len(fin) + 1))
                row.update(
                    difference=float(a - b),
                    ci=[float(np.quantile(fin, lo_q)), float(np.quantile(fin, hi_q))],
                    pvalue=p,
                )
                pvals.append(p)
            comparisons.append(row)
    from vfairness.evaluation.vfairness_metrics._statistics import (
        benjamini_hochberg_correction,
    )

    arr = np.asarray(pvals, dtype=float)
    adj = np.full(len(arr), np.nan)
    if np.isfinite(arr).any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            adj = np.asarray(
                benjamini_hochberg_correction(arr, alpha=float(alpha)).adjusted_p_values,
                dtype=float,
            )
    for row, a_ in zip(comparisons, adj):
        if row.get("state") == "could_not_check":
            continue
        row["adjusted_pvalue"] = float(a_)
        if not a_ < alpha:
            row["state"] = "no_difference_shown"
        elif abs(row["difference"]) < min_difference:
            row["state"] = "not_material"
        else:
            row["state"] = "higher" if row["difference"] > 0 else "lower"
    base["comparisons"] = comparisons
    base["correction"] = "benjamini_hochberg"
    base["family_size"] = int(np.isfinite(arr).sum())
    base["min_difference"] = float(min_difference)
    base["status"] = STATUS_MEASURED
    base["statement"] = _statement(base)
    return base


def _statement(res: Dict[str, Any]) -> str:
    shown = [c for c in res["comparisons"] if c.get("state") in ("higher", "lower")]
    attr = res["protected_attribute"]
    if not shown:
        return (
            f"No group of {attr!r} was shown to have more or fewer likely label errors than "
            f"{res['reference_group']!r}. This does not show the labels are clean: " + LIMITS
        )
    words = {
        FAVOURABLE_RECORDED_UNFAVOURABLE: "likely favourable outcomes recorded as unfavourable",
        UNFAVOURABLE_RECORDED_FAVOURABLE: "likely unfavourable outcomes recorded as favourable",
    }
    parts = [
        f"{c['group']!r} has {'more' if c['state'] == 'higher' else 'fewer'} "
        f"{words[c['direction']]} than {c['reference_group']!r} "
        f"(difference {c['difference']:+.3f})"
        for c in shown
    ]
    return "; ".join(parts) + ". " + LIMITS
