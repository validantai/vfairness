"""Model error by group: a model's decisions read against the recorded labels.

G-27 (2026-11-22). A disparity in a column says that groups differ in it. It
does not say whether the column holds what happened (recorded labels) or what a
model decided (model decisions), and the two call for different remedies: a
gap in recorded labels is a property of the data, a gap in error rates is a
property of the model. ``BiasDetector`` therefore takes ``label_column`` and
``prediction_column`` apart, and when it has both, ``full_audit`` runs this
module, which calls the library's existing error metrics on them:

* ``get_group_metrics_with_ci``: each group's selection rate, true-positive
  rate and false-positive rate with a Wilson (or, below 30 rows, Beta) interval;
* ``equalized_odds_difference_with_ci`` and ``fpr_parity_difference_with_ci``:
  the largest gap in those error rates, with a bootstrap interval;
* ``worst_group_accuracy``;
* ``auroc_parity`` and ``calibration_difference`` when a score column is given.

Calibration is read by group only where each group holds enough events: at
least ``min_calibration_events`` rows with the favourable label and as many
without it (100 by default, the rule of thumb of Vergouwe et al. 2005 and
Collins et al. 2016, which Riley et al. 2021 show is often still too few for a
precise calibration curve; raise it for a stricter reading). Below it the
calibration reading is a could-not-check, never a pass.

"Positive" here is the FAVOURABLE outcome: the true-positive rate is the share
of rows whose recorded label is favourable that the model also decided
favourably. Which value is favourable comes from ``favourable_values``, or is
read from the labels and said to be assumed, exactly as the disparity screen
does; when it cannot be settled nothing is computed.

References:
    - Hardt, M., Price, E., & Srebro, N. (2016). Equality of Opportunity in
      Supervised Learning. NeurIPS.
    - Vergouwe, Y., et al. (2005). Substantial effective sample sizes were
      required for external validation studies of predictive logistic
      regression models. J Clin Epidemiol 58:475-483.
    - Collins, G. S., Ogundimu, E. O., & Altman, D. G. (2016). Sample size
      considerations for the external validation of a multivariable prognostic
      model. Stat Med 35:214-226.
    - Riley, R. D., et al. (2021). Minimum sample size for external validation
      of a clinical prediction model with a binary outcome. Stat Med
      40:4230-4251.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from vfairness._favourable import resolve_favourable_label as _resolve_favourable_label
from vfairness.exceptions import ConfigurationError

from .statistical import _unknown_group_mask

#: What a column holds, in the words every disparity on it carries.
MEASURED_IN_LABELS = "recorded labels"
MEASURED_IN_DECISIONS = "model decisions"
MEASURED_IN_SCORES = "model scores"
MEASURED_IN_DATA = "input data"

#: Status words of the model-error reading, the same three the evidence record
#: of the platform uses: measured, could not check, not run.
STATUS_MEASURED = "measured"
STATUS_COULD_NOT_CHECK = "could_not_check"
STATUS_NOT_RUN = "not_run"

#: Events and non-events each group needs before its calibration is read.
MIN_CALIBRATION_EVENTS = 100

_BOOTSTRAP = 999


def _result_dict(res: Any) -> Dict[str, Any]:
    """A StatisticalResult as plain data, None for a non-finite estimate."""
    point = float(getattr(res, "point_estimate", float("nan")))
    lo = float(getattr(res, "lower_bound", float("nan")))
    hi = float(getattr(res, "upper_bound", float("nan")))
    if not math.isfinite(point):
        return {
            "value": None,
            "ci": None,
            "method": getattr(res, "method", None),
            "reason": (getattr(res, "metadata", {}) or {}).get("reason")
            or "not assessable: the metric returned no finite value",
        }
    ci = [lo, hi] if math.isfinite(lo) and math.isfinite(hi) else None
    return {
        "value": point,
        "ci": ci,
        "method": getattr(res, "method", None),
        # Three states (G2 audit, 2026-12-01): with no interval there is no
        # reading of parity, and False said "parity not excluded" from nothing.
        "excludes_parity": (None if ci is None else bool(ci[0] > 0.0 or ci[1] < 0.0)),
    }


def _float_or_reason(value: Any, reason: str) -> Dict[str, Any]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float("nan")
    if math.isfinite(v):
        return {"value": v}
    return {"value": None, "reason": reason}


def _coded(
    series: pd.Series, column: str, favourable_values: Optional[Mapping[str, Any]]
) -> Tuple[Optional[np.ndarray], Optional[Any], Optional[str], Optional[str]]:
    """``(coded 0/1 with NaN, favourable label, basis, refusal)``."""
    present = series.dropna()
    labels = list(pd.unique(present))
    if len(labels) != 2:
        return (
            None,
            None,
            None,
            (
                f"'{column}' holds {len(labels)} distinct value(s); an error rate needs a "
                "two-valued decision and label"
            ),
        )
    fav, basis, reason = _resolve_favourable_label(labels, column, favourable_values)
    if fav is None:
        return None, None, None, reason
    coded = np.where(series.isna(), np.nan, (series == fav).astype(float))
    return coded.astype(float), fav, basis, None


def _calibration(
    y: np.ndarray,
    score: np.ndarray,
    groups: np.ndarray,
    *,
    min_events: int,
    min_group_size: int,
) -> Dict[str, Any]:
    """Calibration in the large by group, read only where the events suffice."""
    from vfairness.evaluation.vfairness_metrics.classification import calibration_difference

    per: Dict[str, Any] = {}
    short: List[str] = []
    for g in sorted(pd.unique(groups), key=str):
        m = groups == g
        events = int(y[m].sum())
        non_events = int(m.sum() - events)
        row: Dict[str, Any] = {"n": int(m.sum()), "events": events, "non_events": non_events}
        if events < min_events or non_events < min_events:
            row["status"] = STATUS_COULD_NOT_CHECK
            row["reason"] = (
                f"{events} event(s) and {non_events} non-event(s); calibration is read "
                f"from {min_events} of each"
            )
            short.append(str(g))
        else:
            observed = float(y[m].mean())
            predicted = float(score[m].mean())
            row.update(
                {
                    "status": STATUS_MEASURED,
                    "observed_rate": observed,
                    "mean_score": predicted,
                    "calibration_in_the_large": predicted - observed,
                }
            )
        per[str(g)] = row
    out: Dict[str, Any] = {"min_events": int(min_events), "groups": per}
    if short:
        out["status"] = STATUS_COULD_NOT_CHECK
        out["reason"] = (
            f"group(s) {', '.join(short)} hold fewer than {min_events} events or "
            f"non-events, so their calibration cannot be read with useful precision "
            "(Vergouwe et al. 2005; Collins et al. 2016; Riley et al. 2021)"
        )
        out["calibration_difference"] = None
        return out
    out["status"] = STATUS_MEASURED
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ece = calibration_difference(
            y, (score >= 0.5).astype(int), groups, score, min_group_size=min_group_size
        )
    out["calibration_difference"] = _float_or_reason(
        ece, "not assessable: fewer than two groups reached min_group_size"
    )
    out["calibration_difference"]["definition"] = (
        "largest difference in expected calibration error between groups (10 bins)"
    )
    return out


def model_error_by_group(
    df: pd.DataFrame,
    protected_attributes: List[str],
    label_column: str,
    prediction_column: str,
    *,
    score_column: Optional[str] = None,
    favourable_values: Optional[Mapping[str, Any]] = None,
    min_group_size: int = 30,
    min_calibration_events: int = MIN_CALIBRATION_EVENTS,
    n_bootstrap: int = _BOOTSTRAP,
    random_state: Optional[int] = 0,
) -> Dict[str, Any]:
    """Error rates of a model's decisions by group, against the recorded labels.

    Args:
        df: The frame, one row per decision.
        protected_attributes: Attributes to compare groups of.
        label_column: The recorded outcome (what happened).
        prediction_column: The model's decision (what it decided).
        score_column: The model's probability for the favourable outcome; read
            for AUROC parity and calibration when given.
        favourable_values: Per column, the favourable value. Without it a
            recognised label (1, "approved") is used and ``direction_basis``
            says it was assumed.
        min_group_size: Smallest group a metric reads.
        min_calibration_events: Events and non-events each group needs before
            its calibration is read (default 100).
        n_bootstrap: Resamples behind the error-rate gap intervals.
        random_state: Seed for those resamples.

    Returns:
        A dict with ``status`` (``measured``, ``could_not_check`` or
        ``not_run``), ``reason`` when not measured, the columns, the favourable
        labels with ``direction_basis``, ``measured_in`` ("model decisions
        against recorded labels") and per protected attribute: ``groups``
        (n, selection rate, true-positive rate and false-positive rate with
        intervals), ``groups_below_minimum`` (each group under
        ``min_group_size`` with its rows: left out of every metric, never
        dropped silently) and ``n_in_groups_below_minimum``,
        ``equalized_odds_difference`` and
        ``fpr_parity_difference`` (value, interval, whether the interval
        excludes parity: None when no interval was drawn),
        ``worst_group_accuracy``, ``auroc_parity`` and ``calibration`` (each
        with a reason where it was not read).
    """
    from vfairness.evaluation.vfairness_metrics.classification import (
        auroc_parity,
        equalized_odds_difference_with_ci,
        fpr_parity_difference_with_ci,
        get_group_metrics_with_ci,
        worst_group_accuracy,
    )

    if (
        isinstance(n_bootstrap, (bool, np.bool_))
        or not isinstance(n_bootstrap, (int, np.integer))
        or int(n_bootstrap) < 0
    ):
        raise ConfigurationError(
            f"model_error_by_group: n_bootstrap={n_bootstrap!r} must be an integer of at least 0 "
            "(0 draws no interval, and no interval is then read)"
        )
    out: Dict[str, Any] = {
        "label_column": label_column,
        "prediction_column": prediction_column,
        "score_column": score_column,
        "measured_in": f"{MEASURED_IN_DECISIONS} against {MEASURED_IN_LABELS}",
        "attributes": {},
    }
    missing = [c for c in (label_column, prediction_column) if c not in df.columns]
    if missing:
        out.update(
            {"status": STATUS_COULD_NOT_CHECK, "reason": f"column(s) {missing} not in the frame"}
        )
        return out
    if label_column == prediction_column:
        out.update(
            {
                "status": STATUS_COULD_NOT_CHECK,
                "reason": (
                    "the label and the prediction are the same column, so the model would "
                    "be evaluated against its own output"
                ),
            }
        )
        return out
    y, y_fav, y_basis, y_refusal = _coded(df[label_column], label_column, favourable_values)
    p, p_fav, p_basis, p_refusal = _coded(
        df[prediction_column], prediction_column, favourable_values
    )
    if y is None or p is None:
        out.update(
            {
                "status": STATUS_COULD_NOT_CHECK,
                "reason": "; ".join(r for r in (y_refusal, p_refusal) if r),
            }
        )
        return out
    # Plain Python values: a numpy integer label broke json.dumps of the result.
    out["favourable"] = {
        label_column: {
            "value": getattr(y_fav, "item", lambda: y_fav)(),
            "direction_basis": y_basis,
        },
        prediction_column: {
            "value": getattr(p_fav, "item", lambda: p_fav)(),
            "direction_basis": p_basis,
        },
    }
    score: Optional[np.ndarray] = None
    score_reason: Optional[str] = None
    if score_column is None:
        score_reason = "not run: no score column was declared"
    elif score_column not in df.columns:
        score_reason = f"not run: the score column '{score_column}' is not in the frame"
    else:
        s = pd.to_numeric(df[score_column], errors="coerce").to_numpy(dtype=float)
        finite = s[np.isfinite(s)]
        if len(finite) == 0 or finite.min() < 0.0 or finite.max() > 1.0:
            score_reason = (
                f"not run: '{score_column}' is not a probability in [0, 1], so neither its "
                "ranking per group nor its calibration is read here"
            )
        else:
            score = s

    any_measured = False
    for attr in protected_attributes:
        if attr not in df.columns:
            out["attributes"][str(attr)] = {
                "status": STATUS_COULD_NOT_CHECK,
                "reason": f"'{attr}' is not a column of the frame",
            }
            continue
        keep = (~_unknown_group_mask(df[attr])).to_numpy() & np.isfinite(y) & np.isfinite(p)
        g = df[attr].to_numpy()[keep].astype(str)
        yt = y[keep].astype(int)
        yp = p[keep].astype(int)
        counts = pd.Series(g).value_counts()
        ok = counts[counts >= min_group_size]
        # A group under the floor is left out of every metric below, so it is
        # named with its rows. A 10-row group with accuracy 0.1 used to vanish
        # (n_excluded 0, no key naming it) while the equalized-odds gap of the
        # other two was published as the attribute's (P2 audit).
        below = {str(k): int(v) for k, v in counts[counts < min_group_size].items()}
        entry: Dict[str, Any] = {
            "n": int(keep.sum()),
            "n_excluded": int((~keep).sum()),
            "groups_below_minimum": below,
            "n_in_groups_below_minimum": int(sum(below.values())),
        }
        if len(ok) < 2:
            entry.update(
                {
                    "status": STATUS_COULD_NOT_CHECK,
                    "reason": (
                        f"fewer than two groups hold {min_group_size} rows with a label and "
                        "a decision"
                    ),
                }
            )
            out["attributes"][str(attr)] = entry
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gm = get_group_metrics_with_ci(yt, yp, g, min_group_size=min_group_size)
            eod = equalized_odds_difference_with_ci(
                yt,
                yp,
                g,
                min_group_size=min_group_size,
                n_bootstrap=n_bootstrap,
                random_state=random_state,
            )
            fpr = fpr_parity_difference_with_ci(
                yt,
                yp,
                g,
                min_group_size=min_group_size,
                n_bootstrap=n_bootstrap,
                random_state=random_state,
            )
            wga = worst_group_accuracy(yt, yp, g, min_group_size=min_group_size)
        groups: Dict[str, Any] = {}
        for name, metrics in gm.items():
            groups[str(name)] = {
                "n": int(counts.get(name, 0)),
                **{
                    k: {
                        "value": float(v.point_estimate),
                        "ci": [float(v.lower_bound), float(v.upper_bound)],
                        "method": v.method,
                    }
                    for k, v in metrics.items()
                    if k in ("positive_rate", "tpr", "fpr")
                },
            }
            m = g == name
            groups[str(name)]["accuracy"] = float((yt[m] == yp[m]).mean()) if m.any() else None
        entry["groups"] = groups
        entry["equalized_odds_difference"] = _result_dict(eod)
        entry["fpr_parity_difference"] = _result_dict(fpr)
        if below:
            scope = (
                f"the largest gap among the groups compared ({', '.join(sorted(groups))}); "
                f"group(s) {', '.join(sorted(below))} hold fewer than {min_group_size} rows "
                "and are not in it, so the gap over every group may be larger"
            )
            for key in ("equalized_odds_difference", "fpr_parity_difference"):
                entry[key]["groups_not_compared"] = sorted(below)
                entry[key]["scope"] = scope
        acc = {k: v["accuracy"] for k, v in groups.items() if v.get("accuracy") is not None}
        entry["worst_group_accuracy"] = _float_or_reason(
            wga,
            "not assessable: a group was below min_group_size, so the worst group is unknown"
            + (
                " (" + ", ".join(f"{k}: {v} rows" for k, v in sorted(below.items())) + ")"
                if below
                else ""
            ),
        )
        if entry["worst_group_accuracy"]["value"] is not None and acc:
            entry["worst_group_accuracy"]["group"] = min(acc, key=lambda k: acc[k])
        if score is None:
            entry["auroc_parity"] = {"value": None, "reason": score_reason}
            entry["calibration"] = {"status": STATUS_NOT_RUN, "reason": score_reason}
        else:
            sc = score[keep]
            finite = np.isfinite(sc)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                au = auroc_parity(yt[finite], sc[finite], g[finite], min_group_size=min_group_size)
            entry["auroc_parity"] = _float_or_reason(
                au,
                "not assessable: a group holds one label class only, or fewer than two "
                "groups reached min_group_size",
            )
            entry["calibration"] = _calibration(
                yt[finite],
                sc[finite],
                g[finite],
                min_events=min_calibration_events,
                min_group_size=min_group_size,
            )
        entry["status"] = STATUS_MEASURED
        any_measured = True
        out["attributes"][str(attr)] = entry
    if any_measured:
        out["status"] = STATUS_MEASURED
    else:
        out["status"] = STATUS_COULD_NOT_CHECK
        out["reason"] = "no protected attribute had two groups large enough to compare"
    return out
