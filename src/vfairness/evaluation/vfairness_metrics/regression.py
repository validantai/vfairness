"""
Regression fairness metrics for vfairness.

This module provides fairness metrics for regression tasks.

Library Comparisons:
    Note: Regression fairness is less common in fairness libraries.
    Most libraries focus on classification. These implementations
    extend fairness concepts to continuous predictions.

    - AI Fairness 360: Limited regression support
    - Fairlearn: fairlearn.metrics supports custom metrics
    - Aequitas: Classification-focused

Statistical Validation:
    All metrics support confidence interval computation via the
    `*_with_ci` function variants.
"""

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from ..._json_boundary import _json_boundary
from ._grouping import GroupManager, compute_max_difference
from ._statistics import (
    _CONSTANT_SPREAD_REL_TOL,
    RECOMMENDED_BOOTSTRAP_SAMPLES,
    IntervalType,
    StatisticalResult,
    _aggregate_pairs,
    bootstrap_over_index,
    cohens_d,
    compute_metric_with_ci,
    validate_confidence_level,
)
from ._validation import ArrayLike, MissingStrategy, validate_inputs
from .classification import _warn_dropped_groups

# ---------------------------------------------------------------------------
# CONVENTION (disclose the drop): every metric below computes over
# gm.get_valid_groups(), so a group under min_group_size is removed from the
# comparison. classification.py and ranking.py both announce that removal with
# _warn_dropped_groups; this module did not, at any of its eight GroupManager
# sites, so the regression path dropped a protected group with NO SIGNAL AT ALL.
#
# The incident: 2302 rows where a 38-level tail (1102 rows, 47.9 percent of the
# data) is predicted at 3x its true value. Measured 2026-09-10, before this
# import: the tail's MAE is 99,728 against 398 for the two surviving groups, a
# factor of 251, and mae_parity_difference returned 13.96, rmse_parity_difference
# 22.49, mean_prediction_difference 364.50, r2_parity_difference 0.00, each with
# ZERO warnings, and regression_fairness_report scored 4/4 metrics within
# thresholds. The identical group shape on the classification path warned once.
# The warner is IMPORTED rather than copied so the two paths cannot drift.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# R² HAS NO DENOMINATOR WHEN THE TARGET IS CONSTANT, AND "CONSTANT" IS NOT AN
# EXACT TEST. FINITENESS IS NOT MEASURABILITY.
#
# B4 tier-1 audit, 2026-09-30. Both R² sites in this module decided
# measurability by comparing an ACCUMULATED sum of squares against zero exactly:
# `if ss_tot == 0` in r2_parity_difference's compute_r2, and `if ss_tot > 0` in
# get_group_metrics. A target that is constant only up to the resolution of the
# arithmetic that produced it has an ss_tot that is minute and NOT zero, so both
# sites divided by it and published a finite number that every isfinite guard
# downstream passes and every parity comparison then treats as a score.
#
# Measured before this change on a target computed as `(base + 100.1) - base`
# with `base = np.linspace(1e6, 1e8, n)`, i.e. 100.1 carrying 7.5e-9 of rounding
# inherited from 1e8 arithmetic, predicted at a flat 130, beside a healthy second
# group, at n = 31, 40, 57 and 100:
#   before: get_group_metrics r2 = -8.02e+19 for that group with NO warning
#           naming it, and r2_parity_difference = 8.02e+19 published as a parity
#           gap with zero warnings
#   after:  nan for the group and nan for the parity difference, each with a
#           warning naming the group and which quantity is degenerate
#
# The base must SPAN BINADES for the noise to exist at all: np.spacing is
# constant inside one binade, so `(base + c) - base` rounds identically for every
# element and the spread comes out exactly 0.0, which the old exact test already
# caught. That is why an earlier fixture built from `1e6 + arange(n)` failed to
# reproduce this and looked like a clean result.
#
# TWO AXES, because either one alone leaves the other door open:
#  1. the target's OWN relative resolution, which catches noise at the target's
#     magnitude, and
#  2. the MAGNITUDE OF THE RESULTING R², because when the noise was inherited
#     from arithmetic at a much larger magnitude, as above, no tolerance derived
#     from the target alone can recognise it. This is the same shape as
#     _DEGENERATE_DENOMINATOR_D in compute_regression_effect_sizes, and it is set
#     far beyond anything a real model reaches: |R²| = 1e6 means the squared
#     error is a million times the target's own variation, i.e. a thousand target
#     standard deviations of error. A genuinely terrible model sits at -1 to -100.
#
# ONE HELPER, TWO CALLERS, deliberately: the two sites had already drifted to two
# different spellings of the same exact test, so the predicate lives in one place
# and neither site owns a copy of it.
# ---------------------------------------------------------------------------

#: Ulps of the target's own magnitude below which its peak-to-peak spread is
#: rounding noise rather than variation. Same bound, and same reasoning, as the
#: operand tolerance in compute_regression_effect_sizes.
_R2_CONSTANT_ULPS = 4.0

#: |R²| at or above which the denominator is resolution rather than variation.
_DEGENERATE_R2_MAGNITUDE = 1e6


def _r2_or_not_measured(yt: np.ndarray, yp: np.ndarray) -> Tuple[float, Optional[str]]:
    """R² for one group, or NaN plus the reason it could not be measured.

    Returns ``(r2, None)`` when R² is a measurement, and ``(nan, reason)`` when it
    is not. The reason is a clause a caller puts in a warning, so the
    could-not-check state reaches a reader instead of living in a return value.
    Never returns 0.0 for an unmeasurable group: 0.0 is a REAL score on this scale
    ("predicts exactly as well as the group mean").
    """
    if len(yt) == 0:
        return float("nan"), "the group is empty, so there is no target to explain"
    scale = float(np.max(np.abs(yt)))
    spread = float(np.ptp(yt))
    # np.ptp is exact and needs no epsilon; the bound it is compared against is
    # data-scaled, so it carries no units. np.spacing(0.0) is denormal-small, so an
    # all-zero target is still caught by `spread <= atol` with atol about zero,
    # which is the one case where exact is what the data says.
    atol = max(
        _R2_CONSTANT_ULPS * float(np.spacing(scale)),
        _CONSTANT_SPREAD_REL_TOL * scale,
    )
    if spread <= atol:
        return float("nan"), (
            f"the target is constant (peak-to-peak {spread:.3g}, at or below the "
            f"{atol:.3g} that is rounding noise at this magnitude), so there is no "
            f"variance to explain"
        )
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if not ss_tot > 0:
        return float("nan"), "the target's sum of squares is zero, so R² has no denominator"
    r2 = 1.0 - (ss_res / ss_tot)
    if not np.isfinite(r2):
        # RETURNED UNCHANGED, DELIBERATELY. A non-finite R² is already three-stated
        # one layer down: _report_for_grading / _restate_ungradeable_cards refuse it
        # at the grading surface and the card says "the value is infinite", which is
        # strictly more than a nan here could say, and the report keeps the value it
        # refused. Collapsing inf onto nan HERE destroyed that: it turned the card's
        # reason into "this metric was never computed" and changed the metric field
        # the report publishes, which tests/test_bgl5_evaluation_1.py pins as the
        # property that the refusal must not alter the measured metrics.
        return r2, None
    if abs(r2) >= _DEGENERATE_R2_MAGNITUDE:
        return float("nan"), (
            f"|R²| would be {abs(r2):.3g}, i.e. the squared error is that many times "
            f"the target's own variation, so the denominator is the resolution of the "
            f"numbers and not variation in them"
        )
    return r2, None


def mae_parity_difference(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_attr: ArrayLike,
    *,
    min_group_size: int = 30,
    missing_strategy: MissingStrategy = "exclude",
) -> float:
    """
    Compute MAE parity difference across groups.

    Measures the maximum absolute difference in Mean Absolute Error
    between groups. Lower values indicate more equitable error distribution.

    Library Comparisons:
        AIF360: No direct equivalent
        Fairlearn: mean_absolute_error with MetricFrame
        Aequitas: Not supported (classification-focused)

    Args:
        y_true: True target values
        y_pred: Predicted values
        sensitive_attr: Protected attribute values
        min_group_size: Minimum samples required per group
        missing_strategy: How to handle missing values

    Returns:
        Maximum absolute difference in MAE across groups; NaN (insufficient
        evidence) when fewer than two groups meet ``min_group_size``.

    Example:
        >>> mae_diff = mae_parity_difference(y_true, y_pred, region)
        >>> print(f"MAE Parity Difference: {mae_diff:.3f}")

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: mae_parity_difference. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    y_true, y_pred, sensitive_attr, _, info = validate_inputs(
        y_true, y_pred, sensitive_attr, task_type="regression", missing_strategy=missing_strategy
    )

    gm = GroupManager(sensitive_attr, min_group_size=min_group_size)
    _warn_dropped_groups(gm)
    errors = np.abs(y_true - y_pred)

    mae_values = gm.compute_group_statistic(errors, "mean")

    # Fewer than two qualifying groups: no pair to compare, so the between-group
    # error gap is UNMEASURABLE -> NaN, never a 0.0 that reads as equal error for
    # everyone. Mirrors the classification convention (see the CONVENTION note in
    # classification.py); the report routes NaN to NOT_ASSESSABLE.
    if len(mae_values) < 2:
        return float("nan")

    max_diff, _, _ = compute_max_difference(mae_values)
    return max_diff


def rmse_parity_difference(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_attr: ArrayLike,
    *,
    min_group_size: int = 30,
    missing_strategy: MissingStrategy = "exclude",
) -> float:
    """
    Compute RMSE parity difference across groups.

    Measures the maximum absolute difference in Root Mean Squared Error
    between groups. Penalizes large errors more than MAE.

    Library Comparisons:
        AIF360: No direct equivalent
        Fairlearn: mean_squared_error with MetricFrame (then sqrt)
        Aequitas: Not supported

    Args:
        y_true: True target values
        y_pred: Predicted values
        sensitive_attr: Protected attribute values
        min_group_size: Minimum samples required per group
        missing_strategy: How to handle missing values

    Returns:
        Maximum absolute difference in RMSE across groups; NaN (insufficient
        evidence) when fewer than two groups meet ``min_group_size``.

    Example:
        >>> rmse_diff = rmse_parity_difference(y_true, y_pred, income_bracket)
        >>> print(f"RMSE Parity Difference: {rmse_diff:.3f}")

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: rmse_parity_difference. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    y_true, y_pred, sensitive_attr, _, info = validate_inputs(
        y_true, y_pred, sensitive_attr, task_type="regression", missing_strategy=missing_strategy
    )

    gm = GroupManager(sensitive_attr, min_group_size=min_group_size)
    _warn_dropped_groups(gm)

    # Compute RMSE per group
    rmse_values = {}
    for name in gm.get_valid_groups():
        mask = gm.get_mask(name)
        group_errors = (y_true[mask] - y_pred[mask]) ** 2
        rmse_values[name] = np.sqrt(np.mean(group_errors))

    # Fewer than two qualifying groups: unmeasurable -> NaN, never a false-parity
    # 0.0 (see the CONVENTION note in classification.py).
    if len(rmse_values) < 2:
        return float("nan")

    max_diff, _, _ = compute_max_difference(rmse_values)
    return max_diff


def mean_prediction_difference(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_attr: ArrayLike,
    *,
    min_group_size: int = 30,
    missing_strategy: MissingStrategy = "exclude",
) -> float:
    """
    Compute mean prediction difference across groups.

    Measures the maximum absolute difference in average predictions
    between groups. Indicates systematic prediction bias.

    Library Comparisons:
        AIF360: No direct equivalent
        Fairlearn: Can compute via MetricFrame with custom function
        Aequitas: Not supported

    Args:
        y_true: True target values
        y_pred: Predicted values
        sensitive_attr: Protected attribute values
        min_group_size: Minimum samples required per group
        missing_strategy: How to handle missing values

    Returns:
        Maximum absolute difference in mean predictions across groups; NaN
        (insufficient evidence) when fewer than two groups meet
        ``min_group_size``.

    Example:
        >>> mpd = mean_prediction_difference(y_true, y_pred, gender)
        >>> print(f"Mean Prediction Difference: {mpd:.3f}")

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: mean_prediction_difference. See docs/BETA_GO_LIVE_PLAN.md for the
    batch definitions.
    (end Beta Go-Live proof status)
    """
    y_true, y_pred, sensitive_attr, _, info = validate_inputs(
        y_true, y_pred, sensitive_attr, task_type="regression", missing_strategy=missing_strategy
    )

    gm = GroupManager(sensitive_attr, min_group_size=min_group_size)
    _warn_dropped_groups(gm)
    mean_preds = gm.compute_group_statistic(y_pred, "mean")

    # Fewer than two qualifying groups: unmeasurable -> NaN, never a false-parity
    # 0.0 (see the CONVENTION note in classification.py).
    if len(mean_preds) < 2:
        return float("nan")

    max_diff, _, _ = compute_max_difference(mean_preds)
    return max_diff


def r2_parity_difference(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_attr: ArrayLike,
    *,
    min_group_size: int = 30,
    missing_strategy: MissingStrategy = "exclude",
) -> float:
    """
    Compute R² parity difference across groups.

    Measures the maximum absolute difference in R² scores between groups.
    Indicates whether model explains variance equally across groups.

    Library Comparisons:
        AIF360: No direct equivalent
        Fairlearn: r2_score with MetricFrame
        Aequitas: Not supported

    Args:
        y_true: True target values
        y_pred: Predicted values
        sensitive_attr: Protected attribute values
        min_group_size: Minimum samples required per group
        missing_strategy: How to handle missing values

    Returns:
        Maximum absolute difference in R² across groups; NaN (insufficient
        evidence) when fewer than two groups meet ``min_group_size`` or any
        qualifying group has an undefined R².

    Example:
        >>> r2_diff = r2_parity_difference(y_true, y_pred, ethnicity)
        >>> print(f"R² Parity Difference: {r2_diff:.3f}")

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: r2_parity_difference. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    y_true, y_pred, sensitive_attr, _, info = validate_inputs(
        y_true, y_pred, sensitive_attr, task_type="regression", missing_strategy=missing_strategy
    )

    gm = GroupManager(sensitive_attr, min_group_size=min_group_size)
    _warn_dropped_groups(gm)

    # Constant y_true: there is no variance to explain, so R² is UNDEFINED. NaN
    # (not 0.0, which would read as a real, poor score); the caller surfaces an
    # undefined group as an explicit NaN, mirroring the undefined-TPR handling in
    # classification. The predicate is _r2_or_not_measured, shared with
    # get_group_metrics, because the exact `ss_tot == 0` test that used to live
    # here published -8.0e19 as a parity gap for a target that is constant up to
    # rounding. See the block above _R2_CONSTANT_ULPS.
    r2_values = {}
    r2_reasons = {}
    for name in gm.get_valid_groups():
        mask = gm.get_mask(name)
        r2_values[name], _reason = _r2_or_not_measured(y_true[mask], y_pred[mask])
        if _reason is not None:
            r2_reasons[name] = _reason

    # Fewer than two qualifying groups: unmeasurable -> NaN, never a false-parity
    # 0.0 (see the CONVENTION note in classification.py).
    if len(r2_values) < 2:
        return float("nan")

    # A group with constant y_true has an UNDEFINED R² (NaN).
    # compute_max_difference skips NaN pairs, so this would otherwise silently
    # report a spread as if the group were fine, exactly when it could not be
    # assessed. Mirror the undefined-TPR handling: warn and return NaN.
    undefined = [g for g, r in r2_values.items() if np.isnan(r)]
    if undefined:
        # The reason is named per group rather than assumed to be "constant
        # y_true": since 2026-09-30 a group can also fail because the R² its own
        # numbers produce is a degenerate magnitude, and a reader who is told the
        # wrong reason cannot check it.
        detail = "; ".join(f"{g}: {r2_reasons.get(g, 'no reason recorded')}" for g in undefined)
        warnings.warn(
            f"R² is undefined for group(s) {undefined} ({detail}). "
            f"r2_parity_difference cannot be computed across all groups; returning "
            f"NaN, which means NOTHING WAS COMPARED and not that the groups agree.",
            UserWarning,
        )
        return float("nan")

    max_diff, _, _ = compute_max_difference(r2_values)
    return max_diff


def residual_bias(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_attr: ArrayLike,
    *,
    min_group_size: int = 30,
    missing_strategy: MissingStrategy = "exclude",
) -> Dict[str, float]:
    """
    Compute mean residual (bias) for each group.

    Positive values indicate systematic underprediction,
    negative values indicate overprediction.

    Library Comparisons:
        AIF360: No direct equivalent
        Fairlearn: No direct equivalent
        This is a unique contribution of vfairness

    Args:
        y_true: True target values
        y_pred: Predicted values
        sensitive_attr: Protected attribute values
        min_group_size: Minimum samples required per group
        missing_strategy: How to handle missing values

    Returns:
        Dict mapping group names to mean residual

    Example:
        >>> bias = residual_bias(y_true, y_pred, region)
        >>> for group, b in bias.items():
        ...     direction = "underpredicted" if b > 0 else "overpredicted"
        ...     print(f"{group}: {direction} by {abs(b):.3f}")

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: residual_bias. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    y_true, y_pred, sensitive_attr, _, info = validate_inputs(
        y_true, y_pred, sensitive_attr, task_type="regression", missing_strategy=missing_strategy
    )

    gm = GroupManager(sensitive_attr, min_group_size=min_group_size)
    _warn_dropped_groups(gm)
    residuals = y_true - y_pred

    return gm.compute_group_statistic(residuals, "mean")


def get_group_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_attr: ArrayLike,
    *,
    min_group_size: int = 30,
    missing_strategy: MissingStrategy = "exclude",
) -> Dict[str, Dict[str, float]]:
    """
    Compute detailed regression metrics for each group.

    Args:
        y_true: True target values
        y_pred: Predicted values
        sensitive_attr: Protected attribute values
        min_group_size: Minimum samples required per group
        missing_strategy: How to handle missing values

    Returns:
        Dict mapping group names to metric dictionaries. ``r2`` is NaN (could
        not be measured) for a group whose ``y_true`` is constant, because R²
        divides by that group's target variance.

    Example:
        >>> metrics = get_group_metrics(y_true, y_pred, region)
        >>> for group, m in metrics.items():
        ...     print(f"{group}: MAE={m['mae']:.3f}, RMSE={m['rmse']:.3f}")
    """
    y_true, y_pred, sensitive_attr, _, info = validate_inputs(
        y_true, y_pred, sensitive_attr, task_type="regression", missing_strategy=missing_strategy
    )

    gm = GroupManager(sensitive_attr, min_group_size=min_group_size)
    _warn_dropped_groups(gm)
    results = {}
    # Groups whose R² has no denominator, collected so the warning can name them
    # once rather than per group.
    undefined_r2 = []
    # The REASON per group, kept beside the names rather than folded into them: the
    # group list has to stay greppable as `['A']`, which is the shape every other
    # "<metric> is undefined for group(s)" warning in this library uses and which a
    # pin matches on.
    undefined_r2_reasons = {}

    for name in gm.get_valid_groups():
        mask = gm.get_mask(name)
        yt = y_true[mask]
        yp = y_pred[mask]

        residuals = yt - yp
        abs_errors = np.abs(residuals)
        sq_errors = residuals**2

        # Constant y_true: the group has no target variance, so R² is UNDEFINED,
        # and 0.0 is a REAL score on this scale ("predicts exactly as well as the
        # group mean"). Measured 2026-09-27 on 40 rows of constant y_true=100
        # predicted at a flat 130 (MAE 30.0) beside 40 varying rows: this function
        # published r2 0.0 for the unmeasured group and -0.679 for the measured
        # one, so the group nobody could score read as the BETTER of the two, and
        # the number reached the published report under ``group_stats``.
        # r2_parity_difference already returns NaN and warns on the identical
        # shape, and classification.get_group_metrics already uses np.nan for an
        # undefined tpr/fpr/precision; this site was the one that substituted.
        # B4 tier-1 audit, 2026-09-30: `if ss_tot > 0` is an EXACT test on an
        # ACCUMULATED sum of squares, and a target that is constant only up to the
        # resolution of the arithmetic that produced it walked straight past it and
        # published r2 = -8.02e+19 here, finite, with no warning naming the group.
        # The predicate is now shared with r2_parity_difference so the two sites
        # cannot carry two different answers to the same question again. See the
        # block above _R2_CONSTANT_ULPS.
        r2, r2_reason = _r2_or_not_measured(yt, yp)
        if r2_reason is not None:
            undefined_r2.append(name)
            undefined_r2_reasons[name] = r2_reason

        results[name] = {
            "size": len(yt),
            "mean_true": np.mean(yt),
            "mean_pred": np.mean(yp),
            "mae": np.mean(abs_errors),
            "rmse": np.sqrt(np.mean(sq_errors)),
            "mean_residual": np.mean(residuals),
            "std_residual": np.std(residuals),
            "r2": r2,
        }

    if undefined_r2:
        r2_detail = "; ".join(
            f"{g}: {undefined_r2_reasons.get(g, 'no reason recorded')}" for g in undefined_r2
        )
        warnings.warn(
            f"get_group_metrics: R² is undefined for group(s) {undefined_r2} "
            f"({r2_detail}). Their 'r2' is NaN (could not be measured), not 0.0 and "
            f"not a finite score. Every other metric in those rows (mae, rmse, "
            f"mean_residual) IS measured.",
            UserWarning,
            stacklevel=2,
        )

    return results


# Statistical Validation Functions


def mae_parity_difference_with_ci(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_attr: ArrayLike,
    *,
    min_group_size: int = 30,
    missing_strategy: MissingStrategy = "exclude",
    n_bootstrap: int = RECOMMENDED_BOOTSTRAP_SAMPLES,
    confidence_level: float = 0.95,
    method: Literal["auto", "bootstrap", "bayesian"] = "auto",
    random_state: Optional[int] = None,
) -> StatisticalResult:
    """
    Compute MAE parity difference with confidence interval.

    Uses stratified bootstrap resampling to maintain group proportions.

    Args:
        y_true: True target values
        y_pred: Predicted values
        sensitive_attr: Protected attribute values
        min_group_size: Minimum samples required per group
        missing_strategy: How to handle missing values
        n_bootstrap: Number of bootstrap samples (≥5000 recommended)
        confidence_level: Confidence level (e.g., 0.95)
        method: 'auto' (select based on sample size), 'bootstrap', or 'bayesian'
        random_state: Random seed for reproducibility

    Returns:
        StatisticalResult with point estimate and confidence interval

    Example:
        >>> result = mae_parity_difference_with_ci(
        ...     y_true, y_pred, region, n_bootstrap=5000
        ... )
        >>> print(f"MAE Diff: {result.point_estimate:.3f} "
        ...       f"95% CI [{result.lower_bound:.3f}, {result.upper_bound:.3f}]")
    """
    y_true, y_pred, sensitive_attr, _, info = validate_inputs(
        y_true, y_pred, sensitive_attr, task_type="regression", missing_strategy=missing_strategy
    )

    return compute_metric_with_ci(
        mae_parity_difference,
        y_true,
        y_pred,
        sensitive_attr,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        method=method,
        random_state=random_state,
        min_group_size=min_group_size,
        missing_strategy="exclude",
    )


def rmse_parity_difference_with_ci(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_attr: ArrayLike,
    *,
    min_group_size: int = 30,
    missing_strategy: MissingStrategy = "exclude",
    n_bootstrap: int = RECOMMENDED_BOOTSTRAP_SAMPLES,
    confidence_level: float = 0.95,
    method: Literal["auto", "bootstrap", "bayesian"] = "auto",
    random_state: Optional[int] = None,
) -> StatisticalResult:
    """
    Compute RMSE parity difference with confidence interval.

    Args:
        y_true: True target values
        y_pred: Predicted values
        sensitive_attr: Protected attribute values
        min_group_size: Minimum samples required per group
        missing_strategy: How to handle missing values
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level
        method: 'auto', 'bootstrap', or 'bayesian'
        random_state: Random seed

    Returns:
        StatisticalResult with point estimate and interval
    """
    y_true, y_pred, sensitive_attr, _, info = validate_inputs(
        y_true, y_pred, sensitive_attr, task_type="regression", missing_strategy=missing_strategy
    )

    return compute_metric_with_ci(
        rmse_parity_difference,
        y_true,
        y_pred,
        sensitive_attr,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        method=method,
        random_state=random_state,
        min_group_size=min_group_size,
        missing_strategy="exclude",
    )


def mean_prediction_difference_with_ci(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_attr: ArrayLike,
    *,
    min_group_size: int = 30,
    missing_strategy: MissingStrategy = "exclude",
    n_bootstrap: int = RECOMMENDED_BOOTSTRAP_SAMPLES,
    confidence_level: float = 0.95,
    method: Literal["auto", "bootstrap", "bayesian"] = "auto",
    random_state: Optional[int] = None,
) -> StatisticalResult:
    """
    Compute mean prediction difference with confidence interval.

    Args:
        y_true: True target values
        y_pred: Predicted values
        sensitive_attr: Protected attribute values
        min_group_size: Minimum samples required per group
        missing_strategy: How to handle missing values
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level
        method: 'auto', 'bootstrap', or 'bayesian'
        random_state: Random seed

    Returns:
        StatisticalResult with point estimate and interval
    """
    y_true, y_pred, sensitive_attr, _, info = validate_inputs(
        y_true, y_pred, sensitive_attr, task_type="regression", missing_strategy=missing_strategy
    )

    return compute_metric_with_ci(
        mean_prediction_difference,
        y_true,
        y_pred,
        sensitive_attr,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        method=method,
        random_state=random_state,
        min_group_size=min_group_size,
        missing_strategy="exclude",
    )


def compute_regression_effect_sizes(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_attr: ArrayLike,
    *,
    min_group_size: int = 30,
    missing_strategy: MissingStrategy = "exclude",
) -> Dict[str, Dict]:
    """
    Compute effect sizes for pairwise group comparisons in regression.

    Returns Cohen's d for prediction differences between groups,
    providing standardized measures of disparity magnitude.

    Args:
        y_true: True target values
        y_pred: Predicted values
        sensitive_attr: Protected attribute values
        min_group_size: Minimum samples required per group
        missing_strategy: How to handle missing values

    Returns:
        Dict with effect sizes for each group pair. EMPTY when fewer than two
        groups meet ``min_group_size``, i.e. when no pair exists to compare; a
        warning says so, because an empty dict on its own reads as "every pair
        was examined and none showed an effect". A pair whose Cohen's d could
        NOT be measured (both groups constant, so the standardising denominator
        is zero) carries ``interpretation`` "not interpretable (effect size is
        nan, not a measured value)" rather than a magnitude band.

        TWO effect sizes are returned per pair, so there are TWO labels:
        ``interpretation`` grades ``cohens_d_predictions`` and
        ``interpretation_residuals`` grades ``cohens_d_residuals``. Each grades
        its OWN number; a single label cannot cover both, and the residual one
        had no label at all until 2026-09-29 (see below).

    Example:
        >>> effects = compute_regression_effect_sizes(y_true, y_pred, region)
        >>> for pair, e in effects.items():
        ...     d = e["cohens_d_predictions"]
        ...     print(f"{pair}: Cohen's d = {d:.3f} ({e['interpretation']})")
    """
    y_true, y_pred, sensitive_attr, _, info = validate_inputs(
        y_true, y_pred, sensitive_attr, task_type="regression", missing_strategy=missing_strategy
    )

    gm = GroupManager(sensitive_attr, min_group_size=min_group_size)
    _warn_dropped_groups(gm)
    valid_groups = gm.get_valid_groups()

    if len(valid_groups) < 2:
        # No pair, so not one Cohen's d was estimated. The return type is a dict
        # of pairs and there is no third value to put in it, so the empty result
        # must DISCLOSE instead, exactly as GroupManager.get_invalid_groups does
        # for its own vacuous empty list. Measured 2026-09-27 on a
        # single-level protected attribute (80 rows, one group): this returned {}
        # with ZERO warnings, which a caller iterating the pairs reads as "no
        # disparity of any magnitude between any pair". _warn_dropped_groups
        # covers only a PARTIAL drop, so the one-level case was fully silent.
        warnings.warn(
            f"compute_regression_effect_sizes: {len(valid_groups)} group(s) meet "
            f"min_group_size={min_group_size} (sizes: {gm.get_group_sizes()}), so no "
            f"pair exists and NO effect size was computed. The empty result means "
            f"nothing was examined, not that no disparity was found.",
            UserWarning,
            stacklevel=2,
        )
        return {}

    results = {}

    for i, g1 in enumerate(valid_groups):
        for g2 in valid_groups[i + 1 :]:
            mask1 = gm.get_mask(g1)
            mask2 = gm.get_mask(g2)

            pred1 = y_pred[mask1]
            pred2 = y_pred[mask2]
            residual1 = y_true[mask1] - pred1
            residual2 = y_true[mask2] - pred2

            # AN ERROR THAT IS CONSTANT WITHIN A GROUP IS CONSTANT ONLY UP TO
            # ROUNDING, AND ITS EFFECT SIZE WAS PUBLISHED AS 6.9e15.
            # BGL5 A-evaluation-3, 2026-09-29. The residual is COMPUTED here, not
            # handed in, so its resolution is set by the magnitude of the operands
            # it is subtracted from and not by its own: `y_true - y_pred` at 1e6
            # cannot resolve anything below about 1.2e-10, however small the
            # residual. IEEE subtraction is exactly rounded, so the whole spread of
            # a within-group-constant error is a couple of ulps at the operand
            # magnitude, and `constant_atol` is that bound handed to the one place
            # that decides degeneracy. Measured before this change, 80 rows in two
            # groups of 40 whose error is exactly 0.0 and exactly 50.0, predictions
            # with real variance:
            #   before: {'cohens_d_predictions': -1.5275,
            #            'cohens_d_residuals': -6948356750493589.0,
            #            'interpretation': 'large', 'mean_residual_diff': -50.0}
            #           with ZERO warnings, and no label on the residual d at all
            #   after:  the same measured -1.5275 and its 'large', plus
            #           'cohens_d_residuals': nan, 'interpretation_residuals':
            #           'not interpretable (effect size is nan, not a measured
            #           value)' and the cohens_d warning naming the 50.0 separation
            # 4 ulps, not 1: `np.spacing` is constant across a binade, so one ulp
            # at the operands' magnitude can be a quarter of an ulp at the largest
            # value actually reached, and a residual assembled by a handful of
            # operations rather than a single subtraction carries a few of them.
            # A real error distribution clears this by ten orders of magnitude.
            #
            # BOTH ARMS, NOT ONE, AND THE BOUND GOES ABOVE THE ARM SELECTION.
            # B4 tier-1 audit, 2026-09-30. This tolerance used to be computed
            # BETWEEN the two cohens_d calls and handed to the residual one only,
            # so the PREDICTION arm kept cohens_d's default relative bound, scaled
            # by the predictions' own (tiny) magnitude, and published a fabricated
            # standardised effect from exactly the same rounding noise. The
            # operand scale is a property of THE ARITHMETIC THAT PRODUCED BOTH
            # arrays and not of the residual: y_pred comes out of the caller's
            # model over the same values y_true is recorded in, so the resolution
            # bound applies to it too. The `_DEGENERATE_DENOMINATOR_D` band below
            # catches only the part of this that is absurd on its face; a small
            # enough between-group gap over the same degenerate denominator lands
            # INSIDE the conventional bands and was graded silently.
            #
            # Measured before this change, y_true recorded at the magnitude the
            # model's arithmetic ran at (`base = np.linspace(1e6, 1e8, n)`) and
            # per-group predictions `(base + 0.1) - base` against
            # `(base + 0.1000001) - base`, i.e. two arrays each constant to 7.5e-9
            # where one ulp at 1e8 is 1.49e-8, separated by 1e-7:
            #   before: cohens_d_predictions -40.91, interpretation 'large',
            #           ZERO warnings, at n = 31, 40, 57 and 100 alike. The 1e3
            #           band cannot reach a fabricated d of 41.
            #   after:  cohens_d_predictions nan, interpretation 'not interpretable
            #           (effect size is nan, not a measured value)', and the
            #           cohens_d warning naming the 1e-7 separation.
            # The base must SPAN BINADES for the noise to exist at all: np.spacing
            # is constant inside one, so `(base + c) - base` rounds identically for
            # every element and the spread comes out exactly 0.0.
            operand_scale = max(
                float(np.max(np.abs(y_true[mask1 | mask2]))),
                float(np.max(np.abs(y_pred[mask1 | mask2]))),
            )
            # NEVER TIGHTER THAN cohens_d's OWN DEFAULT, and that is enforced THERE
            # rather than here: four ulps at the operand magnitude is about 9e-16 of
            # it while the default relative bound is _CONSTANT_SPREAD_REL_TOL (1e-12)
            # of the values handed in, so for an array whose own magnitude IS the
            # operand magnitude this bound is a thousand times tighter and, passed as
            # a replacement, would have REMOVED coverage. cohens_d now takes the
            # larger of the two. Scaling this one by operand_scale instead was tried
            # first and was worse: it made atol 1e-4, which then swallowed a real
            # 1e-7 mean separation into the "genuine zero effect" branch and
            # published d = 0.0 graded "negligible", i.e. it traded one fabrication
            # for a neutral-value one.
            operand_atol = 4.0 * float(np.spacing(operand_scale))

            # Cohen's d for predictions
            d_pred = cohens_d(pred1, pred2, constant_atol=operand_atol)

            # Cohen's d for residuals (error bias)
            d_residual = cohens_d(residual1, residual2, constant_atol=operand_atol)

            # Interpretation.
            # BGL-5 (2026-09-27). `abs(nan) < 0.2` is False, and so is every
            # later rung, so an effect size that was never computed fell out of
            # the BOTTOM of this ladder as "large": the strongest verdict this
            # field can carry, about nothing at all. Measured on 80 rows, two
            # groups of 40 whose predictions are each CONSTANT (130 and 100), so
            # `cohens_d` returns NaN deliberately and warns that "the
            # standardising denominator is zero":
            #   before: {'cohens_d_predictions': nan, 'cohens_d_residuals': nan,
            #            'interpretation': 'large', 'mean_pred_diff': 30.0, ...}
            #   after:  the same dict with 'interpretation': 'not interpretable
            #            (effect size is nan, not a measured value)'
            # The measured fields are untouched: two groups of 40 with real
            # variance still report interpretation 'small' at d = 0.2182.
            # The classification twin of this ladder was fixed for exactly this
            # on 2026-09-16 (classification.py, BGL-S2, "Grade only a finite
            # value"); this copy never got the guard, and the wording is kept
            # identical to it so the two surfaces read the same.
            # A STANDARDISED EFFECT THIS LARGE IS A STATEMENT ABOUT THE DENOMINATOR.
            # B4 tier-1 audit, 2026-09-30. The `constant_atol` added above reaches
            # only the RESIDUAL arm, because it is derived from the operands the
            # residual is subtracted from. `d_pred` has no such handle: the caller
            # computed the predictions and we cannot see what they were computed
            # FROM, so no tolerance derived from the data we hold can recognise
            # their rounding noise as noise.
            #
            # Measured with `base = np.linspace(1e6, 1e8, 40)` and predictions
            # `(base + 0.1) - base` against `(base + 0.2) - base`, which are 0.1 and
            # 0.2 carrying a spread of 7.5e-9 inherited from 1e8 arithmetic:
            #   cohens_d_predictions = -37430695.85, interpretation 'large',
            #   ZERO warnings
            # The base must SPAN BINADES for this to arise at all: np.spacing is
            # constant within one, so `(base + c) - base` rounds identically for
            # every element and the spread comes out exactly zero. Two earlier
            # attempts to reproduce this failed for precisely that reason.
            #
            # The value is arithmetically correct for the arrays as handed in, so
            # it is PUBLISHED rather than refused: refusing would discard a real
            # computation on a guess about provenance. What is corrected is the
            # LABEL. No standardised effect in any real comparison is a million:
            # such a number always means the within-group spread is negligible
            # beside the between-group gap, which is a fact about resolution and
            # not about fairness. The bound is deliberately far above any
            # conventional band (Cohen calls 0.8 large, and 2.0 is already
            # extraordinary) so that nothing a real distribution produces can reach
            # it, and the sentence says which quantity is degenerate.
            _DEGENERATE_DENOMINATOR_D = 1e3

            def interpret(d):
                if not np.isfinite(d):
                    return f"not interpretable (effect size is {d}, not a measured value)"
                d_abs = abs(d)
                if d_abs >= _DEGENERATE_DENOMINATOR_D:
                    return (
                        f"not interpretable (|d| = {d_abs:.3g} means the within-group "
                        "spread is negligible beside the between-group gap, so the "
                        "standardising denominator is resolution rather than variation)"
                    )
                if d_abs < 0.2:
                    return "negligible"
                elif d_abs < 0.5:
                    return "small"
                elif d_abs < 0.8:
                    return "medium"
                else:
                    return "large"

            for _which, _d in (("predictions", d_pred), ("residuals", d_residual)):
                if np.isfinite(_d) and abs(_d) >= _DEGENERATE_DENOMINATOR_D:
                    warnings.warn(
                        f"compute_regression_effect_sizes: {g1} vs {g2} "
                        f"cohens_d_{_which} is {_d:.6g}. A standardised effect of "
                        "that size means the within-group spread is negligible "
                        "beside the between-group gap, so the denominator is the "
                        "resolution of the numbers and not variation in them. The "
                        "value is published because it is arithmetically correct "
                        "for the arrays supplied, and it is NOT a meaningful "
                        "effect size.",
                        UserWarning,
                        stacklevel=2,
                    )

            results[f"{g1}_vs_{g2}"] = {
                "cohens_d_predictions": d_pred,
                "cohens_d_residuals": d_residual,
                "interpretation": interpret(d_pred),
                # `interpret` was applied to d_pred ONLY, so the residual effect
                # size, which is the error-bias finding this function exists to
                # report, carried no magnitude band and no refusal: a reader had
                # a bare float and no statement of whether it was measured. Its
                # own label, from the same three-state ladder.
                "interpretation_residuals": interpret(d_residual),
                "mean_pred_diff": np.mean(pred1) - np.mean(pred2),
                "mean_residual_diff": np.mean(residual1) - np.mean(residual2),
                "group1_size": len(pred1),
                "group2_size": len(pred2),
            }

    return results


def pricing_disparity(
    price: ArrayLike,
    sensitive_attr: ArrayLike,
    controls: Optional[ArrayLike] = None,
    *,
    min_group_size: int = 30,
) -> float:
    """Pricing disparity: the adjusted difference in a continuous priced outcome (APR / note
    rate / premium) across groups AFTER controlling for legitimate risk factors.

    Binary fairness metrics cannot measure price. The group effect is estimated JOINTLY: the
    price is regressed (OLS) on the bona-fide controls AND a full set of group indicators, and
    the metric is the maximum pairwise difference of the group coefficients, i.e. the
    prohibited-basis pricing effect the controls do not explain. This is the
    Frisch-Waugh-Lovell partialling-out estimand of standard fair-lending regression practice
    (Ross & Yinger 2002): equivalently, residualize BOTH the price and the group indicator on
    the controls. Fitting the controls WITHOUT the group indicators and reading the
    between-group residual-mean gap (the previous behaviour) is downward-biased by the factor
    (1 - R^2 of group on controls) whenever the controls correlate with the protected
    attribute, which is the realistic case and biases toward PASS. With no controls the joint
    fit reduces to the raw mean-price difference. The lending profile co-seals this where the
    scope covers price (an approve/decline-only scope omits it).

    Args:
        price: continuous priced outcome (e.g. APR).
        sensitive_attr: protected attribute.
        controls: legitimate risk covariates (1D or 2D) to control for; None = raw price.
        min_group_size: minimum size for a protected group to be assessed.

    Returns:
        Max pairwise adjusted group-effect (or raw mean-price) difference; NaN (insufficient
        evidence) when fewer than 2 groups are assessable or the group effect is not
        identified (controls collinear with the group indicators, e.g. a perfect proxy).

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: pricing_disparity. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    y = np.asarray(price, dtype=float)
    a = np.asarray(sensitive_attr)
    if len(y) != len(a):
        raise ValueError("price and sensitive_attr must have the same length")
    effects = _pricing_group_effects(y, a, controls, min_group_size)
    if effects is None:
        return float("nan")
    return max(effects.values()) - min(effects.values())


def _pricing_group_effects(
    y: np.ndarray,
    a: np.ndarray,
    controls: Optional[ArrayLike],
    min_group_size: int,
    warn_missing: bool = True,
) -> Optional[Dict[Any, float]]:
    """The adjusted price effect of every assessable group (the raw mean price
    without controls), or None when the gap is unmeasurable: fewer than two
    assessable groups, or a group effect the controls leave unidentified."""
    # A ROW WITHOUT A PRICE IS NOT IN ANY GROUP'S MEAN (G2 audit, 2026-12-01). The
    # groups were formed over every row, so a group whose prices were all missing
    # stayed "assessable" with a NaN mean, and max() / min() over {A: 4.6, B: nan}
    # both return 4.6: the gap was published as 0.0, perfect parity, with n_groups
    # 2. Rows without a finite price (or control) leave before the groups are
    # counted, so such a group falls under min_group_size and is reported dropped.
    keep = np.isfinite(y)
    C = None
    if controls is not None:
        C = np.asarray(controls, dtype=float)
        if C.ndim == 1:
            C = C.reshape(-1, 1)
        if len(C) != len(y):
            raise ValueError("controls and price must have the same length")
        keep &= np.isfinite(C).all(axis=1)
    if not keep.all() and warn_missing:
        import pandas as pd

        kept = set(a[keep].tolist())
        lost = [g for g in dict.fromkeys(a.tolist()) if not pd.isna(g) and g not in kept]
        warnings.warn(
            f"pricing_disparity: {int((~keep).sum())} of {len(y)} row(s) have no finite price "
            "or control and are left out before the groups are compared"
            + (f"; group(s) {lost} have no priced row left and are not compared." if lost else "."),
            UserWarning,
        )
    if not keep.all():
        y, a = y[keep], a[keep]
        C = None if C is None else C[keep]
    gm = GroupManager(a, min_group_size=min_group_size)
    _warn_dropped_groups(gm)
    valid_groups = gm.get_valid_groups(warn_if_empty=False)
    # Fewer than two assessable groups: the adjusted price gap is unmeasurable -> NaN
    # (insufficient evidence), never a false-fair 0.0 that would seal price parity.
    if len(valid_groups) < 2:
        return None

    if C is None:
        return {g: float(np.mean(y[gm.get_mask(g)])) for g in valid_groups}

    # Joint fit: price ~ group indicators + controls. EVERY group present gets its own
    # indicator (the one-hot block spans the intercept), including groups below
    # min_group_size, so that no group's direct price effect can leak into the control
    # coefficients; only the coefficients of assessable groups are compared. Estimating
    # the controls WITHOUT the indicators lets correlated controls absorb part of the
    # group effect (omitted-group-regressor attenuation), understating the disparity.
    D = np.column_stack([gm.get_mask(g).astype(float) for g in gm.groups])
    X = np.column_stack([D, C])
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < X.shape[1]:
        # The controls are exactly collinear with the group indicators (e.g. a control IS
        # the protected attribute, or is constant within groups). The adjusted group effect
        # is then unidentified; any split between controls and indicators is arbitrary.
        # Report NaN (insufficient evidence), never an arbitrary minimum-norm number.
        warnings.warn(
            "pricing_disparity: controls are collinear with the group indicators, so the "
            "adjusted group effect is not identified; returning NaN.",
            UserWarning,
        )
        return None
    return {g: float(beta[i]) for i, g in enumerate(gm.groups) if g in valid_groups}


def pricing_disparity_with_ci(
    price: ArrayLike,
    sensitive_attr: ArrayLike,
    controls: Optional[ArrayLike] = None,
    *,
    min_group_size: int = 30,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    random_state: Optional[int] = None,
) -> StatisticalResult:
    """Confidence interval for the adjusted pricing disparity (the lending co-sealed price
    metric). Bootstraps over row indices, stratified by the protected attribute; the joint OLS
    fit (controls plus group indicators) is refit on each resample so the CI reflects the
    control-estimation uncertainty too. The seal gates on the whole CI lying within the
    pre-registered price band (TOST equivalence).

    INTERVAL CONSTRUCTION (changed 2026-11-29, P4). The disparity is the largest
    pairwise gap between group effects, a folded spread that cannot go below zero,
    and its percentile interval never reached zero: at equal prices in every group
    it covered the true 0 in 0 of 300 samples (two groups of 200, and three groups),
    so a model with no price effect at all was "significant". Each pair's SIGNED
    effect difference is now bootstrapped (percentile, at the Bonferroni level over
    the pairs when there are more than two groups) and the pairwise intervals are
    folded onto the spread, the construction the rate disparities use. Measured
    after: 0.97 at parity with two groups and 0.94 with three, 0.94 to 0.99 at real
    gaps (300 and 150 samples). Re-derive a price band registered against the old
    upper bound.

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. An independent
    check has argued with that judgement and upheld it. The pin was sabotage-
    checked: it was shown to go red when the defect is reintroduced, so it can fail.
    This does NOT establish that its statistics are accurate, nor that the pin
    covers every scenario.

    Ledger row: pricing_disparity_with_ci. See docs/BETA_GO_LIVE_PLAN.md for the
    batch definitions.
    (end Beta Go-Live proof status)
    """
    y = np.asarray(price, dtype=float)
    a = np.asarray(sensitive_attr)
    C = None if controls is None else np.asarray(controls, dtype=float)
    confidence_level = validate_confidence_level(confidence_level)

    # The rows without a price are announced once, for the full sample, and not
    # again by every bootstrap replicate.
    def effects_of(i: np.ndarray, warn_missing: bool = False) -> Optional[Dict[Any, float]]:
        ci = None if C is None else (C[i] if C.ndim == 1 else C[i, :])
        return _pricing_group_effects(y[i], a[i], ci, min_group_size, warn_missing)

    def stat(i: np.ndarray) -> float:
        e = effects_of(i)
        return float("nan") if e is None else max(e.values()) - min(e.values())

    full = effects_of(np.arange(len(y)), warn_missing=True) if len(y) == len(a) else None
    if full is None:
        # Unmeasurable on the full sample (or the arrays disagree): the resampler
        # carries the NaN refusal and its reasons, unchanged.
        return bootstrap_over_index(
            len(y),
            stat,
            groups=a,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            random_state=random_state,
        )

    # PAIRWISE SIGNED INTERVALS, FOLDED (see the docstring). The stratified
    # resample keeps every group's size, so the groups assessable on the full
    # sample stay assessable in every replicate.
    from itertools import combinations

    pairs = list(combinations(sorted(full, key=str), 2))
    pair_level = 1.0 - (1.0 - confidence_level) / len(pairs)
    pair_results = []
    for g, h in pairs:

        def diff(i: np.ndarray, g: Any = g, h: Any = h) -> float:
            e = effects_of(i)
            return float("nan") if e is None else e[g] - e[h]

        pair_results.append(
            bootstrap_over_index(
                len(y),
                diff,
                groups=a,
                n_bootstrap=n_bootstrap,
                confidence_level=pair_level,
                random_state=random_state,
            )
        )
    point = max(full.values()) - min(full.values())
    bounds = [(r.lower_bound, r.upper_bound) for r in pair_results]
    measured = all(math.isfinite(lo) and math.isfinite(hi) for lo, hi in bounds)
    if measured:
        lower, upper = _aggregate_pairs(bounds, "difference")
        lower, upper = min(lower, point), max(upper, point)
    else:
        lower = upper = float("nan")
    method = (
        "stratified_bootstrap_signed_pair"
        if len(pairs) == 1
        else "stratified_bootstrap_pairwise_bonferroni"
    )
    return StatisticalResult(
        point_estimate=point,
        lower_bound=float(lower),
        upper_bound=float(upper),
        interval_type=IntervalType.CONFIDENCE,
        confidence_level=confidence_level,
        method=method,
        sample_size=len(y),
        n_bootstrap=min(r.n_bootstrap for r in pair_results),
        standard_error=pair_results[0].standard_error if len(pairs) == 1 else None,
        null_value=0.0,
        metadata={
            "interval_method": method,
            "statistic": "max_minus_min",
            "n_groups": len(full),
            "n_pairs": len(pairs),
            "per_pair_confidence_level": pair_level,
            "simultaneous": len(pairs) > 1,
            "pair_intervals": {
                f"{g} - {h}": [r.lower_bound, r.upper_bound]
                for (g, h), r in zip(pairs, pair_results)
            },
            **(
                {}
                if measured
                else {
                    "interval_not_estimated": True,
                    "reason": "a pairwise interval could not be estimated",
                }
            ),
        },
    )


# ---------------------------------------------------------------------------
# G-22: a governed legitimate-factor regression for continuous outcomes
# ---------------------------------------------------------------------------

#: Residual spread, relative to the outcome's magnitude, at or below which a
#: legitimate-factor fit is exact and its residuals are rounding noise. Real pay or
#: price data has a residual spread many orders of magnitude above this; rounding in
#: a least-squares fit stays near 1e-15 of the operands even for ill-conditioned
#: factors, so 1e-9 separates the two with room on both sides.
_EXACT_FIT_REL_TOL = 1e-9

#: Ratings of :func:`legitimate_factor_gap`, in the order of severity.
LIMIT_EXCEEDED = "limit_exceeded"
TARGET_EXCEEDED = "target_exceeded"
NOT_FLAGGED = "not_flagged"

#: Said by every result: what the test does not rule out, and what it is not.
LEGITIMATE_FACTOR_GAP_STATEMENT = (
    "Discrimination at the level of a group or of an individual is not ruled out by this "
    "result. This is a reimplementation of a published method (semi-logarithmic regression on a "
    "fixed set of legitimate factors with a limit and a target value, after the FOGE Logib "
    "Module 1 guideline); it is not the official tool and its result is not an official result."
)

#: The EU Pay Transparency Directive's trigger as far as it could be confirmed.
EU_WORDING_NOTE = (
    "Directive (EU) 2023/970, Article 10(1): a joint pay assessment follows a gap of 5% in a "
    "category of workers that is not justified by objective, gender-neutral criteria. Whether "
    "the text reads 'at least 5%' or 'more than 5%' could not be confirmed, so both readings "
    "are given; the raw gap here is the starting figure, before any justification."
)


@dataclass(frozen=True)
class LegitimateFactor:
    """One factor a pay (or price, or limit) difference may legitimately follow.

    Attributes:
        column: The column holding the factor.
        basis: Why the factor is legitimate, in writing (a law, a domain norm,
            a business necessity, an ethical rule). Required: a factor nobody
            can justify is not a legitimate factor.
        kind: ``"numeric"`` (entered as is), ``"categorical"`` (one indicator
            per level but the first) or ``"auto"`` (numeric when the column
            is numeric).
        squared: Also enter the square of a numeric factor (as experience
            usually is).
    """

    column: str
    basis: str
    kind: str = "auto"
    squared: bool = False

    def __post_init__(self) -> None:
        # An absent column name is refused here, not three calls later (G2 audit,
        # 2026-12-01): str(None) is "None" and str(nan) is "nan", both truthy, so
        # a factor with column None or NaN (an empty cell in a factor sheet) was
        # built and only legitimate_factor_gap refused it, as a missing column.
        # An integer name (a frame built from an array) is a real name.
        from ._validation import _is_absent

        if (
            isinstance(self.column, (bool, np.bool_))
            or _is_absent(self.column)
            or not str(self.column).strip()
        ):
            raise ValueError(f"LegitimateFactor: column must be named, got {self.column!r}")
        # isinstance first (P2 audit, 2026-11-29): str(None).strip() is "None"
        # and str(nan) is "nan", both truthy, so a basis of None, NaN (an empty
        # cell in a factor sheet) or 5 passed this check and legitimate_factor_gap
        # rated a gap "at equal declared factors" over a factor nobody justified.
        # The free-text rule (G2-R re-audit, 2026-12-01): a basis of 'nan' (the
        # text pandas writes for an empty cell) or 'N/A' is no basis either.
        from ..._favourable import free_text_is_absent

        if free_text_is_absent(self.basis):
            raise ValueError(
                f"LegitimateFactor '{self.column}': a written legitimacy basis is required "
                f"(a non-empty text), got {self.basis!r}"
            )
        if self.kind not in ("auto", "numeric", "categorical"):
            raise ValueError("LegitimateFactor: kind must be 'auto', 'numeric' or 'categorical'")


@dataclass(frozen=True)
class LegitimateFactorSet:
    """A fixed, versioned, published list of legitimate factors.

    The set is an object rather than a free list of columns so that a result
    can name exactly which factors, on which written basis, it was adjusted
    for, and so that two results can be told apart when the set changed.

    Attributes:
        name: What the set is for (``"pay, company-wide"``).
        version: The set's version, echoed by every result.
        factors: The factors, each with its basis.
    """

    name: str
    version: str
    factors: Tuple[LegitimateFactor, ...]

    def __post_init__(self) -> None:
        if not self.factors:
            raise ValueError("LegitimateFactorSet: at least one factor is required")
        cols = [f.column for f in self.factors]
        if len(set(cols)) != len(cols):
            raise ValueError("LegitimateFactorSet: a column appears twice")
        # The same str() trap for the NAME (G2 audit, 2026-12-01): None, '' and NaN
        # (an empty sheet cell) were accepted, and every result echoed "At equal
        # declared factors (nan, version 1)", which cannot tell two sets apart; a
        # NaN name also made the whole gap result fail strict JSON.
        #
        # A NAME IS A LABEL (G2-R2 re-audit, 2026-12-01): the free-text rule refused
        # 'NA', a region (North America), as a set name. The name rule keeps a bare
        # code and still refuses 'N/A', '(none)' and the group-label absences.
        from ..._favourable import name_text_is_absent

        if name_text_is_absent(self.name):
            raise ValueError(
                f"LegitimateFactorSet: a name is required (a non-empty text), got {self.name!r}"
            )
        # The same str() trap: version None or NaN read "None" / "nan" and every
        # result echoed "version None", which cannot tell two sets apart. A numpy
        # number (a version read from a pandas cell, np.int64(3)) is a number too;
        # it was refused while 3 passed (G2 audit, 2026-12-01).
        if (
            self.version is None
            or isinstance(self.version, (bool, np.bool_))
            or not isinstance(self.version, (str, int, float, np.integer, np.floating))
            or (
                isinstance(self.version, (float, np.floating))
                and not math.isfinite(float(self.version))
            )
            or not str(self.version).strip()
        ):
            raise ValueError(
                f"LegitimateFactorSet: a version is required (a text or a number), got "
                f"{self.version!r}"
            )

    @_json_boundary
    def to_dict(self) -> Dict[str, Any]:
        """The set as plain data, as every result echoes it."""
        return {
            "name": self.name,
            "version": self.version,
            "factors": [
                {"column": f.column, "basis": f.basis, "kind": f.kind, "squared": f.squared}
                for f in self.factors
            ],
        }


def _factor_design(data: Any, factor_set: LegitimateFactorSet) -> Tuple[np.ndarray, List[str]]:
    """The factors' design columns (no constant) and their names."""
    import pandas as pd

    parts: List[np.ndarray] = []
    names: List[str] = []
    for f in factor_set.factors:
        v = data[f.column]
        numeric = pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v)
        if f.kind == "numeric" or (f.kind == "auto" and numeric):
            x = pd.to_numeric(v, errors="coerce").to_numpy(dtype=float)
            parts.append(x[:, None])
            names.append(f.column)
            if f.squared:
                parts.append((x**2)[:, None])
                names.append(f"{f.column}^2")
        else:
            d = pd.get_dummies(v.astype(str), prefix=f.column, drop_first=True, dtype=float)
            parts.append(d.to_numpy())
            names.extend(d.columns.astype(str))
    return (np.column_stack(parts) if parts else np.empty((len(data), 0))), names


def legitimate_factor_gap(
    outcome: Any,
    group: Any,
    factor_set: LegitimateFactorSet,
    *,
    data: Any,
    focal: Any,
    comparison: Any = None,
    log_outcome: bool = True,
    limit: float = 0.05,
    target: float = 0.025,
    min_records: int = 50,
    alpha: float = 0.05,
    confidence: float = 0.95,
    effect_scale: str = "log_points",
    category: Optional[str] = None,
) -> Dict[str, Any]:
    """The group gap left after a fixed set of legitimate factors, rated on a limit.

    A semi-logarithmic OLS of the outcome (pay, price, credit limit) on the
    factors of ``factor_set`` and an indicator of ``focal``. The indicator's
    coefficient is the gap at equal factors; a two-tailed t-test asks whether
    it differs from zero. The rating follows the FOGE Logib Module 1
    guideline (2026.2): ``limit_exceeded`` when the gap is statistically
    significant and larger than ``limit`` in either direction,
    ``target_exceeded`` when significant and larger than ``target``,
    ``not_flagged`` otherwise. Fewer than ``min_records`` valid records, or a
    group without records, refuse.

    Beside it, the raw mean gap the EU Pay Transparency Directive starts from,
    overall and per ``category`` of workers, with the "at least" and the
    "more than" 5% reading both given.

    Args:
        outcome: The outcome per row (must be positive when ``log_outcome``).
        group: The group per row.
        factor_set: The versioned set of legitimate factors.
        data: The frame holding the factor columns (and ``category``), row
            for row with ``outcome`` and ``group``.
        focal: The group whose gap is read (the coefficient is focal against
            everyone else in ``comparison``).
        comparison: The other group; defaults to every row not in ``focal``.
        log_outcome: Fit the logarithm of the outcome (semi-log, the default);
            False fits the outcome itself and the gap is in outcome units.
        limit: The limit value (0.05).
        target: The target value (0.025).
        min_records: Fewest valid records the test runs on (50).
        alpha: Level of the two-tailed test.
        confidence: Level of the interval.
        effect_scale: How a semi-log coefficient is read as a share:
            ``"log_points"`` (the coefficient itself, the usual reading) or
            ``"exact"`` (exp(coefficient) - 1). Both are always reported;
            this picks the one rated against the limit and the target.
        category: Optional column of ``data`` with the category of worker
            for the EU raw gap.

    Returns:
        A dict with ``available``, ``status`` (one of the three ratings, or
        ``could_not_check`` with ``reason``), ``mark`` (``red``, ``amber`` or
        ``none``), ``factor_set`` (echoed with its version), ``n``,
        ``n_per_group``, ``coefficient`` (value, standard error, interval,
        t, df, p-value), ``effect`` (``log_points`` and ``exact``, each with
        interval, and ``rated_on``), ``significant``, ``direction``
        (``focal_lower`` or ``focal_higher``), ``r_squared``, ``limit``,
        ``target``, ``eu_raw_gap`` (overall and per category), ``statement``
        (what is not ruled out and that this is not the official tool) and
        ``reading``.
    """
    import pandas as pd
    from scipy import stats

    from ._statistics import validate_alpha, validate_parameter
    from ._validation import matches_value

    if not isinstance(factor_set, LegitimateFactorSet):
        raise TypeError("factor_set must be a LegitimateFactorSet, not a free list of columns")
    # alpha=NaN made significant False and a red limit breach (p 8e-33) read
    # not_flagged; confidence=NaN gave the interval [nan, nan] beside a kept
    # rating (P2 audit, 2026-11-29).
    alpha = validate_alpha(alpha, fn="legitimate_factor_gap")
    confidence = validate_parameter(confidence, "confidence", fn="legitimate_factor_gap")
    if effect_scale not in ("log_points", "exact"):
        raise ValueError("effect_scale must be 'log_points' or 'exact'")
    if not 0 < target <= limit:
        raise ValueError("target must be positive and no larger than limit")
    missing = [f.column for f in factor_set.factors if f.column not in data.columns]
    if category is not None and category not in data.columns:
        missing.append(category)
    if missing:
        raise ValueError(f"legitimate_factor_gap: {missing} are not columns of data")
    frame = data.reset_index(drop=True)
    y = pd.to_numeric(pd.Series(outcome).reset_index(drop=True), errors="coerce")
    g_raw = pd.Series(group).reset_index(drop=True)
    g = g_raw.map(lambda v: None if pd.isna(v) else str(v))
    if not (len(y) == len(g) == len(frame)):
        raise ValueError("outcome, group and data must have the same length")
    f_s = str(focal)
    # The groups are matched by value (_validation.matches_value): a 0.0/1.0
    # group column (pandas stores floats once a value is missing) holds no row
    # whose text is "1", so focal=1 found no focal record and refused.
    focal_rows = pd.Series(matches_value(g_raw, focal))
    in_scope = (
        g.notna()
        if comparison is None
        else focal_rows | pd.Series(matches_value(g_raw, comparison))
    )
    X_all, names = _factor_design(frame, factor_set)
    valid = in_scope & y.notna() & pd.Series(np.isfinite(X_all).all(axis=1))
    if log_outcome:
        valid &= y > 0
    n_invalid = int((in_scope & ~valid).sum())
    base: Dict[str, Any] = {
        "test": "legitimate_factor_gap",
        "method": "OLS of the "
        + ("logarithm of the outcome" if log_outcome else "outcome")
        + " on the declared factors and a group indicator; two-tailed t-test against zero",
        "factor_set": factor_set.to_dict(),
        "focal_group": f_s,
        "comparison_group": "every other group" if comparison is None else str(comparison),
        "limit": float(limit),
        "target": float(target),
        "min_records": int(min_records),
        "n_invalid": n_invalid,
        "statement": LEGITIMATE_FACTOR_GAP_STATEMENT,
    }
    is_f = focal_rows[valid].to_numpy()
    n = int(valid.sum())
    base["n"] = n
    base["n_per_group"] = {"focal": int(is_f.sum()), "comparison": int((~is_f).sum())}
    base["eu_raw_gap"] = _eu_raw_gap(
        y[valid], is_f, frame.loc[valid.to_numpy(), category] if category is not None else None
    )
    if n < min_records:
        return {
            "available": False,
            "status": "could_not_check",
            "mark": "none",
            "reason": f"{n} valid records, fewer than the {min_records} the test needs",
            **base,
        }
    if is_f.sum() == 0 or (~is_f).sum() == 0:
        return {
            "available": False,
            "status": "could_not_check",
            "mark": "none",
            "reason": "one of the two groups has no valid record",
            **base,
        }
    yy = np.log(y[valid].to_numpy(dtype=float)) if log_outcome else y[valid].to_numpy(float)
    X = np.column_stack([np.ones(n), X_all[valid.to_numpy()], is_f.astype(float)])
    beta, _res, rank, _sv = np.linalg.lstsq(X, yy, rcond=None)
    rank = int(rank)
    p = X.shape[1]
    df_resid = n - p
    if rank < p or df_resid <= 0:
        return {
            "available": False,
            "status": "could_not_check",
            "mark": "none",
            "reason": (
                "the factors and the group indicator are collinear or outnumber the records, "
                "so the group coefficient is not identified"
            ),
            **base,
        }
    resid = yy - X @ beta
    # AN EXACT FIT LEAVES ONLY ROUNDING IN THE RESIDUALS (G2 audit, 2026-12-01).
    # When the outcome is constant, or exactly determined by the declared factors
    # (a pay scale), the residuals and the group coefficient's standard error are
    # floating-point residue (~1e-16), and their ratio was published as a test:
    # significant True, focal_lower, p 3.9e-05 for a constant pay, with r_squared
    # -10.9. The guard below caught only a residual of exactly 0. A residual spread
    # within _EXACT_FIT_REL_TOL of the outcome's own magnitude is no residual at all.
    #
    # BUT AN EXACT FIT IS NOT ALWAYS AN EMPTY ONE (G2-R re-audit, 2026-12-01). The
    # guard above refused every exact fit, including an exact pay scale on which
    # the focal group is paid a fixed amount or share less (1000 + 30*exp - 150*B):
    # a real, fully observed gap became "nothing to test". When the fit is exact the
    # group coefficient is not an estimate with sampling noise, it is the gap
    # itself, read off records that all sit on the declared scale. So the gap is
    # measured deterministically (standard error 0, interval a point, no test), and
    # only a coefficient that is itself rounding noise (a constant outcome, or a
    # gap-free scale) is refused: there residual noise is all there is.
    resid_scale = float(np.sqrt(float(resid @ resid) / n))
    outcome_scale = float(np.max(np.abs(yy))) if n else 0.0
    exact_fit = resid_scale <= _EXACT_FIT_REL_TOL * outcome_scale
    if exact_fit and abs(float(beta[-1])) <= _EXACT_FIT_REL_TOL * max(outcome_scale, 1.0):
        return {
            "available": False,
            "status": "could_not_check",
            "mark": "none",
            "reason": (
                "the declared factors and the group indicator fit the outcome exactly (the "
                "residuals are rounding noise, root mean square "
                f"{resid_scale:.3g}) and the group coefficient is rounding noise too, so "
                "there is neither a gap nor a standard error to test it against; a constant "
                "outcome or an exact pay scale without a group difference leaves nothing to test"
            ),
            **base,
        }
    if exact_fit:
        return _exact_scale_gap(
            float(beta[-1]),
            yy,
            X @ beta,
            int(df_resid),
            resid_scale,
            log_outcome=log_outcome,
            effect_scale=effect_scale,
            limit=limit,
            target=target,
            factor_set=factor_set,
            focal=f_s,
            names=names,
            base=base,
        )
    sigma2 = float(resid @ resid) / df_resid
    cov = sigma2 * np.linalg.inv(X.T @ X)
    b = float(beta[-1])
    se = float(math.sqrt(cov[-1, -1]))
    t = b / se if se > 0 else float("nan")
    pval = float(2 * stats.t.sf(abs(t), df_resid)) if math.isfinite(t) else float("nan")
    q = float(stats.t.ppf(0.5 + confidence / 2, df_resid))
    lo, hi = b - q * se, b + q * se
    tss = float(((yy - yy.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / tss if tss > 0 else float("nan")
    effects: Dict[str, Any]
    if log_outcome:
        effects = {
            "log_points": {"value": b, "ci": [lo, hi]},
            "exact": {"value": math.expm1(b), "ci": [math.expm1(lo), math.expm1(hi)]},
        }
        rated = float(effects[effect_scale]["value"])
    else:
        effects = {"outcome_units": {"value": b, "ci": [lo, hi]}}
        rated = b
    if not math.isfinite(pval):
        # No finite p-value (a residual variance of 0) is no test, never "not
        # statistically significant" and not_flagged.
        return {
            "available": False,
            "status": "could_not_check",
            "mark": "none",
            "reason": (
                "the group coefficient has no finite standard error (the factors fit the "
                "outcome exactly), so it cannot be tested"
            ),
            **base,
        }
    significant = bool(pval < alpha)
    size = abs(float(rated))
    if significant and size > limit:
        status, mark = LIMIT_EXCEEDED, "red"
    elif significant and size > target:
        status, mark = TARGET_EXCEEDED, "amber"
    else:
        status, mark = NOT_FLAGGED, "none"
    direction = "focal_lower" if b < 0 else "focal_higher"
    unit = "share" if log_outcome else "outcome units"
    words = {
        LIMIT_EXCEEDED: f"exceeds the limit of {limit:.1%}",
        TARGET_EXCEEDED: f"exceeds the target of {target:.1%} but not the limit",
        NOT_FLAGGED: "is not flagged" + ("" if significant else " (not statistically significant)"),
    }[status]
    if log_outcome:
        reading = (
            f"At equal declared factors ({factor_set.name}, version {factor_set.version}), "
            f"'{f_s}' differs by {float(rated):+.2%} (p {pval:.3g}); the gap {words}. "
            f"{LEGITIMATE_FACTOR_GAP_STATEMENT}"
        )
    else:
        reading = (
            f"At equal declared factors ({factor_set.name}, version {factor_set.version}), "
            f"'{f_s}' differs by {b:+.4g} {unit} (p {pval:.3g}); the gap {words}. "
            f"{LEGITIMATE_FACTOR_GAP_STATEMENT}"
        )
    return {
        "available": True,
        "status": status,
        "mark": mark,
        **base,
        "coefficient": {
            "value": b,
            "se": se,
            "ci": [lo, hi],
            "t": t,
            "df": int(df_resid),
            "pvalue": pval,
            "test": "two-tailed t-test against zero",
        },
        "effect": {**effects, "rated_on": effect_scale if log_outcome else "outcome_units"},
        "significant": significant,
        "direction": direction,
        "r_squared": r2,
        "design_columns": names,
        "reading": reading,
    }


def _exact_scale_gap(
    b: float,
    yy: np.ndarray,
    fitted: np.ndarray,
    df_resid: int,
    resid_scale: float,
    *,
    log_outcome: bool,
    effect_scale: str,
    limit: float,
    target: float,
    factor_set: Any,
    focal: str,
    names: List[str],
    base: Dict[str, Any],
) -> Dict[str, Any]:
    """A gap measured on records that all sit on the declared scale (no residual).

    Every record is reproduced exactly by the factors and the group indicator, so
    the group coefficient is the gap the scale applies, not an estimate: its
    standard error is 0, its interval a point, and no significance test exists
    (``significant`` and ``pvalue`` are None, with the reason). The rating reads
    the size alone, because there is no sampling noise for the gap to be confused
    with.
    """
    if log_outcome:
        effects: Dict[str, Any] = {
            "log_points": {"value": b, "ci": [b, b]},
            "exact": {"value": math.expm1(b), "ci": [math.expm1(b), math.expm1(b)]},
        }
        rated = float(effects[effect_scale]["value"])
    else:
        effects = {"outcome_units": {"value": b, "ci": [b, b]}}
        rated = b
    size = abs(rated)
    if size > limit:
        status, mark = LIMIT_EXCEEDED, "red"
    elif size > target:
        status, mark = TARGET_EXCEEDED, "amber"
    else:
        status, mark = NOT_FLAGGED, "none"
    words = {
        LIMIT_EXCEEDED: f"exceeds the limit of {limit:.1%}",
        TARGET_EXCEEDED: f"exceeds the target of {target:.1%} but not the limit",
        NOT_FLAGGED: "is not flagged",
    }[status]
    shown = f"{rated:+.2%}" if log_outcome else f"{b:+.4g} outcome units"
    reading = (
        f"At equal declared factors ({factor_set.name}, version {factor_set.version}), "
        f"'{focal}' differs by {shown}; the declared factors and the group indicator "
        f"reproduce every record exactly, so this is the gap the scale applies, measured "
        f"without sampling noise (no test is needed or possible); the gap {words}. "
        f"{LEGITIMATE_FACTOR_GAP_STATEMENT}"
    )
    tss = float(((yy - yy.mean()) ** 2).sum())
    return {
        "available": True,
        "status": status,
        "mark": mark,
        **base,
        "exact_fit": True,
        "coefficient": {
            "value": b,
            "se": 0.0,
            "ci": [b, b],
            "t": None,
            "df": df_resid,
            "pvalue": None,
            "test": (
                "none: the factors and the group indicator fit every record exactly "
                f"(residual root mean square {resid_scale:.3g}), so the coefficient is "
                "the scale's own gap, not an estimate"
            ),
        },
        "effect": {**effects, "rated_on": effect_scale if log_outcome else "outcome_units"},
        "significant": None,
        "significance_reason": (
            "no sampling noise: every record sits on the declared scale, so the gap is "
            "observed exactly and a significance test does not apply"
        ),
        "direction": "focal_lower" if b < 0 else "focal_higher",
        "r_squared": 1.0 if tss > 0 else None,
        "design_columns": names,
        "reading": reading,
    }


def _eu_raw_gap(y: Any, is_f: np.ndarray, category: Any) -> Dict[str, Any]:
    """The raw mean gap, overall and per category: (comparison - focal) / comparison."""
    import pandas as pd

    def one(yv: np.ndarray, f: np.ndarray) -> Dict[str, Any]:
        if f.sum() == 0 or (~f).sum() == 0:
            return {"gap": None, "reason": "a group is absent"}
        mf, mc = float(yv[f].mean()), float(yv[~f].mean())
        if mc == 0:
            return {"gap": None, "reason": "the comparison mean is zero"}
        gap = (mc - mf) / mc
        return {
            "n_focal": int(f.sum()),
            "n_comparison": int((~f).sum()),
            "mean_focal": mf,
            "mean_comparison": mc,
            "gap": gap,
            "at_least_5_percent": bool(abs(gap) >= 0.05),
            "more_than_5_percent": bool(abs(gap) > 0.05),
        }

    yv = pd.Series(y).to_numpy(dtype=float)
    out: Dict[str, Any] = {
        "definition": "(mean of the comparison group - mean of the focal group) / mean of the "
        "comparison group, unadjusted",
        "wording_note": EU_WORDING_NOTE,
        "overall": one(yv, is_f),
    }
    if category is not None:
        cat = pd.Series(category).astype(str).to_numpy()
        out["by_category"] = {
            str(k): one(yv[cat == k], is_f[cat == k]) for k in sorted(pd.unique(cat))
        }
    return out
