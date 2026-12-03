"""
Statistical validation utilities for vfairness.

This module provides tools for uncertainty quantification and statistical rigor:
- Bootstrap confidence intervals with stratified sampling
- Bayesian credible intervals for a single PROPORTION (:func:`bayesian_proportion_ci`),
  a two-group PROPORTION GAP (:func:`bayesian_difference_ci`) and a MEAN
  (:func:`bayesian_mean_ci`). The per-group rates take the same route through
  ``get_group_metrics_with_ci(method='bayesian')``. For a RATE disparity (a
  selection, true-positive, false-positive or predictive-value rate compared across
  groups) :func:`compute_metric_with_ci` honours ``method='bayesian'`` with the
  Jeffreys posterior of each group's rate (2026-11-16); for any other metric it
  refuses that method rather than running a bootstrap under its name.
- Intervals chosen by metric type: Wilson for a single rate
  (:func:`wilson_score_interval`), Newcombe for a difference of two rates
  (:func:`newcombe_difference_ci`), Katz for a ratio (:func:`katz_ratio_ci`), the
  stratified bootstrap for metrics without a closed form.
- Multiple comparison corrections (Bonferroni, Benjamini-Hochberg)
- Effect size calculations (Cohen's d, risk ratios, odds ratios)
- Sample-size-based method RECOMMENDATION (:func:`select_method`), which is a
  suggestion read off the group sizes and never a record of what ran. The
  estimator that ran is on ``StatisticalResult.method``.

References:
    - Efron & Tibshirani (1993): Bootstrap Methods
    - Gelman et al. (2013): Bayesian Data Analysis
    - Benjamini & Hochberg (1995): FDR Control
    - Cohen (1988): Statistical Power Analysis
"""

import logging
import math
import sys
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from vfairness._json_boundary import _json_boundary

from ..._coverage_limitations import _bootstrap_ci_limitation, _stratified_limitation
from ..._triage import is_measured
from ...exceptions import ConfigurationError, InvalidDataError

logger = logging.getLogger(__name__)


class IntervalType(Enum):
    """Type of uncertainty interval."""

    CONFIDENCE = "confidence"  # Frequentist bootstrap CI
    CREDIBLE = "credible"  # Bayesian credible interval


@dataclass
class StatisticalResult:
    """
    Container for statistical validation results.

    Clearly distinguishes between confidence intervals (frequentist)
    and credible intervals (Bayesian) to avoid confusion.

    Attributes:
        point_estimate: The computed metric value
        lower_bound: Lower bound of the interval
        upper_bound: Upper bound of the interval
        interval_type: Whether this is a confidence or credible interval
        confidence_level: The confidence/credible level (e.g., 0.95)
        method: Method used for interval estimation
        sample_size: Number of samples used
        n_bootstrap: Number of bootstrap samples (if applicable)
        standard_error: Standard error estimate (if available)
        effect_size: Standardized effect size (if computed)
        effect_size_type: Type of effect size measure
        null_value: The value this metric takes under the parity null, i.e. the
            value ``is_significant`` tests the interval against. 0.0 for a
            DIFFERENCE or spread statistic (the default, and what every metric
            in this package produced before ratios were given a CI); 1.0 for a
            RATIO, whose parity value is 1 and which can never reach 0 from
            above. Declared by the metric that produced the result, because
            nothing downstream can tell the two families apart from a number.
        metadata: Additional information about the computation
    """

    point_estimate: float
    lower_bound: float
    upper_bound: float
    interval_type: IntervalType
    confidence_level: float = 0.95
    method: str = "bootstrap_percentile"
    sample_size: int = 0
    n_bootstrap: int = 0
    standard_error: Optional[float] = None
    effect_size: Optional[float] = None
    effect_size_type: Optional[str] = None
    null_value: float = 0.0
    metadata: Dict = field(default_factory=dict)

    @property
    def margin_of_error(self) -> float:
        """Half-width of the interval."""
        return (self.upper_bound - self.lower_bound) / 2

    @property
    def interval_width(self) -> float:
        """Full width of the interval."""
        return self.upper_bound - self.lower_bound

    @property
    def is_significant(self) -> Optional[bool]:
        """Check if the interval excludes this metric's parity null.

        The null is ``null_value``: 0 for a difference or spread statistic, 1
        for a ratio. It is NOT hardcoded to zero any more.

        Until 2026-08-28 this tested "the interval excludes ZERO" while being a
        property of the SHARED result type, serialised into every ``to_dict()``
        payload including ``disparate_impact_ratio_with_ci`` and
        ``demographic_parity_ratio``. A ratio's parity value is 1.0 and its
        values are bounded in [0, 1], so on a ratio the test could only ever
        answer True: a model with an exactly equal selection rate in every group
        reported ``is_significant=True``, i.e. "significant disparity", on the
        very statistic the US four-fifths seal reads. The docstring said "(for
        difference metrics)" and the field said nothing, and a serialised field
        is read without its docstring.

        An uncomputable interval (NaN bounds) is NOT significant: NaN
        comparisons are all False, so the original ``not (lo <= 0 <= hi)``
        returned True for exactly the intervals that carry no information.

        Nor is it NOT significant (leftovers wave, 2026-11-30): it is None,
        could not check. False said "the interval was estimated and contains
        the null", which an interval nobody estimated cannot say; ``to_dict``
        serialised that False beside NaN bounds. A NaN null is None for the
        same reason. Truthiness readers see no change.
        """
        if np.isnan(self.lower_bound) or np.isnan(self.upper_bound):
            return None
        null = self.null_value
        if null != null:  # a NaN null cannot be excluded or contained
            return None
        return not (self.lower_bound <= null <= self.upper_bound)

    @_json_boundary
    def to_dict(self) -> Dict:
        """Convert to dictionary representation."""
        return {
            "point_estimate": self.point_estimate,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "interval_type": self.interval_type.value,
            "confidence_level": self.confidence_level,
            "method": self.method,
            "sample_size": self.sample_size,
            "n_bootstrap": self.n_bootstrap,
            "standard_error": self.standard_error,
            "effect_size": self.effect_size,
            "effect_size_type": self.effect_size_type,
            "margin_of_error": self.margin_of_error,
            # Serialised NEXT TO is_significant on purpose: the flag is a claim
            # about an interval relative to a null, and a consumer reading the
            # flag out of storage cannot check it without knowing which null was
            # tested. Omitting it is how the ratio family's 1.0 null went unseen.
            "null_value": self.null_value,
            "is_significant": self.is_significant,
            "metadata": self.metadata,
        }


@dataclass
class MultipleTestingResult:
    """
    Results from multiple comparison correction.

    Attributes:
        original_p_values: Original p-values
        adjusted_p_values: Corrected p-values
        rejection_mask: Boolean mask of rejected hypotheses
        method: Correction method used
        significance_level: Alpha level used
        n_rejected: Number of rejected hypotheses
        tested_mask: True where the p-value was a finite number and the
            hypothesis was actually part of the family. False entries are NOT
            "tested and not rejected": nothing was tested there at all, and
            `rejection_mask` cannot say so on its own because it is a bool array.
        n_not_tested: How many entries were excluded from the family.
    """

    original_p_values: np.ndarray
    adjusted_p_values: np.ndarray
    rejection_mask: np.ndarray
    method: str
    significance_level: float
    n_rejected: int
    tested_mask: Optional[np.ndarray] = None
    n_not_tested: int = 0

    @_json_boundary
    def to_dict(self) -> Dict:
        """Convert to dictionary representation.

        A hypothesis that was never tested writes null in ``rejection_mask``
        (G2 audit, 2026-12-01). The payload wrote False there, which reads as
        "tested, not significant", the passing direction, to a consumer that
        reads the verdict without ``tested_mask`` beside it. The object keeps
        its bool array; only the JSON shape says could not check.
        """
        rejection = self.rejection_mask.tolist()
        if self.tested_mask is not None:
            rejection = [
                r if bool(t) else None for r, t in zip(rejection, self.tested_mask.tolist())
            ]
        return {
            "original_p_values": self.original_p_values.tolist(),
            "adjusted_p_values": self.adjusted_p_values.tolist(),
            "rejection_mask": rejection,
            "tested_mask": (None if self.tested_mask is None else self.tested_mask.tolist()),
            "n_not_tested": self.n_not_tested,
            "method": self.method,
            "significance_level": self.significance_level,
            "n_rejected": self.n_rejected,
        }


# Sample Size Thresholds for Automatic Method Selection

SMALL_SAMPLE_THRESHOLD = 30  # Below this: compute_metric_with_ci doubles the bootstrap resamples
MEDIUM_SAMPLE_THRESHOLD = 50  # Below this: use more bootstrap samples
RECOMMENDED_BOOTSTRAP_SAMPLES = 5000
MINIMUM_BOOTSTRAP_SAMPLES = 1000

# Hard ceiling on the permutation count derived from alpha in
# compute_metric_with_ci. Even a legal confidence_level can ask for an absurd
# number of full metric recomputations (0.9999 -> 40,001; 0.99999 -> 400,001),
# and the loop is silent while it runs. Above the ceiling the permutation gate
# is RESOLUTION-LIMITED rather than exact, which is disclosed in the result's
# metadata (see _permutation_count) instead of being absorbed silently.
MAX_PERMUTATIONS = 20_000


def validate_confidence_level(confidence_level: Any, name: str = "confidence_level") -> float:
    """Refuse a confidence level that is not a probability strictly inside (0, 1).

    FAIL CLOSED at the public boundary. Nothing validated this until 2026-08-28,
    and each unchecked value failed in its own way, none of them as an error the
    caller could act on:

    * ``1.0`` gives alpha = 0, which the ``max(alpha, 1e-6)`` floor in
      ``compute_metric_with_ci`` turned into 4,000,000 permutations -- each one a
      full metric recomputation. An unbounded silent hang, not slowness.
    * ``0.0`` and ``-0.2`` returned a degenerate near-zero-width interval AND
      ``is_significant=True``. The library's headline claim is that the verdict is
      read from the whole interval; an interval collapsed to a point makes every
      result a definite call.
    * ``95`` (the 95-vs-0.95 slip) surfaced as a raw numpy
      ``ValueError: Percentiles must be in the range [0, 100]``, which is actively
      confusing because the caller did pass a value inside [0, 100].

    ``docs/API_STABILITY.md`` promises ``ConfigurationError`` when "an argument is
    out of range", so that is what this raises.

    Returns:
        The value as a float, so callers can use the validated result directly.

    Raises:
        ConfigurationError: If the value is not a real number in (0, 1).
    """
    # A bool is refused explicitly: True is an int in Python and would coerce to
    # 1.0, which is the runaway-permutation case. A numeric STRING is refused
    # too, rather than coerced: it travels on into the report metadata and into
    # arithmetic that has no business guessing what "0.95" meant.
    if isinstance(confidence_level, bool) or not isinstance(
        confidence_level, (int, float, np.integer, np.floating)
    ):
        raise ConfigurationError(
            f"{name} must be a number strictly between 0 and 1, got "
            f"{confidence_level!r} ({type(confidence_level).__name__}). "
            "Pass 0.95 for a 95% interval."
        )
    value = float(confidence_level)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ConfigurationError(
            f"{name} must be strictly between 0 and 1, got {confidence_level!r}; "
            "pass 0.95 for a 95% interval, not 95."
        )
    return value


def validate_parameter(
    value: Any,
    name: str,
    *,
    low: float = 0.0,
    high: Optional[float] = 1.0,
    low_inclusive: bool = False,
    high_inclusive: bool = False,
    fn: Optional[str] = None,
) -> float:
    """Refuse a numeric setting that is not a finite number inside its range.

    A NAN LEVEL TURNS A FINDING INTO A CLEAN VERDICT (P2 audit, 2026-11-29). Every
    comparison against NaN is False, so ``adjusted_p < alpha`` with ``alpha`` NaN
    reads "not significant" for every test, however small the p-value. Measured on
    six public functions, each returning status ``measured``: ``xauc_difference``
    published a disadvantage with adjusted p 1.3e-24 as ``no_difference_shown``,
    ``distribution_distance`` a difference at p 0.005, ``multiclass_selection_rates``
    three significant classes, ``survival_disparity`` a gap at p 4.9e-12,
    ``outcome_test`` a planted higher bar as "No different bar was shown at equal
    score" and ``legitimate_factor_gap`` a red limit breach at p 8e-33 as
    ``not_flagged``. A NaN tolerance emptied ``alternative_model_probe``'s
    near-optimal set and a NaN ``data_multiple`` made every part of
    ``disparity_root_cause`` NaN, both published as a search or a decomposition
    that found nothing.

    One check for every such setting, as :func:`validate_confidence_level` is for
    the interval level: a bool, a string or anything that is not a real number is
    refused rather than coerced, then NaN and infinity, then the range. The range
    is open at both ends unless ``low_inclusive`` / ``high_inclusive`` say
    otherwise; ``high=None`` leaves it unbounded above.

    Returns:
        The value as a float.

    Raises:
        ConfigurationError: Naming the parameter (and ``fn`` when given).
    """
    where = f"{fn}: " if fn else ""
    if high is None:
        span = f"{'at least' if low_inclusive else 'greater than'} {low:g}"
    else:
        span = (
            f"in {'[' if low_inclusive else '('}{low:g}, {high:g}{']' if high_inclusive else ')'}"
        )
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ConfigurationError(
            f"{where}{name} must be a number {span}, got {value!r} ({type(value).__name__})"
        )
    # float() of an int beyond the float range raises OverflowError, which a
    # caller catching ConfigurationError does not expect; it is out of range.
    huge = isinstance(value, int) and abs(value) > sys.float_info.max
    v = float("inf") if huge else float(value)
    in_range = (
        np.isfinite(v)
        and (v >= low if low_inclusive else v > low)
        and (high is None or (v <= high if high_inclusive else v < high))
    )
    if not in_range:
        raise ConfigurationError(f"{where}{name} must be a finite number {span}, got {value!r}")
    return v


def validate_alpha(alpha: Any, name: str = "alpha", fn: Optional[str] = None) -> float:
    """Refuse a significance level that is not a probability strictly inside (0, 1).

    See :func:`validate_parameter` for what an unchecked NaN level did.
    """
    return validate_parameter(alpha, name, fn=fn)


# GROUP-SIZE RELIABILITY TIERS
#
# A single n>=30 cut-off (the old behaviour) hides the difference between a
# 31-person group (read with caution) and a 9-person group (do NOT interpret
# the rate at all -- the 95% margin of error exceeds the metric). One shared
# tiering used by Pulse, the Navigator, and the Modules so every per-group
# number carries the same honesty flag everywhere.
#   reliable      n >= 100   report normally
#   caution       30..99     report, note wider CI
#   underpowered  10..29     report greyed, "small sample"
#   invalid       n < 10     DO NOT interpret the rate (shown, never ranked)
# The thresholds are library defaults, not a published standard: 30 is the
# common n >= 30 rule of thumb for a normal-approximation interval, with a
# band either side of it.

RELIABLE_THRESHOLD = 100
CAUTION_THRESHOLD = 30
UNDERPOWERED_THRESHOLD = 10


def reliability_tier(n: int) -> str:
    """Map a group size to its reliability tier.

    A size that is not a finite count is 'invalid', +inf as well as NaN and
    -inf (G2 audit, 2026-12-01): ``inf >= 100`` is True, so an infinite size
    nobody counted was called 'reliable', the interpretable tier. Compared
    rather than ``math.isfinite``, which raises OverflowError on an int past
    the float range.
    """
    if n != n or n == math.inf or n == -math.inf:
        return "invalid"
    if n >= RELIABLE_THRESHOLD:
        return "reliable"
    if n >= CAUTION_THRESHOLD:
        return "caution"
    if n >= UNDERPOWERED_THRESHOLD:
        return "underpowered"
    return "invalid"


def group_reliability(sizes: Dict[str, int]) -> Dict[str, Dict[str, Any]]:
    """Tier every group by sample size.

    Args:
        sizes: {group_name: n}

    Returns:
        {group_name: {n, tier, interpretable, note}} where ``interpretable``
        is False for the 'invalid' tier (rate must not be read) and the
        ``note`` is a one-line plain-language caveat for the UI.
    """
    notes = {
        "reliable": "",
        "caution": "Small group (n<100): read the rate with a wider confidence interval.",
        "underpowered": "Underpowered (n<30): the rate is noisy; treat as indicative only.",
        "invalid": "Too few people (n<10): the rate is not interpretable "
        "and is excluded from the verdict.",
    }
    out: Dict[str, Dict[str, Any]] = {}
    for name, n in sizes.items():
        n = int(n)
        tier = reliability_tier(n)
        out[str(name)] = {
            "n": n,
            "tier": tier,
            "interpretable": tier != "invalid",
            "note": notes[tier],
        }
    return out


def select_method(
    sample_sizes: Dict[str, int], prefer_bayesian: bool = False
) -> Tuple[str, Dict[str, str]]:
    """
    Recommend an interval family per group FROM SAMPLE SIZE ALONE.

    This reads group sizes and nothing else, so what it returns is a
    RECOMMENDATION, never a record of what an estimator ran:

    - ``n < 30`` -> ``'bayesian'``: the Beta-posterior credible interval that
      :func:`~vfairness.get_group_metrics_with_ci` builds for a small group's
      PROPORTION. That estimator exists (closed-form Beta quantiles).
    - ``30 <= n < 50`` -> ``'bootstrap_enhanced'``: a bootstrap with extra
      resamples. Nothing in this library selects it at that size;
      :func:`compute_metric_with_ci` doubles its resamples below 30, not
      below 50.
    - ``n >= 50`` -> ``'bootstrap'``.
    - Overall: ``'bayesian'`` when every group is small, ``'mixed'`` when the
      groups disagree, otherwise ``'bootstrap'``.

    NEVER record the returned label as the PROVENANCE of a disparity interval.
    No Bayesian estimator exists for the group-gap metrics: every ``*_with_ci``
    disparity function routes through :func:`compute_metric_with_ci`, which
    runs a stratified bootstrap for ``'auto'``, ``'bootstrap'`` AND
    ``'bayesian'`` alike (F18, 2026-09-09). Measured 2026-09-09 on groups of
    20 and 200, this function returned ``('mixed', {'A': 'bayesian', 'B':
    'bootstrap'})`` while all three intervals built from the same data carried
    ``StatisticalResult.method == 'stratified_bootstrap_fold_debiased'``. The
    method that actually ran is on the result object, never here.

    Args:
        sample_sizes: Dict mapping group names to sample counts
        prefer_bayesian: NOT SUPPORTED, and refused rather than ignored. The
            body never read it (audit 6, S-09) and it cannot be implemented:
            there is no Bayesian estimator for a disparity metric to prefer,
            so honouring it would steer a caller to a method that does not
            exist in this library.

    Returns:
        Tuple of (overall_method, per_group_methods)

    Raises:
        ConfigurationError: If ``prefer_bayesian`` is true.
    """
    if prefer_bayesian:
        raise ConfigurationError(
            "select_method(prefer_bayesian=True) is not supported: there is no "
            "Bayesian estimator for a disparity metric in this library, so "
            "there is nothing to prefer, and the argument was never read. "
            "What IS supported: the size-based recommendation returned with "
            "prefer_bayesian=False; bayesian_proportion_ci() / "
            "get_group_metrics_with_ci(method='bayesian') for a single group's "
            "proportion; and bayesian_difference_ci() for a two-group "
            "proportion gap. Disparity CIs always run a stratified bootstrap "
            "(see StatisticalResult.method on the result)."
        )

    per_group_methods = {}

    for group, n in sample_sizes.items():
        if n < SMALL_SAMPLE_THRESHOLD:
            per_group_methods[group] = "bayesian"
        elif n < MEDIUM_SAMPLE_THRESHOLD:
            per_group_methods[group] = "bootstrap_enhanced"
        else:
            per_group_methods[group] = "bootstrap"

    # Determine overall method
    methods = set(per_group_methods.values())
    if "bayesian" in methods:
        if len(methods) == 1:
            overall = "bayesian"
        else:
            overall = "mixed"  # Some groups need different treatment
    else:
        overall = "bootstrap"

    return overall, per_group_methods


# Bootstrap Confidence Intervals


def _interval_from_bootstrap(
    point_estimate: float,
    bootstrap_stats: np.ndarray,
    confidence_level: float,
    method: str,
) -> Tuple[float, float, Dict]:
    """Build a CI from a bootstrap distribution: 'percentile' or 'basic'.

    'basic' (reverse percentile; Efron & Tibshirani 1993 ch. 10, Davison &
    Hinkley 1997 sec. 5.2) reflects the resample quantiles around the point
    estimate, cancelling the statistic's plug-in bias to first order. This
    matters for folded, nonnegative spread statistics (max-min disparities):
    their resample distribution sits strictly above 0 at the parity null, so
    a raw percentile CI can NEVER contain the true value 0 there (0% coverage,
    is_significant always True; audit 2026-08-22). Only a pivot-based
    construction can reach the boundary: any quantile of the resample
    distribution itself (percentile, and BCa too) stays trapped above it.

    When the point estimate and every resample are nonnegative the statistic
    is treated as bounded below at 0 and the basic interval is clipped there
    (bound-aware construction). The clipped lower endpoint is a boundary
    statement, not a significance test.

    Returns (lower, upper, metadata_updates).
    """
    alpha = 1 - confidence_level
    q_lo = float(np.percentile(bootstrap_stats, 100 * alpha / 2))
    q_hi = float(np.percentile(bootstrap_stats, 100 * (1 - alpha / 2)))
    if method == "percentile":
        return q_lo, q_hi, {"interval_construction": "percentile"}
    if method != "basic":
        raise ConfigurationError(
            f"Unsupported bootstrap interval method here: {method!r} (use 'percentile' or 'basic')"
        )
    lower = 2.0 * point_estimate - q_hi
    upper = 2.0 * point_estimate - q_lo
    meta: Dict = {"interval_construction": "basic_reverse_percentile"}
    if point_estimate >= 0.0 and bool(np.all(bootstrap_stats >= 0.0)):
        meta["nonnegative_statistic"] = True
        lower = max(0.0, lower)
        upper = max(upper, lower)
    return lower, upper, meta


def _degenerate_bootstrap_result(
    caller: str,
    point_estimate: float,
    method: str,
    confidence_level: float,
    sample_size: int,
    n_bootstrap: int,
    null_value: float = 0.0,
    metadata: Optional[Dict] = None,
) -> StatisticalResult:
    """NaN bounds for a bootstrap whose every replicate is the same number.

    EVERY RESAMPLE GAVE THE SAME STATISTIC, SO NO SAMPLING VARIATION WAS
    OBSERVED (P4, CB-02, 2026-11-29). The percentile, basic and BCa intervals are
    then all the zero-width point ``[t, t]``, which asserts the statistic is
    known exactly. It is not: thirty rows that are all 0 are what a rate of 0.05
    produces one time in five, and they resample to 0 every time. Measured with
    ``bootstrap_ci(x, np.mean)`` on 0/1 data at a true rate of 0.05 and n = 30
    (1,000 replicates, nominal 95%): coverage 0.806, every miss one of those
    all-zero samples, whose ``[0.0, 0.0]`` cannot contain 0.05. The stratified
    path already refused the special case of strata of one row; this is the
    general case. The point estimate is kept: it WAS measured, which is why the
    flag is ``metadata['interval_not_estimated']`` and not the whole-result
    ``could_not_check``.
    """
    warnings.warn(
        f"{caller}: all {n_bootstrap} bootstrap replicates are the identical value "
        f"{float(point_estimate):.6g}, so the resample observed no sampling variation "
        f"and no interval was estimated (lower_bound and upper_bound are nan, which "
        f"means could not check). A zero-width interval would claim the statistic is "
        f"known exactly; a sample with no variation (every row the same outcome) cannot "
        f"show how much it would vary. Use a closed-form interval where one exists "
        f"(wilson_score_interval for a rate, newcombe_difference_ci for a rate gap).",
        UserWarning,
        stacklevel=3,
    )
    return StatisticalResult(
        point_estimate=point_estimate,
        lower_bound=np.nan,
        upper_bound=np.nan,
        interval_type=IntervalType.CONFIDENCE,
        confidence_level=confidence_level,
        method=method,
        sample_size=sample_size,
        n_bootstrap=n_bootstrap,
        null_value=null_value,
        metadata={
            **(metadata or {}),
            "warning": "Every bootstrap replicate is identical; no sampling variation observed",
            # The INTERVAL was not estimated; the point estimate was measured, so
            # this is not the whole-result could_not_check flag.
            "interval_not_estimated": True,
            "interval_not_estimated_reason": (
                "every bootstrap replicate gave the same statistic, so no sampling "
                "variation was observed"
            ),
        },
    )


def _point_is_nan(point_estimate: Any) -> bool:
    """True when the statistic on the full data is NaN, None or infinite: no interval.

    An INFINITE statistic is included (G2-R re-audit, 2026-12-01): one infinite row
    made the mean infinite, the replicates mixed finite and infinite values, and the
    result carried a finite lower bound, a null upper bound and no state marker at
    all. Its spread cannot be described, so it takes the same could-not-check path
    as a NaN, with its own reason (see _nan_point_result).
    """
    if point_estimate is None:
        return True
    arr = np.asarray(point_estimate)
    return bool(arr.ndim == 0 and arr.dtype.kind in "fc" and not np.isfinite(arr))


def _point_is_infinite(point_estimate: Any) -> bool:
    if point_estimate is None:
        return False
    arr = np.asarray(point_estimate)
    return bool(arr.ndim == 0 and arr.dtype.kind in "fc" and np.isinf(arr))


def _nan_point_result(
    caller: str,
    method: str,
    confidence_level: float,
    sample_size: int,
    null_value: float = 0.0,
    metadata: Optional[Dict] = None,
    point_estimate: Any = None,
) -> StatisticalResult:
    """Could not check, for a bootstrap whose statistic is NaN (or infinite) on the full data.

    A NAN ESTIMATE HAS NO INTERVAL (G2 audit, 2026-12-01). The resamplers drop
    NaN replicates, so when the statistic is undefined on the data (a missing
    value in the column it averages) the replicates that happened to miss the
    offending rows still built an interval. Measured: ``bootstrap_ci`` on 1..19
    plus one NaN gave point NaN with [7.72, 12.13] and is_significant True,
    from the 338 of 1,000 replicates that missed the NaN row, disclosed only
    by a warning; ``pricing_disparity_with_ci`` with one missing price the
    same. The interval described a different sample from the one the point
    estimate was asked of. Nothing is resampled now.
    """
    infinite = _point_is_infinite(point_estimate)
    if infinite:
        reason = (
            "the statistic is infinite on the full data (an infinite observation, or a "
            "ratio over an empty denominator), so it has no finite sampling spread for an "
            "interval to describe; percentiles of replicates that mix finite and infinite "
            "values are not an interval"
        )
    else:
        reason = (
            "the statistic is NaN on the full data, so there is no estimate for an interval "
            "to describe; resamples that miss the rows making it undefined would give a "
            "finite interval around a number nobody measured"
        )
    warnings.warn(
        f"{caller}: {reason}. No interval was estimated (could not check). Remove or "
        f"impute the rows that make the statistic {'infinite' if infinite else 'undefined'} "
        f"(a missing or infinite value, an empty group) and say which, then ask again.",
        UserWarning,
        stacklevel=3,
    )
    result = _unavailable_interval(
        method, confidence_level, sample_size, reason, null_value=null_value
    )
    if infinite:
        # The object keeps the infinite estimate (a ratio's inf is a reading);
        # to_dict writes it as null, and the could_not_check marker says why.
        result.point_estimate = float(point_estimate)
    result.metadata = {
        **(metadata or {}),
        **result.metadata,
        # Worded without "NaN": the CI chart prints this reason beside the bar, and a
        # reader is never shown the raw token (test_documented_plots_are_honest).
        "warning": (
            "The point estimate is infinite on the full data; no interval was estimated"
            if infinite
            else "The point estimate is undefined on the full data; no interval was estimated"
        ),
    }
    return result


#: Fewer replicates than this are not a distribution to take percentiles of.
_MIN_BOOTSTRAP_REPLICATES = 10


def _bootstrap_replicates_refusal(
    caller: str,
    point_estimate: Any,
    bootstrap_stats: np.ndarray,
    method: str,
    confidence_level: float,
    sample_size: int,
    null_value: float = 0.0,
    metadata: Optional[Dict] = None,
) -> Optional[StatisticalResult]:
    """Could not check, when a bootstrap replicate is not finite or there are too few. Else None.

    THE ONE RULE FOR THE WHOLE BOOTSTRAP FAMILY (G2-R2 re-audit, 2026-12-01), the
    replicate half of :func:`_point_is_nan`. ``bootstrap_ci``,
    ``stratified_bootstrap_ci`` and ``compute_metric_with_ci`` each dropped NaN
    replicates and kept infinite ones, so a ratio that is finite on the data and
    infinite on the resamples where a group's denominator came up empty published a
    finite lower bound and a null upper one (``bootstrap_ci`` on 18 zeros, 1 and 2
    with ``1 / mean``: point 6.667, [2.5, null], no state marker), and an interval
    built from the replicates where the statistic happened to be defined described
    a different population from the one the point was asked of. The bootstrap
    distribution exists only when the statistic exists on every resample; a
    replicate that is NaN or infinite means it does not, so no interval is
    published. The point estimate was measured and is kept.
    """
    stats = np.asarray(bootstrap_stats, dtype=float)
    bad = ~np.isfinite(stats)
    n_bad = int(bad.sum())
    n_nan = int(np.isnan(stats).sum())
    n_inf = n_bad - n_nan
    if n_bad:
        reason = (
            f"{n_bad} of {stats.size} bootstrap resamples gave a statistic that is not a finite "
            f"number ({n_nan} undefined, {n_inf} infinite), so the statistic has no sampling "
            "distribution for an interval to describe: percentiles of the finite rest would "
            "describe only the resamples where it happened to exist, and a mix of finite and "
            "infinite replicates gives a half-open interval"
        )
    elif stats.size < _MIN_BOOTSTRAP_REPLICATES:
        # Not a percentile of anything: n_bootstrap=0 left no replicate at all.
        reason = (
            f"only {stats.size} bootstrap resample(s) were drawn, below the "
            f"{_MIN_BOOTSTRAP_REPLICATES} a percentile interval needs"
        )
    else:
        return None
    warnings.warn(
        f"{caller}: {reason}. No interval was estimated (could not check); the point "
        "estimate is kept. The usual cause is a group or a denominator that some resamples "
        "leave empty (a rare outcome in a small group); use a closed-form interval for a rate "
        "(wilson_score_interval, newcombe_difference_ci, katz_ratio_ci) or collect more rows.",
        UserWarning,
        stacklevel=3,
    )
    result = _unavailable_interval(method, confidence_level, sample_size, reason, null_value)
    result.point_estimate = float(np.asarray(point_estimate, dtype=float))
    result.n_bootstrap = int(stats.size)
    result.metadata = {
        **(metadata or {}),
        **result.metadata,
        "n_nonfinite_replicates": n_bad,
        "n_undefined_replicates": n_nan,
        "n_infinite_replicates": n_inf,
        "warning": (
            "Some bootstrap replicates are not finite numbers; no interval was estimated"
            if n_bad
            else "Too few bootstrap replicates; no interval was estimated"
        ),
    }
    return result


def bootstrap_ci(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n_bootstrap: int = RECOMMENDED_BOOTSTRAP_SAMPLES,
    confidence_level: float = 0.95,
    method: Literal["percentile", "bca", "basic"] = "percentile",
    random_state: Optional[int] = None,
) -> StatisticalResult:
    """
    Compute bootstrap confidence interval for a statistic.

    Implements percentile, BCa (bias-corrected and accelerated), and
    basic bootstrap methods.

    Args:
        data: Input data array
        statistic: Function that computes the statistic of interest
        n_bootstrap: Number of bootstrap resamples (≥5000 recommended)
        confidence_level: Confidence level (e.g., 0.95 for 95% CI)
        method: Bootstrap method ('percentile', 'bca', or 'basic')
        random_state: Random seed for reproducibility

    Returns:
        StatisticalResult with confidence interval

    Coverage, measured (P4, CB-02, 2026-11-29; 1,000 replicates, 999 resamples,
    nominal 95%, the mean as the statistic): 0.938 / 0.936 / 0.936
    (percentile / basic / BCa) for 30 normal draws; 0.914 / 0.893 / 0.918 for 30
    exponential draws, rising to 0.939 / 0.933 / 0.936 at 100; for 0/1 data at a
    rate of 0.05 and 100 rows the basic interval reaches only 0.887 while
    percentile and BCa reach 0.954 and 0.953. A small sample from a skewed
    distribution under-covers whatever the construction, and the basic interval
    is the worst choice for a statistic near a bound; for a rate use the
    closed forms (:func:`wilson_score_interval`, :func:`newcombe_difference_ci`).
    A bootstrap whose every replicate is identical returns NaN bounds rather
    than a zero-width interval (see ``_degenerate_bootstrap_result``).

    Re-examined (B2c round 2, 2026-11-30) on the same 1,000 samples of 30
    exponential draws: basic 0.893, percentile 0.914, BCa 0.917, and
    Hesterberg's (2015) expanded percentile and expanded BCa 0.930 (Monte Carlo
    95% interval 0.913 to 0.944, still short of 0.95). Two constructions reach
    the level and are not offered here: the studentized interval (0.942) needs a
    standard error on every resample, which a black-box statistic has only
    through n more evaluations per resample, is not consistent for a non-smooth
    statistic such as a median, and leaves an infinite bound in 23% of 0/1
    samples at a rate of 0.05 and 100 rows; the double bootstrap (Hall & Martin
    1988, 100 inner resamples) reaches 0.952 and 0.982 at a hundred times the
    cost. Read the interval of a skewed sample of a few dozen rows as about a
    92% one. ``method='basic'`` is the textbook reflection and stays that; it
    is the wrong choice for a skewed statistic (0.892 at a rate of 0.05 and 100
    rows, where percentile and BCa reach 0.959 and 0.958).

    SAID WHERE THE INTERVAL IS USED (B2c, 2026-11-30). When the data look like one
    of these regimes the function warns (UserWarning) and writes the measured
    coverage into ``metadata['coverage_limitation']``, which survives ``to_dict``
    and strict JSON (``coverage_at_requested_level`` is null at any level other
    than the 0.95 it was measured at). A small skewed sample is one of at most 50
    finite values, more than two distinct ones, and a sample skewness of 1.0 or
    more in size: percentile 0.914, basic 0.893, BCa 0.917. A rare 0/1 outcome
    under ``method='basic'`` is one whose rarer value is at most 0.15 of the rows:
    0.892. The detection reads the one-dimensional data it receives, so it cannot
    see the regime through row indices (``bootstrap_over_index``) or 2-D rows, and
    a skewed sample whose tail was not drawn looks symmetric and is not flagged
    (0.860 coverage among those, 0.931 among the flagged, percentile). The release
    gate counts these as disclosed limitations rather than open defects only while
    the pinning xfail, the warning tests and these figures agree.

    Example:
        >>> result = bootstrap_ci(data, np.mean, n_bootstrap=5000)
        >>> print(f"Mean: {result.point_estimate:.3f} "
        ...       f"[{result.lower_bound:.3f}, {result.upper_bound:.3f}]")

    Raises:
        ConfigurationError: If confidence_level is not strictly inside (0, 1).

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

    Ledger row: bootstrap_ci. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    confidence_level = validate_confidence_level(confidence_level)
    if len(data) < 2:
        point_est = statistic(data) if len(data) > 0 else np.nan
        return StatisticalResult(
            point_estimate=point_est,
            lower_bound=np.nan,
            upper_bound=np.nan,
            interval_type=IntervalType.CONFIDENCE,
            confidence_level=confidence_level,
            method=f"bootstrap_{method}",
            sample_size=len(data),
            n_bootstrap=0,
            metadata={"warning": "Insufficient data for bootstrap"},
        )

    rng = np.random.default_rng(random_state)
    n = len(data)

    # Point estimate
    point_estimate = statistic(data)
    if _point_is_nan(point_estimate):
        return _nan_point_result(
            "bootstrap_ci",
            f"bootstrap_{method}",
            confidence_level,
            n,
            point_estimate=point_estimate,
        )

    # Bootstrap resampling
    bootstrap_stats = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        resample_idx = rng.integers(0, n, size=n)
        resample = data[resample_idx]
        bootstrap_stats[i] = statistic(resample)

    # A replicate that is NaN or infinite means no interval (the family's one rule).
    refused = _bootstrap_replicates_refusal(
        "bootstrap_ci",
        point_estimate,
        bootstrap_stats,
        f"bootstrap_{method}",
        confidence_level,
        n,
    )
    if refused is not None:
        return refused

    if float(np.ptp(bootstrap_stats)) == 0.0:
        return _degenerate_bootstrap_result(
            "bootstrap_ci",
            point_estimate,
            f"bootstrap_{method}",
            confidence_level,
            n,
            len(bootstrap_stats),
        )

    alpha = 1 - confidence_level

    if method == "percentile":
        lower = np.percentile(bootstrap_stats, 100 * alpha / 2)
        upper = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))

    elif method == "basic":
        # Basic/reverse bootstrap
        lower_pct = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))
        upper_pct = np.percentile(bootstrap_stats, 100 * alpha / 2)
        lower = 2 * point_estimate - lower_pct
        upper = 2 * point_estimate - upper_pct

    elif method == "bca":
        # BCa (Bias-Corrected and Accelerated)
        # Bias correction factor
        prop_less = float(np.mean(bootstrap_stats < point_estimate))
        z0 = _norm_ppf(prop_less) if 0 < prop_less < 1 else 0

        # Acceleration factor (jackknife). The jackknife deletes the unit the
        # bootstrap resamples, which is a ROW of ``data`` (``data[resample_idx]``
        # above). ``np.delete`` without an axis flattens a 2-D array and deletes
        # one CELL: measured on 40 rows of (x, y) with the statistic
        # mean(x) - mean(y), BCa raised IndexError, and a statistic tolerant of
        # 1-D input got an acceleration from a flattened array (interval
        # [-0.126, 1.139] where the same data as x - y gives [-0.174, 1.071]).
        jackknife_stats = np.empty(n)
        for i in range(n):
            jack_sample = np.delete(data, i, axis=0)
            jackknife_stats[i] = statistic(jack_sample)

        # AN UNDEFINED JACKKNIFE IS NO ACCELERATION (G2-R3 re-audit, 2026-12-01). A
        # statistic defined on the n rows but NaN or infinite on n - 1 of them made
        # the acceleration NaN, and numpy raised "Percentiles must be in the range
        # [0, 100]" from the adjusted levels below; jackknife values that do not
        # vary made it 0/0, which was set to 0 as if measured (scipy's BCa refuses
        # both). Each is now a could-not-check with its reason, never an exception
        # and never a guessed acceleration.
        bca_reason: Optional[str] = None
        n_bad_jack = int((~np.isfinite(jackknife_stats)).sum())
        if n_bad_jack:
            bca_reason = (
                f"the statistic is not a finite number on {n_bad_jack} of the {n} leave-one-out "
                "(jackknife) samples, so the BCa acceleration is undefined"
            )
        else:
            jack_mean = np.mean(jackknife_stats)
            numer = np.sum((jack_mean - jackknife_stats) ** 3)
            denom = 6 * (np.sum((jack_mean - jackknife_stats) ** 2) ** 1.5)
            if not denom > 0:
                bca_reason = (
                    "the statistic takes the same value on every leave-one-out (jackknife) "
                    "sample, so the BCa acceleration is 0/0 and undefined"
                )
        if bca_reason is None:
            a = numer / denom

            # Adjusted percentiles
            z_lower = _norm_ppf(alpha / 2)
            z_upper = _norm_ppf(1 - alpha / 2)

            alpha1 = _norm_cdf(z0 + (z0 + z_lower) / (1 - a * (z0 + z_lower)))
            alpha2 = _norm_cdf(z0 + (z0 + z_upper) / (1 - a * (z0 + z_upper)))
            if not (0.0 <= alpha1 <= 1.0 and 0.0 <= alpha2 <= 1.0):
                bca_reason = (
                    f"the BCa-adjusted percentile levels ({alpha1}, {alpha2}) are not probabilities"
                )
        if bca_reason is not None:
            warnings.warn(
                f"bootstrap_ci: {bca_reason}. No BCa interval was estimated (could not "
                "check); the point estimate is kept. method='percentile' does not need the "
                "jackknife.",
                UserWarning,
                stacklevel=2,
            )
            refused_bca = _unavailable_interval(
                f"bootstrap_{method}", confidence_level, n, bca_reason
            )
            refused_bca.point_estimate = float(np.asarray(point_estimate, dtype=float))
            refused_bca.n_bootstrap = int(len(bootstrap_stats))
            return refused_bca

        lower = np.percentile(bootstrap_stats, 100 * alpha1)
        upper = np.percentile(bootstrap_stats, 100 * alpha2)
    else:
        raise ConfigurationError(f"Unknown bootstrap method: {method}")

    # Standard error from bootstrap distribution
    se = float(np.std(bootstrap_stats, ddof=1))

    # A MEASURED SHORTFALL IS SAID WHERE THE INTERVAL IS USED (B2c, 2026-11-30). The
    # regimes this interval under-covers in, whatever the construction, were in the
    # docstring only. Now the data are read for them and the measured coverage goes
    # into the warning AND the result, because most callers suppress warnings.
    metadata: Dict = {}
    limitation = _bootstrap_ci_limitation(data, method, confidence_level)
    if limitation is not None:
        warnings.warn(limitation["note"], UserWarning, stacklevel=2)
        metadata["coverage_limitation"] = limitation

    return StatisticalResult(
        point_estimate=point_estimate,
        lower_bound=lower,
        upper_bound=upper,
        interval_type=IntervalType.CONFIDENCE,
        confidence_level=confidence_level,
        method=f"bootstrap_{method}",
        sample_size=n,
        n_bootstrap=len(bootstrap_stats),
        standard_error=se,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# A LENGTH CHECK IS NOT A COVERAGE CHECK, AND THE REFUSAL MESSAGE ALREADY SAID SO.
#
# B4 tier-1 audit, 2026-09-30. Both stratified entry points below refuse a groups
# array of the WRONG LENGTH. A groups array of the RIGHT length whose strata do not
# COVER every row walked straight past both, and a missing group label is exactly
# that: ``np.unique`` LISTS nan as a level while ``groups == nan`` matches nothing,
# so ``group_indices`` holds an empty index array for it and those rows are deleted
# from every replicate while the point estimate still uses all of them.
#
# Measured before this change, through
# ``bootstrap_over_index(n, mean-of-rows, groups)`` with
# ``groups = [0.0]*h + [1.0]*m + [nan]*k`` over ``data = np.arange(float(n))``,
# n_bootstrap=200, random_state=3:
#   n= 20  point_estimate 9.5,  interval [5.6000, 8.2017],  sample_size 20
#   n= 31  point_estimate 15.0, interval [9.8313, 12.8750], sample_size 31
#   n= 40  point_estimate 19.5, interval [12.7983, 16.1350], sample_size 40
#   n= 57  point_estimate 28.0, interval [19.0000, 23.1180], sample_size 57
#   n=100  point_estimate 49.5, interval [34.1050, 39.4020], sample_size 100
# with ZERO UserWarnings and no not-measured field of any kind. In every one of
# them ``lower_bound <= point_estimate <= upper_bound`` is FALSE: the published
# interval does not contain its own published point estimate, which is the VERBATIM
# symptom the length check was added for. The refusal ``stratified_bootstrap_ci``
# already raises even ASSERTS the contract that was not enforced, "The strata must
# cover every row".
#
# Two adjacent shapes did not fabricate, they CRASHED: an object-dtype groups array
# holding np.nan raised a bare ``TypeError: '<' not supported between instances of
# 'float' and 'str'``, one holding None the same for 'NoneType', and a pandas
# string-extension array holding pd.NA raised ``TypeError: boolean value of NA is
# ambiguous``, all three out of numpy's own sort rather than as a refusal. An
# exception out of the sort is not one of the three states either.
# ---------------------------------------------------------------------------


def _absent_stratum_labels(groups_arr: np.ndarray) -> np.ndarray:
    """Boolean mask of positions whose stratum LABEL is absent rather than a category.

    THIS IS FOR THE MESSAGE, NOT FOR THE DECISION, and that separation is
    deliberate. ``_rows_no_stratum_can_draw`` below decides by forming the strata
    exactly as the resampler forms them, which is the thing itself rather than a
    proxy for it; an earlier draft of this made absence a SECOND decision axis, and
    sabotaging either axis left the guard green because each one covered every case
    the other did. One decision, one explanation.

    ABSENCE IS NOT ONE TEST. None, float nan, ``np.datetime64('NaT')``, ``pd.NA``
    and ``pd.NaT`` are different objects and none of the obvious predicates covers
    them all: ``x is None`` misses nan, ``x != x`` RAISES for ``pd.NA`` ("boolean
    value of NA is ambiguous"), and ``np.isnan`` raises on an object or string
    array. ``pandas.isna`` is the one predicate that answers for every one of them,
    and pandas is already a dependency of this package (``_grouping`` imports it).
    """
    try:
        mask = np.asarray(pd.isna(groups_arr), dtype=bool)
    except (TypeError, ValueError) as exc:
        # A dtype pandas cannot answer for. Say "no absence found" and let the
        # coverage test reach its own verdict, rather than inventing one here. The
        # error is LOGGED and not discarded: a handler that swallows an exception
        # and substitutes an answer is indistinguishable from a measurement.
        logger.debug("_absent_stratum_labels: pd.isna could not answer: %s", exc)
        return np.zeros(len(groups_arr), dtype=bool)
    if mask.shape != (len(groups_arr),):
        return np.zeros(len(groups_arr), dtype=bool)
    return mask


def _rows_no_stratum_can_draw(groups_arr: np.ndarray) -> Tuple[np.ndarray, Optional[str]]:
    """Positions a stratified resample can never draw, and why the strata could not be
    formed, when they could not.

    The strata are formed HERE exactly as ``stratified_bootstrap_ci`` forms them,
    ``np.unique`` then ``groups == g``, so this measures the thing itself and not a
    proxy for it: a label that ``np.unique`` LISTS while ``groups == g`` matches no
    row (which is what nan does) shows up as an uncovered row without anybody having
    to enumerate the ways a label can be absent. Returns
    ``(positions, sort_error)``, where ``sort_error`` is None when the strata were
    formed and otherwise carries the text of the error that stopped them, so the
    exception is REPORTED rather than swallowed.
    """
    n_rows = len(groups_arr)
    try:
        covered = np.zeros(n_rows, dtype=bool)
        for g in np.unique(groups_arr):
            covered |= np.asarray(groups_arr == g, dtype=bool)
    except (TypeError, ValueError) as exc:
        # np.unique SORTS, and a mixed object array raises out of the sort, which is
        # where the bare TypeErrors came from. The resampler would raise in exactly
        # the same place, so no row is drawable and the caller gets a refusal naming
        # the cause instead of numpy's traceback. The error's own TEXT is carried out
        # of here and into that refusal: a handler that discards an exception and
        # substitutes an answer is indistinguishable from a measurement, which is what
        # tests/test_no_silent_swallow_core.py exists to stop. The absent positions are
        # looked up only to NAME them in the message; they are not part of the decision.
        logger.debug(
            "_rows_no_stratum_can_draw: np.unique could not form strata over %d label(s): %s",
            n_rows,
            exc,
        )
        return np.flatnonzero(_absent_stratum_labels(groups_arr)), f"{type(exc).__name__}: {exc}"
    return np.flatnonzero(~covered), None


def _strata_coverage_refusal(caller: str, groups_arr: np.ndarray, n_rows: int) -> Optional[str]:
    """The refusal message for strata that do not cover every row, or None."""
    uncovered, sort_error = _rows_no_stratum_can_draw(groups_arr)
    if sort_error is None and not len(uncovered):
        return None
    labels = [repr(groups_arr[i]) for i in uncovered[:5].tolist()]
    if sort_error is not None:
        return (
            f"{caller}: the {n_rows} stratum label(s) cannot be sorted into strata at "
            f"all, so no stratified resample is possible and no interval was estimated. "
            f"numpy's own sort raised {sort_error}, which is how a mixed object array "
            f"holding None or nan used to surface as a bare TypeError rather than a "
            f"refusal. Absent label(s) found at row(s) {uncovered[:5].tolist()}: "
            f"{labels}. Label the rows or drop them before asking for an interval."
        )
    return (
        f"{caller}: {len(uncovered)} of {n_rows} row(s) belong to no stratum, so a "
        f"stratified resample can never draw them and the interval would be estimated "
        f"from the other {n_rows - len(uncovered)} row(s) while the point estimate uses "
        f"all {n_rows}. The strata must cover every row. First uncovered row(s): "
        f"{uncovered[:5].tolist()}, with label(s) {labels}. A MISSING GROUP LABEL is "
        f"exactly this shape: np.unique LISTS nan as a level while `groups == nan` "
        f"matches nothing, so those rows are deleted from every replicate in silence. "
        f"Label the rows or drop them before asking for an interval; this function "
        f"cannot decide which on the caller's behalf."
    )


def stratified_bootstrap_ci(
    data: np.ndarray,
    groups: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = RECOMMENDED_BOOTSTRAP_SAMPLES,
    confidence_level: float = 0.95,
    method: Literal["percentile", "basic"] = "percentile",
    random_state: Optional[int] = None,
) -> StatisticalResult:
    """
    Compute bootstrap CI with stratified resampling to maintain group proportions.

    Essential for fairness metrics to ensure each group is represented
    proportionally in each bootstrap sample.

    Args:
        data: Input data array
        groups: Group membership array (same length as data)
        statistic: Function(data, groups) -> float
        n_bootstrap: Number of bootstrap resamples
        confidence_level: Confidence level
        method: Interval construction, 'percentile' or 'basic'. Previously
            the parameter was accepted but IGNORED (always percentile);
            'bca' is not implemented for the stratified path and now raises
            instead of silently computing a percentile interval. Prefer
            'basic' for folded/nonnegative spread statistics: the percentile
            interval of a max-min spread has 0% coverage at the parity null
            (audit 2026-08-22).
        random_state: Random seed

    A stratum whose rows barely vary contributes almost no resampling variance,
    so a rare outcome in a small group narrows the interval: measured (P4,
    2026-11-29) on the difference of two 0/1 group means at a rate of 0.1 in
    groups of 100 and 30, coverage 0.915 (percentile) and 0.902 (basic) at a
    nominal 95% (600 replicates). For a rate gap use
    :func:`newcombe_difference_ci`. When EVERY replicate is identical the
    bounds are NaN (could not check), never a zero-width interval.
    Re-examined (B2c round 2, 2026-11-30) on 800 such samples: percentile
    0.919, basic 0.901, a stratified BCa 0.918, the studentized interval 0.920,
    the expanded percentile 0.926, and resampling each stratum with one success
    and one failure added 0.925; no construction over an arbitrary statistic
    reaches the level. The score intervals that know the statistic is a rate
    gap do: Newcombe's (MOVER with Wilson limits, Zou & Donner 2008) 0.966 and
    Agresti-Caffo 0.968 on the same samples.

    Said where the interval is used (B2c, 2026-11-30): a stratum of at most 40
    rows, at most half the size of the largest stratum, whose values are all 0 or
    1 with at most 4 of the rarer value, gets a UserWarning and
    ``metadata['coverage_limitation']`` with the measured coverage above. Two
    strata of 30 at the same rate cover 0.956 and stay silent, as do 100 and 50
    (0.948). The detection reads one-dimensional data only; through row indices
    (``bootstrap_over_index``) it cannot see the outcome.

    Returns:
        StatisticalResult with confidence interval

    Raises:
        ConfigurationError: If confidence_level is not strictly inside (0, 1),
            or the method is unsupported.
    """
    confidence_level = validate_confidence_level(confidence_level)
    if method not in ("percentile", "basic"):
        # Fail fast: this parameter used to be accepted and silently ignored
        # (percentile regardless), which is how 'bca' could appear to work.
        raise ConfigurationError(
            f"Unsupported bootstrap method for the stratified path: {method!r} "
            "(use 'percentile' or 'basic')"
        )
    # THE STRATA MUST DESCRIBE EVERY ROW, checked before any stratum is formed.
    # ``group_indices`` below is built from ``np.where(groups == g)[0]``, so a
    # groups array SHORTER than data can only ever index the rows it covers: the
    # point estimate is then computed over every row and the interval over a
    # silent truncation of them. Measured 2026-09-27 through
    # bootstrap_over_index(20, mean-of-data, groups=np.array(['a'] * 5)):
    # point_estimate 9.5, lower_bound 0.845, upper_bound 3.155 (the interval of
    # rows 0..4), sample_size still 20, warnings []. An interval that does not
    # contain its own point estimate was published in silence. Now:
    # InvalidDataError, the same refusal _validation.check_consistent_length
    # gives for the same mistake.
    if len(groups) != len(data):
        raise InvalidDataError(
            f"stratified_bootstrap_ci: groups has {len(groups)} entr(ies) for "
            f"{len(data)} row(s). The strata must cover every row, otherwise the "
            f"resample can only draw from the rows groups describes and the "
            f"interval is built from a truncated slice of the data while the "
            f"point estimate uses all of it."
        )
    # A LENGTH CHECK IS NOT A COVERAGE CHECK. The refusal just above asserts "The
    # strata must cover every row" and only the LENGTH was enforced; see the block
    # above _absent_stratum_labels for the measured intervals that did not contain
    # their own point estimate. The check sits here, where the strata are formed, so
    # every caller inherits it, and it is repeated at the bootstrap_over_index entry
    # point for the same reason the length check is: the message a caller of THAT
    # function needs names ``n``, not ``data``.
    _refusal = _strata_coverage_refusal("stratified_bootstrap_ci", np.asarray(groups), len(data))
    if _refusal is not None:
        raise InvalidDataError(_refusal)
    if len(data) < 2:
        point_est = statistic(data, groups) if len(data) > 0 else np.nan
        return StatisticalResult(
            point_estimate=point_est,
            lower_bound=np.nan,
            upper_bound=np.nan,
            interval_type=IntervalType.CONFIDENCE,
            confidence_level=confidence_level,
            method=f"stratified_bootstrap_{method}",
            sample_size=len(data),
            n_bootstrap=0,
            metadata={"warning": "Insufficient data"},
        )

    rng = np.random.default_rng(random_state)
    unique_groups, _stratum_sizes = np.unique(groups, return_counts=True)

    # NO STRATUM WITH TWO ROWS IN IT IS NOT A RESAMPLE. ``rng.choice`` over a
    # stratum of one row can only return that row, so when EVERY stratum holds a
    # single row each replicate IS the original sample, every bootstrap statistic
    # is identical, and the percentile interval has zero width, which asserts the
    # statistic is known exactly. This is the per-stratum twin of the
    # ``len(data) < 2`` guard above, which cannot see it: the sample as a whole
    # is large enough. Measured 2026-09-27 through bootstrap_over_index(2,
    # mean-of-data, groups=np.array(['a', 'b'])): lower_bound == upper_bound ==
    # 0.5, standard_error 0.0, warnings []. Now: nan bounds plus a UserWarning,
    # with the point estimate kept, because it WAS measured. A mixed case is
    # untouched, and that is the over-correction control: 20 rows in 'a' plus 1
    # in 'b' still returns [7.5226, 12.0964] around a point estimate of 10.0,
    # because the 20-row stratum does vary under resampling.
    if len(_stratum_sizes) and int(_stratum_sizes.max()) < 2:
        warnings.warn(
            f"stratified_bootstrap_ci: every one of the {len(unique_groups)} strata "
            f"holds a single row, so a stratified resample can only ever return the "
            f"original sample and every bootstrap replicate is identical. No "
            f"interval was estimated (lower_bound and upper_bound are nan, which "
            f"means could not check); a zero-width interval would have claimed the "
            f"statistic is known exactly. The point estimate itself is measured.",
            UserWarning,
            stacklevel=2,
        )
        return StatisticalResult(
            point_estimate=statistic(data, groups),
            lower_bound=np.nan,
            upper_bound=np.nan,
            interval_type=IntervalType.CONFIDENCE,
            confidence_level=confidence_level,
            method=f"stratified_bootstrap_{method}",
            sample_size=len(data),
            n_bootstrap=0,
            metadata={
                "n_groups": len(unique_groups),
                "warning": "Every stratum holds one row; no resampling variation is possible",
            },
        )

    # Point estimate. A NaN one has no interval (see _nan_point_result); this is
    # also the path bootstrap_over_index and conditional_demographic_disparity_with_ci
    # (percentile, basic) take.
    point_estimate = statistic(data, groups)
    if _point_is_nan(point_estimate):
        return _nan_point_result(
            "stratified_bootstrap_ci",
            f"stratified_bootstrap_{method}",
            confidence_level,
            len(data),
            metadata={"n_groups": len(unique_groups)},
            point_estimate=point_estimate,
        )

    # Group indices for stratified sampling
    group_indices = {g: np.where(groups == g)[0] for g in unique_groups}

    # Stratified bootstrap resampling
    bootstrap_stats = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        # Sample within each group maintaining group sizes
        resample_idx_list: list[Any] = []
        for g, indices in group_indices.items():
            n_g = len(indices)
            sampled = rng.choice(indices, size=n_g, replace=True)
            resample_idx_list.extend(sampled)

        resample_idx = np.array(resample_idx_list)
        resample_data = data[resample_idx]
        resample_groups = groups[resample_idx]
        bootstrap_stats[i] = statistic(resample_data, resample_groups)

    # The family's one rule (see _bootstrap_replicates_refusal). Dropping NaN
    # resamples also narrowed a sealed CI: for a MAX statistic like multicalibration
    # alpha, the NaN resamples are the low-support ones.
    refused = _bootstrap_replicates_refusal(
        "stratified_bootstrap_ci",
        point_estimate,
        bootstrap_stats,
        f"stratified_bootstrap_{method}",
        confidence_level,
        len(data),
        metadata={"n_groups": len(unique_groups)},
    )
    if refused is not None:
        return refused

    if float(np.ptp(bootstrap_stats)) == 0.0:
        return _degenerate_bootstrap_result(
            "stratified_bootstrap_ci",
            point_estimate,
            f"stratified_bootstrap_{method}",
            confidence_level,
            len(data),
            len(bootstrap_stats),
            metadata={"n_groups": len(unique_groups)},
        )

    lower, upper, interval_meta = _interval_from_bootstrap(
        point_estimate, bootstrap_stats, confidence_level, method
    )
    se = float(np.std(bootstrap_stats, ddof=1))

    # The rare-outcome-in-a-small-stratum shortfall, said in the warning AND the
    # result (B2c, 2026-11-30); see bootstrap_ci for why both.
    limitation = _stratified_limitation(data, groups, method, confidence_level)
    if limitation is not None:
        warnings.warn(limitation["note"], UserWarning, stacklevel=2)
        interval_meta["coverage_limitation"] = limitation

    return StatisticalResult(
        point_estimate=point_estimate,
        lower_bound=lower,
        upper_bound=upper,
        interval_type=IntervalType.CONFIDENCE,
        confidence_level=confidence_level,
        method=f"stratified_bootstrap_{method}",
        sample_size=len(data),
        n_bootstrap=len(bootstrap_stats),
        standard_error=se,
        metadata={"n_groups": len(unique_groups), **interval_meta},
    )


def bootstrap_over_index(
    n: int,
    statistic: Callable[[np.ndarray], float],
    groups: Optional[np.ndarray] = None,
    *,
    n_bootstrap: int = RECOMMENDED_BOOTSTRAP_SAMPLES,
    confidence_level: float = 0.95,
    method: Literal["percentile", "bca", "basic"] = "percentile",
    random_state: Optional[int] = None,
) -> StatisticalResult:
    """Bootstrap an arbitrary closure ``statistic(index_array) -> float`` by resampling ROW
    INDICES, so a statistic that needs more than (y_true, y_pred, sensitive) -- e.g. y_prob, a
    strata array, or continuous controls -- can still get a confidence interval. Index the real
    arrays by the resampled indices inside the closure. When ``groups`` is given the resample is
    stratified within groups (group sizes preserved), matching the disparity metrics' _with_ci
    variants; otherwise it is a simple resample. Reuses ``bootstrap_ci`` /
    ``stratified_bootstrap_ci`` so the CI construction and NaN handling are identical.
    Note: ``method='bca'`` is only implemented for the unstratified branch; with
    ``groups`` given, use 'percentile' or 'basic' (the stratified path raises on 'bca').

    Raises:
        InvalidDataError: If ``groups`` is given and does not have exactly ``n``
            entries (the strata would describe different rows than the ones this
            function indexes), or via the stratified path if every stratum holds
            a single row, in which case nan bounds are returned instead.
        ConfigurationError: If ``method='bca'`` is combined with ``groups``, or
            ``n`` is not a whole count of rows.
    """
    # A ROW COUNT IS A WHOLE NUMBER (G2 audit, 2026-12-01): int(2.5) resampled 2
    # rows and int(True) one, each reported as that sample size.
    if not _is_whole(n) or n < 0:
        raise ConfigurationError(
            f"bootstrap_over_index: n must be a whole, non-negative number of rows, got {n!r}"
        )
    idx = np.arange(int(n))
    if groups is None:
        return bootstrap_ci(
            idx,
            lambda resampled: statistic(resampled),
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            method=method,
            random_state=random_state,
        )
    # THIS is the one place the length contract lives, because this function
    # builds ``idx = np.arange(int(n))`` itself: the caller passes ``n`` and a
    # groups array separately and nothing else can compare them. Measured
    # 2026-09-27 with n=20 and groups=np.array(['a'] * 5): point_estimate 9.5
    # (all 20 rows) with the interval [0.845, 3.155] (rows 0..4 only),
    # sample_size 20, warnings [], i.e. an interval that does not contain its own
    # point estimate. Now: InvalidDataError naming both lengths. Checked here as
    # well as in stratified_bootstrap_ci because the message a caller of this
    # function needs names ``n``, not ``data``.
    groups_arr = np.asarray(groups)
    if len(groups_arr) != len(idx):
        raise InvalidDataError(
            f"bootstrap_over_index: groups has {len(groups_arr)} entr(ies) but n={int(n)} "
            f"rows are being resampled. The strata must describe the same rows as the "
            f"index this function builds, otherwise the interval is estimated from a "
            f"truncated slice of the data while the point estimate uses all of it."
        )
    # ... AND THE SAME ARRAY MUST COVER EVERY ROW, not merely have the right count.
    # A groups array of exactly n entries whose strata leave rows out walked past the
    # length check above; see the block above _absent_stratum_labels.
    _refusal = _strata_coverage_refusal("bootstrap_over_index", groups_arr, int(n))
    if _refusal is not None:
        raise InvalidDataError(_refusal)
    # The stratified path does not implement 'bca'; fail closed with a clear
    # error rather than silently degrading, and narrow the type for the call.
    if method == "bca":
        raise ConfigurationError(
            "method='bca' is not supported for the stratified (grouped) bootstrap; "
            "use 'percentile' or 'basic'"
        )
    return stratified_bootstrap_ci(
        idx,
        groups_arr,
        lambda resampled_idx, _resampled_groups: statistic(resampled_idx),
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        method=method,
        random_state=random_state,
    )


# Bayesian Credible Intervals


def bayesian_proportion_ci(
    successes: int,
    trials: int,
    confidence_level: float = 0.95,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
) -> StatisticalResult:
    """
    Compute Bayesian credible interval for a proportion.

    Uses Beta-Binomial conjugate prior for exact posterior inference.
    Default prior is uniform (Beta(1,1)).

    Recommended for small samples (n < 30) where bootstrap may be unreliable.

    Args:
        successes: Number of successes (positive outcomes)
        trials: Total number of trials
        confidence_level: Credible level (e.g., 0.95)
        prior_alpha: Beta prior alpha parameter (default: 1 for uniform)
        prior_beta: Beta prior beta parameter (default: 1 for uniform)

    Returns:
        StatisticalResult with credible interval

    Note:
        For weakly informative prior, use Beta(0.5, 0.5) - Jeffreys prior
        For uninformative prior, use Beta(1, 1) - uniform prior

    Raises:
        ConfigurationError: If confidence_level is not strictly inside (0, 1).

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

    Ledger row: bayesian_proportion_ci. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    confidence_level = validate_confidence_level(confidence_level)

    # BGL-S2 (2026-09-16). Two refusals, in order.
    #
    # (1) The count pair was never validated, so bayesian_proportion_ci(11, 4)
    #     returned point_estimate=2.0 with sample_size=4: a "proportion" above 1
    #     from a posterior with a NEGATIVE beta parameter. That is a caller bug,
    #     not a could-not-check, so it fails loudly.
    if trials < 0 or successes < 0 or successes > trials:
        raise ConfigurationError(
            f"bayesian_proportion_ci: successes={successes}, trials={trials} is not a "
            f"valid count pair (need 0 <= successes <= trials)"
        )

    # (2) With trials == 0 the posterior IS the prior, and the prior mean was
    #     returned in the same field and the same shape as a measured selection
    #     rate: point_estimate=0.5, a 95% interval of [0.025, 0.975], and
    #     is_significant=True grading it. Only sample_size=0, one field of
    #     fifteen in to_dict(), distinguished it from a measurement. Nothing was
    #     observed, so nothing is reported: NaN across the estimate and both
    #     bounds (which is also what makes is_significant answer False rather
    #     than grading the prior), with the reason carried in metadata so a
    #     caller can tell could-not-check from measured WITHOUT reading source.
    if trials == 0:
        warnings.warn(
            "bayesian_proportion_ci: 0 trials, so the posterior IS the prior and "
            "nothing was observed. Returning point_estimate=nan and NaN bounds "
            f"(could not check), not the prior mean of "
            f"{prior_alpha / (prior_alpha + prior_beta)}.",
            UserWarning,
            stacklevel=2,
        )
        return StatisticalResult(
            point_estimate=float("nan"),
            lower_bound=float("nan"),
            upper_bound=float("nan"),
            interval_type=IntervalType.CREDIBLE,
            confidence_level=confidence_level,
            method="bayesian_beta_binomial",
            sample_size=0,
            standard_error=float("nan"),
            metadata={
                "prior": f"Beta({prior_alpha}, {prior_beta})",
                "posterior": f"Beta({prior_alpha}, {prior_beta})",
                "could_not_check": True,
                "could_not_check_reason": (
                    "0 trials: the posterior equals the prior, so no proportion was observed"
                ),
            },
        )

    # Posterior parameters
    post_alpha = prior_alpha + successes
    post_beta = prior_beta + (trials - successes)

    # Point estimate (posterior mean)
    point_estimate = post_alpha / (post_alpha + post_beta)

    # Credible interval from Beta quantiles
    alpha = 1 - confidence_level
    lower = _beta_ppf(alpha / 2, post_alpha, post_beta)
    upper = _beta_ppf(1 - alpha / 2, post_alpha, post_beta)

    # Posterior standard deviation
    var = (post_alpha * post_beta) / ((post_alpha + post_beta) ** 2 * (post_alpha + post_beta + 1))
    se = np.sqrt(var)

    return StatisticalResult(
        point_estimate=point_estimate,
        lower_bound=lower,
        upper_bound=upper,
        interval_type=IntervalType.CREDIBLE,
        confidence_level=confidence_level,
        method="bayesian_beta_binomial",
        sample_size=trials,
        standard_error=se,
        metadata={
            "prior": f"Beta({prior_alpha}, {prior_beta})",
            "posterior": f"Beta({post_alpha}, {post_beta})",
        },
    )


def bayesian_difference_ci(
    successes1: int,
    trials1: int,
    successes2: int,
    trials2: int,
    confidence_level: float = 0.95,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    n_samples: int = 10000,
    random_state: Optional[int] = None,
) -> StatisticalResult:
    """
    Compute Bayesian credible interval for difference between two proportions.

    Uses Monte Carlo sampling from posterior distributions.
    Ideal for comparing rates between small groups.

    Args:
        successes1: Successes in group 1
        trials1: Trials in group 1
        successes2: Successes in group 2
        trials2: Trials in group 2
        confidence_level: Credible level
        prior_alpha: Beta prior alpha
        prior_beta: Beta prior beta
        n_samples: Monte Carlo samples
        random_state: Random seed

    Returns:
        StatisticalResult with credible interval for (p1 - p2), or a NaN estimate
        and NaN bounds when either group has no observations.

    Raises:
        ConfigurationError: If confidence_level is not strictly inside (0, 1), or
            either (successes, trials) pair is not a valid count pair.

    BGL-G001 (2026-09-17). Neither count pair was validated and a group with
    ZERO observations was not refused, so the posterior for that group WAS THE
    PRIOR and its mean was differenced against a real measured rate. Measured at
    the public entry, before this change:

        bayesian_difference_ci(0, 0, 2, 100)
          -> point_estimate  0.4688      a 47-point "disparity"
             95% CI          [-0.0045, 0.9448]
             metadata        p_greater = 0.9703
             sample_size     100         group 1 contributed nothing, and only
                                         metadata['group1_size'] said so
        bayesian_difference_ci(0, 0, 0, 0)
          -> point_estimate -0.0001      "no gap", from no data at all
        bayesian_difference_ci(11, 4, 2, 10)
          -> ValueError: b <= 0          a raw numpy error from a negative
                                         posterior parameter

    0.47 is the Beta(1,1) prior mean of 0.5 minus group 2's measured 0.03. A
    reader gets a signed gap, a credible interval and a 97% posterior
    probability that group 1 is favoured, about a group nobody observed. The
    same two guards were added to :func:`bayesian_proportion_ci` on 2026-09-16
    (BGL-S2) and to :func:`risk_ratio` / :func:`odds_ratio` on 2026-09-17
    (BGL-S2b); this is that pair at the site they were missed, and it fails the
    same way each of those does: LOUDLY for an impossible table, NaN with a
    UserWarning for an empty one.
    """
    confidence_level = validate_confidence_level(confidence_level)

    for _label, _successes, _trials in (
        ("1", successes1, trials1),
        ("2", successes2, trials2),
    ):
        if _trials < 0 or _successes < 0 or _successes > _trials:
            raise ConfigurationError(
                f"bayesian_difference_ci: group {_label} has successes={_successes}, "
                f"trials={_trials}, which is not a valid count pair "
                f"(need 0 <= successes <= trials)"
            )

    if trials1 == 0 or trials2 == 0:
        warnings.warn(
            f"bayesian_difference_ci: group {'1' if trials1 == 0 else '2'} has no "
            f"observations (trials1={trials1}, trials2={trials2}), so its posterior "
            f"IS the prior and no gap was measured. Returning point_estimate=nan and "
            f"NaN bounds (could not check), not the "
            f"{prior_alpha / (prior_alpha + prior_beta)} prior mean differenced "
            f"against the other group's measured rate.",
            UserWarning,
            stacklevel=2,
        )
        return StatisticalResult(
            point_estimate=float("nan"),
            lower_bound=float("nan"),
            upper_bound=float("nan"),
            interval_type=IntervalType.CREDIBLE,
            confidence_level=confidence_level,
            method="bayesian_difference_monte_carlo",
            sample_size=trials1 + trials2,
            n_bootstrap=0,
            standard_error=float("nan"),
            metadata={
                "group1_size": trials1,
                "group2_size": trials2,
                "p_greater": float("nan"),
                "could_not_check": True,
                "could_not_check_reason": (
                    "a group with 0 trials has no observed rate, so the difference "
                    "would be taken against the prior mean"
                ),
            },
        )

    rng = np.random.default_rng(random_state)

    # Posterior parameters
    post_alpha1 = prior_alpha + successes1
    post_beta1 = prior_beta + (trials1 - successes1)
    post_alpha2 = prior_alpha + successes2
    post_beta2 = prior_beta + (trials2 - successes2)

    # Sample from posteriors
    samples1 = rng.beta(post_alpha1, post_beta1, size=n_samples)
    samples2 = rng.beta(post_alpha2, post_beta2, size=n_samples)

    # Difference samples
    diff_samples = samples1 - samples2

    # Point estimate and interval
    point_estimate = float(np.mean(diff_samples))
    alpha = 1 - confidence_level
    lower = np.percentile(diff_samples, 100 * alpha / 2)
    upper = np.percentile(diff_samples, 100 * (1 - alpha / 2))
    se = float(np.std(diff_samples))

    # Probability that p1 > p2
    prob_greater = np.mean(diff_samples > 0)

    return StatisticalResult(
        point_estimate=point_estimate,
        lower_bound=lower,
        upper_bound=upper,
        interval_type=IntervalType.CREDIBLE,
        confidence_level=confidence_level,
        method="bayesian_difference_monte_carlo",
        sample_size=trials1 + trials2,
        n_bootstrap=n_samples,
        standard_error=se,
        metadata={"p_greater": prob_greater, "group1_size": trials1, "group2_size": trials2},
    )


def wilson_score_interval(
    successes: int,
    trials: int,
    confidence_level: float = 0.95,
) -> StatisticalResult:
    """
    Wilson score confidence interval for a single proportion.

    Closed-form, well-behaved for small and large n alike; the standard
    choice for per-group rate intervals (better coverage than the normal
    approximation, no resampling needed).

    Reference:
        Wilson (1927); Brown, Cai & DasGupta (2001), "Interval Estimation
        for a Binomial Proportion".

    Raises:
        ConfigurationError: If confidence_level is not strictly inside (0, 1).
    """
    confidence_level = validate_confidence_level(confidence_level)
    trials = int(trials)
    successes = int(successes)
    # BGL-G001 (2026-09-17). The count pair was never validated, so an impossible
    # table was answered with a "proportion" outside [0, 1] and an interval that
    # looked ordinary. Measured at the public entry, before this change:
    #     wilson_score_interval(11, 4) -> point_estimate 2.75, CI [0.0, 1.0]
    # (the bounds are 0 and 1 only because a NaN half-width from sqrt of a
    # negative number is clipped by max/min, so nothing in the result said the
    # input was impossible). Same guard, same wave and same wording as
    # bayesian_proportion_ci / risk_ratio / odds_ratio in this file.
    if trials < 0 or successes < 0 or successes > trials:
        raise ConfigurationError(
            f"wilson_score_interval: successes={successes}, trials={trials} is not a "
            f"valid count pair (need 0 <= successes <= trials)"
        )
    if trials <= 0:
        return StatisticalResult(
            point_estimate=np.nan,
            lower_bound=np.nan,
            upper_bound=np.nan,
            interval_type=IntervalType.CONFIDENCE,
            confidence_level=confidence_level,
            method="wilson_score",
            sample_size=0,
        )
    from statistics import NormalDist

    p_hat = successes / trials
    # The exact normal quantile (2026-11-16), as the Newcombe interval in this file
    # already used. _norm_ppf was then the Abramowitz-Stegun rational approximation
    # (error up to about 4.5e-4 in z), which moved these bounds by about 7e-6 from
    # the published Wilson interval: 15 of 148 at 95% gave a lower bound of
    # 0.0623798 against statsmodels' 0.0623864. It is exact since 2026-12-01.
    z = NormalDist().inv_cdf(1 - (1 - confidence_level) / 2)
    z2 = z * z
    denom = 1 + z2 / trials
    center = (p_hat + z2 / (2 * trials)) / denom
    half = (z * np.sqrt(p_hat * (1 - p_hat) / trials + z2 / (4 * trials * trials))) / denom
    return StatisticalResult(
        point_estimate=p_hat,
        lower_bound=float(max(0.0, center - half)),
        upper_bound=float(min(1.0, center + half)),
        interval_type=IntervalType.CONFIDENCE,
        confidence_level=confidence_level,
        method="wilson_score",
        sample_size=trials,
    )


def _wilson_limits(successes: int, trials: int, z: float) -> Tuple[float, float]:
    """Wilson (1927) score limits for one proportion at a given normal quantile.

    The limits are pinned to exactly 0 at zero successes and exactly 1 at
    ``trials`` successes, where the closed form equals them analytically but
    floating point can land a hair either side.
    """
    p_hat = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p_hat + z2 / (2.0 * trials)) / denom
    half = (z / denom) * math.sqrt(p_hat * (1.0 - p_hat) / trials + z2 / (4.0 * trials * trials))
    lower = 0.0 if successes == 0 else max(0.0, center - half)
    upper = 1.0 if successes == trials else min(1.0, center + half)
    return lower, upper


def _newcombe_bounds(
    successes1: int, trials1: int, successes2: int, trials2: int, z: float
) -> Tuple[float, float, float]:
    """Newcombe hybrid score bounds on p1 - p2 at one normal quantile ``z``."""
    p1 = successes1 / trials1
    p2 = successes2 / trials2
    l1, u1 = _wilson_limits(successes1, trials1, z)
    l2, u2 = _wilson_limits(successes2, trials2, z)
    diff = p1 - p2
    lower = diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    upper = diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return diff, lower, upper


def _newcombe_hybrid_score_difference(
    successes1: int,
    trials1: int,
    successes2: int,
    trials2: int,
    confidence_level: float = 0.95,
) -> Tuple[float, float, float, float]:
    """Interval for a difference of two independent proportions, and its p-value.

    Returns ``(p1 - p2, lower, upper, p_value)``.

    WHY THIS METHOD (Pulse gap interval, 2026-10-09). Pulse used to put a
    percentile bootstrap on the reference-minus-worst selection-rate gap. A group
    with no positives resamples nothing but zeros, so it contributes no variance
    and the interval reflects only the OTHER group's sampling error. Measured on
    the platform's recruitment sample: 0 of 22 Native American applicants
    invited against 114 of 1,601 White gave a "95% interval" of 5.8 to 8.4
    points, confirmed after FDR correction (adjusted p 0.009), while the Wilson
    95% interval for 0 of 22 alone runs from 0% to 14.9%. The bootstrap had
    certified a gap that 22 people cannot establish.

    The Newcombe hybrid score interval (Newcombe 1998, method 10) combines the
    two groups' Wilson score limits, so each group's own uncertainty enters the
    interval, and it stays valid at zero counts and small n:

        L = d - sqrt((p1 - l1)^2 + (u2 - p2)^2)
        U = d + sqrt((u1 - p1)^2 + (p2 - l2)^2)

    with ``d = p1 - p2`` and ``(l_i, u_i)`` the Wilson limits of group i.
    Fagerland, Lydersen & Laake (2015) include it among their recommended
    intervals for the difference between two independent proportions. At
    healthy counts it agrees closely with the Wald and bootstrap intervals, so
    well-populated groups barely move.

    THE P-VALUE IS THE DUAL OF THE INTERVAL (test inversion, Casella & Berger
    2002, section 9.2.1): the smallest two-sided level ``alpha`` at which the
    ``1 - alpha`` Newcombe interval reaches zero. Wilson intervals nest as the
    level rises, so the bound that faces zero moves monotonically and the
    crossing is found by bisection on the normal quantile. By construction
    ``p_value < 1 - confidence_level`` exactly when this interval excludes zero,
    so a confirmation decided on the p-value (and on its Benjamini-Hochberg
    adjustment, which can only raise it) never contradicts the printed interval.

    References:
        Wilson EB (1927). Probable inference, the law of succession, and
        statistical inference. JASA 22(158):209-212.
        Newcombe RG (1998). Interval estimation for the difference between
        independent proportions: comparison of eleven methods. Statistics in
        Medicine 17(8):873-890.
        Fagerland MW, Lydersen S, Laake P (2015). Recommended confidence
        intervals for two independent binomial proportions. Statistical
        Methods in Medical Research 24(2):224-254.
        Casella G, Berger RL (2002). Statistical Inference, 2nd ed., 9.2.1.

    Raises:
        ConfigurationError: on an impossible count pair, an empty group, or a
            confidence level outside (0, 1).
    """
    from statistics import NormalDist

    confidence_level = validate_confidence_level(confidence_level)
    counts = (int(successes1), int(trials1), int(successes2), int(trials2))
    x1, n1, x2, n2 = counts
    if n1 <= 0 or n2 <= 0 or not (0 <= x1 <= n1) or not (0 <= x2 <= n2):
        raise ConfigurationError(
            f"_newcombe_hybrid_score_difference: ({x1}/{n1}, {x2}/{n2}) is not a valid "
            "pair of counts (need 0 <= successes <= trials and trials >= 1 in each group)"
        )
    z_level = NormalDist().inv_cdf(1.0 - (1.0 - confidence_level) / 2.0)
    diff, lower, upper = _newcombe_bounds(x1, n1, x2, n2, z_level)

    if diff == 0.0:
        return diff, lower, upper, 1.0

    def _facing_zero(z: float) -> float:
        # The bound on the side of zero, signed so it starts at |d| > 0 at z = 0
        # and falls monotonically as z grows.
        _, lo_z, hi_z = _newcombe_bounds(x1, n1, x2, n2, z)
        return lo_z if diff > 0 else -hi_z

    z_lo, z_hi = 0.0, 1.0
    while _facing_zero(z_hi) > 0.0:
        z_hi *= 2.0
        if z_hi > 1.0e6:
            # The bound never reaches zero at any representable level: the
            # p-value is below the smallest positive double.
            return diff, lower, upper, 0.0
    for _ in range(200):
        z_mid = 0.5 * (z_lo + z_hi)
        if _facing_zero(z_mid) > 0.0:
            z_lo = z_mid
        else:
            z_hi = z_mid
        if z_hi - z_lo <= 1e-12 * max(1.0, z_hi):
            break
    z_star = 0.5 * (z_lo + z_hi)
    p_value = float(min(1.0, math.erfc(z_star / math.sqrt(2.0))))
    return diff, lower, upper, p_value


# ---------------------------------------------------------------------------
# Intervals chosen by METRIC TYPE (2026-11-16).
# ---------------------------------------------------------------------------
#
# Until this date every disparity interval in compute_metric_with_ci was a
# stratified bootstrap, for two groups of 5,000 as for two groups of 12, and
# method='bayesian' warned and ran that same bootstrap. The bootstrap cannot
# resample what was not observed: a group with no events contributes no variance
# at all, so its interval collapses onto the other group's. The closed forms
# below are the ones the statistical literature recommends for rates:
#
#   single rate              Wilson (1927) score interval (wilson_score_interval)
#   difference of two rates  Newcombe (1998) hybrid score interval, method 10
#   ratio of two rates       Katz et al. (1978) logarithmic interval
#
# A SUMMARY OVER MORE THAN TWO GROUPS (highest minus lowest rate, or lowest over
# highest) has no closed form of its own. It is built from the pairwise intervals:
# every pair gets its Newcombe (or Katz) interval at the Bonferroni level
# 1 - alpha / K, K the number of pairs, so with probability at least 1 - alpha ALL
# pairwise intervals hold at once, and the summary statistic, which is the largest
# pairwise gap (or the smallest pairwise ratio), then lies between the bounds
# computed from them. Conservative when there are many groups, valid at any group
# size, and deterministic. The bootstrap of the max-min statistic was the
# alternative considered; it inherits the zero-count collapse described above.
_ORIENTATION_NOTE = (
    "each pair takes its higher observed rate as the reference; the signed interval "
    "is of the group minus the reference (negative when the group's rate is lower), "
    "the ratio of the group over the reference"
)


def _validated_count_pair(caller: str, label: str, successes: Any, trials: Any) -> Tuple[int, int]:
    successes_i, trials_i = int(successes), int(trials)
    if trials_i < 0 or successes_i < 0 or successes_i > trials_i:
        raise ConfigurationError(
            f"{caller}: group {label} has successes={successes_i}, trials={trials_i}, "
            f"which is not a valid count pair (need 0 <= successes <= trials)"
        )
    return successes_i, trials_i


def _unavailable_interval(
    method: str,
    confidence_level: float,
    sample_size: int,
    reason: str,
    null_value: float = 0.0,
    interval_type: IntervalType = IntervalType.CONFIDENCE,
) -> StatisticalResult:
    """A result that says no interval exists, and why. Never a zero-width interval."""
    return StatisticalResult(
        point_estimate=float("nan"),
        lower_bound=float("nan"),
        upper_bound=float("nan"),
        interval_type=interval_type,
        confidence_level=confidence_level,
        method=method,
        sample_size=sample_size,
        null_value=null_value,
        metadata={
            "interval_method": method,
            "could_not_check": True,
            "could_not_check_reason": reason,
        },
    )


def newcombe_difference_ci(
    successes1: int,
    trials1: int,
    successes2: int,
    trials2: int,
    confidence_level: float = 0.95,
) -> StatisticalResult:
    """Newcombe hybrid score interval for the difference ``p1 - p2`` of two rates.

    Method 10 of Newcombe (1998): the two groups' Wilson score limits are combined,

        L = d - sqrt((p1 - l1)^2 + (u2 - p2)^2)
        U = d + sqrt((u1 - p1)^2 + (p2 - l2)^2)

    with ``d = p1 - p2`` and ``(l_i, u_i)`` the Wilson limits of group i, so each
    group's own uncertainty enters the interval. It stays inside [-1, 1] and is
    valid at zero counts and small groups, where a bootstrap collapses.

    The result is SIGNED (``p1 - p2``) and carries ``null_value=0.0``. The
    two-sided p-value of the test of ``p1 == p2`` that this interval inverts is in
    ``metadata['p_value']``.

    References:
        Newcombe RG (1998). Interval estimation for the difference between
        independent proportions: comparison of eleven methods. Statistics in
        Medicine 17(8):873-890.

    Raises:
        ConfigurationError: on an impossible count pair or a confidence level
            outside (0, 1).
    """
    confidence_level = validate_confidence_level(confidence_level)
    x1, n1 = _validated_count_pair("newcombe_difference_ci", "1", successes1, trials1)
    x2, n2 = _validated_count_pair("newcombe_difference_ci", "2", successes2, trials2)
    if n1 == 0 or n2 == 0:
        return _unavailable_interval(
            "newcombe_hybrid_score",
            confidence_level,
            n1 + n2,
            f"group {'1' if n1 == 0 else '2'} has 0 trials, so it has no observed rate",
        )
    diff, lower, upper, p_value = _newcombe_hybrid_score_difference(
        x1, n1, x2, n2, confidence_level
    )
    return StatisticalResult(
        point_estimate=float(diff),
        lower_bound=float(lower),
        upper_bound=float(upper),
        interval_type=IntervalType.CONFIDENCE,
        confidence_level=confidence_level,
        method="newcombe_hybrid_score",
        sample_size=n1 + n2,
        null_value=0.0,
        metadata={
            "interval_method": "newcombe_hybrid_score",
            "p_value": p_value,
            "group1": [x1, n1],
            "group2": [x2, n2],
            "reference": "Newcombe (1998), method 10",
        },
    )


_KATZ_ZERO_CELL_NOTE = (
    "a cell of the two-by-two table was zero, so 0.5 was added to each of its four "
    "cells (Haldane-Anscombe) before the logarithmic interval was computed; the point "
    "estimate is the uncorrected ratio"
)


def katz_ratio_ci(
    successes1: int,
    trials1: int,
    successes2: int,
    trials2: int,
    confidence_level: float = 0.95,
) -> StatisticalResult:
    """Katz logarithmic interval for the ratio ``p1 / p2`` of two rates.

    ``log(p1 / p2) +/- z * sqrt(1/x1 - 1/n1 + 1/x2 - 1/n2)`` (Katz, Baptista, Azen
    and Pike 1978), exponentiated back to the ratio scale, so the interval is
    asymmetric around the ratio and never reaches zero.

    ZERO CELLS. The log-scale standard error is undefined when a group has no
    events or nothing but events. Only then, 0.5 is added to each of the four cells
    of the table (Haldane-Anscombe correction) and the interval is computed from the
    corrected counts; ``metadata['zero_cell_correction']`` is True and
    ``metadata['zero_cell_correction_note']`` says so in words. With no zero cell
    nothing is added. The point estimate is always the uncorrected ratio: ``inf``
    when only ``p2`` is zero, and NaN (no interval) when both rates are zero.

    The result carries ``null_value=1.0``, the ratio's parity value.

    References:
        Katz D, Baptista J, Azen SP, Pike MC (1978). Obtaining confidence intervals
        for the risk ratio in cohort studies. Biometrics 34(3):469-474.

    Raises:
        ConfigurationError: on an impossible count pair or a confidence level
            outside (0, 1).
    """
    from statistics import NormalDist

    confidence_level = validate_confidence_level(confidence_level)
    x1, n1 = _validated_count_pair("katz_ratio_ci", "1", successes1, trials1)
    x2, n2 = _validated_count_pair("katz_ratio_ci", "2", successes2, trials2)
    if n1 == 0 or n2 == 0:
        return _unavailable_interval(
            "katz_log",
            confidence_level,
            n1 + n2,
            f"group {'1' if n1 == 0 else '2'} has 0 trials, so it has no observed rate",
            null_value=1.0,
        )
    if x1 == 0 and x2 == 0:
        return _unavailable_interval(
            "katz_log",
            confidence_level,
            n1 + n2,
            "both rates are 0, so the ratio is 0/0 and has no value",
            null_value=1.0,
        )
    p1, p2 = x1 / n1, x2 / n2
    point = p1 / p2 if p2 > 0 else float("inf")
    corrected = 0 in (x1, n1 - x1, x2, n2 - x2)
    if corrected:
        a, m1, b, m2 = x1 + 0.5, n1 + 1.0, x2 + 0.5, n2 + 1.0
    else:
        a, m1, b, m2 = float(x1), float(n1), float(x2), float(n2)
    log_ratio = math.log((a / m1) / (b / m2))
    # Strictly positive: 1/a - 1/m1 is zero only when a == m1, a group of nothing
    # but events, and that is a zero cell, which the correction above has moved.
    se_log = math.sqrt(1.0 / a - 1.0 / m1 + 1.0 / b - 1.0 / m2)
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence_level) / 2.0)
    metadata: Dict[str, Any] = {
        "interval_method": "katz_log",
        "log_standard_error": se_log,
        "zero_cell_correction": corrected,
        "group1": [x1, n1],
        "group2": [x2, n2],
        "reference": "Katz, Baptista, Azen and Pike (1978)",
    }
    if corrected:
        metadata["zero_cell_correction_note"] = _KATZ_ZERO_CELL_NOTE
    return StatisticalResult(
        point_estimate=float(point),
        lower_bound=float(math.exp(log_ratio - z * se_log)),
        upper_bound=float(math.exp(log_ratio + z * se_log)),
        interval_type=IntervalType.CONFIDENCE,
        confidence_level=confidence_level,
        method="katz_log",
        sample_size=n1 + n2,
        standard_error=None,
        null_value=1.0,
        metadata=metadata,
    )


def _fold_difference(lower: float, upper: float) -> Tuple[float, float]:
    """Bounds on ``|d|`` for every ``d`` in ``[lower, upper]``."""
    smallest = 0.0 if lower <= 0.0 <= upper else min(abs(lower), abs(upper))
    return smallest, max(abs(lower), abs(upper))


def _fold_ratio(lower: float, upper: float) -> Tuple[float, float]:
    """Bounds on ``min(r, 1/r)`` for every ``r`` in ``[lower, upper]``, ``r > 0``."""

    def fold(r: float) -> float:
        if not r > 0.0:
            return 0.0
        if math.isinf(r):
            return 0.0
        return min(r, 1.0 / r)

    smallest = min(fold(lower), fold(upper))
    largest = 1.0 if lower <= 1.0 <= upper else max(fold(lower), fold(upper))
    return smallest, largest


_DISPARITY_STATISTICS = ("difference", "ratio")


def _checked_group_counts(
    caller: str, group_counts: Dict[Any, Tuple[int, int]], statistic: str
) -> List[Tuple[Any, int, int]]:
    if statistic not in _DISPARITY_STATISTICS:
        raise ConfigurationError(
            f"{caller}: statistic must be 'difference' or 'ratio', got {statistic!r}"
        )
    return [
        (label, *_validated_count_pair(caller, str(label), x, n))
        for label, (x, n) in group_counts.items()
    ]


def _plug_in_disparity(items: List[Tuple[Any, int, int]], statistic: str) -> float:
    rates = [x / n for _, x, n in items]
    if statistic == "difference":
        return float(max(rates) - min(rates))
    if max(rates) <= 0.0:
        return float("nan")
    return float(min(rates) / max(rates))


def _oriented_pairs(
    items: List[Tuple[Any, int, int]],
) -> List[Tuple[Tuple[Any, int, int], Tuple[Any, int, int]]]:
    """Every pair as ``(lower-rate group, higher-rate group)``."""
    from itertools import combinations

    pairs = []
    for first, second in combinations(items, 2):
        if first[1] / first[2] > second[1] / second[2]:
            first, second = second, first
        pairs.append((first, second))
    return pairs


def _aggregate_pairs(pair_bounds: List[Tuple[float, float]], statistic: str) -> Tuple[float, float]:
    """Bounds on the summary statistic from the pairwise (signed) bounds.

    The highest-minus-lowest gap is the LARGEST pairwise ``|d|``, so its bounds are
    the largest pairwise lower and upper magnitude. The lowest-over-highest ratio is
    the SMALLEST pairwise ``min(r, 1/r)``, so its bounds are the smallest pairwise
    folded lower and upper.
    """
    if statistic == "difference":
        folded = [_fold_difference(lo, hi) for lo, hi in pair_bounds]
        return max(f[0] for f in folded), max(f[1] for f in folded)
    folded = [_fold_ratio(lo, hi) for lo, hi in pair_bounds]
    return min(f[0] for f in folded), min(f[1] for f in folded)


def _rate_disparity_interval(
    group_counts: Dict[Any, Tuple[int, int]],
    statistic: str,
    confidence_level: float = 0.95,
    *,
    simultaneous: bool = True,
    family_size: Optional[int] = None,
) -> StatisticalResult:
    """Closed-form interval for the spread of a RATE across groups.

    ``statistic='difference'`` is the highest minus the lowest rate (never
    negative, the convention of ``demographic_parity_difference``);
    ``statistic='ratio'`` is the lowest over the highest (at most 1, the convention
    of ``disparate_impact_ratio``). ``group_counts`` maps each group to
    ``(successes, trials)`` of the rate.

    Two groups: the Newcombe (difference) or Katz (ratio) interval of the one pair,
    folded onto the statistic's scale (the lower bound of the gap is 0 when the
    signed interval spans 0). More than two groups: every pair at the Bonferroni
    level ``1 - alpha / family_size`` (``family_size`` defaults to the number of
    pairs), then aggregated, so the bounds hold simultaneously. ``simultaneous=False``
    leaves every pair at the nominal level; the gate's within-tolerance test uses
    that, because an intersection-union test needs no multiplicity adjustment
    (Berger 1982).

    The interval is widened, if needed, to contain the observed statistic. That can
    only happen under Katz's zero-cell correction, whose interval is centred on the
    corrected counts.
    """
    confidence_level = validate_confidence_level(confidence_level)
    items = _checked_group_counts("_rate_disparity_interval", group_counts, statistic)
    two = len(items) == 2
    base = "newcombe_hybrid_score" if statistic == "difference" else "katz_log"
    method = base if two else f"{base}_pairwise{'_bonferroni' if simultaneous else ''}"
    null_value = 0.0 if statistic == "difference" else 1.0
    total = sum(n for _, _, n in items)
    if len(items) < 2 or any(n == 0 for _, _, n in items):
        return _unavailable_interval(
            method,
            confidence_level,
            total,
            "fewer than two groups with at least one trial, so there is no pair to compare",
            null_value=null_value,
        )
    point = _plug_in_disparity(items, statistic)
    if not is_measured(point):
        return _unavailable_interval(
            method,
            confidence_level,
            total,
            "every group's rate is 0, so the ratio is 0/0 and has no value",
            null_value=null_value,
        )
    pairs = _oriented_pairs(items)
    k = int(family_size) if family_size else len(pairs)
    pair_level = 1.0 - (1.0 - confidence_level) / k if simultaneous and k > 1 else confidence_level
    pair_bounds: List[Tuple[float, float]] = []
    corrected_pairs: List[List[str]] = []
    for (low_label, low_x, low_n), (high_label, high_x, high_n) in pairs:
        if statistic == "difference":
            res = newcombe_difference_ci(high_x, high_n, low_x, low_n, pair_level)
        else:
            if high_x == 0:
                # Both rates are 0: the pair has no ratio and says nothing about
                # the lowest-over-highest statistic, whose highest rate is above 0.
                continue
            res = katz_ratio_ci(low_x, low_n, high_x, high_n, pair_level)
            if res.metadata.get("zero_cell_correction"):
                corrected_pairs.append([str(low_label), str(high_label)])
        pair_bounds.append((res.lower_bound, res.upper_bound))
    lower, upper = _aggregate_pairs(pair_bounds, statistic)
    lower, upper = min(lower, point), max(upper, point)
    metadata: Dict[str, Any] = {
        "interval_method": method,
        "statistic": "max_minus_min" if statistic == "difference" else "min_over_max",
        "n_groups": len(items),
        "n_pairs": len(pairs),
        "family_size": k,
        "per_pair_confidence_level": pair_level,
        "simultaneous": bool(simultaneous and k > 1),
        "orientation": _ORIENTATION_NOTE,
        "group_counts": {str(label): [x, n] for label, x, n in items},
    }
    if two:
        (low_label, _, _), (high_label, _, _) = pairs[0]
        metadata["group"] = str(low_label)
        metadata["reference_group"] = str(high_label)
        if pair_bounds:
            lo, hi = pair_bounds[0]
            # The agreed sign convention: group minus reference, reference the
            # higher-rate group, so a lower rate reads negative (AIF360's
            # statistical_parity_difference). The ratio is already group over
            # reference.
            metadata["signed_interval"] = [-hi, -lo] if statistic == "difference" else [lo, hi]
    if statistic == "ratio":
        metadata["zero_cell_correction"] = bool(corrected_pairs)
        if corrected_pairs:
            metadata["zero_cell_correction_pairs"] = corrected_pairs
            metadata["zero_cell_correction_note"] = _KATZ_ZERO_CELL_NOTE
    return StatisticalResult(
        point_estimate=point,
        lower_bound=float(lower),
        upper_bound=float(upper),
        interval_type=IntervalType.CONFIDENCE,
        confidence_level=confidence_level,
        method=method,
        sample_size=total,
        null_value=null_value,
        metadata=metadata,
    )


#: The seed a Jeffreys Monte Carlo interval uses when the caller gives none, so a
#: Bayesian interval is reproducible by default. It is recorded on every result.
JEFFREYS_DEFAULT_SEED = 0


def _jeffreys_rate_disparity_interval(
    group_counts: Dict[Any, Tuple[int, int]],
    statistic: str,
    confidence_level: float = 0.95,
    *,
    n_draws: int = 10000,
    random_state: Optional[int] = None,
) -> StatisticalResult:
    """Bayesian credible interval for the spread of a rate across groups.

    Each group's rate gets the Jeffreys posterior ``Beta(x + 0.5, n - x + 0.5)``
    (prior ``Beta(0.5, 0.5)``). ``n_draws`` Monte Carlo draws are taken per group
    with the seed ``random_state`` (``JEFFREYS_DEFAULT_SEED`` when None; the seed
    that ran is in ``metadata['random_seed']``). Every pair gets the equal-tailed
    credible interval of its signed difference (higher minus lower observed rate)
    or its ratio (lower over higher), and the pairs are aggregated exactly as
    :func:`_rate_disparity_interval` aggregates them, at the Bonferroni level when
    there are more than two groups.

    WHY PAIRWISE AND SIGNED, NOT THE POSTERIOR OF max - min. The posterior of the
    largest gap is strictly positive whatever the data, so its credible interval
    excludes 0 even for groups with identical counts: the fold pathology of the
    percentile bootstrap in Bayesian form. Folding the signed pairwise interval
    keeps 0 inside the interval whenever the data cannot tell the rates apart.

    The point estimate is the observed (plug-in) statistic, the value the metric
    itself reports; the interval is the posterior's.
    """
    confidence_level = validate_confidence_level(confidence_level)
    items = _checked_group_counts("_jeffreys_rate_disparity_interval", group_counts, statistic)
    two = len(items) == 2
    method = "jeffreys_beta_monte_carlo" + ("" if two else "_pairwise_bonferroni")
    null_value = 0.0 if statistic == "difference" else 1.0
    total = sum(n for _, _, n in items)
    if len(items) < 2 or any(n == 0 for _, _, n in items):
        return _unavailable_interval(
            method,
            confidence_level,
            total,
            "fewer than two groups with at least one trial, so there is no pair to compare",
            null_value=null_value,
            interval_type=IntervalType.CREDIBLE,
        )
    point = _plug_in_disparity(items, statistic)
    if not is_measured(point):
        return _unavailable_interval(
            method,
            confidence_level,
            total,
            "every group's rate is 0, so the ratio is 0/0 and has no value",
            null_value=null_value,
            interval_type=IntervalType.CREDIBLE,
        )
    n_draws = int(n_draws)
    if n_draws < 100:
        raise ConfigurationError(
            f"_jeffreys_rate_disparity_interval: n_draws={n_draws} is too few posterior "
            f"draws for a {confidence_level:.0%} credible interval (need at least 100)"
        )
    seed = JEFFREYS_DEFAULT_SEED if random_state is None else int(random_state)
    rng = np.random.default_rng(seed)
    draws = {label: rng.beta(x + 0.5, n - x + 0.5, size=n_draws) for label, x, n in items}
    pairs = _oriented_pairs(items)
    k = len(pairs)
    alpha = (1.0 - confidence_level) / k if k > 1 else 1.0 - confidence_level
    pair_bounds: List[Tuple[float, float]] = []
    for (low_label, _, _), (high_label, _, _) in pairs:
        if statistic == "difference":
            samples = draws[high_label] - draws[low_label]
        else:
            samples = draws[low_label] / draws[high_label]
        lo, hi = np.quantile(samples, [alpha / 2.0, 1.0 - alpha / 2.0])
        pair_bounds.append((float(lo), float(hi)))
    lower, upper = _aggregate_pairs(pair_bounds, statistic)
    lower, upper = min(lower, point), max(upper, point)
    metadata: Dict[str, Any] = {
        "interval_method": method,
        "statistic": "max_minus_min" if statistic == "difference" else "min_over_max",
        "prior": "Beta(0.5, 0.5) (Jeffreys)",
        "n_draws": n_draws,
        "random_seed": seed,
        "n_groups": len(items),
        "n_pairs": k,
        "per_pair_credible_level": 1.0 - alpha,
        "orientation": _ORIENTATION_NOTE,
        "group_counts": {str(label): [x, n] for label, x, n in items},
    }
    if two:
        (low_label, _, _), (high_label, _, _) = pairs[0]
        metadata["group"] = str(low_label)
        metadata["reference_group"] = str(high_label)
        lo, hi = pair_bounds[0]
        metadata["signed_interval"] = [-hi, -lo] if statistic == "difference" else [lo, hi]
    return StatisticalResult(
        point_estimate=point,
        lower_bound=float(lower),
        upper_bound=float(upper),
        interval_type=IntervalType.CREDIBLE,
        confidence_level=confidence_level,
        method=method,
        sample_size=total,
        null_value=null_value,
        metadata=metadata,
    )


# Metric FUNCTION -> (which rate it compares, which summary statistic). Filled in by
# classification.py for the rate metrics it defines, keyed by the function object, so
# compute_metric_with_ci knows a closed form applies without guessing from a name.
_RATE_DISPARITY_METRICS: Dict[Any, Tuple[str, str]] = {}

# (numerator, denominator) masks of each rate; a denominator of None is every row.
_RATE_MASKS: Dict[str, Callable[[np.ndarray, np.ndarray], Tuple[Any, Any]]] = {
    "selection": lambda yt, yp: (yp == 1, None),
    "tpr": lambda yt, yp: ((yp == 1) & (yt == 1), yt == 1),
    "fpr": lambda yt, yp: ((yp == 1) & (yt == 0), yt == 0),
    "fnr": lambda yt, yp: ((yp == 0) & (yt == 1), yt == 1),
    "ppv": lambda yt, yp: ((yp == 1) & (yt == 1), yp == 1),
    "npv": lambda yt, yp: ((yp == 0) & (yt == 0), yp == 0),
}


def _register_rate_disparity_metric(func: Callable, rate: str, statistic: str) -> None:
    if rate not in _RATE_MASKS or statistic not in _DISPARITY_STATISTICS:
        raise ConfigurationError(f"unknown rate {rate!r} or statistic {statistic!r}")
    _RATE_DISPARITY_METRICS[func] = (rate, statistic)


def _rate_disparity_counts(
    rate: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_attr: Any,
    min_group_size: int,
) -> Dict[str, Tuple[int, int]]:
    """``(successes, trials)`` of ``rate`` for every group the metric compares.

    The groups are the ones meeting ``min_group_size`` (the metric's own size gate);
    a group whose denominator is empty has no rate and is left out. The caller
    checks that these counts reproduce the metric's own point estimate before it
    uses them, so a metric whose group handling differs is never given an interval
    for a different statistic.
    """
    from ._grouping import GroupManager

    with warnings.catch_warnings():
        # The metric call that produced the point estimate has already warned
        # about dropped or missing groups; do not say it twice.
        warnings.simplefilter("ignore")
        gm = GroupManager(sensitive_attr, min_group_size=min_group_size)
        valid = gm.get_valid_groups(warn_if_empty=False)
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    numerator, denominator = _RATE_MASKS[rate](yt, yp)
    counts: Dict[str, Tuple[int, int]] = {}
    for name in valid:
        mask = gm.get_mask(name)
        rows = mask if denominator is None else mask & denominator
        trials = int(np.sum(rows))
        if trials == 0:
            continue
        counts[name] = (int(np.sum(rows & numerator)), trials)
    return counts


def bayesian_mean_ci(
    data: np.ndarray,
    confidence_level: float = 0.95,
    prior_mean: float = 0.0,
    prior_std: float = 10.0,
    n_samples: int = 10000,
    random_state: Optional[int] = None,
) -> StatisticalResult:
    """
    Compute Bayesian credible interval for a mean.

    A normal prior ``N(prior_mean, prior_std^2)`` on the mean and the reference
    prior ``1/sigma^2`` on the unknown variance. The posterior of the mean is
    drawn as a Student-t with ``n - 1`` degrees of freedom around the conjugate
    normal posterior mean, with the conjugate posterior standard deviation at
    the sample variance as its scale (``standard_error`` reports that scale).
    Until 2026-11-29 the sample variance was treated as known and the posterior
    was normal, which under-covered small samples (0.876 at n = 5 for a nominal
    95%); see tests/test_statistical_validity_coverage.py.

    Args:
        data: Data array
        confidence_level: Credible level
        prior_mean: Prior mean (default: 0)
        prior_std: Prior standard deviation (default: 10, weakly informative)
        n_samples: Monte Carlo samples
        random_state: Random seed

    Returns:
        StatisticalResult with credible interval

    Raises:
        ConfigurationError: If confidence_level is not strictly inside (0, 1).
    """
    confidence_level = validate_confidence_level(confidence_level)
    if len(data) < 2:
        return StatisticalResult(
            point_estimate=np.mean(data) if len(data) > 0 else np.nan,
            lower_bound=np.nan,
            upper_bound=np.nan,
            interval_type=IntervalType.CREDIBLE,
            confidence_level=confidence_level,
            method="bayesian_normal",
            sample_size=len(data),
            metadata={"warning": "Insufficient data"},
        )

    rng = np.random.default_rng(random_state)
    n = len(data)
    data_mean = np.mean(data)
    data_var = np.var(data, ddof=1)

    # BGL-G001 (2026-09-17). This estimator assumes a KNOWN variance and takes
    # the sample variance as that known value. A sample with no spread carries
    # no variance to assume, and the arithmetic then went two different ways for
    # the SAME data depending only on its length, because np.var of a constant
    # array is an ACCUMULATED statistic (the repo's standing lesson: it is
    # exactly 0.0 at some n and a tiny non-zero number at others). Measured at
    # the public entry, before this change, on a constant arm of 0.9:
    #
    #   n = 20  var 5.19e-32  -> point 0.9, 95% CI [0.8999999999999997,
    #                            0.8999999999999999], WIDTH 2.2e-16, and
    #                            is_significant True. A zero-width credible
    #                            interval is maximum certainty, and it was
    #                            produced from a sample with no information
    #                            about its own spread at all.
    #   n = 25  var 0.0       -> nan everywhere, announced by nothing but two
    #                            numpy RuntimeWarnings about dividing by zero.
    #
    # Constant arms are ordinary here: the pulse path scores LLM output at
    # temperature 0. Tested with np.ptp on the raw data, which is exact and
    # needs no epsilon, so both lengths now give the same honest refusal.
    if not np.all(np.isfinite(data)):
        warnings.warn(
            "bayesian_mean_ci: the data contains values that are not finite, so no "
            "mean and no interval were computed. Returning nan (could not check).",
            UserWarning,
            stacklevel=2,
        )
        return StatisticalResult(
            point_estimate=float("nan"),
            lower_bound=float("nan"),
            upper_bound=float("nan"),
            interval_type=IntervalType.CREDIBLE,
            confidence_level=confidence_level,
            method="bayesian_normal",
            sample_size=n,
            standard_error=float("nan"),
            metadata={
                "prior_mean": prior_mean,
                "prior_std": prior_std,
                "could_not_check": True,
                "could_not_check_reason": "the sample contains non-finite values",
            },
        )
    if float(np.ptp(data)) == 0.0:
        warnings.warn(
            f"bayesian_mean_ci: every observation is the identical value "
            f"{float(data[0]):.6g}, so the sample carries no variance for this "
            f"known-variance posterior to use and no interval is estimable. "
            f"Returning point_estimate=nan and NaN bounds (could not check), NOT a "
            f"zero-width credible interval at that value, which would read as "
            f"certainty. The MEAN IS OBSERVED AND EXACT; what cannot be estimated "
            f"is how precisely it is known.",
            UserWarning,
            stacklevel=2,
        )
        return StatisticalResult(
            point_estimate=float("nan"),
            lower_bound=float("nan"),
            upper_bound=float("nan"),
            interval_type=IntervalType.CREDIBLE,
            confidence_level=confidence_level,
            method="bayesian_normal",
            sample_size=n,
            standard_error=float("nan"),
            metadata={
                "prior_mean": prior_mean,
                "prior_std": prior_std,
                "observed_constant_value": float(data[0]),
                "could_not_check": True,
                "could_not_check_reason": (
                    "every observation is identical, so the sample variance this "
                    "estimator assumes as known is zero"
                ),
            },
        )

    # Posterior centre and scale of the conjugate normal model at the sample
    # variance.
    prior_var = prior_std**2
    post_var = 1 / (1 / prior_var + n / data_var)
    post_mean = post_var * (prior_mean / prior_var + n * data_mean / data_var)
    post_std = np.sqrt(post_var)

    # THE VARIANCE IS ESTIMATED, SO THE POSTERIOR OF THE MEAN HAS STUDENT-T TAILS
    # (P4, CB-02, 2026-11-29). This drew from a NORMAL posterior with the sample
    # variance plugged in as if it were known, which ignores the uncertainty of
    # that variance and is too narrow for a small sample. Measured as calibration
    # under the stated prior (true mean drawn from N(0, 10^2), observations
    # N(mean, 1), 2,000 replicates, nominal 95%): coverage 0.876 at n = 5, 0.912
    # at n = 10, 0.937 at n = 30. With the reference prior 1/sigma^2 on the
    # variance the marginal posterior of the mean is Student-t with n - 1 degrees
    # of freedom; it is exact as prior_std grows and errs on the wide side as the
    # normal prior sharpens, never the narrow side. Centre and scale are
    # unchanged, so a large sample gets the same interval as before.
    dof = n - 1
    samples = post_mean + post_std * rng.standard_t(dof, size=n_samples)

    # Credible interval
    alpha = 1 - confidence_level
    lower = np.percentile(samples, 100 * alpha / 2)
    upper = np.percentile(samples, 100 * (1 - alpha / 2))

    return StatisticalResult(
        point_estimate=post_mean,
        lower_bound=lower,
        upper_bound=upper,
        interval_type=IntervalType.CREDIBLE,
        confidence_level=confidence_level,
        method="bayesian_normal",
        sample_size=n,
        n_bootstrap=n_samples,
        standard_error=post_std,
        metadata={
            "prior_mean": prior_mean,
            "prior_std": prior_std,
            "posterior": f"Student-t(df={dof}, loc={float(post_mean):.6g}, scale={float(post_std):.6g})",
            "variance_prior": "reference prior 1/sigma^2 (the variance is estimated, not known)",
        },
    )


# Multiple Comparison Corrections


def _testable(p_values: np.ndarray, method: str) -> Tuple[np.ndarray, int]:
    """Which entries are real p-values, and how many are not.

    A NaN entry is a test that DID NOT RUN. Leaving it in inflates the family
    size and so penalises the tests that did run: measured 2026-09-08 on
    [0.001, nan, 0.9], the real 0.001 adjusted to 0.003 against a family of 3,
    where the honest family of 2 gives 0.002. An untestable comparison was
    making genuine findings harder to detect.
    """
    tested = np.isfinite(p_values)
    n_not_tested = int((~tested).sum())
    if n_not_tested:
        warnings.warn(
            f"{method}: {n_not_tested} of {len(p_values)} p-values are not finite, so "
            f"those hypotheses were NOT tested and are excluded from the family size. "
            f"Their rejection_mask entries are False because nothing was rejected, NOT "
            f"because they were tested and passed; read tested_mask alongside it.",
            UserWarning,
            stacklevel=3,
        )
    return tested, n_not_tested


def bonferroni_correction(p_values: np.ndarray, alpha: float = 0.05) -> MultipleTestingResult:
    """
    Apply Bonferroni correction for multiple comparisons.

    Conservative method that controls Family-Wise Error Rate (FWER).
    Use when you need strong control of Type I errors.

    Args:
        p_values: Array of p-values from multiple tests
        alpha: Significance level

    Returns:
        MultipleTestingResult with adjusted p-values

    Note:
        Adjusted p-value = min(p * n, 1) where n is number of tests
        Very conservative - may have low power with many tests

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

    Ledger row: bonferroni_correction. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    alpha = validate_alpha(alpha, fn="bonferroni_correction")
    p_values = np.asarray(p_values)
    p_values = np.asarray(p_values, dtype=float)
    tested, n_not_tested = _testable(p_values, "bonferroni_correction")
    n = int(tested.sum())

    adjusted = np.full(len(p_values), np.nan)
    rejected = np.zeros(len(p_values), dtype=bool)
    if n:
        adjusted[tested] = np.minimum(p_values[tested] * n, 1.0)
        rejected[tested] = adjusted[tested] < alpha

    return MultipleTestingResult(
        original_p_values=p_values,
        adjusted_p_values=adjusted,
        rejection_mask=rejected,
        method="bonferroni",
        significance_level=alpha,
        n_rejected=int(np.sum(rejected)),
        tested_mask=tested,
        n_not_tested=n_not_tested,
    )


def benjamini_hochberg_correction(
    p_values: np.ndarray, alpha: float = 0.05
) -> MultipleTestingResult:
    """
    Apply Benjamini-Hochberg False Discovery Rate (FDR) correction.

    Less conservative than Bonferroni, controls expected proportion
    of false discoveries among rejected hypotheses.

    Recommended for exploratory fairness analysis where some false
    positives are acceptable.

    Args:
        p_values: Array of p-values from multiple tests
        alpha: Target FDR level

    Returns:
        MultipleTestingResult with adjusted p-values

    Reference:
        Benjamini & Hochberg (1995). "Controlling the False Discovery Rate"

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

    Ledger row: benjamini_hochberg_correction. See docs/BETA_GO_LIVE_PLAN.md for the
    batch definitions.
    (end Beta Go-Live proof status)
    """
    alpha = validate_alpha(alpha, fn="benjamini_hochberg_correction")
    p_values = np.asarray(p_values, dtype=float)
    tested, n_not_tested = _testable(p_values, "benjamini_hochberg_correction")
    # The family is the tests that RAN. np.argsort also puts NaN last, so an
    # untested entry used to take a rank in the step-up procedure as well.
    tested_idx = np.flatnonzero(tested)
    p_tested = p_values[tested_idx]
    n = len(p_tested)

    if n == 0:
        return MultipleTestingResult(
            original_p_values=p_values,
            adjusted_p_values=np.full(len(p_values), np.nan),
            rejection_mask=np.zeros(len(p_values), dtype=bool),
            method="benjamini_hochberg",
            significance_level=alpha,
            n_rejected=0,
            tested_mask=tested,
            n_not_tested=n_not_tested,
        )

    # Sort p-values and get original order
    sorted_idx = np.argsort(p_tested)
    sorted_p = p_tested[sorted_idx]

    # Benjamini-Hochberg adjusted p-values
    adjusted = np.empty(n)
    cummin_val = 1.0

    for i in range(n - 1, -1, -1):
        # Adjusted p_i = min(p_{(i)} * n / i, p_{(i+1)})
        rank = i + 1
        adj_p = sorted_p[i] * n / rank
        cummin_val = min(adj_p, cummin_val)
        adjusted[sorted_idx[i]] = min(cummin_val, 1.0)

    full_adjusted = np.full(len(p_values), np.nan)
    full_adjusted[tested_idx] = adjusted
    rejected = np.zeros(len(p_values), dtype=bool)
    rejected[tested_idx] = adjusted < alpha

    return MultipleTestingResult(
        original_p_values=p_values,
        adjusted_p_values=full_adjusted,
        rejection_mask=rejected,
        method="benjamini_hochberg",
        significance_level=alpha,
        n_rejected=int(np.sum(rejected)),
        tested_mask=tested,
        n_not_tested=n_not_tested,
    )


def benjamini_yekutieli_correction(
    p_values: np.ndarray, alpha: float = 0.05
) -> MultipleTestingResult:
    """Benjamini-Yekutieli false discovery rate control under any dependence.

    The Benjamini-Hochberg step-up procedure controls the false discovery rate
    when the tests are independent or positively dependent. Rules found by one
    search and tested on the same held-out rows overlap (two rules can share
    most of their rows) and can depend on each other in either direction, so
    the step-up thresholds are divided by ``c(m) = 1 + 1/2 + ... + 1/m``, which
    keeps the false discovery rate at ``alpha`` under arbitrary dependence
    (Benjamini and Yekutieli 2001, Theorem 1.3). Adjusted p-values are
    ``min(1, min_{k >= i} m c(m) p_(k) / k)``.

    A non-finite p-value is a test that did not run: it is left out of the
    family, its adjusted value is NaN and ``tested_mask`` says so, exactly as in
    :func:`benjamini_hochberg_correction`.

    Reference:
        Benjamini, Y., & Yekutieli, D. (2001). The control of the false
        discovery rate in multiple testing under dependency. Annals of
        Statistics 29(4):1165-1188.
    """
    alpha = validate_alpha(alpha, fn="benjamini_yekutieli_correction")
    p_values = np.asarray(p_values, dtype=float)
    tested, n_not_tested = _testable(p_values, "benjamini_yekutieli_correction")
    tested_idx = np.flatnonzero(tested)
    p_tested = p_values[tested_idx]
    if np.any((p_tested < 0.0) | (p_tested > 1.0)):
        raise ConfigurationError(
            "benjamini_yekutieli_correction: every finite p-value must lie in [0, 1]"
        )
    n = len(p_tested)
    full_adjusted = np.full(len(p_values), np.nan)
    rejected = np.zeros(len(p_values), dtype=bool)
    if n:
        c_m = float(np.sum(1.0 / np.arange(1, n + 1)))
        order = np.argsort(p_tested, kind="mergesort")
        ranks = np.arange(1, n + 1, dtype=float)
        stepped = p_tested[order] * n * c_m / ranks
        # Running minimum from the largest p-value down: the step-up rule.
        stepped = np.minimum.accumulate(stepped[::-1])[::-1]
        adjusted = np.empty(n)
        adjusted[order] = np.minimum(stepped, 1.0)
        full_adjusted[tested_idx] = adjusted
        rejected[tested_idx] = adjusted < alpha
    return MultipleTestingResult(
        original_p_values=p_values,
        adjusted_p_values=full_adjusted,
        rejection_mask=rejected,
        method="benjamini_yekutieli",
        significance_level=alpha,
        n_rejected=int(np.sum(rejected)),
        tested_mask=tested,
        n_not_tested=n_not_tested,
    )


def apply_multiple_testing_correction(
    p_values: np.ndarray,
    method: Literal["bonferroni", "fdr", "benjamini_hochberg", "none"] = "fdr",
    alpha: float = 0.05,
) -> MultipleTestingResult:
    """
    Apply multiple testing correction with method selection.

    Args:
        p_values: Array of p-values
        method: Correction method
            - 'bonferroni': Conservative FWER control
            - 'fdr' or 'benjamini_hochberg': FDR control (recommended)
            - 'none': No correction (not recommended)
        alpha: Significance level

    Returns:
        MultipleTestingResult
    """
    alpha = validate_alpha(alpha, fn="apply_multiple_testing_correction")
    if method == "bonferroni":
        return bonferroni_correction(p_values, alpha)
    elif method in ("fdr", "benjamini_hochberg"):
        return benjamini_hochberg_correction(p_values, alpha)
    elif method == "none":
        # `method='none'` means NO CORRECTION, not "no bookkeeping". This branch
        # skipped `_testable` entirely, so a family holding a NaN answered
        # tested_mask=None and n_not_tested=0 with no warning, while the other two
        # methods on the identical input answered tested_mask=[True, False, True],
        # n_not_tested=1 and warned. Measured 2026-09-10 on [0.001, nan, 0.9].
        # A NaN entry is a hypothesis that DID NOT RUN whichever correction is
        # asked for, and `nan < alpha` is False, so its rejection_mask entry read
        # as "tested and not rejected" with nothing to contradict it.
        p_values = np.asarray(p_values, dtype=float)
        tested, n_not_tested = _testable(p_values, "apply_multiple_testing_correction(none)")
        rejected = np.zeros(len(p_values), dtype=bool)
        rejected[tested] = p_values[tested] < alpha
        adjusted = p_values.copy()
        adjusted[~tested] = np.nan
        return MultipleTestingResult(
            original_p_values=p_values,
            adjusted_p_values=adjusted,
            rejection_mask=rejected,
            method="none",
            significance_level=alpha,
            n_rejected=int(np.sum(rejected)),
            tested_mask=tested,
            n_not_tested=n_not_tested,
        )
    else:
        raise ConfigurationError(f"Unknown correction method: {method}")


# Effect Size Calculations


#: Spread, RELATIVE to the data's own magnitude, below which an array counts as
#: constant for the degeneracy guard in :func:`cohens_d`.
#:
#: Never an equality with zero. BGL5 A-evaluation-3, 2026-09-29: the guard below
#: was ``float(np.ptp(group1)) == 0.0 and float(np.ptp(group2)) == 0.0``, which is
#: exact for an array the CALLER made constant and false for one the caller
#: COMPUTED. ``compute_regression_effect_sizes`` forms its residual inside the
#: unit as ``y_true[mask] - y_pred[mask]``, so a model whose error is constant
#: within a group yields an array constant only up to rounding. Measured on 80
#: rows in two groups of 40, error exactly 0.0 for one and exactly 50.0 for the
#: other::
#:
#:     group a residual: 1 distinct value,  ptp 0.0
#:     group b residual: 3 distinct values, ptp 2.842170943040401e-14
#:                       (= one ulp at the magnitude of y_true, ~150)
#:     np.std(b, ddof=1) = 1.0176604434369563e-14
#:     cohens_d(a, b)    = -6948356750493589.0, ZERO warnings
#:
#: which is the same magnitude class (-4.3e15 at n=20) the block comment inside
#: the function records as the defect it was written to remove. 1e-12 of the
#: largest magnitude in play is about four thousand float64 ulps near 1.0, i.e.
#: rounding noise, and it is the value ``operations/monitoring/drift.py`` already
#: uses for the same question on a metric stream
#: (``_CONSTANT_STREAM_REL_TOL``). A group with any real variance clears it by
#: orders of magnitude: the two groups of 40 above measure a relative spread of
#: 0.44 and 0.42 on their PREDICTIONS, which keep their measured d of -1.5275.
#:
#: This is relative to the magnitude of the values HANDED IN, which is the wrong
#: scale when they were computed by subtracting two much larger arrays (a
#: residual of 50 formed from operands at 1e6 carries ~1.2e-10 of rounding, about
#: 2.3e-12 relative). A caller that COMPUTED its arrays therefore passes
#: ``constant_atol`` derived from its own operands; see
#: ``compute_regression_effect_sizes``.
_CONSTANT_SPREAD_REL_TOL = 1e-12


def cohens_d(
    group1: np.ndarray,
    group2: np.ndarray,
    pooled: bool = True,
    constant_atol: Optional[float] = None,
) -> float:
    """
    Compute Cohen's d effect size for difference between two groups.

    Provides standardized measure of the magnitude of difference,
    independent of sample size.

    Args:
        group1: Data for group 1
        group2: Data for group 2
        pooled: Use pooled standard deviation (default: True)
        constant_atol: Absolute spread below which a group counts as constant,
            for a caller that COMPUTED its arrays and therefore knows the
            resolution of the arithmetic that produced them. Default None
            derives it from the magnitude of the values handed in, at
            :data:`_CONSTANT_SPREAD_REL_TOL`.

    Returns:
        Cohen's d value, or NaN when it could not be measured: fewer than two
        observations in a group, or both groups constant (to within
        ``constant_atol``) with different means, where the standardising
        denominator is zero and the effect has no size in standard deviations.
        NaN, never a large finite number, which every ``isfinite`` guard
        downstream passes and an interpretation table labels "large"

    Interpretation:
        |d| < 0.2: Negligible
        0.2 ≤ |d| < 0.5: Small
        0.5 ≤ |d| < 0.8: Medium
        |d| ≥ 0.8: Large
    """
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)

    if n1 < 2 or n2 < 2:
        return np.nan

    # READINESS-6, 2026-09-10. THREE implementations of Cohen's d existed and
    # answered differently on the same input. `agents.action_bias._cohens_d`
    # was fixed on 2026-09-08 to refuse two constant-but-separated arms; this
    # one, the SHARED one in the statistics module, never was, and it is the
    # copy the experimentation lane calls.
    #
    # Measured across the three, two constant arms separated by 0.7:
    #
    #   n=5   _statistics: inf        agents: nan        llm: nan
    #   n=20  _statistics: -4.3e15    agents: -4.3e15    llm: nan
    #
    # Both of the first two miss at n=20 for the same reason: their guard was an
    # EXACT float test on an accumulated variance, and a constant array of a
    # value that is not exactly representable has a tiny non-zero variance at
    # some lengths and exactly zero at others. -4.3e15 is FINITE, so every
    # `math.isfinite` guard downstream passes it through and an interpretation
    # table labels it "large".
    #
    # `np.ptp` on the raw arrays is exact and needs no epsilon. Zero variance in
    # BOTH arms with equal means is a genuine zero effect and is preserved;
    # separated constant arms have an undefined standardised effect, and NaN
    # says so where inf would be compared against a threshold and where a
    # clamped magnitude would be graded.
    # BGL5 A-evaluation-3, 2026-09-29. `np.ptp` is exact, and the EQUALITY WITH
    # ZERO this test used to be was not: it asked whether the array is constant in
    # the last bit, which only a caller-supplied constant array is. See
    # _CONSTANT_SPREAD_REL_TOL above for the measured 6.9e15 that walked past it,
    # and never test an accumulated or computed statistic for exact equality with
    # zero. The tolerance is data-scaled, so it carries no units and does not
    # depend on what the values are recorded in.
    spread1 = float(np.ptp(group1))
    spread2 = float(np.ptp(group2))
    magnitude = max(abs(float(mean1)), abs(float(mean2)), spread1, spread2)
    # An all-zero pair has magnitude 0.0, and then this is `spread <= 0.0`,
    # the exact test, correctly, for the one case where exact is what the
    # data says.
    atol = _CONSTANT_SPREAD_REL_TOL * magnitude
    if constant_atol is not None:
        # A CALLER'S TOLERANCE IS A FLOOR, NOT A REPLACEMENT.
        # B4 tier-1 audit, 2026-09-30. `constant_atol` used to REPLACE the relative
        # bound above, which silently REMOVED coverage this function already had
        # whenever the caller's bound was the tighter of the two: four ulps is about
        # 9e-16 of a magnitude while the default is 1e-12 of it, so a caller whose
        # operands sit at the same magnitude as the values handed in made the test a
        # thousand times stricter than the default by trying to loosen it. Both are
        # lower bounds on what counts as constant, so the answer is the larger, and
        # a caller can only ever widen the refusal and never narrow it.
        atol = max(atol, abs(float(constant_atol)))
    constant_both = spread1 <= atol and spread2 <= atol
    if constant_both:
        # Means equal, or apart by no more than the same rounding noise that made
        # the arrays count as constant: a genuine zero effect, preserved.
        if mean1 == mean2 or abs(float(mean1) - float(mean2)) <= atol:
            # THE ZERO IS REAL BUT IT IS A ZERO AT THE RESOLUTION OF THE ARITHMETIC,
            # and it used to be SILENT. B4 tier-1 audit, 2026-09-30. Measured on a
            # prediction pair each constant to 7.5e-9 with a mean gap of 5e-8 inside
            # a 5.96e-8 tolerance: d = 0.0, graded "negligible", zero warnings, which
            # a reader cannot tell apart from a zero effect measured across two
            # varying groups. The VALUE is kept, deliberately (there is no separation
            # this arithmetic can resolve, so 0.0 is the honest number and nan would
            # discard it), and the disclosure is added, because a could-not-resolve
            # collapsed into a measured "negligible" is the same substitution this
            # whole guard exists to stop.
            if spread1 > 0.0 or spread2 > 0.0 or float(mean1) != float(mean2):
                warnings.warn(
                    f"cohens_d: both groups are constant to within {atol:.3g}, which is "
                    f"rounding noise at this magnitude (peak-to-peak {spread1:.3g} and "
                    f"{spread2:.3g}), and their means differ by "
                    f"{abs(float(mean1) - float(mean2)):.3g}, which is inside the same "
                    f"noise. Returning 0.0: there is no separation this arithmetic can "
                    f"resolve, so it is a zero AT THE RESOLUTION OF THE NUMBERS and NOT "
                    f"an effect size measured across two varying groups.",
                    UserWarning,
                    stacklevel=2,
                )
            return 0.0
        warnings.warn(
            f"cohens_d: both groups are constant (peak-to-peak {spread1:.3g} and "
            f"{spread2:.3g}, at or below the {atol:.3g} that is rounding noise at this "
            f"magnitude) and differ in mean by "
            f"{float(mean1 - mean2):.6g}, so the standardising denominator is zero and "
            f"Cohen's d is undefined. Returning nan, NOT 0.0 (which would read as no "
            f"effect for perfect separation) and NOT a large finite number (which the "
            f"previous exact-zero guard produced whenever it missed, including for an "
            f"array a caller COMPUTED rather than supplied). The SEPARATION IS "
            f"REAL; only its size in standard deviations is undefined, because there "
            f"are none.",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")

    if pooled:
        # Pooled standard deviation
        var1 = np.var(group1, ddof=1)
        var2 = np.var(group2, ddof=1)
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        return (mean1 - mean2) / pooled_std
    else:
        # Simple approach using average std
        std1 = np.std(group1, ddof=1)
        std2 = np.std(group2, ddof=1)
        avg_std = (std1 + std2) / 2
        return (mean1 - mean2) / avg_std


def risk_ratio(events1: int, total1: int, events2: int, total2: int) -> Tuple[float, float, float]:
    """
    Compute risk ratio (relative risk) with confidence interval.

    For binary outcomes, measures how many times more likely
    an event is in group 1 compared to group 2.

    Args:
        events1: Number of events in group 1
        total1: Total in group 1
        events2: Number of events in group 2
        total2: Total in group 2

    Returns:
        Tuple of (risk_ratio, lower_95_ci, upper_95_ci)

    Interpretation:
        RR = 1: No difference
        RR > 1: Higher risk in group 1
        RR < 1: Lower risk in group 1
    """
    # BGL-S2b (2026-09-17). The count pair was never validated, so an
    # IMPOSSIBLE table was answered with a confident measurement and a
    # confidence interval around it:
    #
    #     risk_ratio(11, 4, 2, 10) -> (13.75, 5.25, 35.98)
    #     odds_ratio(11, 4, 2, 10) -> (-6.29, nan, nan)
    #
    # 11 events in 4 trials is a caller bug, not a could-not-check, and -6.29
    # is not even in the range of an odds ratio, which is confined to
    # [0, inf). The identical `0 <= successes <= trials` guard was added to
    # bayesian_proportion_ci in the same file and the same wave; this is that
    # guard at the two sites that were missed. It fails LOUDLY, as that one
    # does, because there is no measurement to refuse: the input describes
    # nothing that can exist.
    for _label, _events, _total in (
        ("1", events1, total1),
        ("2", events2, total2),
    ):
        if _total < 0 or _events < 0 or _events > _total:
            raise ConfigurationError(
                f"risk_ratio: group {_label} has events={_events}, "
                f"total={_total}, which is not a valid count pair "
                f"(need 0 <= events <= total)"
            )

    # H-04. A group with ZERO observations has no risk to compare, and every
    # branch below used to answer with a number that means something specific:
    #
    #   risk_ratio(0, 0, 0, 0) -> 1.0    this function's own docstring, three
    #                                    lines up, defines RR = 1 as "No difference"
    #   risk_ratio(5, 10, 0, 0) -> inf   and inf beats every threshold, so an
    #                                    unmeasurable group becomes the WORST
    #                                    breach in the report
    #   risk_ratio(0, 0, 5, 10) -> 0.0
    #
    # An empty denominator is not a rate of zero. NaN, matching bootstrap_ci in
    # this same module, which returns nan/nan/nan rather than inventing a point
    # estimate when it has nothing to resample.
    if total1 <= 0 or total2 <= 0:
        warnings.warn(
            f"risk_ratio: group {'1' if total1 <= 0 else '2'} has no observations "
            f"(total1={total1}, total2={total2}), so no ratio was computed. "
            "Returning NaN rather than 1.0, inf or 0.0, each of which reads as a "
            "measured result.",
            UserWarning,
            stacklevel=2,
        )
        return np.nan, np.nan, np.nan

    p1 = events1 / total1
    p2 = events2 / total2

    if p2 == 0:
        # A measured zero risk in group 2 with events in group 1 is a genuine
        # infinite ratio; with no events anywhere it is 0/0, which is undefined.
        if p1 > 0:
            return np.inf, np.nan, np.nan
        return np.nan, np.nan, np.nan

    rr = p1 / p2

    # Log-scale confidence interval
    if events1 > 0 and events2 > 0:
        # BGL-S2 (2026-09-16). Each Katz variance term is (1/events - 1/total),
        # which is exactly zero when a group is SATURATED (every observation is
        # an event). With both arms saturated the standard error is zero and the
        # interval collapses to [rr, rr]: a zero-width 95% CI, i.e. perfect
        # certainty, from a table that carries none. Measured at the public
        # entry: risk_ratio(30, 30, 30, 30) -> (1.0, 1.0, 1.0).
        #
        # Tested on the STRUCTURE (events == total in both arms), never on
        # `se_log_rr == 0.0`: se_log_rr is an accumulated statistic and exact
        # equality with zero is not a reliable test of it.
        both_saturated = events1 >= total1 and events2 >= total2
        log_rr = np.log(rr)
        se_log_rr = np.sqrt((1 / events1) - (1 / total1) + (1 / events2) - (1 / total2))

        if both_saturated or not np.isfinite(se_log_rr):
            warnings.warn(
                f"risk_ratio: every observation is an event in both groups "
                f"({events1}/{total1} and {events2}/{total2}), so the log-scale "
                f"standard error is zero and no interval is estimable. Returning "
                f"NaN bounds rather than the zero-width interval [{rr}, {rr}], "
                f"which would read as certainty.",
                UserWarning,
                stacklevel=2,
            )
            lower, upper = np.nan, np.nan
        else:
            lower = np.exp(log_rr - 1.96 * se_log_rr)
            upper = np.exp(log_rr + 1.96 * se_log_rr)
    else:
        lower, upper = np.nan, np.nan

    return rr, lower, upper


def odds_ratio(events1: int, total1: int, events2: int, total2: int) -> Tuple[float, float, float]:
    """
    Compute odds ratio with confidence interval.

    For binary outcomes, compares odds of event between groups.
    Often used when risk ratio is not appropriate (e.g., case-control studies).

    Args:
        events1: Number of events in group 1
        total1: Total in group 1
        events2: Number of events in group 2
        total2: Total in group 2

    Returns:
        Tuple of (odds_ratio, lower_95_ci, upper_95_ci)

    Interpretation:
        OR = 1: No difference
        OR > 1: Higher odds in group 1
        OR < 1: Lower odds in group 1
    """
    # BGL-S2b (2026-09-17). The count pair was never validated, so an
    # IMPOSSIBLE table was answered with a confident measurement and a
    # confidence interval around it:
    #
    #     risk_ratio(11, 4, 2, 10) -> (13.75, 5.25, 35.98)
    #     odds_ratio(11, 4, 2, 10) -> (-6.29, nan, nan)
    #
    # 11 events in 4 trials is a caller bug, not a could-not-check, and -6.29
    # is not even in the range of an odds ratio, which is confined to
    # [0, inf). The identical `0 <= successes <= trials` guard was added to
    # bayesian_proportion_ci in the same file and the same wave; this is that
    # guard at the two sites that were missed. It fails LOUDLY, as that one
    # does, because there is no measurement to refuse: the input describes
    # nothing that can exist.
    for _label, _events, _total in (
        ("1", events1, total1),
        ("2", events2, total2),
    ):
        if _total < 0 or _events < 0 or _events > _total:
            raise ConfigurationError(
                f"odds_ratio: group {_label} has events={_events}, "
                f"total={_total}, which is not a valid count pair "
                f"(need 0 <= events <= total)"
            )

    # H-04, same shape as risk_ratio above. With no observations in a group
    # there is no odds to compare, and inf / 0.0 are both meaningful answers
    # that would be read as measurements.
    if total1 <= 0 or total2 <= 0:
        warnings.warn(
            f"odds_ratio: group {'1' if total1 <= 0 else '2'} has no observations "
            f"(total1={total1}, total2={total2}), so no ratio was computed.",
            UserWarning,
            stacklevel=2,
        )
        return np.nan, np.nan, np.nan

    nonevents1 = total1 - events1
    nonevents2 = total2 - events2

    # BGL-S2 (2026-09-16). The odds ratio is
    #     (events1 * nonevents2) / (nonevents1 * events2)
    # so the direction of a degenerate table is decided by BOTH arms, never by
    # one of them. The old test `if nonevents1 == 0 or events2 == 0: return inf`
    # fired on a table where group 2 was saturated too, making the true quantity
    # inf/inf, which is UNDEFINED, not infinite. Measured at the public entry:
    #     odds_ratio(29, 30, 29, 30) -> (1.0, 0.06, 16.8)
    #     odds_ratio(30, 30, 30, 30) -> (inf, nan, nan)
    #     odds_ratio( 0, 30,  0, 30) -> (inf, nan, nan)
    # i.e. the reported ratio jumped from 1.0 to INFINITY as the two groups
    # became MORE equal, and a reader following this docstring ("OR > 1: Higher
    # odds in group 1") was told two identical groups differ infinitely.
    # Deciding on the product terms keeps every genuinely one-sided table:
    # inf when only the denominator vanishes, 0.0 when only the numerator does,
    # and NaN (could not check) only for the 0/0 table.
    or_numerator = events1 * nonevents2
    or_denominator = nonevents1 * events2

    if or_numerator == 0 and or_denominator == 0:
        warnings.warn(
            f"odds_ratio: both groups are degenerate in the same direction "
            f"(events1={events1}/{total1}, events2={events2}/{total2}), so the "
            f"odds ratio is 0/0 and undefined. Returning NaN rather than inf or "
            f"0.0, each of which reads as a measured direction.",
            UserWarning,
            stacklevel=2,
        )
        return np.nan, np.nan, np.nan
    if or_denominator == 0:
        return np.inf, np.nan, np.nan
    if or_numerator == 0:
        return 0.0, np.nan, np.nan

    odds1 = events1 / nonevents1
    odds2 = events2 / nonevents2
    or_val = odds1 / odds2

    # Log-scale confidence interval (Woolf method)
    log_or = np.log(or_val)
    se_log_or = np.sqrt(1 / events1 + 1 / nonevents1 + 1 / events2 + 1 / nonevents2)

    lower = np.exp(log_or - 1.96 * se_log_or)
    upper = np.exp(log_or + 1.96 * se_log_or)

    return or_val, lower, upper


def interpret_effect_size(d: float, effect_type: str = "cohens_d") -> str:
    """
    Provide interpretation of effect size magnitude.

    Args:
        d: Effect size value
        effect_type: Type of effect size measure

    Returns:
        String interpretation
    """
    # `abs(nan) < 0.2` is False, and so is every later threshold, so an
    # unmeasurable effect size fell all the way through to "large". `d > 0` is
    # also False for NaN, so it picked a direction too. Measured 2026-09-08:
    # interpret_effect_size(nan) returned "large effect (lower in group 1)", the
    # most alarming sentence this function can produce, about nothing at all.
    # The ratio branch printed "group 1 has nanx lower risk".
    if not np.isfinite(d):
        warnings.warn(
            f"interpret_effect_size: the effect size is {d}, which is not a finite "
            f"number, so it cannot be graded. Returning a not-interpretable string "
            f"rather than a magnitude.",
            UserWarning,
            stacklevel=2,
        )
        return f"not interpretable (effect size is {d}, not a measured value)"

    d_abs = abs(d)

    if effect_type == "cohens_d":
        if d_abs < 0.2:
            magnitude = "negligible"
        elif d_abs < 0.5:
            magnitude = "small"
        elif d_abs < 0.8:
            magnitude = "medium"
        else:
            magnitude = "large"

        if d == 0:
            # EXACTLY zero has no direction, and `"higher" if d > 0 else "lower"`
            # called it "lower in group 1". A direction is a claim about which
            # group is worse off, and there is none here: the groups are equal on
            # this statistic. Measured 2026-09-25: interpret_effect_size(0.0) ->
            # "negligible effect (lower in group 1)".
            return f"{magnitude} effect (the groups are equal on this statistic)"
        direction = "higher" if d > 0 else "lower"
        return f"{magnitude} effect ({direction} in group 1)"

    elif effect_type in ("risk_ratio", "odds_ratio"):
        if 0.9 <= d <= 1.1:
            return "negligible difference"
        elif d <= 0:
            # BGL-G001 (2026-09-17). The `else` branch below computes 1 / d, and
            # a ratio of exactly 0.0 is a MEASURED result that `odds_ratio` in
            # this same module returns by design (its `or_numerator == 0` branch,
            # e.g. odds_ratio(0, 30, 5, 30) -> (0.0, nan, nan)), so
            # interpret_effect_size(0.0, "odds_ratio") raised ZeroDivisionError
            # on a real measurement. The reading is not "no effect": zero odds in
            # group 1 against positive odds in group 2 is total separation, the
            # strongest finding the table can carry, and it must not be lost to a
            # crash or reported as negligible.
            noun = "risk" if effect_type == "risk_ratio" else "odds"
            return f"group 1 has zero {noun} while group 2 does not (total separation)"
        elif d > 1:
            return f"group 1 has {d:.2f}x {'higher risk' if effect_type == 'risk_ratio' else 'higher odds'}"
        else:
            return f"group 1 has {1 / d:.2f}x {'lower risk' if effect_type == 'risk_ratio' else 'lower odds'}"

    return f"effect size = {d:.3f}"


# Utility Functions for Statistical Distributions


def _norm_ppf(p: float) -> float:
    """
    Inverse CDF of standard normal distribution (scipy's ``ndtri``, exact to
    double precision). Below 0 and above 1 it is minus and plus infinity.

    It was the Abramowitz and Stegun 26.2.23 rational approximation, kept "to
    avoid scipy dependency", with an error up to about 4.5e-4: the 95% critical
    value came out 1.96039 against 1.95996, and every BCa, empirical-likelihood
    and power figure built on it carried that error. scipy has been a hard
    dependency since 0.0.9 (G2 consolidation, 2026-12-01).
    """
    if p <= 0:
        return -np.inf
    if p >= 1:
        return np.inf
    from scipy.special import ndtri

    return float(ndtri(p))


def _norm_cdf(x: float) -> float:
    """
    CDF of standard normal distribution.

    Uses error function approximation.
    """
    return 0.5 * (1 + _erf(x / np.sqrt(2)))


def _erf(x: float) -> float:
    """Error function approximation."""
    # Save the sign
    sign = 1 if x >= 0 else -1
    x = abs(x)

    # Constants
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911

    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-x * x)

    return sign * y


def _beta_ppf(p: float, a: float, b: float, tol: float = 1e-8) -> float:
    """
    Inverse CDF of Beta distribution.

    Delegates to ``scipy.stats.beta.ppf`` (scipy is a hard core dependency).
    The homegrown Newton-Raphson below remains only as a last-resort fallback:
    it is numerically unreliable for skewed shapes, e.g. it returned 0.9999
    for ``ppf(0.025, a=3, b=17)`` where the true value is 0.0338, collapsing
    "95%" credible intervals to ~55% actual coverage.
    """
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0

    try:
        from scipy.stats import beta as _scipy_beta

        return float(_scipy_beta.ppf(p, a, b))
    except ImportError:  # pragma: no cover - scipy is a core dependency
        import warnings as _warnings

        _warnings.warn(
            "scipy unavailable: falling back to an approximate Beta PPF; "
            "Bayesian credible intervals may be inaccurate.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Initial guess using normal approximation
    mean = a / (a + b)
    var = (a * b) / ((a + b) ** 2 * (a + b + 1))
    x = mean + np.sqrt(var) * _norm_ppf(p)
    x = np.clip(x, 0.001, 0.999)

    # Newton-Raphson iterations
    for _ in range(100):
        cdf_x = _beta_cdf(x, a, b)
        pdf_x = _beta_pdf(x, a, b)

        if pdf_x < 1e-10:
            break

        dx = (cdf_x - p) / pdf_x
        x = x - dx
        x = np.clip(x, 0.0001, 0.9999)

        if abs(dx) < tol:
            break

    return x


def _beta_cdf(x: float, a: float, b: float) -> float:
    """
    CDF of Beta distribution using incomplete beta function.

    Uses continued fraction expansion.
    """
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0

    # Use regularized incomplete beta function
    return _regularized_beta(x, a, b)


def _beta_pdf(x: float, a: float, b: float) -> float:
    """PDF of Beta distribution."""
    if x <= 0 or x >= 1:
        return 0.0

    log_pdf = (a - 1) * np.log(x) + (b - 1) * np.log(1 - x)
    log_pdf -= _log_beta(a, b)

    return np.exp(log_pdf)


def _log_beta(a: float, b: float) -> float:
    """Log of Beta function."""
    return _log_gamma(a) + _log_gamma(b) - _log_gamma(a + b)


def _log_gamma(x: float) -> float:
    """Log-gamma function (Lanczos approximation)."""
    if x <= 0:
        return np.inf

    g = 7
    c = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ]

    if x < 0.5:
        return np.log(np.pi / np.sin(np.pi * x)) - _log_gamma(1 - x)

    x -= 1
    s = c[0]
    for i in range(1, g + 2):
        s += c[i] / (x + i)

    t = x + g + 0.5
    return 0.5 * np.log(2 * np.pi) + (x + 0.5) * np.log(t) - t + np.log(s)


def _regularized_beta(x: float, a: float, b: float) -> float:
    """
    Regularized incomplete beta function I_x(a, b).

    Uses continued fraction expansion.
    """
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0

    # Use symmetry if needed
    if x > (a + 1) / (a + b + 2):
        return 1 - _regularized_beta(1 - x, b, a)

    # Continued fraction
    front = np.exp(a * np.log(x) + b * np.log(1 - x) - _log_beta(a, b)) / a

    f = 1.0
    c = 1.0
    d = 0.0

    for m in range(1, 200):
        # Even step
        num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1 + num * d
        c = 1 + num / c
        d = 1 / d
        f *= d * c

        # Odd step
        num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1 + num * d
        c = 1 + num / c
        d = 1 / d
        delta = d * c
        f *= delta

        if abs(delta - 1) < 1e-10:
            break

    return front * f


# High-Level Interface for Fairness Metrics with Statistical Validation


def _permutation_count(alpha: float) -> Tuple[int, bool]:
    """How many permutations the exactness gate wants, and whether the cap bound.

    The gate rejects at alpha/2, and the smallest p-value reachable from n
    permutations is 1/(n+1), so n must exceed 2/alpha to be able to reject at
    all; the 4/alpha here keeps a factor of two of headroom.

    ``MAX_PERMUTATIONS`` caps it. That ceiling matters because the count is
    driven by a caller-supplied confidence_level: 0.9999 asks for 40,001 full
    metric recomputations and 0.99999 for 400,001, with no progress output.
    When the cap binds, the run keeps the design's headroom only until
    1/(n+1) reaches alpha/2; past that the gate can no longer reject at all and
    the lower bound stays at the fold (0.0). Either way the effect is a WIDER,
    more conservative interval, never a narrower one -- but it is no longer the
    exact test the method name implies, so the caller is told: the returned flag
    drives ``permutation_resolution_limited`` in the result metadata, alongside
    ``min_resolvable_p_value`` so a reader can compare it to alpha/2 themselves.

    Returns (n_permutations, capped).
    """
    wanted = max(199, int(np.ceil(4.0 / max(alpha, 1e-6))))
    return min(wanted, MAX_PERMUTATIONS), wanted > MAX_PERMUTATIONS


def compute_metric_with_ci(
    metric_func: Callable,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_attr: np.ndarray,
    n_bootstrap: int = RECOMMENDED_BOOTSTRAP_SAMPLES,
    confidence_level: float = 0.95,
    method: Literal["auto", "bootstrap", "bayesian"] = "auto",
    random_state: Optional[int] = None,
    null_value: float = 0.0,
    **metric_kwargs,
) -> StatisticalResult:
    """
    Compute a fairness metric with a confidence interval.

    Method selection, by METRIC TYPE (2026-11-16). ``result.method`` (and
    ``metadata['interval_method']``) always names the interval that was built.

    * ``method='auto'`` on a RATE metric (``demographic_parity_difference``,
      ``demographic_parity_ratio`` / ``disparate_impact_ratio``,
      ``equal_opportunity_difference``, ``fpr_parity_difference``,
      ``fnr_parity_difference``, ``predictive_parity_difference``,
      ``negative_predictive_value_difference``): a closed form, at any group
      size. Two groups: the Newcombe hybrid score interval for a difference
      (``'newcombe_hybrid_score'``) or the Katz logarithmic interval for a ratio
      (``'katz_log'``, with 0.5 added to the cells only when a cell is zero,
      recorded in ``metadata['zero_cell_correction']``). More than two groups:
      the pairwise intervals at the Bonferroni level, aggregated so the bounds
      hold for the highest-minus-lowest gap (or the lowest-over-highest ratio)
      simultaneously (``'newcombe_hybrid_score_pairwise_bonferroni'``,
      ``'katz_log_pairwise_bonferroni'``). The per-group counts must reproduce
      the metric's own point estimate; when they do not, the stratified bootstrap
      runs instead and ``metadata['closed_form_unavailable']`` says why.
      ``n_bootstrap`` and ``random_state`` are not used by a closed form.
    * ``method='auto'`` on any other metric: the stratified bootstrap with
      ``n_bootstrap`` resamples, twice that many when a group is below
      ``SMALL_SAMPLE_THRESHOLD`` rows (with a warning).
    * ``method='bootstrap'``: the stratified bootstrap, for every metric.
    * ``method='bayesian'``: a genuine Bayesian credible interval, on a rate
      metric only. Each group's rate gets the Jeffreys posterior
      ``Beta(x + 0.5, n - x + 0.5)``; ``n_bootstrap`` posterior draws per group
      (at least 100) with the seed ``random_state``, or
      ``JEFFREYS_DEFAULT_SEED`` when None, recorded in
      ``metadata['random_seed']`` (``'jeffreys_beta_monte_carlo'``). On any
      other metric it raises ConfigurationError. Until 2026-11-16 it warned and
      ran the bootstrap, so a caller who asked for a Bayesian interval received
      a resampling interval.

    The bootstrap construction below applies only to the bootstrap paths.

    Interval construction (changed 2026-08-22): for a FOLDED, nonnegative
    statistic anchored at zero (max-min spreads; detected when the point
    estimate and every resample are nonnegative AND the permutation-null
    distribution of the metric sits within one support-width of 0) the
    interval is fold-debiased: the lower bound is 0 unless a permutation
    test of the sensitive attribute rejects the exchangeability null at
    level alpha/2 (then the clipped basic lower bound), and the upper bound
    is the wider of the percentile and basic upper bounds. Nonnegative
    statistics whose null value is elsewhere (min/max ratios with parity at
    1, level statistics) keep the percentile interval, as do signed
    statistics. Previously a raw percentile interval was used, which for
    these metrics had 0% coverage at the parity null and reported
    is_significant=True for every perfectly fair model (a percentile CI
    inherits the plug-in bias of the max statistic and cannot reach the
    boundary; Efron & Tibshirani 1993, ch. 10). Signed statistics keep the
    percentile interval. The permutation p-value, when computed, is exposed
    in ``metadata['permutation_p_value']``.

    Args:
        metric_func: Fairness metric function to compute
        y_true: True labels
        y_pred: Predicted labels
        sensitive_attr: Protected attribute
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level
        method: 'auto' (a closed form for a rate metric, else the bootstrap),
            'bootstrap', or 'bayesian' (Jeffreys posterior, rate metrics only).
            See "Method selection" above. Any other value raises
            ConfigurationError rather than silently running a bootstrap.
        random_state: Random seed
        null_value: The value *metric_func* takes under the parity null, carried
            onto the result so ``StatisticalResult.is_significant`` tests the
            interval against the right anchor. 0.0 (the default) is correct for
            every difference and spread statistic; pass 1.0 for a RATIO metric,
            whose parity value is 1 and for which a zero-anchored test is True
            for every possible input, including a perfectly fair model.
        **metric_kwargs: Additional arguments for metric function

    Returns:
        StatisticalResult with point estimate and interval

    Example:
        >>> from vfairness import demographic_parity_difference
        >>> result = compute_metric_with_ci(
        ...     demographic_parity_difference,
        ...     y_true, y_pred, gender,
        ...     min_group_size=30
        ... )
        >>> print(f"DP Diff: {result.point_estimate:.3f} "
        ...       f"[{result.lower_bound:.3f}, {result.upper_bound:.3f}]")

    Raises:
        ConfigurationError: If confidence_level is not strictly inside (0, 1),
            if method is not one of 'auto', 'bootstrap', 'bayesian', or if
            method is 'bayesian' and ``metric_func`` is not a rate metric.
    """
    confidence_level = validate_confidence_level(confidence_level)
    if method not in ("auto", "bootstrap", "bayesian"):
        raise ConfigurationError(
            f"method must be 'auto', 'bootstrap' or 'bayesian', got {method!r}."
        )
    rate_spec = _RATE_DISPARITY_METRICS.get(metric_func)
    if method == "bayesian" and rate_spec is None:
        name = getattr(metric_func, "__name__", repr(metric_func))
        raise ConfigurationError(
            f"method='bayesian' is available for rate metrics only (a selection, "
            f"true-positive, false-positive, false-negative or predictive-value rate "
            f"compared across groups), and {name} is not one. Use method='bootstrap' "
            f"or 'auto'. It used to warn and run the bootstrap, which is not a "
            f"Bayesian interval."
        )

    from ._grouping import GroupManager

    # Determine group sizes
    gm = GroupManager(sensitive_attr, min_group_size=1)
    group_sizes = gm.get_group_sizes()

    if not group_sizes:
        # Every row was excluded upstream (e.g. all labels missing), so there
        # is nothing to resample. Degrade gracefully with a NaN interval
        # instead of crashing on min() over an empty dict.
        warnings.warn(
            "No data remains after exclusions; cannot compute a confidence "
            "interval. Returning a NaN interval.",
            UserWarning,
        )
        try:
            point_estimate = metric_func(y_true, y_pred, sensitive_attr, **metric_kwargs)
        except Exception:
            point_estimate = float("nan")
        return StatisticalResult(
            point_estimate=point_estimate,
            lower_bound=np.nan,
            upper_bound=np.nan,
            interval_type=IntervalType.CONFIDENCE,
            confidence_level=confidence_level,
            method="unavailable_no_data",
            sample_size=0,
            n_bootstrap=0,
            null_value=null_value,
            metadata={"warning": "No data after exclusions"},
        )

    min_size = min(group_sizes.values())

    closed_form_note: Optional[str] = None
    if rate_spec is not None and method in ("auto", "bayesian"):
        rate, statistic = rate_spec
        point_estimate = metric_func(y_true, y_pred, sensitive_attr, **metric_kwargs)
        counts = _rate_disparity_counts(
            rate, y_true, y_pred, sensitive_attr, int(metric_kwargs.get("min_group_size", 30))
        )
        reproduced = (
            _plug_in_disparity(
                _checked_group_counts("compute_metric_with_ci", counts, statistic), statistic
            )
            if len(counts) >= 2
            else float("nan")
        )
        consistent = (
            is_measured(point_estimate)
            and is_measured(reproduced)
            and abs(float(point_estimate) - reproduced) <= 1e-9 * max(1.0, abs(reproduced))
        )
        if consistent:
            if method == "bayesian":
                closed = _jeffreys_rate_disparity_interval(
                    counts,
                    statistic,
                    confidence_level,
                    n_draws=n_bootstrap,
                    random_state=random_state,
                )
            else:
                closed = _rate_disparity_interval(counts, statistic, confidence_level)
            closed.point_estimate = float(point_estimate)
            closed.null_value = null_value
            closed.metadata["group_sizes"] = group_sizes
            return closed
        closed_form_note = (
            "the metric's point estimate is not a measurement on this data"
            if not is_measured(point_estimate)
            else "the per-group counts do not reproduce the metric's point estimate"
        )
        if method == "bayesian":
            unavailable = _unavailable_interval(
                "jeffreys_beta_monte_carlo",
                confidence_level,
                int(sum(group_sizes.values())),
                f"no Bayesian interval: {closed_form_note}",
                null_value=null_value,
                interval_type=IntervalType.CREDIBLE,
            )
            unavailable.point_estimate = point_estimate
            return unavailable

    # Select method. F18 (audit 6, 2026-09-09): 'auto' used to select a
    # 'bayesian' branch that has no estimator behind it, so a small-sample
    # 'auto' run warned "Bayesian method requested" for a request nobody made.
    # Measured before the change: method='auto' with two groups of 20 ->
    # warning "Bayesian method requested but using bootstrap ...",
    # result.method 'stratified_bootstrap_fold_debiased', n_bootstrap doubled.
    # Only the bootstrap exists; 'auto' now names it directly and doubles the
    # resamples for small groups, and an explicit 'bayesian' request keeps its
    # warning and takes the same doubled-resample path. `method` stays what
    # the caller ASKED for; `resolved` is what actually RUNS (never
    # 'bayesian'), and the result's `method` field names the interval that
    # was built.
    resolved: Literal["bootstrap", "bootstrap_enhanced"]
    if method == "auto":
        if min_size < SMALL_SAMPLE_THRESHOLD:
            warnings.warn(
                f"Small sample (min group: {min_size} < {SMALL_SAMPLE_THRESHOLD}): running "
                f"the stratified bootstrap with {2 * n_bootstrap} resamples. This metric has "
                f"no closed-form or Bayesian interval here (those exist for rate metrics). "
                f"Results should be interpreted with caution.",
                UserWarning,
            )
            resolved = "bootstrap_enhanced"
        else:
            resolved = "bootstrap"
    else:
        resolved = "bootstrap"

    # Point estimate
    point_estimate = metric_func(y_true, y_pred, sensitive_attr, **metric_kwargs)
    if _point_is_nan(point_estimate):
        # This loop is its own copy of the resampler and dropped NaN replicates
        # the same way, so it needs the primitives' refusal too: a caller's
        # metric NaN on the full data got a finite, significant interval.
        return _nan_point_result(
            "compute_metric_with_ci",
            "stratified_bootstrap",
            confidence_level,
            len(y_true),
            null_value=null_value,
            metadata={
                "group_sizes": group_sizes,
                **({"closed_form_unavailable": closed_form_note} if closed_form_note else {}),
            },
            point_estimate=point_estimate,
        )

    if resolved == "bootstrap":
        # Stratified bootstrap
        def stat_func(data_idx):
            return metric_func(
                y_true[data_idx], y_pred[data_idx], sensitive_attr[data_idx], **metric_kwargs
            )

        rng = np.random.default_rng(random_state)
        n = len(y_true)

        # Get group indices for stratified sampling
        unique_groups = np.unique(sensitive_attr)
        group_indices = {g: np.where(sensitive_attr == g)[0] for g in unique_groups}

        bootstrap_stats = np.empty(n_bootstrap)
        for i in range(n_bootstrap):
            resample_idx_list: list[Any] = []
            for g, indices in group_indices.items():
                sampled = rng.choice(indices, size=len(indices), replace=True)
                resample_idx_list.extend(sampled)
            resample_idx = np.array(resample_idx_list)

            try:
                bootstrap_stats[i] = metric_func(
                    y_true[resample_idx],
                    y_pred[resample_idx],
                    sensitive_attr[resample_idx],
                    **metric_kwargs,
                )
            except Exception:
                bootstrap_stats[i] = np.nan

        # This loop is its own copy of the resampler, so it takes the family's one
        # rule from the same place (see _bootstrap_replicates_refusal). A resample on
        # which the metric raised is recorded as NaN above and counted as undefined.
        refused = _bootstrap_replicates_refusal(
            "compute_metric_with_ci",
            point_estimate,
            bootstrap_stats,
            "stratified_bootstrap",
            confidence_level,
            n,
            null_value=null_value,
            metadata={
                "group_sizes": group_sizes,
                **({"closed_form_unavailable": closed_form_note} if closed_form_note else {}),
            },
        )
        if refused is not None:
            return refused

        if float(np.ptp(bootstrap_stats)) == 0.0:
            # The same zero-width point the primitives above now refuse; this
            # loop is its own copy of the resampler, so it needs its own guard.
            return _degenerate_bootstrap_result(
                "compute_metric_with_ci",
                point_estimate,
                "stratified_bootstrap",
                confidence_level,
                n,
                len(bootstrap_stats),
                null_value=null_value,
                metadata={
                    "group_sizes": group_sizes,
                    **({"closed_form_unavailable": closed_form_note} if closed_form_note else {}),
                },
            )

        alpha = 1 - confidence_level
        q_lo = float(np.percentile(bootstrap_stats, 100 * alpha / 2))
        q_hi = float(np.percentile(bootstrap_stats, 100 * (1 - alpha / 2)))
        se = float(np.std(bootstrap_stats))
        method_name = "stratified_bootstrap_percentile"
        interval_meta: Dict = {"interval_construction": "percentile"}

        # THE GUARD SITS ABOVE THE DISPATCH, NOT INSIDE ONE BRANCH.
        # The fold-at-zero pathology is defined by the metric's NULL being at
        # zero, which only the CALLER knows; it is not discoverable from the
        # resample support. Until 2026-09-11 `folded` was entered by any
        # nonnegative statistic and applicability was then guessed from the
        # permutation support (`zero_anchored`, below), ignoring the
        # `null_value=1.0` that disparate_impact_ratio_with_ci explicitly
        # passes in. Measured on EXACT parity, 100 rows per group with 6
        # selected in each: point estimate 1.000 and CI [0.000, 1.778] via
        # 'stratified_bootstrap_fold_debiased'. The lower bound was the
        # literal constant 0.0 (the permutation gate cannot reject under
        # parity, so the else branch assigned it) and nothing had been
        # estimated there, while the upper bound sat outside the ratio's [0, 1]
        # support. The four-fifths seal reads that lower bound, so a perfectly
        # fair model was failed by its own gate, with no warning. Fixing only
        # the `zero_anchored` line would move the same fabrication to its
        # sibling branches, which also clip a lower bound at 0. Anchoring is
        # now decided by the declared null, exactly as this function's
        # docstring already promised ("Nonnegative statistics whose null value
        # is elsewhere ... keep the percentile interval"). null_value defaults
        # to 0.0, so every difference and spread metric is unaffected.
        folded = bool(
            float(null_value) == 0.0 and point_estimate >= 0.0 and np.all(bootstrap_stats >= 0.0)
        )
        if folded:
            # FOLD-DEBIASED interval for nonnegative spread statistics
            # (max-min disparities). A raw percentile CI of such a statistic
            # NEVER contains 0 at the parity null (its resample distribution
            # sits strictly above 0), so coverage there was 0% and
            # is_significant fired for every perfectly fair model
            # (audit 2026-08-22). Construction, Monte Carlo validated:
            #   lower: 0 unless a permutation test of the sensitive attribute
            #          rejects the exchangeability null at level alpha/2
            #          (exact test inversion at the boundary; Efron &
            #          Tibshirani 1993 ch. 15), then the basic
            #          (reverse-percentile) lower bound clipped at 0.
            #   upper: the WIDER of the percentile and basic upper bounds.
            #          The plain basic upper under-covers when the point
            #          estimate lands near the fold (miss rates 10-16% with
            #          a true spread at the band edge), which is false-PASS
            #          direction for a seal gating on the upper bound.
            basic_lo = 2.0 * point_estimate - q_hi
            basic_up = 2.0 * point_estimate - q_lo
            upper = max(q_hi, basic_up)

            # Permutation test: shuffle the attribute, keep (y_true, y_pred).
            # Exact for the sharp fairness null "the metric's distribution is
            # invariant under exchange of group labels".
            n_perm, perm_capped = _permutation_count(alpha)
            perm_stats = np.empty(n_perm)
            for i in range(n_perm):
                try:
                    perm_stats[i] = metric_func(
                        y_true,
                        y_pred,
                        rng.permutation(sensitive_attr),
                        **metric_kwargs,
                    )
                except Exception:
                    perm_stats[i] = np.nan
            perm_stats = perm_stats[~np.isnan(perm_stats)]
            if len(perm_stats) >= 50:
                # The fold-at-zero pathology only afflicts statistics whose
                # EXCHANGEABILITY-NULL distribution is anchored at 0 (spreads,
                # absolute differences). A nonnegative statistic whose null
                # value is elsewhere, e.g. a min/max RATIO whose parity value
                # is 1, or a level statistic like worst-group accuracy, must
                # NOT have its lower bound clamped to 0: for those the lower
                # bound is the decision surface (four-fifths rule) and the old
                # percentile interval is the correct construction. Test
                # anchoring on the null distribution's own scale: 0 lies
                # within one support-width of the permutation distribution.
                min_perm = float(np.min(perm_stats))
                max_perm = float(np.max(perm_stats))
                zero_anchored = min_perm <= (max_perm - min_perm)
                if zero_anchored:
                    p_perm = float(
                        (1 + np.sum(perm_stats >= point_estimate)) / (len(perm_stats) + 1)
                    )
                    lower = max(0.0, basic_lo) if p_perm < alpha / 2 else 0.0
                    upper = max(upper, lower)
                    method_name = "stratified_bootstrap_fold_debiased"
                    # THE ATTAINED RESOLUTION, ALWAYS, NOT ONLY WHEN THE CAP BOUND.
                    # The gate rejects at alpha/2 and the smallest p this run can
                    # produce is 1/(n+1) over the permutations that were actually
                    # MEASURABLE. `perm_capped` describes only the DESIGN hitting
                    # MAX_PERMUTATIONS; NaN attrition shortens the attained
                    # resolution just as effectively and used to be recorded
                    # nowhere. Measured 2026-09-10 at confidence_level=0.999
                    # (alpha 0.001, design 4000 permutations, cap NOT bound) with
                    # a metric undefined for most label shuffles: 200 usable
                    # permutations, floor 0.004975 against a bar of 0.0005, so the
                    # gate could not reject for ANY data, and the metadata carried
                    # neither `permutation_resolution_limited` nor
                    # `min_resolvable_p_value`.
                    attained_floor = min_attainable_p_permutation(len(perm_stats))
                    # n_family=1 with alpha/2 is the gate's own bar, spelled the
                    # way the shared helper takes it.
                    gate_detectable, gate_note = detectability(
                        attained_floor, n_family=1, alpha=alpha / 2.0
                    )
                    interval_meta = {
                        "interval_construction": "fold_debiased_perm_gated",
                        "nonnegative_statistic": True,
                        "permutation_p_value": p_perm,
                        "n_permutation": int(len(perm_stats)),
                        "n_permutation_requested": int(n_perm),
                        "min_resolvable_p_value": attained_floor,
                    }
                    if perm_capped or gate_detectable is not True:
                        # Either the permutation budget hit MAX_PERMUTATIONS or
                        # attrition ate the resolution, so this run has less
                        # resolution than the design asked for: the smallest
                        # p-value it can produce is 1/(n+1), and once that reaches
                        # alpha/2 the gate can no longer reject and the lower bound
                        # below is the fold, not a test result. Say so rather than
                        # letting the method name imply an exact test that ran at
                        # full resolution.
                        interval_meta["permutation_resolution_limited"] = True
                        if gate_note:
                            interval_meta["permutation_design_note"] = gate_note
                else:
                    # Nonnegative but not zero-anchored: keep percentile
                    # (previous behavior; the interval_meta default stands).
                    lower, upper = q_lo, q_hi
            else:
                # Too few valid permutations to run the exact gate or examine
                # the null distribution: fall back to the clipped basic lower
                # (first-order debiased for any statistic, never the raw
                # percentile lower, which cannot reach the boundary).
                lower = max(0.0, basic_lo)
                upper = max(upper, lower)
                method_name = "stratified_bootstrap_fold_debiased"
                interval_meta = {
                    "interval_construction": "fold_debiased_basic",
                    "nonnegative_statistic": True,
                    "warning": "permutation test unavailable (too many NaN permutations)",
                }
        else:
            # Signed statistic, or a nonnegative one whose null is not 0 (a
            # min/max RATIO with parity at 1, a level statistic): the fold
            # pathology does not apply; keep the plain percentile interval
            # (previous behavior).
            lower, upper = q_lo, q_hi

        return StatisticalResult(
            point_estimate=point_estimate,
            lower_bound=lower,
            upper_bound=upper,
            interval_type=IntervalType.CONFIDENCE,
            confidence_level=confidence_level,
            method=method_name,
            sample_size=n,
            n_bootstrap=len(bootstrap_stats),
            standard_error=se,
            null_value=null_value,
            metadata={
                "group_sizes": group_sizes,
                "interval_method": method_name,
                **interval_meta,
                **({"closed_form_unavailable": closed_form_note} if closed_form_note else {}),
            },
        )

    else:  # 'bootstrap_enhanced': small groups on a metric with no closed form
        # The warning for reaching this branch was raised at method selection
        # above, where the reason is known. Use more bootstrap samples for small
        # data.
        enhanced_n_bootstrap = n_bootstrap * 2
        return compute_metric_with_ci(
            metric_func,
            y_true,
            y_pred,
            sensitive_attr,
            n_bootstrap=enhanced_n_bootstrap,
            confidence_level=confidence_level,
            method="bootstrap",
            random_state=random_state,
            # Carried through the small-sample recursion: dropping it here
            # would silently reset a ratio's null to 0 for exactly the small
            # groups the routing exists to protect.
            null_value=null_value,
            **metric_kwargs,
        )


# Proportion-Specific Statistics (for intersectional fairness analysis)

# Note: _erf() and _norm_cdf() already defined earlier in this module (lines ~992-1010).
# No duplicates needed.


#: The floor of a reported p-value: the smallest positive normal double. A
#: tail smaller than this underflows; the floor keeps such a p positive (so a
#: log or a ratio of it stays defined) without inventing a digit.
_SMALLEST_REPORTABLE_P = 2.2250738585072014e-308


def proportion_z_test(p1: float, n1: int, p2: float, n2: int) -> float:
    """
    Two-proportion z-test. Returns two-sided p-value.

    Tests H0: p1 = p2 using a pooled proportion estimate.
    No scipy dependency: the two-sided tail is ``math.erfc(z / sqrt(2))``,
    exact to double precision down to p of about 2e-308.

    Args:
        p1: Proportion in group 1
        n1: Sample size of group 1
        p2: Proportion in group 2
        n2: Sample size of group 2

    Returns:
        Two-sided p-value, or NaN when no test could be run.

    Reference:
        Agresti & Caffo (2000). Simple and effective confidence intervals
        for proportions and differences of proportions.

    BGL-G001 (2026-09-17). A group too small to test returned ``1.0``, which is
    not a sentinel on this scale: 1.0 is the LARGEST p-value there is, it is a
    perfectly ordinary result, and every consumer reads it as "no evidence of a
    difference". Measured at the public entry, before this change:

        proportion_z_test(1.0, 1, 0.0, 50) -> 1.0

    i.e. a group selected at 100% against a group selected at 0% was reported as
    the most reassuring answer the test can give, because one arm had a single
    row. NaN says the test did not run, and ``_testable`` in this same module
    then drops it from the multiple-comparison family instead of letting it
    dilute the findings that did run.

    The two remaining ``1.0`` returns are kept and are NOT this: ``p_pool`` at 0
    or 1 means both proportions are identical at the boundary (every row
    negative, or every row positive, in both groups), which is a genuine
    observation of no difference, and the ``se`` floor is the same statement one
    step later.
    """
    if not np.isfinite(p1) or not np.isfinite(p2):
        warnings.warn(
            f"proportion_z_test: a proportion was not measured (p1={p1}, p2={p2}), so "
            f"no test was run. Returning nan, not a p-value.",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")
    if n1 < 2 or n2 < 2:
        warnings.warn(
            f"proportion_z_test: group sizes n1={n1}, n2={n2} are too small to run a "
            f"two-proportion z-test, so no test was run. Returning nan, NOT 1.0, "
            f"which reads as a measured absence of difference.",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    # BGL-G001 follow-up (2026-09-25). The VALUE stays 1.0 in both branches and
    # the docstring above is right that it is a genuine observation: with a pooled
    # proportion of 0 (or 1) both arms are identical to the last observation, so
    # the difference is exactly zero and refusing it would throw away a real
    # measurement. What was wrong is that it was SILENT. The variance is zero
    # here, so the p-value carries no information about POWER, and a reader could
    # not tell "tested and found parity" from "there was nothing in either arm to
    # detect a difference with". An independent audit overturned the PROVEN grade
    # for exactly that reason. Both branches now disclose it and still return 1.0.
    if p_pool <= 0 or p_pool >= 1:
        warnings.warn(
            f"proportion_z_test: every observation in both arms is "
            f"{'a non-event' if p_pool <= 0 else 'an event'} (pooled proportion "
            f"{p_pool:.3f}), so the two rates are identical and the variance is "
            "zero. The returned p of 1.0 is a genuine observation of no "
            "difference, NOT evidence that a difference would have been detected: "
            "this comparison had no power at all.",
            UserWarning,
            stacklevel=2,
        )
        return 1.0
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se < 1e-10:
        warnings.warn(
            f"proportion_z_test: the pooled standard error is {se:.3e}, "
            "indistinguishable from zero, so no z statistic is defined. The "
            "returned p of 1.0 records that the observed rates do not differ, "
            "and carries no information about whether a difference could have "
            "been detected.",
            UserWarning,
            stacklevel=2,
        )
        return 1.0
    z = abs(p1 - p2) / se
    # The exact two-sided normal tail, 2 * (1 - Phi(z)) = erfc(z / sqrt(2)),
    # read off the complementary error function directly. It used to be
    # 2 * (1 - _norm_cdf(z)) on an erf approximation (absolute error about
    # 1.5e-7): subtracting it from 1 left the third significant digit wrong at
    # p of 1e-5, and every z above about 8 came out as exactly 0 and was then
    # floored to 1e-300, so p-values a hundred orders of magnitude apart were
    # reported as one number. erfc keeps full relative precision down to the
    # smallest normal double (z of about 37.5); only below that is the floor
    # used, and it then stands for "smaller than the double type can hold".
    p_value = math.erfc(z / math.sqrt(2.0))
    return float(max(p_value, _SMALLEST_REPORTABLE_P))


def fisher_exact_test(a: int, b: int, c: int, d: int) -> float:
    """
    Fisher's exact test for a 2x2 contingency table. Returns two-sided p-value.

    Uses scipy.stats.fisher_exact (scipy is a core dependency), so the test
    stays EXACT at every table size. If scipy is somehow unavailable, falls
    back to a direct hypergeometric computation for n <= 200 and a chi-squared
    approximation above that, with a UserWarning disclosing the approximation.

    Table layout:
        [[a, b],
         [c, d]]

    Args:
        a, b, c, d: Cell counts of the 2x2 table

    Returns:
        Two-sided p-value

    Reference:
        Fisher (1922). On the interpretation of chi-square from
        contingency tables, and the calculation of P.

    BGL-G001 (raised 2026-09-17, RESOLVED 2026-09-25). A table with any empty
    MARGIN returns could-not-check (``nan``) and warns, instead of the ``1.0``
    it used to return.

    The defect, as recorded: an empty table (every cell zero, so no observation
    of anything) answered ``1.0``, the largest p-value there is, and a consumer
    reads that as "no association found" rather than "nothing was counted".
    The change was built once, reverted, and left recorded with the argument
    against it, which was that scipy answers ``1.0`` here too
    (``fisher_exact([[0,0],[0,0]])`` gives ``statistic=nan, pvalue=1.0``), so
    refusing only the all-zero table would draw an arbitrary line.

    The revert was right about the arbitrary line and wrong about which way to
    settle it. It is settled here for ALL FOUR degenerate-margin shapes at once,
    which is what the record asked for:

    * empty table          ``(0, 0, 0, 0)``
    * empty row            ``(5, 5, 0, 0)`` / ``(0, 0, 5, 5)``
    * empty column         ``(5, 0, 5, 0)`` / ``(0, 5, 0, 5)``

    In every one of them one margin is zero, the odds ratio is not estimable,
    and the conditional distribution has exactly one possible table. 1.0 is the
    conventional answer to a question nobody could ask. This library reports its
    own could-not-check instead, for two reasons:

    * ``proportion_z_test``, in this same module, already made this choice: it
      returns ``nan`` and warns rather than the ``1.0`` it used to return for
      100% against 0% at n=1. Two functions answering the same "nothing was
      measurable" with different conventions is worse than either convention.
    * scipy reports ``statistic=nan`` alongside its ``pvalue=1.0``. The nan is
      the part that says "not estimable", and this function returns only the
      p-value, so passing 1.0 on drops the disclosure and keeps the number.

    The only caller in the library, ``intersectional._proportion_test``, already
    handles a non-finite p: ``generate_structured_findings`` excludes it from the
    Benjamini-Hochberg correction and leaves ``statistically_significant`` as
    ``None``, which is could-not-check rather than cleared. Verified by execution,
    not by reading: see tests/test_surface_grade_g001.py.

    What is NOT changed: every table with real margins still goes to scipy and
    still matches it exactly, pinned by a control test at four sample sizes.
    """
    n = a + b + c + d

    # A zero MARGIN, not merely a zero cell. With an empty row or an empty
    # column the odds ratio is not estimable at all: conditional on those
    # margins the observed table is the only one possible, so any p-value is an
    # answer to a question the data cannot pose. See BGL-G001 above.
    empty = [
        label
        for label, total in (
            ("first row", a + b),
            ("second row", c + d),
            ("first column", a + c),
            ("second column", b + d),
        )
        if total == 0
    ]
    if empty:
        warnings.warn(
            "fisher_exact_test: no association is estimable because the "
            f"{' and the '.join(empty)} of the table is empty "
            f"(table [[{a}, {b}], [{c}, {d}]]); returning nan, which means "
            "could not check and not 'no association found'",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")

    # Exact test at any n. The old n>200 path silently switched to an
    # UNCORRECTED chi-square and returned p=1.0 whenever any expected cell
    # was < 1, hiding exactly the sparse-cell disparities an audit cares
    # about (e.g. [[1,0],[100,149]] -> p=1.0 while the exact p is ~0.40).
    try:
        from scipy.stats import fisher_exact as _scipy_fisher

        _, p_value = _scipy_fisher([[a, b], [c, d]], alternative="two-sided")
        return float(min(max(p_value, 1e-300), 1.0))
    except ImportError:
        pass

    warnings.warn(
        "scipy is not available; fisher_exact_test is using an approximate "
        "fallback (exact hypergeometric for n <= 200, uncorrected chi-square "
        "above). p-values for sparse tables may be unreliable.",
        UserWarning,
    )

    # For small tables, compute exact probability
    if n <= 200:
        from math import lgamma

        def _log_hypergeom(a, b, c, d):
            n = a + b + c + d
            return (
                lgamma(a + b + 1)
                + lgamma(c + d + 1)
                + lgamma(a + c + 1)
                + lgamma(b + d + 1)
                - lgamma(a + 1)
                - lgamma(b + 1)
                - lgamma(c + 1)
                - lgamma(d + 1)
                - lgamma(n + 1)
            )

        observed_log_p = _log_hypergeom(a, b, c, d)
        p_value = 0.0
        row1 = a + b
        row2 = c + d
        col1 = a + c
        for x in range(min(row1, col1) + 1):
            y = row1 - x
            z = col1 - x
            w = row2 - z
            if y < 0 or z < 0 or w < 0:
                continue
            log_p = _log_hypergeom(x, y, z, w)
            if log_p <= observed_log_p + 1e-10:
                p_value += np.exp(log_p)
        return float(min(p_value, 1.0))
    else:
        # Chi-squared approximation for larger tables
        expected = np.array(
            [
                [(a + b) * (a + c) / n, (a + b) * (b + d) / n],
                [(c + d) * (a + c) / n, (c + d) * (b + d) / n],
            ]
        )
        observed = np.array([[a, b], [c, d]])
        if np.any(expected < 1):
            # CB-04 (2026-11-30). This returned 1.0, the n > 200 defect the
            # docstring above records as fixed, still alive in this fallback:
            # [[1, 0], [100, 149]] (exact p about 0.40) read as the largest
            # p-value there is. The approximation cannot be used here and nothing
            # else is computed, so the test did not run.
            warnings.warn(
                "fisher_exact_test: an expected cell is below 1, so the chi-square "
                f"approximation cannot be used for the table [[{a}, {b}], [{c}, {d}]]; "
                "returning nan, which means could not check, not 'no association found'",
                UserWarning,
                stacklevel=2,
            )
            return float("nan")
        chi2 = np.sum((observed - expected) ** 2 / expected)
        # Chi-squared with 1 df: p = 1 - CDF = erfc(sqrt(chi2/2))
        p_value = 1 - _erf(np.sqrt(chi2 / 2))
        return float(max(p_value, 1e-300))


def cohens_h(p1: float, p2: float) -> float:
    """
    Cohen's h effect size for the difference between two proportions.

    This is the appropriate effect size measure for binary outcomes,
    unlike Cohen's d which is for continuous data.

    Interpretation:
        |h| < 0.2: negligible
        0.2 <= |h| < 0.5: small
        0.5 <= |h| < 0.8: medium
        |h| >= 0.8: large

    Args:
        p1: Proportion in group 1
        p2: Proportion in group 2

    Returns:
        Cohen's h (signed: positive means p1 > p2 after arcsine transform), or
        NaN when either proportion was not measured.

    Reference:
        Cohen (1988). Statistical Power Analysis for the Behavioral Sciences.

    BGL-S2b (2026-09-17). The clamp was ``max(0.0, min(1.0, p))`` with the
    BUILTIN max and min, and every comparison against NaN is False, so
    ``min(1.0, nan)`` keeps its first argument 1.0 and ``max(0.0, 1.0)`` keeps
    it. An UNMEASURED proportion was therefore clamped to a perfect rate of
    1.0 and the function answered:

        cohens_h(nan, 0.5) ->  1.5707963  ("large", the top band)
        cohens_h(0.5, nan) -> -1.5707963  ("large", the other direction)

    pi/2 is the LARGEST value this statistic can take between 0 and 0.5, so a
    proportion nobody measured produced the biggest effect size in the family
    and a direction with it. It also made the NaN guard downstream in
    ``classification.compute_effect_sizes`` unreachable: nothing that entered
    here could leave as NaN. NaN in, NaN out; a genuine out-of-range input
    (a caller bug, not a could-not-check) is still clamped as before.
    """
    if not np.isfinite(p1) or not np.isfinite(p2):
        warnings.warn(
            f"cohens_h: proportion(s) not measured (p1={p1}, p2={p2}), so no effect "
            f"size was computed. Returning nan, NOT the pi/2 that the old clamp "
            f"produced by turning a non-finite proportion into a rate of 1.0.",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")
    p1 = max(0.0, min(1.0, p1))
    p2 = max(0.0, min(1.0, p2))
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


def cohens_h_interpretation(h: float) -> str:
    """Interpret Cohen's h effect size magnitude.

    Returns "not interpretable" when ``h`` is not a finite number, which is
    could-not-check and is never one of the four magnitude bands.

    BGL-G001 (2026-09-17). ``abs(nan) < 0.2`` is False, and so is every later
    threshold, so an UNMEASURED effect size fell through the whole ladder and
    came out as ``"large"``, the top band and the most alarming word this
    function can produce, about nothing at all. ``inf`` did the same.

    That mattered from the day ``cohens_h`` was corrected: BGL-S2b (2026-09-17,
    the same wave, forty lines up in this file) stopped ``cohens_h`` turning a
    non-finite proportion into a rate of 1.0 and made it return NaN. Its direct
    consumer then graded that NaN:

        cohens_h_interpretation(cohens_h(nan, 0.5)) -> 'large'

    so the fabrication moved one function downstream instead of ending, and the
    surfaces that read it (``analyzer._effect_size_for``,
    ``intersectional.generate_structured_findings['effect_size_interpretation']``,
    ``feature_engineering.significance``) printed a magnitude word for a
    proportion nobody measured. The identical ladder in
    :func:`interpret_effect_size` in this same module was given this guard on
    2026-09-08; this is that guard at the sibling site that was missed.
    """
    if not np.isfinite(h):
        warnings.warn(
            f"cohens_h_interpretation: the effect size is {h}, which is not a finite "
            f"number, so it cannot be graded. Returning 'not interpretable' rather "
            f"than a magnitude band.",
            UserWarning,
            stacklevel=2,
        )
        return "not interpretable"

    ah = abs(h)
    if ah < 0.2:
        return "negligible"
    elif ah < 0.5:
        return "small"
    elif ah < 0.8:
        return "medium"
    else:
        return "large"


def minimum_detectable_effect(
    n1: int,
    n2: int,
    alpha: float = 0.05,
    power: float = 0.80,
    baseline_rate: float = 0.5,
) -> float:
    """
    Compute the minimum detectable effect (MDE) for a two-proportion z-test.

    Given the sample sizes and desired power, returns the smallest absolute
    difference in proportions that the test can reliably detect.

    Args:
        n1: Sample size of group 1
        n2: Sample size of group 2
        alpha: Significance level (default 0.05)
        power: Desired statistical power (default 0.80)
        baseline_rate: Assumed baseline proportion (default 0.5)

    Returns:
        Minimum detectable difference in proportions (absolute)

    Reference:
        Cohen (1988). Statistical Power Analysis for the Behavioral Sciences.
        Normal approximation for the two-proportion z-test at the assumed
        baseline rate (not the arcsine transformation).
    """
    # EVERY INPUT IS GATED ABOVE THE ARITHMETIC, NOT BY A BARE COMPARISON.
    # B4 tier-1 audit, 2026-09-30. The only input gate this function had was the
    # bare `n1 < 2 or n2 < 2` below, and a bare comparison lets an UNMEASURABLE arm
    # straight through: inf answers `< 2` with False. Worse, because 1/inf is 0 an
    # infinite arm makes the standard error SMALLER, so the `not np.isfinite(mde)`
    # branch further down can never rescue it and the design is published as BETTER
    # POWERED than a real one. Measured before this change, warnings recorded:
    #   minimum_detectable_effect(inf, 100) -> 0.14007926090564843, warnings []
    #   minimum_detectable_effect(100, inf) -> 0.14007926090564843, warnings []
    # against the real design minimum_detectable_effect(100, 1000) -> 0.14691636828.
    # Three more, all silent:
    #   minimum_detectable_effect(2.5, 100) -> 0.8969449106666371, a sample size of
    #     two and a half rows accepted and published
    #   minimum_detectable_effect(100, 1000, alpha=1.0) -> 0.04413498982895752: a
    #     significance level of 1.0 sets z_alpha to 0, so the published floor
    #     understates the real 0.1469 threefold, and nothing range-checked alpha,
    #     power or baseline_rate anywhere in the unit
    #   baseline_rate=1.5 was refused only BY ACCIDENT, via np.sqrt of a negative
    #     producing nan, and it leaked numpy's own "invalid value encountered in
    #     sqrt" RuntimeWarning to the caller before this function said anything
    #
    # `is_measured` is the repo-wide predicate for "a real, finite number", and it
    # is used here rather than a fresh isinstance test because
    # `isinstance(v, (int, float))` rejects np.int64 and np.float32 and would
    # discard real evidence while reading as caution (see vfairness._triage).
    for _name, _arm in (("n1", n1), ("n2", n2)):
        if not is_measured(_arm) or float(_arm) != int(_arm):
            warnings.warn(
                f"minimum_detectable_effect: {_name}={_arm!r} is not a whole, finite "
                f"count of rows, so the design could not be assessed and no minimum "
                f"detectable effect was computed. Returning nan, which means COULD NOT "
                f"CHECK. A non-finite arm is the dangerous one: 1/inf is 0, so it makes "
                f"the floor SMALLER and the design would read as better powered than a "
                f"real one.",
                UserWarning,
                stacklevel=2,
            )
            return float("nan")

    # alpha, power and baseline_rate are probabilities and each must lie strictly
    # inside (0, 1). This is checked ABOVE the arithmetic, not left to whatever the
    # arithmetic happens to produce: alpha=1.0 produced a smaller, entirely
    # plausible-looking floor, and baseline_rate=1.5 reached np.sqrt of a negative.
    for _name, _value in (("alpha", alpha), ("power", power), ("baseline_rate", baseline_rate)):
        if not is_measured(_value) or not 0.0 < float(_value) < 1.0:
            warnings.warn(
                f"minimum_detectable_effect: {_name}={_value!r} is not a probability "
                f"strictly between 0 and 1, so the design (n1={n1}, n2={n2}) describes "
                f"no test that could be run and no minimum detectable effect was "
                f"computed. Returning nan, which means COULD NOT CHECK, NOT a floor.",
                UserWarning,
                stacklevel=2,
            )
            return float("nan")

    if n1 < 2 or n2 < 2:
        # "Cannot detect anything" was the comment here, and the value returned
        # was 1.0, which says the opposite: a minimum detectable effect of 1.0 is
        # "a 100-point gap is detectable". It is also FINITE, so the could-not-
        # check path in `power_warning` (which tests np.isfinite) never fired, and
        # n=0, n=1 and a negative n all arrived in the "very low power" band as
        # though a real floor had been computed. Measured 2026-09-25:
        # minimum_detectable_effect(0, 100) -> 1.0.
        warnings.warn(
            f"minimum_detectable_effect: an arm of n1={n1}, n2={n2} cannot support "
            "a two-sample comparison at all, so no minimum detectable effect "
            "exists. Returning nan, which means could not check; it is NOT a "
            "floor of 100%.",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")

    # z-values for the REQUESTED alpha (two-sided) and power. The old
    # hardcoded ladder silently mapped any nonstandard alpha to 1.645 and
    # any nonstandard power to 0.524, so e.g. alpha=0.20 or power=0.95
    # produced an MDE for a different test than the one requested.
    try:
        from scipy.stats import norm as _scipy_norm

        z_alpha = float(_scipy_norm.ppf(1.0 - alpha / 2.0))
        z_power = float(_scipy_norm.ppf(power))
    except ImportError:
        # Module-local rational approximation (accurate to ~4e-4)
        z_alpha = float(_norm_ppf(1.0 - alpha / 2.0))
        z_power = float(_norm_ppf(power))

    # MDE using normal approximation
    se = np.sqrt(baseline_rate * (1 - baseline_rate) * (1 / n1 + 1 / n2))
    mde = (z_alpha + z_power) * se

    # BGL-G001 (2026-09-17). A minimum DETECTABLE effect cannot be negative or
    # zero, and this arithmetic produced both. Measured at the public entry,
    # before this change:
    #
    #   minimum_detectable_effect(100, 1000, 0.5, 0.1) -> -0.0318
    #   minimum_detectable_effect(100, 1000, 0.0, 0.8) ->  1.0   (inf, clamped)
    #
    # -0.0318 is the dangerous one, and the danger is downstream: power_warning
    # below asks `mde > 0.20` and then `mde > 0.10`, both False for a negative
    # number, so it returned None, which on that function means ADEQUATE POWER.
    # A design so underpowered that its MDE arithmetic went negative was
    # reported as fine. NaN is could-not-check and power_warning now says so
    # instead of clearing it.
    if not np.isfinite(mde) or mde <= 0.0:
        warnings.warn(
            f"minimum_detectable_effect: the design (n1={n1}, n2={n2}, alpha={alpha}, "
            f"power={power}, baseline_rate={baseline_rate}) gives a minimum "
            f"detectable effect of {mde}, which is not a positive size, so no MDE "
            f"was computed. Returning nan (could not check), NOT a number that would "
            f"be compared against a power threshold.",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")

    # BGL-5 (2026-09-27). ``return float(min(mde, 1.0))`` clamped the arithmetic
    # floor to the EDGE of the attainable range and reported that edge as a
    # measurement. A difference of two proportions cannot exceed 1.0, so a floor
    # above 1.0 means the design can detect NOTHING: that is could-not-check, and
    # 1.0 is the one value that reads as "a 100-point gap is detectable", the
    # exact lie the n < 2 branch above was already fixed for. Measured before,
    # with the raw arithmetic floor beside the returned value:
    #
    #   minimum_detectable_effect(2, 2)   -> 1.0  (raw 1.4008)  warnings []
    #   minimum_detectable_effect(2, 3)   -> 1.0  (raw 1.2787)  warnings []
    #   minimum_detectable_effect(3, 3)   -> 1.0  (raw 1.1437)  warnings []
    #   minimum_detectable_effect(2, 5)   -> 1.0  (raw 1.1720)  warnings []
    #   minimum_detectable_effect(2, 100) -> 1.0  (raw 1.0004)  warnings []
    #
    # Measured after: each of those returns nan and warns. Arms of two or three
    # rows are ordinary fairness-audit data, not caller error, and the finite 1.0
    # is what let power_warning's np.isfinite check clear them into the "very low
    # power" band with the sentence "can only detect disparities larger than
    # 100%". Unchanged where a floor exists: minimum_detectable_effect(3, 100) ->
    # 0.8208, (30, 100) -> 0.2916, (100, 1000) -> 0.1469, none of them clamped.
    if mde > 1.0:
        warnings.warn(
            f"minimum_detectable_effect: the design (n1={n1}, n2={n2}, alpha={alpha}, "
            f"power={power}, baseline_rate={baseline_rate}) gives a minimum detectable "
            f"effect of {mde:.4f}, and a difference of two proportions cannot exceed "
            f"1.0, so no ATTAINABLE minimum detectable effect exists: this design can "
            f"detect nothing. Returning nan (could not check). It used to return a "
            f"clamped 1.0, which reads as 'a 100-point gap is detectable'.",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")

    return float(mde)


def power_warning(
    group_size: int,
    total_size: int,
    alpha: float = 0.05,
) -> Optional[str]:
    """
    Generate a human-readable power warning for a subgroup.

    Returns None if power is adequate, otherwise a warning string.

    Args:
        group_size: Size of the subgroup
        total_size: Total dataset size
        alpha: Significance level

    Returns:
        Warning string or None
    """
    # COHERENCE FIRST, and before the adequate-power shortcut below. Returning
    # None from this function means ADEQUATE POWER, and `group_size >= 200` was
    # the first thing it asked, so power_warning(250, 100) cleared a subgroup
    # larger than the dataset containing it. Below 200 the impossible pairs took
    # a band instead: power_warning(-5, 100) produced the sentence "Very low
    # statistical power (n=-5)". A power verdict from a pair that cannot describe
    # any dataset is a verdict nobody measured, in whichever direction it lands.
    # MEASURED FIRST, because the coherence test below is three BARE COMPARISONS and
    # a non-finite total answers all three the safe way. B4 tier-1 audit,
    # 2026-09-30: power_warning(100, float('inf')) printed "Limited statistical power
    # (n=100). This test can reliably detect disparities larger than 14%." with zero
    # warnings, because inf is not < 0, not <= 0 and not smaller than group_size.
    if not is_measured(group_size) or not is_measured(total_size):
        return (
            f"Statistical power COULD NOT BE ASSESSED: a subgroup of {group_size} "
            f"within a dataset of {total_size} is not a measured pair of row counts, "
            f"so no minimum detectable effect follows from it. This is not a "
            f"statement that power is adequate."
        )

    if group_size < 0 or total_size <= 0 or group_size > total_size:
        return (
            f"Statistical power COULD NOT BE ASSESSED: a subgroup of {group_size} "
            f"within a dataset of {total_size} is not a possible pair, so no "
            f"minimum detectable effect follows from it. This is not a statement "
            f"that power is adequate."
        )

    # THE SECOND ARM IS THE COMPLEMENT, AND THE ADEQUATE-POWER SHORTCUT SITS BELOW
    # ITS GATE.
    # B4 tier-1 audit, 2026-09-30. This function used to pass `total_size` as the
    # second arm of a two-proportion test. The second arm of "this subgroup against
    # the rest" is the COMPLEMENT, so the subgroup was counted on BOTH sides and the
    # published floor was computed over a population that does not exist. Worse, the
    # `group_size >= 200` shortcut sat ABOVE the whole computation, and returning
    # None from this function means ADEQUATE POWER, so every guard the earlier waves
    # added (the non-finite refusal, the `mde >= 1.0` refusal, the percent
    # formatting) sat below it and could not fire at all. Measured before this
    # change, power_warning's own warnings [] in every case:
    #   power_warning(200, 200) -> None, and the comparison arm has ZERO rows
    #   power_warning(250, 250) -> None, likewise
    #   power_warning(500, 500) -> None, likewise
    #   power_warning(199, 200) -> "... larger than 14%", real comparison arm of ONE
    #   power_warning(100, 101) -> "... larger than 20%", real comparison arm of ONE
    #   power_warning(199, 201) -> "... reliably detect disparities larger than 14%"
    #     while the honest minimum_detectable_effect(199, 2) over the real complement
    #     is 0.9954749461789353: a 14 percent claim against a true 99.5 percent floor
    # The coherence test above permits group_size == total_size on purpose (it tests
    # `>`, not `>=`), which is correct for "is this a possible pair" and is exactly
    # why the complement needs its own gate rather than a wider coherence test.
    comparison_size = total_size - group_size
    if comparison_size < 2:
        return (
            f"Statistical power COULD NOT BE ASSESSED (n={group_size}): this subgroup "
            f"is compared against the other {comparison_size} row(s) of the "
            f"{total_size}, which cannot support a two-proportion test, so no minimum "
            f"detectable effect exists. This is not a statement that power is "
            f"adequate, and a 'not significant' reading carries no information."
        )

    # NO ADEQUATE-POWER SHORTCUT ON THE SUBGROUP ALONE (P2-04 audit, 2026-11-29).
    # A `group_size >= 200: return None` line still sat here, above the MDE, after
    # the wave above moved only complements under 2 out of its way. Power belongs
    # to the design, both arms, so a large subgroup beside a small complement was
    # cleared as adequately powered. Measured with that line in place:
    #   power_warning(200, 202) -> None   while minimum_detectable_effect(200, 2) = 0.995
    #   power_warning(950, 1000) -> None  while the floor over the complement is 0.203
    #   power_warning(300, 400) -> None   while the floor is 0.162
    # and power_warning(199, 201) said "Very low", so the verdict jumped at 200.
    # The bands below now decide every pair; a well-powered design still clears
    # (power_warning(250, 100000) -> None, floor 0.089).
    with warnings.catch_warnings():
        # The producer warns when no floor exists; this function turns that into
        # the could-not-check SENTENCE below, which is the caller-visible half.
        warnings.simplefilter("ignore", UserWarning)
        mde = minimum_detectable_effect(group_size, comparison_size, alpha=alpha)

    # BGL-G001 (2026-09-17). Returning None from this function means ADEQUATE
    # POWER, and `nan > 0.20` is False, so an MDE that could not be computed
    # fell through both bands and cleared the subgroup. Could-not-check is its
    # own state and is said in words.
    if not np.isfinite(mde):
        return (
            f"Statistical power COULD NOT BE ASSESSED (n={group_size}): the smallest "
            f"disparity this test could detect was not computable, so a 'not "
            f"significant' reading here is not evidence that nothing is wrong."
        )

    # BGL-5 (2026-09-27). A SECOND GUARD ON THE SAME SENTENCE, independent of the
    # producer above. The band below prints "can only detect disparities larger
    # than {mde:.0%}", and a difference of two proportions cannot exceed 100%, so
    # any mde at or above 1.0 turns that sentence into a floor no disparity can
    # reach. Measured before, when minimum_detectable_effect clamped to 1.0:
    #   power_warning(2, 100) -> "Very low statistical power (n=2). This test can
    #   only detect disparities larger than 100%. ..."
    # while power_warning(0, 100) and power_warning(1, 100) both said "COULD NOT
    # BE ASSESSED" for the same impossibility. Measured after: n=0, n=1 and n=2
    # all say the design could detect nothing, and n=3 keeps its real floor
    # ("Very low statistical power (n=3) ... larger than 82%"). The clamp is gone
    # from the producer, so with today's arithmetic this branch is reached only by
    # an mde of exactly 1.0; it stays because this function, not its producer,
    # owns the sentence a reader sees. The percent formatting below rounds, so
    # anything from 0.995 up would print as "100%": that is why the test is
    # ``>= 1.0`` on the value and the band below spells out a floor above 0.995
    # to one decimal place instead of rounding it to an unattainable 100%.
    if mde >= 1.0:
        return (
            f"NO detectable disparity (n={group_size}): the smallest disparity this "
            f"test could detect is a {mde:.0%} gap, which is at or beyond the largest "
            f"difference two proportions can have, so nothing short of total "
            f"separation could be found here. This is not a statement that power is "
            f"adequate, and a 'not significant' reading carries no information."
        )

    # A floor of, say, 0.996 is a real measurement, but "{:.0%}" renders it as the
    # unattainable "100%", so the near-boundary case keeps a decimal place.
    mde_text = f"{mde:.0%}" if mde <= 0.995 else f"{mde:.1%}"

    if mde > 0.20:
        return (
            f"Very low statistical power (n={group_size}). "
            f"This test can only detect disparities larger than {mde_text}. "
            f"Smaller real disparities will likely go undetected. "
            f"Absence of a significant finding does not mean absence of bias."
        )
    elif mde > 0.10:
        return (
            f"Limited statistical power (n={group_size}). "
            f"This test can reliably detect disparities larger than {mde_text}. "
            f"Smaller effects may be missed."
        )
    return None


# ELFA: Empirical-Likelihood Fairness Auditing, simultaneous bounds, and
# anytime-valid sequential testing.
#
# Bootstrap CIs are per-metric and resampled. For an AUDIT we want (a) a
# distribution-free CI with a chi-squared limit (Empirical Likelihood;
# Owen 2001: for a proportion the EL ratio equals the binomial LR), (b) a
# SIMULTANEOUS statement over ALL subgroups (multiple-hypothesis; Cherian &
# Candes JMLR 2024 framing, Bonferroni-exact here), and (c) an anytime-valid
# stopping rule (Wald SPRT, the same method FairnessPowerAnalyzer uses,
# decoupled for two plain arrays). chi2_{1,1-a} = z**2 with the
# existing _norm_ppf.


def _whole_count(caller: str, name: str, value: Any) -> int:
    """A count as an int, refusing a fraction or a bool rather than truncating it.

    ``int(2.5)`` is 2, so a fractional count was read as a smaller whole one and
    the answer reported for data nobody had (G2 audit, 2026-12-01).
    """
    if not _is_whole(value):
        raise ConfigurationError(f"{caller}: {name} must be a whole number, got {value!r}")
    return int(value)


def _is_whole(value: Any) -> bool:
    """A whole number of any numeric type, never a bool, NaN or infinity."""
    return not isinstance(value, (bool, np.bool_)) and (
        isinstance(value, (int, np.integer))
        or (isinstance(value, (float, np.floating)) and float(value).is_integer())
    )


def _chi2_1_quantile(confidence_level: float) -> float:
    """1-df chi-squared quantile at ``confidence_level`` (= z**2)."""
    z = _norm_ppf(1.0 - (1.0 - confidence_level) / 2.0)
    return float(z * z)


def empirical_likelihood_ci(
    successes: int,
    n: int,
    confidence_level: float = 0.95,
) -> StatisticalResult:
    """Empirical-likelihood CI for a proportion (distribution-free, chi2
    limiting). For Bernoulli data the EL ratio equals the binomial LR:
    -2 logR(p) = 2[s ln(phat/p) + (n-s) ln((1-phat)/(1-p))]. The CI is the
    set of p with -2 logR(p) <= chi2_{1,1-alpha}; found by a fine grid scan
    (robust, no optimiser, no scipy).

    Raises:
        ConfigurationError: If confidence_level is not strictly inside (0, 1).
    """
    confidence_level = validate_confidence_level(confidence_level)
    n = _whole_count("empirical_likelihood_ci", "n", n)
    successes = _whole_count("empirical_likelihood_ci", "successes", successes)
    # BGL-G001 (2026-09-17). `s = max(0, min(successes, n))` SILENTLY CLAMPED an
    # impossible count pair into a plausible one and then reported it as a
    # measurement: empirical_likelihood_ci(60, 50) answered rate 1.0 with the
    # interval [0.9625, 1.0], indistinguishable from a genuine 50-of-50. Same
    # guard, same wave and same wording as bayesian_proportion_ci / risk_ratio /
    # odds_ratio / wilson_score_interval in this file: an impossible table is a
    # caller bug, not a could-not-check, so it fails loudly.
    if n < 0 or int(successes) < 0 or int(successes) > n:
        raise ConfigurationError(
            f"empirical_likelihood_ci: successes={successes}, n={n} is not a valid "
            f"count pair (need 0 <= successes <= n)"
        )
    s = int(successes)
    if n <= 0:
        # H-05. This returned point 0.0 with the interval [0.0, 0.0]: a
        # ZERO-WIDTH 95% confidence interval, which is maximum certainty derived
        # from no evidence at all, and the tightest interval any real sample
        # could ever produce. `bootstrap_ci` in this same module already gets
        # this right, returning nan/nan/nan with an explicit warning in its
        # metadata, and this now matches it.
        warnings.warn(
            "empirical_likelihood_ci: no observations (n=0), so no interval was "
            "computed. Returning NaN rather than a zero-width interval at 0.0, "
            "which would read as perfect certainty.",
            UserWarning,
            stacklevel=2,
        )
        return StatisticalResult(
            point_estimate=np.nan,
            lower_bound=np.nan,
            upper_bound=np.nan,
            interval_type=IntervalType.CONFIDENCE,
            confidence_level=confidence_level,
            method="empirical_likelihood",
            sample_size=0,
            metadata={"warning": "Insufficient data for empirical likelihood"},
        )
    phat = s / n
    crit = _chi2_1_quantile(confidence_level)

    def neg2logR(p: float) -> float:  # noqa: N802  # statistical notation
        p = min(1 - 1e-12, max(1e-12, p))
        t = 0.0
        if s > 0:
            t += s * np.log(phat / p) if phat > 0 else 0.0
        if n - s > 0:
            t += (n - s) * (np.log((1 - phat) / (1 - p)) if phat < 1 else 0.0)
        return 2.0 * t

    # THE ENDS OF THE SET, SOLVED, NOT SAMPLED (P4, 2026-11-29). A scan of a grid
    # running from 1e-6 to 1 - 1e-6 reported the first and last grid point inside
    # the set, so with no success at all the lower bound was 1e-6, never 0: a
    # group whose true rate IS 0 (never selected) was outside its own 95%
    # interval every time (coverage 0.000 over 2,000 samples of 50 rows, and the
    # same at a rate of 1). The likelihood ratio falls monotonically from each
    # end to phat, so each bound is one root, found by bisection; at s = 0 the
    # ratio is 0 at p = 0, which is then inside the set, and likewise 1 at s = n.
    def _root(inside_end: float, outside_end: float) -> float:
        for _ in range(100):
            mid = 0.5 * (inside_end + outside_end)
            if neg2logR(mid) <= crit:
                inside_end = mid
            else:
                outside_end = mid
            if abs(outside_end - inside_end) < 1e-12:
                break
        return float(inside_end)

    lo = 0.0 if s == 0 else _root(phat, 0.0)
    hi = 1.0 if s == n else _root(phat, 1.0)
    return StatisticalResult(
        point_estimate=phat,
        lower_bound=lo,
        upper_bound=hi,
        interval_type=IntervalType.CONFIDENCE,
        confidence_level=confidence_level,
        method="empirical_likelihood",
        sample_size=n,
    )


def simultaneous_disparity_bounds(
    group_counts: Dict[str, Tuple[int, int]],
    confidence_level: float = 0.95,
    family_correction: Literal["bonferroni"] = "bonferroni",
) -> Dict[str, Any]:
    """Simultaneous EL bounds over EVERY subgroup at once.

    ``group_counts``: {group: (successes, n)}. Each group gets an EL CI at
    the family-adjusted level (Bonferroni: 1 - alpha/m), so the joint
    statement "all group rates lie in their intervals simultaneously" holds
    at ``confidence_level``. Also returns the most adverse group-vs-group
    ratio/difference still consistent with the simultaneous bounds.

    Raises:
        ConfigurationError: If confidence_level is not strictly inside (0, 1).
    """
    confidence_level = validate_confidence_level(confidence_level)
    groups = {g: (int(s), int(n)) for g, (s, n) in group_counts.items() if int(n) > 0}
    m = max(1, len(groups))
    alpha = 1.0 - confidence_level
    per_level = 1.0 - (alpha / m if family_correction == "bonferroni" else alpha)
    out: Dict[str, Dict[str, float]] = {}
    for g, (s, n) in groups.items():
        ci = empirical_likelihood_ci(s, n, per_level)
        out[g] = {
            "rate": round(float(ci.point_estimate), 6),
            "ci_low": round(float(ci.lower_bound), 6),
            "ci_high": round(float(ci.upper_bound), 6),
            "n": n,
        }
    lows = [v["ci_low"] for v in out.values()]
    highs = [v["ci_high"] for v in out.values()]
    # 1.0 is perfect parity and 0.0 is no gap: the two most reassuring values
    # on these scales, returned when there were no bounds to compare at all.
    #
    # BGL-G001 (2026-09-17). TWO groups are the minimum for a GROUP-TO-GROUP
    # bound, and the count was never checked, so a single group was compared
    # WITH ITSELF: min(lows) and max(highs) came from the same interval, and the
    # width of one group's own sampling uncertainty was reported as a disparity
    # between groups. Measured at the public entry, before this change:
    #
    #   simultaneous_disparity_bounds({'A': (30, 100)})
    #     -> available            True
    #        worstCaseRatioBound  0.5482      (= 0.216055 / 0.394099, group A's
    #                                         own EL interval divided by itself)
    #        worstCaseDifferenceBound 0.178
    #        interpretation       "... the group-to-group selection ratio is at
    #                              least 0.55 (1.00 = parity)."
    #
    # and silently: no warning, and `available: True`. 0.55 fails the US
    # four-fifths rule, so one group on its own produced a headline disparity
    # finding. `available` now carries the three-state honestly, matching the
    # {"available": False, "reason": ...} shape this function's only in-library
    # caller (classification.selection_rate_disparity_matrix) already builds for
    # the same situation.
    if len(out) < 2:
        reason = (
            "no group produced a usable interval"
            if not out
            else f"only {len(out)} group produced a usable interval, and a "
            f"group-to-group bound needs at least 2"
        )
        warnings.warn(
            f"simultaneous_disparity_bounds: {reason}, so no bound was computed. "
            "Reporting nan for worstCaseRatioBound and worstCaseDifferenceBound, not "
            "1.0 and 0.0, which read as perfect parity, and not one group's own "
            "interval width, which reads as a disparity between groups.",
            UserWarning,
            stacklevel=2,
        )
        worst_ratio = float("nan")
        worst_diff = float("nan")
        available = False
        interpretation = (
            f"COULD NOT CHECK: {reason}, so no simultaneous group-to-group bound "
            "exists. This is not a finding of parity and not a finding of disparity."
        )
    else:
        available = True
        worst_ratio = (min(lows) / max(highs)) if max(highs) > 0 else float("nan")
        worst_diff = max(highs) - min(lows)
        interpretation = (
            "Even in the worst case jointly consistent with the data at "
            f"{int(confidence_level * 100)}% confidence across all "
            f"{len(out)} subgroups, the group-to-group selection ratio is at "
            f"least {worst_ratio:.2f} (1.00 = parity)."
        )
    result: Dict[str, Any] = {
        "available": available,
        "method": "empirical_likelihood",
        "familyCorrection": family_correction,
        "nGroups": m,
        "levelPerGroup": round(per_level, 6),
        "confidenceLevel": confidence_level,
        "groups": out,
        "worstCaseRatioBound": round(float(worst_ratio), 4),
        "worstCaseDifferenceBound": round(float(worst_diff), 4),
        "interpretation": interpretation,
    }
    if not available:
        result["reason"] = reason
    return result


def sequential_fairness_test(
    outcomes_a,
    outcomes_b,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    effect_size: float = 0.2,
) -> Dict[str, Any]:
    """Wald SPRT for "do groups A and B differ?", the same boundaries/LLR
    FairnessPowerAnalyzer uses, decoupled for two arrays.

    Its error rates hold only under the specified alternative: a normal
    likelihood with standardised difference ``effect_size`` against no
    difference. When the real difference has another size, or the data are
    not normal (rates, scores), the stated alpha is not guaranteed under
    repeated looks. For monitoring that stays valid whatever the alternative
    and whenever it stops, use
    :func:`vfairness.operations.monitoring.betting_fairness_audit` (G-07).

    Raises:
        ConfigurationError: If alpha is not in (0, 1), power is not in
            (alpha, 1), or effect_size is not a finite number above 0.
    """
    fn = "sequential_fairness_test"
    alpha = validate_alpha(alpha, fn=fn)
    # POWER AND EFFECT SIZE ARE VALIDATED LIKE ALPHA (G2 audit, 2026-12-01). Each
    # produced available True with a decision: effect_size NaN gave a NaN
    # likelihood ratio published as "collect more data", effect_size 0 a ratio
    # of 0 that no amount of data can move, and power 0.05 (at alpha 0.05)
    # collapsed both Wald boundaries to 0, so any data at all was "reject". The
    # SPRT needs lower < 0 < upper, which is power > alpha.
    power = validate_parameter(power, "power", low=alpha, fn=fn)
    effect_size = validate_parameter(effect_size, "effect_size", high=None, fn=fn)
    a = np.asarray(outcomes_a, dtype=float).ravel()
    b = np.asarray(outcomes_b, dtype=float).ravel()
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    n_infinite = int(np.isinf(a).sum() + np.isinf(b).sum())
    if n_infinite:
        # An infinite observation makes every mean and variance below inf or
        # NaN; it was published as "continue_insufficient_evidence".
        return {
            "available": False,
            "decision": "could_not_check",
            "reason": (
                f"{n_infinite} observation(s) are infinite, so no mean difference or "
                "variance can be computed; remove or correct them first"
            ),
            "logLikelihoodRatio": None,
            "standardisedDifference": None,
            "stoppedEarly": False,
        }
    if len(a) < 2 or len(b) < 2:
        return {"available": False, "reason": "Need >=2 observations per group."}
    beta = 1.0 - power
    upper = float(np.log((1 - beta) / alpha)) if alpha > 0 else 10.0
    lower = float(np.log(beta / (1 - alpha))) if (1 - alpha) > 0 else -10.0
    pooled = (
        np.sqrt(
            (a.var(ddof=1) * (len(a) - 1) + b.var(ddof=1) * (len(b) - 1))
            / max(1, len(a) + len(b) - 2)
        )
        if (len(a) > 1 and len(b) > 1)
        else 1.0
    )
    # READINESS-6, 2026-09-10. `pooled = max(float(pooled), 1e-10)` MANUFACTURES
    # FINDINGS. It reads as a divide-by-zero guard and it is one, but what it
    # guards is the crash: it converts an undefined standardised difference into
    # an enormous finite one, and this function's output is a VERDICT.
    #
    # Measured before this change, two CONSTANT arms (no variance in either):
    #
    #   gap 0.5     -> reject_h0_groups_differ
    #   gap 0.01    -> reject_h0_groups_differ
    #   gap 0.001   -> reject_h0_groups_differ
    #   gap 0.0001  -> reject_h0_groups_differ
    #
    # while the SAME gaps with ordinary noise correctly returned
    # continue_insufficient_evidence for everything below 0.5. So the test
    # declared a difference from a gap five thousand times smaller than the one
    # it refuses to call on real data, and it did so with maximal confidence,
    # because obs = gap / 1e-10 sends the LLR past the Wald boundary at once.
    #
    # This is the opposite direction from the rest of the READINESS-6 register
    # and the more expensive one: a fabricated PASS costs a missed defect, a
    # fabricated FINDING costs a remediation programme aimed at nothing, and its
    # number looks MORE certain the smaller the real difference is.
    #
    # Constant arms are not exotic here. The pulse path scores LLM output at
    # temperature 0, where repeated runs return identical text.
    #
    # `np.ptp` rather than `var(...) == 0`: variance is an ACCUMULATED statistic
    # and a constant array of a value that is not exactly representable in
    # binary has a tiny non-zero variance at some lengths and exactly zero at
    # others (np.var of twenty 0.9s is 4.93e-32; of twenty-five, exactly 0.0).
    # ptp asks the question on the raw data and has no epsilon to argue about.
    if float(np.ptp(a)) == 0.0 and float(np.ptp(b)) == 0.0:
        gap = float(b.mean() - a.mean())
        if gap == 0.0:
            # Every observation identical in both arms. The absence of a
            # difference is OBSERVED, not inferred, and refusing here would
            # discard a real confirmation.
            return {
                "available": True,
                "decision": "accept_h0_no_difference",
                "logLikelihoodRatio": None,
                "upperBoundary": round(upper, 4),
                "lowerBoundary": round(lower, 4),
                "nEffectivePerArm": int(min(len(a), len(b))),
                "standardisedDifference": 0.0,
                "stoppedEarly": True,
                "interpretation": (
                    f"Both groups returned the identical constant value "
                    f"{float(a[0]):.6g} on every observation ({len(a)} and {len(b)}), so "
                    f"the difference is exactly zero. Established by observation rather "
                    f"than inferred, and no likelihood ratio exists for it. This says "
                    f"nothing about inputs that were not tested."
                ),
            }
        return {
            "available": False,
            "decision": "could_not_check",
            "reason": "zero variance in both arms",
            "logLikelihoodRatio": None,
            "nEffectivePerArm": int(min(len(a), len(b))),
            "standardisedDifference": None,
            "meanDifference": gap,
            "stoppedEarly": False,
            "interpretation": (
                f"Both groups are constant, so they differ by exactly {gap:.6g} and "
                f"there is no sampling variation to standardise that against. A "
                f"sequential test needs a pooled standard deviation and none exists, "
                f"so no decision was taken. The DIFFERENCE IS REAL AND CERTAIN; what "
                f"could not be established is whether it is large relative to noise, "
                f"because there is no noise. Judge {gap:.6g} against what matters on "
                f"this metric."
            ),
        }

    pooled = float(pooled)
    n_eff = min(len(a), len(b))
    obs = (b.mean() - a.mean()) / pooled
    # Wald SPRT LLR for the two-sample problem (Wald 1945): the standardised
    # difference obs has variance v = 1/len(a) + 1/len(b), so the normal-mean
    # LLR is (d*obs - d^2/2) / v, i.e. (n/2)*(d*obs - d^2/2) for equal arms.
    # The previous n_eff*(d*obs - d^2/2) DOUBLED the evidence, so the Wald
    # boundaries were crossed with half the required data: type I error ran
    # ~2.5x alpha under monitoring and the affirmative fairness verdict fired
    # ~30% of the time at the designed detectable effect (audit 2026-08-22).
    var_obs = 1.0 / len(a) + 1.0 / len(b)
    # TWO-SIDED, and this is a correction (2026-09-25). The question this function
    # states is "do groups A and B differ", which is two-sided, and the LLR was
    # one-sided: `(d*obs - d^2/2)/var_obs` is the evidence for the single
    # alternative "b exceeds a by d". A difference in the OTHER direction drove
    # the LLR strongly negative, past the lower Wald boundary, and the function
    # returned decision "accept_h0_no_difference" with the interpretation
    # "Anytime-valid: no meaningful difference detected."
    #
    # Measured on this repo before the change, 100 per arm, A at 50% and B at 0%:
    #
    #   sequential_fairness_test(A, B) -> accept_h0_no_difference  (LLR -15.07)
    #   sequential_fairness_test(B, A) -> reject_h0_groups_differ  (LLR +13.07)
    #
    # The same disparity, the arms swapped, opposite verdicts. Half of all real
    # disparities were reported as no difference, and which half depended only on
    # the order the caller passed the groups in. The control test that was meant
    # to prove the detector fires used b = a + 0.8, the one sign where it did.
    #
    # The fix is the standard two-sided Wald SPRT: the LLR of the mixture of the
    # two alternatives +d and -d with equal weight, log(cosh(t)) - c, computed
    # through logaddexp so a large t cannot overflow. It is symmetric in the arms
    # by construction, so no test order can change a verdict again.
    #
    # KEEP the /var_obs scaling below: the previous n_eff*(...) form DOUBLED the
    # evidence, so the boundaries were crossed with half the required data, type I
    # error ran ~2.5x alpha under monitoring and the affirmative fairness verdict
    # fired ~30% of the time at the designed detectable effect (audit 2026-08-22).
    #
    # THE NOISE IS MEASURED, NOT KNOWN (P4, 2026-11-29). The LLR above is the
    # known-variance one, and two plug-ins broke its type I error under the
    # repeated looks it exists for, measured under a true null with a look after
    # every batch and a rejection at any look counted (alpha 0.05):
    #   * a pooled SD with unequal arms and unequal spreads (3:1 allocation, the
    #     small arm three times as noisy): 0.23, the Behrens-Fisher failure of a
    #     pooled variance;
    #   * a variance from a handful of rows read as exact (effect_size 0.8,
    #     a look after every row from 2 per arm): 0.13.
    # The difference is now standardised by its own (Welch) standard error and
    # the resulting t is mapped to the normal score with the same tail
    # probability (Welch-Satterthwaite df) before it enters the normal LLR.
    # With equal spreads and many rows both reduce to the form above. The
    # reported standardisedDifference keeps the pooled unit effect_size is in.
    var_a, var_b = float(a.var(ddof=1)), float(b.var(ddof=1))
    se2 = var_a / len(a) + var_b / len(b)
    df = se2**2 / ((var_a / len(a)) ** 2 / (len(a) - 1) + (var_b / len(b)) ** 2 / (len(b) - 1))
    t_stat = float(b.mean() - a.mean()) / math.sqrt(se2)
    from scipy import stats as _st

    tail = float(_st.t.sf(abs(t_stat), df))
    z = math.copysign(float(_st.norm.isf(tail)) if tail > 0.0 else abs(t_stat), t_stat)
    var_obs = se2 / pooled**2
    _t = effect_size * z / math.sqrt(var_obs)
    _c = effect_size**2 / (2.0 * var_obs)
    llr = float(np.logaddexp(_t, -_t) - np.log(2.0) - _c)
    decision = (
        "reject_h0_groups_differ"
        if llr >= upper
        else "accept_h0_no_difference"
        if llr <= lower
        else "continue_insufficient_evidence"
    )
    return {
        "available": True,
        "decision": decision,
        "logLikelihoodRatio": round(float(llr), 4),
        "upperBoundary": round(upper, 4),
        "lowerBoundary": round(lower, 4),
        "nEffectivePerArm": int(n_eff),
        "standardisedDifference": round(float(obs), 4),
        "stoppedEarly": decision != "continue_insufficient_evidence",
        "interpretation": (
            "Anytime-valid: a real difference between the groups is established."
            if decision.startswith("reject")
            else "Anytime-valid: no meaningful difference detected."
            if decision.startswith("accept")
            else "Not enough evidence yet: collect more data before concluding."
        ),
    }


# ==========================================================================
# Design power: can this test EVER fire?
#
# READINESS-6, 2026-09-10. `_testable` above removes a test that did not run,
# and that is only half the problem. A test that DID run can still be incapable
# of producing a significant answer, because a discrete test's p-value has a
# FLOOR set by its design. Fisher's exact on 6 items per arm cannot return
# anything below 0.0021645, however total the separation is. A permutation test
# with B resamples cannot return below 1/(B+1). When that floor sits above the
# threshold the family will apply, the detector cannot fire for ANY data, and
# "not significant" is then reported to a reader who reads it as "no disparity
# was found".
#
# Measured on this library the same day, before the fix: a pulse probe against a
# stub refusing 100 percent of requests for one demographic name and 0 percent
# for every other produced NO finding at all, because its Fisher floor of
# 0.0021645 sat above the rank-1 Benjamini-Hochberg bar of 0.05/32. A
# calibration sufficiency test returned passes=True for a score band where one
# group's realised positive rate was 94.3 percent against another's 55.6 percent
# at the same predicted score, because its permutation floor of 1/201 times 12
# bins exceeded alpha. Nine detectors in this library run a discrete test and
# only one carried this check; this is that check, shared.
#
# FAIL-SAFE DIRECTION. Declaring a design "not detectable" when it actually
# could have fired would suppress a real finding, which is the harm this whole
# audit exists to remove. So the floor returned here is the SMALLEST p the test
# could produce under any plausible shape of the data, not the largest. For
# Mann-Whitney that matters concretely: with distinct values scipy resolves to
# the exact test (n=5 per side floors at 0.0079365), while with ties it falls
# back to the tie-corrected asymptotic one, whose floor is LOWER (0.0039768).
# Taking the minimum means a design is called undetectable only when even the
# most favourable arrangement of the data could not clear the bar.
# ==========================================================================


def min_attainable_p_fisher(n_reference: int, n_arm: int) -> Optional[float]:
    """Smallest p Fisher's exact can return for a 2x2 of these arm sizes.

    That is the p of a perfect split: none of the reference arm's items in the
    counted cell, all of the compared arm's. Returns ``None`` when it cannot be
    computed, which is could-not-check and never a number.
    """
    if n_reference <= 0 or n_arm <= 0:
        return None
    try:
        from scipy import stats as _st

        _, p = _st.fisher_exact([[int(n_reference), 0], [0, int(n_arm)]])
        p = float(p)
        return p if np.isfinite(p) else None
    except Exception:
        # None is could-not-check and the caller reports it as such, but the
        # CAUSE must not be discarded with it: a reader who sees "the floor was
        # not computable" needs to be able to find out why. The house pattern,
        # as in _validation._finite_values_are_integral.
        logger.debug(
            "min_attainable_p_fisher could not compute a floor for a %sx%s design",
            n_reference,
            n_arm,
            exc_info=True,
        )
        return None


def min_attainable_p_mannwhitney(n_a: int, n_b: int) -> Optional[float]:
    """Smallest p a two-sided Mann-Whitney can return for these sample sizes.

    Computed by running the real test on perfectly separated samples, under
    every method scipy might resolve to, and taking the SMALLEST. See the
    fail-safe note above: the tie-corrected asymptotic floor is lower than the
    exact one, and assuming the exact one would call detectable designs dead.

    A size that is not a whole number (2.5, a bool, NaN, infinity) is unusable
    and returns None like a size of 0 (G2 audit, 2026-12-01): ``int(2.5)``
    answered the floor of a design of 2.
    """
    if not (_is_whole(n_a) and _is_whole(n_b)):
        logger.debug("min_attainable_p_mannwhitney: unusable sizes %r, %r", n_a, n_b)
        return None
    n_a, n_b = int(n_a), int(n_b)
    if n_a <= 0 or n_b <= 0:
        return None
    try:
        from scipy import stats as _st

        distinct_a = list(range(1, int(n_a) + 1))
        distinct_b = list(range(int(n_a) + 1, int(n_a) + int(n_b) + 1))
        tied_a, tied_b = [0.0] * int(n_a), [1.0] * int(n_b)
        candidates = []
        for a, b, method in (
            (distinct_a, distinct_b, "auto"),
            (distinct_a, distinct_b, "asymptotic"),
            (tied_a, tied_b, "auto"),
            (tied_a, tied_b, "asymptotic"),
        ):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _, p = _st.mannwhitneyu(a, b, alternative="two-sided", method=method)
                p = float(p)
                if np.isfinite(p):
                    candidates.append(p)
            except Exception:
                logger.debug(
                    "min_attainable_p_mannwhitney: method %r did not produce a floor",
                    method,
                    exc_info=True,
                )
                continue
        return min(candidates) if candidates else None
    except Exception:
        logger.debug(
            "min_attainable_p_mannwhitney could not compute a floor for %s vs %s",
            n_a,
            n_b,
            exc_info=True,
        )
        return None


def _mannwhitney_two_sided_p(a: Any, b: Any) -> Optional[float]:
    """Two-sided Mann-Whitney p, or ``None`` when the test produced no p-value.

    TWO RULES, both because scipy 1.18 changed what a tied input returns.

    1. All values finite and EVERY value tied across both samples: 1.0, the
       exact permutation p. Every relabelling of one repeated value gives the
       same U, so the chance of a U at least as extreme as the observed one is
       exactly 1 (scipy's ``method="exact"`` returns 1.0). scipy <= 1.17
       returned 1.0 here too; scipy 1.18's default asymptotic path divides by a
       zero tie-corrected variance and returns nan. Measured 2026-10-02 on
       scipy 1.18.1, ``mannwhitneyu([1.0] * 30, [1.0] * 31)`` gives
       ``pvalue=nan``, and four call sites passed that nan on, where
       ``nan < alpha`` is False and reads as a measured "not significant".
    2. Any other non-finite p (a non-finite input, a degenerate case scipy
       answers with nan instead of raising): ``None``. That is a test that did
       not run, never a reading. Each caller maps ``None`` onto its own
       could-not-check contract (``None``, ``nan`` plus a flag, a warning).

    Exceptions from scipy propagate unchanged; the callers already decide what
    a raising test means for them.
    """
    from scipy import stats as _st

    a_f = np.asarray(a, dtype=float).ravel()
    b_f = np.asarray(b, dtype=float).ravel()
    pooled = np.concatenate([a_f, b_f])
    if (
        a_f.size > 0
        and b_f.size > 0
        and bool(np.all(np.isfinite(pooled)))
        and float(np.ptp(pooled)) == 0.0
    ):
        return 1.0
    _, p = _st.mannwhitneyu(a_f, b_f, alternative="two-sided")
    p = float(p)
    return p if math.isfinite(p) else None


def min_attainable_p_mcnemar(n_discordant: int) -> Optional[float]:
    """Smallest p an exact two-sided McNemar can return for this many discordant pairs.

    LF-20. McNemar's ENTIRE evidence is the discordant pairs: the ones where the
    two arms of a matched pair disagree. Concordant pairs, however many there
    are, contribute nothing. So the floor is set by ``b + c`` and not by the
    number of pairs, and a design with a thousand pairs that disagree on five of
    them has the power of a five-pair study.

    The exact test is a two-sided binomial on ``b`` successes out of ``b + c`` at
    ``p = 0.5``. Its smallest attainable value is the fully lopsided split, all
    discordant pairs going one way, which has two-sided probability
    ``2 * 0.5 ** (b + c)``, capped at 1.

        b + c = 5   ->  0.0625   cannot reach alpha = 0.05, whatever the split
        b + c = 6   ->  0.03125  can
        b + c = 0   ->  1.0      no evidence exists at all

    That b+c=5 line is why this function exists rather than a comment: five
    discordant pairs is an entirely ordinary result from a counterfactual run,
    and a "not significant" there is an absence of power rather than a finding.

    Fail-safe in the same direction as the siblings above: the value returned is
    the SMALLEST p the design could produce under the most favourable data, so
    :func:`detectability` calls a design undetectable only when even that cannot
    clear the bar. Returns ``None`` when it cannot be computed, which is
    could-not-check and never a number.
    """
    try:
        d = int(n_discordant)
    except (TypeError, ValueError):
        logger.debug(
            "min_attainable_p_mcnemar: %r is not a discordant-pair count",
            n_discordant,
            exc_info=True,
        )
        return None
    if d < 0:
        return None
    if d == 0:
        # No discordant pairs is no evidence, not a perfect agreement finding.
        # 1.0 is the honest floor here and detectability() will refuse it at any
        # alpha below 1, which is the whole point.
        return 1.0
    try:
        from scipy import stats as _st

        # The real test on the most lopsided split, rather than the closed form,
        # so this tracks whatever scipy actually does. The closed form
        # 2 * 0.5 ** d is asserted against it in tests.
        result = _st.binomtest(d, d, 0.5, alternative="two-sided")
        p = float(result.pvalue)
        return min(1.0, p) if np.isfinite(p) else None
    except Exception:
        logger.debug(
            "min_attainable_p_mcnemar could not compute a floor for %s discordant pairs",
            n_discordant,
            exc_info=True,
        )
        return None


def min_attainable_p_sign_flip(n_pairs: int, n_resamples: Optional[int] = None) -> Optional[float]:
    """Smallest p a paired sign-flip permutation test can return.

    LF-20. Two separate floors bound this test, and the binding one is the
    LARGER, because a test cannot beat either limit:

    ``2 ** -n_pairs * 2``
        The exact enumeration floor. With n pairs there are ``2 ** n`` sign
        assignments; the observed one and its mirror are the only ones at least
        as extreme in a two-sided test, so the smallest attainable p is
        ``2 / 2 ** n``. At 4 pairs that is 0.125 and no rearrangement of any
        data can reach 0.05.

    ``1 / (n_resamples + 1)``
        The sampling floor, from the ``(count + 1) / (B + 1)`` estimator this
        library uses. Only applies when the test SAMPLES rather than enumerates.

    Passing ``n_resamples=None`` means exact enumeration and only the first
    applies. Returns ``None`` when it cannot be computed.
    """
    try:
        n = int(n_pairs)
    except (TypeError, ValueError):
        logger.debug("min_attainable_p_sign_flip: %r is not a pair count", n_pairs, exc_info=True)
        return None
    if n < 0:
        # A negative pair count is a caller bug, not a design fact. Answering
        # 1.0 would report "definitely undetectable" from garbage, which is a
        # verdict; None is could-not-check, which is what this is.
        return None
    if n == 0:
        # No pairs is no test. 1.0 rather than None: the floor is genuinely
        # known here, and it is the largest there is.
        return 1.0
    # BGL-G001 (2026-09-17). `2.0 ** n` raises OverflowError for n >= 1024, and
    # 1024 paired observations is an ordinary counterfactual run, not an exotic
    # input: min_attainable_p_sign_flip(2000) raised
    # `OverflowError: (34, 'Result too large')` and took the whole paired
    # analysis down with it (llm/paired.py calls this on len(ref)).
    # math.ldexp computes the same 2 ** (1 - n) and underflows smoothly to 0.0
    # instead of raising, which is the honest answer at double precision: with
    # 2000 pairs the enumeration floor really is about 1e-602, i.e. zero to a
    # float, and a floor of zero means the design can always reject, which is
    # the fail-safe direction this whole section documents.
    exact = min(1.0, math.ldexp(1.0, 1 - n))
    if n_resamples is None:
        return exact
    sampled = min_attainable_p_permutation(n_resamples)
    if sampled is None:
        return None
    # The LARGER of the two: a sampled test cannot beat its own resample floor,
    # and it cannot beat the enumeration floor either.
    return max(exact, sampled)


def min_attainable_p_permutation(n_permutations: int) -> Optional[float]:
    """Smallest p a permutation test with this many resamples can return.

    The library's permutation tests use the ``(count + 1) / (B + 1)`` estimator,
    which is the standard bias correction and never returns 0. Its floor is
    therefore ``1 / (B + 1)``, and at ``B = 0`` that floor is 1.0: the test
    cannot produce evidence of anything.
    """
    try:
        b = int(n_permutations)
    except (TypeError, ValueError):
        logger.debug(
            "min_attainable_p_permutation: %r is not a resample count",
            n_permutations,
            exc_info=True,
        )
        return None
    if b < 0:
        return None
    return 1.0 / (b + 1.0)


def detectability(
    min_p: Optional[float],
    n_family: int,
    alpha: float = 0.05,
) -> Tuple[Optional[bool], str]:
    """Could a test with this floor ever be significant in a family this size?

    ``n_family`` is the number of hypotheses corrected together (1 for an
    uncorrected test). The bar used is the Benjamini-Hochberg rank-1 threshold,
    ``alpha / n_family``, which is also the Bonferroni threshold, so this is the
    right question for both: could this test fire on its OWN evidence, without
    depending on other findings in the family to lift its rank.

    Returns ``(detectable, note)``. ``detectable`` is ``None`` when the floor
    could not be computed, which is could-not-check and is not the same as
    ``False``. ``note`` is empty when the design has power, and otherwise says
    in words what a "not significant" reading there does NOT mean.
    """
    # alpha=NaN made "min_p <= nan / m" False and returned False, "NOT
    # DETECTABLE", a claim that no data could have made the test significant.
    alpha = validate_alpha(alpha, fn="detectability")
    if min_p is None or not np.isfinite(min_p):
        return None, (
            "COULD NOT CHECK: the smallest p-value this test's design could "
            "produce was not computable, so whether it could ever report a "
            "finding is unknown."
        )
    try:
        m = max(1, int(n_family))
    except (TypeError, ValueError):
        logger.debug("detectability: %r is not a family size", n_family, exc_info=True)
        return None, (
            "COULD NOT CHECK: the family size was not a number, so the "
            "significance bar this test must clear is unknown."
        )
    bar = float(alpha) / m
    if float(min_p) <= bar:
        return True, ""
    return False, (
        "NOT DETECTABLE: the smallest p-value this test's design can produce is "
        "{0:.4g}, above the {1:.4g} bar it must clear ({2:.4g} over a family of "
        "{3}). No data, however extreme, could make this test significant. A "
        "'not significant' reading here is an absence of statistical power, not "
        "evidence that nothing is wrong. Raise the sample size, the number of "
        "resamples, or reduce the family.".format(min_p, bar, alpha, m)
    )


# ---------------------------------------------------------------------------
# Selection-testing helpers for the bias detection module (G-03, G-05)
# ---------------------------------------------------------------------------


def fisher_mid_p(a: int, b: int, c: int, d: int) -> float:
    """Lancaster mid-p version of Fisher's exact test on a 2x2 table.

    Two-sided, ordered by table probability like :func:`fisher_exact_test`:
    the tables less probable than the observed one count in full and the
    tables exactly as probable (the observed one among them) count half.
    Lancaster (1961); Agresti (2001) recommends it over the conservative
    exact p-value for sparse tables, because Fisher's test conditions on both
    margins and its attainable p-values are coarse.

    Table layout ``[[a, b], [c, d]]``. A table with an empty margin returns
    ``nan`` with a warning (could not check), never ``1.0``.

    References:
        Lancaster HO (1961). Significance tests in discrete distributions.
        Journal of the American Statistical Association 56:223-234.
        Agresti A (2001). Exact inference for categorical data: recent
        advances and continuing controversies. Statistics in Medicine
        20:2709-2722.
    """
    a, b, c, d = (int(v) for v in (a, b, c, d))
    if min(a, b, c, d) < 0:
        raise ConfigurationError(f"fisher_mid_p: negative cell in [[{a}, {b}], [{c}, {d}]]")
    if min(a + b, c + d, a + c, b + d) == 0:
        warnings.warn(
            f"fisher_mid_p: a margin of the table [[{a}, {b}], [{c}, {d}]] is empty, so "
            "no association is estimable; returning nan (could not check), not 1.0.",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")
    from scipy.stats import hypergeom

    n_total = a + b + c + d
    row1 = a + b
    col1 = a + c
    lo = max(0, row1 + col1 - n_total)
    hi = min(row1, col1)
    support = np.arange(lo, hi + 1)
    pmf = hypergeom.pmf(support, n_total, col1, row1)
    p_obs = float(hypergeom.pmf(a, n_total, col1, row1))
    # The same relative tolerance scipy uses to call two table probabilities
    # equal, so rounding cannot move a tie into or out of the tail.
    tol = 1.0 + 1e-7
    less = pmf[pmf * tol < p_obs].sum()
    equal = pmf[(pmf <= p_obs * tol) & (pmf * tol >= p_obs)].sum()
    return float(min(1.0, less + 0.5 * equal))


def _chi2_statistic(table: np.ndarray) -> np.ndarray:
    """Pearson chi-square of one table or a stack of tables (last two axes)."""
    table = np.asarray(table, dtype=float)
    n = table.sum(axis=(-2, -1), keepdims=True)
    expected = table.sum(axis=-1, keepdims=True) * table.sum(axis=-2, keepdims=True) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(expected > 0, (table - expected) ** 2 / expected, 0.0)
    return np.asarray(terms.sum(axis=(-2, -1)))


def monte_carlo_chi2_pvalue(
    table: Any,
    n_permutations: int = 1999,
    random_state: Optional[int] = 0,
) -> Tuple[float, float]:
    """Permutation p-value of the Pearson chi-square, margins held fixed.

    For a sparse table larger than 2x2, where the chi-square reference
    distribution is not valid (an expected count below 5) and Fisher's exact
    test has no cheap general form. The outcome labels are permuted across the
    rows, which draws tables with both margins of the observed one, and the
    p-value is ``(1 + #{chi2* >= chi2_obs}) / (B + 1)`` (Davison and Hinkley
    1997, eq. 4.11), so it is never zero.

    Returns ``(chi2_observed, p_value)``. NaN p-value when a margin is empty.
    """
    t = np.asarray(table, dtype=np.int64)
    if t.ndim != 2 or min(t.shape) < 2:
        return float("nan"), float("nan")
    row_tot = t.sum(axis=1)
    col_tot = t.sum(axis=0)
    if (row_tot == 0).any() or (col_tot == 0).any():
        return float(_chi2_statistic(t)), float("nan")
    r, k = t.shape
    chi2_obs = float(_chi2_statistic(t))
    rng = np.random.default_rng(random_state)
    row_ids = np.repeat(np.arange(r), row_tot)
    col_ids = np.repeat(np.arange(k), col_tot)
    exceed = 0
    tol = 1e-9 * max(1.0, abs(chi2_obs))
    batch = 200
    done = 0
    while done < n_permutations:
        m = min(batch, n_permutations - done)
        perms = np.stack([rng.permutation(col_ids) for _ in range(m)])
        codes = row_ids[None, :] * k + perms
        offs = (np.arange(m) * (r * k))[:, None]
        counts = np.bincount((codes + offs).ravel(), minlength=m * r * k).reshape(m, r, k)
        exceed += int((_chi2_statistic(counts) >= chi2_obs - tol).sum())
        done += m
    return chi2_obs, float((1 + exceed) / (n_permutations + 1))


def welch_mean_difference_ci(
    group: np.ndarray,
    reference: np.ndarray,
    confidence_level: float = 0.95,
) -> Tuple[float, float, float]:
    """Welch interval for ``mean(group) - mean(reference)``.

    Unequal variances, Welch-Satterthwaite degrees of freedom. Returns
    ``(difference, lower, upper)``; the bounds are NaN when either group has
    fewer than two values or both variances are zero.
    """
    from scipy import stats as _st

    g = np.asarray(group, dtype=float)
    r = np.asarray(reference, dtype=float)
    n1, n2 = len(g), len(r)
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan"), float("nan")
    diff = float(np.mean(g) - np.mean(r))
    if n1 < 2 or n2 < 2:
        return diff, float("nan"), float("nan")
    v1 = float(np.var(g, ddof=1)) / n1
    v2 = float(np.var(r, ddof=1)) / n2
    se2 = v1 + v2
    if not np.isfinite(se2) or se2 <= 0:
        return diff, float("nan"), float("nan")
    dof = se2**2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    t_crit = float(_st.t.ppf(1 - (1 - confidence_level) / 2, dof))
    half = t_crit * math.sqrt(se2)
    return diff, diff - half, diff + half


def debiased_between_group_spread(rates: Any, sizes: Any) -> Dict[str, Any]:
    """Spread of group rates with the sampling noise taken out.

    The largest minus the smallest ESTIMATED rate grows with the number of
    groups and shrinks with their size even when every true rate is equal, so
    it over-states disparity across many small groups. Lum, Zhang and Bower
    (FAccT 2022) subtract the expected sampling variance from the observed
    variance of the rates:

        var_debiased = max(0, var(p_hat, ddof=1) - mean(p_hat (1 - p_hat) / (n - 1)))

    Returns ``max_minus_min`` beside ``between_group_sd_debiased`` (NaN with
    fewer than two groups or a group of fewer than two rows).

    Reference:
        Lum K, Zhang Y, Bower A (2022). De-biasing "bias" measurement. FAccT.
    """
    p = np.asarray(rates, dtype=float)
    n = np.asarray(sizes, dtype=float)
    out: Dict[str, Any] = {
        "max_minus_min": float(np.max(p) - np.min(p)) if len(p) else float("nan"),
        "n_groups": int(len(p)),
        "method": "Lum, Zhang and Bower (2022) debiased between-group variance",
    }
    if len(p) < 2 or (n < 2).any():
        out["between_group_sd_debiased"] = float("nan")
        return out
    sampling = float(np.mean(p * (1 - p) / (n - 1)))
    var_obs = float(np.var(p, ddof=1))
    out["between_group_sd_debiased"] = float(math.sqrt(max(0.0, var_obs - sampling)))
    out["between_group_sd_observed"] = float(math.sqrt(var_obs))
    return out
