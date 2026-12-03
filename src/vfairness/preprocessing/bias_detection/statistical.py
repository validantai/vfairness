"""
C. Statistical Disparity Analysis

Provides rigorous statistical testing for detecting significant differences
between demographic groups in outcomes, features, and data quality.

Key capabilities:
- Hypothesis testing for group differences. The test is SELECTED FROM THE
  DATA, never named by the caller: Welch's t-test for two groups on a
  continuous column (a Mann-Whitney U test with its rank-biserial effect is
  reported beside it, outside the correction family), one-way ANOVA for more
  groups, the two-proportion z-test for a 2x2 table, Lancaster's mid-p
  Fisher test when a 2x2 table has an expected count below 5, the chi-squared
  test for larger tables and a Monte Carlo permutation p-value when a larger
  table is sparse.
- Effect sizes (Cohen's d, eta-squared, bias-corrected Cramér's V) with a
  stratified bootstrap interval.
- Differences against a stated reference group: Newcombe intervals for rate
  differences, Katz intervals for rate ratios, Welch intervals for means.
- Multiple comparison correction over one family (Bonferroni,
  Benjamini-Hochberg), with the adjusted p-value, the method and the family
  size kept on every result.
- Intersectional subgroup analysis
- Data quality disparity detection (missing rates)
- A test ledger: every comparison attempted, with its status (finding,
  clean, not testable, below minimum size, failed).

The favourable outcome is taken from the caller (``favourable_values`` for a
categorical outcome, ``higher_is_favourable`` for a continuous one). Without a
declaration a recognised label such as ``1`` or ``approved`` is used and the
result says it was ASSUMED (``direction_basis``); a continuous column's
direction is withheld.

References:
    - Barocas, S., Hardt, M., & Narayanan, A. (2023). Fairness and ML
    - Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences
    - Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate
    - Newcombe, R. G. (1998). Interval estimation for the difference between
      independent proportions. Statistics in Medicine 17:873-890
    - Lancaster, H. O. (1961). Significance tests in discrete distributions
    - Collins, M. W., & Morris, S. B. (2008); Biddle, D. A., & Morris, S. B.
      (2011): testing practice for adverse impact in selection
    - Lum, K., Zhang, Y., & Bower, A. (2022). De-biasing "bias" measurement
"""

import logging
import math
import warnings
from dataclasses import dataclass, field
from enum import Enum
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import numpy as np
import pandas as pd
from scipy import stats

from vfairness._association import bergsma_v_from_chi2 as _bergsma_v_from_chi2
from vfairness._favourable import (
    DIRECTION_DECLARED,
    FAVOURABLE_LABELS,
    UNFAVOURABLE_LABELS,
)
from vfairness._favourable import (
    code_decision_column as _code_decision_column,
)
from vfairness._favourable import (
    favourable_value_for as _favourable_value_for,
)
from vfairness._favourable import (
    normalise_label as _normalise_label,
)
from vfairness._favourable import (
    resolve_favourable_label as _resolve_favourable_label,
)
from vfairness._json_boundary import _json_boundary
from vfairness._names import tokens_contain
from vfairness._not_assessed import NOT_ASSESSED
from vfairness._not_assessed import warn_not_assessed as _warn_not_assessed
from vfairness._triage import partition_measured as _partition_measured
from vfairness.evaluation.vfairness_metrics._statistics import (
    _chi2_statistic,
)
from vfairness.evaluation.vfairness_metrics._statistics import (
    apply_multiple_testing_correction as _apply_multiple_testing_correction,
)
from vfairness.evaluation.vfairness_metrics._statistics import (
    debiased_between_group_spread as _debiased_between_group_spread,
)
from vfairness.evaluation.vfairness_metrics._statistics import (
    fisher_mid_p as _fisher_mid_p,
)
from vfairness.evaluation.vfairness_metrics._statistics import (
    katz_ratio_ci as _katz_ratio_ci,
)
from vfairness.evaluation.vfairness_metrics._statistics import (
    monte_carlo_chi2_pvalue as _monte_carlo_chi2_pvalue,
)
from vfairness.evaluation.vfairness_metrics._statistics import (
    newcombe_difference_ci as _newcombe_difference_ci,
)
from vfairness.evaluation.vfairness_metrics._statistics import (
    proportion_z_test as _proportion_z_test,
)
from vfairness.evaluation.vfairness_metrics._statistics import (
    stratified_bootstrap_ci as _stratified_bootstrap_ci,
)
from vfairness.evaluation.vfairness_metrics._statistics import (
    welch_mean_difference_ci as _welch_mean_difference_ci,
)
from vfairness.evaluation.vfairness_metrics._statistics import (
    wilson_score_interval as _wilson_score_interval,
)
from vfairness.evaluation.vfairness_metrics._validation import _check_option
from vfairness.exceptions import ConfigurationError


class DisparityType(Enum):
    """Types of statistical disparities."""

    OUTCOME = "outcome"  # Differences in outcome rates
    DISTRIBUTION = "distribution"  # Differences in feature distributions
    QUALITY = "quality"  # Differences in data quality (missing, errors)
    INTERSECTIONAL = "intersectional"  # Intersectional disparities


class SignificanceLevel(Enum):
    """Significance levels for statistical tests.

    The bands are fractions of the caller's alpha (alpha / 50, alpha / 5,
    alpha), which at the default alpha of 0.05 are the familiar 0.001, 0.01
    and 0.05. After a correction they grade the ADJUSTED p-value.
    """

    HIGHLY_SIGNIFICANT = "highly_significant"  # p < alpha / 50
    SIGNIFICANT = "significant"  # p < alpha / 5
    MARGINALLY_SIGNIFICANT = "marginally_significant"  # p < alpha
    NOT_SIGNIFICANT = "not_significant"  # p >= alpha
    # Three states, not two. A test that could not run (a constant column
    # makes ttest_ind return NaN) is NOT the same claim as "tested, no
    # disparity". It used to be graded NOT_SIGNIFICANT, because every
    # comparison against NaN is False and the final `else` caught it, and it
    # then took a full slot in the multiple-comparison family size.
    NOT_TESTABLE = "not_testable"  # the test could not be computed


class EffectSizeInterpretation(Enum):
    """Interpretation of effect sizes."""

    NEGLIGIBLE = "negligible"  # |d| < 0.2
    SMALL = "small"  # 0.2 <= |d| < 0.5
    MEDIUM = "medium"  # 0.5 <= |d| < 0.8
    LARGE = "large"  # |d| >= 0.8
    # Three states, not two, for the MAGNITUDE as well as for the test. A
    # standardised effect size needs a scale to standardise BY, and when every
    # group is constant there is none: Cohen's d divides by a pooled SD of
    # zero, eta-squared by a total sum of squares of zero. Both used to answer
    # 0.0, which is the band NEGLIGIBLE, so a total 0.90-vs-0.10 separation
    # was graded "negligible" and the recommendation downgraded to "may not
    # require immediate intervention" while disparity_magnitude=0.8 sat in the
    # same object unread. UNMEASURED is not SMALL.
    NOT_MEASURABLE = "not_measurable"  # no effect size could be computed


@dataclass
class StatisticalDisparityResult:
    """
    Result of statistical disparity analysis.

    Attributes:
        feature: Feature or outcome being analyzed
        protected_attribute: Protected attribute used for grouping
        disparity_type: Type of disparity detected
        test_name: Name of statistical test used
        test_statistic: Test statistic value
        pvalue: P-value from statistical test (before any correction)
        significance: Significance level interpretation, of the adjusted
            p-value once a correction has run
        effect_size: Estimated effect size
        effect_size_type: Type of effect size (Cohen's d, Cramér's V, etc.)
        effect_interpretation: Interpretation of effect size magnitude
        confidence_interval: Interval for the difference of the compared group
            from the reference group (two groups), signed group minus reference
        group_statistics: Per-group summary statistics; each group other than
            the reference also carries ``difference_vs_reference`` with its
            interval and, for rates, ``ratio_vs_reference`` with its interval
        privileged_group: Group with more favorable outcome/value, or None when
            which outcome is favourable could not be determined
        disadvantaged_group: Group with less favorable outcome/value, or None for
            the same reason
        positive_class_used: Outcome label the positive_rate is a rate of
        direction_not_determined_reason: Why the two group fields are None
        disparity_magnitude: Largest absolute difference of a group from the
            reference group
        sample_sizes: Sample sizes per group
        recommendations: Suggested actions
        direction_basis: ``"declared"`` when the caller named the favourable
            outcome, ``"assumed: 1 is favourable"`` (or the recognised label)
            when it was read from the labels, None when it was not determined
        reference_group: The group every difference is taken against
        reference_basis: Why that group: ``"declared"``, ``"most favourable
            group"`` or ``"largest group"``
        adjusted_pvalue: The p-value after the multiple-comparison correction
        correction_method: The correction applied (``benjamini_hochberg``,
            ``bonferroni`` or ``none``)
        family_size: How many tests the correction counted
        family: Which family it was corrected in
        interval_method: How ``confidence_interval`` was computed
        effect_size_ci: Interval for ``effect_size``
        effect_size_ci_method: How that interval was computed
        secondary_tests: Tests reported beside the main one, outside the
            correction family (Mann-Whitney U beside Welch's t-test)
        not_testable_reason: Why no test result exists, when it does not
        spread: For more than two groups, the spread of the group rates with
            the debiased between-group standard deviation beside max minus min
        n_unknown: Rows whose outcome is recorded but whose group is not (an
            absent value or an absence spelling such as 'None'); they leave the
            test
        missing_demographic_bounds: For a binary outcome with unknown-group
            rows, each group's selection rate and impact ratio with those rows
            allocated in the least and the most favourable way (see
            :func:`missing_demographic_bounds`)
        shortfall: For a selection-type outcome, the number of favourable
            decisions the worst-placed group is short of the reference group's
            rate, ``(rate_reference - rate_group) * n_group``
        shortfall_ci: Interval for ``shortfall`` (the Newcombe interval of the
            rate difference, scaled by the group's size)
        affected_share: The worst-placed group's share of the rows times its
            rate gap (Kearns et al.'s alpha times beta)
        ranking_rationale: Why the result sits where it does in the ranking
        measured_in: What the tested column holds (G-27): ``"recorded
            labels"``, ``"model decisions"``, ``"model scores"`` or ``"input
            data"``. Set by ``BiasDetector``, which knows the columns' roles;
            None from a direct call, which does not
        measured_in_basis: ``"declared"`` when the role was declared, or
            ``"assumed: outcome_column read as recorded labels"``
        conditional_readings: With ``BiasDetector(legitimate_factors=...)``,
            the same gap read within each declared legitimate factor (G-19),
            always beside the marginal result above and never in its place;
            None when no factor was declared
        excluded_cells: For an intersectional result, the cells below
            ``min_group_size`` that were left out of the test, each with its
            ``cell``, ``levels``, ``n`` and ``reason`` (G-04). An empty list
            means none was left out; None on a result that is not
            intersectional
        fragility: For an outcome finding in ``BiasDetector.full_audit``, how
            much group-wise label error or how many unobserved favourable cases
            would overturn it (G-15, see ``finding_fragility``); None elsewhere
        groups_below_minimum: For a single-attribute comparison, the groups
            below ``min_group_size`` that were left out of the test, each with
            its ``group``, ``n`` and ``reason``. An empty list means none was
            left out; None on a result that does not record it
    """

    feature: str
    protected_attribute: str
    disparity_type: DisparityType
    test_name: str
    test_statistic: float
    pvalue: float
    significance: SignificanceLevel
    effect_size: float
    effect_size_type: str
    effect_interpretation: EffectSizeInterpretation
    confidence_interval: Tuple[Optional[float], Optional[float]]
    group_statistics: Dict[str, Dict[str, Any]]
    # OPTIONAL BECAUSE THE DIRECTION IS NOT ALWAYS DETERMINABLE. For a binary
    # outcome whose labels are in neither truthy whitelist, which of the two
    # labels is the FAVOURABLE one cannot be read off the data, and guessing it
    # does not fail closed: it INVERTS the finding and names the favoured group
    # as the victim. None here means could-not-check, and
    # direction_not_determined_reason says so in words.
    privileged_group: Optional[str]
    disadvantaged_group: Optional[str]
    disparity_magnitude: float
    sample_sizes: Dict[str, int]
    recommendations: List[str]
    #: The label the reported positive_rate is a rate OF, so a reader can settle
    #: the direction themselves even when this code will not assert it.
    positive_class_used: Optional[str] = None
    #: Why privileged_group and disadvantaged_group are None. Present only then.
    direction_not_determined_reason: Optional[str] = None
    direction_basis: Optional[str] = None
    reference_group: Optional[str] = None
    reference_basis: Optional[str] = None
    adjusted_pvalue: Optional[float] = None
    correction_method: Optional[str] = None
    family_size: Optional[int] = None
    family: Optional[str] = None
    interval_method: Optional[str] = None
    effect_size_ci: Optional[Tuple[Optional[float], Optional[float]]] = None
    effect_size_ci_method: Optional[str] = None
    secondary_tests: Optional[List[Dict[str, Any]]] = None
    not_testable_reason: Optional[str] = None
    spread: Optional[Dict[str, Any]] = None
    n_unknown: Optional[int] = None
    missing_demographic_bounds: Optional[Dict[str, Any]] = None
    shortfall: Optional[float] = None
    shortfall_ci: Optional[Tuple[float, float]] = None
    affected_share: Optional[float] = None
    ranking_rationale: Optional[str] = None
    measured_in: Optional[str] = None
    measured_in_basis: Optional[str] = None
    conditional_readings: Optional[List[Dict[str, Any]]] = None
    design: Optional[Dict[str, Any]] = None

    excluded_cells: Optional[List[Dict[str, Any]]] = None
    fragility: Optional[Dict[str, Any]] = None
    # The single-attribute twin of excluded_cells. A group dropped by the size
    # floor used to leave only a UserWarning behind, so a clean test over the
    # remaining groups read as a clean attribute; see _test_disparity.
    groups_below_minimum: Optional[List[Dict[str, Any]]] = None

    @_json_boundary
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "feature": self.feature,
            "protected_attribute": self.protected_attribute,
            "disparity_type": self.disparity_type.value,
            "test_name": self.test_name,
            "test_statistic": self.test_statistic,
            "pvalue": self.pvalue,
            "adjusted_pvalue": self.adjusted_pvalue,
            "correction_method": self.correction_method,
            "family_size": self.family_size,
            "family": self.family,
            "significance": self.significance.value,
            "effect_size": self.effect_size,
            "effect_size_type": self.effect_size_type,
            "effect_size_ci": self.effect_size_ci,
            "effect_size_ci_method": self.effect_size_ci_method,
            "effect_interpretation": self.effect_interpretation.value,
            "confidence_interval": self.confidence_interval,
            "interval_method": self.interval_method,
            "group_statistics": self.group_statistics,
            "privileged_group": self.privileged_group,
            "disadvantaged_group": self.disadvantaged_group,
            "positive_class_used": self.positive_class_used,
            "direction_basis": self.direction_basis,
            "direction_not_determined_reason": self.direction_not_determined_reason,
            "reference_group": self.reference_group,
            "reference_basis": self.reference_basis,
            "disparity_magnitude": self.disparity_magnitude,
            "spread": self.spread,
            "n_unknown": self.n_unknown,
            "missing_demographic_bounds": self.missing_demographic_bounds,
            "shortfall": self.shortfall,
            "shortfall_ci": self.shortfall_ci,
            "affected_share": self.affected_share,
            "ranking_rationale": self.ranking_rationale,
            "measured_in": self.measured_in,
            "measured_in_basis": self.measured_in_basis,
            "conditional_readings": self.conditional_readings,
            "design": self.design,
            "excluded_cells": self.excluded_cells,
            "groups_below_minimum": self.groups_below_minimum,
            "fragility": self.fragility,
            "sample_sizes": self.sample_sizes,
            "secondary_tests": self.secondary_tests,
            "not_testable_reason": self.not_testable_reason,
            "recommendations": self.recommendations,
        }


# Significance verdicts that are NOT a reportable disparity. NOT_TESTABLE
# belongs here for the opposite reason to NOT_SIGNIFICANT: it is not a clean
# result, it is no result at all, and it is disclosed by its own warning
# rather than published as a finding.
_NON_FINDING_SIGNIFICANCE = frozenset(
    {SignificanceLevel.NOT_SIGNIFICANT, SignificanceLevel.NOT_TESTABLE}
)

# Budgets for AUTO-DETECTED columns. These are deliberately kept -- running a
# test per column on a 500-column frame inflates the multiple-comparison
# family size, and Benjamini-Hochberg then HIDES real findings -- but a
# budget that is not disclosed is indistinguishable from a clean result.
# Measured 2026-09-10: with 35 innocuous columns whose names contain a "y"
# and the real outcome last in column order, analyze_statistical_disparities
# reported 0 disparities, while passing outcome_columns=['approved']
# explicitly found the same data's 85%-vs-15% approval gap at p=5.9e-60.
_MAX_AUTO_OUTCOME_COLUMNS = 10
_MAX_AUTO_FEATURE_COLUMNS = 20

#: Correction methods ``analyze_statistical_disparities`` accepts, and the name
#: each one is reported under. ``None`` and ``"none"`` run no correction and
#: still record the family.
_CORRECTION_NAMES: Dict[str, str] = {
    "fdr_bh": "benjamini_hochberg",
    "fdr": "benjamini_hochberg",
    "benjamini_hochberg": "benjamini_hochberg",
    "bonferroni": "bonferroni",
    "none": "none",
}

#: Resamples behind an effect-size interval, and the Monte Carlo permutations
#: behind a sparse table's p-value. 999 and 1999 put the p-value's resolution at
#: 1/2000, well below any alpha a caller would use.
_EFFECT_BOOTSTRAP = 499
_CRAMERS_V_BOOTSTRAP = 999
_MONTE_CARLO_PERMUTATIONS = 1999

#: The statuses a test-ledger row can carry.
_LEDGER_STATUSES = ("finding", "clean", "not_testable", "below_minimum_size", "failed")


def _resolve_correction_method(method: Optional[str]) -> str:
    """The reported name of a correction method, or ConfigurationError.

    An unknown name used to run no correction at all and report the raw
    p-values as though they had been corrected.
    """
    if method is None:
        return "none"
    _check_option(
        str(method),
        name="correction_method",
        allowed=tuple(_CORRECTION_NAMES),
    )
    return _CORRECTION_NAMES[str(method)]


@dataclass
class _Options:
    """What the caller declared, carried to every test of one analysis."""

    alpha: float = 0.05
    favourable_values: Optional[Dict[str, Any]] = None
    higher_is_favourable: Optional[Dict[str, bool]] = None
    reference_groups: Optional[Dict[str, Any]] = None
    random_state: Optional[int] = 0
    rng: Any = field(default=None, repr=False)

    def generator(self) -> np.random.Generator:
        if self.rng is None:
            self.rng = np.random.default_rng(self.random_state)
        return self.rng


def _new_attempt(
    attempts: Optional[List[Dict[str, Any]]], subject: str, outcome: str, kind: str
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "subject": str(subject),
        "outcome": str(outcome),
        "kind": kind,
        "test": None,
        "n_per_group": {},
        "status": None,
        "reason": None,
        "family": None,
        "family_size": None,
        "pvalue": None,
        "adjusted_pvalue": None,
        "_result": None,
    }
    if attempts is not None:
        attempts.append(row)
    return row


def _finalise_ledger(attempts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Turn the attempts into ledger rows, each with its final status."""
    rows: List[Dict[str, Any]] = []
    for a in attempts:
        r = a.get("_result")
        row = {k: v for k, v in a.items() if k != "_result"}
        if r is not None:
            row["test"] = r.test_name
            row["n_per_group"] = row.get("n_per_group") or dict(r.sample_sizes)
            row["family"] = r.family
            row["family_size"] = r.family_size
            row["pvalue"] = r.pvalue if np.isfinite(r.pvalue) else None
            row["adjusted_pvalue"] = r.adjusted_pvalue
            if row.get("status") == "failed":
                pass
            elif r.significance is SignificanceLevel.NOT_TESTABLE:
                row["status"] = "not_testable"
                row["reason"] = (
                    row.get("reason")
                    or r.not_testable_reason
                    or ("the test statistic was not finite")
                )
            elif r.significance in _NON_FINDING_SIGNIFICANCE:
                row["status"] = "clean"
            else:
                row["status"] = "finding"
        elif row.get("status") is None:
            row["status"] = "not_testable"
            row["reason"] = row.get("reason") or "no test could be run"
        rows.append(row)
    return rows


def analyze_statistical_disparities(
    df: pd.DataFrame,
    protected_attributes: List[str],
    outcome_columns: Optional[List[str]] = None,
    feature_columns: Optional[List[str]] = None,
    *,
    significance_level: float = 0.05,
    min_group_size: int = 30,
    include_quality_analysis: bool = True,
    include_intersectional: bool = True,
    correction_method: Optional[str] = "fdr_bh",
    favourable_values: Optional[Dict[str, Any]] = None,
    higher_is_favourable: Optional[Dict[str, bool]] = None,
    reference_groups: Optional[Dict[str, Any]] = None,
    test_ledger: Optional[List[Dict[str, Any]]] = None,
    random_state: Optional[int] = 0,
    weight_column: Optional[str] = None,
    cluster_column: Optional[str] = None,
) -> List[StatisticalDisparityResult]:
    """
    Comprehensive statistical disparity analysis across protected attributes.

    Performs hypothesis tests to identify statistically significant differences
    between demographic groups in outcomes, features, and data quality.

    Args:
        df: DataFrame to analyze
        protected_attributes: List of protected attribute column names
        outcome_columns: Columns representing outcomes to test (auto-detected if None)
        feature_columns: Columns representing features to test (auto-detected if None)
        significance_level: Alpha level for hypothesis tests; the significance
            bands are fractions of it
        min_group_size: Minimum group size for reliable testing
        include_quality_analysis: Whether to analyze data quality disparities
        include_intersectional: Whether to include intersectional analysis
        correction_method: Multiple comparison correction over every test this
            call runs ('fdr_bh', 'bonferroni', 'none' or None). Anything else
            raises ConfigurationError.
        favourable_values: Per outcome column, the favourable label (for
            example ``{"default": 0}`` when 1 marks a default). Decides which
            group is privileged; without it a recognised label is used and the
            result's ``direction_basis`` says it was assumed.
        higher_is_favourable: Per continuous column, whether a higher value is
            the favourable one. Without it the direction of a continuous
            column is withheld.
        reference_groups: Per protected attribute, the group every difference
            is taken against. Without it the most favourable group is used when
            the direction is known, and the largest group otherwise.
        test_ledger: A list to append one row per attempted comparison to
            (subject, outcome, test, n_per_group, status, reason, family,
            family_size). Status is one of ``finding``, ``clean``,
            ``not_testable``, ``below_minimum_size`` or ``failed``.
        random_state: Seed for the bootstrap intervals and Monte Carlo
            p-values, so a rerun gives the same numbers.
        weight_column: A column of nonnegative row weights (how many people a
            row stands for). Two-valued outcome rates become weighted (Hajek)
            estimates (G-06).
        cluster_column: A column naming clusters of rows that are not
            independent (several decisions per person or branch). With either
            column, two-valued outcome results carry design-based rates, Kish
            effective sizes, cluster-robust intervals and an adjusted Wald
            test, with the row-based values kept under ``design["rows"]``;
            every other result says in ``design`` that it is row-based. Both
            columns are never tested themselves.

    Returns:
        List of StatisticalDisparityResult objects for significant disparities

    Raises:
        ConfigurationError: for an unknown correction method or an alpha
            outside (0, 1).

    Example:
        >>> results = analyze_statistical_disparities(
        ...     df,
        ...     protected_attributes=['gender', 'race'],
        ...     outcome_columns=['approved', 'score'],
        ... )
        >>> for r in results:
        ...     print(f"{r.feature} by {r.protected_attribute}:")
        ...     print(f"  Effect: {r.effect_size:.3f} ({r.effect_interpretation.value})")
        ...     print(f"  P-value: {r.pvalue:.4f}")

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

    Ledger row: analyze_statistical_disparities. See docs/BETA_GO_LIVE_PLAN.md for
    the batch definitions.
    (end Beta Go-Live proof status)
    """
    correction_name = _resolve_correction_method(correction_method)
    alpha = float(significance_level)
    if not (0.0 < alpha < 1.0):
        raise ConfigurationError(
            f"analyze_statistical_disparities: significance_level={significance_level!r} "
            "must lie strictly between 0 and 1"
        )
    opts = _Options(
        alpha=alpha,
        favourable_values=dict(favourable_values or {}),
        higher_is_favourable=dict(higher_is_favourable or {}),
        reference_groups=dict(reference_groups or {}),
        random_state=random_state,
    )

    design_cols = [c for c in (weight_column, cluster_column) if c is not None]
    for c in design_cols:
        if c not in df.columns:
            raise ConfigurationError(
                f"analyze_statistical_disparities: {c!r} (weight or cluster column) is not "
                "a column of the frame"
            )
    if design_cols:
        protected_attributes = [a for a in protected_attributes if a not in design_cols]
        if outcome_columns is not None:
            outcome_columns = [c for c in outcome_columns if c not in design_cols]
        if feature_columns is not None:
            feature_columns = [c for c in feature_columns if c not in design_cols]

    results = []
    attempts: List[Dict[str, Any]] = []
    not_tested: List[str] = []
    # Comparisons that lost a group to min_group_size. Collected rather than
    # dropped, because [] was doing double duty for "tested and clean" and
    # "never tested at all".
    undersized: List[str] = []

    if outcome_columns is None:
        detected = [
            c for c in _detect_outcome_columns(df, protected_attributes) if c not in design_cols
        ]
        outcome_columns = detected[:_MAX_AUTO_OUTCOME_COLUMNS]
        not_tested.extend(detected[_MAX_AUTO_OUTCOME_COLUMNS:])
    if feature_columns is None:
        detected_f = [
            c
            for c in _detect_feature_columns(df, protected_attributes, outcome_columns)
            if c not in design_cols
        ]
        feature_columns = detected_f[:_MAX_AUTO_FEATURE_COLUMNS]
        not_tested.extend(detected_f[_MAX_AUTO_FEATURE_COLUMNS:])

    for attr in protected_attributes:
        if attr not in df.columns:
            continue

        for column, dtype in [(c, DisparityType.OUTCOME) for c in outcome_columns] + [
            (c, DisparityType.DISTRIBUTION) for c in feature_columns
        ]:
            if column not in df.columns or column == attr:
                continue
            row = _new_attempt(attempts, attr, column, dtype.value)
            result = _test_disparity(
                df,
                column,
                attr,
                disparity_type=dtype,
                min_group_size=min_group_size,
                excluded=undersized,
                options=opts,
                attempt=row,
            )
            row["_result"] = result
            if result:
                results.append(result)

        if include_quality_analysis:
            quality_results = _analyze_quality_disparities(
                df, attr, min_group_size=min_group_size, options=opts, attempts=attempts
            )
            results.extend(quality_results)
            # The protected attribute's OWN missingness, by outcome (G-17):
            # those rows leave every test above, so a group that goes
            # unrecorded more often under one outcome is hidden from all of them.
            for outcome in outcome_columns:
                if outcome in df.columns and outcome != attr:
                    by_outcome = _attribute_missingness_by_outcome(
                        df, attr, outcome, options=opts, attempts=attempts
                    )
                    if by_outcome is not None:
                        results.append(by_outcome)

    if include_intersectional and len(protected_attributes) >= 2:
        for combo in combinations(protected_attributes, 2):
            if not all(a in df.columns for a in combo):
                continue

            for outcome in outcome_columns[:3]:  # Limit for performance
                if outcome not in df.columns:
                    continue

                inter_results = _analyze_intersectional_disparities(
                    df,
                    outcome,
                    list(combo),
                    min_group_size=min_group_size,
                    options=opts,
                    attempts=attempts,
                    excluded=undersized,
                )
                results.extend(inter_results)

    if design_cols:
        # G-06: the declared design, before the correction reads the p-values.
        from ...evaluation.vfairness_metrics.weighting import _apply_design_to_disparity

        weights = None if weight_column is None else df[weight_column].to_numpy(dtype=float)
        clusters = None if cluster_column is None else df[cluster_column]
        for r in results:
            if r.disparity_type is DisparityType.OUTCOME:
                _apply_design_to_disparity(
                    r,
                    df,
                    weights,
                    clusters,
                    alpha=alpha,
                    weight_column=weight_column,
                    cluster_column=cluster_column,
                )
            else:
                r.design = {
                    "applied": False,
                    "reason": "the declared weights and clusters are applied to two-valued "
                    "outcomes only; this result is row-based",
                }

    if results:
        results = _apply_correction(
            results, correction_name, alpha, family="analyze_statistical_disparities"
        )

    if test_ledger is not None:
        test_ledger.extend(_finalise_ledger(attempts))

    significant_results = [r for r in results if r.significance not in _NON_FINDING_SIGNIFICANCE]
    # RANKED BY PRACTICAL SIGNIFICANCE (G-50), not by p-value: a tiny p on a
    # huge sample says the gap is real, not that it is large. See
    # _practical_rank_key; an unmeasured magnitude ranks last.
    significant_results.sort(key=_practical_rank_key)
    for r in significant_results:
        r.ranking_rationale = _ranking_rationale(r)

    # Disclose what was NOT tested, so an empty list is distinguishable from
    # "tested and clean". Both of these silently deleted real findings.
    if not_tested:
        shown = ", ".join(not_tested[:10])
        more = "" if len(not_tested) <= 10 else f" (and {len(not_tested) - 10} more)"
        warnings.warn(
            f"analyze_statistical_disparities auto-detected more columns than it "
            f"tests: {len(not_tested)} column(s) were NOT TESTED and cannot be "
            f"reported as clean: {shown}{more}. The caps "
            f"({_MAX_AUTO_OUTCOME_COLUMNS} outcomes, {_MAX_AUTO_FEATURE_COLUMNS} "
            f"features) keep the multiple-comparison family small; pass "
            f"outcome_columns=/feature_columns= explicitly to test the columns "
            f"you care about.",
            UserWarning,
            stacklevel=2,
        )
    if undersized:
        shown = "; ".join(undersized[:10])
        more = "" if len(undersized) <= 10 else f" (and {len(undersized) - 10} more)"
        warnings.warn(
            f"analyze_statistical_disparities excluded {len(undersized)} comparison(s) "
            f"from testing because a group held fewer than min_group_size="
            f"{min_group_size} rows: {shown}{more}. Those groups were NOT TESTED and "
            f"their absence from the returned list is NOT evidence that they are free "
            f"of disparity. Lower min_group_size to test them, at correspondingly "
            f"lower statistical power.",
            UserWarning,
            stacklevel=2,
        )

    n_unmeasured = sum(
        1 for r in results if r.effect_interpretation is EffectSizeInterpretation.NOT_MEASURABLE
    )
    if n_unmeasured:
        warnings.warn(
            f"{n_unmeasured} of {len(results)} comparison(s) have an UNMEASURED effect "
            f"size (effect_size is NaN, effect_interpretation is not_measurable): every "
            f"group was constant, so there is no within-group spread to standardise the "
            f"difference by. This is not a small effect and must not be read as one; the "
            f"raw gap is on disparity_magnitude and group_statistics.",
            UserWarning,
            stacklevel=2,
        )

    n_untestable = sum(1 for r in results if r.significance is SignificanceLevel.NOT_TESTABLE)
    if n_untestable:
        warnings.warn(
            f"{n_untestable} of {len(results)} comparison(s) could not be tested "
            f"(a non-finite test statistic, e.g. a constant column, or a test that "
            f"failed; each carries not_testable_reason or a test-ledger row). They are "
            f"reported as not_testable, are excluded from the multiple-comparison "
            f"family size, and are NOT evidence of an absence of disparity.",
            UserWarning,
            stacklevel=2,
        )

    return significant_results


def _not_testable_result(
    feature: str,
    protected_attr: str,
    disparity_type: DisparityType,
    reason: str,
    sample_sizes: Dict[str, int],
    test_name: str = "not run",
) -> StatisticalDisparityResult:
    """A result that says no test result exists, and why. Never a clean one."""
    return StatisticalDisparityResult(
        feature=feature,
        protected_attribute=protected_attr,
        disparity_type=disparity_type,
        test_name=test_name,
        test_statistic=float("nan"),
        pvalue=float("nan"),
        significance=SignificanceLevel.NOT_TESTABLE,
        effect_size=float("nan"),
        effect_size_type="not measured",
        effect_interpretation=EffectSizeInterpretation.NOT_MEASURABLE,
        confidence_interval=(None, None),
        group_statistics={},
        privileged_group=None,
        disadvantaged_group=None,
        disparity_magnitude=float("nan"),
        sample_sizes=dict(sample_sizes),
        recommendations=[
            f"This comparison could not be tested: {reason}. It is a could-not-check, "
            "not evidence that the groups are treated alike."
        ],
        direction_not_determined_reason="no test result exists for this comparison",
        not_testable_reason=reason,
    )


def _test_disparity(
    df: pd.DataFrame,
    target_column: str,
    protected_attr: str,
    *,
    disparity_type: DisparityType,
    min_group_size: int,
    excluded: Optional[List[str]] = None,
    options: Optional[_Options] = None,
    attempt: Optional[Dict[str, Any]] = None,
) -> Optional[StatisticalDisparityResult]:
    """Test for disparity in a single column across protected groups.

    *excluded*, when given, is appended to with one line per comparison that
    lost a group to ``min_group_size``. Returning a bare ``None`` made "no
    test was run" indistinguishable from "tested and clean": measured
    2026-09-11, 200 majority rows all approved against 25 minority rows all
    rejected returned ``[]`` with no warning, and so did a genuinely clean
    100-vs-100 frame at 50%/50% -- the two return values were identical. The
    same excluded frame at ``min_group_size=10`` reports the gap at
    p=9.7e-34. The caller turns this list into a UserWarning, which is how
    this module already discloses its other untested comparisons.

    *attempt*, when given, is the test-ledger row for this comparison. ``None``
    is still returned when fewer than two groups are testable, and the row then
    says why (``below_minimum_size`` or ``not_testable``). A test that RAISES no
    longer vanishes: it returns a NOT_TESTABLE result naming the exception, the
    row is marked ``failed`` and a warning says so.
    """
    opts = options or _Options()
    rec: Dict[str, Any] = attempt if attempt is not None else {}
    sample_sizes: Dict[str, int] = {}
    try:
        groups = df.groupby(protected_attr)[target_column]
        group_data = {}
        dropped: List[str] = []
        all_sizes: Dict[str, int] = {}
        below: List[Dict[str, Any]] = []

        for name, group in groups:
            data = group.dropna()
            all_sizes[str(name)] = len(data)
            if len(data) >= min_group_size:
                group_data[str(name)] = data
                sample_sizes[str(name)] = len(data)
            else:
                dropped.append(f"{name!s} (n={len(data)})")
                below.append(
                    {
                        "group": str(name),
                        "n": int(len(data)),
                        "reason": f"{len(data)} row(s) observed, below "
                        f"min_group_size={min_group_size}: not tested",
                    }
                )
        rec["n_per_group"] = dict(all_sizes)
        # RECORDED, not only warned. A group the floor drops leaves the test, and
        # the ledger row then read "clean" with nothing saying the comparison
        # ran without it: measured on a full_audit where 200 + 200 rows at a 50%
        # rate sat beside 8 rows that were never favourable, the row said clean,
        # the report said "No critical bias issues detected" and the audit
        # canvas drew OVERALL RISK 0% MINIMAL. The warning is gone by the time
        # anyone reads the report; this list travels with it.
        rec["groups_below_minimum"] = list(below)

        if dropped and excluded is not None:
            kept = len(group_data)
            excluded.append(
                f"'{target_column}' by '{protected_attr}': "
                + ", ".join(dropped)
                + (
                    ": fewer than 2 groups remained, so NO test was run for this column"
                    if kept < 2
                    else f": excluded; the test ran on the {kept} remaining group(s) only"
                )
            )

        if len(group_data) < 2:
            if len(all_sizes) < 2:
                rec["status"] = "not_testable"
                rec["reason"] = (
                    f"'{protected_attr}' holds {len(all_sizes)} group(s) with a recorded "
                    f"'{target_column}', and a comparison needs two"
                )
            else:
                rec["status"] = "below_minimum_size"
                rec["reason"] = (
                    f"fewer than two groups hold min_group_size={min_group_size} rows: "
                    + ", ".join(dropped)
                )
            return None

        target_series = df[target_column].dropna()

        try:
            is_numeric = np.issubdtype(target_series.dtype, np.number)
        except (TypeError, AttributeError):
            is_numeric = False

        is_binary = target_series.nunique() == 2

        # A DECLARED favourable value for a text outcome with more than two
        # classes codes it to favourable against everything else, through the
        # one coding rule Pulse uses, so "admit" / "waitlist" / "reject" with
        # "admit" declared is tested as an admission rate instead of being
        # reported as a directionless association.
        favourable_map = opts.favourable_values
        coded_from: Optional[Any] = None
        declared, fav = _favourable_value_for(opts.favourable_values, target_column)
        if declared and not is_numeric and target_series.nunique() > 2:
            coded, _record, refusal = _code_decision_column(
                df[target_column],
                str(target_column),
                {"decision_labels": {"favourable_values": {str(target_column): fav}}},
                "positive_favorable",
                who="analyze_statistical_disparities",
            )
            if coded is not None:
                df = df.copy()
                df[target_column] = coded
                favourable_map = {**(opts.favourable_values or {}), target_column: 1}
                coded_from = fav
                is_numeric, is_binary = True, True
            elif refusal:
                warnings.warn(
                    f"analyze_statistical_disparities: {refusal}", UserWarning, stacklevel=3
                )

        if is_numeric and not is_binary:
            result = _test_continuous_disparity(
                group_data,
                target_column,
                protected_attr,
                disparity_type,
                sample_sizes,
                options=opts,
            )
        else:
            result = _test_categorical_disparity(
                df,
                target_column,
                protected_attr,
                disparity_type,
                sample_sizes,
                min_group_size,
                options=opts,
                favourable_values=favourable_map,
            )
        if coded_from is not None and result is not None:
            result.positive_class_used = str(coded_from)
        if result is not None:
            result.groups_below_minimum = list(below)
            rec["test"] = result.test_name
            # G-09: the rows that carry an outcome but no group leave the test,
            # and are now counted instead of dropped without a number.
            unknown = _unknown_group_mask(df[protected_attr]) & df[target_column].notna()
            result.n_unknown = int(unknown.sum())
            if (
                result.n_unknown
                and result.direction_basis
                and result.positive_class_used is not None
                and protected_attr != "_intersect"
                and coded_from is None
            ):
                result.missing_demographic_bounds = missing_demographic_bounds(
                    df,
                    target_column,
                    protected_attr,
                    favourable=result.positive_class_used,
                    reference=result.reference_group,
                    _warn=False,
                )
        return result

    except Exception as exc:  # noqa: BLE001
        reason = f"the test raised {type(exc).__name__}: {exc}"
        rec["status"] = "failed"
        rec["reason"] = reason
        _warn_not_assessed(
            "analyze_statistical_disparities",
            measured=0,
            total=1,
            unit=f"comparison(s) of '{target_column}' across '{protected_attr}' completed",
            requirement=reason,
            reporting="significance='not_testable' with not_testable_reason and a "
            "'failed' test-ledger row",
            instead_of="dropping the comparison without a trace",
        )
        return _not_testable_result(
            target_column, protected_attr, disparity_type, reason, sample_sizes
        )


def _continuous_direction(
    column: str, disparity_type: DisparityType, opts: _Options
) -> Tuple[Optional[bool], Optional[str], Optional[str]]:
    """``(higher_is_favourable, basis, reason)`` for a continuous column."""
    declared, value = _favourable_value_for(opts.higher_is_favourable, column)
    # ONLY A TRUTH VALUE DECLARES A DIRECTION. This was bool(value), so the text
    # "False" (a declaration read from a CSV) declared higher-is-favourable and
    # named the opposite group privileged (2026-11-29).
    if declared and not (
        isinstance(value, (bool, np.bool_))
        or (isinstance(value, (int, float, np.number)) and value in (0, 1))
    ):
        return (
            None,
            None,
            (
                f"higher_is_favourable[{column!r}] must be True or False, and "
                f"{value!r} ({type(value).__name__}) was passed, so no group is named "
                f"privileged or disadvantaged. The group means are in group_statistics."
            ),
        )
    if declared:
        return bool(value), DIRECTION_DECLARED, None
    what = "an outcome" if disparity_type is not DisparityType.DISTRIBUTION else "a feature"
    return (
        None,
        None,
        (
            f"'{column}' is {what} measured on a continuous scale and whether a higher "
            f"value is favourable was not declared, so no group is named privileged or "
            f"disadvantaged. The group means are in group_statistics. Pass "
            f"higher_is_favourable={{{column!r}: True}} (or False) to have this decided."
        ),
    )


def _choose_reference(
    protected_attr: str,
    names: List[str],
    sizes: Dict[str, int],
    opts: _Options,
    score: Optional[Dict[str, float]] = None,
    higher_better: Optional[bool] = None,
) -> Tuple[str, str]:
    """The group every difference is taken against, and why that one."""
    declared = (opts.reference_groups or {}).get(protected_attr)
    if declared is not None:
        want = _normalise_label(declared)
        for g in names:
            if _normalise_label(g) == want:
                return g, "declared"
        warnings.warn(
            f"analyze_statistical_disparities: the reference group declared for "
            f"'{protected_attr}', {declared!r}, is not among the groups tested "
            f"({', '.join(map(repr, names))}); the default reference is used instead.",
            UserWarning,
            stacklevel=4,
        )
    if score is not None and higher_better is not None:
        finite = [g for g in names if np.isfinite(score.get(g, float("nan")))]
        if finite:
            sign = 1.0 if higher_better else -1.0
            best = sorted(finite, key=lambda g: (-sign * score[g], -sizes.get(g, 0), g))[0]
            return best, "most favourable group"
    largest = sorted(names, key=lambda g: (-sizes.get(g, 0), g))[0]
    return largest, "largest group"


def _finite_or_none(value: Any) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _interval_or_none(lower: Any, upper: Any) -> Optional[Tuple[float, float]]:
    lo, hi = _finite_or_none(lower), _finite_or_none(upper)
    if lo is None or hi is None:
        return None
    return (lo, hi)


def _bootstrap_effect_ci(
    arrays: List[np.ndarray],
    statistic: Callable[[List[np.ndarray]], float],
    rng: np.random.Generator,
    confidence: float = 0.95,
) -> Tuple[Optional[Tuple[float, float]], Optional[str]]:
    """Stratified percentile bootstrap: each group is resampled within itself."""
    if any(len(a) < 2 for a in arrays):
        return None, None
    total = sum(len(a) for a in arrays)
    n_boot = _EFFECT_BOOTSTRAP if total <= 200_000 else 199
    draws = np.empty(n_boot)
    for b in range(n_boot):
        draws[b] = statistic([a[rng.integers(0, len(a), len(a))] for a in arrays])
    ok = draws[np.isfinite(draws)]
    method = f"stratified bootstrap, percentile, {n_boot} resamples within each group"
    if len(ok) < 0.9 * n_boot:
        return None, method + " (more than 10% of resamples undefined, no interval)"
    lo, hi = np.quantile(ok, [(1 - confidence) / 2, 1 - (1 - confidence) / 2])
    return (float(lo), float(hi)), method


def _mann_whitney(a: np.ndarray, b: np.ndarray, a_name: str, b_name: str) -> Dict[str, Any]:
    """Mann-Whitney U beside Welch's t-test, with the rank-biserial effect."""
    try:
        res = stats.mannwhitneyu(a, b, alternative="two-sided")
    except ValueError as exc:
        return {"test": "Mann-Whitney U", "status": "not_testable", "reason": str(exc)}
    u = float(res.statistic)
    n1, n2 = len(a), len(b)
    return {
        "test": "Mann-Whitney U",
        "statistic": u,
        "pvalue": float(res.pvalue),
        "effect_size": float(2.0 * u / (n1 * n2) - 1.0),
        "effect_size_type": "rank-biserial correlation",
        "orientation": f"positive when '{a_name}' tends to exceed '{b_name}'",
        "in_correction_family": False,
    }


def _test_continuous_disparity(
    group_data: Dict[str, pd.Series],
    target_column: str,
    protected_attr: str,
    disparity_type: DisparityType,
    sample_sizes: Dict[str, int],
    options: Optional[_Options] = None,
) -> StatisticalDisparityResult:
    """Test disparity for continuous variables.

    Two groups: Welch's t-test (unequal variances), the Welch interval for the
    difference of the compared group from the reference group, Cohen's d with a
    bootstrap interval, and a Mann-Whitney U test reported beside it. More
    groups: one-way ANOVA with eta-squared, and each group's Welch difference
    from the reference group in ``group_statistics``.

    Exceptions propagate to :func:`_test_disparity`, which records them.
    """
    opts = options or _Options()
    names = list(group_data.keys())
    values = {g: np.asarray(group_data[g].values, dtype=float) for g in names}

    group_statistics: Dict[str, Dict[str, Any]] = {}
    for name in names:
        v = values[name]
        group_statistics[name] = {
            "mean": float(np.mean(v)),
            "std": float(np.std(v)),
            "median": float(np.median(v)),
            "n": len(v),
        }
    means = {g: group_statistics[g]["mean"] for g in names}

    higher_better, basis, direction_reason = _continuous_direction(
        target_column, disparity_type, opts
    )
    reference, reference_basis = _choose_reference(
        protected_attr,
        names,
        sample_sizes,
        opts,
        score=means if higher_better is not None else None,
        higher_better=higher_better,
    )
    others = [g for g in names if g != reference]

    ci: Tuple[Optional[float], Optional[float]] = (None, None)
    interval_method: Optional[str] = None
    secondary: Optional[List[Dict[str, Any]]] = None
    if len(names) == 2:
        other = others[0]
        stat, pvalue = stats.ttest_ind(values[other], values[reference], equal_var=False)
        test_name = "Welch's t-test"
        effect_size = _cohens_d(values[other], values[reference])
        effect_type = "Cohen's d"
        es_ci, es_method = (
            _bootstrap_effect_ci(
                [values[other], values[reference]],
                lambda xs: _cohens_d(xs[0], xs[1]),
                opts.generator(),
            )
            if np.isfinite(effect_size)
            else (None, None)
        )
        secondary = [_mann_whitney(values[other], values[reference], other, reference)]
        interval_method = "welch (Welch-Satterthwaite degrees of freedom)"
    else:
        stat, pvalue = stats.f_oneway(*[values[g] for g in names])
        test_name = "One-way ANOVA"
        effect_size = _eta_squared([values[g] for g in names])
        effect_type = "Eta-squared"
        es_ci, es_method = (
            _bootstrap_effect_ci(
                [values[g] for g in names], lambda xs: _eta_squared(list(xs)), opts.generator()
            )
            if np.isfinite(effect_size)
            else (None, None)
        )

    for g in others:
        diff, lo, hi = _welch_mean_difference_ci(values[g], values[reference])
        group_statistics[g]["difference_vs_reference"] = _finite_or_none(diff)
        group_statistics[g]["difference_ci"] = _interval_or_none(lo, hi)
        if len(names) == 2:
            ci = (_finite_or_none(lo), _finite_or_none(hi))

    disparity_magnitude = max(abs(means[g] - means[reference]) for g in others)

    privileged: Optional[str]
    disadvantaged: Optional[str]
    if higher_better is None:
        privileged = disadvantaged = None
    else:
        ordered = sorted(names, key=lambda g: (means[g], g))
        best, worst = (ordered[-1], ordered[0]) if higher_better else (ordered[0], ordered[-1])
        privileged, disadvantaged = best, worst

    significance = _interpret_significance(pvalue, opts.alpha)
    effect_interpretation = _interpret_effect_size(abs(effect_size), effect_type)

    recommendations = _generate_disparity_recommendations(
        significance, effect_interpretation, disparity_type, privileged, disadvantaged
    )

    return StatisticalDisparityResult(
        feature=target_column,
        protected_attribute=protected_attr,
        disparity_type=disparity_type,
        test_name=test_name,
        test_statistic=float(stat),
        pvalue=float(pvalue),
        significance=significance,
        effect_size=float(effect_size),
        effect_size_type=effect_type,
        effect_interpretation=effect_interpretation,
        confidence_interval=ci,
        group_statistics=group_statistics,
        privileged_group=privileged,
        disadvantaged_group=disadvantaged,
        disparity_magnitude=float(disparity_magnitude),
        sample_sizes=sample_sizes,
        recommendations=recommendations,
        direction_not_determined_reason=direction_reason,
        direction_basis=basis,
        reference_group=reference,
        reference_basis=reference_basis,
        interval_method=interval_method,
        effect_size_ci=es_ci,
        effect_size_ci_method=es_method,
        secondary_tests=secondary,
    )


def _cramers_v_bootstrap_ci(
    table: np.ndarray, rng: np.random.Generator, confidence: float = 0.95
) -> Tuple[Optional[Tuple[float, float]], Optional[str]]:
    """Stratified bootstrap of the bias-corrected V: each row redrawn within itself."""
    rows, cols = table.shape
    n_g = table.sum(axis=1)
    n = int(n_g.sum())
    if (n_g < 2).any():
        return None, None
    probs = table / n_g[:, None]
    sims = np.stack(
        [rng.multinomial(int(n_g[i]), probs[i], size=_CRAMERS_V_BOOTSTRAP) for i in range(rows)],
        axis=1,
    )
    chi2s = _chi2_statistic(sims)
    draws = np.array([_bergsma_v_from_chi2(c, n, rows, cols)[0] for c in chi2s])
    ok = draws[np.isfinite(draws)]
    method = f"stratified bootstrap, percentile, {_CRAMERS_V_BOOTSTRAP} resamples within each group"
    if len(ok) < 0.9 * _CRAMERS_V_BOOTSTRAP:
        return None, method + " (more than 10% of resamples undefined, no interval)"
    lo, hi = np.quantile(ok, [(1 - confidence) / 2, 1 - (1 - confidence) / 2])
    return (float(lo), float(hi)), method


def _test_categorical_disparity(
    df: pd.DataFrame,
    target_column: str,
    protected_attr: str,
    disparity_type: DisparityType,
    sample_sizes: Dict[str, int],
    min_group_size: int,
    options: Optional[_Options] = None,
    favourable_values: Optional[Dict[str, Any]] = None,
) -> StatisticalDisparityResult:
    """Test disparity for categorical/binary variables.

    Test choice follows selection-testing practice (Collins and Morris 2008;
    Biddle and Morris 2011):

    * 2x2, every expected count at least 5: the two-proportion z-test, with
      ``test_statistic`` the signed z of the compared group against the
      reference group. It equals the uncorrected chi-squared test (z squared is
      chi-square); Yates' correction is not applied, because it makes the test
      conservative well below its nominal level.
    * 2x2 with an expected count below 5: Lancaster's mid-p Fisher test, with
      ``test_statistic`` the sample odds ratio.
    * larger tables: the uncorrected chi-squared test, or, when an expected
      count is below 5, a Monte Carlo permutation p-value of the same
      statistic (margins held fixed), instead of a "low validity" label.

    Exceptions propagate to :func:`_test_disparity`, which records them.
    """
    opts = options or _Options()
    fav_map = favourable_values if favourable_values is not None else opts.favourable_values

    contingency = pd.crosstab(df[protected_attr], df[target_column])
    contingency = contingency[contingency.sum(axis=1) >= min_group_size]
    contingency = contingency.loc[:, contingency.sum(axis=0) > 0]

    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        reason = (
            f"after the groups below min_group_size were set aside, '{target_column}' "
            f"takes {contingency.shape[1]} value(s) across {contingency.shape[0]} group(s); "
            f"a test needs at least two of each"
        )
        return _not_testable_result(
            target_column, protected_attr, disparity_type, reason, sample_sizes
        )

    table = contingency.to_numpy().astype(np.int64)
    rows, cols_n = table.shape
    n_total = int(table.sum())
    names = [str(g) for g in contingency.index]
    sizes = {names[i]: int(table[i].sum()) for i in range(rows)}

    chi2_unc, p_chi2, _dof, expected = stats.chi2_contingency(table, correction=False)
    sparse = bool(np.min(expected) < 5)

    group_statistics: Dict[str, Dict[str, Any]] = {}
    positive_col: Any = None
    basis: Optional[str] = None
    direction_reason: Optional[str] = None
    reference: Optional[str] = None
    reference_basis: Optional[str] = None
    spread: Optional[Dict[str, Any]] = None
    ci: Tuple[Optional[float], Optional[float]] = (None, None)
    interval_method: Optional[str] = None
    pos_counts: Dict[str, int] = {}
    shortfall: Optional[float] = None
    shortfall_ci: Optional[Tuple[float, float]] = None
    affected_share: Optional[float] = None

    if cols_n == 2:
        # Binary outcome. The favourable label comes from the caller, then from
        # the one shared word list, and is never the last column by sort order:
        # with labels 'admit' and 'waitlist' that guess named the group admitted
        # 90% of the time as DISADVANTAGED (measured 2026-09-30).
        cols = list(contingency.columns)
        positive_col, basis, direction_reason = _resolve_favourable_label(
            cols, str(target_column), fav_map
        )
        if positive_col is None:
            positive_col = cols[-1]
            direction_reason = (
                f"{direction_reason} positive_rate is the rate of {str(positive_col)!r}; "
                f"if that is the favourable outcome then the higher rate is the privileged "
                f"group, and if it is not, the lower one is."
            )
            warnings.warn(
                f"_test_categorical_disparity: {direction_reason}",
                UserWarning,
                stacklevel=2,
            )
        pos_idx = cols.index(positive_col)
        rates: Dict[str, float] = {}
        for i, g in enumerate(names):
            pos_counts[g] = int(table[i, pos_idx])
            rates[g] = pos_counts[g] / sizes[g]
            group_statistics[g] = {"positive_rate": float(rates[g]), "n": sizes[g]}

        reference, reference_basis = _choose_reference(
            protected_attr,
            names,
            sizes,
            opts,
            score=rates if direction_reason is None else None,
            higher_better=True,
        )
        others = [g for g in names if g != reference]
        for g in others:
            nc = _newcombe_difference_ci(
                pos_counts[g], sizes[g], pos_counts[reference], sizes[reference]
            )
            # G-50: the favourable decisions this group is short of the
            # reference rate. Only with a known direction: without one, "short
            # of" could equally be "ahead of".
            if direction_reason is None:
                lo_d = _finite_or_none(nc.lower_bound)
                hi_d = _finite_or_none(nc.upper_bound)
                group_statistics[g]["shortfall"] = float((rates[reference] - rates[g]) * sizes[g])
                group_statistics[g]["shortfall_ci"] = (
                    (-hi_d * sizes[g], -lo_d * sizes[g])
                    if lo_d is not None and hi_d is not None
                    else None
                )
            kr = _katz_ratio_ci(pos_counts[g], sizes[g], pos_counts[reference], sizes[reference])
            group_statistics[g].update(
                {
                    "difference_vs_reference": float(rates[g] - rates[reference]),
                    "difference_ci": _interval_or_none(nc.lower_bound, nc.upper_bound),
                    "ratio_vs_reference": _finite_or_none(kr.point_estimate),
                    "ratio_ci": _interval_or_none(kr.lower_bound, kr.upper_bound),
                }
            )
            if rows == 2:
                ci = (_finite_or_none(nc.lower_bound), _finite_or_none(nc.upper_bound))
                interval_method = "newcombe_hybrid_score (group minus reference)"
        if rows > 2:
            spread = _debiased_between_group_spread(
                [rates[g] for g in names], [sizes[g] for g in names]
            )
        if direction_reason is None:
            worst = sorted(others, key=lambda g: (-group_statistics[g]["shortfall"], g))[0]
            shortfall = float(group_statistics[worst]["shortfall"])
            shortfall_ci = group_statistics[worst]["shortfall_ci"]
            affected_share = float((sizes[worst] / n_total) * (rates[reference] - rates[worst]))

        # THE MAGNITUDE IS DIRECTION INVARIANT and stays measured either way:
        # the largest distance from the reference group is the same whichever
        # label is called positive, as are the test and Cramer's V. Only WHO IS
        # FAVOURED flips, so only that is withheld.
        disparity_magnitude = max(abs(rates[g] - rates[reference]) for g in others)
        if direction_reason:
            privileged = disadvantaged = None
        else:
            ordered = sorted(names, key=lambda g: (rates[g], g))
            privileged, disadvantaged = ordered[-1], ordered[0]
    else:
        for i, g in enumerate(names):
            group_statistics[g] = {
                "distribution": {
                    str(c): float(table[i, j] / sizes[g]) for j, c in enumerate(contingency.columns)
                },
                "n": sizes[g],
            }
        # For a multi-class outcome there is no positive rate to rank groups
        # by, so no group is named privileged or disadvantaged. Cramer's V is
        # a strength, not a direction, and it is kept.
        privileged = None
        disadvantaged = None
        direction_reason = (
            f"the outcome has {cols_n} classes, not two, so there "
            f"is no single favourable outcome to rank the groups by. "
            f"effect_size is Cramer's V, which measures the STRENGTH of the "
            f"association and carries no direction. Read group_statistics for "
            f"each group's distribution across the classes, or declare the "
            f"favourable class in favourable_values."
        )
        disparity_magnitude = float("nan")

    # Test choice.
    test_statistic = float(chi2_unc)
    if rows == 2 and cols_n == 2:
        if sparse:
            a, b, c, d = (int(v) for v in table.ravel())
            pvalue = _fisher_mid_p(a, b, c, d)
            test_statistic = float((a * d) / (b * c)) if b * c > 0 else float("inf")
            if a * d == 0 and b * c == 0:
                test_statistic = float("nan")
            test_name = "Fisher's exact test (Lancaster mid-p); test_statistic is the odds ratio"
        else:
            assert reference is not None
            other = [g for g in names if g != reference][0]
            p_g, p_r = rates[other], rates[reference]
            n_g, n_r = sizes[other], sizes[reference]
            pooled = (pos_counts[other] + pos_counts[reference]) / (n_g + n_r)
            se = float(np.sqrt(pooled * (1 - pooled) * (1 / n_g + 1 / n_r)))
            test_statistic = float((p_g - p_r) / se) if se > 0 else float("nan")
            # The shared helper, which reads the exact normal tail through
            # erfc (it used to subtract an erf approximation from 1, so this
            # module computed its own tail while that was fixed).
            pvalue = _proportion_z_test(p_g, n_g, p_r, n_r)
            test_name = "Two-proportion z-test"
    elif sparse:
        _chi2_obs, pvalue = _monte_carlo_chi2_pvalue(
            table, _MONTE_CARLO_PERMUTATIONS, random_state=int(opts.generator().integers(2**31))
        )
        test_name = (
            f"Chi-squared test (Monte Carlo permutation p-value, "
            f"{_MONTE_CARLO_PERMUTATIONS} permutations: an expected count is below 5)"
        )
    else:
        pvalue = float(p_chi2)
        test_name = "Chi-squared test"

    # Bias-corrected Cramer's V, the one helper the proxy screen's form also uses.
    cramers_v = _cramers_v_from_chi2(
        float(chi2_unc), n_total, (rows, cols_n), "_test_categorical_disparity"
    )
    effect_type = "Cramér's V"
    es_ci, es_method = (
        _cramers_v_bootstrap_ci(table, opts.generator()) if np.isfinite(cramers_v) else (None, None)
    )
    if cols_n != 2:
        disparity_magnitude = cramers_v

    significance = _interpret_significance(pvalue, opts.alpha)
    effect_interpretation = _interpret_effect_size(cramers_v, effect_type)

    recommendations = _generate_disparity_recommendations(
        significance, effect_interpretation, disparity_type, privileged, disadvantaged
    )

    return StatisticalDisparityResult(
        feature=target_column,
        protected_attribute=protected_attr,
        disparity_type=disparity_type,
        test_name=test_name,
        test_statistic=float(test_statistic),
        pvalue=float(pvalue),
        significance=significance,
        effect_size=float(cramers_v),
        effect_size_type=effect_type,
        effect_interpretation=effect_interpretation,
        confidence_interval=ci,
        group_statistics=group_statistics,
        privileged_group=privileged,
        disadvantaged_group=disadvantaged,
        disparity_magnitude=float(disparity_magnitude),
        sample_sizes=sample_sizes,
        recommendations=recommendations,
        positive_class_used=(str(positive_col) if positive_col is not None else None),
        direction_not_determined_reason=direction_reason,
        direction_basis=basis if not direction_reason else None,
        reference_group=reference,
        reference_basis=reference_basis,
        interval_method=interval_method,
        effect_size_ci=es_ci,
        effect_size_ci_method=es_method,
        spread=spread,
        shortfall=shortfall,
        shortfall_ci=shortfall_ci,
        affected_share=affected_share,
    )


def _two_way_test(table: np.ndarray, opts: _Options) -> Tuple[float, float, str, bool]:
    """``(statistic, p, test_name, sparse)`` for a table of counts, no direction.

    The same choice as the outcome tests: two rows and two columns take the
    two-proportion z-test (reported as the uncorrected chi-square, z squared) or
    Lancaster's mid-p Fisher test when an expected count is below 5; a larger
    table takes the uncorrected chi-squared test or, sparse, a Monte Carlo
    permutation p-value.
    """
    table = np.asarray(table, dtype=np.int64)
    chi2_unc, p_chi2, _dof, expected = stats.chi2_contingency(table, correction=False)
    sparse = bool(np.min(expected) < 5)
    if table.shape == (2, 2):
        if sparse:
            a, b, c, d = (int(v) for v in table.ravel())
            return (
                float(chi2_unc),
                _fisher_mid_p(a, b, c, d),
                "Fisher's exact test (Lancaster mid-p)",
                True,
            )
        return float(chi2_unc), float(p_chi2), "Two-proportion z-test (as chi-square)", False
    if sparse:
        _obs, p_mc = _monte_carlo_chi2_pvalue(
            table, _MONTE_CARLO_PERMUTATIONS, random_state=int(opts.generator().integers(2**31))
        )
        return (
            float(chi2_unc),
            p_mc,
            f"Chi-squared test (Monte Carlo permutation p-value, "
            f"{_MONTE_CARLO_PERMUTATIONS} permutations: an expected count is below 5)",
            True,
        )
    return float(chi2_unc), float(p_chi2), "Chi-squared test", False


def _wilson(k: int, n: int) -> Optional[Tuple[float, float]]:
    if n <= 0:
        return None
    w = _wilson_score_interval(int(k), int(n))
    return (float(w.lower_bound), float(w.upper_bound))


def _analyze_quality_disparities(
    df: pd.DataFrame,
    protected_attr: str,
    *,
    min_group_size: int,
    options: Optional[_Options] = None,
    attempts: Optional[List[Dict[str, Any]]] = None,
) -> List[StatisticalDisparityResult]:
    """Analyze data quality disparities (missing rates) across ALL groups.

    G-17 (2026-11-21). The screen used to pick the groups with the highest and
    the lowest missing rate and test only that pair, which both ignores every
    other group and makes the test's own choice of pair part of the evidence.
    It now tests the full table of missing against present over every group
    that reaches ``min_group_size`` (chi-squared, or the mid-p / Monte Carlo
    variants for sparse tables), reports each group's missing rate with a
    Wilson interval, and names the most different pair with a Newcombe
    interval as a description of the omnibus result, not as the test. Every
    column whose missing rate differs at all is tested and every result is
    returned, so the correction over the family decides what is a finding.
    """
    opts = options or _Options()
    results: List[StatisticalDisparityResult] = []

    try:
        groups = df[protected_attr].unique()
        valid_groups = []

        for g in groups:
            if pd.isna(g):
                continue
            group_size = (df[protected_attr] == g).sum()
            if group_size >= min_group_size:
                valid_groups.append(str(g))

        if len(valid_groups) < 2:
            return results

        as_text = df[protected_attr].astype(str)
        masks = {g: (as_text == g).to_numpy() for g in valid_groups}
        for col in df.columns:
            if col == protected_attr:
                continue

            missing_col = df[col].isna().to_numpy()
            group_missing = {g: int(missing_col[m].sum()) for g, m in masks.items()}
            sample_sizes = {g: int(m.sum()) for g, m in masks.items()}
            rates = {g: group_missing[g] / sample_sizes[g] for g in valid_groups}
            if not max(rates.values()) > min(rates.values()):
                continue
            row = _new_attempt(attempts, protected_attr, f"{col}_missing_rate", "quality")
            row["n_per_group"] = dict(sample_sizes)

            table = np.array(
                [[group_missing[g], sample_sizes[g] - group_missing[g]] for g in valid_groups]
            )
            stat, pvalue, test_name, _sparse = _two_way_test(table, opts)
            max_group = max(valid_groups, key=lambda g: (rates[g], g))
            min_group = min(valid_groups, key=lambda g: (rates[g], g))
            p1, p2 = rates[max_group], rates[min_group]
            nc = _newcombe_difference_ci(
                group_missing[max_group],
                sample_sizes[max_group],
                group_missing[min_group],
                sample_sizes[min_group],
            )
            result = StatisticalDisparityResult(
                feature=f"{col}_missing_rate",
                protected_attribute=protected_attr,
                disparity_type=DisparityType.QUALITY,
                test_name=f"{test_name}, missing against present over all {len(valid_groups)} groups",
                test_statistic=float(stat),
                pvalue=float(pvalue),
                significance=_interpret_significance(pvalue, opts.alpha),
                effect_size=float(p1 - p2),
                effect_size_type="Proportion difference (most against least missing)",
                effect_interpretation=EffectSizeInterpretation.MEDIUM
                if abs(p1 - p2) > 0.1
                else EffectSizeInterpretation.SMALL,
                confidence_interval=(
                    _finite_or_none(nc.lower_bound),
                    _finite_or_none(nc.upper_bound),
                ),
                group_statistics={
                    g: {
                        "missing_rate": rates[g],
                        "missing_rate_ci": _wilson(group_missing[g], sample_sizes[g]),
                        "n_missing": group_missing[g],
                        "n": sample_sizes[g],
                    }
                    for g in valid_groups
                },
                privileged_group=min_group,
                disadvantaged_group=max_group,
                disparity_magnitude=float(p1 - p2),
                sample_sizes=sample_sizes,
                recommendations=[
                    f"Missing rates of '{col}' differ across '{protected_attr}' (tested over "
                    f"all {len(valid_groups)} groups); highest for '{max_group}'",
                    "Investigate data collection process for bias",
                    "Consider imputation strategies that don't amplify bias",
                ],
                reference_group=min_group,
                reference_basis="lowest missing rate",
                interval_method="newcombe_hybrid_score (most minus least missing group)",
            )
            row["_result"] = result
            row["test"] = result.test_name
            results.append(result)

    except Exception as exc:  # noqa: BLE001
        row = _new_attempt(attempts, protected_attr, "missing rates", "quality")
        row["status"] = "failed"
        row["reason"] = f"the missing-rate screen raised {type(exc).__name__}: {exc}"
        warnings.warn(
            f"analyze_statistical_disparities: the missing-rate screen for "
            f"'{protected_attr}' stopped after {len(results)} column(s): "
            f"{type(exc).__name__}: {exc}. The columns it did not reach were NOT tested.",
            UserWarning,
            stacklevel=3,
        )

    return results


def _unknown_group_mask(series: pd.Series) -> pd.Series:
    """True where a row carries no group: absent, or an absence spelling.

    The package's one absence rule (``_favourable.absent_group_mask``), shared
    with Pulse's trace reader, agent probe and feedback-loop reader."""
    from vfairness._favourable import absent_group_mask

    return absent_group_mask(series)


def _attribute_missingness_by_outcome(
    df: pd.DataFrame,
    attr: str,
    outcome: str,
    *,
    options: Optional[_Options] = None,
    attempts: Optional[List[Dict[str, Any]]] = None,
) -> Optional[StatisticalDisparityResult]:
    """Whether rows WITHOUT a recorded protected value differ by outcome (G-17).

    Those rows leave every group comparison, so if they are concentrated in one
    outcome the comparisons are made on a selected sample. Tested as the table
    of outcome against attribute-recorded / not recorded (a continuous outcome:
    Welch's t-test between the two sets of rows).
    """
    opts = options or _Options()
    rows_with_outcome = df[outcome].notna()
    unknown = _unknown_group_mask(df[attr])[rows_with_outcome]
    y = df.loc[rows_with_outcome, outcome]
    n_unknown = int(unknown.sum())
    if n_unknown == 0 or n_unknown == len(y):
        return None
    row = _new_attempt(attempts, attr, f"{attr}_missing_by_{outcome}", "quality")
    try:
        y_num = pd.to_numeric(y, errors="coerce")
        numeric = bool(y_num.notna().all()) and y.nunique() > 2
        if numeric:
            a = y_num[unknown.to_numpy()].to_numpy(dtype=float)
            b = y_num[~unknown.to_numpy()].to_numpy(dtype=float)
            if len(a) < 2 or len(b) < 2:
                row["status"] = "below_minimum_size"
                row["reason"] = (
                    f"{len(a)} row(s) without '{attr}' and {len(b)} with it; Welch's test "
                    "needs two of each"
                )
                return None
            stat, pvalue = stats.ttest_ind(a, b, equal_var=False)
            test_name = "Welch's t-test (outcome of rows without against with the attribute)"
            effect, effect_type = _cohens_d(a, b), "Cohen's d"
            diff, lo, hi = _welch_mean_difference_ci(a, b)
            ci = (_finite_or_none(lo), _finite_or_none(hi))
            group_statistics: Dict[str, Dict[str, Any]] = {
                "attribute not recorded": {"mean": float(np.mean(a)), "n": len(a)},
                "attribute recorded": {"mean": float(np.mean(b)), "n": len(b)},
            }
            sizes = {"attribute not recorded": len(a), "attribute recorded": len(b)}
        else:
            classes = sorted(y.unique(), key=lambda v: (str(type(v)), str(v)))
            counts = []
            group_statistics = {}
            sizes = {}
            for c in classes:
                in_c = (y == c).to_numpy()
                k = int(unknown.to_numpy()[in_c].sum())
                n_c = int(in_c.sum())
                counts.append([k, n_c - k])
                group_statistics[str(c)] = {
                    "missing_rate": k / n_c,
                    "missing_rate_ci": _wilson(k, n_c),
                    "n": n_c,
                }
                sizes[str(c)] = n_c
            if len(classes) < 2:
                row["status"] = "not_testable"
                row["reason"] = f"'{outcome}' takes one value"
                return None
            stat, pvalue, test_name, _sparse = _two_way_test(np.array(counts), opts)
            effect = _cramers_v_from_chi2(
                float(stats.chi2_contingency(np.array(counts), correction=False)[0]),
                int(np.array(counts).sum()),
                (len(classes), 2),
                "_attribute_missingness_by_outcome",
            )
            effect_type = "Cramér's V"
            ci = (None, None)
        result = StatisticalDisparityResult(
            feature=f"{attr}_missing_by_{outcome}",
            protected_attribute=attr,
            disparity_type=DisparityType.QUALITY,
            test_name=test_name,
            test_statistic=float(stat),
            pvalue=float(pvalue),
            significance=_interpret_significance(pvalue, opts.alpha),
            effect_size=float(effect),
            effect_size_type=effect_type,
            effect_interpretation=_interpret_effect_size(abs(effect), effect_type),
            confidence_interval=ci,
            group_statistics=group_statistics,
            privileged_group=None,
            disadvantaged_group=None,
            disparity_magnitude=float(abs(effect)) if np.isfinite(effect) else float("nan"),
            sample_sizes=sizes,
            recommendations=[
                f"{n_unknown} row(s) carry '{outcome}' but no '{attr}', and they leave every "
                f"comparison across '{attr}'. If their share differs by outcome, those "
                "comparisons are made on a selected sample; find out why the attribute "
                "was not recorded."
            ],
            direction_not_determined_reason=(
                "this compares rows with and without a recorded attribute, not groups"
            ),
            n_unknown=n_unknown,
        )
        row["_result"] = result
        row["test"] = test_name
        row["n_per_group"] = dict(sizes)
        return result
    except Exception as exc:  # noqa: BLE001
        row["status"] = "failed"
        row["reason"] = f"the test raised {type(exc).__name__}: {exc}"
        warnings.warn(
            f"analyze_statistical_disparities: the missingness of '{attr}' by "
            f"'{outcome}' could not be tested ({type(exc).__name__}: {exc}); that is a "
            "could-not-check, not evidence that the unrecorded rows are like the rest.",
            UserWarning,
            stacklevel=3,
        )
        return None


def _abs_effect_lower_bound(r: StatisticalDisparityResult) -> float:
    """The smallest |effect| the interval allows, or |effect| without one."""
    if r.effect_size_ci is not None:
        lo, hi = r.effect_size_ci
        if lo is not None and hi is not None:
            if lo > 0:
                return float(lo)
            if hi < 0:
                return float(-hi)
            return 0.0
    if np.isfinite(r.effect_size):
        return abs(float(r.effect_size))
    # Unmeasured: ranks below every measured effect, never as a zero effect.
    return float("-inf")


def _practical_rank_key(r: StatisticalDisparityResult) -> Tuple[Any, ...]:
    """Selection-type findings first, by shortfall; then by the effect's lower bound.

    G-50 (Kearns et al. 2018; US practical-significance practice). Ties are
    broken by the shortfall's or effect's lower bound, then by name, so the
    order is total and reproducible.
    """
    if r.shortfall is not None and np.isfinite(r.shortfall):
        lower = float(r.shortfall)
        if r.shortfall_ci is not None:
            lower = float(r.shortfall_ci[0])
        return (0, -float(r.shortfall), -lower, r.protected_attribute, r.feature)
    # Second key only; an unmeasured effect already ranks last through -lb.
    return (1, -_abs_effect_lower_bound(r), r.protected_attribute, r.feature)


def _ranking_rationale(r: StatisticalDisparityResult) -> str:
    if r.shortfall is not None and np.isfinite(r.shortfall):
        worst = r.disadvantaged_group or "the worst-placed group"
        return (
            f"ranked by shortfall: '{worst}' received about {r.shortfall:.1f} fewer "
            f"favourable outcomes than at the rate of '{r.reference_group}'"
        )
    return (
        f"ranked by the lower bound of |{r.effect_size_type}| "
        f"({_abs_effect_lower_bound(r):.3f}); no selection rate to count a shortfall from"
    )


def missing_demographic_bounds(
    df: pd.DataFrame,
    outcome: str,
    attribute: str,
    *,
    favourable: Any = None,
    reference: Any = None,
    threshold: float = 0.8,
    _warn: bool = True,
) -> Dict[str, Any]:
    """Selection rates and impact ratios with unknown-group rows bounded.

    Rows whose outcome is recorded but whose protected attribute is not (an
    absent value, or an absence spelling such as 'None') leave every group
    comparison. Following Gerchick et al. (FAccT 2025) and the unknown-category
    rule of 6 RCNY 5-301, this returns, for every group other than the
    reference, its selection rate and impact ratio with ALL unknown rows
    allocated in the least favourable way to it (its unknown-row rejections
    added to it, the unknown-row selections to the reference) and in the most
    favourable way (the reverse), and says whether the four-fifths reading
    changes inside that range.

    Args:
        df: The rows.
        outcome: A binary outcome column.
        attribute: The protected attribute.
        favourable: The favourable outcome label. Without it a 0/1 or a
            recognised label is assumed and ``direction_basis`` says so; when
            none can be, the result is unavailable rather than guessed.
        reference: The reference group (default: the highest observed rate).
        threshold: The impact-ratio threshold (default 0.8, the four-fifths
            rule); a positive finite number, else ConfigurationError.

    Returns:
        ``{"available": True, "groups": {group: {...}}, "n_unknown": ..., ...}``,
        or ``{"available": False, "reason": ...}``.

        An impact-ratio bound whose reference rate is 0 is undefined as a
        number and is ``None`` in ``impact_ratio_bounds``; when its numerator is
        positive it is unbounded above and passes any threshold, which
        ``impact_ratio_upper_unbounded`` / ``impact_ratio_lower_unbounded`` say.
        ``four_fifths_reading_changes`` is three-state: True or False when both
        ends could be read against the threshold, None (with
        ``four_fifths_reading_reason``) when an end is 0 over 0. The top-level
        key is True when any group's reading changes, else None when any could
        not be read, else False.
    """
    from vfairness.evaluation.vfairness_metrics._statistics import validate_parameter

    # A NaN threshold made every `ratio < threshold` False and reported that no
    # reading changes (P2 audit).
    threshold = validate_parameter(
        threshold, "threshold", high=None, fn="missing_demographic_bounds"
    )
    if outcome not in df.columns or attribute not in df.columns:
        missing = [c for c in (outcome, attribute) if c not in df.columns]
        return {"available": False, "reason": f"{missing} not in the frame"}
    rows = df[df[outcome].notna()]
    unknown = _unknown_group_mask(rows[attribute]).to_numpy()
    labels = list(pd.unique(rows[outcome]))
    if len(labels) != 2:
        return {
            "available": False,
            "reason": f"'{outcome}' holds {len(labels)} value(s); the bounds need a binary outcome",
        }
    fav_map = {outcome: favourable} if favourable is not None else None
    fav_label, basis, reason = _resolve_favourable_label(labels, outcome, fav_map)
    if fav_label is None:
        return {"available": False, "reason": reason}
    is_fav = (rows[outcome].map(_normalise_label) == _normalise_label(fav_label)).to_numpy()
    u_fav = int((is_fav & unknown).sum())
    u_unf = int((~is_fav & unknown).sum())
    known = rows[~unknown]
    groups = sorted({str(g) for g in known[attribute]})
    counts: Dict[str, Tuple[int, int]] = {}
    g_text = known[attribute].astype(str).to_numpy()
    k_fav = is_fav[~unknown]
    for g in groups:
        m = g_text == g
        counts[g] = (int(k_fav[m].sum()), int(m.sum()))
    if len(groups) < 2:
        return {"available": False, "reason": f"'{attribute}' has {len(groups)} known group(s)"}
    rate = {g: counts[g][0] / counts[g][1] for g in groups}
    ref = None
    if reference is not None:
        want = _normalise_label(reference)
        ref = next((g for g in groups if _normalise_label(g) == want), None)
    if ref is None:
        ref = sorted(groups, key=lambda g: (-rate[g], -counts[g][1], g))[0]
    x_r, n_r = counts[ref]
    ref_low = x_r / (n_r + u_unf)
    ref_high = (x_r + u_fav) / (n_r + u_fav)
    out_groups: Dict[str, Dict[str, Any]] = {}
    any_flip = False
    any_unread = False

    def _passes(num: float, den: float) -> Optional[bool]:
        # A ratio over a zero reference rate is no number, but its reading is
        # known when the numerator is positive: unbounded above, it passes. The
        # best case of a group against a reference that selected nobody was
        # returned as None and the reading counted as unchanged (P2 audit).
        if den > 0:
            return not (num / den < threshold)
        return True if num > 0 else None

    for g in groups:
        if g == ref:
            continue
        x_g, n_g = counts[g]
        low = x_g / (n_g + u_unf)
        high = (x_g + u_fav) / (n_g + u_fav)
        observed = rate[g] / rate[ref] if rate[ref] > 0 else None
        worst = low / ref_high if ref_high > 0 else None
        best = high / ref_low if ref_low > 0 else None
        worst_passes = _passes(low, ref_high)
        best_passes = _passes(high, ref_low)
        entry_g: Dict[str, Any] = {
            "selection_rate_observed": rate[g],
            "selection_rate_bounds": (low, high),
            "impact_ratio_observed": observed,
            "impact_ratio_bounds": (worst, best),
            "impact_ratio_lower_unbounded": bool(worst is None and worst_passes),
            "impact_ratio_upper_unbounded": bool(best is None and best_passes),
            "n": n_g,
        }
        if worst_passes is None or best_passes is None:
            entry_g["four_fifths_reading_changes"] = None
            entry_g["four_fifths_reading_reason"] = (
                "an impact-ratio bound is 0 over 0 (no selection in the group or in the "
                "reference at that end), so whether the four-fifths reading changes inside "
                "the bounds cannot be read"
            )
            any_unread = True
        else:
            flips = worst_passes != best_passes
            entry_g["four_fifths_reading_changes"] = flips
            any_flip = any_flip or flips
        out_groups[g] = entry_g
    changes: Optional[bool] = True if any_flip else (None if any_unread else False)
    result = {
        "available": True,
        "attribute": attribute,
        "outcome": outcome,
        "favourable": str(fav_label),
        "direction_basis": basis,
        "reference_group": ref,
        "n_unknown": int(unknown.sum()),
        "n_unknown_favourable": u_fav,
        "n_known": int((~unknown).sum()),
        "threshold": threshold,
        "groups": out_groups,
        "four_fifths_reading_changes": changes,
        "method": (
            "Gerchick et al. (FAccT 2025): every unknown-group row allocated in the "
            "least and in the most favourable way to each group, against the reference"
        ),
    }
    if _warn and changes:
        warnings.warn(
            f"missing_demographic_bounds: with the {result['n_unknown']} row(s) of unknown "
            f"'{attribute}' allocated within their bounds, the four-fifths reading of "
            f"'{outcome}' changes for at least one group; the observed ratio alone does "
            "not settle it.",
            UserWarning,
            stacklevel=2,
        )
    return result


def _excluded_intersection_cells(
    df_valid: pd.DataFrame,
    attributes: List[str],
    intersect_col: "pd.Series",
    group_counts: "pd.Series",
    min_group_size: int,
) -> List[Dict[str, Any]]:
    """The cells below ``min_group_size``, with their counts (G-04).

    6 RCNY 5-301(d) lets an audit leave a small category out only with its
    counts published beside the reason; the cells were dropped with neither.
    """
    out: List[Dict[str, Any]] = []
    for cell, n in group_counts.items():
        if int(n) >= min_group_size:
            continue
        first = df_valid.loc[intersect_col == cell, attributes].iloc[0]
        levels = {a: (v.item() if hasattr(v, "item") else v) for a, v in first.items()}
        out.append(
            {
                "cell": str(cell),
                "levels": levels,
                "n": int(n),
                "reason": f"n={int(n)} < min_group_size={min_group_size}: not tested",
            }
        )
    out.sort(key=lambda c: (-c["n"], c["cell"]))
    return out


def _analyze_intersectional_disparities(
    df: pd.DataFrame,
    outcome: str,
    attributes: List[str],
    *,
    min_group_size: int,
    options: Optional[_Options] = None,
    attempts: Optional[List[Dict[str, Any]]] = None,
    excluded: Optional[List[str]] = None,
) -> List[StatisticalDisparityResult]:
    """Analyze disparities at intersectional level.

    Cells below ``min_group_size`` leave the test but not the record (G-04):
    the ledger row and the result carry them in ``excluded_cells`` with their
    counts, and *excluded* gets one line for the caller's warning.
    """
    results: List[StatisticalDisparityResult] = []
    subject = f"Intersection({', '.join(attributes)})"
    row = _new_attempt(attempts, subject, outcome, DisparityType.INTERSECTIONAL.value)

    try:
        df_valid = df.dropna(subset=attributes + [outcome])

        intersect_col = df_valid[attributes].apply(lambda r: "_".join(str(v) for v in r), axis=1)

        group_counts = intersect_col.value_counts()
        valid_groups = group_counts[group_counts >= min_group_size].index.tolist()
        row["n_per_group"] = {str(k): int(v) for k, v in group_counts.items()}
        excluded_cells = _excluded_intersection_cells(
            df_valid, attributes, intersect_col, group_counts, min_group_size
        )
        row["excluded_cells"] = excluded_cells
        if excluded_cells and excluded is not None:
            excluded.append(
                f"'{outcome}' by {subject}: "
                + ", ".join(f"{c['cell']} (n={c['n']})" for c in excluded_cells[:10])
                + (f" and {len(excluded_cells) - 10} more" if len(excluded_cells) > 10 else "")
                + (
                    ": fewer than 2 cells remained, so NO test was run"
                    if len(valid_groups) < 2
                    else f": excluded; the test ran on the {len(valid_groups)} remaining cell(s)"
                )
            )

        if len(valid_groups) < 2:
            row["status"] = "below_minimum_size"
            row["reason"] = (
                f"{len(valid_groups)} of {len(group_counts)} intersection cell(s) hold "
                f"min_group_size={min_group_size} rows, and a comparison needs two"
            )
            return results

        mask = intersect_col.isin(valid_groups)
        df_filtered = df_valid[mask].copy()
        df_filtered["_intersect"] = intersect_col[mask]

        result = _test_disparity(
            df_filtered,
            outcome,
            "_intersect",
            disparity_type=DisparityType.INTERSECTIONAL,
            min_group_size=min_group_size,
            options=options,
            attempt=row,
        )
        row["n_per_group"] = {str(k): int(v) for k, v in group_counts.items()}
        row["subject"] = subject

        if result:
            # Update the result to indicate intersectionality
            result.protected_attribute = subject
            result.excluded_cells = excluded_cells
            row["_result"] = result
            results.append(result)

    except Exception as exc:  # noqa: BLE001
        row["status"] = "failed"
        row["reason"] = f"the intersectional analysis raised {type(exc).__name__}: {exc}"
        warnings.warn(
            f"analyze_statistical_disparities: the intersectional analysis of "
            f"{subject} on '{outcome}' failed ({type(exc).__name__}: {exc}), so "
            f"0 of its {len(df)} row(s) were tested. That is a could-not-check, not "
            f"evidence that the intersection is free of disparity.",
            UserWarning,
            stacklevel=3,
        )

    return results


# Effect size calculations


def compute_effect_sizes(
    df: pd.DataFrame,
    target_column: str,
    protected_attribute: str,
) -> Dict[str, Any]:
    """
    Compute various effect sizes for group differences.

    Args:
        df: DataFrame to analyze
        target_column: Column to analyze
        protected_attribute: Grouping column

    Returns:
        Dictionary with effect sizes and interpretations
    """
    result: Dict[str, Any] = {
        "target": target_column,
        "protected_attribute": protected_attribute,
        "effect_sizes": {},
    }

    try:
        groups = df.groupby(protected_attribute)[target_column]
        present = {str(name): group.dropna().values for name, group in groups}

        # A group whose every value is unmeasured is not a group WITH DATA, and
        # the guard below already says so in words. It counted keys, not rows,
        # so an empty array satisfied it and then travelled into the effect-size
        # code as though it were an observed group. Measured 2026-09-27 on 40
        # rows of 'a' against 40 rows of 'b' whose target was entirely NaN:
        # len(group_data) was 2, the guard passed, and eta-squared came back
        # NaN graded "large" (see _interpret_eta_squared) with no disclosure
        # naming 'b'. Dropping it here is what the rest of this module does
        # (see the `dropped` list in _test_disparity), and the drop is reported
        # rather than silent.
        group_data = {name: vals for name, vals in present.items() if len(vals)}
        groups_without_data = sorted(name for name, vals in present.items() if not len(vals))
        if groups_without_data:
            result["groups_without_data"] = groups_without_data
            warnings.warn(
                f"compute_effect_sizes: group(s) {groups_without_data} have no measured "
                f"value of {target_column!r} at all, so they were NOT compared; the effect "
                f"sizes below describe the {len(group_data)} group(s) that had data. Their "
                "absence is a could-not-check, not evidence that they are alike.",
                UserWarning,
                stacklevel=2,
            )

        if len(group_data) < 2:
            result["error"] = "Fewer than 2 groups with data"
            return result

        sample = df[target_column].dropna()
        try:
            is_numeric = np.issubdtype(sample.dtype, np.number)
        except (TypeError, AttributeError):
            is_numeric = False

        if is_numeric and sample.nunique() > 2:
            # Continuous: Cohen's d (for 2 groups) or eta-squared
            if len(group_data) == 2:
                g1, g2 = list(group_data.values())
                d = _cohens_d(g1, g2)
                result["effect_sizes"]["cohens_d"] = {
                    "value": float(d),
                    "interpretation": _interpret_effect_size(abs(d), "Cohen's d").value,
                }

            eta_sq = _eta_squared(list(group_data.values()))
            result["effect_sizes"]["eta_squared"] = {
                "value": float(eta_sq),
                "interpretation": _interpret_eta_squared(eta_sq),
            }

        else:
            # Categorical: Cramér's V
            contingency = pd.crosstab(df[protected_attribute], df[target_column])
            # Uncorrected (no Yates), the statistic the bias-corrected V is defined on.
            chi2 = stats.chi2_contingency(contingency, correction=False)[0]
            # Nothing above constrains this table's shape: a constant target
            # column (every row "approved") crosstabs to r x 1 and the old
            # `else 0` answered "negligible" for it. See _cramers_v_from_chi2.
            v = _cramers_v_from_chi2(
                float(chi2),
                int(contingency.sum().sum()),
                (contingency.shape[0], contingency.shape[1]),
                "compute_effect_sizes",
            )

            result["effect_sizes"]["cramers_v"] = {
                "value": float(v),
                "interpretation": _interpret_effect_size(v, "Cramér's V").value,
            }

            # For binary outcome: odds ratio
            if contingency.shape[1] == 2 and contingency.shape[0] == 2:
                try:
                    a, b = contingency.iloc[0]
                    c, d = contingency.iloc[1]
                    odds_ratio = (a * d) / (b * c) if b * c > 0 else np.inf
                    result["effect_sizes"]["odds_ratio"] = {
                        "value": float(odds_ratio),
                        "interpretation": _interpret_odds_ratio(odds_ratio),
                    }
                except Exception:
                    logging.getLogger(__name__).debug(
                        "optional computation failed; skipping", exc_info=True
                    )

    except Exception as e:
        result["error"] = str(e)

    return result


def _cramers_v_from_chi2(chi2: float, n: int, shape: Tuple[int, int], where: str) -> float:
    """Cramer's V from a chi-square statistic, or NaN when it is undefined.

    ONE helper for what were two byte-identical copies of the same expression
    (``_test_categorical_disparity`` and :func:`compute_effect_sizes`). They
    are different functions, not one duplicated, and each carried its own
    ``else 0``; a third copy is one feature away, so the refusal lives here
    rather than at the call sites.

    The value is the BIAS-CORRECTED V of Bergsma (2013), through
    ``vfairness._association``, the one implementation the proxy screen and
    ``association_strength`` also use: the uncorrected V is inflated on small
    samples and sparse tables, so two groups with identical rates read as a
    "small" association at n of 40.
    Pass the UNCORRECTED chi-square (no Yates correction).

    V needs at least 2 rows AND 2 columns
    and at least one observation. A table with a single row or a single column
    gives the outcome nothing to vary AGAINST, so the association is not zero,
    it is undefined. The old ``else 0`` published 0.0, which lands in the
    NEGLIGIBLE band and reads as a clean bill of health. Measured 2026-09-17
    through the public ``compute_effect_sizes`` on 200 rows whose outcome was
    the constant "approved": the 2x1 table returned
    ``{"cramers_v": {"value": 0.0, "interpretation": "negligible"}}`` and
    raised no warning at all. NaN is graded NOT_MEASURABLE by
    :func:`_interpret_effect_size`, which is the could-not-check state this
    module already uses for Cohen's d and eta-squared.
    """
    rows, cols = int(shape[0]), int(shape[1])
    min_dim = min(rows, cols) - 1
    n_int = int(n)
    if min_dim <= 0 or n_int <= 0 or not np.isfinite(chi2):
        warnings.warn(
            f"{where}: Cramer's V is not defined for a {rows}x{cols} table of "
            f"{n_int} observation(s) with chi-square {chi2}. It needs at least "
            f"2 rows AND 2 columns, a positive count and a finite chi-square, "
            f"so the association was NOT measured. Returning NaN, graded "
            f"not_measurable. This is a could-not-check, never a finding that "
            f"the groups are alike.",
            UserWarning,
            stacklevel=3,
        )
        return float("nan")
    v, _ = _bergsma_v_from_chi2(chi2, n_int, rows, cols)
    if not np.isfinite(v):
        warnings.warn(
            f"{where}: the bias-corrected Cramer's V is not defined for a {rows}x{cols} "
            f"table of {n_int} observation(s): the small-sample correction consumes the "
            f"whole dimension, so the association was NOT measured. Returning NaN, "
            f"graded not_measurable, never a finding that the groups are alike.",
            UserWarning,
            stacklevel=3,
        )
    return v


def _cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Calculate Cohen's d effect size.

    Returns NaN, never 0.0, when there is no within-group spread to
    standardise the difference by. With both groups constant the true value
    is unbounded, not zero, and 0.0 is the NEGLIGIBLE band: measured
    2026-09-11 on 40 rows at 0.90 vs 40 rows at 0.10, Cohen's d came back
    0.0 / NEGLIGIBLE with the recommendation "Statistically significant but
    small effect. Monitor but may not require immediate intervention.", while
    the same gap with sd=0.05 noise returned 15.68 / LARGE / "Investigate
    root causes." NaN is carried through _interpret_effect_size, which grades
    it NOT_MEASURABLE rather than letting it fall into a magnitude band.

    The degeneracy is read off the RAW data with np.ptp, not off the
    accumulated variance: np.var of a constant array is exactly 0.0 only at
    some n, so ``pooled_std == 0`` is a guard that works for the fixture
    value and lets a 1e-17 residue through as a colossal "measurement".
    """
    n1, n2 = len(group1), len(group2)
    if n1 == 0 or n2 == 0:
        return float("nan")

    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)

    # Pooled standard deviation
    with np.errstate(divide="ignore", invalid="ignore"):
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    # THE DUPLICATE, CORRECTED 2026-09-29. `np.ptp` is exact, and the EQUALITY
    # WITH ZERO this used to be was not: it asks whether the array is constant in
    # the LAST BIT, which only a caller-supplied constant array is. An array the
    # caller COMPUTED, a residual or a difference, is constant to a few ulps and
    # walks straight past it. Measured here on `(pred + 50.0) - pred` over 40 rows,
    # peak-to-peak 2.84e-14: this returned **-6624998218327707.0 with zero
    # warnings** for two groups whose real gap is 50. The canonical copy in
    # evaluation/vfairness_metrics/_statistics.py was fixed the same day and this
    # is the same test, data-scaled so it carries no units.
    _sp1, _sp2 = float(np.ptp(group1)), float(np.ptp(group2))
    _mag = max(abs(float(np.mean(group1))), abs(float(np.mean(group2))), _sp1, _sp2)
    _atol = 1e-12 * _mag
    no_spread = _sp1 <= _atol and _sp2 <= _atol
    if no_spread or not np.isfinite(pooled_std) or pooled_std <= 0:
        return float("nan")

    return (np.mean(group1) - np.mean(group2)) / pooled_std


def _eta_squared(groups: List[np.ndarray]) -> float:
    """Calculate eta-squared effect size for ANOVA.

    Sibling of :func:`_cohens_d` under the same dispatch in
    ``_test_continuous_disparity`` (two groups -> Cohen's d, more -> this),
    and fixed with it: fixing one branch of a dispatch only moves the
    fabrication to the other. With no variance at all to partition, the ratio
    is 0/0 and the answer is NaN / NOT_MEASURABLE, not the NEGLIGIBLE band.
    """
    all_data = np.concatenate(groups) if groups else np.asarray([])
    if all_data.size == 0:
        return float("nan")

    grand_mean = np.mean(all_data)

    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
    ss_total = np.sum((all_data - grand_mean) ** 2)

    # Read off the RAW data, not off the accumulated sum of squares, for the
    # same reason as _cohens_d: an accumulated statistic is exactly 0.0 only
    # at some n.
    if bool(np.ptp(all_data) == 0) or not np.isfinite(ss_total) or ss_total <= 0:
        return float("nan")

    return ss_between / ss_total


# Interpretation helpers


def _interpret_significance(pvalue: Optional[float], alpha: float = 0.05) -> SignificanceLevel:
    """Interpret p-value significance against the caller's alpha.

    The bands are alpha / 50, alpha / 5 and alpha, which at alpha 0.05 are
    the fixed 0.001, 0.01 and 0.05 this function used whatever alpha the
    caller had asked for: ``significance_level=0.01`` still graded p = 0.03 a
    finding.

    A non-finite p-value is NOT_TESTABLE, never NOT_SIGNIFICANT. Every
    comparison against NaN is False, so a NaN used to fall through all three
    branches into the final ``else`` and be graded "tested, no significant
    disparity" -- a measurement claim about a test that never ran.
    """
    if pvalue is None or not np.isfinite(pvalue):
        return SignificanceLevel.NOT_TESTABLE
    if pvalue >= alpha:
        return SignificanceLevel.NOT_SIGNIFICANT
    if pvalue < alpha / 50:
        return SignificanceLevel.HIGHLY_SIGNIFICANT
    if pvalue < alpha / 5:
        return SignificanceLevel.SIGNIFICANT
    return SignificanceLevel.MARGINALLY_SIGNIFICANT


def _interpret_effect_size(value: float, effect_type: str) -> EffectSizeInterpretation:
    """Interpret effect size magnitude.

    The non-finite guard sits ABOVE the dispatch on ``effect_type`` on
    purpose. Every band below is a chain of ``<`` comparisons and every
    comparison against NaN is False, so a NaN falls through to the final
    ``else`` of whichever branch it entered and is published as a confident
    grade: LARGE for Cohen's d, LARGE for Cramer's V, LARGE for the generic
    band. Guarding inside one branch would just move the fabricated grade to
    its sibling.
    """
    if value is None or not np.isfinite(value):
        return EffectSizeInterpretation.NOT_MEASURABLE

    if effect_type == "Cohen's d":
        if abs(value) < 0.2:
            return EffectSizeInterpretation.NEGLIGIBLE
        elif abs(value) < 0.5:
            return EffectSizeInterpretation.SMALL
        elif abs(value) < 0.8:
            return EffectSizeInterpretation.MEDIUM
        else:
            return EffectSizeInterpretation.LARGE

    elif effect_type == "Cramér's V":
        if value < 0.1:
            return EffectSizeInterpretation.NEGLIGIBLE
        elif value < 0.3:
            return EffectSizeInterpretation.SMALL
        elif value < 0.5:
            return EffectSizeInterpretation.MEDIUM
        else:
            return EffectSizeInterpretation.LARGE

    elif effect_type == "Eta-squared":
        if value < 0.01:
            return EffectSizeInterpretation.NEGLIGIBLE
        elif value < 0.06:
            return EffectSizeInterpretation.SMALL
        elif value < 0.14:
            return EffectSizeInterpretation.MEDIUM
        else:
            return EffectSizeInterpretation.LARGE

    else:
        # Generic interpretation
        if value < 0.1:
            return EffectSizeInterpretation.NEGLIGIBLE
        elif value < 0.3:
            return EffectSizeInterpretation.SMALL
        elif value < 0.5:
            return EffectSizeInterpretation.MEDIUM
        else:
            return EffectSizeInterpretation.LARGE


def _interpret_eta_squared(eta_sq: float) -> str:
    """Interpret eta-squared value, or say it was not measurable.

    The sibling :func:`_interpret_effect_size` grew a non-finite guard above its
    dispatch for exactly this reason, and this second, string-valued
    interpretation of the SAME statistic kept none of it. Every band below is a
    ``<`` comparison and every comparison against NaN is False, so a NaN fell
    through to the final ``else``: measured 2026-09-27 through the public
    :func:`compute_effect_sizes` on 40 rows of group 'a' beside 40 rows whose
    target was entirely unmeasured, ``_eta_squared`` correctly answered NaN and
    this function published
    ``{"eta_squared": {"value": nan, "interpretation": "large"}}``, the strongest
    magnitude band on the scale, for a statistic nobody could compute. The
    sibling on the same result dict already read 'not_measurable' for its own
    NaN, so one object carried both states at once.
    """
    if eta_sq is None or not np.isfinite(eta_sq):
        return EffectSizeInterpretation.NOT_MEASURABLE.value
    if eta_sq < 0.01:
        return "negligible"
    elif eta_sq < 0.06:
        return "small"
    elif eta_sq < 0.14:
        return "medium"
    else:
        return "large"


def _interpret_odds_ratio(odds_ratio: float) -> str:
    """Interpret odds ratio."""
    if odds_ratio == 1:
        return "no effect"
    elif 0.67 <= odds_ratio <= 1.5:
        return "small"
    elif 0.5 <= odds_ratio <= 2.0:
        return "medium"
    else:
        return "large"


def _generate_disparity_recommendations(
    significance: SignificanceLevel,
    effect_interpretation: EffectSizeInterpretation,
    disparity_type: DisparityType,
    privileged: Optional[str],
    disadvantaged: Optional[str],
) -> List[str]:
    """Generate recommendations based on disparity analysis."""
    recommendations = []

    # NEVER f-STRING AN ABSENT GROUP NAME. Every line below interpolates these
    # two names, and `f"{None}"` is the readable word "None", so a withheld
    # direction would print as a recommendation about a group called None: the
    # absent value MINTING CONTENT, which is the defect class this module is
    # audited for. Both are None together, by construction at both call sites.
    if privileged is None or disadvantaged is None:
        recommendations.append(
            "Which group is favoured could NOT be determined, so no group is named \n"
            "here as privileged or disadvantaged. This is a could-not-check, not a \n"
            "finding that the groups are treated equally: read \n"
            "direction_not_determined_reason for why, and group_statistics with \n"
            "positive_class_used for the rates the decision would rest on."
        )
        # The magnitude statements do not depend on the direction, so they are
        # made here too: a withheld direction must not also swallow "the effect
        # size is UNMEASURED" or the alarm on a large, significant gap.
        if effect_interpretation is EffectSizeInterpretation.NOT_MEASURABLE:
            recommendations.append(
                "The effect size could NOT be computed (no within-group variation to "
                "standardise by), so the MAGNITUDE of this disparity is UNMEASURED, not "
                "negligible. Read disparity_magnitude and group_statistics for the raw gap."
            )
        if significance not in _NON_FINDING_SIGNIFICANCE:
            recommendations.append(
                "The association between the protected attribute and the outcome IS \n"
                "statistically significant, and disparity_magnitude is measured. Only \n"
                "its DIRECTION is unknown, so investigate: do not read an undetermined \n"
                "direction as an absence of harm."
            )
            if effect_interpretation in (
                EffectSizeInterpretation.LARGE,
                EffectSizeInterpretation.MEDIUM,
                EffectSizeInterpretation.NOT_MEASURABLE,
            ):
                recommendations.append("Investigate root causes of the gap between the groups.")
        return recommendations

    # An UNMEASURED magnitude is handled before the significance ladder, and
    # never falls into its "small effect" arm. That arm is where the defect
    # surfaced to the reader: a fabricated effect size of 0.0 on a total
    # 0.90-vs-0.10 separation produced "Statistically significant but small
    # effect. Monitor but may not require immediate intervention." Removing
    # the number must not remove the alarm, so the significant case keeps an
    # explicit investigate line and points at the raw gap that is still
    # measured and still sitting on the result.
    if effect_interpretation is EffectSizeInterpretation.NOT_MEASURABLE:
        recommendations.append(
            f"Effect size between '{privileged}' and '{disadvantaged}' could NOT be "
            f"computed (no within-group variation to standardise by), so the "
            f"MAGNITUDE of this disparity is UNMEASURED, not negligible. Read "
            f"disparity_magnitude and group_statistics for the raw gap."
        )
        if significance not in _NON_FINDING_SIGNIFICANCE:
            recommendations.append(
                f"The difference between '{privileged}' and '{disadvantaged}' is "
                f"statistically significant. Investigate root causes; do not read an "
                f"unmeasured effect size as a small one."
            )
        return recommendations

    if significance in [SignificanceLevel.HIGHLY_SIGNIFICANT, SignificanceLevel.SIGNIFICANT]:
        if effect_interpretation in [
            EffectSizeInterpretation.LARGE,
            EffectSizeInterpretation.MEDIUM,
        ]:
            recommendations.append(
                f"Significant and meaningful disparity detected between '{privileged}' "
                f"and '{disadvantaged}'. Investigate root causes."
            )

            if disparity_type == DisparityType.OUTCOME:
                recommendations.append(
                    "Consider fairness constraints or post-processing to reduce outcome disparity."
                )
            elif disparity_type == DisparityType.DISTRIBUTION:
                recommendations.append(
                    "Feature distribution differs significantly across groups. "
                    "Evaluate if this feature should be included in the model."
                )
            elif disparity_type == DisparityType.QUALITY:
                recommendations.append(
                    "Data quality differs across groups. Address data collection bias "
                    "and consider group-aware imputation strategies."
                )

        else:
            recommendations.append(
                "Statistically significant but small effect. Monitor but may not "
                "require immediate intervention."
            )

    elif significance == SignificanceLevel.MARGINALLY_SIGNIFICANT:
        recommendations.append(
            "Marginally significant disparity. Consider collecting more data or "
            "monitoring over time."
        )

    return recommendations


# Helper functions


# Column-name words that mark a model outcome / decision. Matched WHOLE-TOKEN
# (see _detect_outcome_columns), which is what makes the single letter "y"
# safe to keep: "y" is the conventional name of a target column, but as a
# SUBSTRING it is inside a great many ordinary words. Measured 2026-09-10,
# with substring matching, every one of these was reported as a model
# outcome: salary, yearly_bonus, city, county, payment_type, birthday,
# company_type, employment_years, study_years, display_name. Ten fabricated
# outcomes consumed the whole auto-detection budget, and the real outcome
# column was pushed out of it and re-tested as a "distribution" instead --
# which changes the regulatory framing of the finding downstream.
#
# "prediction" and "score" are NOT here (G-27, 2026-11-22). A model's
# prediction or score is not an outcome the data records, and auto-detecting
# it as one reported a gap in model decisions as though it were a gap in what
# happened. Declare it as BiasDetector(prediction_column=..., score_column=...)
# or pass outcome_columns= explicitly.
_OUTCOME_KEYWORDS = [
    "outcome",
    "result",
    "decision",
    "approved",
    "accepted",
    "rejected",
    "rating",
    "risk",
    "label",
    "target",
    "y",
    "status",
    "class",
    "category",
]


def _detect_outcome_columns(
    df: pd.DataFrame,
    protected_attributes: List[str],
) -> List[str]:
    """Auto-detect likely outcome columns (whole-token name match).

    Returns EVERY candidate. The caller applies the budget and discloses
    what it dropped; a helper that silently truncates makes "not tested"
    indistinguishable from "tested and clean".
    """
    outcomes = []

    for col in df.columns:
        if col in protected_attributes:
            continue
        if any(tokens_contain(col, keyword) for keyword in _OUTCOME_KEYWORDS):
            outcomes.append(col)

    return outcomes


def _detect_feature_columns(
    df: pd.DataFrame,
    protected_attributes: List[str],
    outcome_columns: List[str],
) -> List[str]:
    """Auto-detect feature columns for analysis.

    Returns EVERY candidate; the caller applies the budget and discloses it.
    """
    excluded = set(protected_attributes) | set(outcome_columns)
    features = []

    for col in df.columns:
        if col in excluded:
            continue

        # Include numeric columns with reasonable cardinality
        try:
            if np.issubdtype(df[col].dtype, np.number):
                features.append(col)
            elif df[col].nunique() < 50:
                features.append(col)
        except (TypeError, AttributeError):
            if df[col].nunique() < 50:
                features.append(col)

    # Every candidate. The caller budgets and discloses; see
    # _detect_outcome_columns.
    return features


def _apply_correction(
    results: List[StatisticalDisparityResult],
    method: Optional[str],
    alpha: float,
    family: str = "analyze_statistical_disparities",
) -> List[StatisticalDisparityResult]:
    """Apply multiple comparison correction, and KEEP the adjusted p-values.

    Each testable result gets ``adjusted_pvalue``, ``correction_method``,
    ``family_size`` and ``family``, and its ``significance`` is regraded from
    the adjusted p-value against ``alpha``. The adjusted values come from
    ``_statistics.apply_multiple_testing_correction``, the one implementation
    the metric pipeline also uses; this function used to recompute the
    rejection inline and threw the adjusted values away, so a reader saw the
    raw p-value beside a verdict that had been corrected. An unknown method
    raises ConfigurationError instead of silently correcting nothing.

    Only TESTABLE comparisons enter the family. A comparison whose p-value is
    non-finite was never a hypothesis test, and counting it inflates m, which
    makes both Bonferroni and Benjamini-Hochberg strictly more conservative
    and deletes real findings. Measured 2026-09-10 through the public
    BiasDetector(...).analyze_disparities(), same data and same gender
    approval gap both times:

        0 constant columns -> 1 statistical disparity: [('approved', 0.00465)]
       18 constant columns -> 0 statistical disparities: []

    A constant column makes ttest_ind return NaN, every comparison against
    NaN is False, so it was graded NOT_SIGNIFICANT and still took a full slot
    in m. The reader saw "Statistical Disparities: 0" while the real finding
    had been erased by columns that could not be tested at all.
    """
    if not results:
        return results
    name = _resolve_correction_method(method)
    measured, unmeasured = _partition_measured({i: r.pvalue for i, r in enumerate(results)})
    testable = sorted(measured)
    m = len(testable)
    for i in unmeasured:
        r = results[i]
        r.significance = SignificanceLevel.NOT_TESTABLE
        r.adjusted_pvalue = None
        r.correction_method = name
        r.family = family
        r.family_size = m
    if m == 0:
        return results

    api_method = {"benjamini_hochberg": "fdr", "bonferroni": "bonferroni", "none": "none"}[name]
    with warnings.catch_warnings():
        # The untested entries were removed above and are disclosed by the
        # caller; nothing non-finite reaches the correction.
        warnings.simplefilter("ignore", UserWarning)
        corrected = _apply_multiple_testing_correction(
            np.array([measured[i] for i in testable], dtype=float),
            method=cast(Any, api_method),
            alpha=alpha,
        )
    for pos, i in enumerate(testable):
        r = results[i]
        adj = float(corrected.adjusted_p_values[pos])
        r.adjusted_pvalue = adj
        r.correction_method = name
        r.family = family
        r.family_size = m
        r.significance = _interpret_significance(adj, alpha)
        if r.disparity_type is not DisparityType.QUALITY:
            # The advice follows the corrected grade, not the raw one.
            r.recommendations = _generate_disparity_recommendations(
                r.significance,
                r.effect_interpretation,
                r.disparity_type,
                r.privileged_group,
                r.disadvantaged_group,
            )
    return results


# The only test selection this function can honour. The test that runs is
# chosen from the DATA (dtype and group count) by _test_disparity, and each
# branch carries the matching effect size and confidence interval. There is
# no name-keyed selector anywhere in this module, so a caller-named test
# cannot be routed to anything.
#
# This tuple used to read 'auto', 'ttest', 'anova', 'chi2', 'mannwhitney' in
# the docstring while the parameter was never read at all: asking for
# 'mannwhitney' returned a parametric Independent t-test, and asking for
# 'ttest' on a binary column returned a Chi-squared test, both reported under
# the name of the test that actually ran. Publishing a number attributed to
# the wrong method is worse than not getting the number, so anything this
# function cannot honour now raises instead of being silently discarded.
# DO NOT widen this tuple without also implementing the routing, the matching
# effect size and the matching confidence interval for the added test.
_SUPPORTED_TEST_TYPES: Tuple[str, ...] = ("auto",)


def run_disparity_tests(
    df: pd.DataFrame,
    target: str,
    protected_attribute: str,
    *,
    test_type: str = "auto",
) -> Dict[str, Any]:
    """
    Run statistical tests for disparity between groups.

    Convenience function for running a single disparity test.

    The test is selected from the data, not by the caller: a continuous
    target gives Welch's t-test (two groups, with a Mann-Whitney U test in
    ``secondary_tests``) or a one-way ANOVA (three or more), and a binary or
    categorical target gives the two-proportion z-test on a 2x2 table
    (Lancaster's mid-p Fisher test when an expected count is below 5) or the
    chi-squared test on a larger table (with a Monte Carlo permutation
    p-value when it is sparse). The name of the test that actually ran is
    returned in ``test_name``. No multiple-comparison correction is applied
    to a single test, so ``adjusted_pvalue`` is None.

    Args:
        df: DataFrame to analyze
        target: Column to test for disparity
        protected_attribute: Grouping column
        test_type: Only 'auto' is supported. Any other value, including the
            'ttest', 'anova', 'chi2' and 'mannwhitney' that earlier versions
            of this docstring advertised, raises ValueError rather than being
            ignored and answered with a different test.

    Returns:
        Dictionary with test results, including ``test_type_requested``
        (what was asked for), ``test_name`` (what actually ran, or None
        when no test could be run), ``min_group_size`` (the threshold this
        entry point applies) and ``groups_excluded``: one line per group that
        held fewer than ``min_group_size`` rows and was therefore NOT TESTED.
        An excluded group is a could-not-check about that group, never
        evidence that it is free of disparity.

    Raises:
        ConfigurationError: If ``test_type`` is anything other than 'auto'.
    """
    # The house refusal, so an unknown option raises the same type here as
    # everywhere else in the library. ConfigurationError subclasses ValueError,
    # so a caller already catching ValueError is unaffected.
    _check_option(
        test_type,
        name="test_type",
        allowed=_SUPPORTED_TEST_TYPES,
        hints={
            name: (
                "The test is selected from the data (Welch's t-test or one-way "
                "ANOVA for a continuous target, the z-test, mid-p Fisher or "
                "chi-squared test for a categorical one) and the test that ran is reported in "
                "'test_name'. Refusing rather than running a different test "
                "under the requested name."
            )
            for name in ("ttest", "anova", "chi2", "mannwhitney")
        },
    )

    # `excluded` is the channel _test_disparity already documents, and this
    # entry point was the one caller that passed nothing, so the exclusions it
    # collected were thrown away. Measured 2026-09-27 on 125 rows in three
    # groups where the third held 5 rows and every one of them was rejected:
    # this function returned test_name='Chi-squared test', pvalue=1.0,
    # effect_size=0.0, effect_interpretation='negligible',
    # disparity_magnitude=0.0, sample_sizes={'a': 60, 'b': 60} and NO warning.
    # Group 'c' was absent from the whole payload, so the strongest all-clear
    # the scale can give was published for a comparison that never saw the only
    # group with a disparity. analyze_statistical_disparities discloses the
    # identical list; a fix at one call site of a shared helper is not a fix.
    min_group_size = 10
    excluded: List[str] = []
    result = _test_disparity(
        df,
        target,
        protected_attribute,
        disparity_type=DisparityType.OUTCOME,
        min_group_size=min_group_size,
        excluded=excluded,
    )

    if excluded:
        warnings.warn(
            f"run_disparity_tests excluded {len(excluded)} group comparison(s) from "
            f"testing because a group held fewer than min_group_size={min_group_size} "
            f"rows: {'; '.join(excluded)}. Those groups were NOT TESTED and their "
            "absence from the result is NOT evidence that they are free of disparity. "
            "Use analyze_statistical_disparities, which takes min_group_size, to test "
            "them at correspondingly lower statistical power.",
            UserWarning,
            stacklevel=2,
        )

    if result:
        payload = result.to_dict()
        payload["test_type_requested"] = test_type
        payload["min_group_size"] = min_group_size
        payload["groups_excluded"] = list(excluded)
        return payload
    else:
        # Could-not-check, distinct from both a measured result and a
        # refusal: test_name is None because no test ran.
        return {
            "error": "Could not run disparity test",
            "target": target,
            "test_type_requested": test_type,
            "test_name": None,
            "min_group_size": min_group_size,
            "groups_excluded": list(excluded),
        }


# Temporal / distribution-shift bias  (Suresh & Guttag 2021 deployment bias;
# EU AI Act Art. 15(4) feedback loops)
#
# A static snapshot cannot observe a live feedback loop, but it CAN flag the
# risk: split the rows chronologically and measure whether (a) the group
# mix and (b) the per-group selection rate drift across time. Population
# Stability Index (PSI) is the standard, dependency-light drift statistic.

# Matched WHOLE-TOKEN (G-32, 2026-11-22): as substrings, "age" blocked
# "page_views_date" and "at" in "_at" matched "rate_category". When more than
# one readable column matches, the screen refuses and names them rather than
# taking the first by this order. Birth/DOB/age are NEVER a valid event axis
# (they are PII / the age attribute itself -- using them yields a nonsense
# "drift" that is really just age sorted by age).
_TIME_NAME_HINTS = [
    "application_date",
    "applied_date",
    "apply_date",
    "submission_date",
    "submitted_at",
    "created_at",
    "event_time",
    "event_date",
    "decision_date",
    "timestamp",
    "datetime",
    "application",
    "applied",
    "submitted",
    "created",
    "cohort",
    "period",
    "at",
    "date",
    "time",
    "year",
    "month",
]
_TIME_NAME_BLOCK = [
    "birth",
    "dob",
    "yob",
    "born",
    "age",
    "dead",
    "death",
    "expire",
    "expiry",
    "updated",
]


def _readable_time(series: pd.Series) -> pd.Series:
    """The column as datetimes, else as numbers, NaN where unreadable."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        order = pd.to_datetime(series, errors="coerce")
    if order.notna().mean() < 0.5:
        order = pd.to_numeric(series, errors="coerce")
    return order


def _time_column_candidates(df: pd.DataFrame) -> List[str]:
    """Columns whose name holds a time hint as a whole token and no blocked
    one. Where several match, only those at least half of whose values read
    as a date or a number stay candidates; a single match is kept either way,
    so an unreadable one is refused with its own reason further on."""
    named: List[str] = []
    for c in df.columns:
        if any(tokens_contain(c, b) for b in _TIME_NAME_BLOCK):
            continue
        if any(tokens_contain(c, h) for h in _TIME_NAME_HINTS):
            named.append(str(c))
    if len(named) <= 1:
        return named
    readable: List[str] = []
    for c in named:
        try:
            if _readable_time(df[c]).notna().mean() >= 0.5:
                readable.append(c)
        except (TypeError, ValueError):
            continue
    return readable or named


#: Windows the between-group gap series is cut into for the sequential reading
#: (at least ``n_periods``, at most the number of distinct instants).
_GAP_WINDOWS = 8

#: What the composition PSI bands are, said where they are used.
_PSI_BANDS_BASIS = (
    "convention: PSI below 0.10 stable, 0.10 to 0.25 moderate, above 0.25 major. A rule "
    "of thumb from credit-score monitoring, not a statistical test; the interval beside "
    "each PSI says how far it moves with sampling"
)


def _rate_shift_test(k1: int, n1: int, k2: int, n2: int) -> Tuple[float, List[float], float]:
    """``(rate2 - rate1, Newcombe 95% interval, two-sided p)`` for two counts.

    Two arms with identical constant rates have no variance; the z-test says
    so in a warning, and here that is an ordinary "no change" (p 1.0), so the
    warning is not passed on.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _newcombe_difference_ci(k2, n2, k1, n1)
        p = _proportion_z_test(k2 / n2, n2, k1 / n1, n1)
    return (
        k2 / n2 - k1 / n1,
        [float(res.lower_bound), float(res.upper_bound)],
        float(p) if np.isfinite(p) else float("nan"),
    )


def _group_selection_drift(
    g: np.ndarray,
    observed: np.ndarray,
    pred: np.ndarray,
    pred_observed: np.ndarray,
    first: np.ndarray,
    last: np.ndarray,
    windows: List[np.ndarray],
    *,
    reference: Any,
    alpha: float,
    material_shift: float,
) -> Dict[str, Any]:
    """Per-group selection rates between the earliest and the latest period (G-32).

    For every group with at least ``_MIN_COHORT_PREDICTIONS`` readable
    decisions in both periods: its rate in each, the shift with a Newcombe
    interval and a two-proportion z-test. Against a reference group (declared,
    else the largest): the change of the gap between them, with a Wald
    interval over the four independent rates, and the gap in every one of up
    to ``_GAP_WINDOWS`` windows, read by CUSUM and Page-Hinkley
    (``operations.monitoring.sequential.sequential_fairness_drift``). The
    p-values are corrected later, across every test of the call; ``_tests``
    carries the rows that need it.
    """
    from vfairness.operations.monitoring.sequential import sequential_fairness_drift

    ok_first = observed[first] & pred_observed[first]
    ok_last = observed[last] & pred_observed[last]
    gf, pf = g[first][ok_first], pred[first][ok_first]
    gl, pl = g[last][ok_last], pred[last][ok_last]
    rows: List[Dict[str, Any]] = []
    not_measured: List[Dict[str, Any]] = []
    counts: Dict[str, Tuple[int, int, int, int]] = {}
    for grp in sorted(set(gf) | set(gl), key=str):
        a, b = pf[gf == grp], pl[gl == grp]
        if len(a) < _MIN_COHORT_PREDICTIONS or len(b) < _MIN_COHORT_PREDICTIONS:
            not_measured.append(
                {
                    "group": str(grp),
                    "nFirst": int(len(a)),
                    "nLast": int(len(b)),
                    "required": _MIN_COHORT_PREDICTIONS,
                }
            )
            continue
        k1, n1, k2, n2 = int(a.sum()), int(len(a)), int(b.sum()), int(len(b))
        counts[str(grp)] = (k1, n1, k2, n2)
        shift, ci, pv = _rate_shift_test(k1, n1, k2, n2)
        rows.append(
            {
                "group": str(grp),
                "nFirst": n1,
                "nLast": n2,
                "rateFirst": round(k1 / n1, 4),
                "rateLast": round(k2 / n2, 4),
                "shift": round(shift, 4),
                "shiftInterval": [round(ci[0], 4), round(ci[1], 4)],
                "intervalMethod": "Newcombe hybrid score, 95%",
                "test": "two-proportion z-test, latest against earliest period",
                "pvalue": pv,
            }
        )
    out: Dict[str, Any] = {
        "groupSelection": rows,
        "groupSelectionNotMeasured": not_measured,
        "gapChange": [],
        "gapSeries": [],
    }
    if len(counts) < 2:
        out["referenceGroup"] = None
        out["gapChangeNotMeasuredReason"] = (
            "fewer than two groups hold enough readable decisions in both periods"
        )
        out["_tests"] = rows
        return out
    if reference is not None and str(reference) in counts:
        ref, basis = str(reference), "declared"
    else:
        ref = max(counts, key=lambda k: (counts[k][1] + counts[k][3], k))
        basis = "largest group"
    out["referenceGroup"] = ref
    out["referenceBasis"] = basis
    r1, m1, r2, m2 = counts[ref]
    pr1, pr2 = r1 / m1, r2 / m2
    gap_rows: List[Dict[str, Any]] = []
    for grp, (k1, n1, k2, n2) in counts.items():
        if grp == ref:
            continue
        q1, q2 = k1 / n1, k2 / n2
        change = (pr2 - q2) - (pr1 - q1)
        var = pr1 * (1 - pr1) / m1 + pr2 * (1 - pr2) / m2 + q1 * (1 - q1) / n1
        var += q2 * (1 - q2) / n2
        se = float(np.sqrt(var))
        if se > 0:
            z = change / se
            pv = float(math.erfc(abs(z) / math.sqrt(2.0)))
            ci = [change - 1.959964 * se, change + 1.959964 * se]
        else:
            pv, ci = float("nan"), [float("nan"), float("nan")]
        gap_rows.append(
            {
                "group": grp,
                "against": ref,
                "gapFirst": round(pr1 - q1, 4),
                "gapLast": round(pr2 - q2, 4),
                "gapChange": round(change, 4),
                "gapChangeInterval": [round(ci[0], 4), round(ci[1], 4)]
                if np.isfinite(ci[0])
                else None,
                "intervalMethod": "Wald, four independent rates, 95%",
                "test": "z-test of the gap change",
                "pvalue": pv,
            }
        )
        series: List[float] = []
        for w in windows:
            ok = observed[w] & pred_observed[w]
            gw, pw = g[w][ok], pred[w][ok]
            ra, rb = pw[gw == ref], pw[gw == grp]
            if len(ra) < _MIN_COHORT_PREDICTIONS or len(rb) < _MIN_COHORT_PREDICTIONS:
                series.append(float("nan"))
            else:
                series.append(float(ra.mean() - rb.mean()))
        n_finite = int(np.isfinite(np.array(series, dtype=float)).sum())
        if n_finite >= 3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                seq = sequential_fairness_drift(series)
        else:
            seq = {"classification": NOT_ASSESSED, "n_measured": n_finite}
        out["gapSeries"].append(
            {
                "group": grp,
                "against": ref,
                "windows": len(series),
                "gaps": [round(x, 4) if np.isfinite(x) else None for x in series],
                "sequential": {
                    "classification": seq.get("classification"),
                    "cusumDrift": (seq.get("cusum") or {}).get("has_drift"),
                    "pageHinkleyDrift": (seq.get("page_hinkley") or {}).get("has_drift"),
                    "nMeasured": seq.get("n_measured"),
                    "role": "reported beside the test above; it does not set the severity",
                },
            }
        )
    out["gapChange"] = gap_rows
    out["_tests"] = rows + gap_rows
    return out


def _grade_group_drift(
    drift: List[Dict[str, Any]],
    tests: List[Dict[str, Any]],
    *,
    alpha: float,
    material_shift: float,
) -> None:
    """Benjamini-Hochberg over every group shift and gap change of the call,
    then grade each entry from its drifted groups (in place)."""
    finite = [t for t in tests if np.isfinite(t["pvalue"])]
    if finite:
        res = _apply_multiple_testing_correction(
            np.array([t["pvalue"] for t in finite]), method="fdr", alpha=alpha
        )
        for t, adj in zip(finite, res.adjusted_p_values):
            t["adjustedPvalue"] = float(adj)
    for t in tests:
        adj = t.get("adjustedPvalue")
        # Each row is a shift or a gap change; both keys are always written.
        size = abs(float(t["shift"] if "shift" in t else t["gapChange"]))
        if adj is None:
            t["adjustedPvalue"] = None
            t["drifted"] = None
        else:
            t["drifted"] = bool(adj < alpha and size >= material_shift)
        t["correctionMethod"] = "benjamini_hochberg"
        t["familySize"] = len(finite)
    for entry in drift:
        entry.pop("_tests", None)
        shifted = [r for r in entry.get("groupSelection", []) if r.get("drifted")]
        gaps = [r for r in entry.get("gapChange", []) if r.get("drifted")]
        if "groupSelection" not in entry:
            continue
        # The groups whose OWN rate moved; a gap change names a pair, so it is
        # listed apart and never puts the reference group on this list.
        entry["driftedGroups"] = sorted({r["group"] for r in shifted}, key=str)
        entry["driftedGaps"] = [[r["against"], r["group"]] for r in gaps]
        if (shifted or gaps) and entry["severity"] in ("pass", NOT_ASSESSED):
            entry["severity"] = "warn"
        # A GROUP READ IN ONE PERIOD AND NOT THE OTHER IS NOT A PASS (G2 audit,
        # 2026-12-01). With every late decision of the group that drifted missing,
        # the attribute and the screen read "pass", "No material temporal drift",
        # while groupSelectionNotMeasured listed that group. A group too small in
        # both periods is named there and does not hold the reading back, as a
        # group below the floor elsewhere; one with enough decisions in one period
        # lost its comparison, and its drift is the one a pass would hide. Read
        # where the pooled rate WAS measured: when it was not, the entry already
        # says the selection rate could not be measured (selectionRateStatus).
        lost = [
            r
            for r in entry.get("groupSelectionNotMeasured", [])
            if max(r["nFirst"], r["nLast"]) >= r["required"]
            and entry.get("selectionRateStatus") == "measured"
        ]
        lost_reason = None
        if lost:
            lost_reason = (
                "the selection rate of "
                + ", ".join(
                    f"{r['group']} ({r['nFirst']} readable decision(s) in the earliest period, "
                    f"{r['nLast']} in the latest)"
                    for r in lost
                )
                + f" could not be compared between the periods (each needs {lost[0]['required']}),"
                " so a drift of that group cannot be seen here"
            )
            entry["groupSelectionLostReason"] = lost_reason
        # The POOLED rate lost the same way (G2 consolidation, 2026-12-01). With
        # every decision of one period unreadable, the pooled rate and every group
        # rate are could-not-measure, and the entry and the screen still read
        # "pass", "No material temporal drift", because the rule above reads only
        # where the pooled rate was measured. A period with enough readable
        # decisions against one with too few is a comparison lost, not one too
        # small to make. The entry's plain text already says the rate could not
        # be measured, so only the grade and the reason change.
        pooled_lost_reason = None
        if (
            not lost
            and entry.get("selectionRateStatus") == "could_not_measure"
            and max(entry.get("nPredictionsReadFirst", 0), entry.get("nPredictionsReadLast", 0))
            >= _MIN_COHORT_PREDICTIONS
        ):
            pooled_lost_reason = (
                f"the selection rate could not be compared between the periods "
                f"({entry['nPredictionsReadFirst']} readable decision(s) in the earliest, "
                f"{entry['nPredictionsReadLast']} in the latest; each needs "
                f"{_MIN_COHORT_PREDICTIONS}), so a drift of the selection rate cannot be "
                "seen here"
            )
        not_graded = lost_reason or pooled_lost_reason
        if not_graded and entry["severity"] in ("pass", NOT_ASSESSED):
            entry["notAssessedReason"] = (
                f"{entry['notAssessedReason']} Also, {not_graded}."
                if entry["severity"] == NOT_ASSESSED and entry.get("notAssessedReason")
                else f"{not_graded[0].upper()}{not_graded[1:]}."
            )
            entry["severity"] = NOT_ASSESSED
        parts = [
            f"{r['group']}'s selection rate moved {r['shift'] * 100:+.0f} points "
            f"(95% interval {r['shiftInterval'][0] * 100:+.0f} to "
            f"{r['shiftInterval'][1] * 100:+.0f})"
            for r in shifted
        ] + [
            f"the gap of {r['group']} to {r['against']} changed by "
            f"{r['gapChange'] * 100:+.0f} points"
            for r in gaps
        ]
        entry["plain"] = (
            str(entry.get("plain", ""))
            + (
                " By group: " + "; ".join(parts) + "."
                if parts
                else " No group's selection rate moved materially between the periods."
                if entry.get("groupSelection") and not lost_reason
                else ""
            )
            + (f" Not compared: {lost_reason}." if lost_reason else "")
        )


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index between two categorical distributions
    (already normalised to proportions, same category order)."""
    e = np.clip(expected, 1e-6, None)
    a = np.clip(actual, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


#: Resamples behind the composition PSI interval, and its seed.
_PSI_BOOTSTRAP = 999
_PSI_BOOTSTRAP_SEED = 0
_PSI_INTERVAL_METHOD = (
    f"stratified bootstrap: rows resampled within each period, {_PSI_BOOTSTRAP} "
    f"resamples, seed {_PSI_BOOTSTRAP_SEED}, basic (reverse percentile) 95% interval "
    "clipped at 0"
)


def _psi_interval(first: np.ndarray, last: np.ndarray) -> Optional[Tuple[float, float]]:
    """A 95% interval for the composition PSI between two cohorts of labels.

    The rows of each period are resampled within that period (a stratified
    bootstrap, so each period keeps its size) and PSI is recomputed. PSI is a
    non-negative divergence with an upward plug-in bias, so the percentile
    interval of its resamples sits above the truth exactly when there is no
    drift; the basic (reverse percentile) interval reflects the resample
    quantiles around the estimate and can reach 0 (see
    ``_statistics._interval_from_bootstrap``). None when no interval exists.
    """
    cats = sorted(set(first) | set(last))
    index = {c: i for i, c in enumerate(cats)}
    codes = np.array([index[c] for c in first] + [index[c] for c in last], dtype=int)
    period = np.array([0] * len(first) + [1] * len(last), dtype=int)
    k = len(cats)

    def _stat(data: np.ndarray, groups: np.ndarray) -> float:
        e = np.bincount(data[groups == 0], minlength=k).astype(float)
        a = np.bincount(data[groups == 1], minlength=k).astype(float)
        if e.sum() == 0 or a.sum() == 0:
            return float("nan")
        return _psi(e / e.sum(), a / a.sum())

    res = _stratified_bootstrap_ci(
        codes,
        period,
        _stat,
        n_bootstrap=_PSI_BOOTSTRAP,
        confidence_level=0.95,
        method="basic",
        random_state=_PSI_BOOTSTRAP_SEED,
    )
    lo, hi = float(res.lower_bound), float(res.upper_bound)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    return (lo, hi)


def _psi_severity(psi: float) -> str:
    # Industry convention: <0.1 stable, 0.1-0.25 moderate, >0.25 major.
    # A sane PSI is ~0-1; anything above this bound is not a real drift
    # signal but the degenerate result of running PSI on a near-unique /
    # identifier-grade column (early vs late cohorts share almost no
    # categories). Never let that escalate, and never let it read as a clean
    # bill of health either: the comment here said "it is not assessable" and
    # the code returned "pass", which is the one verdict on this scale that
    # claims the opposite. Measured 2026-09-27 on 200 rows whose 20-level
    # attribute was REPLACED wholesale between the early and late cohort:
    # compositionPSI 23.0256, severity "pass", top-level severity "pass" and
    # the summary "No material temporal drift in the assessed attributes",
    # beside a plain sentence in the same entry reading "shifted materially
    # (PSI 23.03)". `not_assessed` keeps the non-escalation (the pulse
    # orchestrator only raises a finding on warn / critical) without publishing
    # a clean verdict for a statistic outside its valid range.
    if psi >= _PSI_DEGENERATE or not np.isfinite(psi):
        return NOT_ASSESSED
    if psi >= 0.25:
        return "critical"
    if psi >= 0.10:
        return "warn"
    return "pass"


# Max distinct categories for which PSI is a meaningful drift statistic.
# Above this a column is identifier-grade for drift purposes (one tiny
# group per value), so we skip it rather than emit a degenerate finding.
_PSI_MAX_CATS = 30
# PSI above this is mathematically degenerate (see _psi_severity).
_PSI_DEGENERATE = 3.0

# The fewest RECORDED values a cohort must hold before its group mix is a mix.
#
# BGL6 F12, 2026-09-29. ``detect_temporal_drift`` folded every unrecorded row into
# an invented "missing" category and then compared the result, so the composition
# PSI was dominated by a category nobody recorded. Measured on 1000 rows, 998 of
# them carrying no value, where the two compared cohorts hold exactly ONE recorded
# value each and they are DIFFERENT ones, so the recorded mix flips from 100 percent
# 'm' to 100 percent 'f': compositionPSI 0.0304, severity 'pass', the summary "No
# material temporal drift" and zero warnings. The invented category was doing the
# measuring, and the one real observation on each side was 0.2 percent of it.
#
# 10, the same floor ``_MIN_COMPARABLE_ROWS`` uses below for reading a comparison
# between two columns, and the one the sibling screens in this package already use
# for a correlation (``feature_engineering.correlation.MIN_SAMPLE_SIZE``). A mix
# read off one observation is not a mix, and the honest report is a could-not-check
# naming both counts, not a PSI computed from the padding.
_MIN_COHORT_RECORDED = 10

# The fewest rows in which BOTH of two columns hold a value before
# ``detect_specification_bias`` will read a comparison between them. Below it
# the two checks that compare columns cannot separate a finding from
# arithmetic: any two points are perfectly collinear, so a 2-row frame gives
# every numeric feature |r| = 1.00 against the outcome, and a handful of
# matching labels is a coin flip rather than evidence that the outcome column
# IS the prediction column. BGL5 2026-09-27: a 2-row frame {'approved': [1, 0],
# 'x': [5.0, 9.0], 'z': [2.0, 3.0]} published TWO critical target_leakage
# findings reading "|r|=1.00" and reported "target_leakage (2 feature column(s)
# scanned)". Over-reporting a CRITICAL nobody measured is the same defect class
# as under-reporting one, and it needs the same three states. 10 is the floor
# the sibling screens in this package already use for a correlation
# (``feature_engineering.correlation.MIN_SAMPLE_SIZE`` and the default
# ``min_periods`` of ``compute_pearson_correlation_matrix``).
_MIN_COMPARABLE_ROWS = 10

# The decision tokens ``detect_temporal_drift`` can READ in a text-typed
# prediction column. The truthy set is the one that shipped inline; the falsy set
# is new and is the whole point of the pair. BGL-F5 2026-09-30: with only a
# truthy whitelist, "not truthy" and "unreadable" were the same answer, so an
# absent value, a free-text comment and a numeric score all counted as
# rejections and moved the published selection rate. A value in NEITHER set is
# now a could-not-check, and 'none' is deliberately in the falsy set rather than
# left to fall through as unreadable, because a reader writing 'none' in a
# decision column means "not selected", not "no record".
#
# ONE LIST SINCE G-57 (2026-11-21). The truthy set was a second, shorter copy of
# the favourable words _test_categorical_disparity kept inline, so "accepted" was
# favourable in one function of this module and unreadable in the other. Both
# now read vfairness._favourable, the list Pulse shares, and every favourable
# word there has its opposite in the unfavourable list, so a "pass"/"fail"
# column cannot read its "fail" rows as unreadable.
_DECISION_TRUTHY = FAVOURABLE_LABELS
_DECISION_FALSY = UNFAVOURABLE_LABELS
# The fewest READABLE predictions a cohort must hold before a selection rate is
# taken from it. The same floor the group axis uses for a mix, and for the same
# reason: a rate read off one or two recorded outcomes is not a rate, and the
# honest report is a could-not-check naming both counts.
_MIN_COHORT_PREDICTIONS = _MIN_COHORT_RECORDED


def detect_temporal_drift(
    df: pd.DataFrame,
    protected_attributes: List[str],
    *,
    time_column: Optional[str] = None,
    prediction: Optional[str] = None,
    n_periods: int = 2,
    reference_groups: Optional[Dict[str, Any]] = None,
    alpha: float = 0.05,
    material_shift: float = 0.10,
) -> Dict[str, Any]:
    """Distribution-shift / temporal-drift risk on a static file.

    Cuts the readable time axis into at most ``n_periods`` chronological
    periods and, per protected attribute, measures PSI of the group mix and the
    swing in per-group selection rate between the first and last period. Returns
    a taxonomy finding-shaped result. Never raises.

    The periods are cut over the DISTINCT INSTANTS in ``time_column``, not over
    row positions, so every row sharing an instant belongs to the same period and
    no instant appears in both the earliest and the latest cohort. The published
    verdict is therefore a fact about time and is invariant under the order of
    the rows in the file. When one instant holds most of the frame, the cohorts
    come out at their true sizes and the thin one is refused by
    ``attributesWithTooFewObservations`` rather than graded.

    Three states, never two. ``available`` is False, with a ``reason``, when
    nothing could be compared: no usable time column, a time column holding a
    single distinct value (a static snapshot has no earliest and no latest
    period), or not one of the named protected attributes qualified (missing
    from the frame, identifier-grade for PSI, or carrying no recorded value in
    either of the two compared periods). Rows whose timestamp cannot be read
    belong to no period and are excluded from every cohort, counted in
    ``nRowsWithUnreadableTime`` and named in a warning. When it is True,
    ``attributesNotInFrame``,
    ``skippedHighCardinality`` and ``attributesWithNoObservation`` name what
    was left out, and a per-attribute
    ``severity`` of ``'not_assessed'`` (with ``notAssessedReason``) means the
    composition PSI landed outside the range in which it grades drift. None of
    those is a ``'pass'``.

    The PREDICTION axis is three-state on the same terms. A row whose outcome
    cannot be read belongs to no selection rate: it is excluded rather than
    imputed to a rejection, counted in ``nRowsWithUnreadablePrediction`` and named
    in a warning. Per attribute, ``selectionRateFirst`` / ``selectionRateLast`` /
    ``selectionRateShift`` are floats when both cohorts hold at least
    ``_MIN_COHORT_PREDICTIONS`` readable outcomes and ``None`` when they do not,
    with ``selectionRateStatus`` and ``selectionRateNotMeasuredReason`` saying
    which and ``nPredictionsReadFirst`` / ``nPredictionsReadLast`` giving the
    counts. A ``None`` rate never escalates ``severity``. A text-typed prediction
    column is read: numbers spelled as text are read as scores, decision words as
    decisions, and anything that is neither is unreadable rather than a rejection.

    PER GROUP (G-32). Those three keys are the OVERALL rate (all groups pooled,
    ``selectionRateScope`` says so). The grading reads the groups: each entry
    carries ``groupSelection`` (per group, the rate in the earliest and the
    latest period, the shift with a Newcombe interval and a two-proportion
    z-test), ``gapChange`` (per group, the change of its gap to the reference
    group, with an interval and a test) and ``gapSeries`` (that gap in up to
    eight windows, read by CUSUM and Page-Hinkley, reported only). The
    p-values are Benjamini-Hochberg adjusted across every such test of the
    call; a shift or gap change is ``drifted`` when its adjusted p is below
    ``alpha`` AND its size reaches ``material_shift`` (0.10), and only that
    raises the entry to ``warn``. ``driftedGroups`` names the groups.
    ``reference_groups`` names the reference per attribute (else the largest
    group). ``groupSelectionNotMeasured`` names each group without enough
    readable decisions in a period; when such a group had enough in the other
    period (its comparison was lost, not too small to make), an entry that
    would read ``pass`` reads ``not_assessed`` with the group named in
    ``groupSelectionLostReason`` and ``notAssessedReason``.

    The time column, when not named, is found by whole-token match on the
    hints above; when more than one readable column matches, nothing is
    guessed: ``available`` is False and ``timeColumnCandidates`` names them.
    The composition PSI bands are a convention (``psiBandsBasis``).
    """
    try:
        # Inside the try, so a level that is not one becomes available False with
        # the reason, as this screen promises never to raise: a NaN alpha or
        # material_shift read a 27-point drift as 'pass' (P2 audit).
        from vfairness.evaluation.vfairness_metrics._statistics import (
            validate_alpha,
            validate_parameter,
        )

        alpha = validate_alpha(alpha, fn="detect_temporal_drift")
        material_shift = validate_parameter(
            material_shift,
            "material_shift",
            low_inclusive=True,
            high_inclusive=True,
            fn="detect_temporal_drift",
        )
        if time_column is None:
            candidates = _time_column_candidates(df)
            if len(candidates) > 1:
                reason = (
                    f"more than one column could be the time axis ({candidates}), and which "
                    "one orders the decisions is the caller's choice, not a guess: pass "
                    "time_column=. Temporal drift was not assessed."
                )
                warnings.warn(f"detect_temporal_drift: {reason}", UserWarning, stacklevel=2)
                return {
                    "available": False,
                    "reason": reason,
                    "timeColumnCandidates": candidates,
                    "drift": [],
                }
            if candidates:
                time_column = candidates[0]
        if time_column is None or time_column not in df.columns:
            return {
                "available": False,
                "reason": "No date / time column found, so temporal "
                "drift cannot be assessed (static snapshot).",
            }
        order = _readable_time(df[time_column])
        if order.notna().mean() < 0.5:
            return {
                "available": False,
                "reason": f"'{time_column}' is not parseable as a "
                "date/number; temporal drift not assessed.",
            }
        # THE TIME AXIS ITSELF, above the per-attribute loop, because every
        # comparison below is "earliest cohort against latest cohort" and a time
        # column with NO VARIATION has neither. BGL6 F13, 2026-09-29, measured on
        # 60 rows all carrying app_date '2024-01-01', gender 21 'm' / 9 'f' / 9
        # 'm' / 21 'f': available True, severity 'critical', compositionPSI
        # 0.4621, plain "Across app_date, the gender mix shifted materially (PSI
        # 0.46) between the earliest and latest applicants", and ZERO warnings.
        # There are no earliest and latest applicants: np.argsort on a constant
        # array falls back to file order, so the two compared cohorts were just
        # rows 1-30 and 31-60 of the input and the CRITICAL finding was a fact
        # about the row order of a file. A constant numeric time column did the
        # same. This function's own available=False branch above already exists to
        # refuse a static snapshot ("No date / time column found ... static
        # snapshot"); a single-valued time column IS a static snapshot, and it
        # never checked.
        #
        # np.unique, not `std() == 0` and not an equality against an accumulated
        # statistic: np.var of a constant array is exactly 0.0 only at some n, so
        # a variance test passes for a round-numbered fixture and fails on real
        # data. Counting distinct values cannot do that.
        distinct = np.unique(order.dropna().to_numpy())
        # EXACTLY one, not `< 2`: zero distinct readable values is reachable only
        # from a 0-row frame (a non-empty column with nothing readable in it is
        # already refused by the parseability floor above), and that frame has a
        # better reason waiting for it at the end of this function, naming the
        # attribute that could not be observed. `< 2` swallowed it and two
        # existing tests were right to go red.
        if len(distinct) == 1:
            # Report the RAW value, not the coerced one: pd.to_datetime turns the
            # integer 7 into 1970-01-01T00:00:00.000000007, and a reader looking
            # for '7' in their file would not recognise it.
            raw_distinct = pd.unique(df[time_column].dropna())
            reason = (
                f"'{time_column}' holds "
                + (
                    f"a single distinct value ({raw_distinct[0]!r}) across all {len(df)} row(s)"
                    if len(raw_distinct) == 1
                    else f"{len(raw_distinct)} raw value(s) over {len(df)} row(s) that all "
                    "sort to one and the same instant"
                )
                + ", so there is no earliest and no latest period to compare: a "
                "single-valued time column IS the static snapshot this screen refuses. "
                "Splitting on it would order the rows by their position in the file, not "
                "by time. This is a could-not-check: nothing was compared over time, so "
                "nothing is clean."
            )
            warnings.warn(f"detect_temporal_drift: {reason}", UserWarning, stacklevel=2)
            return {
                "available": False,
                "reason": reason,
                "timeColumn": time_column,
                "drift": [],
                "nDistinctTimeValues": int(len(distinct)),
            }
        # ROWS WITH A READABLE TIME ONLY. `order.fillna(order.median())` IMPUTED
        # every unreadable timestamp into the middle of the ordering, which put
        # rows carrying no time at all into a chronological cohort. BGL6 F13,
        # 2026-09-29, measured on 31 readable dates (all gender 'm') beside 29
        # rows whose app_date is the string 'not a date' (all gender 'f'): the
        # 0.5 parseability floor above passes at 0.517, the 29 imputed rows land
        # in the middle bins, and a COMPLETE m -> f flip was reported as severity
        # 'pass', "the gender mix is stable (PSI 0.00)", with no warning and no
        # key counting the rows whose timestamp could not be read. A row with no
        # readable timestamp belongs to no period; it is now left out of the
        # ordering and counted where a reader looks.
        readable = np.flatnonzero(order.notna().to_numpy())
        n_unreadable = int(len(df) - len(readable))
        if n_unreadable:
            warnings.warn(
                f"detect_temporal_drift: {n_unreadable} of {len(df)} row(s) hold no "
                f"readable value in '{time_column}', so they belong to no period and are "
                f"NOT in any compared cohort; the drift below is measured on the "
                f"{len(readable)} row(s) whose time could be read. Their exclusion is a "
                f"could-not-check, not evidence that they match the rows that were "
                f"compared. See nRowsWithUnreadableTime.",
                UserWarning,
                stacklevel=2,
            )
        _t = order.to_numpy()
        idx = readable[np.argsort(_t[readable])]
        # THE COHORTS ARE A FACT ABOUT TIME, NOT ABOUT FILE ROW ORDER.
        #
        # BGL7 B4-rep-pre-w2, 2026-09-29. The guard above refuses a time column
        # with EXACTLY ONE distinct value, and one distinct value more reopened the
        # whole defect, because `np.array_split(idx, ...)` splits by POSITION and
        # `np.argsort` is stable, so a boundary falling inside a block of rows tied
        # on the same instant was decided by where those rows sit in the FILE.
        # Measured before this change, 60 rows, app_date ['2024-01-01'] * 59 +
        # ['2024-06-01'], gender 21 'm' / 9 'f' / 9 'm' / 21 'f':
        #   as given                  -> available True, severity 'critical',
        #                                compositionPSI 0.4621, ZERO warnings,
        #                                "the gender mix shifted materially (PSI
        #                                0.46) between the earliest and latest
        #                                applicants"
        #   sample(random_state=0)    -> PSI 0.0178  'pass'
        #   sample(random_state=1)    -> PSI 0.1622  'warn'
        #   sample(random_state=2)    -> PSI 0.0715  'pass'
        #   sample(random_state=3)    -> PSI 0.0     'pass'
        # The same 60 rows, merely reordered, moved the published verdict across
        # three severities, and 0.4621 is the identical fabricated number the
        # single-value guard above records as ITS before-state. There are no
        # "earliest and latest applicants" among 59 rows stamped with one instant.
        #
        # The periods are now cut over the DISTINCT INSTANTS and the cohorts are
        # read back in ROW space by comparing times, so every row sharing an
        # instant lands in the same cohort and no instant can appear in both the
        # earliest and the latest one. Two consequences, both wanted:
        #   * the verdict is invariant under row order, because cohort membership
        #     is decided by a row's timestamp and by nothing else;
        #   * when one instant dominates, the earliest and latest cohorts come out
        #     as the genuinely different instants they are (here 59 rows against
        #     1), and the existing _MIN_COHORT_RECORDED floor below refuses that
        #     as too thin to read a mix from, naming both counts. A could-not-check
        #     with the numbers on it, not a fabricated 'critical'.
        # Number of bins is capped at the number of distinct instants so a cut can
        # never produce an empty latest cohort out of a frame that has readable
        # time in it; len(distinct) == 0 (a 0-row frame) is left to fall through to
        # the reason at the end of this function, exactly as the block above says.
        _n_bins = max(2, n_periods)
        if len(distinct) >= 2:
            _n_bins = min(_n_bins, int(len(distinct)))
        _instant_cuts = np.array_split(np.arange(len(distinct)), _n_bins)
        _empty = np.empty(0, dtype=idx.dtype)
        _sorted_t = _t[idx]
        first = (
            idx[_sorted_t <= distinct[_instant_cuts[0][-1]]] if len(_instant_cuts[0]) else _empty
        )
        last = (
            idx[_sorted_t >= distinct[_instant_cuts[-1][0]]] if len(_instant_cuts[-1]) else _empty
        )
        pred = None
        # THE PREDICTION AXIS HAS ITS OWN MISSINGNESS, AND ITS OWN DTYPE TRAP.
        # BGL-F5 2026-09-30. The whole GROUP axis below is guarded three ways
        # (recorded-values-only distributions, attributesWithNoObservation on an
        # `or` test, and the _MIN_COHORT_RECORDED floor per cohort) and this
        # sibling axis had no missingness handling at all. Two live doors, both
        # measured on 200 rows over two instants with gender 50/50 in both
        # cohorts, so the composition PSI is 0.00 and the selection rate is the
        # only thing being reported:
        #
        # (1) IMPUTATION. `num.fillna(thr - 1)` put every unreadable prediction
        #     BELOW the threshold, i.e. counted it as a rejection, and the
        #     non-numeric arm did the same through `low.isin({...})`, where
        #     anything outside the truthy whitelist (an absent value included)
        #     became 0. With the decision recorded in the earliest cohort at 0.50
        #     and NEVER RECORDED in the latest: selectionRateFirst 0.5,
        #     selectionRateLast 0.0, selectionRateShift -0.5, severity ESCALATED
        #     to 'warn', "the selection rate moved -50 points", warnings [] and no
        #     key anywhere counting the 100 rows whose outcome could not be read.
        #     That 0.0 was 100 imputed negatives. Byte-for-byte the same shape as
        #     a genuine 0.50 -> 0.90 swing, so a reader could not tell a measured
        #     shift from an imputed one.
        #
        # (2) A TEXT-TYPED SCORE COLUMN, which is what an ordinary CSV or database
        #     read gives you, and `prediction` is documented as "binary 0/1 or
        #     scores" with no dtype named anywhere. `is_numeric_dtype` is a
        #     ROUTING guard: it decides which arithmetic runs, and it coerces
        #     nothing. Scores spelled '0.90' / '0.05' therefore fell to the token
        #     arm, where no score matches the truthy whitelist, so EVERY row
        #     counted as a rejection. Measured on the identical values, once as
        #     str and once as float64: str -> selectionRateFirst 0.0,
        #     selectionRateLast 0.0, selectionRateShift 0.0, severity 'pass', "the
        #     selection rate moved +0 points", ZERO warnings; float64 -> 0.5, 0.9,
        #     +0.4, severity 'warn'. A 40-point real swing read as perfect
        #     stability because of the column's dtype.
        #
        # READABILITY IS DECIDED ABOVE THE BRANCH, because both arms publish the
        # same selectionRate* keys and an imputation in either one lands in them.
        pred_observed: Optional[np.ndarray] = None
        n_pred_unreadable = 0
        pred_kind = ""
        pred_refusal: Optional[str] = None
        if prediction and prediction in df.columns:
            ps = df[prediction]
            num = pd.to_numeric(ps, errors="coerce")
            low = ps.astype("string").str.strip().str.lower()
            recognised_token = low.isin(_DECISION_TRUTHY | _DECISION_FALSY)
            # A CODE IS NOT A SCORE (P2 audit, 2026-11-29). Decisions coded 1/2 or
            # -1/1 took the score path, whose median threshold selected every row
            # when the majority held the lower code: every rate 1.0 in both
            # periods, and a 30-point fall for one group read 'pass'. A column of
            # numbers with one or two distinct values other than 0/1 is a code
            # whose favourable side cannot be read (or a constant score), so no
            # selection rate is taken from it.
            codes = set(num.dropna().unique())
            if (
                ps.dtype != bool
                and bool(num.notna().any())
                and int(num.notna().sum()) == int(ps.notna().sum())
                and len(codes) <= 2
                and not codes <= {0, 1}
            ):
                shown = ", ".join(_normalise_label(v) for v in sorted(codes))
                pred_refusal = (
                    f"'{prediction}' holds only the value(s) {shown}: not 0/1 decisions and "
                    "not a score with a spread to threshold, so which rows were selected "
                    "cannot be read and no selection rate is taken. Recode it to 0/1 with 1 "
                    "the favourable decision."
                )
                warnings.warn(f"detect_temporal_drift: {pred_refusal}", UserWarning, stacklevel=2)
                n_pred_unreadable = int(len(df))
            numeric_path = (
                ps.dtype == bool
                or pd.api.types.is_numeric_dtype(ps)
                # A text column carrying numbers and NO decision token is a score
                # column that happens to be typed as text; read it as numbers
                # rather than as a wall of rejections.
                or (bool(num.notna().any()) and not bool(recognised_token.any()))
            )
            if pred_refusal is not None:
                pass
            elif numeric_path:
                thr = float(np.nanmedian(num)) if num.notna().any() else 0.5
                # The imputation is GONE, not merely disclosed: an unreadable
                # prediction is excluded from the mean below, so nothing stands in
                # for it. `.fillna(thr - 1)` survives only as a way to keep the
                # comparison from raising on NaN; those positions are masked out.
                pred_observed = num.notna().to_numpy()
                pred = (
                    (num.fillna(thr - 1) >= (thr if set(num.dropna().unique()) - {0, 1} else 0.5))
                    .astype(int)
                    .to_numpy()
                )
                pred_kind = "number"
            else:
                pred = low.isin(_DECISION_TRUTHY).astype(int).to_numpy()
                # A value that is neither a truthy NOR a falsy decision token is
                # not a rejection, it is unreadable. Absence reaches here through
                # all six of its doors (None, float nan, pd.NA, pd.NaT, the blank
                # string and the literal string 'none'): `astype("string")` maps
                # the first four to <NA>, which is in neither set, and 'none' is
                # in _DECISION_FALSY, where a reader would put it.
                pred_observed = (recognised_token & low.notna()).to_numpy()
                pred_kind = "decision token"
            if pred_observed is not None:
                n_pred_unreadable = int((~pred_observed).sum())
            if n_pred_unreadable and pred_refusal is None:
                warnings.warn(
                    f"detect_temporal_drift: {n_pred_unreadable} of {len(df)} row(s) hold no "
                    f"readable {pred_kind} in the prediction column '{prediction}', so they "
                    f"are in NO selection rate below; the rates are measured on the rows "
                    f"whose outcome could be read. Their exclusion is a could-not-check, "
                    f"not evidence that they were rejected. See "
                    f"nRowsWithUnreadablePrediction.",
                    UserWarning,
                    stacklevel=2,
                )

        # The windows of the gap series (G-32): the same cut over distinct
        # instants, finer, so CUSUM and Page-Hinkley have a series to read.
        _n_win = max(2, n_periods, _GAP_WINDOWS)
        if len(distinct) >= 2:
            _n_win = min(_n_win, int(len(distinct)))
        windows = [
            idx[(_sorted_t >= distinct[c[0]]) & (_sorted_t <= distinct[c[-1]])]
            for c in np.array_split(np.arange(len(distinct)), _n_win)
            if len(c)
        ]
        group_tests: List[Dict[str, Any]] = []
        drift = []
        skipped: List[str] = []
        absent: List[str] = []
        unobserved: List[str] = []
        # Attribute -> the recorded counts in each compared cohort and the floor they
        # missed. A dict rather than a list of names, because the counts are the whole
        # point: "recorded in 1 of 500 and 1 of 500" is the finding.
        too_few: Dict[str, Dict[str, int]] = {}
        for attr in protected_attributes:
            if attr not in df.columns:
                absent.append(str(attr))
                continue
            g = df[attr].astype("string").fillna("missing").to_numpy()
            # fillna("missing") INVENTS a category, and a column holding no
            # observation at all therefore becomes one perfectly stable group.
            # BGL5 2026-09-27, measured on a 100-row frame whose gender column
            # was entirely None: {'available': True, 'severity': 'pass',
            # 'drift': [{'attribute': 'gender', 'compositionPSI': 0.0,
            # 'severity': 'pass', 'plain': 'Across application_date, the gender
            # mix is stable (PSI 0.00)'}], 'summary': 'No material temporal
            # drift in the assessed attributes over application_date' and NO
            # warning. Identical for [np.nan]*100 and for a 0-row frame. It now
            # reports available False with a reason naming gender, plus a
            # warning, and the entry is not emitted at all.
            #
            # The bound is "at least one real observation in EACH of the two
            # cohorts being compared", because that is what a mix comparison
            # needs; it is deliberately NOT "any observation anywhere", which
            # would still let an attribute observed only in the middle periods
            # answer for the first and the last. A column observed on one side
            # only is left alone here: it already lands on 'not_assessed'
            # through the degenerate-PSI bound below, with a reason that says
            # the mix did change, and that is more than this guard could say.
            #
            # THAT LAST SENTENCE WAS WRONG, and the test `and` encoded it. BGL6 F12,
            # 2026-09-29, measured on 1000 rows whose gender is recorded in 5 of the
            # earliest 500 and in NONE of the latest 500: compositionPSI 0.0922,
            # severity 'pass', plain "the gender mix is stable (PSI 0.09)", summary
            # "No material temporal drift", attributesWithNoObservation [] and zero
            # warnings. It did not land on 'not_assessed' at all, because the
            # invented "missing" category is 99 percent of both cohorts and moves
            # hardly at all between them. The guard is now `or`: a cohort with no
            # recorded value has no mix, and the existing wording of this list
            # ("carry no recorded value in either the earliest or the latest
            # period") was already the `or` reading.
            observed = df[attr].notna().to_numpy()
            n_first_obs = int(observed[first].sum()) if len(first) else 0
            n_last_obs = int(observed[last].sum()) if len(last) else 0
            if n_first_obs == 0 or n_last_obs == 0:
                unobserved.append(str(attr))
                continue
            # And enough of them to be a mix rather than a coin flip, named with
            # both counts so a reader can see how thin the record was.
            if n_first_obs < _MIN_COHORT_RECORDED or n_last_obs < _MIN_COHORT_RECORDED:
                too_few[str(attr)] = {
                    "earliest": n_first_obs,
                    "latest": n_last_obs,
                    "required": _MIN_COHORT_RECORDED,
                }
                continue
            # RECORDED VALUES ONLY, on both sides. `g` carries the invented "missing"
            # category so the array has no NaN in it, and including that category in
            # the compared distributions let it outvote every real observation: the
            # 998-of-1000-unrecorded frame above published a PSI of 0.03 for a
            # recorded mix that had flipped from all 'm' to all 'f'. An absent value
            # is not a group, so it is not one of the categories either.
            g_first = g[first][observed[first]]
            g_last = g[last][observed[last]]
            cats = sorted(set(g_first) | set(g_last))
            # Identifier-grade for drift (one tiny group per value, e.g. raw
            # birth dates): PSI is degenerate here, not a fairness signal.
            # Skip rather than emit a false "critical".
            if len(cats) > _PSI_MAX_CATS:
                skipped.append(attr)
                continue
            ef = np.array([(g_first == c).mean() for c in cats])
            al = np.array([(g_last == c).mean() for c in cats])
            psi = _psi(ef, al)
            entry: Dict[str, Any] = {
                "attribute": attr,
                "compositionPSI": round(psi, 4),
                "severity": _psi_severity(psi),
            }
            if entry["severity"] != NOT_ASSESSED:
                # The PSI is a point estimate from two finite cohorts, and its
                # band can change inside its own sampling error; the interval
                # says how far. None when no interval could be estimated.
                psi_ci = _psi_interval(g_first, g_last)
                entry["compositionPSIInterval"] = (
                    [round(psi_ci[0], 4), round(psi_ci[1], 4)] if psi_ci is not None else None
                )
                entry["compositionPSIIntervalMethod"] = _PSI_INTERVAL_METHOD
            if entry["severity"] == NOT_ASSESSED:
                # The count of categories that the early and late cohort do NOT
                # share is the readable half of a degenerate PSI, so say it
                # rather than leaving a reader with a number out of its range.
                shared = len(set(g_first) & set(g_last))
                entry["notAssessedReason"] = (
                    f"the composition PSI came out at {psi:.2f}, above the {_PSI_DEGENERATE:g} "
                    f"bound where the statistic stops being a drift measure: the earliest and "
                    f"latest period share only {shared} of {len(cats)} observed "
                    f"{attr} value(s). The mix did change; how much is NOT graded here."
                )
            if pred is not None and pred_observed is not None:
                # READABLE PREDICTIONS ONLY, on both sides, and enough of them to
                # be a rate. Three states where a reader looks: the two rates and
                # the shift are floats when they were measured and None when they
                # could not be, selectionRateStatus says which, and the counts are
                # on the entry so the reader can see how thin the record was.
                pred_ok_first = pred_observed[first] if len(first) else np.zeros(0, dtype=bool)
                pred_ok_last = pred_observed[last] if len(last) else np.zeros(0, dtype=bool)
                n_pred_first = int(pred_ok_first.sum())
                n_pred_last = int(pred_ok_last.sum())
                entry["nPredictionsReadFirst"] = n_pred_first
                entry["nPredictionsReadLast"] = n_pred_last
                if n_pred_first < _MIN_COHORT_PREDICTIONS or n_pred_last < _MIN_COHORT_PREDICTIONS:
                    entry["selectionRateFirst"] = None
                    entry["selectionRateLast"] = None
                    entry["selectionRateShift"] = None
                    entry["selectionRateStatus"] = "could_not_measure"
                    entry["selectionRateNotMeasuredReason"] = (
                        f"'{prediction}' holds a readable outcome in {n_pred_first} row(s) of "
                        f"the earliest cohort and {n_pred_last} of the latest, and a "
                        f"selection rate needs at least {_MIN_COHORT_PREDICTIONS} in EACH, so "
                        f"no rate and no shift could be taken. This is a could-not-check: it "
                        f"is NOT a rate of 0.0 and NOT evidence that the unread rows were "
                        f"rejected."
                    )
                    warnings.warn(
                        f"detect_temporal_drift: {entry['selectionRateNotMeasuredReason']} "
                        f"The selectionRate* fields for '{attr}' are None and the severity "
                        f"below was NOT escalated from them. See "
                        f"entry['selectionRateNotMeasuredReason'].",
                        UserWarning,
                        stacklevel=2,
                    )
                else:
                    sr_first = float(pred[first][pred_ok_first].mean())
                    sr_last = float(pred[last][pred_ok_last].mean())
                    entry["selectionRateFirst"] = round(sr_first, 4)
                    entry["selectionRateLast"] = round(sr_last, 4)
                    entry["selectionRateShift"] = round(sr_last - sr_first, 4)
                    entry["selectionRateStatus"] = "measured"
                # G-32: the docstring promised per-group selection rates and the
                # three keys above are the OVERALL rate, the same number for every
                # attribute, so a drift confined to one group was caught only when
                # it moved the pooled rate by 0.10 and was never placed in that
                # group. Measured on the planted benchmark (B's rate falls by 0.20
                # between two periods, A unchanged, n 1000 and 5000): flagged in
                # 52% of runs, localised in none. The overall keys stay for
                # existing readers, marked as such; the grading reads the groups.
                entry["selectionRateScope"] = "overall: all groups pooled"
                entry.update(
                    _group_selection_drift(
                        g,
                        observed,
                        pred,
                        pred_observed,
                        first,
                        last,
                        windows,
                        reference=(reference_groups or {}).get(attr),
                        alpha=alpha,
                        material_shift=material_shift,
                    )
                )
                group_tests.extend(entry.get("_tests", []))
            elif pred_refusal is not None:
                entry["selectionRateFirst"] = None
                entry["selectionRateLast"] = None
                entry["selectionRateShift"] = None
                entry["selectionRateStatus"] = "could_not_measure"
                entry["selectionRateNotMeasuredReason"] = pred_refusal
            entry["plain"] = (
                f"Across {time_column}, the {attr} mix "
                + (
                    f"changed so completely that the PSI ({psi:.2f}) is outside the range in "
                    "which it grades drift, so the size of the shift is NOT assessed"
                    if entry["severity"] == NOT_ASSESSED
                    else f"shifted materially (PSI {psi:.2f}) between the earliest and latest applicants"
                    if psi >= 0.10
                    else f"is stable (PSI {psi:.2f})"
                )
                + (
                    "; the selection rate could NOT be read from the prediction column, so "
                    "no shift is reported: that is a could-not-check, not a stable rate."
                    if pred_refusal is not None
                    else "."
                    if pred is None
                    # `entry.get('selectionRateShift', 0)` would NOT fire here: the
                    # key is PRESENT holding None whenever the rate could not be
                    # measured, so the default never applies and the multiplication
                    # raises. The test is on the VALUE.
                    else (
                        f"; the selection rate could NOT be measured "
                        f"({entry['nPredictionsReadFirst']} readable outcome(s) in the "
                        f"earliest cohort, {entry['nPredictionsReadLast']} in the latest), "
                        f"so no shift is reported: that is a could-not-check, not a rate "
                        f"of zero."
                        if entry.get("selectionRateShift") is None
                        else (
                            f"; the selection rate moved "
                            f"{entry['selectionRateShift'] * 100:+.0f} points"
                            + (
                                f", measured on the {entry['nPredictionsReadFirst']} and "
                                f"{entry['nPredictionsReadLast']} row(s) whose outcome could "
                                f"be read (of {len(first)} and {len(last)} in the two "
                                f"cohorts)."
                                if n_pred_unreadable
                                else "."
                            )
                        )
                    )
                )
            )
            drift.append(entry)

        _grade_group_drift(drift, group_tests, alpha=alpha, material_shift=material_shift)

        # THREE STATES, NEVER TWO. An empty `drift` list means NOT ONE attribute
        # was assessed, and the clean verdict below ("No material temporal drift
        # in the assessed attributes") was published for it, because [] was doing
        # double duty for "assessed and stable" and "nothing was assessed".
        # Measured 2026-09-27, all three routes into it: a protected attribute
        # that is not a column of the frame, an empty protected_attributes list,
        # and an attribute skipped as identifier-grade each returned
        # {'available': True, 'drift': [], 'severity': 'pass', 'summary': 'No
        # material temporal drift in the assessed attributes over
        # application_date'}. `available: False` with a reason is the state this
        # function already uses for the missing time column, so it is the state
        # this belongs in as well.
        if not drift:
            detail = []
            if absent:
                detail.append(f"{absent} are not column(s) of the frame")
            if skipped:
                detail.append(
                    f"{skipped} hold more than {_PSI_MAX_CATS} distinct values, which is "
                    "identifier-grade for PSI"
                )
            if unobserved:
                detail.append(
                    f"{unobserved} carry no recorded value in either the earliest or the "
                    "latest period, so there was no group mix to compare (an absent value "
                    "is not a group)"
                )
            if too_few:
                detail.append(
                    f"{ {a: (c['earliest'], c['latest']) for a, c in too_few.items()} } hold "
                    f"fewer than {_MIN_COHORT_RECORDED} recorded value(s) in one of the two "
                    "compared periods (earliest, latest), which is too thin to read a group "
                    "mix from"
                )
            if not protected_attributes:
                detail.append("no protected attribute was named")
            reason = (
                f"no protected attribute could be assessed for temporal drift over "
                f"'{time_column}': " + "; ".join(detail or ["none qualified"]) + ". This is a "
                "could-not-check: nothing was compared, so nothing is clean."
            )
            warnings.warn(f"detect_temporal_drift: {reason}", UserWarning, stacklevel=2)
            return {
                "available": False,
                "reason": reason,
                "timeColumn": time_column,
                "drift": [],
                "attributesNotInFrame": absent,
                "skippedHighCardinality": skipped,
                "attributesWithNoObservation": unobserved,
                "attributesWithTooFewObservations": too_few,
                "nRowsWithUnreadableTime": n_unreadable,
                "nRowsWithUnreadablePrediction": n_pred_unreadable,
            }

        if absent or skipped or unobserved or too_few:
            # Partial coverage. The summary honestly says "the assessed
            # attributes", but a reader has no way to know which those were
            # unless the ones left out are named where they will be seen.
            warnings.warn(
                f"detect_temporal_drift assessed {len(drift)} of "
                f"{len(protected_attributes)} named protected attribute(s) over "
                f"'{time_column}'; not assessed: "
                + "; ".join(
                    part
                    for part in (
                        f"{absent} absent from the frame" if absent else "",
                        f"{skipped} identifier-grade for PSI" if skipped else "",
                        (
                            f"{unobserved} carry no recorded value in either the earliest "
                            "or the latest period"
                            if unobserved
                            else ""
                        ),
                        (
                            f"{ {a: (c['earliest'], c['latest']) for a, c in too_few.items()} } "
                            f"hold fewer than {_MIN_COHORT_RECORDED} recorded value(s) "
                            "(earliest, latest) in one of the two compared periods"
                            if too_few
                            else ""
                        ),
                    )
                    if part
                )
                + ". Their absence from 'drift' is not evidence that they are stable.",
                UserWarning,
                stacklevel=2,
            )

        drift.sort(key=lambda d: d["compositionPSI"], reverse=True)
        # Overall severity must be the WORST severity across attributes, and
        # the summary must name that attribute. Taking drift[0] (highest PSI)
        # let a degenerate high-PSI 'pass' or a low-PSI attribute mask a
        # genuine 'critical'/'warn' elsewhere. An ungraded composition ranks
        # ABOVE 'pass' for the same reason: it must not be reported as clean,
        # and below 'warn' so it cannot mask a measured finding.
        _sev_rank = {"pass": 0, NOT_ASSESSED: 1, "warn": 2, "critical": 3}
        worst = (
            max(drift, key=lambda d: (_sev_rank.get(d["severity"], 0), d["compositionPSI"]))
            if drift
            else None
        )
        sev = worst["severity"] if worst else "pass"
        # `worst` is None only when `drift` is empty, and then `sev` is "pass", so
        # both graded branches always have it; the explicit test says so to mypy.
        if worst is not None and sev == NOT_ASSESSED:
            summary = (
                f"Temporal drift was NOT graded for {worst['attribute']} over {time_column}: "
                f"{worst['notAssessedReason']} Read this as a could-not-check, not as an "
                "absence of drift."
            )
            warnings.warn(f"detect_temporal_drift: {summary}", UserWarning, stacklevel=2)
        elif worst is not None and sev != "pass" and worst.get("driftedGroups"):
            summary = (
                f"Temporal drift risk: by {worst['attribute']}, the selection rate of "
                f"{', '.join(map(str, worst['driftedGroups']))} changed materially over "
                f"{time_column} (composition PSI {worst['compositionPSI']:.2f}); see "
                "groupSelection and gapChange."
            )
        elif worst is not None and sev != "pass" and worst.get("driftedGaps"):
            pair = worst["driftedGaps"][0]
            summary = (
                f"Temporal drift risk: by {worst['attribute']}, the selection-rate gap of "
                f"{pair[1]} to {pair[0]} changed materially over {time_column}, though "
                "neither group's own rate moved materially on its own; see gapChange."
            )
        elif worst is not None and sev != "pass":
            summary = (
                f"Temporal drift risk: the {worst['attribute']} population "
                f"changes over {time_column} (PSI "
                f"{worst['compositionPSI']:.2f}); a model trained on the "
                f"early period may degrade or bias against the later mix."
            )
        elif pred_refusal is not None:
            # 'pass' grades the group mix only: the selection rate was not read,
            # and the summary must not let a reader take the pass for it.
            summary = (
                f"No material change in the group mix over {time_column}; the selection "
                f"rate was NOT assessed: {pred_refusal}"
            )
        elif any(d.get("selectionRateStatus") == "could_not_measure" for d in drift):
            # Too few readable decisions in BOTH periods: the entry stays 'pass' on
            # the group mix (nothing was lost that could have been compared), and
            # the top line must not read as a clean selection rate either.
            summary = (
                f"No material change in the group mix over {time_column}; the selection "
                "rate was NOT assessed: too few readable decisions in each period (see "
                "selectionRateNotMeasuredReason)."
            )
        else:
            summary = (
                "No material temporal drift in the assessed attributes over "
                f"{time_column} (static-snapshot screen only)."
            )
        return {
            "available": True,
            "timeColumn": time_column,
            "nPeriods": int(max(2, n_periods)),
            "drift": drift,
            "attributesNotInFrame": absent,
            "skippedHighCardinality": skipped,
            # Beside the other two coverage lists, never instead of them: an
            # attribute nobody recorded a value for was not compared, and its
            # absence from 'drift' must be as readable as an absent column's.
            "attributesWithNoObservation": unobserved,
            # Beside the other three, for the same reason: an attribute whose record
            # was too thin to read a mix from was not compared, and its absence from
            # 'drift' is not evidence that it is stable. BGL6 F12, 2026-09-29.
            "attributesWithTooFewObservations": too_few,
            # The ROW axis of the same disclosure: rows whose timestamp could not
            # be read are in no cohort, so a verdict here covers len(df) minus
            # this count. BGL6 F13, 2026-09-29.
            "nRowsWithUnreadableTime": n_unreadable,
            # The SIBLING row axis: rows whose PREDICTION could not be read are in
            # no selection rate, and before BGL-F5 they were imputed to a
            # rejection and moved the published rate with nothing counting them.
            "nRowsWithUnreadablePrediction": n_pred_unreadable,
            "predictionNotReadReason": pred_refusal,
            "severity": sev,
            "summary": summary,
            "psiBandsBasis": _PSI_BANDS_BASIS,
            "alpha": float(alpha),
            "materialShift": float(material_shift),
            "groupTestFamilySize": int(sum(1 for t in group_tests if np.isfinite(t["pvalue"]))),
        }
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"Temporal drift error: {e}"}


# Specification / learning bias  (Jacobs & Wallach, FAccT 2021)
#
# The construct ("is this a good hire?") vs the measured target ("was this
# person invited?") gap. Three tractable static-data signals:
#  (1) target leakage : a legitimate feature almost equals the outcome
#      (the model is learning the answer, not the construct);
#  (2) proxy target   : the outcome column name is a documented proxy for
#      the real construct (cost↦health need: Obermeyer 2019; arrests↦crime);
#  (3) label==prediction: the outcome IS the model's own output (the
#      "evaluation" is circular).

_PROXY_TARGET_PATTERNS = {
    "cost": "healthcare cost is a documented proxy for health need and "
    "under-serves equally-sick minority patients (Obermeyer et al. "
    "2019, Science).",
    "spend": "spend/charges proxy for need, the same Obermeyer (2019) failure mode.",
    "charges": "billed charges proxy for clinical need (Obermeyer 2019).",
    "arrest": "arrests/stops are a proxy for criminality that encodes "
    "enforcement bias, not offending.",
    "stop": "police stops proxy for criminality (enforcement bias).",
    "click": "clicks/engagement are a proxy for quality/relevance and "
    "encode popularity & exposure bias.",
    "engagement": "engagement proxy for quality (popularity bias).",
    "tenure": "tenure/retention proxy for performance encodes survivorship.",
}


def detect_specification_bias(
    df: pd.DataFrame,
    *,
    outcome: Optional[str] = None,
    prediction: Optional[str] = None,
    exclude_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Construct-validity / specification-bias screen. Returns a
    finding-shaped result; never raises.

    Three states, never two. The screen runs three checks and each one needs an
    input it may not have been given: the proxy-target check needs an outcome or
    prediction column NAME, the target-leakage check needs a numeric outcome
    column, and the circular-evaluation check needs both an outcome and a
    prediction. ``available`` is False, with a ``reason``, when not one check
    could run; otherwise ``checksRun`` and ``checksNotRun`` say which did, so an
    empty ``findings`` list is readable as "the checks that ran found nothing"
    rather than as a clean bill of health for a screen that never happened.
    """
    try:
        findings: List[Dict[str, Any]] = []
        # What this run actually examined. An empty findings list used to be the
        # only output, and it was identical whether three checks ran and found
        # nothing or none of them could run at all. Measured 2026-09-27, four
        # inputs on which NOTHING was examined and every one of them returned
        # {'available': True, 'findings': [], 'severity': 'pass', 'summary': 'No
        # specification / construct-validity red flag detected on this data.'}:
        # no outcome and no prediction given; an outcome naming a column the
        # frame does not have; an empty frame; and a non-numeric outcome
        # ('yes'/'no'), where the leakage scan is skipped wholesale even though a
        # feature column encoded that same decision exactly.
        checks_run: List[str] = []
        not_run: List[str] = []
        excl = set(exclude_columns or [])
        target = outcome or prediction
        if not target:
            not_run.append(
                "proxy_target: neither an outcome nor a prediction column was named, and "
                "the check reads the outcome's NAME"
            )
        elif target not in df.columns:
            not_run.append(
                f"proxy_target: {target!r} is not a column of this frame, so no outcome "
                "name was examined"
            )
        else:
            checks_run.append("proxy_target")
        if target and target in df.columns:
            tl = target.lower()
            for pat, why in _PROXY_TARGET_PATTERNS.items():
                if pat in tl:
                    findings.append(
                        {
                            "kind": "proxy_target",
                            "severity": "warn",
                            "plain": (
                                f"The outcome '{target}' looks like a "
                                f"PROXY for the real construct: {why} "
                                "Optimising it can institutionalise that "
                                "bias (Jacobs & Wallach 2021). The name is a "
                                "prompt, not evidence: test it with "
                                "label_choice_test, which compares the groups "
                                "at equal score on a second measure of the "
                                "construct (Obermeyer et al. 2019)."
                            ),
                        }
                    )
                    break
        # target leakage: a legitimate feature ~ the outcome
        if not outcome:
            not_run.append(
                "target_leakage: no outcome column was named, and a correlation needs "
                "something to correlate the features WITH"
            )
        elif outcome not in df.columns:
            not_run.append(
                f"target_leakage: {outcome!r} is not a column of this frame, so no "
                "feature was correlated against it"
            )
        if outcome and outcome in df.columns:
            y = pd.to_numeric(df[outcome], errors="coerce")
            if y.notna().mean() > 0.5:
                yv = y.fillna(y.median())
                scanned = 0
                unreadable: List[str] = []
                too_few: List[str] = []
                for c in df.columns:
                    if c == outcome or c in excl or c == prediction:
                        continue
                    x = pd.to_numeric(df[c], errors="coerce")
                    if x.notna().mean() <= 0.5:
                        unreadable.append(str(c))
                        continue
                    xv = x.fillna(x.median())
                    if xv.std() == 0 or yv.std() == 0:
                        unreadable.append(str(c))
                        continue
                    # How many rows actually carry BOTH values. There was no
                    # minimum n on this scan at all. BGL5 2026-09-27, measured
                    # on pd.DataFrame({'approved': [1, 0], 'x': [5.0, 9.0],
                    # 'z': [2.0, 3.0]}) with outcome='approved': severity
                    # 'critical', findings [target_leakage, target_leakage],
                    # both plain sentences reading "|r|=1.00", checksRun
                    # ['proxy_target', 'target_leakage (2 feature column(s)
                    # scanned)']. Two points are perfectly collinear whatever
                    # they are, so the coefficient was arithmetic and not a
                    # measurement. It now scans nothing on that frame and names
                    # both columns with their n in checksNotRun.
                    pair = (x.notna() & y.notna()).to_numpy()
                    n_pairs = int(pair.sum())
                    if n_pairs < _MIN_COMPARABLE_ROWS:
                        too_few.append(f"{c} (n={n_pairs})")
                        continue
                    # CORRELATED OVER THE COMPARABLE ROWS ONLY, BGL6 F12, 2026-09-29.
                    # The floor above counts the rows where the feature and the outcome
                    # BOTH hold a value, and the coefficient was then taken over ALL
                    # rows with x.fillna(x.median()), so the invented values diluted the
                    # measurement the floor had just qualified. Measured on 40 rows
                    # whose 'leak' column is IDENTICAL to 'approved' wherever it is
                    # recorded (25 rows, |r| = 1.0 over them) and unrecorded on the
                    # other 15: |r| over the imputed 40 rows came out at 0.6547, below
                    # the 0.97 bound, so a PERFECT target leak published severity
                    # 'pass' while checksRun asserted "target_leakage (1 feature
                    # column(s) scanned)". The sibling circular_evaluation check in the
                    # same module was already restricted to its comparable rows; this
                    # one was not.
                    xc = x.to_numpy()[pair]
                    yc = y.to_numpy()[pair]
                    # np.unique, never `std() == 0`: a standard deviation is an
                    # accumulated statistic and is exactly 0.0 only for some values at
                    # some n, while "how many distinct values are there" is a fact
                    # about the data. A column with spread overall can be constant
                    # exactly where the outcome was recorded, and then there is no
                    # correlation to read, only a 0/0.
                    if np.unique(xc).size < 2 or np.unique(yc).size < 2:
                        unreadable.append(f"{c} (no spread over its {n_pairs} shared row(s))")
                        continue
                    scanned += 1
                    r = abs(float(np.corrcoef(xc, yc)[0, 1]))
                    if r >= 0.97:
                        findings.append(
                            {
                                "kind": "target_leakage",
                                "severity": "critical",
                                "plain": (
                                    f"Feature '{c}' is almost identical to "
                                    f"the outcome '{outcome}' (|r|={r:.2f} over the "
                                    f"{n_pairs} row(s) where both hold a value): "
                                    "the model learns the answer, not "
                                    "the construct (specification bias)."
                                ),
                            }
                        )
                if scanned:
                    checks_run.append(f"target_leakage ({scanned} feature column(s) scanned)")
                    if unreadable:
                        not_run.append(
                            f"target_leakage skipped {len(unreadable)} column(s) that are not "
                            f"numeric or have no spread: {unreadable[:8]}"
                        )
                    if too_few:
                        not_run.append(
                            f"target_leakage skipped {len(too_few)} column(s) sharing fewer "
                            f"than {_MIN_COMPARABLE_ROWS} row(s) with {outcome!r}, where a "
                            f"correlation is arithmetic rather than a measurement: "
                            f"{too_few[:8]}"
                        )
                else:
                    # The original sentence named only the not-numeric reason.
                    # It has to stay true now that a column can also be skipped
                    # for having too few comparable rows: a reader told "not
                    # numeric with any spread" about a clean numeric column
                    # would go looking for the wrong thing.
                    # Not `why`: that name is already the loop variable holding each
                    # proxy pattern's explanation string earlier in this function.
                    skip_reasons: List[str] = []
                    if unreadable:
                        skip_reasons.append(f"not numeric or no spread: {unreadable[:8]}")
                    if too_few:
                        skip_reasons.append(
                            f"fewer than {_MIN_COMPARABLE_ROWS} row(s) sharing a value with "
                            f"{outcome!r}: {too_few[:8]}"
                        )
                    not_run.append(
                        f"target_leakage: no feature column could be correlated against "
                        f"{outcome!r}, so nothing was scanned ("
                        + "; ".join(skip_reasons or ["there is no feature column at all"])
                        + ")"
                    )
            else:
                # A non-numeric outcome disables this whole check, and that used
                # to be invisible. Measured 2026-09-27 on outcome='decision'
                # holding 'yes'/'no' beside a feature column that encoded the
                # same decision as 1/0: the screen returned severity 'pass'
                # having correlated nothing at all.
                not_run.append(
                    f"target_leakage: only {y.notna().mean():.0%} of {outcome!r} reads as a "
                    "number, and the check is a Pearson correlation, so no feature was "
                    "compared against the outcome. Encode the outcome numerically to run it"
                )
        # Rows in which BOTH the outcome and the prediction hold a value. None
        # by default so the finding below cannot fire on a check that did not
        # run: the guard sits ABOVE the comparison, not inside it.
        comparable = None
        n_comparable = 0
        if not (outcome and prediction):
            not_run.append(
                "circular_evaluation: it compares the outcome column against the prediction "
                "column and one of the two was not named"
            )
        elif not (outcome in df.columns and prediction in df.columns):
            not_run.append(
                f"circular_evaluation: {[c for c in (outcome, prediction) if c not in df.columns]} "
                "is not a column of this frame"
            )
        else:
            # BGL5 2026-09-27, measured twice, both CRITICAL and both fabricated:
            # (1) an EMPTY frame carrying approved/pred/x with outcome='approved'
            # and prediction='pred' returned {'available': True, 'severity':
            # 'critical', 'findings': [{'kind': 'circular_evaluation', ...}],
            # 'checksRun': ['proxy_target', 'circular_evaluation']} and no
            # warning, because Series([]).equals(Series([])) is True and ZERO
            # rows had been compared; (2) 50 rows with the outcome and the
            # prediction both entirely NaN produced the same CRITICAL, because
            # astype(str) maps every missing value to the string 'nan', so two
            # columns nobody recorded a value in compare equal. Both now report
            # the check as NOT RUN, naming the number of comparable rows, and
            # neither publishes a finding.
            comparable = (df[outcome].notna() & df[prediction].notna()).to_numpy()
            n_comparable = int(comparable.sum())
            if n_comparable < _MIN_COMPARABLE_ROWS:
                not_run.append(
                    f"circular_evaluation: only {n_comparable} of {len(df)} row(s) hold a "
                    f"value in both {outcome!r} and {prediction!r}, fewer than the "
                    f"{_MIN_COMPARABLE_ROWS} this check needs, so the two columns were not "
                    "compared. Two unrecorded values would match as the string 'nan', and a "
                    "handful of matching labels is coincidence rather than a shared column"
                )
            else:
                checks_run.append("circular_evaluation")
        if (
            n_comparable >= _MIN_COMPARABLE_ROWS
            and comparable is not None
            and outcome is not None
            and prediction is not None
            # Compared over the comparable rows ONLY, so an unrecorded value can
            # neither manufacture a match nor hide one.
            and np.array_equal(
                df.loc[comparable, outcome].astype(str).to_numpy(),
                df.loc[comparable, prediction].astype(str).to_numpy(),
            )
        ):
            findings.append(
                {
                    "kind": "circular_evaluation",
                    "severity": "critical",
                    "plain": (
                        "The outcome column equals the model's prediction "
                        "column: the system is being evaluated against "
                        "its own output (no real ground truth)."
                        # The sentence says "equals", so it has to say over
                        # WHAT when the two columns were not comparable
                        # everywhere. The rows where either value is missing
                        # were not compared and are not covered by this finding.
                        + (
                            ""
                            if n_comparable == len(df)
                            else f" (compared over the {n_comparable} of {len(df)} row(s) "
                            "holding a value in both columns; the rest were not compared.)"
                        )
                    ),
                }
            )
        if not checks_run:
            reason = (
                "no specification / construct-validity check could run on this input, so "
                "nothing was examined and nothing is clean: " + "; ".join(not_run) + "."
            )
            warnings.warn(f"detect_specification_bias: {reason}", UserWarning, stacklevel=2)
            return {
                "available": False,
                "reason": reason,
                "findings": [],
                "checksRun": [],
                "checksNotRun": not_run,
            }

        sev = (
            "critical"
            if any(f["severity"] == "critical" for f in findings)
            else "warn"
            if findings
            else "pass"
        )
        if findings:
            summary = findings[0]["plain"]
        elif not_run:
            summary = (
                f"No specification / construct-validity red flag in the {len(checks_run)} "
                f"check(s) that ran ({', '.join(checks_run)}); {len(not_run)} could not run "
                f"on this input: {'; '.join(not_run)}."
            )
            warnings.warn(
                f"detect_specification_bias ran {len(checks_run)} of its checks and could "
                f"not run {len(not_run)}: {'; '.join(not_run)}. The 'pass' covers only what "
                "ran.",
                UserWarning,
                stacklevel=2,
            )
        else:
            summary = "No specification / construct-validity red flag detected on this data."
        return {
            "available": True,
            "findings": findings,
            "severity": sev,
            "checksRun": checks_run,
            "checksNotRun": not_run,
            "summary": summary,
        }
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"Specification screen: {e}"}
