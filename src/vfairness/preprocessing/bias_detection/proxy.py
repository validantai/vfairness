"""
D. Proxy Variable Identification

Screens features for association with protected attributes, the signal
that a feature could carry a protected attribute into a model even when the
attribute itself is removed.

Key capabilities:
- A name-pattern and correlation screen: one type-aware association per pair
  (bias-corrected Cramér's V, correlation ratio or absolute Pearson r) with a
  permutation p-value, corrected over the pairs of a call
- Risk bands on the measured association; a name match only marks a pair for
  review
- Proxy chain search (A -> B -> protected attribute)
- Multivariate leakage: how well all other features together reconstruct a
  protected attribute, against a label-permutation null
- Recommendations for proxy handling

It measures association. It does not establish that a feature causes, or
stands in for, a protected attribute, nor that a model uses it.

References:
    - Barocas & Selbst (2016): Big Data's Disparate Impact
    - Datta et al. (2017): Proxy Discrimination in Data-Driven Systems
    - Kilbertus et al. (2017): Avoiding Discrimination through Causal Reasoning
"""

import math
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from vfairness import _association as _assoc
from vfairness._json_boundary import _json_boundary
from vfairness._names import name_token_list, name_tokens, resolve_attribute_key, tokens_contain
from vfairness._not_assessed import warn_not_assessed
from vfairness._triage import is_measured
from vfairness.preprocessing.protected_binning import _postcode_rollup_for_screen

from ._encoding import (
    OOF_TARGET_ENCODING_AUC,
    _attribute_values,
    _complete_rows,
    _feature_codes,
    _fold_target_encoding,
    _numbers_held_as_text,
    _target_encoding_screen,
    _unlearnable_reason,
)

# Column names that unambiguously denote the prediction target / decision.
# Used only to INFER the outcome column when the caller does not pass one
# and does not restrict feature_columns. Kept to exact matches on purpose:
# substring heuristics (e.g. 'score', 'status') would silently drop real
# proxy candidates such as credit_score.
_OUTCOME_NAME_HINTS = {
    "outcome",
    "target",
    "label",
    "y",
    "y_true",
    "y_pred",
    "y_hat",
    "prediction",
    "predicted",
    "decision",
}


class ProxyRiskLevel(Enum):
    """Risk levels for proxy variables."""

    CRITICAL = "critical"  # measured association >= 0.7 (library convention)
    HIGH = "high"  # measured association 0.5-0.7 (Cohen's "large")
    MEDIUM = "medium"  # measured association 0.3-0.5 (Cohen's "medium")
    LOW = "low"  # 0.1-0.3, or a name match whose association was not shown
    NEGLIGIBLE = "negligible"  # measured association below 0.1


class ProxyType(Enum):
    """Types of proxy relationships."""

    DIRECT = "direct"  # Direct correlation with protected attribute
    INDIRECT = "indirect"  # Correlated through intermediate variable
    INTERSECTIONAL = "intersectional"  # Proxy for intersection of attributes
    HISTORICAL = "historical"  # Proxy rooted in historical discrimination
    # The correlation is measured, but the NATURE of the relationship to THIS
    # protected attribute is not established by any evidence we hold. Never
    # collapse this into DIRECT: that is the strongest label in the enum and
    # it was previously handed out as the default (see _determine_proxy_type).
    UNCLASSIFIED = "unclassified"  # Relationship type could not be determined


@dataclass
class ProxyVariableResult:
    """
    Result of proxy variable identification.

    Attributes:
        feature: Feature identified as potential proxy
        protected_attribute: Protected attribute it correlates with
        correlation: The measured association in [0, 1] (the estimator is in
            ``correlation_type`` and ``evidence["estimator"]``)
        correlation_type: The estimator: "Cramér's V", "Correlation ratio
            (eta)" or "|Pearson r|"
        risk_level: Assessed risk level, from the measured association only
        proxy_type: Type of proxy relationship, read from the column names
        mutual_information: No longer computed by the screen; always None
        cramers_v: The bias-corrected Cramér's V when that is the estimator
        pvalue: Permutation p-value of the association (None when not tested)
        sample_size: Sample size used for computation
        affected_groups: Groups that may be affected
        recommendations: Suggested actions
        evidence: Additional evidence supporting the finding
        adjusted_pvalue: ``pvalue`` corrected over every pair of the call
        correction_method: The correction applied to ``adjusted_pvalue``
        family_size: How many tested pairs the correction ran over
        evidence_kind: "measured_association", or "name_prior" for a pair
            reported only because its name matches a known proxy pattern
    """

    feature: str
    protected_attribute: str
    correlation: float
    correlation_type: str
    risk_level: ProxyRiskLevel
    proxy_type: ProxyType
    mutual_information: Optional[float]
    cramers_v: Optional[float]
    pvalue: Optional[float]
    sample_size: int
    affected_groups: List[str]
    recommendations: List[str]
    evidence: Dict[str, Any] = field(default_factory=dict)
    adjusted_pvalue: Optional[float] = None
    correction_method: Optional[str] = None
    family_size: Optional[int] = None
    evidence_kind: str = "measured_association"

    @_json_boundary
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "feature": self.feature,
            "protected_attribute": self.protected_attribute,
            "correlation": self.correlation,
            "correlation_type": self.correlation_type,
            "risk_level": self.risk_level.value,
            "proxy_type": self.proxy_type.value,
            "mutual_information": self.mutual_information,
            "cramers_v": self.cramers_v,
            "pvalue": self.pvalue,
            "sample_size": self.sample_size,
            "affected_groups": self.affected_groups,
            "recommendations": self.recommendations,
            "evidence": self.evidence,
            "adjusted_pvalue": self.adjusted_pvalue,
            "correction_method": self.correction_method,
            "family_size": self.family_size,
            "evidence_kind": self.evidence_kind,
        }


# Known high-risk proxy patterns: features commonly known to serve as proxies
# for protected attributes.
KNOWN_PROXY_PATTERNS = {
    # Race/Ethnicity proxies
    "race": {
        "high_risk": [
            "zip",
            "zipcode",
            "zip_code",
            "postal",
            "postcode",
            "neighborhood",
            "census_tract",
            "block_group",
            "surname",
            "last_name",
            "name",
        ],
        "medium_risk": [
            "school",
            "school_name",
            "college",
            "university",
            "language",
            "native_language",
            "address",
            "city",
            "district",
        ],
        "affected_groups": [
            "Black/African American",
            "Hispanic/Latino",
            "Asian",
            "Other minorities",
        ],
    },
    # Gender proxies
    "gender": {
        "high_risk": [
            "first_name",
            "name",
            "given_name",
            "title",
            "salutation",
            "prefix",
            "height",
            "weight",
        ],
        "medium_risk": [
            "occupation",
            "job_title",
            "industry",
            "major",
            "field_of_study",
            "hobbies",
            "interests",
        ],
        "affected_groups": ["Women", "Non-binary individuals"],
    },
    # Age proxies
    "age": {
        "high_risk": [
            "graduation_year",
            "grad_year",
            "years_experience",
            "experience_years",
            "tenure",
            "birth_year",
            "yob",
        ],
        "medium_risk": [
            "technology_proficiency",
            "digital_skills",
            "social_media_usage",
            "career_length",
            "seniority",
        ],
        "affected_groups": ["Older workers (40+)", "Young workers"],
    },
    # Socioeconomic proxies
    "income": {
        "high_risk": [
            "zip",
            "zipcode",
            "postal",
            "neighborhood",
            "address",
            "credit_score",
            "credit_rating",
        ],
        "medium_risk": [
            "education_level",
            "degree",
            "school",
            "university",
            "car_make",
            "vehicle_type",
            "device_type",
            "browser",
        ],
        "affected_groups": ["Low-income individuals", "Working class"],
    },
    # Disability proxies
    "disability": {
        "high_risk": [
            "accommodation_request",
            "accommodation",
            "ada_flag",
            "accessibility",
            "medical_leave",
            "fmla",
        ],
        "medium_risk": [
            "typing_speed",
            "response_time",
            "interaction_time",
            "session_duration",
            "error_rate",
            "completion_rate",
        ],
        "affected_groups": ["People with disabilities"],
    },
    # Religion proxies
    "religion": {
        "high_risk": [
            "name",
            "surname",
            "first_name",
            "holiday_preference",
            "time_off_requests",
        ],
        "medium_risk": [
            "dietary_preference",
            "diet",
            "neighborhood",
            "community",
        ],
        "affected_groups": ["Religious minorities"],
    },
    # National origin proxies
    "national_origin": {
        "high_risk": [
            "name",
            "surname",
            "accent",
            "language_proficiency",
            "country_code",
            "phone_prefix",
        ],
        "medium_risk": [
            "education_country",
            "degree_country",
            "work_authorization",
            "visa_status",
        ],
        "affected_groups": ["Immigrants", "Foreign nationals"],
    },
}


#: Association bands for a MEASURED association (bias-corrected Cramér's V,
#: correlation ratio or absolute Pearson r). 0.1, 0.3 and 0.5 are Cohen's
#: (1988) conventions for a small, medium and large effect (r, and w for a
#: contingency table, which equals Cramér's V when the smaller margin has two
#: levels). 0.7 is this library's own convention for "near-redundant". None of
#: the four is an empirically calibrated threshold for proxy discrimination,
#: and a name match never moves a pair from one band to another.
#:
#: Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences
#: (2nd ed.). Lawrence Erlbaum, chapters 3 and 7.
PROXY_ASSOCIATION_BANDS = {"critical": 0.7, "high": 0.5, "medium": 0.3, "low": 0.1}

#: The value of ``evidence["evidence_kind"]`` / ``ProxyVariableResult.evidence_kind``
#: for a pair reported because its NAME matches a known proxy pattern while the
#: measured association did not clear the threshold or the test. It marks the
#: pair for review; it is never a finding of proxy discrimination.
NAME_PRIOR = "name_prior"
MEASURED_ASSOCIATION = "measured_association"

_LEGACY_KEY = {
    _assoc.CRAMERS_V: "cramers_v",
    _assoc.CORRELATION_RATIO: "correlation_ratio",
    _assoc.ABS_PEARSON: "abs_pearson",
}

_ESTIMATOR_LABEL = {
    _assoc.CRAMERS_V: "Cramér's V",
    _assoc.CORRELATION_RATIO: "Correlation ratio (eta)",
    _assoc.ABS_PEARSON: "|Pearson r|",
    OOF_TARGET_ENCODING_AUC: (
        "Somers' D (2 AUC - 1) of out-of-fold target encoding, cross-validated"
    ),
}

#: How a high-cardinality nominal feature is treated by the proxy screen and
#: the leakage test: ``"encode"`` (the default) rolls a postcode-like column up
#: by prefix and target-encodes any other one out of fold; ``"skip"`` leaves it
#: out and records it as not testable, as before G-10.
HIGH_CARDINALITY_MODES = ("encode", "skip")

#: The correction family every pair of one ``identify_proxy_variables`` call
#: belongs to. Named so a caller that pools families across modules can tell
#: where an adjusted p-value came from.
PROXY_FAMILY = "proxy_screen"


class _ProxyScreenResult(List[ProxyVariableResult]):
    """The proxy findings, plus a row for every pair the screen attempted.

    Subclasses ``list`` so every existing consumer keeps working, while a
    caller that needs coverage reads ``test_ledger``: one dict per (protected
    attribute, feature) pair with the keys ``subject`` (the protected
    attribute), ``outcome`` (the feature), ``test``, ``n_per_group``,
    ``status`` (``finding``, ``clean``, ``not_testable``,
    ``below_minimum_size`` or ``failed``), ``reason``, ``family`` and
    ``family_size``. A pair that could not be measured used to leave no trace
    at all when an exception was swallowed inside the screen.
    """

    test_ledger: List[Dict[str, Any]]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.test_ledger = []

    @property
    def not_assessed(self) -> List[Dict[str, Any]]:
        """The ledger rows of pairs that were NOT measured, with the reason."""
        return [
            row
            for row in self.test_ledger
            if row["status"] in ("not_testable", "below_minimum_size", "failed")
        ]


def _ledger_row(
    attr: str,
    feature: str,
    *,
    status: str,
    reason: str,
    test: str = "permutation test of a type-aware association",
    n_per_group: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    return {
        "subject": str(attr),
        "outcome": str(feature),
        "test": test,
        "n_per_group": n_per_group or {},
        "status": status,
        "reason": reason,
        "family": PROXY_FAMILY,
        "family_size": None,
    }


def _n_per_group(attr_values: pd.Series, attr_numeric: bool) -> Dict[str, int]:
    """Rows per level of a nominal attribute, or the row count of a numeric one."""
    if attr_numeric:
        return {"all": int(len(attr_values))}
    counts = attr_values.astype("object").value_counts()
    if len(counts) > 50:
        return {"all": int(len(attr_values)), "levels": int(len(counts))}
    return {str(k): int(v) for k, v in counts.items()}


def identify_proxy_variables(
    df: pd.DataFrame,
    protected_attributes: List[str],
    *,
    feature_columns: Optional[List[str]] = None,
    outcome_column: Optional[str] = None,
    correlation_threshold: float = 0.3,
    include_mutual_information: Optional[bool] = None,
    include_known_patterns: bool = True,
    min_sample_size: int = 100,
    max_cardinality: int = 50,
    significance_level: float = 0.05,
    nominal_columns: Optional[List[str]] = None,
    n_permutations: int = 199,
    correction: str = "benjamini_hochberg",
    random_state: Optional[int] = 0,
    high_cardinality: str = "encode",
) -> List[ProxyVariableResult]:
    """
    Screen features for association with protected attributes.

    A name-pattern and association screen. Each (protected attribute, feature)
    pair is measured with one type-aware estimator,
    :func:`vfairness.evaluation.vfairness_metrics.discovery.association_strength`
    (bias-corrected Cramér's V for two nominal columns, the correlation ratio
    for a numeric and a nominal one, absolute Pearson r for two numeric ones),
    tested against a permutation null of that same statistic, and the p-values
    of every pair in the call are corrected as one family. A pair is a finding
    when its association reaches ``correlation_threshold`` and its adjusted
    p-value is below ``significance_level``. The risk level comes from
    :data:`PROXY_ASSOCIATION_BANDS` and nothing else.

    A feature whose NAME matches a known proxy pattern for the attribute
    (whole-token match, see ``KNOWN_PROXY_PATTERNS``) but whose association did
    not qualify is still returned, at ``ProxyRiskLevel.LOW`` with
    ``evidence_kind == "name_prior"``: named like a known proxy, association not
    shown. A name never makes a pair CRITICAL and never produces the removal
    recommendation; only a measured association does.

    This screen measures association, not causation, and it does not establish
    that a model uses the feature.

    Args:
        df: DataFrame to analyze
        protected_attributes: List of protected attribute column names
        feature_columns: Columns to test as potential proxies (auto-detect if None)
        outcome_column: The target/decision column. It is excluded from the
            proxy candidates: the outcome correlating with a protected
            attribute is outcome disparity, not proxy leakage, and flagging
            it produced 'remove the target' as the top recommendation. When
            None and feature_columns is None, columns whose names
            unambiguously denote a target (see _OUTCOME_NAME_HINTS) are
            excluded with a warning.
        correlation_threshold: Minimum association to report a measured finding.
        include_mutual_information: Deprecated and ignored. The screen no longer
            publishes binned mutual information, Pearson on category codes or
            Spearman beside its one estimator; passing it warns.
        include_known_patterns: Whether to mark name matches for review.
        min_sample_size: Minimum aligned rows for a pair to be measured.
        max_cardinality: Maximum unique values for a nominal feature column
            to be measured directly. A nominal column with more unique values,
            or with a distinct value for more than half its rows, would make a
            sparse contingency table and is treated as ``high_cardinality``
            says.
        significance_level: Threshold for the ADJUSTED permutation p-value
            (default 0.05). Set to 1.0 to disable p-value gating.
        nominal_columns: Columns to read as categories whatever their dtype,
            such as integer-coded race, ZIP or occupation codes. Applies to
            features and protected attributes alike. A text feature with more
            distinct values than a contingency table holds, whose values almost
            all read as numbers in one format ("53211.47", "$53,211.47",
            "53.211,47 €", with absence markers such as "unknown" read as
            missing), is read as numbers with a warning, unless it is named
            here; one that holds numbers it cannot read safely is not_testable.
            A code with a leading zero, a code or postcode name, a postcode
            format, or blocks of one width with wide gaps stays text.
        n_permutations: The fewest permutation draws per pair (default 199).
            Raised to ``ceil(2 m / significance_level)`` for a family of ``m``
            measured pairs (``ceil(2 / significance_level)`` uncorrected), so
            an adjusted p-value below the gate is attainable at all; the count
            used is ``evidence["n_permutations"]``. 0 skips the test;
            ``pvalue`` is then None, the gate is not applied, and
            ``evidence["pvalue_status"]`` says so.
        correction: Multiple-testing correction over every pair of the call:
            ``"benjamini_hochberg"`` (default), ``"fdr"``, ``"bonferroni"`` or
            ``"none"``. Anything else raises ``ConfigurationError``.
        random_state: Seed of the permutation draws.
        high_cardinality: ``"encode"`` (default) or ``"skip"``. With
            ``"encode"`` a high-cardinality nominal feature is screened, not
            skipped: a postcode-like column (Swiss, German, US and UK formats,
            or fixed-length digit codes) is rolled up by prefix to the finest
            unit within ``max_cardinality`` and measured like any nominal
            column; any other one (or a postcode whose coarsest unit is still
            too fine) gets out-of-fold target encoding of the attribute, read
            as Somers' D (``2 AUC - 1``) of the cross-validated AUC and tested
            against a refit label-permutation null. The encoding is recorded
            in ``evidence["encoding"]`` and in the ledger row; the column's
            values are never returned. ``"skip"`` keeps the behaviour before
            G-10: the column is left out and recorded as not testable.

    Returns:
        A list of ProxyVariableResult, sorted by risk level, which also carries
        ``test_ledger`` (one row per pair attempted, including every pair that
        could not be measured and why) and ``not_assessed``.

    Example:
        >>> results = identify_proxy_variables(
        ...     df,
        ...     protected_attributes=['gender', 'race'],
        ...     correlation_threshold=0.3
        ... )
        >>> for r in results:
        ...     print(f"{r.feature} -> {r.protected_attribute}:")
        ...     print(f"  Association: {r.correlation:.3f} ({r.correlation_type})")
        ...     print(f"  Risk: {r.risk_level.value}, adjusted p: {r.adjusted_pvalue}")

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

    Ledger row: identify_proxy_variables. See docs/BETA_GO_LIVE_PLAN.md for the
    batch definitions.
    (end Beta Go-Live proof status)
    """
    from vfairness.evaluation.vfairness_metrics._statistics import (
        apply_multiple_testing_correction,
        validate_parameter,
    )
    from vfairness.exceptions import ConfigurationError

    # R-03 (2026-11-30). A finding needs `value >= correlation_threshold`, which is
    # False for every pair against NaN: a NaN threshold returned an empty screen,
    # measured on 500 rows where income is a critical proxy for race (r about
    # 0.96), with no warning. An association lies in [0, 1], so a threshold
    # outside it grades nothing either.
    correlation_threshold = validate_parameter(
        correlation_threshold,
        "correlation_threshold",
        low=0.0,
        high=1.0,
        low_inclusive=True,
        high_inclusive=True,
        fn="identify_proxy_variables",
    )
    # A NaN row floor read every pair (len < NaN is False).
    validate_parameter(
        min_sample_size,
        "min_sample_size",
        low=1.0,
        high=None,
        low_inclusive=True,
        fn="identify_proxy_variables",
    )
    if correction not in ("benjamini_hochberg", "fdr", "bonferroni", "none"):
        raise ConfigurationError(
            f"identify_proxy_variables: unknown correction {correction!r}; use "
            f"'benjamini_hochberg', 'fdr', 'bonferroni' or 'none'."
        )
    if high_cardinality not in HIGH_CARDINALITY_MODES:
        raise ConfigurationError(
            f"identify_proxy_variables: high_cardinality must be 'encode' or 'skip', "
            f"got {high_cardinality!r}"
        )
    if include_mutual_information is not None:
        warnings.warn(
            "identify_proxy_variables: include_mutual_information is deprecated and "
            "ignored. The screen reports one type-aware association with a "
            "permutation p-value; binned mutual information is no longer computed.",
            DeprecationWarning,
            stacklevel=2,
        )
    nominal = set(nominal_columns or [])
    ledger: List[Dict[str, Any]] = []
    # Every measured pair, before the family correction decides which of them
    # are findings.
    measured: List[Dict[str, Any]] = []

    if feature_columns is None:
        feature_columns = [c for c in df.columns if c not in protected_attributes]
        # Only in auto-detect mode: infer the target column by name so the
        # audit does not scan the outcome itself as a proxy candidate. An
        # explicit feature_columns list is respected as-is.
        if outcome_column is None:
            inferred = [c for c in feature_columns if str(c).strip().lower() in _OUTCOME_NAME_HINTS]
            if inferred:
                warnings.warn(
                    f"Excluding likely outcome column(s) {inferred} from "
                    f"proxy candidates. Pass outcome_column or "
                    f"feature_columns explicitly to override.",
                    UserWarning,
                    stacklevel=2,
                )
                feature_columns = [c for c in feature_columns if c not in inferred]

    # An explicitly named outcome column is never a proxy candidate,
    # regardless of how feature_columns was supplied.
    if outcome_column is not None:
        feature_columns = [c for c in feature_columns if c != outcome_column]

    # A caller who names a column that is not in the frame gets it dropped, so
    # a config listing five features could screen four and report the result as
    # if it had screened five. Warned once here, and recorded in the ledger.
    unknown_features = [c for c in feature_columns if c not in df.columns]
    if unknown_features:
        warnings.warn(
            f"feature_columns names {len(unknown_features)} column(s) that are "
            f"not in the frame: {unknown_features[:10]}. They were NOT screened "
            f"against any protected attribute and are absent from the result "
            f"for that reason, not because they are clean.",
            UserWarning,
            stacklevel=2,
        )

    # NUMBERS HELD AS TEXT ARE READ AS NUMBERS (G2-R2 re-audit, 2026-12-01). An
    # income stored as two-decimal text was a category by dtype, too fine for a
    # contingency table, so it was target-encoded: 229 levels seen two or three
    # times each taught the encoding almost nothing and a 0.56 proxy read
    # "clean" with no warning. A text feature past the cardinality a table holds
    # whose values almost all read as finite numbers is read as numbers
    # (_encoding._numbers_held_as_text); one named in nominal_columns is not.
    # G2-R3 re-audit (2026-12-01): "$20.53", "20,53" and text with 8% "unknown"
    # went back to the encoding and read clean. The reader now parses units,
    # separators and absence markers by a stated rule, and a column that holds
    # numbers it cannot read safely is NOT TESTABLE, never a category.
    numbers_from_text: Dict[str, Dict[str, Any]] = {}
    text_not_read: Dict[str, str] = {}
    for feature in feature_columns:
        if (
            feature not in df.columns
            or feature in nominal
            or feature in protected_attributes
            or pd.api.types.is_numeric_dtype(df[feature])
        ):
            continue
        n_unique = int(df[feature].nunique())
        n_rows = int(df[feature].notna().sum())
        if not (n_unique > max_cardinality or (n_rows > 0 and n_unique / n_rows > 0.5)):
            continue
        read = _numbers_held_as_text(str(feature), df[feature])
        if read is None:
            continue
        if read.numbers is None:
            text_not_read[feature] = str(read.reason)
            continue
        if not numbers_from_text:
            df = df.copy()
        df[feature] = read.numbers
        numbers_from_text[feature] = read.summary()
    if numbers_from_text:
        warnings.warn(
            f"identify_proxy_variables: {len(numbers_from_text)} text column(s) hold numbers "
            f"and were read as numbers: {list(numbers_from_text)[:10]} (format, absence "
            f"markers read as missing, and values that did not read, read as missing: "
            f"{numbers_from_text}). Name a column in nominal_columns to read it as categories "
            f"instead.",
            UserWarning,
            stacklevel=2,
        )
    if text_not_read:
        warnings.warn(
            f"identify_proxy_variables: {len(text_not_read)} text column(s) hold numbers that "
            f"could not be read safely and were NOT screened: {text_not_read}. These are "
            f"UNASSESSED, not clean. Convert the column to numbers, or name it in "
            f"nominal_columns to read it as categories.",
            UserWarning,
            stacklevel=2,
        )

    for attr in protected_attributes:
        if attr not in df.columns:
            # "Screened and found nothing" and "never looked" must not be the
            # same empty list. Measured 2026-09-17: a frame whose column is
            # spelled 'sex' returned [] with no warning for 'gender'.
            warnings.warn(
                f"Protected attribute '{attr}' is not a column of the frame "
                f"(columns: {sorted(str(c) for c in df.columns)[:20]}), so NO "
                f"feature was screened against it. Proxy risk is UNASSESSED "
                f"for this attribute, not clean.",
                UserWarning,
                stacklevel=2,
            )
            ledger.append(
                _ledger_row(
                    attr,
                    "*",
                    status="not_testable",
                    reason="the protected attribute is not a column of the frame",
                )
            )
            continue

        attr_series = df[attr].dropna()
        if len(attr_series) < min_sample_size:
            warnings.warn(
                f"Too few samples to assess proxies for '{attr}' "
                f"(n={len(attr_series)} < min_sample_size={min_sample_size}). "
                f"Proxy risk is UNASSESSED for this attribute, not clean.",
                UserWarning,
                stacklevel=2,
            )
            ledger.append(
                _ledger_row(
                    attr,
                    "*",
                    status="below_minimum_size",
                    reason=(
                        f"{len(attr_series)} observed value(s), below min_sample_size="
                        f"{min_sample_size}"
                    ),
                )
            )
            continue

        if _encode_for_correlation(attr_series) is None:
            # A column the screen cannot read at all (an object column holding
            # lists, for instance): every feature would go unscreened.
            warnings.warn(
                f"Protected attribute '{attr}' could not be encoded for "
                f"correlation (dtype={df[attr].dtype}), so NO feature was "
                f"screened against it. Proxy risk is UNASSESSED for this "
                f"attribute, not clean.",
                UserWarning,
                stacklevel=2,
            )
            ledger.append(
                _ledger_row(
                    attr,
                    "*",
                    status="not_testable",
                    reason=f"the attribute could not be encoded (dtype {df[attr].dtype})",
                )
            )
            continue

        for feature in unknown_features:
            ledger.append(
                _ledger_row(
                    attr, feature, status="not_testable", reason="not a column of the frame"
                )
            )

        skipped_small = []
        skipped_cardinality = []
        not_encoded: List[str] = []
        failed: List[str] = []
        for feature in feature_columns:
            if feature not in df.columns or feature == attr:
                continue
            if feature in text_not_read:
                ledger.append(
                    _ledger_row(
                        attr,
                        feature,
                        status="not_testable",
                        reason=(
                            "the column holds numbers written as text that could not be read "
                            f"safely: {text_not_read[feature]}"
                        ),
                    )
                )
                continue

            overlap, n_inf = _complete_pair(df[[feature, attr]])
            n_overlap = len(overlap)
            if n_overlap < min_sample_size:
                skipped_small.append(feature)
                ledger.append(
                    _ledger_row(
                        attr,
                        feature,
                        status="below_minimum_size",
                        reason=(
                            f"{n_overlap} aligned non-null row(s), below "
                            f"min_sample_size={min_sample_size}"
                            + (
                                f" ({n_inf} row(s) holding an infinite value were left out)"
                                if n_inf
                                else ""
                            )
                        ),
                    )
                )
                continue

            # High-cardinality filter, for NOMINAL features only: a sparse
            # contingency table inflates Cramér's V, while a continuous feature
            # naturally has ~n unique values and is measured by the correlation
            # ratio, which is not inflated by cardinality.
            feature_nominal = feature in nominal or not pd.api.types.is_numeric_dtype(df[feature])
            if feature_nominal:
                n_unique = df[feature].nunique()
                n_rows = len(df[feature].dropna())
                too_many = n_unique > max_cardinality or (n_rows > 0 and n_unique / n_rows > 0.5)
                if too_many and high_cardinality == "encode":
                    try:
                        encoded, why_not = _measure_encoded(
                            df,
                            feature,
                            attr,
                            attr_nominal=attr in nominal,
                            max_cardinality=max_cardinality,
                            random_state=random_state,
                        )
                    except Exception as exc:  # noqa: BLE001 (recorded, never swallowed)
                        failed.append(feature)
                        ledger.append(
                            _ledger_row(
                                attr,
                                feature,
                                status="failed",
                                reason=f"encoding the column raised {type(exc).__name__}: {exc}",
                            )
                        )
                        continue
                    if encoded is None:
                        not_encoded.append(feature)
                        ledger.append(
                            _ledger_row(
                                attr,
                                feature,
                                status="not_testable",
                                reason=(
                                    f"{n_unique} distinct values exceed max_cardinality="
                                    f"{max_cardinality} or half the rows, and the encoded "
                                    f"column could not be tested: {why_not}"
                                ),
                            )
                        )
                        continue
                    measured.append(encoded)
                    continue
                if too_many:
                    skipped_cardinality.append(feature)
                    ledger.append(
                        _ledger_row(
                            attr,
                            feature,
                            status="not_testable",
                            reason=(
                                f"{n_unique} distinct values exceed max_cardinality="
                                f"{max_cardinality} or half the rows"
                            ),
                        )
                    )
                    continue

            try:
                # The association only; the permutation count depends on how
                # many pairs are measured, so the tests run after the loop.
                record = _measure_pair(
                    df,
                    feature,
                    attr,
                    feature_nominal=feature in nominal,
                    attr_nominal=attr in nominal,
                    n_permutations=0,
                    random_state=random_state,
                )
            except Exception as exc:  # noqa: BLE001 (recorded, never swallowed)
                failed.append(feature)
                ledger.append(
                    _ledger_row(
                        attr,
                        feature,
                        status="failed",
                        reason=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue

            if not np.isfinite(record["value"]):
                warnings.warn(
                    f"proxy screen for '{feature}' vs '{attr}': the "
                    f"{_ESTIMATOR_LABEL[record['estimator']]} association could not be "
                    f"computed on this data, so the pair is NOT SCREENED. This is a "
                    f"could-not-check, not a finding that the feature is clean.",
                    UserWarning,
                    stacklevel=2,
                )
                ledger.append(
                    _ledger_row(
                        attr,
                        feature,
                        status="not_testable",
                        reason="the association is not defined on this data",
                        n_per_group=record["n_per_group"],
                    )
                )
                continue
            measured.append(record)

        if skipped_small:
            warnings.warn(
                f"Too few overlapping samples to assess "
                f"{len(skipped_small)} feature(s) as proxies for '{attr}' "
                f"(< min_sample_size={min_sample_size}): "
                f"{skipped_small[:10]}. These are UNASSESSED, not clean.",
                UserWarning,
                stacklevel=2,
            )

        if skipped_cardinality:
            warnings.warn(
                f"{len(skipped_cardinality)} categorical feature(s) exceeded "
                f"max_cardinality={max_cardinality} (or hold a distinct value "
                f"for more than half the rows) and were NOT screened as proxies "
                f"for '{attr}': {skipped_cardinality[:10]}. These are "
                f"UNASSESSED, not clean. Bucket a high-cardinality column, or "
                f"raise max_cardinality, to bring it into the screen.",
                UserWarning,
                stacklevel=2,
            )

        if not_encoded:
            # Said out loud (G2-R re-audit, 2026-12-01): an encoded column that
            # could not be tested sat in the ledger only, with no warning, so a
            # 0.87 proxy held as text read like a clean screen to a caller who
            # looked at the findings.
            warnings.warn(
                f"{len(not_encoded)} high-cardinality feature(s) could not be screened "
                f"through an encoding against '{attr}': {not_encoded[:10]}. These are "
                f"UNASSESSED, not clean; result.test_ledger gives each reason (a numeric "
                f"column stored as text is one: pass it as numbers).",
                UserWarning,
                stacklevel=2,
            )

        if failed:
            warn_not_assessed(
                "identify_proxy_variables",
                measured=0,
                total=len(failed),
                unit=f"feature(s) that raised while being measured against '{attr}'",
                requirement="a pair that raises cannot be screened",
                reporting="a 'failed' row for each in result.test_ledger",
                instead_of="dropping the pair without a trace",
            )

    # The permutation tests, with enough draws for the family (see
    # _family_permutations): 199 draws over 31 pairs left a single proxy of
    # eta 0.78 on 500 rows at adjusted p 0.155, below the gate by construction.
    if n_permutations >= 1 and measured:
        n_draws = _family_permutations(
            len(measured),
            significance_level,
            n_permutations,
            correction,
            "identify_proxy_variables",
        )
        for r in measured:
            if "_permutation" in r:
                # A target-encoded pair: the whole cross-fit is repeated on
                # shuffled labels (see _encoding._target_encoding_screen).
                r["pvalue"], r["n_permutations"] = r["_permutation"](n_draws)
                continue
            # A rolled-up postcode is tested on the rolled-up column it was
            # measured on, read as nominal.
            pair = r.get("_frame")
            if pair is None:
                pair, _n_inf = _complete_pair(df[[r["feature"], r["attr"]]])
            r["pvalue"], r["n_permutations"] = _assoc.permutation_pvalue(
                pair[r["feature"]],
                pair[r["attr"]],
                a_nominal=r["feature"] in nominal or "_frame" in r,
                b_nominal=r["attr"] in nominal,
                n_permutations=n_draws,
                random_state=random_state,
            )
    for r in measured:
        r.pop("_permutation", None)
        r.pop("_frame", None)

    # One correction family over every pair of the call.
    tested = [r for r in measured if r["pvalue"] is not None]
    family_size = len(tested)
    if tested:
        mt = apply_multiple_testing_correction(
            np.array([r["pvalue"] for r in tested], dtype=float),
            method=correction,  # type: ignore[arg-type]
            alpha=significance_level,
        )
        for r, adj in zip(tested, mt.adjusted_p_values):
            r["adjusted_pvalue"] = float(adj) if np.isfinite(adj) else None
    for r in measured:
        r.setdefault("adjusted_pvalue", None)

    results = _ProxyScreenResult()
    for r in measured:
        result, status = _classify_pair(
            r,
            correlation_threshold=correlation_threshold,
            significance_level=significance_level,
            include_known_patterns=include_known_patterns,
            correction=correction,
            family_size=family_size,
        )
        row = dict(
            _ledger_row(
                r["attr"],
                r["feature"],
                status=status,
                reason=_ledger_reason(r, status, correlation_threshold, significance_level),
                test=_ledger_test(r),
                n_per_group=r["n_per_group"],
            ),
            pvalue=r["pvalue"],
            adjusted_pvalue=r["adjusted_pvalue"],
            association=r["value"],
        )
        if r.get("encoding") is not None:
            row["encoding"] = dict(r["encoding"])
        if r["feature"] in numbers_from_text:
            row["feature_read_as"] = "numbers held as text, read as numbers"
            row["text_read"] = dict(numbers_from_text[r["feature"]])
        ledger.append(row)
        if result is not None:
            results.append(result)

    for row in ledger:
        row["family_size"] = family_size

    risk_order = {
        ProxyRiskLevel.CRITICAL: 0,
        ProxyRiskLevel.HIGH: 1,
        ProxyRiskLevel.MEDIUM: 2,
        ProxyRiskLevel.LOW: 3,
        ProxyRiskLevel.NEGLIGIBLE: 4,
    }
    results.sort(key=lambda x: (risk_order[x.risk_level], -abs(x.correlation)))
    results.test_ledger = ledger
    return results


#: The most permutation draws a pair is given, whatever the family size.
_MAX_FAMILY_PERMUTATIONS = 9999


def _family_permutations(m: int, alpha: float, requested: int, correction: str, where: str) -> int:
    """Permutation draws per test, so that the family can reach ``alpha``.

    A permutation p-value is never below ``1 / (B + 1)``, so in a family of
    ``m`` tests under Benjamini-Hochberg or Bonferroni a single real effect can
    only pass when ``m / (B + 1) < alpha``. A fixed ``B`` therefore makes the
    gate unreachable once the family is large enough, and a strong association
    is reported clean by construction. The draws are raised to
    ``ceil(2 m / alpha)`` (``ceil(2 / alpha)`` uncorrected), so the smallest
    attainable adjusted p-value is half of alpha and one chance exceedance does
    not push a real effect over the gate; never below what the caller asked
    for, and capped at ``_MAX_FAMILY_PERMUTATIONS`` with a warning when the cap
    leaves the gate out of reach. The sequential stop in
    ``_association.permutation_pvalue`` keeps a null pair cheap: only a strong
    association uses the full count.
    """
    if not 0.0 < alpha < 1.0:
        return int(requested)
    k = 1 if correction == "none" else max(1, int(m))
    needed = int(math.ceil(2 * k / alpha))
    draws = max(int(requested), needed)
    if draws > _MAX_FAMILY_PERMUTATIONS:
        draws = _MAX_FAMILY_PERMUTATIONS
        if k / (draws + 1) >= alpha:
            warnings.warn(
                f"{where}: {m} tests in one family need more than "
                f"{_MAX_FAMILY_PERMUTATIONS} permutation draws each for an adjusted "
                f"p-value below {alpha} to be attainable at all, so no pair can pass "
                f"the significance gate. A clean result here is NOT evidence of no "
                f"association; screen fewer columns.",
                UserWarning,
                stacklevel=3,
            )
    return draws


def _measure_pair(
    df: pd.DataFrame,
    feature: str,
    attr: str,
    *,
    feature_nominal: bool,
    attr_nominal: bool,
    n_permutations: int,
    random_state: Optional[int],
) -> Dict[str, Any]:
    """One pair's association, its estimator and its permutation p-value."""
    from vfairness.evaluation.vfairness_metrics.discovery import association_strength

    pair, _n_inf = _complete_pair(df[[feature, attr]])
    f_vals, a_vals = pair[feature], pair[attr]
    f_num = _assoc.is_numeric_side(f_vals, feature_nominal)
    a_num = _assoc.is_numeric_side(a_vals, attr_nominal)
    estimator = _assoc.estimator_for(f_num, a_num)
    value = association_strength(f_vals, a_vals, a_nominal=feature_nominal, b_nominal=attr_nominal)
    pvalue: Optional[float] = None
    n_perm = 0
    if np.isfinite(value):
        pvalue, n_perm = _assoc.permutation_pvalue(
            f_vals,
            a_vals,
            a_nominal=feature_nominal,
            b_nominal=attr_nominal,
            n_permutations=n_permutations,
            random_state=random_state,
        )
    return {
        "feature": feature,
        "attr": attr,
        "value": float(value),
        "estimator": estimator,
        "pvalue": pvalue,
        "n_permutations": n_perm,
        "n": int(len(pair)),
        "n_per_group": _n_per_group(a_vals, a_num),
        "feature_cardinality": int(f_vals.nunique()),
        "attr_cardinality": int(a_vals.nunique()),
        "type_basis": {
            "feature": "declared nominal" if feature_nominal else "from dtype",
            "protected_attribute": "declared nominal" if attr_nominal else "from dtype",
        },
    }


def _measure_encoded(
    df: pd.DataFrame,
    feature: str,
    attr: str,
    *,
    attr_nominal: bool,
    max_cardinality: int,
    random_state: Optional[int],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Measure a high-cardinality nominal feature through an encoding (G-10).

    A postcode-like column is rolled up by prefix; when the rolled-up column
    fits a contingency table it is measured like any nominal column. Anything
    else is target-encoded out of fold. Returns ``(record, None)`` or
    ``(None, reason)``; the record carries the private keys ``_frame`` (the
    rolled-up pair) or ``_permutation`` (the target-encoding permutation test),
    which the caller removes.
    """
    pair, _n_inf = _complete_pair(df[[feature, attr]])
    f_vals, a_vals = pair[feature], pair[attr]
    a_num = _assoc.is_numeric_side(a_vals, attr_nominal)
    roll = _postcode_rollup_for_screen(str(feature), f_vals, max_cardinality)
    encoding: Dict[str, Any] = {}
    series = f_vals
    if roll is not None:
        encoding = {
            "method": "prefix_rollup",
            "scheme": roll["scheme"],
            "scheme_basis": roll["scheme_basis"],
            "level": roll["level"],
            "levels_before": roll["levels_before"],
            "levels_after": roll["levels_after"],
            "unreadable_rows": roll["unreadable"],
        }
        series = roll["series"]
        if roll["fits"]:
            sub = pd.DataFrame({feature: series.astype("object"), attr: a_vals}).dropna()
            if len(sub) < 10:
                return None, "too few rows could be read in the postcode format"
            record = _measure_pair(
                sub,
                feature,
                attr,
                feature_nominal=True,
                attr_nominal=attr_nominal,
                n_permutations=0,
                random_state=random_state,
            )
            record["type_basis"] = dict(record["type_basis"], feature="rolled up by prefix")
            record["encoding"] = encoding
            record["_frame"] = sub
            if not np.isfinite(record["value"]):
                return None, "the association is not defined on the rolled-up column"
            return record, None
    screen = _target_encoding_screen(
        series, a_vals, attr_nominal=attr_nominal, random_state=random_state
    )
    target: Dict[str, Any] = {
        "method": "oof_target_encoding",
        "folds": screen["folds"],
        "smoothing": screen["smoothing"],
        "class_basis": screen["class_basis"],
        "classes_not_assessed": screen["classes_not_assessed"],
        "auc": screen["auc"],
        "levels_before": int(f_vals.nunique()),
        "repeated_level_share": screen.get("repeated_level_share"),
    }
    if encoding:
        target["after"] = encoding
    if screen["reason"] is not None or not np.isfinite(screen["value"]):
        return None, screen["reason"] or "the cross-validated AUC is not defined on this data"
    record = {
        "feature": feature,
        "attr": attr,
        "value": float(screen["value"]),
        "estimator": OOF_TARGET_ENCODING_AUC,
        "pvalue": None,
        "n_permutations": 0,
        "n": int(screen["n"]),
        "n_per_group": _n_per_group(a_vals, a_num),
        "feature_cardinality": int(f_vals.nunique()),
        "attr_cardinality": int(a_vals.nunique()),
        "type_basis": {
            "feature": "high-cardinality nominal, target-encoded out of fold",
            "protected_attribute": "declared nominal" if attr_nominal else "from dtype",
        },
        "encoding": target,
        "_permutation": screen["permutation"],
    }
    return record, None


def _ledger_test(r: Dict[str, Any]) -> str:
    """The ledger's test text, naming the encoding a feature went through."""
    label = _ESTIMATOR_LABEL[r["estimator"]]
    enc = r.get("encoding") or {}
    if enc.get("method") == "prefix_rollup":
        return f"permutation test of {label} on the {enc['level']}"
    if enc.get("method") == "oof_target_encoding":
        return f"refit label-permutation test of the {label}"
    return f"permutation test of {label}"


def _ledger_reason(r: Dict[str, Any], status: str, threshold: float, alpha: float) -> str:
    label = _ESTIMATOR_LABEL[r["estimator"]]
    p = r["adjusted_pvalue"]
    p_text = "not tested" if p is None else f"{p:.3g}"
    if status == "finding":
        return f"{label} {r['value']:.3f} >= {threshold} with adjusted p {p_text} < {alpha}"
    return f"{label} {r['value']:.3f}, adjusted p {p_text}: below the threshold or not significant"


def _classify_pair(
    r: Dict[str, Any],
    *,
    correlation_threshold: float,
    significance_level: float,
    include_known_patterns: bool,
    correction: str,
    family_size: int,
) -> Tuple[Optional[ProxyVariableResult], str]:
    """Decide what a measured pair is. Returns (result or None, ledger status)."""
    feature, attr, value = r["feature"], r["attr"], r["value"]
    adj = r["adjusted_pvalue"]
    gate_applies = adj is not None and significance_level < 1.0
    significant = (adj < significance_level) if gate_applies else True
    measured_finding = value >= correlation_threshold and significant
    name_match = _check_known_patterns(feature, attr) if include_known_patterns else None

    if not measured_finding and name_match is None:
        return None, "clean"

    label = _ESTIMATOR_LABEL[r["estimator"]]
    attr_key = _attr_catalogue_key(attr)
    p_text = "not tested" if adj is None else f"{adj:.3g}"
    if measured_finding:
        risk_level = _determine_risk_level(value, feature, attr, False)
        evidence_kind = MEASURED_ASSOCIATION
        recommendations = _generate_proxy_recommendations(
            feature, attr, risk_level, value, measure=f"{label} {value:.2f}, adjusted p {p_text}"
        )
    else:
        risk_level = ProxyRiskLevel.LOW
        evidence_kind = NAME_PRIOR
        recommendations = [
            f"REVIEW: '{feature}' is named like a known proxy for '{attr}', but the "
            f"association was not shown ({label} {value:.2f}, adjusted p {p_text}). "
            f"This is a prior from the column name, not a finding; check what the "
            f"column holds before acting on it."
        ]

    evidence = {
        "evidence_kind": evidence_kind,
        "estimator": r["estimator"],
        "name_match": name_match,
        "type_basis": r["type_basis"],
        "n_permutations": r["n_permutations"],
        "feature_cardinality": r["feature_cardinality"],
        "attr_cardinality": r["attr_cardinality"],
        "attribute_catalogue_key": attr_key,
        "risk_bands": dict(PROXY_ASSOCIATION_BANDS),
        "risk_band_basis": "Cohen (1988) conventions at 0.1/0.3/0.5; 0.7 a library convention",
        "pvalue_status": "computed" if r["pvalue"] is not None else "not_computed",
    }
    if r.get("encoding") is not None:
        evidence["encoding"] = dict(r["encoding"])
    if attr_key is None:
        recommendations.append(_unmapped_attribute_note(attr))

    result = ProxyVariableResult(
        feature=feature,
        protected_attribute=attr,
        correlation=value,
        correlation_type=label,
        risk_level=risk_level,
        proxy_type=_determine_proxy_type(feature, attr),
        mutual_information=None,
        cramers_v=value if r["estimator"] == _assoc.CRAMERS_V else None,
        pvalue=r["pvalue"],
        sample_size=r["n"],
        affected_groups=_get_affected_groups(attr),
        recommendations=recommendations,
        evidence=evidence,
        adjusted_pvalue=adj,
        correction_method=correction if r["pvalue"] is not None else None,
        family_size=family_size if r["pvalue"] is not None else None,
        evidence_kind=evidence_kind,
    )
    return result, ("finding" if measured_finding else "clean")


def _encode_for_correlation(series: pd.Series) -> Optional[np.ndarray]:
    """Encode a series as floats, or None when it cannot be read at all."""
    try:
        # pd.api.types, not np.issubdtype: pandas 3 string columns carry an
        # Arrow-backed extension dtype that np.issubdtype cannot interpret.
        if pd.api.types.is_numeric_dtype(series):
            return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        return pd.Categorical(series).codes.astype(float)
    except Exception:
        return None


def _attr_catalogue_key(protected_attr: str) -> Optional[str]:
    """Which KNOWN_PROXY_PATTERNS entry this attribute name refers to.

    ``None`` means COULD NOT CHECK -- the attribute is not in the catalogue,
    so no attribute-keyed evidence exists for it and the caller must say so
    rather than reporting the empty lookup as a clean result. See
    :func:`vfairness._names.resolve_attribute_key` for the measurement that
    forced this: with the previous ``key in attr_lower or attr_lower in key``
    substring test, renaming a column from 'gender' to 'sex' turned the same
    0.515 correlation from critical/direct/['Women', 'Non-binary
    individuals'] into high/unclassified/[], and 'sex' is the spelling used
    by both UCI Adult and COMPAS.
    """
    return resolve_attribute_key(protected_attr, KNOWN_PROXY_PATTERNS)


def _unmapped_attribute_note(protected_attr: str) -> str:
    """The disclosure text for an attribute the catalogue does not know."""
    return (
        f"COULD NOT CHECK: '{protected_attr}' matches no entry in the known-proxy "
        f"catalogue ({', '.join(sorted(KNOWN_PROXY_PATTERNS))}), so no attribute-keyed "
        "pattern check and no affected-group lookup were performed. An empty "
        "affected_groups list here means 'not looked up', NOT 'no one is affected'."
    )


def _check_known_patterns(feature: str, protected_attr: str) -> Optional[str]:
    """Whether the feature is NAMED like a known proxy for THIS attribute.

    Whole-token matching through :func:`vfairness._names.tokens_contain`, never
    substring: 'zip' does not match 'unzipped_size' and 'name' does not match
    'username'. When several keywords match, the most specific one (most tokens,
    then longest) decides the tier, so 'job_title' reads as the medium-risk
    'job_title' and not as the high-risk 'title'.

    Returns "high", "medium" or None. A match is a prior from the column name
    and only marks a pair for review; it never raises a risk level.
    """
    attr_key = _attr_catalogue_key(protected_attr)
    if attr_key is None:
        # No catalogue entry means no attribute-keyed evidence. The old
        # substring test would otherwise match EVERY group ("" in "race"),
        # which promoted a 0.31 correlation to CRITICAL on the first pattern
        # that happened to match the feature name.
        return None

    patterns = KNOWN_PROXY_PATTERNS[attr_key]
    tokens = name_token_list(feature)
    candidates = [(kw, "high") for kw in patterns.get("high_risk", [])] + [
        (kw, "medium") for kw in patterns.get("medium_risk", [])
    ]
    hits = [(kw, tier) for kw, tier in candidates if tokens_contain(tokens, kw)]
    if not hits:
        return None
    hits.sort(key=lambda h: (-len(name_token_list(h[0])), -len(h[0])))
    return hits[0][1]


def _determine_risk_level(
    correlation: float,
    feature: str,
    protected_attr: str,
    check_patterns: bool,
) -> ProxyRiskLevel:
    """Risk level from the measured association alone.

    The bands are :data:`PROXY_ASSOCIATION_BANDS`. ``feature``,
    ``protected_attr`` and ``check_patterns`` are kept for callers and are no
    longer read: a name match used to promote a 0.3 association to CRITICAL
    and attach "Removing this feature is strongly recommended" to it, so a
    column called ``zip`` with a medium association got the strongest verdict
    the screen has on the strength of its name.
    """
    bands = PROXY_ASSOCIATION_BANDS
    if correlation >= bands["critical"]:
        return ProxyRiskLevel.CRITICAL
    elif correlation >= bands["high"]:
        return ProxyRiskLevel.HIGH
    elif correlation >= bands["medium"]:
        return ProxyRiskLevel.MEDIUM
    elif correlation >= bands["low"]:
        return ProxyRiskLevel.LOW
    else:
        return ProxyRiskLevel.NEGLIGIBLE


def _name_tokens(name: str) -> set:
    """snake/kebab/space/camelCase -> lowercase word tokens.

    Delegates to :func:`vfairness._names.name_tokens`. This helper used to
    be defined here AND copied byte-identically into
    ``feature_engineering.correlation``, while three further detectors kept
    their own, older variants; a fix landed in one copy and not the others.
    The shared module is the single source of truth so that cannot recur.

    Whole-token matching, never substring: "age" must not match "average"
    and "sex" must not match "sussex". That has to hold for ANY casing, and
    the first version of this helper did not: ``[A-Za-z][a-z]*`` split an
    ALL-CAPS name into single LETTERS, so almost any two upper-case names
    shared one and the caller handed out DIRECT, the strongest label in the
    enum, to unrelated columns. Measured 2026-09-09 before that fix:
    ``_determine_proxy_type("AVERAGE_SPEND", "AGE")`` and
    ``("SUSSEX_COUNTY", "SEX")`` both returned ``direct``, which is the exact
    pair of examples the paragraph above promises cannot happen.

    It also has to hold outside ASCII, and the ``[A-Za-z]+`` replacement did
    not: measured 2026-09-10, ``'género'`` tokenised to ``['g', 'nero']`` and
    ``'peso_g'`` to ``['g', 'peso']``, so ``_determine_proxy_type("peso_g",
    "género")`` returned DIRECT -- weight in grams "directly encoding"
    gender -- while ``("genero_cliente", "género")``, the real direct
    encoding, returned UNCLASSIFIED. Tokens are now taken with a Unicode
    word class and accent-folded, so genero and género are one token.
    """
    return name_tokens(name)


def _determine_proxy_type(feature: str, protected_attr: str) -> ProxyType:
    """Determine the type of the proxy relationship between two named columns.

    The label describes a RELATIONSHIP, so it needs evidence about BOTH sides.
    Keywords in the feature name alone say nothing about which attribute the
    feature stands in for: `credit_score` is a historical proxy for income and
    race, and says nothing about gender. This therefore consults
    ``protected_attr`` through KNOWN_PROXY_PATTERNS, which is keyed BY
    protected attribute.

    Args:
        feature: Feature name
        protected_attr: Protected attribute name the feature is being
            classified AGAINST. Read, not decorative.

    Returns:
        DIRECT when the feature name encodes the protected attribute itself,
        or matches a known direct-encoding pattern FOR THAT ATTRIBUTE;
        HISTORICAL when it matches a known pattern for that attribute rooted
        in historical discrimination; otherwise UNCLASSIFIED. UNCLASSIFIED is
        a "could not determine", not a low-risk verdict: the correlation and
        the risk level are reported independently of it.
    """
    # The feature names the protected attribute itself (gender -> gender_code).
    attr_tokens = _name_tokens(protected_attr)
    if attr_tokens and (attr_tokens & _name_tokens(feature)):
        return ProxyType.DIRECT

    # Evidence about THIS protected attribute: KNOWN_PROXY_PATTERNS is keyed by
    # attribute, so a hit means the feature is a documented proxy for THIS
    # attribute, not merely a suspicious-looking column name.
    if _check_known_patterns(feature, protected_attr) is None:
        return ProxyType.UNCLASSIFIED

    historical_keywords = [
        "zip",
        "zipcode",
        "neighborhood",
        "census",
        "redline",
        "school",
        "college",
        "credit_score",
    ]
    # Whole tokens, as everywhere else in this module: 'zip' must not match
    # 'unzipped' and 'name' must not match 'username'.
    feature_tokens = name_token_list(feature)
    for kw in historical_keywords:
        if tokens_contain(feature_tokens, kw):
            return ProxyType.HISTORICAL

    direct_keywords = ["name", "surname", "title", "salutation"]
    for kw in direct_keywords:
        if tokens_contain(feature_tokens, kw):
            return ProxyType.DIRECT

    # Known proxy for this attribute, but of no recognised kind. The risk is
    # reported by risk_level; the KIND stays unclassified rather than
    # defaulting to DIRECT, the strongest label in the enum.
    return ProxyType.UNCLASSIFIED


def _get_affected_groups(protected_attr: str) -> List[str]:
    """Groups potentially affected by a proxy for this attribute.

    An empty list is ambiguous on its own -- it is returned both for an
    attribute the catalogue knows and has no groups for, and for one the
    catalogue never heard of. Callers disclose the second case through
    :func:`_attr_catalogue_key` / :func:`_unmapped_attribute_note`.
    """
    attr_key = _attr_catalogue_key(protected_attr)
    if attr_key is None:
        # Same trap as _check_known_patterns: "" is a substring of every key,
        # so a blank attribute used to return race's affected groups.
        return []
    return KNOWN_PROXY_PATTERNS[attr_key].get("affected_groups", [])


def _generate_proxy_recommendations(
    feature: str,
    protected_attr: str,
    risk_level: ProxyRiskLevel,
    correlation: float,
    *,
    measure: Optional[str] = None,
) -> List[str]:
    """Recommendations for a MEASURED association at ``risk_level``.

    Only called for pairs whose association cleared the threshold and the test,
    so the CRITICAL text, which recommends removing the feature, can only be
    reached by a measurement.
    """
    recommendations = []
    measure = measure or f"association {correlation:.2f}"

    if risk_level == ProxyRiskLevel.CRITICAL:
        recommendations.append(
            f"CRITICAL: '{feature}' is strongly associated with '{protected_attr}' "
            f"({measure}). Removing this feature is strongly recommended."
        )
        recommendations.append(
            "If the feature is necessary, apply strict fairness constraints or "
            "consider fair representation learning."
        )

    elif risk_level == ProxyRiskLevel.HIGH:
        recommendations.append(
            f"HIGH RISK: '{feature}' shows high correlation with '{protected_attr}'. "
            "Evaluate whether this feature is essential for the model."
        )
        recommendations.append("Consider fairness-aware feature selection or regularization.")

    elif risk_level == ProxyRiskLevel.MEDIUM:
        recommendations.append(
            f"MODERATE RISK: '{feature}' has moderate correlation with '{protected_attr}'. "
            "Monitor for disparate impact in model predictions."
        )

    elif risk_level == ProxyRiskLevel.LOW:
        recommendations.append(
            f"LOW RISK: '{feature}' shows weak correlation. "
            "Continue monitoring but lower priority for intervention."
        )

    return recommendations


def compute_proxy_correlations(
    df: pd.DataFrame,
    feature: str,
    protected_attribute: str,
    *,
    nominal_columns: Optional[List[str]] = None,
    n_permutations: int = 199,
    random_state: Optional[int] = 0,
) -> Dict[str, Any]:
    """
    Measure the association between one feature and one protected attribute.

    Convenience function for one pair, with the estimator and the permutation
    test :func:`identify_proxy_variables` uses (no family correction, since
    there is one pair).

    Args:
        df: DataFrame to analyze
        feature: Potential proxy feature
        protected_attribute: Protected attribute
        nominal_columns: Columns to read as categories whatever their dtype.
        n_permutations: Permutation draws for the p-value (0 skips the test).
        random_state: Seed of the permutation draws.

    Returns:
        Dictionary with the association, its estimator, its p-value and
        metadata. ``all_correlations`` now holds that one estimator and its
        p-value; Pearson on category codes, Spearman and binned mutual
        information are no longer published.
    """
    from vfairness.evaluation.vfairness_metrics.discovery import association_strength

    if feature not in df.columns or protected_attribute not in df.columns:
        return {"error": "Column not found"}

    # The shared reader: an infinite cell is no value (G2-R2 re-audit,
    # 2026-12-01); sample_size counted those rows though the association was
    # read without them.
    pair, n_inf = _complete_pair(df[[feature, protected_attribute]])
    if len(pair) < 10:
        return {"error": "Insufficient overlapping samples"}
    if _encode_for_correlation(pair[feature]) is None or (
        _encode_for_correlation(pair[protected_attribute]) is None
    ):
        return {"error": "Could not encode variables"}

    nominal = set(nominal_columns or [])
    f_nom, a_nom = feature in nominal, protected_attribute in nominal
    f_num = _assoc.is_numeric_side(pair[feature], f_nom)
    a_num = _assoc.is_numeric_side(pair[protected_attribute], a_nom)
    estimator = _assoc.estimator_for(f_num, a_num)
    primary_type = _ESTIMATOR_LABEL[estimator]
    primary = float(
        association_strength(
            pair[feature], pair[protected_attribute], a_nominal=f_nom, b_nominal=a_nom
        )
    )

    # NaN, not 0: an association that could not be measured is not an
    # association of zero. Measured 2026-09-17, a single-level attribute and a
    # continuous feature returned {'primary_correlation': 0, 'risk_level':
    # 'negligible'} before this guard.
    measured = bool(np.isfinite(primary))
    pvalue: Optional[float] = None
    if measured:
        pvalue, _n = _assoc.permutation_pvalue(
            pair[feature],
            pair[protected_attribute],
            a_nominal=f_nom,
            b_nominal=a_nom,
            n_permutations=n_permutations,
            random_state=random_state,
        )
    else:
        warnings.warn(
            f"proxy correlation for '{feature}' vs '{protected_attribute}': the "
            f"{primary_type} association is not defined on this data, so the pair "
            f"is NOT SCREENED. This is a could not check, not a finding that the "
            f"feature is clean.",
            UserWarning,
            stacklevel=2,
        )

    return {
        "feature": feature,
        "protected_attribute": protected_attribute,
        "sample_size": int(len(pair)),
        "n_rows_infinite_left_out": n_inf,
        "primary_correlation": primary,
        "primary_correlation_type": primary_type,
        "estimator": estimator,
        "pvalue": pvalue,
        # Three states on the surface a reader actually reads, so the caller
        # never has to infer "unmeasurable" from a number that looks measured.
        "measurement_status": "measured" if measured else "could_not_measure",
        # One estimator under its long-standing key ("cramers_v",
        # "correlation_ratio"; "abs_pearson" is new, the old "pearson" was
        # signed), NaN when it is not defined, and its permutation p-value.
        "all_correlations": {_LEGACY_KEY[estimator]: primary, "pvalue": pvalue},
        "risk_level": (
            _determine_risk_level(primary, feature, protected_attribute, False).value
            if measured
            else None
        ),
        "is_known_pattern": _check_known_patterns(feature, protected_attribute) is not None,
    }


class _ProxyChainScanResult(List[Dict[str, Any]]):
    """The chains this scan found, PLUS the pairs it could not look at.

    Same shape, and the same reason, as ``ProxyChainResult`` in
    ``feature_engineering/correlation.py``: a bare ``[]`` was one token for
    "looked and found nothing" and for "could not look", and only one of those
    is reassuring. Measured 2026-09-17 on 200 rows where a unique-per-row
    ``customer_ref`` determined ``gender`` perfectly: every link association
    came back NaN, ``corr >= correlation_threshold`` is False for a NaN, and
    this function returned ``[]`` with nothing recorded anywhere.

    It subclasses ``list`` on purpose, so every existing consumer (``for ch in
    ...``, ``len``, ``isinstance(x, list)``, ``... or []``) keeps working
    unchanged, while a caller that wants the coverage can read it.

    Attributes:
        pairs_not_computed: ``(col_a, col_b, reason)`` for every pair whose
            association could NOT be measured. Not pairs that were measured
            and came in under the threshold: those are a finding.
        protected_attribute_present: False when the named attribute is not a
            column of the frame, in which case nothing was examined at all.
        n_chains_found: How many chains passed, of which the list holds the
            strongest ``MAX_CHAINS_RETURNED``; ``truncated`` says whether any
            were left out.
        link_family_sizes: How many links were permutation-tested in each
            correction family (``direct``: feature to protected attribute;
            ``second``: feature to a direct proxy).
    """

    pairs_not_computed: List[Tuple[str, str, str]]
    protected_attribute_present: bool
    n_chains_found: int
    link_family_sizes: Dict[str, int]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.pairs_not_computed = []
        self.protected_attribute_present = True
        self.n_chains_found = 0
        self.link_family_sizes = {"direct": 0, "second": 0}

    @property
    def truncated(self) -> bool:
        """True when more chains were found than the list holds."""
        return self.n_chains_found > len(self)


#: Aligned non-null rows a link needs before its association is measured.
CHAIN_MIN_SAMPLES = 30

#: How many chains the result lists; ``n_chains_found`` counts them all.
MAX_CHAINS_RETURNED = 20


def _complete_pair(pair: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """The rows of ``pair`` where every column holds a value, and how many held an infinity.

    An infinite cell is no more a value than an empty one: ``dropna`` keeps it,
    so a feature infinite on 451 of 500 rows passed a 100-row floor on row count
    and was measured from its 49 finite rows (G2 audit, 2026-12-01; the R-06
    audit found the same in the chain search). One rule for the screen and the
    chain search, so the two never count rows differently.
    """
    rows, n_inf, _by_column = _complete_rows(pair)
    return rows, n_inf


def _measure_link(a: pd.Series, b: pd.Series) -> Tuple[Optional[float], Optional[str]]:
    """One link's association, or None and the reason it has none."""
    from vfairness.evaluation.vfairness_metrics.discovery import association_strength

    # An infinite cell is no more a value than an empty one (R-06 audit,
    # 2026-11-30). dropna kept it, so 400 rows with 97% of one side infinite
    # passed the 30-row floor on row count and were measured from 11 finite
    # rows (0.7226), and the chain search then read as complete.
    pair, n_inf = _complete_pair(pd.DataFrame({"a": a, "b": b}))
    if len(pair) < CHAIN_MIN_SAMPLES:
        return (
            None,
            f"only {len(pair)} aligned non-null row(s), the link needs {CHAIN_MIN_SAMPLES}"
            + (f" ({n_inf} row(s) holding an infinite value were left out)" if n_inf else ""),
        )
    corr = association_strength(pair["a"], pair["b"])
    if corr is None or not np.isfinite(corr):
        # NaN is association_strength saying it could not measure this pair.
        # Comparing it with the threshold answers False and the column silently
        # leaves the scan, so it is recorded instead.
        return (
            None,
            "the association is not defined on this data (see the warning "
            "association_strength raised for the pair)",
        )
    return float(corr), None


def _passing_links(
    links: Dict[Any, Tuple[float, Optional[float]]],
    *,
    threshold: float,
    alpha: float,
) -> Tuple[Dict[Any, Tuple[float, Optional[float], Optional[float]]], int]:
    """The links whose association reaches ``threshold`` and whose
    Benjamini-Hochberg adjusted permutation p-value is below ``alpha``.

    Every measured link with a p-value is in the family, not only those above
    the threshold, so the threshold does not select the family. A link
    without a p-value (no test was asked for) passes on the threshold alone.
    Returns ``({name: (association, p, adjusted p)}, family size)``.
    """
    tested = [k for k, (_c, p) in links.items() if p is not None]
    adjusted: Dict[Any, float] = {}
    if tested:
        from vfairness.evaluation.vfairness_metrics._statistics import (
            apply_multiple_testing_correction,
        )

        mt = apply_multiple_testing_correction(
            np.array([links[k][1] for k in tested], dtype=float),
            method="benjamini_hochberg",
            alpha=alpha,
        )
        adjusted = {k: float(a) for k, a in zip(tested, mt.adjusted_p_values)}
    passing: Dict[Any, Tuple[float, Optional[float], Optional[float]]] = {}
    for k, (corr, p) in links.items():
        adj = adjusted.get(k)
        if corr < threshold:
            continue
        if p is not None and not (adj is not None and adj < alpha):
            continue
        passing[k] = (corr, p, adj)
    return passing, len(tested)


def find_proxy_chains(
    df: pd.DataFrame,
    protected_attribute: str,
    *,
    max_chain_length: int = 2,
    correlation_threshold: float = 0.3,
    significance_level: float = 0.05,
    n_permutations: int = 199,
    random_state: Optional[int] = 0,
) -> List[Dict[str, Any]]:
    """
    Find chains of proxy relationships (A -> B -> Protected).

    Identifies indirect proxies where a feature is associated with another
    feature that is itself a proxy for the protected attribute. Every link is
    measured with the type-aware ``association_strength`` and tested against
    a permutation null of that same statistic (G-24): a link counts when its
    association reaches ``correlation_threshold`` AND its Benjamini-Hochberg
    adjusted p-value is below ``significance_level``, the correction running
    over every measured link of its stage (direct links, then second links).

    Args:
        df: DataFrame to analyze
        protected_attribute: Protected attribute to trace proxies for
        max_chain_length: Maximum length of proxy chains to find
        correlation_threshold: Minimum association for chain links
        significance_level: Threshold for each link's adjusted p-value
        n_permutations: The fewest permutation draws per link (default 199),
            raised where the family needs more for an adjusted p-value below
            ``significance_level`` to be attainable. 0 skips the test, and
            links then pass on the threshold alone with ``link_pvalues`` of
            None.
        random_state: Seed of the permutation draws.

    Returns:
        A ``_ProxyChainScanResult``: still a list of proxy chain dictionaries
        (the strongest ``MAX_CHAINS_RETURNED``) for every existing caller, each
        with ``link_pvalues`` and ``link_adjusted_pvalues`` beside
        ``correlations``, and carrying ``n_chains_found`` (the full count),
        ``truncated``, ``link_family_sizes``, ``pairs_not_computed`` and
        ``protected_attribute_present``, so an empty result can be told apart
        from a scan that could not look. A link whose association is NaN is
        recorded there and never compared with the threshold: ``nan >= 0.3``
        is False, which is how a could-not-check turns itself back into a
        clean bill of health.
    """
    from vfairness.evaluation.vfairness_metrics._statistics import validate_parameter

    # The R-03 threshold check, here too (G2 audit, 2026-12-01). It was added to
    # identify_proxy_variables only: a NaN, negative or above-one threshold
    # returned an empty chain list with nothing in pairs_not_computed and no
    # warning, on data where 0.3 finds A -> B -> race.
    correlation_threshold = validate_parameter(
        correlation_threshold,
        "correlation_threshold",
        low=0.0,
        high=1.0,
        low_inclusive=True,
        high_inclusive=True,
        fn="find_proxy_chains",
    )
    chains: List[Dict[str, Any]] = []
    not_computed: List[Tuple[str, str, str]] = []

    if protected_attribute not in df.columns:
        warnings.warn(
            f"find_proxy_chains: protected attribute {protected_attribute!r} is not a "
            f"column of this frame, so NO chain was examined. The empty result is a "
            f"could not check, not a finding that no proxy chain exists.",
            UserWarning,
            stacklevel=2,
        )
        empty = _ProxyChainScanResult()
        empty.protected_attribute_present = False
        return empty

    # Type-aware association (Cramer's V / eta / |Pearson| by dtype). The
    # legacy Pearson-on-Categorical.codes was invalid for unordered
    # categories and silently missed high-cardinality proxy chains
    # (e.g. zip -> school -> race). One source of truth with the
    # univariate proxy screen.
    def _measure_all(links: List[Tuple[Any, Any]]) -> Dict[Any, Tuple[float, Optional[float]]]:
        """Associations first, then one permutation test per measured link
        with enough draws for the family (``_family_permutations``)."""
        values: Dict[Any, float] = {}
        for col, target in links:
            try:
                corr, why = _measure_link(df[col], df[target])
            except Exception as exc:  # noqa: BLE001 (recorded, never swallowed)
                not_computed.append((str(col), str(target), f"{type(exc).__name__}: {exc}"))
                continue
            if corr is None:
                not_computed.append((str(col), str(target), str(why)))
                continue
            values[(col, target)] = corr
        measured: Dict[Any, Tuple[float, Optional[float]]] = {}
        draws = (
            _family_permutations(
                len(values), significance_level, n_permutations, "fdr", "find_proxy_chains"
            )
            if n_permutations >= 1
            else 0
        )
        for (col, target), corr in values.items():
            p: Optional[float] = None
            if draws:
                pair, _n_inf = _complete_pair(df[[col, target]])
                p, _n = _assoc.permutation_pvalue(
                    pair[col], pair[target], n_permutations=draws, random_state=random_state
                )
            measured[(col, target)] = (corr, p)
        return measured

    direct_measured = {
        col: value
        for (col, _t), value in _measure_all(
            [(c, protected_attribute) for c in df.columns if c != protected_attribute]
        ).items()
    }
    direct_proxies, direct_family = _passing_links(
        direct_measured, threshold=correlation_threshold, alpha=significance_level
    )

    second_family = 0
    if max_chain_length >= 2 and direct_proxies:
        second_measured = _measure_all(
            [
                (c, proxy)
                for proxy in direct_proxies
                for c in df.columns
                if c not in (protected_attribute, proxy) and c not in direct_proxies
            ]
        )
        passing_second, second_family = _passing_links(
            second_measured, threshold=correlation_threshold, alpha=significance_level
        )
        for (col, proxy), (corr, p, adj) in passing_second.items():
            proxy_corr, proxy_p, proxy_adj = direct_proxies[proxy]
            chains.append(
                {
                    "chain": [col, proxy, protected_attribute],
                    "correlations": [corr, proxy_corr],
                    "link_pvalues": [p, proxy_p],
                    "link_adjusted_pvalues": [adj, proxy_adj],
                    "indirect_correlation": corr * proxy_corr,
                    "chain_length": 2,
                }
            )

    chains.sort(key=lambda x: x["indirect_correlation"], reverse=True)

    if not_computed:
        _detail = "; ".join(f"{a} ~ {b}: {why}" for a, b, why in not_computed[:6])
        _more = f" (and {len(not_computed) - 6} more)" if len(not_computed) > 6 else ""
        warnings.warn(
            f"find_proxy_chains: {len(not_computed)} column pair(s) COULD NOT BE "
            f"MEASURED, so this search did not cover the whole frame: {_detail}"
            f"{_more}. A chain through one of those pairs would not appear below, and "
            f"an empty or short result is not evidence that none exists. See "
            f"result.pairs_not_computed.",
            UserWarning,
            stacklevel=2,
        )

    result = _ProxyChainScanResult(chains[:MAX_CHAINS_RETURNED])
    result.pairs_not_computed = not_computed
    result.n_chains_found = len(chains)
    result.link_family_sizes = {"direct": direct_family, "second": second_family}
    return result


# Multivariate / systemic proxy leakage.
#
# Univariate proxy detection asks "does feature X correlate with attribute A?".
# It misses *collective* leakage: features that are each only mildly
# correlated with A but together reconstruct it (e.g. zip + university tier +
# photo score jointly recovering race). The test: train a model on ALL
# non-protected features to predict A, measure the held-out AUC, and compare it
# with the AUC the same procedure reaches when A is shuffled. Shared by Pulse,
# the Navigator proxy handler, and the Bias-Detection module so all three
# report identical leakage figures.


#: Severity of a leakage test that never ran. It is not a band on the AUC
#: scale, it is the absence of one, and it is deliberately NOT a word any
#: threshold comparison produces. BGL-S2 2026-09-16: an empty frame, a 2-row
#: frame and a single-group 200-row frame all returned the identical graded
#: record ``auc=0.5, macro_auc=0.5, worst_group_auc=0.5, severity="negligible",
#: systemic_leakage=False`` with zero warnings, indistinguishable at every
#: machine-read field from the genuine no-leak control (auc 0.5080,
#: "negligible", False). Two prose fields did disclose it, and no scorecard
#: reads prose.
LEAKAGE_NOT_ASSESSED = "not_assessed"

#: AUC bands behind ``severity``. They are CONVENTIONS taken from the
#: platform's Pulse specification, not thresholds calibrated against any
#: outcome or cited from the literature. Read the AUC, its interval and its
#: permutation p-value; the band word is a label for them.
LEAKAGE_SEVERITY_BANDS = {"severe": 0.85, "high": 0.75, "medium": 0.65, "low": 0.55}

#: AUC at or above which ``systemic_leakage`` can be True (also a convention of
#: the Pulse specification). The permutation test must also reject.
SYSTEMIC_LEAKAGE_AUC = 0.70

LEAKAGE_SEVERITY_BASIS = (
    "convention: AUC bands 0.55/0.65/0.75/0.85 and the 0.70 systemic line come from "
    "the platform's Pulse specification; they are not calibrated or cited thresholds"
)

#: Column roles that are never predictors in the leakage test.
LEAKAGE_EXCLUDED_ROLES = frozenset(
    {
        "target",
        "outcome",
        "label",
        "prediction",
        "probability",
        "score",
        "id",
        "identifier",
        "exclude",
        "excluded",
    }
)


@dataclass
class MultivariateProxyResult:
    """Systemic leakage of one protected attribute via all other features.

    Every graded field is Optional and ``None`` is the third state: the test
    did not run, so there is no AUC, no band and no leakage verdict. ``None``
    is never a measurement of no leakage; ``severity`` carries
    :data:`LEAKAGE_NOT_ASSESSED` in that case and ``method`` says which of the
    three ways the test failed to run.
    """

    protected_attribute: str
    # None when no test ran. Never 0.5: chance-level AUC is what a measured
    # no-leak attribute scores, and that is the one thing this must not be
    # confused with.
    auc: Optional[float]  # held-out CV AUC (macro OVR if multiclass)
    chance_auc: float  # 0.5 baseline reference
    severity: str  # negligible|low|medium|high|severe|not_assessed (convention bands)
    # None when no test ran. NOT False: False is the positive statement "this
    # attribute was tested and is not systemically leaked".
    systemic_leakage: Optional[bool]  # auc >= 0.70 and the permutation test rejects
    n_features_used: int
    n_samples: int
    n_classes: int
    method: str
    top_contributors: List[Dict[str, Any]]  # [{feature, importance}]
    interpretation: str
    # Default None, not 0.5. These used to default to chance and the three
    # fallback branches never overwrote them, so to_dict() published a
    # chance-level AUC on both for a test that never ran.
    macro_auc: Optional[float] = None  # avg OVR AUC over all groups
    #: DEPRECATED alias of ``max_class_auc``, kept for one release. The name
    #: said "worst group" while the value is the HIGHEST one-vs-rest AUC of any
    #: single class, i.e. the most identifiable class.
    worst_group_auc: Optional[float] = None
    #: Highest one-vs-rest AUC of any single class with at least 50 rows on
    #: each side (the most identifiable class). Diagnostic only.
    max_class_auc: Optional[float] = None
    #: Permutation p-value of ``auc`` against the label-permutation null named
    #: in ``null_method``. None when no permutation test ran.
    auc_pvalue: Optional[float] = None
    #: 95 percent percentile bootstrap interval of ``auc`` over rows, holding
    #: the out-of-fold scores fixed. None when not computed.
    auc_ci: Optional[Tuple[float, float]] = None
    #: The AUC of each cross-validation fold, so the fold spread can be read.
    fold_aucs: List[float] = field(default_factory=list)
    null_method: Optional[str] = None
    n_permutations: int = 0
    #: Classes of the attribute left out of the test because they had too few
    #: rows, each ``{"class", "n", "reason"}``. They are NOT assessed.
    classes_not_assessed: List[Dict[str, Any]] = field(default_factory=list)
    severity_basis: str = LEAKAGE_SEVERITY_BASIS
    #: High-cardinality nominal predictors brought into the model by an
    #: encoding (G-10), each ``{"column", "method", ...}``: ``prefix_rollup``
    #: (a postcode rolled up to a real unit) or ``oof_target_encoding``
    #: (encoded out of fold inside each cross-validation fold). No values.
    encoded_columns: List[Dict[str, Any]] = field(default_factory=list)
    #: Predictors left out of the model, each ``{"column", "reason"}``. They
    #: are NOT part of the test.
    columns_not_used: List[Dict[str, Any]] = field(default_factory=list)
    #: Rows left out because their attribute value is infinite: an infinity
    #: is no class of the attribute (G2-R3 re-audit, 2026-12-01).
    n_rows_non_finite_attribute: int = 0

    def was_assessed(self) -> bool:
        """Whether a leakage test actually ran for this attribute.

        The one call a consumer needs before reading ``auc`` or
        ``systemic_leakage`` as a measurement.

        BGL grade-1 G08, 2026-09-30. ``self.auc is not None`` re-derived "was
        this measured?" from one door out of six, and NaN is not that door.
        Measured on this repo before the change, on a record carrying
        ``auc=nan, severity='low', systemic_leakage=False``:
        ``was_assessed()`` returned True, so the one call the docstring tells a
        consumer to make before reading ``auc`` said the leakage test HAD run,
        and every gate downstream then read ``nan >= 0.70`` as False, i.e. as a
        clean bill of health. ``inf`` and ``True`` passed it as well
        (``float(True) == 1.0``, which is a perfect reconstruction score).
        ``is_measured`` is the library's canonical rule for the same question
        and refuses all three, so the predicate and the arithmetic below it now
        agree about what counts as a measurement.
        """
        return is_measured(self.auc)

    @_json_boundary
    def to_dict(self) -> Dict[str, Any]:
        return {
            "protected_attribute": self.protected_attribute,
            "auc": self.auc,
            "macro_auc": self.macro_auc,
            "max_class_auc": self.max_class_auc,
            # Deprecated alias of max_class_auc, kept for one release.
            "worst_group_auc": self.worst_group_auc,
            "chance_auc": self.chance_auc,
            "auc_pvalue": self.auc_pvalue,
            "auc_ci": list(self.auc_ci) if self.auc_ci is not None else None,
            "fold_aucs": list(self.fold_aucs),
            "null_method": self.null_method,
            "n_permutations": self.n_permutations,
            "severity": self.severity,
            "severity_basis": self.severity_basis,
            "systemic_leakage": self.systemic_leakage,
            "n_features_used": self.n_features_used,
            "n_samples": self.n_samples,
            "n_classes": self.n_classes,
            "classes_not_assessed": list(self.classes_not_assessed),
            "encoded_columns": [dict(c) for c in self.encoded_columns],
            "columns_not_used": [dict(c) for c in self.columns_not_used],
            "n_rows_non_finite_attribute": self.n_rows_non_finite_attribute,
            "method": self.method,
            "top_contributors": self.top_contributors,
            "interpretation": self.interpretation,
        }


def _leakage_severity(auc: float) -> str:
    """AUC -> severity word, on the convention bands in LEAKAGE_SEVERITY_BANDS."""
    bands = LEAKAGE_SEVERITY_BANDS
    if auc >= bands["severe"]:
        return "severe"
    if auc >= bands["high"]:
        return "high"
    if auc >= bands["medium"]:
        return "medium"
    if auc >= bands["low"]:
        return "low"
    return "negligible"


def _rank_auc_parts(y: np.ndarray, scores: np.ndarray, n_classes: int) -> Tuple[np.ndarray, Any]:
    """Within-class ranks of the scores, and a function from labels to the AUC.

    The AUC is the Mann-Whitney form, so it equals ``roc_auc_score`` (binary:
    the score of class 1; multiclass: the unweighted mean of one-vs-rest AUCs,
    sklearn's ``multi_class="ovr", average="macro"``). Holding the scores
    fixed, a relabelling only changes which ranks are summed, which makes a
    label-permutation null cheap.
    """
    from scipy.stats import rankdata

    n = len(y)
    if n_classes == 2:
        ranks = rankdata(scores[:, 1]).reshape(-1, 1)
    else:
        ranks = np.column_stack([rankdata(scores[:, k]) for k in range(n_classes)])

    def auc_of(labels: np.ndarray) -> float:
        counts = np.bincount(labels, minlength=n_classes).astype(float)
        if n_classes == 2:
            n1 = counts[1]
            s1 = float(ranks[labels == 1, 0].sum())
            return (s1 - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
        sums = np.bincount(labels, weights=ranks[np.arange(n), labels], minlength=n_classes)
        per = (sums - counts * (counts + 1) / 2) / (counts * (n - counts))
        return float(np.mean(per))

    return ranks, auc_of


def multivariate_proxy_leakage(
    df: pd.DataFrame,
    protected_attributes: List[str],
    *,
    feature_columns: Optional[List[str]] = None,
    exclude_columns: Optional[List[str]] = None,
    column_roles: Optional[Dict[str, str]] = None,
    max_rows: int = 5000,
    max_cardinality: int = 50,
    cv: int = 5,
    random_state: int = 0,
    permutation_null: str = "oof_scores",
    n_permutations: Optional[int] = None,
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    high_cardinality: str = "encode",
) -> List[MultivariateProxyResult]:
    """Systemic-leakage test: can each protected attribute be reconstructed
    from all the *non-protected* features together?

    For every attribute A in ``protected_attributes`` a gradient-boosted
    classifier is cross-validated to predict A from all other (non-protected,
    non-excluded) columns, and the held-out ROC AUC (macro one-vs-rest for
    more than two classes, never reflected) is compared with a
    label-permutation null of the same statistic. An AUC well above that null
    means dropping individual proxy columns will not remove A from the data.

    The null (``permutation_null``):

    * ``"oof_scores"`` (default): the fitted out-of-fold scores are held fixed
      and A is shuffled within each fold, ``n_permutations`` times (default
      999). Cheap, but approximate: it ignores the variation that refitting on
      shuffled labels would add.
    * ``"refit"``: the whole cross-validation is refitted on shuffled labels
      ``n_permutations`` times (default 99), the exact test of Ojala and
      Garriga (2010). It costs that many extra cross-validations.

    Args:
        df: dataset
        protected_attributes: columns to try to reconstruct
        feature_columns: predictors (default: all columns except protected /
            excluded)
        exclude_columns: columns never used as predictors (IDs, the target,
            the model decision, oracle labels)
        column_roles: column -> role as recorded at data ingestion. Columns
            whose role is in :data:`LEAKAGE_EXCLUDED_ROLES` (target,
            prediction, probability, id, exclude and their spellings) are
            excluded as if listed in ``exclude_columns``.
        max_rows: row cap for speed (random sample)
        max_cardinality: a nominal predictor with more uniques than this is
            not one-hot encoded; ``high_cardinality`` decides what happens to it
        cv: CV folds
        random_state: determinism
        permutation_null: ``"oof_scores"`` or ``"refit"``, see above
        n_permutations: permutation draws (0 skips the test; ``auc_pvalue``
            is then None and ``systemic_leakage`` rests on the AUC alone)
        n_bootstrap: bootstrap resamples for ``auc_ci`` (0 skips it)
        alpha: level the permutation p-value is compared with for
            ``systemic_leakage``
        high_cardinality: ``"encode"`` (default) or ``"skip"``. With
            ``"encode"`` a nominal predictor above ``max_cardinality`` enters
            the model encoded: a postcode-like column rolled up by prefix to
            the finest unit within ``max_cardinality`` (then one-hot), any
            other one target-encoded out of fold inside each cross-validation
            fold (the training rows by an inner cross-fit, the held-out rows
            from the training rows), so no row's own attribute reaches its
            encoding. ``result.encoded_columns`` lists them. ``"skip"`` leaves
            them out, as before G-10, now with a warning and
            ``result.columns_not_used``.

    Returns:
        List[MultivariateProxyResult], one per protected attribute, measured
        ones sorted by AUC descending, then the not-assessed ones. Never
        raises: an un-modellable attribute yields a not-assessed record with an
        explanatory ``interpretation``. Contributors are ranked by grouped
        permutation importance on the held-out folds (the fall in AUC when a
        source feature's columns are shuffled together). Severity words are
        convention bands (:data:`LEAKAGE_SEVERITY_BANDS`).

    References:
        Ojala, M. and Garriga, G. C. (2010). Permutation tests for studying
        classifier performance. Journal of Machine Learning Research 11,
        1833-1863.

        Feldman, M., Friedler, S. A., Moeller, J., Scheidegger, C. and
        Venkatasubramanian, S. (2015). Certifying and removing disparate
        impact. KDD 2015 (predictability of the protected attribute as the
        test of disparate impact).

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

    Ledger row: multivariate_proxy_leakage. See docs/BETA_GO_LIVE_PLAN.md for the
    batch definitions.
    (end Beta Go-Live proof status)
    """
    from vfairness.exceptions import ConfigurationError

    if permutation_null not in ("oof_scores", "refit"):
        raise ConfigurationError(
            f"multivariate_proxy_leakage: permutation_null must be 'oof_scores' or "
            f"'refit', got {permutation_null!r}"
        )
    if high_cardinality not in HIGH_CARDINALITY_MODES:
        raise ConfigurationError(
            f"multivariate_proxy_leakage: high_cardinality must be 'encode' or 'skip', "
            f"got {high_cardinality!r}"
        )
    if n_permutations is None:
        n_permutations = 999 if permutation_null == "oof_scores" else 99
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import LabelEncoder
    except Exception:  # noqa: BLE001 -- sklearn missing: degrade, never crash
        # Degrading is right; grading is not. Every field a scorecard reads is
        # None and the severity is the not-assessed word, so this record cannot
        # be mistaken for the measured no-leak result it used to be identical
        # to.
        if protected_attributes:
            warnings.warn(
                "multivariate_proxy_leakage: scikit-learn is unavailable, so no "
                "leakage test ran for "
                f"{', '.join(str(a) for a in protected_attributes)}. Those attributes "
                "are NOT assessed; this is not a finding of no leakage.",
                UserWarning,
                stacklevel=2,
            )
        return [
            MultivariateProxyResult(
                protected_attribute=a,
                auc=None,
                chance_auc=0.5,
                severity=LEAKAGE_NOT_ASSESSED,
                systemic_leakage=None,
                n_features_used=0,
                n_samples=0,
                n_classes=0,
                method="unavailable",
                top_contributors=[],
                interpretation=(
                    "scikit-learn unavailable; leakage test skipped. This attribute is "
                    "NOT assessed for systemic leakage."
                ),
            )
            for a in protected_attributes
        ]

    protected_set = {c for c in protected_attributes}
    role_excluded = {
        c
        for c, role in (column_roles or {}).items()
        if str(role).strip().lower() in LEAKAGE_EXCLUDED_ROLES
    }
    excluded = set(exclude_columns or []) | role_excluded | protected_set
    results: List[MultivariateProxyResult] = []

    work = df
    if len(work) > max_rows:
        work = work.sample(max_rows, random_state=random_state)
    # Numbers held as text are read as numbers (G2-R2 re-audit, 2026-12-01),
    # the rule identify_proxy_variables applies: an income stored as
    # two-decimal text was target-encoded into mostly priors, and a 'high'
    # leakage (AUC 0.79 from the floats) read 'low' (0.57) with no warning.
    # G2-R3 re-audit (2026-12-01): one reader for both functions, so "$20.53",
    # "20,53" and text with 8% "unknown" are read as numbers here too, and a
    # column of numbers that cannot be read safely is left out and said so
    # rather than target-encoded into a 'low' leakage.
    numbers_from_text: Dict[str, Dict[str, Any]] = {}
    text_not_read: Dict[str, str] = {}
    for c in list(feature_columns or work.columns):
        if (
            c not in work.columns
            or c in excluded
            or pd.api.types.is_numeric_dtype(work[c])
            or work[c].nunique(dropna=True) <= max_cardinality
        ):
            continue
        read = _numbers_held_as_text(str(c), work[c])
        if read is None:
            continue
        if read.numbers is None:
            text_not_read[str(c)] = str(read.reason)
            continue
        if not numbers_from_text:
            work = work.copy()
        work[c] = read.numbers
        numbers_from_text[str(c)] = read.summary()
    if numbers_from_text:
        warnings.warn(
            f"multivariate_proxy_leakage: {len(numbers_from_text)} text column(s) hold numbers "
            f"and enter the leakage model as numbers: {list(numbers_from_text)[:10]} (format, "
            f"absence markers read as missing, and values that did not read, read as missing: "
            f"{numbers_from_text}).",
            UserWarning,
            stacklevel=2,
        )

    def _model() -> Any:
        return HistGradientBoostingClassifier(
            max_iter=200, max_depth=None, learning_rate=0.12, random_state=random_state
        )

    for attr in protected_attributes:
        if attr not in df.columns:
            continue
        dropped_classes: List[Dict[str, Any]] = []
        n_inf_attr = 0
        columns_not_used: List[Dict[str, Any]] = []
        try:
            preds = feature_columns or [c for c in work.columns if c not in excluded and c != attr]
            preds = [c for c in preds if c in work.columns and c != attr]
            unread = [c for c in preds if str(c) in text_not_read]
            preds = [c for c in preds if str(c) not in text_not_read]
            if unread:
                warnings.warn(
                    f"multivariate_proxy_leakage: {len(unread)} text column(s) hold numbers that "
                    f"could not be read safely and were left out of the leakage model for "
                    f"'{attr}': {[str(c) for c in unread][:10]}. What they carry about "
                    f"'{attr}' is NOT part of this test; result.columns_not_used gives each "
                    f"reason.",
                    UserWarning,
                    stacklevel=2,
                )
            # Nominal predictors too fine to one-hot (G-10): encoded, or
            # with high_cardinality="skip" left out and said so.
            high = [
                c
                for c in preds
                if not pd.api.types.is_numeric_dtype(work[c])
                and work[c].nunique(dropna=True) > max_cardinality
            ]
            encoded_columns: List[Dict[str, Any]] = [
                dict({"column": c, "method": "numbers_held_as_text"}, **k)
                for c, k in numbers_from_text.items()
                if c in [str(p) for p in preds]
            ]
            columns_not_used = [
                {
                    "column": str(c),
                    "reason": (
                        "the column holds numbers written as text that could not be read "
                        f"safely: {text_not_read[str(c)]}"
                    ),
                }
                for c in unread
            ]
            replaced: Dict[str, pd.Series] = {}
            te_cols: List[str] = []
            if high_cardinality == "skip":
                preds = [c for c in preds if c not in high]
                columns_not_used = columns_not_used + [
                    {
                        "column": str(c),
                        "reason": (
                            f"{int(work[c].nunique(dropna=True))} distinct values exceed "
                            f"max_cardinality={max_cardinality} (high_cardinality='skip')"
                        ),
                    }
                    for c in high
                ]
                if high:
                    warnings.warn(
                        f"multivariate_proxy_leakage: {len(high)} high-cardinality column(s) "
                        f"were left out of the leakage model for '{attr}' "
                        f"(high_cardinality='skip'): {[str(c) for c in high][:10]}. What they "
                        f"carry about '{attr}' is NOT part of this test.",
                        UserWarning,
                        stacklevel=2,
                    )
            else:
                # A column the out-of-fold encoding cannot learn from (most rows hold
                # a level of their own: a numeric column stored as text) adds nothing
                # to the model by construction, so it is listed as not used, with
                # the reason, rather than encoded into a column of priors (G2-R
                # re-audit, 2026-12-01).
                unlearnable: List[str] = []
                for c in high:
                    roll = _postcode_rollup_for_screen(str(c), work[c], max_cardinality)
                    if roll is None or not roll["fits"]:
                        why = _unlearnable_reason(
                            _feature_codes(roll["series"] if roll is not None else work[c])
                        )
                        if why is not None:
                            columns_not_used.append({"column": str(c), "reason": why})
                            unlearnable.append(str(c))
                            continue
                    if roll is not None:
                        replaced[c] = roll["series"]
                        info = {
                            "column": str(c),
                            "method": "prefix_rollup",
                            "scheme": roll["scheme"],
                            "level": roll["level"],
                            "levels_before": roll["levels_before"],
                            "levels_after": roll["levels_after"],
                        }
                        if roll["fits"]:
                            encoded_columns.append(info)
                            continue
                        te_cols.append(c)
                        encoded_columns.append(
                            {"column": str(c), "method": "oof_target_encoding", "after": info}
                        )
                        continue
                    te_cols.append(c)
                    encoded_columns.append(
                        {
                            "column": str(c),
                            "method": "oof_target_encoding",
                            "levels_before": int(work[c].nunique(dropna=True)),
                        }
                    )
                if unlearnable:
                    preds = [c for c in preds if str(c) not in unlearnable]
                    warnings.warn(
                        f"multivariate_proxy_leakage: {len(unlearnable)} high-cardinality "
                        f"column(s) hold a distinct value on most rows and were left out of "
                        f"the leakage model for '{attr}': {unlearnable[:10]}. What they carry "
                        f"about '{attr}' is NOT part of this test (if a column holds numbers, "
                        f"pass it as a numeric column).",
                        UserWarning,
                        stacklevel=2,
                    )
            # An infinite attribute value is no class (the shared attribute
            # reader, G2-R3 re-audit, 2026-12-01): "inf" became a class of its own.
            attr_read, n_inf_attr = _attribute_values(work[attr])
            sub = work[preds + [attr]].copy()
            sub[attr] = attr_read
            sub = sub.dropna(subset=[attr])
            if n_inf_attr:
                warnings.warn(
                    f"multivariate_proxy_leakage: {n_inf_attr} row(s) hold an infinite value of "
                    f"'{attr}'; an infinity is no class, so they are left out of the test.",
                    UserWarning,
                    stacklevel=2,
                )
            for c, ser in replaced.items():
                sub[c] = ser.loc[sub.index].astype("object")
            # Continuous / high-cardinality targets (age, income) are binned
            # into quantile buckets: label-encoding every distinct value gives
            # hundreds of singleton classes and a meaningless multiclass AUC.
            attr_col = sub[attr]
            if pd.api.types.is_numeric_dtype(attr_col) and attr_col.nunique(dropna=True) > 20:
                binned = pd.qcut(attr_col, q=5, duplicates="drop")
                if binned.nunique(dropna=True) < 2:
                    binned = pd.cut(attr_col, bins=5, duplicates="drop")
                y_raw = binned.astype("string").fillna("missing")
            else:
                y_raw = attr_col.astype("string").fillna("missing")
            counts = y_raw.value_counts()
            # Need >=2 classes each with enough rows for CV. A class below the
            # floor is RECORDED, not dropped in silence: its members are not in
            # the test, so the AUC says nothing about how identifiable they are.
            floor = max(cv, 10)
            keep = counts[counts >= floor].index
            for label, n_label in counts[counts < floor].items():
                dropped_classes.append(
                    {
                        "class": str(label),
                        "n": int(n_label),
                        "reason": (
                            f"{int(n_label)} row(s), below the {floor} a {cv}-fold "
                            f"cross-validation needs per class; NOT assessed"
                        ),
                    }
                )
            if dropped_classes:
                warnings.warn(
                    f"multivariate_proxy_leakage: {len(dropped_classes)} class(es) of "
                    f"'{attr}' have fewer than {floor} rows and are NOT in the leakage "
                    f"test: {[d['class'] for d in dropped_classes][:10]}. The AUC covers "
                    f"the other classes only; see result.classes_not_assessed.",
                    UserWarning,
                    stacklevel=2,
                )
            sub = sub[y_raw.isin(keep)]
            y_raw = y_raw[y_raw.isin(keep)]
            if y_raw.nunique() < 2 or len(sub) < max(50, cv * 10):
                warnings.warn(
                    f"multivariate_proxy_leakage: not enough labelled rows per class to "
                    f"test reconstruction of '{attr}' ({int(len(sub))} usable row(s), "
                    f"{int(y_raw.nunique())} class(es)). It is UNASSESSED for systemic "
                    f"leakage, not clean.",
                    UserWarning,
                    stacklevel=2,
                )
                results.append(
                    MultivariateProxyResult(
                        protected_attribute=attr,
                        auc=None,
                        chance_auc=0.5,
                        severity=LEAKAGE_NOT_ASSESSED,
                        systemic_leakage=None,
                        n_features_used=len(preds),
                        n_samples=int(len(sub)),
                        n_classes=int(y_raw.nunique()),
                        method="insufficient_data",
                        top_contributors=[],
                        interpretation=(
                            "Not enough labelled rows per class to reliably test "
                            "reconstruction of this attribute. It is NOT assessed for "
                            "systemic leakage, which is not the same as not leaking."
                        ),
                        classes_not_assessed=dropped_classes,
                        columns_not_used=columns_not_used,
                        n_rows_non_finite_attribute=n_inf_attr,
                    )
                )
                continue

            # One-hot encode categorical predictors (bounded cardinality) so
            # the tree can split on individual proxy CATEGORIES. Each source
            # feature remembers its columns, so importance is measured per
            # feature and a one-hot column is never mistaken for another
            # feature that shares its prefix.
            # An infinite predictor value is read as missing and filled with the
            # column median below, like an empty cell; said by name and count
            # (the shared reader, G2-R2 re-audit, 2026-12-01).
            _rows, n_inf_rows, inf_by_column = _complete_rows(
                sub[[c for c in preds if c not in te_cols]], drop_missing=False
            )
            if n_inf_rows:
                warnings.warn(
                    f"multivariate_proxy_leakage: {n_inf_rows} row(s) hold an infinite "
                    f"predictor value ({inf_by_column}); each is read as missing and "
                    f"filled with its column's median in the leakage model for '{attr}'.",
                    UserWarning,
                    stacklevel=2,
                )
            blocks: List[pd.DataFrame] = []
            source_of: List[str] = []
            for c in preds:
                if c in te_cols:
                    continue
                if pd.api.types.is_numeric_dtype(sub[c]):
                    block = sub[[c]].apply(pd.to_numeric, errors="coerce")
                else:
                    # dtype=float, not get_dummies' default bool: scikit-learn
                    # 1.4 cannot read a bool column of a pandas 2.2 frame
                    # through the interchange protocol.
                    block = pd.get_dummies(
                        sub[c].astype("string").fillna("missing"),
                        prefix=str(c),
                        dummy_na=False,
                        dtype=float,
                    )
                blocks.append(block)
                source_of.extend([str(c)] * block.shape[1])
            # A writable copy: with copy-on-write pandas a frame of one numeric
            # block hands back a read-only view, and the median fill below
            # then raised, so a single numeric predictor was never assessed.
            X = (
                np.array(pd.concat(blocks, axis=1).astype(float).to_numpy(), dtype=float)
                if blocks
                else np.empty((len(sub), 0))
            )
            if X.shape[1]:
                med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
                med = np.where(np.isfinite(med), med, 0.0)
                bad = ~np.isfinite(X)
                X[bad] = np.take(med, np.nonzero(bad)[1])
            y = LabelEncoder().fit_transform(y_raw)
            n_classes = int(len(np.unique(y)))

            n_splits = max(2, min(cv, int(np.bincount(y).min())))
            folds = list(
                StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(
                    X, y
                )
            )

            # Target-encoded columns are built inside each fold from that
            # fold's training rows only (G-10), so they are appended to the
            # fold's matrices rather than to X.
            te_codes = {c: _feature_codes(sub[c]) for c in te_cols}
            for c in te_cols:
                source_of.extend([str(c)] * n_classes)

            def _fold_x(
                tr: np.ndarray, te: np.ndarray, labels: np.ndarray
            ) -> Tuple[np.ndarray, np.ndarray]:
                if not te_cols:
                    return X[tr], X[te]
                parts_tr, parts_te = [X[tr]], [X[te]]
                for c in te_cols:
                    a_tr, a_te = _fold_target_encoding(
                        te_codes[c], labels, n_classes, tr, te, random_state=random_state
                    )
                    parts_tr.append(a_tr)
                    parts_te.append(a_te)
                return np.hstack(parts_tr), np.hstack(parts_te)

            def _oof(labels: np.ndarray) -> np.ndarray:
                proba = np.zeros((len(labels), n_classes))
                for tr, te in folds:
                    x_tr, x_te = _fold_x(tr, te, labels)
                    proba[te] = _model().fit(x_tr, labels[tr]).predict_proba(x_te)
                return proba

            # Fit once per fold, keeping the fold models for the importance
            # measurement on their own held-out rows.
            proba = np.zeros((len(y), n_classes))
            fold_models = []
            fold_test_x = []
            for tr, te in folds:
                x_tr, x_te = _fold_x(tr, te, y)
                model = _model().fit(x_tr, y[tr])
                proba[te] = model.predict_proba(x_te)
                fold_models.append(model)
                fold_test_x.append(x_te)

            _ranks, auc_of = _rank_auc_parts(y, proba, n_classes)
            macro_auc = float(auc_of(y))
            fold_aucs = []
            for tr, te in folds:
                _r, fold_auc_of = _rank_auc_parts(y[te], proba[te], n_classes)
                try:
                    fold_aucs.append(round(float(fold_auc_of(y[te])), 4))
                except Exception:  # noqa: BLE001 (a fold missing a class)
                    continue
            # Per-class one-vs-rest AUC, raw, ONLY for classes with enough
            # support for it to be stable. Diagnostic: the most identifiable
            # class. It does not feed the headline or the leakage verdict.
            max_class_auc = macro_auc
            if n_classes > 2:
                per = []
                for k in range(n_classes):
                    pos = int((y == k).sum())
                    if pos < 50 or (len(y) - pos) < 50:
                        continue
                    yk = (y == k).astype(int)
                    _rk, auc_k = _rank_auc_parts(
                        yk, np.column_stack([1 - proba[:, k], proba[:, k]]), 2
                    )
                    per.append(float(auc_k(yk)))
                max_class_auc = max(per) if per else macro_auc
            auc = float(macro_auc)

            # Label-permutation null of the same statistic.
            rng = np.random.default_rng(random_state)
            auc_pvalue: Optional[float] = None
            null_method: Optional[str] = None
            n_perm_done = 0
            if n_permutations and n_permutations > 0:
                null = np.empty(n_permutations)
                for b in range(n_permutations):
                    if permutation_null == "oof_scores":
                        yp = y.copy()
                        for _tr, te in folds:
                            yp[te] = rng.permutation(y[te])
                        null[b] = auc_of(yp)
                    else:
                        yp = rng.permutation(y)
                        _rp, auc_p = _rank_auc_parts(yp, _oof(yp), n_classes)
                        null[b] = auc_p(yp)
                auc_pvalue = float((1 + np.sum(null >= auc - 1e-12)) / (1 + n_permutations))
                null_method = (
                    "labels shuffled within folds against the fixed out-of-fold scores "
                    "(approximate)"
                    if permutation_null == "oof_scores"
                    else "cross-validation refitted on shuffled labels (Ojala and Garriga 2010)"
                )
                n_perm_done = int(n_permutations)

            # Percentile bootstrap interval over rows, scores held fixed.
            auc_ci: Optional[Tuple[float, float]] = None
            if n_bootstrap and n_bootstrap > 0:
                boots = []
                for _b in range(n_bootstrap):
                    idx = rng.integers(0, len(y), len(y))
                    yb = y[idx]
                    if len(np.unique(yb)) < n_classes:
                        continue
                    _rb, auc_b = _rank_auc_parts(yb, proba[idx], n_classes)
                    boots.append(auc_b(yb))
                if len(boots) >= 20:
                    auc_ci = (
                        round(float(np.percentile(boots, 2.5)), 4),
                        round(float(np.percentile(boots, 97.5)), 4),
                    )

            # Contributors by grouped permutation importance on the held-out
            # folds: shuffle all columns of one source feature together and
            # record how far the fold AUC falls. Marginal mutual information
            # (the previous ranking) measured each feature alone and could rank
            # a feature the model never uses above one it relies on.
            contributors: List[Dict[str, Any]] = []
            try:
                sources = list(dict.fromkeys(source_of))
                cols_of = {
                    src: [i for i, s_ in enumerate(source_of) if s_ == src] for src in sources
                }
                drop_sum = {src: 0.0 for src in sources}
                n_drops = 0
                for (tr, te), model, x_te in zip(folds, fold_models, fold_test_x):
                    yt = y[te]
                    if len(np.unique(yt)) < n_classes:
                        continue
                    _rt, auc_t = _rank_auc_parts(yt, proba[te], n_classes)
                    base = auc_t(yt)
                    for src in sources:
                        for _rep in range(3):
                            Xp = x_te.copy()
                            perm = rng.permutation(len(te))
                            Xp[:, cols_of[src]] = Xp[perm][:, cols_of[src]]
                            _rp2, auc_p2 = _rank_auc_parts(yt, model.predict_proba(Xp), n_classes)
                            drop_sum[src] += base - auc_p2(yt)
                    n_drops += 3
                if n_drops:
                    contributors = [
                        {"feature": k, "importance": round(v / n_drops, 4)}
                        for k, v in sorted(drop_sum.items(), key=lambda kv: kv[1], reverse=True)[:8]
                        if v > 0
                    ]
            except Exception:  # noqa: BLE001
                contributors = []

            sev = _leakage_severity(auc)
            rejects = auc_pvalue is None or auc_pvalue < alpha
            leak = bool(auc >= SYSTEMIC_LEAKAGE_AUC and rejects)
            grp_note = (
                f" The most identifiable single class reaches AUC {max_class_auc:.2f}."
                if n_classes > 2 and max_class_auc > macro_auc + 0.05
                else ""
            )
            p_note = (
                f" Against shuffled labels the permutation p-value is {auc_pvalue:.3g}"
                + (f", 95% interval {auc_ci[0]:.2f} to {auc_ci[1]:.2f}." if auc_ci else ".")
                if auc_pvalue is not None
                else " No permutation test was run."
            )
            # Plain-language reconstructability score on a 0-100 scale so a
            # non-specialist can read it without knowing what AUC is.
            recon_pct = int(round((auc - 0.5) / 0.5 * 100))
            recon_pct = max(0, min(100, recon_pct))
            interp = (
                f"The other columns can rebuild {attr} on their own: a "
                f"reconstructability score of {recon_pct} out of 100 "
                f"(0 = the data hides {attr} completely, 100 = {attr} can be "
                f"recovered exactly; AUC {auc:.2f}).{grp_note}{p_note} "
                + (
                    "Because this is high, {0} is effectively still in the data "
                    "even if you delete the {0} column: removing it will NOT "
                    "de-bias the model. The features must be transformed or the "
                    "target re-derived.".format(attr)
                    if leak
                    else f"Systemic leakage of {attr} is not shown here, so handling "
                    f"individual proxy columns may be enough."
                )
            )
            results.append(
                MultivariateProxyResult(
                    protected_attribute=attr,
                    auc=auc,
                    chance_auc=0.5,
                    severity=sev,
                    systemic_leakage=leak,
                    n_features_used=len(preds),
                    n_samples=int(len(sub)),
                    n_classes=n_classes,
                    method="hist_gradient_boosting",
                    top_contributors=contributors,
                    interpretation=interp,
                    macro_auc=float(macro_auc),
                    worst_group_auc=float(max_class_auc),
                    max_class_auc=float(max_class_auc),
                    auc_pvalue=auc_pvalue,
                    auc_ci=auc_ci,
                    fold_aucs=fold_aucs,
                    null_method=null_method,
                    n_permutations=n_perm_done,
                    classes_not_assessed=dropped_classes,
                    encoded_columns=encoded_columns,
                    columns_not_used=columns_not_used,
                )
            )
        except Exception as e:  # noqa: BLE001 -- never crash the audit
            warnings.warn(
                f"multivariate_proxy_leakage: the leakage test for '{attr}' raised "
                f"{type(e).__name__}: {e}. That attribute is UNASSESSED for systemic "
                f"leakage, not clean.",
                UserWarning,
                stacklevel=2,
            )
            results.append(
                MultivariateProxyResult(
                    protected_attribute=attr,
                    auc=None,
                    chance_auc=0.5,
                    severity=LEAKAGE_NOT_ASSESSED,
                    systemic_leakage=None,
                    n_features_used=0,
                    n_samples=0,
                    n_classes=0,
                    method="error",
                    top_contributors=[],
                    interpretation=(
                        f"Leakage test could not run: {e}. This attribute is NOT "
                        f"assessed for systemic leakage."
                    ),
                    classes_not_assessed=dropped_classes,
                    columns_not_used=columns_not_used,
                )
            )
        results[-1].n_rows_non_finite_attribute = n_inf_attr

    # Rank only what was measured. Sorting an unmeasured record by a
    # substituted AUC put it in the same ordered list as real results and let a
    # reader take its position as a standing; the not-assessed ones are
    # appended after the ranking, in the order they were requested.
    measured = [r for r in results if r.auc is not None]
    unmeasured = [r for r in results if r.auc is None]
    measured.sort(key=lambda r: float(r.auc or 0.0), reverse=True)
    return measured + unmeasured
