"""
Bias Detection Module for vfairness.

This module provides comprehensive bias detection capabilities for raw data analysis,
implementing four core building blocks:

A. Historical Pattern Detection
   - Match column names against known patterns of historical discrimination
     (a prior) and grade them on a measured association with a declared
     protected attribute
   - Screen a geographic column for outcome disparities across areas
   - Read outcome rates by area deprivation decile against a packaged open
     index (area_deprivation_screen): area disadvantage, not historical
     discrimination

B. Representation Bias Detection
   - Detect underrepresentation/overrepresentation of demographic groups
   - Compare against population benchmarks (census data, etc.)
   - Quantify representation ratios and statistical significance

C. Statistical Disparity Analysis
   - Rigorous hypothesis testing for group differences
   - T-tests, chi-squared tests, proportion tests
   - Effect size estimation and confidence intervals
   - Intersectional subgroup analysis

D. Proxy Variable Identification
   - Screen features for association with protected attributes
   - One type-aware association per pair (bias-corrected Cramér's V,
     correlation ratio or absolute Pearson r) with a permutation p-value
   - Risk bands on the measured association; a name match marks a pair for
     review only

F. Subgroup search beyond attribute pairs (scan_subgroups)
   - Conjunctions of up to three conditions over features and protected
     attributes (numeric columns in quantile bands), compared with the rest
   - Found on one part of the rows and confirmed on the other with
     Benjamini-Yekutieli, or by a maximum-score permutation test

G. Group-wise label noise (groupwise_label_noise)
   - The confident joint of recorded and likely true labels per group, from
     out-of-fold probabilities of a model that never sees the group
   - Noise rates in both directions with bootstrap intervals, compared with a
     reference group; a screen, not proof

H. Rank intervals for a ranking of findings (rank_intervals)
   - Each finding's shortfall recomputed on resampled rows; confidence sets
     for ranks (Mogstad et al. 2024) and bootstrap rank percentiles
   - Tie groups where rank intervals overlap, presented as equal

H. Selective labels (selection_diagnostics)
   - The labelled rows against every decided row: labelled share per group,
     feature balance, a collider warning, worst-case bounds on each group's
     rate and a weighted estimate that rests on no unmeasured confounding

E. Model error by group (when a label and a prediction column are declared)
   - True- and false-positive rates per group against the recorded labels,
     the equalized-odds and false-positive-rate gaps with intervals, the
     worst-group accuracy, AUROC parity and calibration where events suffice

H. Label choice against a second measure (label_choice_test)
   - Within score bands, a second measure of the construct compared across
     groups at equal score (Obermeyer et al. 2019), pooled with a bootstrap
     interval; could not check without a second measure

The module supports:
- Automated detection without manual bias specification
- Intersectional analysis across multiple protected attributes
- Configurable thresholds for different risk contexts
- Comprehensive reporting with statistical confidence measures

Example:
    >>> from vfairness.preprocessing.bias_detection import BiasDetector
    >>>
    >>> detector = BiasDetector(df, protected_attributes=['gender', 'race'])
    >>> report = detector.full_audit()
    >>>
    >>> # Or use individual components
    >>> from vfairness.preprocessing.bias_detection import (
    ...     detect_historical_patterns,
    ...     detect_representation_bias,
    ...     analyze_statistical_disparities,
    ...     identify_proxy_variables
    ... )

References:
    - Barocas, S., Hardt, M., & Narayanan, A. (2023). Fairness and ML. MIT Press.
    - Buolamwini, J., & Gebru, T. (2018). Gender Shades. FAT* Conference.
    - Mehrabi, N., et al. (2021). Survey on Bias and Fairness in ML. ACM Computing Surveys.
"""

from .absent_attributes import (
    ROUTE_LABEL as ABSENT_ATTRIBUTE_ROUTE_LABEL,
)
from .absent_attributes import (
    attribute_free_scan,
    bias_aware_clustering,
    necessity_record_status,
    ppi_corrected_disparity,
    proxy_weighted_disparity,
)
from .adverse_impact import (
    RULE_PACKS,
    adverse_impact_screen,
    adverse_impact_tone,
    resolve_rule_pack,
)
from .audit_plan import AuditPlan
from .deprivation import AREA_DEPRIVATION_LABEL, area_deprivation_screen
from .detector import (
    BiasAuditReport,
    BiasDetector,
)
from .geographic_data import (
    SVI_THEMES,
    GeographicRiskAssessment,
    HOLCAreaInfo,
    HOLCGrade,
    assess_geographic_feature_risk,
    get_svi_data_url,
    print_data_quality_notes,
)
from .historical import (
    HISTORICAL_RISK_PATTERNS,
    HistoricalPatternResult,
    attribute_historical_pattern,
    detect_historical_patterns,
    domain_historical_context,
)
from .label_choice import LABEL_CHOICE_ADJUSTMENTS, label_choice_test
from .label_noise import NOISE_DIRECTIONS, groupwise_label_noise
from .linear_proxy import linear_proxy_use
from .model_error import model_error_by_group
from .proxy import (
    MultivariateProxyResult,
    ProxyVariableResult,
    compute_proxy_correlations,
    identify_proxy_variables,
    multivariate_proxy_leakage,
)
from .proxy_use import PROXY_USE_STATES, assess_proxy_use
from .rank_intervals import rank_intervals
from .remedy import (
    DIAGNOSIS_CLASSES,
    REMEDY_FAMILIES,
    diagnosis_class,
    finding_records,
    group_finding_records,
    group_findings,
)
from .representation import (
    RepresentationBiasResult,
    compare_to_benchmark,
    detect_representation_bias,
)
from .selection import SELECTION_IPW_ASSUMPTION, selection_diagnostics
from .statistical import (
    StatisticalDisparityResult,
    analyze_statistical_disparities,
    compute_effect_sizes,
    detect_specification_bias,
    detect_temporal_drift,
    run_disparity_tests,
)
from .subgroups import CONFIRMATION_MODES, SUBGROUP_RATES, SubgroupFinding, scan_subgroups

__all__ = [
    "AuditPlan",
    "BiasDetector",
    "BiasAuditReport",
    "detect_historical_patterns",
    "HistoricalPatternResult",
    "HISTORICAL_RISK_PATTERNS",
    "domain_historical_context",
    "attribute_historical_pattern",
    "detect_representation_bias",
    "RepresentationBiasResult",
    "compare_to_benchmark",
    "analyze_statistical_disparities",
    "StatisticalDisparityResult",
    "detect_temporal_drift",
    "detect_specification_bias",
    "label_choice_test",
    "LABEL_CHOICE_ADJUSTMENTS",
    "run_disparity_tests",
    "compute_effect_sizes",
    "model_error_by_group",
    "adverse_impact_screen",
    "adverse_impact_tone",
    "resolve_rule_pack",
    "RULE_PACKS",
    "area_deprivation_screen",
    "AREA_DEPRIVATION_LABEL",
    "identify_proxy_variables",
    "ProxyVariableResult",
    "compute_proxy_correlations",
    "multivariate_proxy_leakage",
    "MultivariateProxyResult",
    "assess_proxy_use",
    "PROXY_USE_STATES",
    "linear_proxy_use",
    "attribute_free_scan",
    "bias_aware_clustering",
    "proxy_weighted_disparity",
    "ppi_corrected_disparity",
    "necessity_record_status",
    "ABSENT_ATTRIBUTE_ROUTE_LABEL",
    "scan_subgroups",
    "selection_diagnostics",
    "SELECTION_IPW_ASSUMPTION",
    "groupwise_label_noise",
    "NOISE_DIRECTIONS",
    "rank_intervals",
    "SubgroupFinding",
    "SUBGROUP_RATES",
    "CONFIRMATION_MODES",
    "group_findings",
    "group_finding_records",
    "finding_records",
    "diagnosis_class",
    "DIAGNOSIS_CLASSES",
    "REMEDY_FAMILIES",
    "HOLCGrade",
    "HOLCAreaInfo",
    "GeographicRiskAssessment",
    "assess_geographic_feature_risk",
    "SVI_THEMES",
    "get_svi_data_url",
    "print_data_quality_notes",
]
