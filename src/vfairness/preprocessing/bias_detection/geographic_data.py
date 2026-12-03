"""
Geographic grading helpers.

What this module holds, and nothing more:

    * ``HOLCGrade`` and ``HOLCAreaInfo``, the vocabulary of the 1930s Home
      Owners' Loan Corporation residential security grades (A to D), and
      ``parse_holc_grade`` / ``get_holc_risk_level`` to read and band them.
    * ``assess_geographic_feature_risk``, which grades a column of geographic
      values against a lookup THE CALLER SUPPLIES (``grade_lookup``). The
      package ships no grade data of its own.
    * ``SVI_THEMES`` and ``get_svi_data_url``, the names of the four CDC Social
      Vulnerability Index themes and the address of its download page. No SVI
      data is packaged or fetched.

Removed (see the CHANGELOG): ``fetch_holc_data``, ``HOLC_AVAILABLE_CITIES``,
``get_available_holc_cities``, ``KNOWN_REDLINED_ZIP_PATTERNS`` and
``lookup_holc_grade_by_zip``. The fetch and the city table came from the
Mapping Inequality project, whose data is licensed CC BY-NC-SA 4.0, which does
not fit a library that is used commercially under Apache-2.0; the 57-entry ZIP
table cited no source at all, and a ZIP code does not follow a 1930s HOLC
boundary in any case. Bring licensed boundary data of your own, join it to your
rows spatially, and pass the result as ``grade_lookup``.

Academic References:
    - Rothstein, R. (2017). The Color of Law: A Forgotten History of How Our
      Government Segregated America. Liveright Publishing.

    - Aaronson, D., Hartley, D., & Mazumder, B. (2021). The Effects of the 1930s
      HOLC "Redlining" Maps. American Economic Journal: Economic Policy.
      https://doi.org/10.1257/pol.20190414
"""

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class HOLCGrade(Enum):
    """
    Home Owners' Loan Corporation (HOLC) neighborhood grades from 1930s-1940s.

    These grades were used to determine mortgage lending risk and contributed
    to systematic discrimination against minority neighborhoods.

    Reference:
        Mapping Inequality: Redlining in New Deal America
        https://dsl.richmond.edu/panorama/redlining/
    """

    A = "A"  # "Best" - Green - Predominantly white, affluent areas
    B = "B"  # "Still Desirable" - Blue - Generally white, middle-class
    C = "C"  # "Definitely Declining" - Yellow - Immigrant/mixed areas
    D = "D"  # "Hazardous" - Red - Predominantly Black/minority (redlined)
    UNKNOWN = "Unknown"


@dataclass
class HOLCAreaInfo:
    """
    Information about a geographic area's HOLC redlining classification.

    Attributes:
        city: City name
        state: State abbreviation
        holc_grade: The HOLC grade assigned (A, B, C, or D)
        holc_id: Unique identifier for the HOLC area
        area_description: Historical description from HOLC surveyors
        coordinates: Geographic coordinates (if available)
        contemporary_demographics: Modern demographic info (if available)
        persistent_effects: Evidence of lasting effects from redlining
    """

    city: str
    state: str
    holc_grade: HOLCGrade
    holc_id: Optional[str] = None
    area_description: Optional[str] = None
    coordinates: Optional[Dict[str, float]] = None
    contemporary_demographics: Optional[Dict[str, Any]] = None
    persistent_effects: Optional[Dict[str, Any]] = None


@dataclass
class GeographicRiskAssessment:
    """
    Risk assessment for geographic features based on historical discrimination data.

    Attributes:
        feature_name: Name of the geographic feature analyzed
        risk_score: Overall risk score (0-1) over the rows that resolved to a
            HOLC grade; NaN when none did (could not check, not "low")
        holc_coverage: Fraction (0-1) of values with HOLC data
        grade_distribution: Distribution of HOLC grades in the data
        affected_samples: Number of samples in high-risk areas
        disparate_impact_risk: Risk of disparate impact based on geography
        recommendations: Suggested actions
        data_sources_used: Which external data sources were consulted
    """

    feature_name: str
    risk_score: float
    holc_coverage: float
    grade_distribution: Dict[str, float]
    affected_samples: int
    # 'low', 'medium', 'high', 'critical' or 'unknown'. When fewer than half of
    # the rows resolved to a HOLC grade the verdict is qualified in place, e.g.
    # "critical (on 10.0% of rows with HOLC data; 900 of 1000 unresolved)";
    # the category is always the first word.
    disparate_impact_risk: str
    recommendations: List[str]
    data_sources_used: List[str] = field(default_factory=list)


def parse_holc_grade(grade_str: str) -> HOLCGrade:
    """
    Parse a HOLC grade string into an enum value.

    Args:
        grade_str: Grade string (e.g., 'A', 'B', 'C', 'D')

    Returns:
        HOLCGrade enum value
    """
    grade_map = {
        "A": HOLCGrade.A,
        "B": HOLCGrade.B,
        "C": HOLCGrade.C,
        "D": HOLCGrade.D,
    }
    return grade_map.get(grade_str.upper(), HOLCGrade.UNKNOWN)


def get_holc_risk_level(grade: HOLCGrade) -> str:
    """
    Map HOLC grade to risk level for bias detection.

    Grade D ("Hazardous") areas were redlined and their residents
    systematically denied financial services. Using data from these
    areas in predictive models risks perpetuating historical discrimination.

    Args:
        grade: HOLC grade enum value

    Returns:
        Risk level string: 'critical', 'high', 'medium', 'low', or 'unknown'
    """
    risk_map = {
        HOLCGrade.D: "critical",  # Redlined - highest discrimination risk
        HOLCGrade.C: "high",  # "Declining" - significant discrimination
        HOLCGrade.B: "medium",  # "Desirable" - some risk
        HOLCGrade.A: "low",  # "Best" - low discrimination risk
        HOLCGrade.UNKNOWN: "unknown",
    }
    return risk_map.get(grade, "unknown")


def assess_geographic_feature_risk(
    values: List[str],
    feature_type: str = "zip_code",
    *,
    grade_lookup: Optional[Mapping[str, Any]] = None,
    source: str = "caller-supplied HOLC grade lookup",
) -> GeographicRiskAssessment:
    """
    Grade a geographic feature against a HOLC grade lookup the caller supplies.

    The package ships no grade data (see the module docstring for why), so
    ``grade_lookup`` is required for a measurement: a mapping from the values in
    ``values`` (as strings, e.g. a census tract ID your own spatial join graded)
    to a ``HOLCGrade`` or a grade letter. Without it every value is unresolved
    and the result is the could-not-check record, never a "low" verdict.

    Args:
        values: List of geographic values (ZIP codes, tract IDs, etc.)
        feature_type: Name of the geographic feature, carried into the result
        grade_lookup: value -> HOLCGrade or "A".."D", from licensed data of
            your own
        source: How ``grade_lookup`` was built, recorded in
            ``data_sources_used``

    Returns:
        GeographicRiskAssessment with risk analysis

    Example:
        >>> lookup = {"26163520100": "D", "26163520200": "C"}  # your own join
        >>> assessment = assess_geographic_feature_risk(
        ...     tract_ids, "census_tract", grade_lookup=lookup
        ... )
    """
    # audit-6 lane 2 (2026-09-09): the two could-not-check returns below used to
    # carry risk_score=0.0, the "no risk" value, for a risk nobody measured.
    # They are NaN now, with the verdict 'unknown' they already had.
    if grade_lookup is None:
        warnings.warn(
            "assess_geographic_feature_risk: no grade_lookup was given and the package "
            "ships no HOLC grade data (the uncited ZIP table and the Mapping Inequality "
            "fetch were removed for licence reasons), so NOTHING WAS GRADED. "
            "risk_score is NaN and the verdict 'unknown': a could-not-check, not a "
            "finding of low risk."
        )
        return GeographicRiskAssessment(
            feature_name=feature_type,
            risk_score=float("nan"),
            holc_coverage=0.0,
            grade_distribution={},
            affected_samples=0,
            disparate_impact_risk="unknown",
            recommendations=[
                "Pass grade_lookup built from licensed HOLC boundary data joined to "
                "your own geography; nothing was graded."
            ],
            data_sources_used=[],
        )

    grade_counts = {"A": 0, "B": 0, "C": 0, "D": 0, "Unknown": 0}

    for val in values:
        raw = grade_lookup.get(str(val).strip())
        if isinstance(raw, HOLCGrade):
            grade = raw
        elif isinstance(raw, str) and raw.strip():
            grade = parse_holc_grade(raw)
        else:
            grade = HOLCGrade.UNKNOWN
        if grade is not HOLCGrade.UNKNOWN:
            grade_counts[grade.value] += 1
        else:
            grade_counts["Unknown"] += 1

    total = len(values)
    if total == 0:
        warnings.warn(
            "assess_geographic_feature_risk: no geographic values were given; "
            "risk_score is NaN and the verdict 'unknown'."
        )
        return GeographicRiskAssessment(
            feature_name=feature_type,
            risk_score=float("nan"),
            holc_coverage=0.0,
            grade_distribution={},
            affected_samples=0,
            disparate_impact_risk="unknown",
            recommendations=["No geographic values to analyze"],
            data_sources_used=[],
        )

    known_count = sum(grade_counts[g] for g in ["A", "B", "C", "D"])
    holc_coverage = known_count / total
    unresolved = total - known_count

    grade_distribution = {g: count / total for g, count in grade_counts.items() if count > 0}

    # D = 1.0, C = 0.7, B = 0.3, A = 0.0
    grade_weights = {"D": 1.0, "C": 0.7, "B": 0.3, "A": 0.0}
    # audit-6 lane 2 (2026-09-09): the score used to divide by `total`, which
    # INCLUDES the "Unknown" rows, so every ZIP the HOLC table could not resolve
    # entered the average with the grade-A weight of 0. Measured: 100 known
    # grade-D rows -> 1.000 'critical'; the same 100 rows plus 900 unresolved ->
    # 0.100 'medium'; 50 unresolved rows alone -> 0.000 'low'. An unresolved ZIP
    # is could-not-check, not grade A: the score is the mean over the RESOLVED
    # rows only, NaN when there are none, and a verdict that rests on a minority
    # of rows says so in place instead of being downgraded.
    if known_count == 0:
        risk_score = float("nan")
        base_risk = "unknown"
        warnings.warn(
            f"assess_geographic_feature_risk: none of the {total} value(s) resolved to a "
            "HOLC grade in grade_lookup; risk_score is NaN and the verdict is "
            "'unknown', not 'low'."
        )
    else:
        risk_score = sum(grade_counts[g] * w for g, w in grade_weights.items()) / known_count
        if risk_score >= 0.5:
            base_risk = "critical"
        elif risk_score >= 0.3:
            base_risk = "high"
        elif risk_score >= 0.1:
            base_risk = "medium"
        else:
            base_risk = "low"

    # Count affected samples (C or D grades)
    affected_samples = grade_counts["C"] + grade_counts["D"]

    if base_risk != "unknown" and holc_coverage < 0.5:
        disparate_impact_risk = (
            f"{base_risk} (on {holc_coverage:.1%} of rows with HOLC data; "
            f"{unresolved} of {total} unresolved)"
        )
    else:
        disparate_impact_risk = base_risk

    recommendations = []
    if grade_counts["D"] > 0:
        pct_d = grade_counts["D"] / total * 100
        pct_d_resolved = grade_counts["D"] / known_count * 100
        recommendations.append(
            f"{pct_d:.1f}% of samples ({pct_d_resolved:.1f}% of those with HOLC data) are "
            "from historically redlined (Grade D) areas. Using this feature may "
            "perpetuate historical discrimination."
        )

    if base_risk in ["critical", "high"]:
        recommendations.extend(
            [
                "Consider removing or aggregating this geographic feature",
                "Test model predictions for geographic disparities",
                "Apply fairness constraints if feature must be used",
            ]
        )
    elif base_risk == "medium":
        recommendations.extend(
            [
                "Monitor for geographic disparities in model outcomes",
                "Consider broader geographic aggregation",
            ]
        )

    if holc_coverage < 0.5:
        recommendations.append(
            f"Only {holc_coverage:.1%} of values have HOLC data; the verdict rests on "
            f"{known_count} resolved row(s) out of {total}. Consider supplementing with "
            "other geographic risk indicators."
        )

    return GeographicRiskAssessment(
        feature_name=feature_type,
        risk_score=risk_score,
        holc_coverage=holc_coverage,
        grade_distribution=grade_distribution,
        affected_samples=affected_samples,
        disparate_impact_risk=disparate_impact_risk,
        recommendations=recommendations,
        data_sources_used=[source],
    )


# CDC Social Vulnerability Index (SVI)

SVI_THEMES = {
    "socioeconomic": "Socioeconomic Status (below poverty, unemployed, low income, no high school diploma)",
    "household_composition": "Household Composition & Disability (aged 65+, under 17, disability, single parent)",
    "minority_language": "Minority Status & Language (minority, limited English)",
    "housing_transportation": "Housing Type & Transportation (multi-unit, mobile homes, crowding, no vehicle, group quarters)",
}


def get_svi_data_url(year: int = 2022) -> str:
    """
    Get the URL for downloading CDC Social Vulnerability Index data.

    Args:
        year: Year of SVI data (2010-2022 available)

    Returns:
        URL for SVI data download

    Note:
        Data is provided at census tract level and includes
        vulnerability scores across multiple themes.
    """
    return f"https://www.atsdr.cdc.gov/placeandhealth/svi/data_{year}_download.html"


# Data quality and limitations

DATA_QUALITY_NOTES = """
Data Quality and Limitations
============================

1. No grade data is packaged
   - The library holds the HOLC grade vocabulary only. Grades come from a lookup
     you build from licensed boundary data and pass as grade_lookup.
   - Mapping Inequality publishes its HOLC data under CC BY-NC-SA 4.0; check
     that your use fits that licence before building a lookup from it.

2. Spatial precision
   - HOLC areas were hand-drawn in 1935-1940 and do not follow modern ZIP codes
     or census tracts; grade a row by a spatial join, not by its ZIP code.

3. Temporal considerations
   - Neighbourhood composition has changed since the maps were drawn; a grade
     is a historical fact about an area, not a measurement of anyone in it.

4. Missing data
   - Not every city was mapped and rural areas were generally not surveyed. An
     ungraded value is a could-not-check, never grade A.

References:
   - Aaronson et al. (2021). Effects of 1930s HOLC "Redlining" Maps. AEJ: EP.
   - Rothstein (2017). The Color of Law.
"""


def print_data_quality_notes():
    """Print data quality and limitations notes."""
    print(DATA_QUALITY_NOTES)
