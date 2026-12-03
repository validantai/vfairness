"""G-12, G-44 (screen fix and removal), G-45 (claim fixes) and the historical
part of G-05: historical findings graded on a measured association, the
geographic screen pooled, shrunk and compared with a stated reference, and the
precedent lookup reported as a lookup.

Each test fails on the code before this change and passes after it. Research
page: https://docs.validant.ai/digital-trust/bias-detection-state-of-the-art.html#improvement-options
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.preprocessing.bias_detection import geographic_data as gd
from vfairness.preprocessing.bias_detection import historical as H
from vfairness.preprocessing.bias_detection.detector import BiasDetector


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _frame(n: int = 800, seed: int = 0) -> pd.DataFrame:
    """A ZIP column tied to race, and a surname column unrelated to it."""
    rng = np.random.default_rng(seed)
    race = rng.choice(["W", "B"], n)
    zip_code = np.where(
        rng.random(n) < 0.8,
        np.where(race == "W", "10001", "10002"),
        rng.choice(["10001", "10002", "10003"], n),
    )
    return pd.DataFrame(
        {"race": race, "zip_code": zip_code, "surname": rng.choice(list("abcdefg"), n)}
    )


def _by_feature(results):
    return {r.feature: r for r in results}


# --- G-12: a name is a prior, a finding needs a measured association -----------


def test_a_name_only_match_is_a_low_name_prior():
    """Before: 'surname' matched the name pattern and was reported at its
    catalogue level although it is unrelated to race."""
    found = _by_feature(
        _quiet(H.detect_historical_patterns, _frame(), protected_attributes=["race"])
    )
    surname = found["surname"]
    assert surname.evidence_kind == H.NAME_PRIOR
    assert surname.risk_level is H.HistoricalRiskLevel.LOW
    assert surname.prior_risk_level in (H.HistoricalRiskLevel.HIGH, H.HistoricalRiskLevel.CRITICAL)
    assert "association not shown" in surname.description


def test_a_measured_association_keeps_the_catalogue_level():
    found = _by_feature(
        _quiet(H.detect_historical_patterns, _frame(), protected_attributes=["race"])
    )
    zipc = found["zip_code"]
    assert zipc.evidence_kind == H.MEASURED_ASSOCIATION
    assert zipc.risk_level is zipc.prior_risk_level
    detail = zipc.evidence["protected_associations"]["race"]
    assert detail["estimator"] == "cramers_v_bergsma"
    assert detail["value"] > 0.5
    assert detail["qvalue"] is not None and detail["qvalue"] < 0.05
    assert detail["family_size"] == 2
    assert zipc.to_dict()["prior_risk_level"] == zipc.prior_risk_level.value


def test_integer_coded_geography_is_measured_as_categories():
    """Before: Pearson on the codes, which depends on the order the codes were
    assigned in. Here the order is scrambled, so Pearson is near zero while the
    ZIP determines race."""
    rng = np.random.default_rng(1)
    n = 600
    race_code = rng.choice([1, 2, 3, 4], n)
    zip_code = pd.Series(race_code).map({1: 20, 2: 40, 3: 10, 4: 30}).to_numpy()
    df = pd.DataFrame({"race": race_code, "zip": zip_code})
    assert abs(np.corrcoef(df["race"], df["zip"])[0, 1]) < 0.1, "precondition"
    found = _by_feature(
        _quiet(
            H.detect_historical_patterns,
            df,
            protected_attributes=["race"],
            nominal_columns=["race"],
        )
    )
    assert found["zip"].evidence_kind == H.MEASURED_ASSOCIATION
    assert found["zip"].evidence["protected_correlations"]["race"] > 0.9


def test_the_evidence_carries_a_count_never_the_values():
    """Before: five raw values (names, religions, offences) were copied into
    every payload as ``sample_values``."""
    found = _quiet(H.detect_historical_patterns, _frame(), protected_attributes=["race"])
    for r in found:
        assert "sample_values" not in r.evidence
        assert isinstance(r.evidence["n_unique_values"], int)


def test_without_a_protected_attribute_every_match_is_a_name_prior():
    found = _quiet(H.detect_historical_patterns, _frame())
    assert found, "precondition: the names match"
    assert all(r.evidence_kind == H.NAME_PRIOR for r in found)
    assert all(r.risk_level is H.HistoricalRiskLevel.LOW for r in found)


def test_a_name_prior_does_not_set_the_critical_floor():
    """Before: a CRITICAL historical finding lifted the overall risk to at
    least 0.5 whatever it rested on."""
    df = _frame()
    detector = BiasDetector(df, protected_attributes=["race"])
    prior = H.HistoricalPatternResult(
        feature="zip_code",
        risk_level=H.HistoricalRiskLevel.CRITICAL,
        pattern_type="Geographic Redlining",
        description="",
        historical_context="",
        affected_groups=[],
        confidence=0.9,
        recommendations=[],
        evidence={},
        prior_risk_level=H.HistoricalRiskLevel.CRITICAL,
        evidence_kind=H.NAME_PRIOR,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        as_prior = detector._calculate_overall_risk([prior], [], [], [])
        measured = detector._calculate_overall_risk(
            [
                H.HistoricalPatternResult(
                    **{**prior.__dict__, "evidence_kind": "measured_association"}
                )
            ],
            [],
            [],
            [],
        )
    assert as_prior < 0.5
    assert measured >= 0.5


def test_full_audit_forwards_custom_patterns():
    df = _frame()
    df["employer_code"] = np.random.default_rng(2).choice(list("xyz"), len(df))
    custom = {
        "invented": {
            "keywords": ["employer_code"],
            "pattern_type": "Invented",
            "risk_level": H.HistoricalRiskLevel.HIGH,
        }
    }
    report = _quiet(
        BiasDetector(df, protected_attributes=["race"]).full_audit, custom_patterns=custom
    )
    assert "employer_code" in {h.feature for h in report.historical_findings}


# --- G-44 and G-05: the geographic screen ------------------------------------


def _geo_frame(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(8):
        for _ in range(60):
            rows.append({"zip": f"Z{unit}", "approved": int(rng.random() < 0.5)})
    # One tiny unit, all denied: five rows are not a place's rate.
    for _ in range(5):
        rows.append({"zip": "TINY", "approved": 0})
    return pd.DataFrame(rows)


def test_a_tiny_unit_is_pooled_and_cannot_carry_the_finding():
    """Before: the five-row unit at 0% made the max-minus-min range about 0.5
    and produced 'Large outcome disparity ... Potential redlining pattern'."""
    res = _quiet(H.check_geographic_redlining_risk, _geo_frame(), "zip", "approved")
    oa = res["outcome_analysis"]
    assert oa["pooled_units"] == ["TINY"]
    assert oa["n_units_pooled"] == 1
    assert oa["max_abs_gap_vs_reference"] < 0.15
    assert not any("redlining pattern" in f for f in res["findings"])
    assert any(e["component"] == "outcome_disparity" for e in res["components_partially_assessed"])


def test_a_real_area_gap_is_found_against_a_stated_reference():
    df = _geo_frame()
    df.loc[df["zip"] == "Z0", "approved"] = 0
    res = _quiet(H.check_geographic_redlining_risk, df, "zip", "approved")
    oa = res["outcome_analysis"]
    assert oa["reference"] == "overall mean of the rows compared"
    assert oa["unit_with_max_gap"] == "Z0"
    assert oa["max_abs_gap_vs_reference"] > 0.3
    assert oa["between_unit_sd_debiased"] > 0.1
    assert any("'Z0'" in f for f in res["findings"])

    named = _quiet(H.check_geographic_redlining_risk, df, "zip", "approved", reference_unit="Z1")
    assert named["outcome_analysis"]["reference"] == "unit 'Z1'"
    assert "Z1" not in named["outcome_analysis"]["largest_gaps"]


def test_components_not_requested_are_listed_not_complete():
    """Before: with no outcome and no demographic column the coverage read
    'complete' on granularity alone."""
    res = _quiet(H.check_geographic_redlining_risk, _geo_frame(), "zip")
    reasons = {e["component"]: e["reason"] for e in res["components_not_assessed"]}
    assert reasons["outcome_disparity"].startswith("not requested")
    assert reasons["demographic_association"].startswith("not requested")
    assert res["assessment_coverage"] == "partial"


def test_the_demographic_side_is_an_association_not_pearson_on_codes():
    """Before: Pearson between category codes; a scrambled code order hid a
    geography that determines the group."""
    rng = np.random.default_rng(4)
    n = 600
    group = rng.choice(["a", "b", "c", "d"], n)
    zip_code = pd.Series(group).map({"a": "Z3", "b": "Z1", "c": "Z4", "d": "Z2"}).to_numpy()
    df = pd.DataFrame({"zip": zip_code, "group": group})
    res = _quiet(H.check_geographic_redlining_risk, df, "zip", None, "group")
    assert res["demographic_association"]["group"] > 0.9
    assert res["demographic_association_detail"]["estimator"] == "cramers_v_bergsma"
    assert res["demographic_association_detail"]["pvalue"] <= 1 / 200 + 1e-12
    assert any("associated with 'group'" in f for f in res["findings"])


# --- G-44: the removal --------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "fetch_holc_data",
        "HOLC_AVAILABLE_CITIES",
        "get_available_holc_cities",
        "KNOWN_REDLINED_ZIP_PATTERNS",
        "lookup_holc_grade_by_zip",
    ],
)
def test_the_unlicensed_and_uncited_geographic_data_is_gone(name):
    import vfairness.preprocessing.bias_detection as bd

    assert not hasattr(gd, name)
    assert not hasattr(bd, name)


def test_grading_needs_a_lookup_of_the_callers_own():
    with pytest.warns(UserWarning, match="no grade_lookup was given"):
        none = gd.assess_geographic_feature_risk(["48201"] * 10)
    assert np.isnan(none.risk_score) and none.disparate_impact_risk == "unknown"
    graded = _quiet(
        gd.assess_geographic_feature_risk,
        ["t1"] * 10,
        "census_tract",
        grade_lookup={"t1": "D"},
        source="my join",
    )
    assert graded.risk_score == pytest.approx(1.0)
    assert graded.data_sources_used == ["my join"]


# --- G-45: a lookup, in three states ------------------------------------------


def test_a_found_entry_says_it_was_looked_up_not_measured():
    out = H.attribute_historical_pattern("race", "lending")
    assert out["measurement_status"] == "looked_up"
    assert out["lookup_status"] == H.LOOKUP_IN_TABLE


def test_the_two_misses_are_told_apart_on_request():
    assert H.attribute_historical_pattern("religion", "education") is None
    not_in_table = H.attribute_historical_pattern("religion", "education", with_status=True)
    assert not_in_table["lookup_status"] == H.LOOKUP_NOT_IN_TABLE
    assert not_in_table["attribute_class"] == "religion"
    assert not_in_table["citations"] == []
    unclassified = H.attribute_historical_pattern("shoe_size", "hiring", with_status=True)
    assert unclassified["lookup_status"] == H.LOOKUP_ATTRIBUTE_NOT_CLASSIFIED
    assert unclassified["pattern_id"] is None


def test_names_resolve_through_the_shared_synonym_table():
    """Before: 'geschlecht' meant gender in the proxy screen and nothing here."""
    assert H._classify_attribute("geschlecht") == "gender"
    assert H.attribute_historical_pattern("geschlecht", "hiring")["pattern_id"] == "hiring_gender"
    assert H._classify_attribute("salary") is None  # income has no patterns here


def test_the_uncited_education_claims_are_gone():
    """Gender Shades (face analysis) was the only citation for admissions
    claims about legacy preference and standardised tests."""
    assert H.attribute_historical_pattern("race", "education") is None
    assert H.attribute_historical_pattern("gender", "education") is None
    summary = H._DOMAIN_HISTORICAL_PRECEDENT["education"]["summary"]
    assert "legacy" not in summary and "standardised-test" not in summary
