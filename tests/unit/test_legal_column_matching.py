"""Column-name matching and rule-pack coverage of the legal classifier.

Measured 2026-11-01 on the substring matcher: ``primary_language`` was
classified as Age (because "age" sits inside "language"), ``id`` as Gender
identity, ``national_origin`` matched nothing, and the Swiss and EU recruitment
packs left a gender column undetermined although both packs already cite the
law that covers it.
"""

import pytest

from vfairness.legal import classify_columns
from vfairness.legal.admissibility import _match_column_to_attribute


def _finding(result, column):
    return next(f for f in result["findings"] if f["column"] == column)


@pytest.mark.parametrize(
    "column, attribute",
    [
        ("primary_language", "language"),
        ("language_score", "language"),
        ("native_language", "language"),
        ("national_origin", "nationality"),
        ("country_of_origin", "nationality"),
        ("country_of_birth", "nationality"),
        ("place_of_birth", "nationality"),
        ("native_country", "nationality"),
        ("citizenship", "nationality"),
        ("nationality", "nationality"),
    ],
)
def test_whole_word_match(column, attribute):
    assert _match_column_to_attribute(column) == attribute


@pytest.mark.parametrize(
    "column",
    [
        "wage",
        "manager",
        "average_score",
        "page_views",
        "percentage",
        "heritage",
        "stage",
        "id",
        "reunion_count",
        "username",
    ],
)
def test_a_word_containing_an_alias_is_not_that_attribute(column):
    assert _match_column_to_attribute(column) is None


@pytest.mark.parametrize(
    "column, attribute",
    [
        # Matches that were right before and must stay right.
        ("age", "age"),
        ("applicant_age", "age"),
        ("AGE", "age"),
        ("customerAge", "age"),
        ("age_group", "age"),
        ("gender", "gender"),
        ("applicant_sex", "gender"),
        ("gender_Female", "gender"),
        ("Geschlecht", "gender"),
        ("gender_identity", "gender_identity"),
        ("sexual_orientation", "sexual_orientation"),
        ("race", "ethnicity"),
        ("race_white", "ethnicity"),
        ("ethnicity_code", "ethnicity"),
        ("dob", "dob"),
        ("applicant_dob", "dob"),
        ("applicantDOB", "dob"),
        ("date_of_birth", "dob"),
        ("birthdate", "dob"),
        ("zip", "postcode"),
        ("zip5", "postcode"),
        ("postal_code", "postcode"),
        ("first_name", "name"),
        ("marital_status", "marital_status"),
        ("is_married", "marital_status"),
        ("disabled_flag", "disability"),
        ("health_score", "health"),
        ("credit_score", "credit_score"),
        ("criminal_record", "criminal_record"),
        ("beliefs", "religion"),
        ("plz", "postcode"),
    ],
)
def test_existing_correct_matches_hold(column, attribute):
    assert _match_column_to_attribute(column) == attribute


def test_language_column_is_not_classified_under_an_age_rule():
    result = classify_columns(["primary_language", "age"], "recruitment", "Switzerland")
    assert _finding(result, "primary_language")["attributeId"] == "language"
    assert _finding(result, "age")["attributeId"] == "age"


def test_national_origin_gets_the_national_origin_rule():
    result = classify_columns(["national_origin"], "recruitment", "United States")
    finding = _finding(result, "national_origin")
    assert finding["attributeId"] == "nationality"
    assert finding["status"] == "restricted"
    assert "national-origin" in finding["legalBasis"]
    assert result["unmappedColumns"] == []


def test_swiss_recruitment_gender_is_determined_by_the_gender_equality_act():
    result = classify_columns(["gender"], "recruitment", "Switzerland")
    finding = _finding(result, "gender")
    assert finding["status"] == "restricted"
    assert "GlG" in finding["legalBasis"]
    assert result["summary"]["unknown"] == 0


def test_swiss_recruitment_age_stays_undetermined():
    # No source in the Swiss pack covers age in private hiring; it is left
    # undetermined rather than given a verdict nobody checked.
    result = classify_columns(["age"], "recruitment", "Switzerland")
    assert _finding(result, "age")["status"] == "unknown"
    assert result["summary"]["unknown"] == 1


@pytest.mark.parametrize("jurisdiction", ["European Union", "Germany"])
def test_eu_recruitment_gender_is_determined_by_directive_2006_54(jurisdiction):
    # Germany inherits the EU recruitment pack.
    result = classify_columns(["gender"], "recruitment", jurisdiction)
    finding = _finding(result, "gender")
    assert finding["status"] == "restricted"
    assert "2006/54/EC" in finding["legalBasis"]
