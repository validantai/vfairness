"""map_domain_to_use_case reads "recruitment" exactly when is_employment_domain does.

Measured at the G2 integration (2026-12-01): the legal map's own recruitment
keywords and adverse_impact.is_employment_domain disagreed on 52 of the 217
development domains and 20 of the 62 held-out domains of
tests/fixtures/employment_domain_labelled_set.json, so one run could apply the
employment rule pack without the four-fifths rule or the reverse; and
"Automated CV / applicant screening" came back unclassified, the one miss on
tests/fixtures/legal_place_and_domain_labelled_set.json (80 of 81).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from vfairness.legal.admissibility import map_domain_to_use_case
from vfairness.preprocessing.bias_detection.adverse_impact import is_employment_domain

FIXTURES = Path(__file__).parent / "fixtures"
_EMP = json.loads((FIXTURES / "employment_domain_labelled_set.json").read_text(encoding="utf-8"))
_LEGAL = json.loads(
    (FIXTURES / "legal_place_and_domain_labelled_set.json").read_text(encoding="utf-8")
)
_EMP_DOMAINS = [row[0] for part in ("development", "held_out") for row in _EMP[part]]


def _map(domain):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return map_domain_to_use_case(domain)


@pytest.mark.parametrize("domain", _EMP_DOMAINS)
def test_the_map_and_the_employment_rule_agree(domain):
    assert (_map(domain) == "recruitment") is bool(is_employment_domain(domain))


@pytest.mark.parametrize("domain,expected", [tuple(r) for r in _LEGAL["domains"]])
def test_every_labelled_domain_maps_to_its_field(domain, expected):
    assert _map(domain) == expected


@pytest.mark.parametrize(
    "domain,expected",
    [
        ("Automated CV / applicant screening", "recruitment"),
        ("staff selection", "recruitment"),
        ("lay-offs", "recruitment"),
        ("nurse staffing for hospitals", "recruitment"),
        ("patient recruitment", "healthcare"),
        ("verification of employment for mortgage applicants", "lending"),
        ("car hiring", "unclassified"),
        ("customer recruitment", "unclassified"),
    ],
)
def test_the_cases_that_used_to_disagree(domain, expected):
    assert _map(domain) == expected


@pytest.mark.parametrize(
    "domain,expected",
    [("Consumer Credit Scoring", "lending"), ("tenant screening", "housing"), (None, "generic")],
)
def test_control_other_fields_are_still_placed(domain, expected):
    assert _map(domain) == expected


@pytest.mark.parametrize(
    "domain,employment",
    [
        ("talent", True),
        ("talent_management", True),
        ("talent sourcing", True),
        ("candidate_screening", True),
        ("talent show voting", False),
        ("talent agency for musicians", False),
    ],
)
def test_the_maps_old_recruitment_keywords_are_employment(domain, employment):
    """The legal map's recruitment keywords the employment rule did not read
    (Pulse sends ids such as "talent_management"), and the whole-domain line for
    "talent" the map drew in G2-14."""
    assert bool(is_employment_domain(domain)) is employment
    assert (_map(domain) == "recruitment") is employment
