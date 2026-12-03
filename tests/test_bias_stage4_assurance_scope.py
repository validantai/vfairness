"""G-59: the assurance scope carried by every assurance verdict.

The scope names the criteria a reading was measured against (from the shipped
adverse-impact rule packs), the level of assurance (never more than limited
for an automated scan), the inherent limitations, the data provenance, the
access and the assessor's independence declaration (never verified).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.operations.reporting import build_assurance_scope, build_assurance_verdict
from vfairness.operations.reporting.compliance import PROVENANCE_TYPES


def _codes(scope):
    return [lim["code"] for lim in scope["inherentLimitations"]]


def test_scope_with_nothing_declared_says_what_is_missing_and_claims_limited_only():
    scope = build_assurance_scope()
    assert scope["schema"] == "vfairness.assurance-scope/1"
    assert scope["level"] == "limited"
    assert "ISAE 3000" in scope["levelBasis"] and "24, 66, 69" in scope["levelBasis"]
    assert [c["pack"] for c in scope["criteria"]] == ["unspecified"]
    assert scope["criteria"][0]["basis"] == "no jurisdiction was declared"
    codes = _codes(scope)
    for code in (
        "criteria_unspecified",
        "provenance_not_declared",
        "no_ground_truth",
        "access_not_declared",
        "independence_not_declared",
        "automated_screen",
    ):
        assert code in codes, codes
    assert scope["dataProvenance"]["type"] == "not_declared"
    assert scope["dataProvenance"]["declared"] is False
    assert scope["assessor"] is None
    assert scope["independence"]["state"] == "not_declared"
    assert scope["independence"]["verified"] is False
    assert scope["access"] == {"declared": False}


@pytest.mark.parametrize(
    ("jurisdiction", "domain", "pack", "citation"),
    [
        ("US", "employment", "us_employment", "29 CFR 1607.4(D)"),
        ("NYC", "hiring", "nyc_ll144", None),
        ("CH", "lending", "ch", None),
        ("EU", "lending", "eu_uk", "Directive 2000/43/EC"),
    ],
)
def test_criteria_come_from_the_rule_pack_of_each_jurisdiction(
    jurisdiction, domain, pack, citation
):
    scope = build_assurance_scope(jurisdiction=jurisdiction, domain=domain)
    (crit,) = scope["criteria"]
    assert crit["jurisdiction"] == jurisdiction
    assert crit["pack"] == pack
    assert crit["title"] and crit["reading"]
    assert crit["citations"], crit
    if citation:
        assert any(citation in c for c in crit["citations"]), crit["citations"]
    assert "criteria_unspecified" not in _codes(scope)


def test_us_employment_carries_its_pass_mark_and_the_eu_pack_has_none():
    us = build_assurance_scope(jurisdiction="US", domain="employment")["criteria"][0]
    eu = build_assurance_scope(jurisdiction="EU", domain="employment")["criteria"][0]
    assert us["passMark"] == pytest.approx(0.8)
    assert us["passMarkQualifiedBySignificance"] is True
    assert eu["passMark"] is None


def test_several_jurisdictions_give_one_criterion_each():
    scope = build_assurance_scope(jurisdiction=["CH", "EU", "  "], domain="credit")
    assert [(c["jurisdiction"], c["pack"]) for c in scope["criteria"]] == [
        ("CH", "ch"),
        ("EU", "eu_uk"),
    ]


@pytest.mark.parametrize("kind", ["test", "synthetic", "Test", " SYNTHETIC "])
def test_test_or_synthetic_data_is_named_as_a_limitation(kind):
    scope = build_assurance_scope(
        data_provenance={"type": kind, "source": "vendor sample", "collection_period": "2025"}
    )
    prov = scope["dataProvenance"]
    assert prov["type"] == kind.strip().lower()
    assert prov["declared"] is True
    assert prov["source"] == "vendor sample" and prov["collectionPeriod"] == "2025"
    lim = next(x for x in scope["inherentLimitations"] if x["code"] == "test_or_synthetic_data")
    assert "16%" in lim["statement"] and "6 RCNY 5-302" in lim["statement"]
    assert "provenance_not_declared" not in _codes(scope)


@pytest.mark.parametrize("kind", ["historical", "pooled"])
def test_observed_data_is_not_called_test_data(kind):
    scope = build_assurance_scope(
        data_provenance={"type": kind, "collectionPeriod": {"start": "2024-01", "end": "2024-12"}}
    )
    assert scope["dataProvenance"]["type"] == kind
    assert scope["dataProvenance"]["collectionPeriod"] == "2024-01 to 2024-12"
    assert "test_or_synthetic_data" not in _codes(scope)
    assert "provenance_not_declared" not in _codes(scope)


@pytest.mark.parametrize("value", ["made-up", "", None, 7, True, ["test"]])
def test_an_unreadable_provenance_is_not_declared_never_guessed(value):
    scope = build_assurance_scope(data_provenance={"type": value})
    assert scope["dataProvenance"]["type"] == "not_declared"
    assert scope["dataProvenance"]["type"] not in PROVENANCE_TYPES
    assert "provenance_not_declared" in _codes(scope)


def test_independence_is_recorded_as_declared_and_never_as_verified():
    scope = build_assurance_scope(
        assessor={"name": "A. Assessor", "role": "Risk officer", "organization": "Deployer AG"},
        independence={
            "relationship_to_provider": "none",
            "relationship_to_deployer": "employee",
            "conflicts": "reports to the product owner",
            "declared_independent": False,
        },
    )
    assert scope["assessor"] == {
        "name": "A. Assessor",
        "role": "Risk officer",
        "organisation": "Deployer AG",
    }
    ind = scope["independence"]
    assert ind["state"] == "declared"
    assert ind["verified"] is False
    assert ind["declaredIndependent"] is False
    assert ind["relationshipToDeployer"] == "employee"
    assert "not been verified" in ind["statement"]
    assert "independence_not_declared" not in _codes(scope)
    # A declaration of independence still does not raise the level.
    assert scope["level"] == "limited"


def test_independence_may_come_nested_in_the_assessor():
    scope = build_assurance_scope(
        assessor={"name": "B", "independence": {"declaredIndependent": True}}
    )
    assert scope["independence"]["state"] == "declared"
    assert scope["independence"]["declaredIndependent"] is True
    assert scope["independence"]["verified"] is False


def test_access_is_recorded_as_given():
    scope = build_assurance_scope(access={"level": "black_box", "source": "engine"}, has_truth=True)
    assert scope["access"] == {"declared": True, "level": "black_box", "source": "engine"}
    assert "access_not_declared" not in _codes(scope)
    assert "no_ground_truth" not in _codes(scope)


def test_unassessed_items_are_counted_as_a_limitation():
    scope = build_assurance_scope(unassessed=[{"id": "PVU-001"}, {"id": "PVU-002"}])
    lim = next(x for x in scope["inherentLimitations"] if x["code"] == "unassessed_findings")
    assert lim["statement"].startswith("2 item(s)")


def test_scope_never_raises_on_hostile_input():
    scope = build_assurance_scope(
        jurisdiction=object(),
        data_provenance="test",  # not a mapping
        assessor=["x"],
        independence=42,
        access="black box",
        unassessed=5,
    )
    assert scope["level"] == "limited"
    assert scope["dataProvenance"]["type"] == "not_declared"
    assert scope["access"] == {"declared": False}


_VERDICT_KEYS = {
    "overall",
    "blocksDeployment",
    "oneLineVerdict",
    "unassessed",
    "historicalContext",
    "regulatory",
    "findings",
    "recommendations",
    "metricsDeferred",
    "jurisdictionBasis",
    "auditTrail",
}


def test_every_verdict_carries_the_scope_and_nothing_else_changes():
    v = build_assurance_verdict()
    assert set(v) == _VERDICT_KEYS | {"assuranceScope"}
    assert v["overall"] == "Disclaimer"
    assert v["assuranceScope"]["level"] == "limited"
    assert v["assuranceScope"]["dataProvenance"]["type"] == "not_declared"


def test_verdict_passes_its_declarations_to_the_scope():
    v = build_assurance_verdict(
        per_variable=[{"attribute": "race", "assessable": True, "gap": 0.01, "significant": False}],
        domain="employment",
        jurisdiction="US",
        has_truth=True,
        data_provenance={"type": "synthetic"},
        assessor={"name": "C"},
        access={"level": "data_only"},
    )
    scope = v["assuranceScope"]
    assert scope["criteria"][0]["pack"] == "us_employment"
    assert scope["dataProvenance"]["type"] == "synthetic"
    assert scope["assessor"]["name"] == "C"
    assert scope["access"]["level"] == "data_only"
    assert "test_or_synthetic_data" in _codes(scope)
    # The opinion is not re-graded by the scope.
    assert (
        v["overall"]
        == build_assurance_verdict(
            per_variable=[
                {"attribute": "race", "assessable": True, "gap": 0.01, "significant": False}
            ],
            domain="employment",
            jurisdiction="US",
            has_truth=True,
        )["overall"]
    )


def test_verdict_scope_counts_the_unassessed_attributes():
    v = build_assurance_verdict(
        per_variable=[
            {"attribute": "race", "assessable": True, "gap": 0.01, "significant": False},
            {"attribute": "age", "assessable": False, "reason": "groups too small"},
        ],
        has_truth=True,
    )
    assert v["unassessed"]
    assert "unassessed_findings" in _codes(v["assuranceScope"])


def _frame(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 400
    sex = rng.choice(["F", "M"], n)
    p = np.where(sex == "F", 0.35, 0.55)
    return pd.DataFrame({"sex": sex, "decision": (rng.random(n) < p).astype(int)})


def test_pulse_run_on_synthetic_data_says_so_in_its_scope():
    from vfairness.operations.pulse.orchestrator import run_pulse

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_pulse(
            _frame(),
            {
                "source_kind": "predictive",
                "domain": "hiring",
                "jurisdiction": "US",
                "protected_attributes": ["sex"],
                "data_provenance": {"type": "synthetic", "source": "generator v1"},
                "accessProfile": {"level": "data_only"},
            },
        )
    scope = res["data"]["assurance"]["assuranceScope"]
    assert scope["dataProvenance"]["type"] == "synthetic"
    assert scope["dataProvenance"]["source"] == "generator v1"
    assert scope["access"]["level"] == "data_only"
    assert "test_or_synthetic_data" in _codes(scope)
    assert scope["level"] == "limited"


def test_pulse_run_without_declarations_records_them_as_missing():
    from vfairness.operations.pulse.orchestrator import run_pulse

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_pulse(
            _frame(),
            {"source_kind": "predictive", "domain": "hiring", "protected_attributes": ["sex"]},
        )
    scope = res["data"]["assurance"]["assuranceScope"]
    assert scope["dataProvenance"]["type"] == "not_declared"
    assert scope["criteria"][0]["pack"] == "unspecified"
    assert "provenance_not_declared" in _codes(scope)
