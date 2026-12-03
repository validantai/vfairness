"""G-52: one finding-to-remedy map for the library, Pulse and the platform,
and findings with one cause grouped.

Before this change Pulse kept its own control map (operations/pulse/recommend.py)
with no diagnosis class, temporal, specification, intersectional and
measurement findings came back as "No mapped control", the library had no
grouping, and one under-represented group read as several unrelated findings.
The cases below mirror the platform's own stage 3 remedy tests
so both sides keep one vocabulary.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from vfairness.operations.pulse.orchestrator import _remedy_annotation
from vfairness.operations.pulse.recommend import recommend_interventions
from vfairness.preprocessing.bias_detection import (
    DIAGNOSIS_CLASSES,
    REMEDY_FAMILIES,
    BiasDetector,
    diagnosis_class,
    group_finding_records,
    group_findings,
)
from vfairness.preprocessing.bias_detection.remedy import (
    INTERVENTION_MAP,
    _is_thin_evidence,
)


def test_the_vocabulary_is_the_platforms():
    assert DIAGNOSIS_CLASSES == (
        "data_collection",
        "feature_treatment",
        "label_audit",
        "measurement_repair",
        "model_or_threshold",
    )
    # The labels the platform shows (its remedy-family map), word for word.
    assert {k: v["label"] for k, v in REMEDY_FAMILIES.items()} == {
        "data_collection": "Collect or rebalance data",
        "feature_treatment": "Treat the feature",
        "label_audit": "Audit the labels",
        "measurement_repair": "Repair the measurement",
        "model_or_threshold": "Adjust the model or its threshold",
    }
    for entry in INTERVENTION_MAP.values():
        assert entry["diagnosisClass"] in DIAGNOSIS_CLASSES


def test_the_diagnosis_class_follows_what_the_data_shows():
    assert diagnosis_class("representation_under") == "data_collection"
    assert diagnosis_class("proxy_correlation") == "feature_treatment"
    assert diagnosis_class("disparity_distribution") == "feature_treatment"
    assert diagnosis_class("disparity_quality") == "measurement_repair"
    assert diagnosis_class("disparity_outcome") == "model_or_threshold"
    assert diagnosis_class("disparity_outcome", label_check_yes=True) == "label_audit"
    # Small groups point to data collection before any model change.
    assert (
        diagnosis_class("disparity_outcome", thin_evidence=True, label_check_yes=True)
        == "data_collection"
    )
    assert diagnosis_class("historical_name_match", name_prior=True) is None
    assert diagnosis_class("critical_issue") is None
    assert _is_thin_evidence({"young": 12, "old": 900})
    assert _is_thin_evidence({"a": 400, "b": 600}, [(-0.02, 0.05)])
    assert not _is_thin_evidence({"a": 400, "b": 600}, [(0.01, 0.05), None])


def _rec(fid, kind, attribute="sex", **kw):
    return {"id": fid, "kind": kind, "attribute": attribute, **kw}


REP = _rec("rep", "representation_under")
OUT = _rec("out", "disparity_outcome")
THIN = _rec("thin", "disparity_outcome", "age")
QUALITY = _rec("q", "disparity_quality")
INTER = _rec("i", "disparity_intersectional", "race x sex")
PROXY = _rec("p", "proxy_correlation")


def test_one_under_represented_group_is_one_cause():
    out = group_finding_records([REP, OUT, QUALITY, INTER, PROXY, THIN], "approved")
    (g,) = out["groups"]
    assert g["parent"] == "rep"
    assert sorted(g["children"]) == ["i", "out", "q"]
    assert out["place"]["out"] == {
        "group_id": "group:sex|approved",
        "role": "child",
        "parent_id": "rep",
    }
    assert out["place"]["p"]["role"] == "single"
    assert out["place"]["thin"]["role"] == "single"
    # Six findings, three causes: the sex group, the proxy, the age gap.
    assert len({p["group_id"] for p in out["place"].values()}) == 3


def test_without_a_shortfall_nothing_is_grouped_and_a_name_prior_never_is():
    assert group_finding_records([OUT, QUALITY])["groups"] == []
    prior = dict(REP, name_prior=True)
    assert group_finding_records([prior, OUT])["groups"] == []


def test_group_findings_reads_a_bias_audit_report():
    rng = np.random.default_rng(1)
    n = 3000
    g = np.where(rng.random(n) < 0.08, "B", "A").astype(object)
    df = pd.DataFrame(
        {
            "group": g,
            "x": rng.normal(0, 1, n) + np.where(g == "B", -0.8, 0.0),
            "approved": (rng.random(n) < np.where(g == "B", 0.3, 0.5)).astype(int),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = BiasDetector(
            df,
            ["group"],
            label_column="approved",
            feature_columns=["x"],
            benchmarks={"group": {"A": 0.5, "B": 0.5}},
        ).full_audit()
    out = group_findings(report, decision_column="approved")
    by_kind = {f["kind"]: f for f in out["findings"]}
    assert by_kind["representation_under"]["role"] == "parent"
    assert by_kind["disparity_outcome"]["role"] == "child"
    assert by_kind["disparity_outcome"]["group_id"] == "group:group|approved"
    assert by_kind["disparity_distribution"]["diagnosis_class"] == "feature_treatment"
    assert out["cause_count"] == len(out["findings"]) - 1
    assert out["remedy_families"]["data_collection"]["label"] == "Collect or rebalance data"
    # The same answer from the report's dict form.
    again = group_findings(report.to_dict(), decision_column="approved")
    assert [f["group_id"] for f in again["findings"]] == [f["group_id"] for f in out["findings"]]
    labelled = group_findings(report, decision_column="approved", label_check_yes=True)
    assert {f["kind"]: f for f in labelled["findings"]}["disparity_outcome"][
        "diagnosis_class"
    ] == "label_audit"


def test_pulse_maps_the_findings_that_had_no_control():
    rows = {
        r["biasType"]: r
        for r in recommend_interventions(
            ["temporal", "specification", "intersectional", "measurement"]
        )
    }
    for bt, cls in (
        ("temporal", "model_or_threshold"),
        ("specification", "label_audit"),
        ("intersectional", "model_or_threshold"),
        ("measurement", "measurement_repair"),
    ):
        assert rows[bt]["matched"] == "true", bt
        assert rows[bt]["diagnosisClass"] == cls
    # A type the map does not hold is still named, never dropped.
    other = recommend_interventions(["annotator_disagreement"])
    assert any(r["matched"] == "false" for r in other)


def test_pulse_findings_carry_the_family_and_the_group():
    bias_report = {
        "representation_findings": [
            {"attribute": "sex", "underrepresented_groups": [{"group": "f"}]}
        ],
        "disparity_findings": [
            {
                "disparity_type": "outcome",
                "protected_attribute": "sex",
                "feature": "approved",
                "sample_sizes": {"f": 200, "m": 800},
                "confidence_interval": [0.05, 0.15],
            }
        ],
        "proxy_findings": [
            {
                "protected_attribute": "sex",
                "feature": "zip",
                "evidence_kind": "measured_association",
            }
        ],
    }
    findings = [
        {"type": "representation", "attribute": "sex", "_recordId": "representation:0"},
        {"type": "disparity", "attribute": "approved", "_recordId": "disparity:0"},
        {"type": "proxy", "attribute": "zip", "_recordId": "proxy:0"},
        {"type": "temporal", "attribute": None},
        {"type": "counterfactual_flip", "attribute": None},
    ]
    block = _remedy_annotation(bias_report, findings, "approved")
    assert [f["diagnosisClass"] for f in findings] == [
        "data_collection",
        "model_or_threshold",
        "feature_treatment",
        "model_or_threshold",
        "feature_treatment",
    ]
    assert findings[0]["groupRole"] == "parent" and findings[1]["groupRole"] == "child"
    assert findings[1]["groupId"] == "group:sex|approved"
    assert findings[2]["groupRole"] == "single"
    assert block["groups"] == [
        {
            "groupId": "group:sex|approved",
            "attribute": "sex",
            "decisionColumn": "approved",
            "parent": 0,
            "children": [1],
        }
    ]
    assert block["causeCount"] == 4 and block["findingCount"] == 5
    assert findings[0]["remedyFamily"] == "Collect or rebalance data"
