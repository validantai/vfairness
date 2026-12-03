"""G-26b: causal roles in detection, and a gap split by declared roles."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vfairness.operations.causal import decompose_disparity_by_roles, e_value_from_risk_ratio
from vfairness.preprocessing.bias_detection import BiasDetector


def _logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def _binary(n: int, direct: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    b = np.zeros(n)
    b[: n // 2] = 1
    rng.shuffle(b)
    z = rng.normal(size=n) - 0.8 * b
    w = -0.8 * b + 0.5 * z + rng.normal(size=n)
    y = (rng.random(n) < _logistic(0.2 + direct * b + 0.8 * w + 0.5 * z)).astype(int)
    return pd.DataFrame({"group": np.where(b == 1, "B", "A"), "z": z, "w": w, "y": y})


def _continuous(n: int, direct: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    b = np.zeros(n)
    b[: n // 2] = 1
    rng.shuffle(b)
    z = rng.normal(size=n) - 0.8 * b
    w = -0.8 * b + 0.5 * z + rng.normal(size=n)
    y = 1.0 + direct * b + 0.8 * w + 0.5 * z + rng.normal(size=n)
    return pd.DataFrame({"group": np.where(b == 1, "B", "A"), "z": z, "w": w, "y": y})


ROLES = {"confounders": ["z"], "mediators": ["w"], "focal": "B", "reference": "A"}


def test_a_linear_outcome_is_split_into_its_planted_parts():
    # Direct -0.5; indirect 0.8 * -0.8 = -0.64; spurious 0.5 * -0.8 + 0.8 * 0.5 * -0.8 = -0.72.
    res = decompose_disparity_by_roles(_continuous(6000, -0.5, 1), "y", "group", **ROLES)
    assert res["status"] == "measured"
    p = res["parts"]
    for part, truth in (("direct", -0.5), ("indirect", -0.64), ("spurious", -0.72)):
        assert p[part]["value"] == pytest.approx(truth, abs=0.08)
        assert p[part]["ci"][0] <= truth <= p[part]["ci"][1]
    parts_sum = p["direct"]["value"] + p["indirect"]["value"] + p["spurious"]["value"]
    assert parts_sum == pytest.approx(p["total"]["value"], abs=1e-9)
    assert res["outcome_kind"] == "mean"


def test_no_direct_part_is_not_shown_while_the_others_are():
    res = decompose_disparity_by_roles(_binary(4000, 0.0, 2), "y", "group", **ROLES)
    p = res["parts"]
    assert p["direct"]["shown"] is False
    assert p["indirect"]["shown"] is True and p["spurious"]["shown"] is True
    assert res["direction_basis"] == "assumed: 1 is favourable"


def test_a_planted_direct_part_is_shown_with_an_e_value():
    res = decompose_disparity_by_roles(_binary(4000, -0.8, 3), "y", "group", **ROLES)
    p = res["parts"]
    assert p["direct"]["shown"] is True and p["direct"]["value"] < 0
    assert p["direct"]["e_value"] > 1.0
    # The E-value of the risk ratio of the two counterfactual means the part contrasts.
    m = res["counterfactual_means"]
    rr = m["focal_switched_with_reference_mediators"] / m["reference"]
    assert p["direct"]["e_value"] == pytest.approx(e_value_from_risk_ratio(rr))
    rr_ind = m["focal_switched"] / m["focal_switched_with_reference_mediators"]
    assert p["indirect"]["e_value"] == pytest.approx(e_value_from_risk_ratio(rr_ind))
    assert p["direct"]["share"]["value"] == pytest.approx(
        p["direct"]["value"] / p["total"]["value"]
    )
    assert "direct" in res["statement"]


def test_without_mediators_or_confounders_those_parts_are_zero_and_said_so():
    df = _binary(2000, -0.6, 4)
    no_w = decompose_disparity_by_roles(df, "y", "group", confounders=["z"], n_bootstrap=50)
    assert no_w["parts"]["indirect"]["value"] == pytest.approx(0.0, abs=1e-12)
    assert "no mediator" in no_w["parts"]["indirect"]["note"]
    no_z = decompose_disparity_by_roles(df, "y", "group", mediators=["w"], n_bootstrap=50)
    assert no_z["parts"]["spurious"]["value"] == pytest.approx(0.0, abs=1e-12)
    assert "no confounder" in no_z["parts"]["spurious"]["note"]


def test_leaving_out_a_confounder_moves_its_part_into_the_others():
    df = _binary(4000, 0.0, 5)
    full = decompose_disparity_by_roles(df, "y", "group", **ROLES, n_bootstrap=50)
    partial = decompose_disparity_by_roles(
        df, "y", "group", mediators=["w"], focal="B", reference="A", n_bootstrap=50
    )
    assert abs(partial["parts"]["direct"]["value"]) > abs(full["parts"]["direct"]["value"])


def test_resolving_mediators_are_named_on_the_indirect_part():
    df = _binary(2000, 0.0, 6)
    res = decompose_disparity_by_roles(df, "y", "group", **ROLES, resolving=["w"], n_bootstrap=50)
    assert res["parts"]["indirect"]["resolving"] == ["w"]
    assert "declared legitimate" in res["parts"]["indirect"]["resolving_reading"]


def test_default_groups_say_their_basis_and_text_outcomes_need_a_favourable_value():
    df = _binary(1000, -0.6, 7)
    res = decompose_disparity_by_roles(df, "y", "group", confounders=["z"], n_bootstrap=30)
    assert res["focal_basis"] == "the lowest mean outcome"
    assert res["reference_basis"] == "the largest group"
    text = df.assign(y=np.where(df["y"] == 1, "hired", "rejected"))
    refused = decompose_disparity_by_roles(text, "y", "group", confounders=["z"])
    assert refused["status"] == "could_not_check"
    assert "favourable_value" in refused["reason"]
    ok = decompose_disparity_by_roles(
        text, "y", "group", confounders=["z"], favourable_value="hired", n_bootstrap=30
    )
    assert ok["status"] == "measured" and ok["direction_basis"] == "declared"


@pytest.mark.parametrize(
    "kwargs, words",
    [
        ({"confounders": ["nope"]}, "not in the frame"),
        ({"confounders": ["z"], "mediators": ["z"]}, "both confounder and mediator"),
        ({"mediators": ["w"], "resolving": ["z"]}, "must be declared mediators"),
        ({"confounders": ["z"], "focal": "A", "reference": "A"}, "same group"),
        ({"confounders": ["group"]}, "cannot also be"),
    ],
)
def test_roles_it_cannot_use_are_refused_with_the_reason(kwargs, words):
    res = decompose_disparity_by_roles(_binary(500, 0.0, 8), "y", "group", **kwargs)
    assert res["status"] == "could_not_check"
    assert words in res["reason"]


def test_a_small_group_is_refused_and_bad_settings_raise():
    df = _binary(400, 0.0, 9)
    small = pd.concat([df[df.group == "A"], df[df.group == "B"].head(10)])
    res = decompose_disparity_by_roles(small, "y", "group", **ROLES)
    assert res["status"] == "could_not_check" and "fewer than 30" in res["reason"]
    with pytest.raises(ValueError):
        decompose_disparity_by_roles(df, "y", "group", estimator="forest")
    with pytest.raises(ValueError):
        decompose_disparity_by_roles(df, "y", "group", confidence_level=1.0)


def test_the_boosted_estimator_and_a_categorical_role_run():
    df = _binary(1500, -0.6, 10)
    df["dept"] = np.where(df["z"] > 0, "d1", "d2")
    res = decompose_disparity_by_roles(
        df,
        "y",
        "group",
        confounders=["dept"],
        mediators=["w"],
        estimator="boosting",
        focal="B",
        reference="A",
        n_bootstrap=20,
    )
    assert res["status"] == "measured"
    assert res["n_bootstrap_used"] == 20


CAUSAL = {
    "variables": [
        {"column": "z", "role": "confounder"},
        {"column": "w", "role": "mediator", "resolving": True, "legitimacy_basis": "job related"},
        {"column": "missing", "role": "mediator"},
        {"column": "y", "role": "weird"},
    ],
    "mediation": [
        {
            "treatment": "group",
            "outcome": "y",
            "mediator": "w",
            "treatment_value": "B",
            "control_value": "A",
            "total_effect": -0.30,
            "natural_direct_effect": -0.12,
            "natural_indirect_effect": -0.18,
        }
    ],
}


def test_full_audit_reads_the_roles_into_each_outcome_gap():
    df = _binary(3000, -0.6, 11)
    det = BiasDetector(df, ["group"], label_column="y", causal_roles=CAUSAL)
    assert det.declared_legitimate["w"].startswith("declared a resolving mediator")
    report = det.full_audit(include_historical=False)
    cr = report.causal_roles
    assert cr["status"] == "measured"
    assert {i["entry"] for i in cr["ignored"]} == {"missing", "y"}
    finding = cr["findings"][0]
    assert (finding["focal_group"], finding["reference_group"]) == ("B", "A")
    med = finding["mediation"][0]
    assert med["direct_share"] == pytest.approx(0.4)
    assert med["indirect_share"] == pytest.approx(0.6)
    assert med["e_value_direct"]["e_value"] > 1.0
    split = finding["role_decomposition"]
    assert split["status"] == "measured"
    assert split["parts"]["direct"]["shown"] is True
    assert split["parts"]["indirect"]["resolving"] == ["w"]
    flagged = {p["feature"]: p for p in cr["proxies"]}
    assert flagged["w"]["resolving_declared"] is True
    assert report.to_dict()["causal_roles"]["status"] == "measured"


def test_full_audit_without_roles_records_that_none_were_given():
    df = _binary(800, 0.0, 12)
    report = BiasDetector(df, ["group"], label_column="y").full_audit(include_historical=False)
    assert report.causal_roles == {"status": "not_run", "reason": "no causal_roles were given"}


def test_roles_that_are_not_a_mapping_raise():
    with pytest.raises(TypeError):
        BiasDetector(_binary(200, 0.0, 13), ["group"], label_column="y", causal_roles=["z"])
