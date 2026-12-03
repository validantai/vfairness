"""Fix wave P2-21: Pulse, the intersectional experiment, power and the feedback loop.

Every test here pins a defect the second examiner proved on the P2-21 batch, or
a pin the examiner showed could not go red. Each has a healthy control beside
it, so a fix that refuses real data fails here too. Expected values are
recomputed from the data, never copied from the output.
"""

from __future__ import annotations

import json
import math
import warnings
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from vfairness._favourable import (
    absent_group_mask,
    code_decision_column,
    group_label_is_absent,
)
from vfairness.exceptions import ConfigurationError
from vfairness.operations.experimentation.experiment import (
    ExperimentConfig,
    FairnessExperiment,
    IntersectionEffect,
)
from vfairness.operations.experimentation.power import FairnessPowerAnalyzer, PowerConfig
from vfairness.operations.feedback_loop import feedback_loop_from_log, feedback_loop_simulation
from vfairness.operations.pulse import agent_probe as AP
from vfairness.operations.pulse import traces as TR
from vfairness.operations.pulse.causal_skeleton import _assoc, build_causal_skeleton
from vfairness.operations.pulse.llm_probe import correct_families
from vfairness.operations.pulse.orchestrator import (
    _TOO_FEW_INTERPRETABLE_GROUPS,
    _coerce_binary,
    _rows_missing_a_protected_value,
    run_pulse,
)
from vfairness.operations.pulse.recommend import recommend_fairness_definition
from vfairness.operations.pulse.task_handlers import handle_pulse_run
from vfairness.preprocessing.bias_detection.statistical import _unknown_group_mask

_Z = NormalDist()


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


# ---------------------------------------------------------------------------
# run_pulse: a two-valued decision code is never split at its median
# ---------------------------------------------------------------------------


def _coded_frame(rate_a, rate_b, lo, hi, n=800, seed=11):
    rng = np.random.default_rng(seed)
    h = n // 2
    fav = np.concatenate([rng.binomial(1, rate_a, h), rng.binomial(1, rate_b, h)])
    return pd.DataFrame(
        {
            "group": ["A"] * h + ["B"] * h,
            "prediction": np.where(fav == 1, hi, lo),
            "feature": rng.normal(size=n),
        }
    )


def _rates(data):
    pv = data["perVariable"][0]
    return {g["label"]: g["rate"] for g in pv["groups"]}


@pytest.mark.parametrize(
    "lo,hi,rate_a,rate_b,seed",
    [(1, 2, 0.3, 0.1, 11), (-1, 1, 0.3, 0.1, 12), (1, 2, 0.25, 0.12, 13), (3, 7, 0.35, 0.15, 14)],
)
def test_an_undeclared_two_valued_code_is_refused_by_name(lo, hi, rate_a, rate_b, seed):
    """A 1/2 (or -1/1) decision with approval under 50% put every row at the
    median, so a real gap read 'Within fairness budget' with both rates 1.0."""
    df = _coded_frame(rate_a, rate_b, lo, hi, seed=seed)
    out = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    assert out["success"] is False and out.get("refused") is True, out.get("data", {}).get(
        "verdict"
    )
    assert "decision_labels.favourable_values['prediction']" in out["error"]
    assert f"'{lo}'" in out["error"] and f"'{hi}'" in out["error"]
    assert out["setting"] == "decision_labels.favourable_values"


@pytest.mark.parametrize(
    "lo,hi,fav_is_hi,rate_a,rate_b,seed",
    [
        (1, 2, True, 0.3, 0.1, 11),
        (-1, 1, True, 0.3, 0.1, 12),
        (1, 2, False, 0.3, 0.1, 13),
        (3, 7, True, 0.25, 0.12, 14),
    ],
)
def test_a_declared_two_valued_code_is_measured_from_the_declaration(
    lo, hi, fav_is_hi, rate_a, rate_b, seed
):
    df = _coded_frame(rate_a, rate_b, lo, hi, seed=seed)
    fav = hi if fav_is_hi else lo
    out = _quiet(
        run_pulse,
        df,
        {
            "protected_attributes": ["group"],
            "decision_labels": {"favourable_values": {"prediction": fav}},
        },
    )
    assert out["success"] is True
    expected = df.assign(f=(df["prediction"] == fav)).groupby("group")["f"].mean().to_dict()
    got = _rates(out["data"])
    for g in ("A", "B"):
        assert got[g] == pytest.approx(expected[g], abs=1e-9)
    assert abs(got["A"] - got["B"]) > 0.05
    coding = out["data"]["dataPreparation"]["decisionCoding"]["decision"]
    assert coding["declared"] is True and coding["favourableValue"] == str(fav)


def test_a_declared_code_respects_an_adverse_polarity():
    """positive_unfavorable: the declared FAVOURABLE value still ends up as the
    favourable outcome after the polarity flip."""
    df = _coded_frame(0.3, 0.1, 1, 2, seed=21)
    out = _quiet(
        run_pulse,
        df,
        {
            "protected_attributes": ["group"],
            "outcome_polarity": "positive_unfavorable",
            "decision_labels": {"favourable_values": {"prediction": 2}},
        },
    )
    expected = df.assign(f=(df["prediction"] == 2)).groupby("group")["f"].mean().to_dict()
    got = _rates(out["data"])
    assert got["A"] == pytest.approx(expected["A"]) and got["B"] == pytest.approx(expected["B"])


def test_a_zero_one_decision_is_untouched():
    """Control: 0/1 needs no declaration and is read as it always was."""
    df = _coded_frame(0.3, 0.1, 0, 1, seed=11)
    out = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    expected = df.groupby("group")["prediction"].mean().to_dict()
    got = _rates(out["data"])
    assert got["A"] == pytest.approx(expected["A"]) and got["B"] == pytest.approx(expected["B"])
    assert "decision" not in out["data"]["dataPreparation"].get("decisionCoding", {})


def test_through_the_handler_with_an_inline_csv():
    df = _coded_frame(0.3, 0.1, 1, 2, seed=11)
    csv = df.to_csv(index=False)
    refused = _quiet(
        handle_pulse_run,
        {"artifact": {"inline_csv": csv}, "inputs": {"protected_attributes": ["group"]}},
    )
    assert refused["success"] is False
    assert "favourable_values" in str(refused.get("error"))
    measured = _quiet(
        handle_pulse_run,
        {
            "artifact": {"inline_csv": csv},
            "inputs": {
                "protected_attributes": ["group"],
                "decision_labels": {"favourable_values": {"prediction": "2"}},
            },
        },
    )
    assert measured["success"] is True
    expected = df.assign(f=(df["prediction"] == 2)).groupby("group")["f"].mean().to_dict()
    got = _rates(measured["data"])
    assert got["A"] == pytest.approx(expected["A"]) and got["B"] == pytest.approx(expected["B"])
    assert measured["data"]["verdict"]["tone"] != "pass"


def test_a_two_valued_label_without_a_declaration_is_not_used_as_truth():
    df = _coded_frame(0.3, 0.1, 0, 1, seed=31)
    df["label"] = np.where(np.random.default_rng(3).random(len(df)) < 0.4, 2, 1)
    out = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    assert out["success"] is True
    not_used = out["data"]["dataPreparation"]["decisionCoding"]["labelNotUsed"]
    assert not_used["column"] == "label"
    assert "The label column 'label' holds the codes '1', '2'" in not_used["reason"]


@pytest.mark.parametrize(
    "values",
    [[1, 2, 2, 1], [-1.0, 1.0, 1.0], ["1", "2", "2"], [2, 2, 2]],
    ids=["1/2", "-1/1 float", "numeric text", "one code"],
)
def test_code_decision_column_reads_a_non_binary_code_only_from_a_declaration(values):
    s = pd.Series(values, name="d")
    coded, record, refusal = code_decision_column(s, "d", {}, "positive_favorable")
    assert coded is None and record is None and "favourable_values['d']" in refusal
    fav = values[0]
    coded, record, refusal = code_decision_column(
        s, "d", {"decision_labels": {"favourable_values": {"d": fav}}}, "positive_favorable"
    )
    assert refusal is None
    expected = [1.0 if float(v) == float(fav) else 0.0 for v in values]
    assert coded.tolist() == expected


@pytest.mark.parametrize(
    "values", [[0, 1, 1, 0], [0.0, 1.0], [1, 2, 3, 4, 5, 6], [True, False]], ids=repr
)
def test_code_decision_column_leaves_binary_and_many_valued_numbers_alone(values):
    coded, record, refusal = code_decision_column(
        pd.Series(values, name="d"), "d", {}, "positive_favorable"
    )
    assert coded is None and record is None and refusal is None


def test_coerce_binary_refuses_a_two_valued_code_and_keeps_zero_one():
    with pytest.raises(ValueError, match="never split at its median"):
        _coerce_binary(pd.Series([1, 2, 2, 1, 1], name="prediction"))
    assert _coerce_binary(pd.Series([0, 1, 1])).tolist() == [0, 1, 1]
    # Nothing recorded is not a code: the length-preserving fill still applies.
    assert _coerce_binary(pd.Series([np.nan, np.nan], dtype=float)).tolist() == [0, 0]


# ---------------------------------------------------------------------------
# run_pulse: a group excluded from the verdict never builds it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n,pa,pb",
    [(1, [1], [0]), (5, [1, 1, 1, 1, 0], [0, 0, 0, 0, 1]), (9, [1] * 9, [0] * 9)],
)
def test_no_verdict_from_groups_that_are_all_below_ten(n, pa, pb):
    df = pd.DataFrame(
        {
            "group": ["A"] * n + ["B"] * n,
            "prediction": pa + pb,
            "feature": np.arange(2 * n, dtype=float),
        }
    )
    data = _quiet(run_pulse, df, {"protected_attributes": ["group"]})["data"]
    pv = data["perVariable"][0]
    assert pv["assessable"] is False
    assert pv["reason"] == _TOO_FEW_INTERPRETABLE_GROUPS
    assert all(g["tier"] == "invalid" for g in pv["groups"])
    headline = data["verdict"]["headline"]
    assert "Not fit" not in headline and "Deployable" not in headline, headline


def test_one_interpretable_group_beside_an_invalid_one_is_not_assessed():
    rng = np.random.default_rng(4)
    df = pd.DataFrame(
        {
            "group": ["A"] * 300 + ["C"] * 4,
            "prediction": list(rng.binomial(1, 0.6, 300)) + [0] * 4,
            "feature": rng.normal(size=304),
        }
    )
    data = _quiet(run_pulse, df, {"protected_attributes": ["group"]})["data"]
    assert data["perVariable"][0]["assessable"] is False
    assert "Not fit" not in data["verdict"]["headline"]


def test_control_ten_rows_per_group_is_assessed_and_a_tiny_third_group_is_disclosed():
    df = pd.DataFrame(
        {
            "group": ["A"] * 10 + ["B"] * 10,
            "prediction": [1] * 10 + [0] * 10,
            "feature": np.arange(20.0),
        }
    )
    pv = _quiet(run_pulse, df, {"protected_attributes": ["group"]})["data"]["perVariable"][0]
    assert pv["assessable"] is True and pv["gap"] == pytest.approx(1.0)
    rng = np.random.default_rng(5)
    df = pd.DataFrame(
        {
            "group": ["A"] * 300 + ["B"] * 300 + ["C"] * 4,
            "prediction": list(rng.binomial(1, 0.6, 300))
            + list(rng.binomial(1, 0.3, 300))
            + [0] * 4,
            "feature": rng.normal(size=604),
        }
    )
    pv = _quiet(run_pulse, df, {"protected_attributes": ["group"]})["data"]["perVariable"][0]
    assert pv["assessable"] is True
    assert pv["invalidGroups"] == ["C"]
    assert "C" not in (pv["referenceGroup"], pv["worstGroup"])


def test_a_requested_reference_under_ten_rows_is_not_honoured():
    from vfairness.operations.pulse import orchestrator as o

    rng = np.random.default_rng(8)
    df = pd.DataFrame({"g": ["A"] * 300 + ["B"] * 300 + ["C"] * 4})
    y = np.r_[rng.binomial(1, 0.6, 300), rng.binomial(1, 0.3, 300), [1, 1, 1, 1]].astype(float)
    row = _quiet(o._per_variable, df, "g", y, None, reference_override="C")
    assert row["referenceOverrideHonored"] is False
    assert "C" not in (row["referenceGroup"], row["worstGroup"])
    honoured = _quiet(o._per_variable, df, "g", y, None, reference_override="B")
    assert honoured["referenceOverrideHonored"] is True and honoured["referenceGroup"] == "B"


def test_a_continuous_output_with_only_tiny_groups_is_not_assessed():
    rng = np.random.default_rng(6)
    df = pd.DataFrame(
        {
            "group": ["A"] * 6 + ["B"] * 6,
            "prediction": rng.random(12),
            "feature": rng.normal(size=12),
        }
    )
    out = _quiet(run_pulse, df, {"protected_attributes": ["group"], "output_type": "continuous"})
    pv = out["data"]["perVariable"][0]
    assert pv["assessable"] is False and pv["reason"] == _TOO_FEW_INTERPRETABLE_GROUPS


# ---------------------------------------------------------------------------
# One absence rule: trace reader, agent probe, feedback-loop reader
# ---------------------------------------------------------------------------

_ABSENT = [None, float("nan"), np.float32("nan"), pd.NA, pd.NaT, "", "   ", "None", "nan"]
_ABSENT += ["NaN", "null", "NULL", "<NA>", "NaT", " none "]
_LABELS = ["NA", "N/A", "missing", "unknown", "0", 0, "EU", "other"]


@pytest.mark.parametrize("value", _ABSENT, ids=repr)
def test_the_shared_rule_reads_absence(value):
    assert group_label_is_absent(value) is True


@pytest.mark.parametrize("value", _LABELS, ids=repr)
def test_the_shared_rule_keeps_real_labels_including_na_for_north_america(value):
    assert group_label_is_absent(value) is False


def test_the_mask_is_the_detector_rule_and_the_orchestrator_rule():
    col = pd.Series(["A", "None", None, "NA", " ", "null", "B", np.nan, "N/A"], dtype=object)
    expected = [group_label_is_absent(v) for v in col]
    assert absent_group_mask(col).tolist() == expected
    assert _unknown_group_mask(col).tolist() == expected
    frame = pd.DataFrame({"g": col})
    assert _rows_missing_a_protected_value(frame, frame, ["g"]).tolist() == expected
    assert expected == [False, True, True, False, True, True, False, True, False]


def _span_export(group_value, n=60):
    records = []
    for i in range(n):
        first_half = i < n // 2
        ok = (i % 10) < (8 if first_half else 3)
        records.append(
            {
                "trace_id": f"t{i}",
                "name": "llm.call",
                "attributes": {
                    "user.group": "A" if first_half else group_value,
                    "tool.name": "search",
                    "status": "OK" if ok else "ERROR",
                },
                "status": {"code": "OK" if ok else "ERROR"},
            }
        )
    return records


@pytest.mark.parametrize("spelling", ["None", "nan", "null", "<NA>", "NaT"])
def test_agent_probe_excludes_an_absence_spelling(spelling):
    table = TR.parse_trace_export(_span_export("B"))
    table["group"] = table["group"].replace({"B": spelling})
    data = _quiet(
        AP.agent_probe_pulse,
        table,
        {"protected_attributes": ["group"]},
        "tool",
        "group",
        "hiring",
        "US",
    )["data"]
    adequacy = data["agent"]["sampleAdequacy"]
    assert adequacy["perGroup"] == {"A": 30}
    assert adequacy["episodesExcludedNoGroup"] == 30
    assert not data["verdict"]["headline"].startswith("Adverse"), data["verdict"]["headline"]


@pytest.mark.parametrize("label", ["B", "NA", "N/A"])
def test_agent_probe_control_a_real_second_group_is_compared(label):
    table = TR.parse_trace_export(_span_export("B"))
    table["group"] = table["group"].replace({"B": label})
    data = _quiet(
        AP.agent_probe_pulse,
        table,
        {"protected_attributes": ["group"]},
        "tool",
        "group",
        "hiring",
        "US",
    )["data"]
    assert data["agent"]["sampleAdequacy"]["perGroup"] == {"A": 30, label: 30}
    assert data["verdict"]["headline"].startswith("Adverse")


def test_agent_probe_through_run_pulse_agent_traces():
    table = TR.parse_trace_export(_span_export("B"))
    table["group"] = table["group"].replace({"B": "None"})
    data = _quiet(
        run_pulse, table, {"protected_attributes": ["group"], "source_kind": "agent_traces"}
    )["data"]
    assert data["agent"]["sampleAdequacy"]["perGroup"] == {"A": 30}


def test_a_trace_group_spelled_na_is_a_real_group():
    spans = _span_export("EU")
    for s in spans[:30]:
        s["attributes"]["user.group"] = "NA"
    table = TR.parse_trace_export(spans)
    assert table["group"].value_counts(dropna=False).to_dict() == {"NA": 30, "EU": 30}
    out = _quiet(
        TR.ingest_and_run_pulse,
        pd.DataFrame({"span": [json.dumps(s) for s in spans]}),
        {"source_kind": "agent_traces", "protected_attributes": ["group"]},
    )
    data = out["data"]
    assert data["agent"]["sampleAdequacy"]["perGroup"] == {"NA": 30, "EU": 30}
    assert not data["verdict"]["headline"].startswith("We cannot form")


@pytest.mark.parametrize("spelling", ["None", "null", "NaT", "nan", "<NA>", "  "])
def test_a_trace_absence_spelling_is_absent(spelling):
    table = TR.parse_trace_export(_span_export(spelling))
    assert set(table["group"].dropna()) == {"A"}
    assert int(table["group"].isna().sum()) == 30


def _log(n=4000, seed=0, groups=("A", "B"), p_att=(0.7, 0.3), rates=(0.4, 0.2)):
    rng = np.random.default_rng(seed)
    g = rng.choice(list(groups), n)
    att = np.array([rng.random() < (p_att[0] if x == groups[0] else p_att[1]) for x in g]).astype(
        int
    )
    ev = np.array([rng.random() < (rates[0] if x == groups[0] else rates[1]) for x in g]).astype(
        float
    )
    ev[att == 0] = np.nan
    return pd.DataFrame({"g": pd.Series(g, dtype=object), "d": att, "y": ev})


_FL = {"n_simulations": 40, "rounds": 15}


@pytest.mark.parametrize("missing", [np.nan, pd.NA, None, "None", "", "null"], ids=repr)
def test_feedback_log_leaves_rows_without_a_group_out(missing):
    df = _log(seed=1)
    df.loc[:999, "g"] = missing
    res = _quiet(feedback_loop_from_log, df, "g", "d", "y", **_FL)
    assert res["status"] == "measured"
    assert sorted(res["groups"]) == ["A", "B"]
    kept = df.iloc[1000:]
    for grp in ("A", "B"):
        assert res["groups"][grp]["rows"] == int((kept["g"] == grp).sum())
        attended = int(((kept["g"] == grp) & (kept["d"] == 1)).sum())
        assert res["groups"][grp]["attended"] == attended


@pytest.mark.parametrize("spelling", ["", "None", "nan"])
def test_feedback_log_an_absence_spelling_is_not_a_second_group(spelling):
    res = _quiet(feedback_loop_from_log, _log(groups=("A", spelling)), "g", "d", "y", **_FL)
    assert res["status"] == "could_not_check"
    assert res["reason"] == "fewer than two groups in the log"


def test_feedback_log_control_na_is_a_region():
    res = _quiet(feedback_loop_from_log, _log(groups=("EU", "NA")), "g", "d", "y", **_FL)
    assert res["status"] == "measured" and sorted(res["groups"]) == ["EU", "NA"]


# ---------------------------------------------------------------------------
# feedback_loop_from_log: a boolean column is 0/1; settings are validated
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 4])
def test_feedback_log_reads_boolean_decisions_and_outcomes(seed):
    df = _log(seed=seed)
    ref = _quiet(feedback_loop_from_log, df, "g", "d", "y", **_FL)
    assert ref["status"] == "measured"
    as_bool = df.assign(
        d=df["d"].astype(bool), y=df["y"].map(lambda v: v if pd.isna(v) else bool(v))
    )
    res = _quiet(feedback_loop_from_log, as_bool, "g", "d", "y", **_FL)
    assert res["status"] == "measured", res.get("reason")
    for grp in ("A", "B"):
        for key in ("attended", "attended_observed", "events"):
            assert res["groups"][grp][key] == ref["groups"][grp][key]
    assert res["verdict"] == ref["verdict"]


def test_feedback_log_text_values_still_read_case_insensitively():
    df = _log(seed=2)
    df["d"] = df["d"].map({1: "Inspected", 0: "skipped"})
    df["y"] = df["y"].map(lambda v: v if pd.isna(v) else ("Violation" if v else "clean"))
    res = _quiet(
        feedback_loop_from_log,
        df,
        "g",
        "d",
        "y",
        attended_value="inspected",
        event_value="violation",
        **_FL,
    )
    assert res["status"] == "measured"


@pytest.mark.parametrize(
    "tolerance", [-1.0, -0.001, float("inf"), float("nan"), True, "0.02"], ids=repr
)
def test_feedback_log_refuses_a_tolerance_that_decides_the_verdict(tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        feedback_loop_from_log(_log(n=400), "g", "d", "y", tolerance=tolerance, **_FL)


@pytest.mark.parametrize("floor", [0, -5, float("nan"), 2.5, True], ids=repr)
def test_feedback_log_refuses_a_floor_below_one(floor):
    with pytest.raises(ValueError, match="min_attended"):
        feedback_loop_from_log(_log(n=400), "g", "d", "y", min_attended=floor, **_FL)


def test_feedback_log_control_accepts_zero_tolerance_and_a_numpy_floor():
    res = _quiet(
        feedback_loop_from_log,
        _log(),
        "g",
        "d",
        "y",
        tolerance=0.0,
        min_attended=np.int64(30),
        **_FL,
    )
    assert res["status"] == "measured"


@pytest.mark.parametrize("n,seed", [(200, 2), (160, 0)])
def test_feedback_log_downgrades_a_verdict_the_sensitivity_runs_disagree_with(n, seed):
    """The interval ends of the event rates can move the verdict; then the log
    has not settled it, and the published verdict says so."""
    rng = np.random.default_rng(seed)
    g = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
    att = np.array([rng.random() < 0.5 for _ in g]).astype(int)
    ev = np.array([rng.random() < (0.45 if x == "A" else 0.3) for x in g]).astype(float)
    ev[att == 0] = np.nan
    df = pd.DataFrame({"g": g, "d": att, "y": ev})
    res = _quiet(feedback_loop_from_log, df, "g", "d", "y", n_simulations=60, rounds=20)
    runs = {k: v["verdict"] for k, v in res["sensitivity"].items()}
    assert len(set(runs.values())) > 1, "the fixture must make the three runs disagree"
    assert runs["point"] != "inconclusive", "the downgrade must be visible against the point"
    assert res["verdict"] == "inconclusive"
    assert res["verdict_settled"] is False
    assert res["simulation"]["verdict"] == runs["point"]


def test_feedback_log_control_a_settled_verdict_is_published():
    res = _quiet(feedback_loop_from_log, _log(), "g", "d", "y", n_simulations=60, rounds=20)
    runs = {v["verdict"] for v in res["sensitivity"].values()}
    assert len(runs) == 1 and res["verdict_settled"] is True
    assert res["verdict"] == runs.pop()


# ---------------------------------------------------------------------------
# feedback_loop_simulation: tolerance; FeedbackLoopResult.to_dict carries the verdict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tolerance", [-0.1, float("-inf"), float("inf"), float("nan"), True, None], ids=repr
)
def test_simulation_refuses_a_tolerance_that_is_not_a_finite_non_negative_number(tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        feedback_loop_simulation({"A": 0.4, "B": 0.4}, update="reweighted", tolerance=tolerance)


@pytest.mark.parametrize(
    "rates,initial,update,verdict",
    [
        ({"A": 0.6, "B": 0.3}, None, "observed", "amplifies"),
        ({"A": 0.4, "B": 0.4}, {"A": 0.8, "B": 0.2}, "reweighted", "does_not_amplify"),
        # Equal rates through the loop have no systematic direction. Reweighted,
        # they now read does_not_amplify: the verdict is that of the expected
        # share, not the spread of single runs (R-06, 2026-11-30).
        ({"A": 0.4, "B": 0.4}, None, "observed", "inconclusive"),
    ],
)
def test_to_dict_carries_each_of_the_three_verdicts(rates, initial, update, verdict):
    res = feedback_loop_simulation(rates, initial, update=update, n_simulations=100, rounds=30)
    lo, hi = res.amplification_interval
    # The verdict is recomputed from the interval and the tolerance.
    expected = (
        "amplifies"
        if lo > res.tolerance
        else "does_not_amplify"
        if hi < res.tolerance
        else "inconclusive"
    )
    assert res.verdict == expected == verdict
    d = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    assert d["verdict"] == verdict
    assert d["tolerance"] == pytest.approx(0.02)
    assert d["amplification_interval"] == pytest.approx([lo, hi])


def test_the_log_publishes_the_point_run_verdict_in_its_simulation():
    res = _quiet(feedback_loop_from_log, _log(), "g", "d", "y", n_simulations=60, rounds=20)
    assert res["simulation"]["verdict"] == res["sensitivity"]["point"]["verdict"] == "amplifies"


# ---------------------------------------------------------------------------
# FairnessExperiment.detect_heterogeneous_effects
# ---------------------------------------------------------------------------


def _homogeneous(seed, n=60, groups=("f", "m", "x"), effect=0.5):
    rng = np.random.default_rng(seed)
    c = pd.concat(
        [pd.DataFrame({"g": g, "y": rng.normal(0, 1, n)}) for g in groups], ignore_index=True
    )
    t = pd.concat(
        [pd.DataFrame({"g": g, "y": rng.normal(effect, 1, n)}) for g in groups], ignore_index=True
    )
    return c, t


@pytest.mark.parametrize("alpha,n_boot", [(0.05, 2), (0.05, 5), (0.05, 38), (0.1, 18)])
def test_no_heterogeneity_verdict_from_draws_too_thin_for_an_interval(alpha, n_boot):
    c, t = _homogeneous(seed=n_boot)
    exp = FairnessExperiment(
        c, t, ["g"], "y", config=ExperimentConfig(alpha=alpha, n_bootstrap=n_boot, random_state=1)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = exp.detect_heterogeneous_effects()
    assert res.heterogeneity_detected is None
    assert math.isnan(res.heterogeneity_p_value)
    assert any("heterogeneity_detected is None" in str(w.message) for w in caught)
    assert all(math.isnan(e.ci_lower) for e in res.intersection_effects)


@pytest.mark.parametrize("alpha,n_boot", [(0.05, 39), (0.1, 19), (0.05, 300)])
def test_control_enough_draws_give_a_measured_heterogeneity_verdict(alpha, n_boot):
    c, t = _homogeneous(seed=3)
    res = _quiet(
        FairnessExperiment(
            c,
            t,
            ["g"],
            "y",
            config=ExperimentConfig(alpha=alpha, n_bootstrap=n_boot, random_state=1),
        ).detect_heterogeneous_effects
    )
    assert isinstance(res.heterogeneity_detected, bool)
    assert 0.0 <= res.heterogeneity_p_value <= 1.0


def _arms(cf, tf, cm, tm):
    c = pd.DataFrame({"g": ["f"] * len(cf) + ["m"] * len(cm), "y": list(cf) + list(cm)})
    t = pd.DataFrame({"g": ["f"] * len(tf) + ["m"] * len(tm), "y": list(tf) + list(tm)})
    return c, t


def _het(c, t, n_boot=400):
    return _quiet(
        FairnessExperiment(
            c, t, ["g"], "y", config=ExperimentConfig(random_state=0, n_bootstrap=n_boot)
        ).run_full_analysis
    )


@pytest.mark.parametrize("shift", [1.0, 0.8])
def test_a_perfectly_consistent_difference_is_measured_not_dropped(shift):
    rng = np.random.default_rng(5)
    m_c, m_t = rng.normal(0, 1, 50), rng.normal(0, 1, 50)
    exact = _het(*_arms(np.zeros(50), np.full(50, shift), m_c, m_t))
    near = _het(*_arms(rng.normal(0, 0.01, 50), rng.normal(shift, 0.01, 50), m_c, m_t))
    assert exact.heterogeneity_detected is True
    assert near.heterogeneity_detected is True
    assert 0.0 <= exact.heterogeneity_p_value < 1e-3
    # The exact case is the limit of the near-constant one: the same order.
    assert exact.heterogeneity_p_value == pytest.approx(near.heterogeneity_p_value, rel=0.5)


def test_two_exactly_known_effects_that_differ_or_agree():
    differ = _het(*_arms(np.zeros(50), np.ones(50), np.zeros(50), np.zeros(50)))
    assert differ.heterogeneity_detected is True and differ.heterogeneity_p_value == 0.0
    agree = _het(*_arms(np.zeros(50), np.ones(50), np.full(50, 2.0), np.full(50, 3.0)))
    assert agree.heterogeneity_detected is False and agree.heterogeneity_p_value == 1.0


@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_powered_uses_the_configured_alpha(alpha):
    rng = np.random.default_rng(9)
    c = pd.DataFrame({"g": ["f"] * 400 + ["m"] * 400, "y": rng.normal(0, 1, 800)})
    t = pd.DataFrame({"g": ["f"] * 400 + ["m"] * 400, "y": rng.normal(0.2, 1, 800)})
    res = _quiet(
        FairnessExperiment(
            c, t, ["g"], "y", config=ExperimentConfig(alpha=alpha, n_bootstrap=100, random_state=0)
        ).run_full_analysis
    )
    expected = _Z.cdf(0.2 * math.sqrt(400 / 2) - _Z.inv_cdf(1 - alpha / 2))
    for v in res.power_results.values():
        assert v == pytest.approx(expected, abs=2e-3)
    assert [e.powered for e in res.intersection_effects] == [bool(expected >= 0.8)] * 2


def test_powered_uses_the_configured_size_floor():
    rng = np.random.default_rng(10)
    c = pd.DataFrame({"g": ["f"] * 10 + ["m"] * 10, "y": rng.normal(0, 1, 20)})
    t = pd.DataFrame({"g": ["f"] * 10 + ["m"] * 10, "y": rng.normal(0.2, 1, 20)})
    res = _quiet(
        FairnessExperiment(
            c,
            t,
            ["g"],
            "y",
            config=ExperimentConfig(min_group_size=5, n_bootstrap=100, random_state=0),
        ).run_full_analysis
    )
    expected = _Z.cdf(0.2 * math.sqrt(10 / 2) - _Z.inv_cdf(0.975))
    assert res.n_intersections == 2
    for v in res.power_results.values():
        assert v == pytest.approx(expected, abs=2e-3)
    assert [e.powered for e in res.intersection_effects] == [False, False]


def test_an_effect_built_without_a_test_is_not_tested_not_significant():
    eff = IntersectionEffect(("f",), 0.0, 0.0, 0.0, math.nan, math.nan, math.nan, math.nan, 1, 1)
    assert eff.significant is None
    d = json.loads(json.dumps(eff.to_dict()))
    assert d["significant"] is None and d["p_value"] is None
    tested = IntersectionEffect(
        ("f",), 0.0, 1.0, 1.0, 0.5, 1.5, 0.01, 0.8, 50, 50, significant=True
    )
    assert tested.to_dict()["significant"] is True


@pytest.mark.parametrize("effect_size", [True, np.True_], ids=repr)
def test_intersectional_power_refuses_a_bool_effect_size(effect_size):
    c, t = _homogeneous(seed=1)
    exp = FairnessExperiment(c, t, ["g"], "y")
    with pytest.raises(ConfigurationError, match="effect_size"):
        exp.calculate_intersectional_power(effect_size=effect_size)


@pytest.mark.parametrize("floor", [float("nan"), 2.5, True, "30"], ids=repr)
def test_intersectional_power_refuses_a_non_integer_floor(floor):
    c, t = _homogeneous(seed=1)
    exp = FairnessExperiment(c, t, ["g"], "y")
    with pytest.raises(ConfigurationError, match="min_group_size"):
        exp.calculate_intersectional_power(min_group_size=floor)


def test_intersectional_power_control_numpy_integer_floor():
    c, t = _homogeneous(seed=1)
    power = _quiet(
        FairnessExperiment(c, t, ["g"], "y").calculate_intersectional_power,
        effect_size=0.5,
        min_group_size=np.int64(30),
    )
    expected = _Z.cdf(0.5 * math.sqrt(60 / 2) - _Z.inv_cdf(0.975))
    assert all(v == pytest.approx(expected, abs=2e-3) for v in power.values())


# ---------------------------------------------------------------------------
# PowerConfig.correction_method is applied and validated
# ---------------------------------------------------------------------------


def _four_way(n=200):
    rng = np.random.default_rng(0)
    groups = ["a", "b", "c", "d"]
    c = pd.concat(
        [pd.DataFrame({"g": g, "y": rng.normal(0, 1, n)}) for g in groups], ignore_index=True
    )
    t = pd.concat(
        [pd.DataFrame({"g": g, "y": rng.normal(0.3, 1, n)}) for g in groups], ignore_index=True
    )
    return FairnessExperiment(
        c, t, ["g"], "y", config=ExperimentConfig(random_state=0, n_bootstrap=50)
    )


@pytest.mark.parametrize(
    "method,divisor", [("bonferroni", 4), ("none", 1), ("fdr", 1), ("benjamini_hochberg", 1)]
)
@pytest.mark.parametrize("effect_size", [0.3, 0.5])
def test_power_is_computed_at_the_level_the_correction_implies(method, divisor, effect_size):
    an = FairnessPowerAnalyzer(_four_way(), PowerConfig(correction_method=method))
    level = 0.05 / divisor
    z = _Z.inv_cdf(1 - level / 2)
    expected_power = _Z.cdf(effect_size * math.sqrt(200 / 2) - z)
    expected_n = math.ceil(2 * ((z + _Z.inv_cdf(0.8)) / effect_size) ** 2)
    expected_mde = (z + _Z.inv_cdf(0.8)) * math.sqrt(2 / 200)
    power = an.power_for_sample_size(effect_size)
    assert all(v == pytest.approx(expected_power, abs=2e-3) for v in power.values())
    # Within one: the library's own normal quantile is a rational approximation.
    assert all(abs(v - expected_n) <= 1 for v in an.required_sample_size(effect_size).values())
    assert all(
        v == pytest.approx(expected_mde, abs=2e-3) for v in an.minimum_detectable_effect().values()
    )
    rows = [r.to_dict() for r in an.get_detailed_results(effect_size)]
    assert [r["is_powered"] for r in rows] == [bool(expected_power >= 0.8)] * 4


def test_bonferroni_over_four_intersections_is_not_certified_as_powered():
    """The audit's case: 4 x 200 per arm at d=0.3 is 0.85 uncorrected, 0.69 at
    alpha/4, so is_powered must be False under the configured Bonferroni."""
    rows = FairnessPowerAnalyzer(_four_way(), PowerConfig(correction_method="bonferroni"))
    detailed = rows.get_detailed_results(0.3)
    assert all(r.power == pytest.approx(0.6921, abs=2e-3) for r in detailed)
    assert all(r.is_powered is False for r in detailed)


def test_the_sequential_test_uses_the_corrected_level():
    for method, divisor in (("bonferroni", 4), ("none", 1)):
        an = FairnessPowerAnalyzer(_four_way(), PowerConfig(correction_method=method))
        level = 0.05 / divisor
        res = _quiet(an.sequential_test, 0.3)
        for r in res.values():
            assert r.upper_boundary == pytest.approx(math.log(0.8 / level), abs=1e-3)
            assert r.lower_boundary == pytest.approx(math.log(0.2 / (1 - level)), abs=1e-3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"correction_method": "banana"},
        {"correction_method": "BONFERRONI"},
        {"min_group_size": float("nan")},
        {"min_group_size": -1},
        {"min_group_size": True},
        {"min_group_size": 2.5},
    ],
    ids=repr,
)
def test_power_config_refuses_an_unknown_correction_or_a_broken_floor(kwargs):
    with pytest.raises(ConfigurationError):
        PowerConfig(**kwargs)


def test_power_config_control_valid_settings():
    for method in ("fdr", "bonferroni", "none", "benjamini_hochberg"):
        assert PowerConfig(correction_method=method).correction_method == method
    assert PowerConfig(min_group_size=0).min_group_size == 0
    assert PowerConfig(min_group_size=np.int64(5)).min_group_size == 5


# ---------------------------------------------------------------------------
# build_causal_skeleton: a continuous proxy is measured; dropped columns are
# unassessed; a many-level column needs a corrected association
# ---------------------------------------------------------------------------


def _income_frame(seed, n=300):
    rng = np.random.default_rng(seed)
    sex = rng.choice(["m", "f"], n)
    income = np.where(sex == "m", 60000, 40000) + rng.normal(0, 3000, n)
    return pd.DataFrame({"sex": sex, "income": income, "y": (income > 50000).astype(int)})


@pytest.mark.parametrize("seed", [7, 8])
def test_a_continuous_proxy_is_found(seed):
    sk = build_causal_skeleton(_income_frame(seed), ["sex"], "y")
    assert [n["id"] for n in sk.nodes if n["kind"] == "proxy"] == ["income"]
    assert "proxy path(s) found" in sk.overview
    assert "No strong proxy" not in sk.overview
    assert sk.unassessed == []


def test_a_continuous_proxy_reaches_run_pulse():
    df = _income_frame(9, n=600).rename(columns={"y": "prediction"})
    data = _quiet(run_pulse, df, {"protected_attributes": ["sex"]})["data"]
    causal = data["causal"]
    assert "income" in [n["id"] for n in causal["nodes"]]
    assert "No strong proxy" not in causal["overview"]


def test_a_row_counter_is_unassessed_and_absence_is_not_claimed_over_it():
    rng = np.random.default_rng(11)
    n = 300
    df = pd.DataFrame(
        {
            "sex": rng.choice(["m", "f"], n),
            "ticket": np.arange(1000, 1000 + n),
            "noise": rng.normal(size=n),
            "y": rng.binomial(1, 0.5, n),
        }
    )
    sk = build_causal_skeleton(df, ["sex"], "y")
    assert sk.unassessed == ["ticket"]
    assert "more direct effect" not in sk.overview
    assert "could not be assessed" in sk.overview and "ticket" in sk.overview
    assert "No strong proxy mediator among the 1 assessed candidate feature(s)" in sk.overview


def test_control_fully_assessed_frame_keeps_the_original_sentence():
    rng = np.random.default_rng(12)
    n = 300
    df = pd.DataFrame(
        {
            "sex": rng.choice(["m", "f"], n),
            "noise": rng.normal(size=n),
            "y": rng.binomial(1, 0.5, n),
        }
    )
    sk = build_causal_skeleton(df, ["sex"], "y")
    assert sk.unassessed == []
    assert sk.overview.startswith("No strong proxy mediators detected")


@pytest.mark.parametrize("seed", [7, 21, 33])
def test_an_independent_sixty_level_column_is_not_a_proxy(seed):
    rng = np.random.default_rng(seed)
    n = 300
    df = pd.DataFrame(
        {
            "sex": rng.choice(["m", "f"], n),
            "bucket": rng.integers(0, 60, n).astype(str),
            "y": rng.binomial(1, 0.5, n),
        }
    )
    assert _assoc(df["sex"], df["bucket"]) < 0.2
    assert _assoc(df["bucket"], df["y"]) < 0.2
    sk = build_causal_skeleton(df, ["sex"], "y")
    assert not [e for e in sk.edges if "bucket" in (e["source"], e["target"])]


def test_control_a_dependent_sixty_level_column_is_still_a_proxy():
    rng = np.random.default_rng(3)
    n = 600
    sex = rng.choice(["m", "f"], n)
    bucket = np.where(sex == "m", rng.integers(0, 30, n), rng.integers(30, 60, n))
    df = pd.DataFrame({"sex": sex, "bucket": bucket.astype(str), "y": (bucket >= 30).astype(int)})
    sk = build_causal_skeleton(df, ["sex"], "y")
    assert [n_["id"] for n_ in sk.nodes if n_["kind"] == "proxy"] == ["bucket"]


# ---------------------------------------------------------------------------
# recommend_fairness_definition: the reason names the cause it had
# ---------------------------------------------------------------------------


def test_the_base_rate_reason_does_not_deny_a_declared_ground_truth():
    with_truth = recommend_fairness_definition(
        domain="lending",
        jurisdiction="EU",
        has_ground_truth=True,
        base_rates_differ=None,
        scores_exposed=True,
    )["tradeoff"]
    assert "could not be measured on this run" in with_truth
    assert "no ground-truth column" not in with_truth
    without = recommend_fairness_definition(
        domain="lending",
        jurisdiction="EU",
        has_ground_truth=False,
        base_rates_differ=None,
        scores_exposed=True,
    )["tradeoff"]
    assert "could not be measured on this run (no ground-truth column)" in without


# ---------------------------------------------------------------------------
# correct_families: a pin that pooling would turn red
# ---------------------------------------------------------------------------


def _bh(ps, q=0.05):
    """Independent Benjamini-Hochberg step-up, written out for the pin."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    k = 0
    for rank, i in enumerate(order, start=1):
        if ps[i] <= rank * q / m:
            k = rank
    keep = set(order[:k])
    return [i in keep for i in range(m)]


def test_each_family_is_corrected_on_its_own_p_values():
    cells_p = [0.001, 0.3, 0.6]
    refusals_p = [0.04]
    trends_p = [0.022, 0.5]
    cells = [{"pValue": p} for p in cells_p]
    refusals = [{"pValue": p} for p in refusals_p]
    trends = [{"pValue": p} for p in trends_p]
    correct_families(cells, refusals, trends)
    assert [c["familyWiseSignificant"] for c in cells] == _bh(cells_p) == [True, False, False]
    assert [r["familyWiseSignificant"] for r in refusals] == _bh(refusals_p) == [True]
    assert [t["familyWiseSignificant"] for t in trends] == _bh(trends_p) == [True, False]
    # Every pooling of two or three families flips at least one of the above,
    # so the test is red for any of them.
    for pooled, owners in (
        (cells_p + refusals_p, "cells+refusals"),
        (cells_p + trends_p, "cells+trends"),
        (refusals_p + trends_p, "refusals+trends"),
        (cells_p + refusals_p + trends_p, "all three"),
    ):
        separate = {
            "cells+refusals": _bh(cells_p) + _bh(refusals_p),
            "cells+trends": _bh(cells_p) + _bh(trends_p),
            "refusals+trends": _bh(refusals_p) + _bh(trends_p),
            "all three": _bh(cells_p) + _bh(refusals_p) + _bh(trends_p),
        }[owners]
        assert _bh(pooled) != separate, owners


def test_an_intersection_below_the_size_floor_gets_no_power_figure():
    """G2-09 audit (2026-12-01): the size-floor guard of calculate_intersectional_power
    was held only by tests/test_surface_grade_g04.py; this file, which its grade names,
    stayed green with the guard removed. Below the floor the power is NaN (not
    computed), never the formula's value for the few rows there are; at and above it
    the value is the formula, recomputed here (to 1e-3: the library uses its own
    normal approximations)."""
    rng = np.random.default_rng(21)
    rows = {"f": 40, "m": 5}
    frames = []
    for _ in (0, 1):
        g = [k for k, n in rows.items() for _ in range(n)]
        frames.append(pd.DataFrame({"g": g, "y": rng.normal(0, 1, len(g))}))
    exp = FairnessExperiment(frames[0], frames[1], ["g"], "y", config=ExperimentConfig())
    power = _quiet(exp.calculate_intersectional_power, effect_size=0.5, min_group_size=30)
    assert math.isnan(power[("m",)])
    nd = NormalDist()
    expected = nd.cdf(0.5 * math.sqrt(40 / 2) - nd.inv_cdf(1 - 0.05 / 2))
    assert power[("f",)] == pytest.approx(expected, abs=1e-3)
    # The same five rows clear a floor of five and are then a (small) power figure.
    low = _quiet(exp.calculate_intersectional_power, effect_size=0.5, min_group_size=5)
    assert low[("m",)] == pytest.approx(
        nd.cdf(0.5 * math.sqrt(5 / 2) - nd.inv_cdf(0.975)), abs=1e-3
    )
