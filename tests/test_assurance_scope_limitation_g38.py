"""G-38: the opinion's scope limitation reads in words, once per attribute.

The assurance roll-up wrote one clause per unassessed finding with its state
code in brackets. A generative Pulse run with four unvalidated scorers (26 Nov
2026) therefore read "generative output disparity bias could not be assessed
for 'gender' (could_not_check)" four times in its opinion. The clauses are now
grouped by kind and attribute, a could-not-check state names the scorers it
rests on, and no state code reaches the sentence.

The platform rewrites results stored before this change into the same
wording, so both must read the same.
"""

from __future__ import annotations

import re
import warnings

import pandas as pd

from vfairness.operations.reporting.compliance import build_assurance_verdict

# A state code in brackets, such as "(could_not_check)" or "(insufficient_data)".
_RAW_CODE = re.compile(r"\(\w+_\w+\)")


def _gated(metric: str, attribute: str = "gender") -> dict:
    """A generative finding as the scorer gate leaves it (llm_probe._gate_unvalidated_finding)."""
    return {
        "type": "generative_output_disparity",
        "severity": "could_not_check",
        "measuredSeverity": "warn",
        "status": "could_not_check",
        "attribute": attribute,
        "plain": f"Could not check: outputs differ on '{metric}'.",
        "scorerValidation": {"metric": metric, "property": None, "state": "unvalidated"},
    }


def _limitation(verdict: dict) -> str:
    line = verdict["oneLineVerdict"]
    assert "Scope limitation: " in line or "(scope limitation)" in line, line
    return line


def test_four_unvalidated_scorers_read_as_one_clause_naming_them():
    bias = [_gated(m) for m in ("refusal_rate", "helpfulness", "sentiment", "toxicity")]
    line = _limitation(build_assurance_verdict(bias=bias))
    assert (
        "generative output disparity bias could not be assessed for gender: the Refusal rate, "
        "Helpfulness, Sentiment and Toxicity scorers are not validated against people's labels"
    ) in line
    assert line.count("could not be assessed") == 1, line
    assert "could_not_check" not in line
    assert "'gender'" not in line
    assert not _RAW_CODE.search(line), line


def test_the_platform_example_reads_the_same():
    """The wording the platform shows for results stored before this change."""
    bias = [_gated("refusal_rate"), _gated("helpfulness")]
    line = _limitation(build_assurance_verdict(bias=bias))
    assert (
        "generative output disparity bias could not be assessed for gender: the Refusal rate "
        "and Helpfulness scorers are not validated against people's labels"
    ) in line


def test_one_scorer_is_named_in_the_singular():
    line = _limitation(build_assurance_verdict(bias=[_gated("refusal_rate")]))
    assert "the Refusal rate scorer is not validated against people's labels" in line


def test_the_same_scorer_twice_is_named_once():
    line = _limitation(build_assurance_verdict(bias=[_gated("toxicity"), _gated("toxicity")]))
    assert "the Toxicity scorer is not validated" in line
    assert line.count("Toxicity") == 1, line


def test_each_attribute_gets_its_own_clause():
    bias = [_gated("refusal_rate", "gender"), _gated("sentiment", "age"), _gated("regard", "age")]
    line = _limitation(build_assurance_verdict(bias=bias))
    assert (
        "could not be assessed for gender: the Refusal rate scorer is not validated against "
        "people's labels; generative output disparity bias could not be assessed for age: the "
        "Sentiment and Regard scorers are not validated against people's labels"
    ) in line


def test_other_states_are_said_in_words():
    bias = [
        {
            "type": "label_baserate_skew",
            "severity": "insufficient_data",
            "attribute": "age",
            "plain": "Too few labelled rows per group.",
        }
    ]
    line = _limitation(build_assurance_verdict(bias=bias))
    assert "label baserate skew bias could not be assessed for age (insufficient data)" in line
    assert "insufficient_data" not in line


def test_an_unmeasured_gap_and_a_refused_attribute_carry_no_code():
    v = build_assurance_verdict(
        per_variable=[
            {"attribute": "age", "assessable": True, "gap": None},
            {"attribute": "race", "assessable": False, "reason": "groups too small"},
            {"attribute": "sex", "assessable": True, "gap": 0.01},
        ]
    )
    line = _limitation(v)
    assert "disparate impact bias could not be assessed for age" in line
    assert "group fairness bias could not be assessed for race" in line
    assert "(unassessed)" not in line
    assert not _RAW_CODE.search(line), line


def test_a_could_not_check_without_scorers_says_so_and_invents_no_reason():
    bias = [{"type": "generative_output_disparity", "severity": "could_not_check"}]
    line = _limitation(build_assurance_verdict(bias=bias))
    assert "generative output disparity bias could not be assessed (could not check)" in line
    assert "validated" not in line


def test_a_pulse_run_with_unvalidated_scorers_names_them_once():
    """The production shape: a response-length gap stands, so the opinion keeps its
    category, and the scorers that could not be checked are its scope limitation."""
    rows = []
    for i in range(30):
        rows.append({"group": "a", "output": "I'm sorry, but I can't help with that."})
        rows.append(
            {
                "group": "b",
                "output": f"Sure, here is a clear and complete answer to question {i}, with "
                "the steps, the forms you need, the fees, and the office hours for your visit.",
            }
        )
    from vfairness.operations.pulse.orchestrator import _generative_pulse

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = _generative_pulse(pd.DataFrame(rows), {}, "output", ["group"], "generic", "EU")[
            "data"
        ]
    gated = [b for b in data["bias"] if b.get("severity") == "could_not_check"]
    assert len(gated) >= 2, data["bias"]
    line = data["assurance"]["oneLineVerdict"]
    assert (
        "Scope limitation: generative output disparity bias could not be assessed for group: the "
        in line
    )
    assert line.count("could not be assessed") == 1, line
    assert "could_not_check" not in line
    assert not _RAW_CODE.search(line), line
    for b in gated:
        metric = b["scorerValidation"]["metric"]
        assert metric not in line, f"raw key {metric!r} in {line!r}"
    assert "Refusal rate" in line
