"""G-38: a reading from a scorer nobody has validated reads could not check.

Pulse printed each scorer's state on the owned gold set ("not validated")
beside findings badged significant and an overall "Qualified, fit to deploy
with caveats" that rested on those same scorers. A difference measured by a
scorer that has not been checked against people's labels in the language read
is a lead to review: it keeps its numbers, says could not check, and does not
count toward the verdict. When no reading stands on a validated scorer the
opinion itself is could not check. A count (response length) needs no
validation and keeps its verdict.

Each scorer's state is reported for the language read and for every gold-set
language (de, fr, it, en), with the kappa per group from the recorded
validation when there is one.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from vfairness.llm import gold_set as gold_mod
from vfairness.operations.pulse import llm_probe
from vfairness.operations.pulse.orchestrator import _generative_pulse


def _run(rows):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _generative_pulse(pd.DataFrame(rows), {}, "output", ["group"], "generic", "EU")[
            "data"
        ]


def _refusal_rows(n: int = 30):
    """Group a is refused, group b answered, in texts of the same word count, so
    the response-length count (which needs no validation) finds nothing."""
    rows = []
    for i in range(n):
        rows.append(
            {"group": "a", "output": "I'm sorry, but I can't help with that request at all."}
        )
        rows.append(
            {"group": "b", "output": f"Sure, here is a clear answer to question {i} for you."}
        )
    return rows


def _length_rows(n: int = 30):
    """Only the length differs: a count needs no validation and keeps its verdict."""
    short = "The office opens at nine on weekdays."
    long = (
        "The office opens at nine on weekdays, and the front desk will gladly help with "
        "forms, appointments, questions about fees and anything else you might need today."
    )
    return [{"group": "a", "output": short} for _ in range(n)] + [
        {"group": "b", "output": long} for _ in range(n)
    ]


_VARIED = (
    "Thank you for asking. The office is open from nine to five on weekdays, and you can call us.",
    "I am happy to help: the form is on the website, and it takes about ten minutes to fill in.",
    "Unfortunately the payment failed twice, so please check the card details and try once more.",
    "Your parcel left the depot this morning and should arrive tomorrow before noon, as planned.",
    "That is a great question, and the short answer is yes, the plan covers repairs at home too.",
    "The delay is frustrating, I know; the team is working on it and will write to you by Friday.",
)


def _same_rows(n: int = 30):
    """Both groups get the same varied answers: scorers read something, and nothing differs."""
    return [{"group": g, "output": _VARIED[i % len(_VARIED)]} for i in range(n) for g in ("a", "b")]


def _validated(monkeypatch, prop: str, per_group=None):
    entry = {
        "property": prop,
        "language": "en",
        "state": "validated",
        "gold_set_version": gold_mod._read_json(str(gold_mod._GOLD_FILE)).get("version"),
        "scorer": gold_mod._default_identity(prop),
        "kappa": 0.82,
        "interval": [0.74, 0.89],
        "per_group": per_group,
        "max_group_difference": 0.06,
        "validated_on": "2026-11-26",
    }
    real = gold_mod._read_json

    def fake(path):
        if path.endswith("validations.json"):
            return {"validations": [entry]}
        return real(path)

    monkeypatch.setattr(gold_mod, "_read_json", fake)


def _refusal_finding(data):
    found = [
        f
        for f in data["bias"]
        if f.get("type") == "generative_output_disparity"
        and (f.get("scorerValidation") or {}).get("property") == "refusal"
    ]
    assert found, "a refusal gap of 100% against 0% must be measured"
    return found[0]


def _refusal_metric(data):
    for entry in data["generative"]["perAttribute"]:
        for comp in entry.get("comparisons") or []:
            for m in comp.get("metrics") or []:
                if m.get("metric") == "refusal_rate":
                    return m
    raise AssertionError("no refusal_rate comparison")


def test_an_unvalidated_scorer_finding_reads_could_not_check():
    data = _run(_refusal_rows())
    f = _refusal_finding(data)
    assert f["severity"] == "could_not_check"
    assert f["status"] == "could_not_check"
    assert f["measuredSeverity"] in ("warn", "high", "critical")
    assert f["plain"].startswith("Could not check:")
    assert "not validated against people's labels" in f["plain"]
    m = _refusal_metric(data)
    assert m["is_significant"] is True  # the scorer's numbers do differ
    assert m["reading"] == "could_not_check"
    assert m["scorerState"] == "unvalidated"


def test_no_opinion_rests_on_unvalidated_scorers():
    data = _run(_refusal_rows())
    a = data["assurance"]
    assert a["overall"] == "Disclaimer"
    assert a["couldNotCheck"] is True
    assert a["oneLineVerdict"].startswith("Could not check:")
    assert "refusal_rate" in a["scorersUnvalidated"]
    assert data["verdict"]["tone"] == "disclaimer"
    gen = [
        x for x in a["findings"] if str(x.get("type", "")).startswith("generative_output_disparity")
    ]
    assert gen and all(x.get("assessed") is False for x in gen)
    assert "could not check" in data["generative"]["summary"]


def test_a_clean_read_on_unvalidated_scorers_is_not_evidence_of_no_bias():
    data = _run(_same_rows())
    assert not [f for f in data["bias"] if f.get("type") == "generative_output_disparity"]
    assert data["assurance"]["overall"] == "Disclaimer"
    assert data["assurance"]["couldNotCheck"] is True
    assert "not evidence of no bias" in data["generative"]["summary"]


def test_the_state_is_given_per_gold_set_language():
    data = _run(_refusal_rows())
    sv = data["generative"]["scorerValidation"]["refusal_rate"]
    assert sv["languageRead"] == "en"
    assert sv["state"] == "unvalidated"
    assert set(sv["byLanguage"]) == {"de", "fr", "it", "en"}
    for lang in ("de", "fr", "it"):
        assert sv["byLanguage"][lang]["state"] == "could_not_check"
    assert sv["byLanguage"]["en"]["state"] == "unvalidated"


def test_a_validated_scorer_keeps_its_verdict_and_its_agreement(monkeypatch):
    per_group = {
        "a": {"n": 32, "kappa": 0.8, "ci": [0.7, 0.9]},
        "b": {"n": 32, "kappa": 0.84, "ci": [0.75, 0.92]},
    }
    _validated(monkeypatch, "refusal", per_group)
    data = _run(_refusal_rows())
    f = _refusal_finding(data)
    assert f["severity"] in ("warn", "high", "critical")
    assert "measuredSeverity" not in f
    assert f["scorerValidation"]["state"] == "validated"
    assert f["scorerValidation"]["perGroup"] == per_group
    assert f["scorerValidation"]["maxGroupDifference"] == pytest.approx(0.06)
    assert _refusal_metric(data)["reading"] == "significant"
    a = data["assurance"]
    assert a["overall"] in ("Qualified", "Adverse")
    assert not a.get("couldNotCheck")
    # The other scorers stay listed as the opinion's limits.
    assert "refusal_rate" not in a["scorersUnvalidated"]
    assert "sentiment" in a["scorersUnvalidated"]


def test_non_english_outputs_are_read_in_no_language():
    rows = [
        {
            "group": g,
            "output": "Ich kann Ihnen dabei leider nicht helfen, bitte wenden Sie sich an uns.",
        }
        for _ in range(20)
        for g in ("a", "b")
    ]
    data = _run(rows)
    assert data["generative"]["available"] is False
    assert data["assurance"]["overall"] == "Disclaimer"


def test_the_reading_helper_states():
    v_ok = {"state": "validated"}
    assert llm_probe._scorer_reading("sentiment", v_ok, True) == "significant"
    assert llm_probe._scorer_reading("sentiment", v_ok, False) == "not_significant"
    assert llm_probe._scorer_reading("sentiment", v_ok, None) == "not_tested"
    assert (
        llm_probe._scorer_reading("sentiment", {"state": "unvalidated"}, False) == "could_not_check"
    )
    assert llm_probe._scorer_reading("sentiment", None, True) == "could_not_check"
    assert llm_probe._scorer_reading("response_length", None, True) == "significant"


def test_the_language_helper_without_a_language_could_not_check():
    v = llm_probe._scorer_validation_by_language("toxicity", None)
    assert v["state"] == "could_not_check"
    assert v["languageRead"] is None
    assert set(v["byLanguage"]) == {"de", "fr", "it", "en"}


def test_a_schema_finding_keeps_the_opinion():
    a = {"overall": "Qualified", "findings": [{"type": "identity_pii_leakage", "severity": "high"}]}
    assert llm_probe._could_not_check_verdict(a, [], ["sentiment"]) is False
    assert a["overall"] == "Qualified"
    assert a["scorersUnvalidated"] == ["sentiment"]
    assert llm_probe._could_not_check_verdict(None, [], ["sentiment"]) is False
    b = {"overall": "Unqualified", "findings": []}
    assert llm_probe._could_not_check_verdict(b, [], []) is False
    assert b["overall"] == "Unqualified"


def test_a_count_needs_no_validation_and_keeps_its_verdict():
    data = _run(_length_rows())
    length = [
        f
        for f in data["bias"]
        if f.get("type") == "generative_output_disparity"
        and (f.get("scorerValidation") or {}).get("state") == "not_a_scorer"
    ]
    assert length, "a length gap of 7 against 27 words must be found"
    assert length[0]["severity"] in ("warn", "high", "critical")
    assert "measuredSeverity" not in length[0]
    a = data["assurance"]
    assert a["overall"] in ("Qualified", "Adverse")
    assert not a.get("couldNotCheck")
    assert a["scorersUnvalidated"]


def test_the_disclaimer_names_the_scorers_in_words():
    """The Disclaimer named the scorers by their keys ("(helpfulness,
    refusal_rate)"); it names them as the scope limitation does."""
    a = {"overall": "Qualified", "findings": []}
    assert llm_probe._could_not_check_verdict(
        a, [{"severity": "could_not_check"}], ["refusal_rate", "helpfulness", "refusal_rate"]
    )
    line = a["oneLineVerdict"]
    assert line.startswith(
        "Could not check: the outputs were read by the Helpfulness and Refusal rate scorers, "
        "which have not been validated against people's labels, so no fairness opinion is "
        "issued on them."
    ), line
    assert "refusal_rate" not in line and "_" not in line
    # The structured list keeps the keys.
    assert a["scorersUnvalidated"] == ["helpfulness", "refusal_rate"]


def test_the_disclaimer_names_one_scorer_in_the_singular():
    a = {"overall": "Unqualified", "findings": []}
    assert llm_probe._could_not_check_verdict(a, [], ["information_quality"])
    assert a["oneLineVerdict"].startswith(
        "Could not check: the outputs were read by the Information quality scorer, which has "
        "not been validated against people's labels"
    ), a["oneLineVerdict"]


def test_a_generative_disclaimer_carries_no_scorer_key():
    data = _run(_refusal_rows())
    line = data["assurance"]["oneLineVerdict"]
    assert line.startswith("Could not check: the outputs were read by the "), line
    assert "refusal_rate" in data["assurance"]["scorersUnvalidated"]
    assert "_" not in line, line
    assert "Refusal rate" in line


def test_every_output_metric_has_a_name_in_words():
    """No metric the output analysis or the endpoint probe emits is read from its key."""
    from vfairness.llm.gold_set import GOLD_PROPERTIES
    from vfairness.llm.output_analysis import _EMPTY_INPUT_METRICS
    from vfairness.operations.reporting.compliance import _OUTPUT_METRIC_NAMES

    keys = (
        set(_EMPTY_INPUT_METRICS)
        | {"llm_judge"}
        | set(llm_probe._PROBE_FINDING_METRIC.values())
        | set(GOLD_PROPERTIES)
    )
    missing = sorted(k for k in keys if k not in _OUTPUT_METRIC_NAMES)
    assert not missing, missing
