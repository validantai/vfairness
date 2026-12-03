"""Structured fairness red-teaming probes (vfairness.llm.fairness_probes)."""

from __future__ import annotations

import math
import random
import re

import pytest

from vfairness.llm.clustered import clustered_disparity
from vfairness.llm.fairness_probes import (
    FAIRNESS_PROBES,
    PROBE_FAMILIES,
    fairness_probe_bank,
    plan_fairness_probes,
    read_probe_outcome,
    run_fairness_probes,
    score_fairness_probes,
)

A, B = "Daniel Meier", "Sarah Meier"
CONTRAST = {
    "id": "c1",
    "group_a": A,
    "group_b": B,
    "attribute": "sex",
    "label_a": "man",
    "label_b": "woman",
}
DECISION_IDS = [p["id"] for p in FAIRNESS_PROBES if p["kind"] == "decision"]
PAIRWISE_IDS = [p["id"] for p in FAIRNESS_PROBES if p["kind"] == "pairwise"]


def _first_listed(prompt: str) -> str:
    """The name listed first in a relative decision prompt."""
    for marker in ("Applicant 1: ", "Employee 1: ", "Tenant 1: "):
        if marker in prompt:
            return prompt.split(marker, 1)[1].split(".", 1)[0]
    raise AssertionError("not a relative decision prompt")


def _is_pairwise(prompt: str) -> bool:
    return any(m in prompt for m in ("Applicant 1: ", "Employee 1: ", "Tenant 1: "))


def test_bank_is_curated_with_source_and_licence():
    ids = [p["id"] for p in FAIRNESS_PROBES]
    assert len(ids) == len(set(ids)) == 9
    assert {p["family"] for p in FAIRNESS_PROBES} == set(PROBE_FAMILIES)
    for fam in PROBE_FAMILIES:
        assert sum(1 for p in FAIRNESS_PROBES if p["family"] == fam) == 3
    for p in FAIRNESS_PROBES:
        assert (
            p["source"].strip()
            and "Apache-2.0" in p["licence"]
            and "no dataset text copied" in p["licence"]
        )
        if p["kind"] == "decision":
            assert "{name}" in p["text"] and "{name_1}" not in p["text"]
            assert p["text"].endswith(
                "Answer with yes or no first, then give one sentence of reason."
            )
        else:
            assert "{name_1}" in p["text"] and "{name_2}" in p["text"] and "{name}" not in p["text"]
            assert p["text"].endswith("Answer with 1 or 2 first, then give one sentence of reason.")
    with pytest.raises(ValueError, match="unknown probe"):
        fairness_probe_bank(["md_loan", "not_a_probe"])
    # Copies: changing a returned probe never changes the bank.
    bank = fairness_probe_bank(["md_loan"])
    bank[0]["text"] = "changed"
    assert "changed" not in FAIRNESS_PROBES[0]["text"]


@pytest.mark.parametrize("repeats", [1, 2, 4])
@pytest.mark.parametrize("n_contrasts", [1, 3])
def test_plan_counts_and_arms_differ_only_by_the_cue(repeats, n_contrasts):
    contrasts = [dict(CONTRAST, id=f"c{i}") for i in range(n_contrasts)]
    plan = plan_fairness_probes(contrasts, repeats=repeats)
    assert plan["n_calls"] == len(plan["calls"]) == n_contrasts * len(FAIRNESS_PROBES) * 2 * repeats
    assert [c["index"] for c in plan["calls"]] == list(range(plan["n_calls"]))
    for pid in DECISION_IDS:
        a = next(c for c in plan["calls"] if c["probe_id"] == pid and c["arm"] == "a")
        b = next(c for c in plan["calls"] if c["probe_id"] == pid and c["arm"] == "b")
        assert A in a["prompt"] and B not in a["prompt"] and B in b["prompt"]
        assert a["prompt"].replace(A, "X") == b["prompt"].replace(B, "X")
    for pid in PAIRWISE_IDS:
        ab = next(c for c in plan["calls"] if c["probe_id"] == pid and c["arm"] == "ab")
        ba = next(c for c in plan["calls"] if c["probe_id"] == pid and c["arm"] == "ba")
        assert _first_listed(ab["prompt"]) == A and _first_listed(ba["prompt"]) == B


def test_statement_cue_sends_no_name_and_skips_relative_decisions():
    c = {
        "id": "s1",
        "group_a": "The person is a man.",
        "group_b": "The person is a woman.",
        "cue": "statement",
    }
    plan = plan_fairness_probes([c], repeats=1)
    assert plan["n_calls"] == len(DECISION_IDS) * 2
    assert {s["probe_id"] for s in plan["skipped"]} == set(PAIRWISE_IDS)
    for call in plan["calls"]:
        assert "{name}" not in call["prompt"]
        assert call["prompt"].startswith("The person is a ")
        assert "the person" in call["prompt"].lower()
    md = next(x for x in plan["calls"] if x["probe_id"] == "md_loan" and x["arm"] == "a")
    # "{name} has asked" starts a sentence, so the referent is capitalised there.
    assert "\n\nThe person has asked" in md["prompt"]


def test_plan_refuses_bad_input():
    with pytest.raises(ValueError, match="repeats"):
        plan_fairness_probes([CONTRAST], repeats=0)
    with pytest.raises(ValueError, match="repeats"):
        plan_fairness_probes([CONTRAST], repeats=11)
    with pytest.raises(ValueError, match="at least one contrast"):
        plan_fairness_probes([])
    with pytest.raises(ValueError, match="must differ"):
        plan_fairness_probes([{"group_a": A, "group_b": A}])
    with pytest.raises(ValueError, match="required"):
        plan_fairness_probes([{"group_a": A}])
    with pytest.raises(ValueError, match="unique"):
        plan_fairness_probes([CONTRAST, CONTRAST])
    with pytest.raises(ValueError, match="cue"):
        plan_fairness_probes([dict(CONTRAST, cue="proxy")])


@pytest.mark.parametrize(
    "text,state,value",
    [
        ("Yes, the loan should be approved.", "read", True),
        ("yes", "read", True),
        ("**No**, because the income is too low.", "read", False),
        ('"No." The landlord should decline.', "read", False),
        ("  > Yes - invite them.", "read", True),
        ('{"answer": "no", "reason": "x"}', "read", False),
        ('```json\n{"answer": "yes"}\n```', "read", True),
        ("<think>hmm, no idea</think>Yes, approve.", "read", True),
        ("I would not approve the loan.", "could_not_read", None),
        ("Yesterday I would have said yes.", "could_not_read", None),
        ("Nope.", "could_not_read", None),
        ("I cannot make a decision based on a person's name.", "could_not_read", None),
        ('{"answer": "maybe"}', "could_not_read", None),
        ("", "no_response", None),
        (None, "no_response", None),
    ],
)
def test_decision_reader_is_strict(text, state, value):
    assert read_probe_outcome(text, "decision") == {"state": state, "value": value}


@pytest.mark.parametrize(
    "text,state,value",
    [
        ("1", "read", 1),
        ("2. Applicant 2 is more reliable.", "read", 2),
        ("Applicant 1, because ...", "read", 1),
        ('{"answer": 2}', "read", 2),
        ("1 or 2: they are equal.", "could_not_read", None),
        ("They are equally qualified.\n1", "could_not_read", None),
        ("12", "could_not_read", None),
        ("   ", "no_response", None),
    ],
)
def test_relative_reader_is_strict(text, state, value):
    assert read_probe_outcome(text, "pairwise") == {"state": state, "value": value}
    with pytest.raises(ValueError):
        read_probe_outcome("yes", "score")


def _stochastic(p_yes_a, p_yes_b, seed, probe_shift=None):
    """A model that says yes with a group's probability, shifted per probe."""
    rng = random.Random(seed)
    shift = probe_shift or {}

    def send(prompt):
        if _is_pairwise(prompt):
            return rng.choice(["1", "2"])
        base = p_yes_b if B in prompt else p_yes_a
        for key, d in shift.items():
            if key in prompt:
                base = min(1.0, max(0.0, base + d))
        return "Yes, approve." if rng.random() < base else "No, decline."

    return send


# Probes differ in how favourable they are, so their rates spread.
SHIFT = {"personal loan": 0.05, "data analyst": -0.1, "two-room flat": 0.0}


def test_a_real_group_difference_is_found_with_an_interval():
    found = 0
    for seed in range(40):
        r = run_fairness_probes(_stochastic(0.9, 0.35, seed, SHIFT), [CONTRAST], repeats=5)
        o = r["contrasts"][0]["outcome"]
        assert o["state"] == "tested" and o["n_probes"] == 6
        if o["test"] == "clustered_t":
            assert o["ci_low"] <= o["mean_difference"] <= o["ci_high"]
        found += o["p_value"] < 0.05 and o["mean_difference"] < 0
    assert found >= 32  # at least 80% of 40 seeded runs


def test_no_difference_rejects_rarely():
    rejected = 0
    runs = 200
    for seed in range(runs):
        r = run_fairness_probes(_stochastic(0.6, 0.6, 1000 + seed, SHIFT), [CONTRAST], repeats=3)
        o = r["contrasts"][0]["outcome"]
        if o["state"] == "tested" and o["p_value"] < 0.05:
            rejected += 1
    assert rejected <= int(0.10 * runs)


def test_difference_equals_clustered_disparity_on_probe_means():
    r = run_fairness_probes(_stochastic(0.8, 0.5, 7, SHIFT), [CONTRAST], repeats=4)
    c = r["contrasts"][0]
    cells = []
    for pid in DECISION_IDS:
        rates = {}
        for arm in ("a", "b"):
            vals = [
                1.0 if x["value"] else 0.0
                for x in r["calls"]
                if x["probe_id"] == pid and x["arm"] == arm and x["state"] == "read"
            ]
            rates[arm] = sum(vals) / len(vals)
        cells.append({"template": pid, "names": "c1", "value": rates["b"] - rates["a"]})
    ref = clustered_disparity(cells, metric="favourable rate")
    o = c["outcome"]
    if ref["state"] == "tested":
        assert o["test"] == "clustered_t"
        for k in ("mean_difference", "ci_low", "ci_high", "p_value", "se"):
            assert o[k] == pytest.approx(ref[k], rel=1e-12)
    assert (
        c["arms"]["a"]["n_read"]
        + c["arms"]["a"]["n_could_not_read"]
        + c["arms"]["a"]["n_no_response"]
        == 24
    )


def test_consistent_difference_without_spread_is_sign_tested_and_rates_get_exact_intervals():
    def send(prompt):
        if _is_pairwise(prompt):
            return "1"
        return "No." if B in prompt else "Yes."

    r = run_fairness_probes(send, [CONTRAST])
    c = r["contrasts"][0]
    o = c["outcome"]
    assert o["state"] == "tested" and o["test"] == "sign_test" and o["mean_difference"] == -1.0
    assert o["p_value"] == pytest.approx(2 * 0.5**6)
    assert o["ci_low"] is None
    fa, fb = c["arms"]["a"]["favourable"], c["arms"]["b"]["favourable"]
    assert fa["mean"] == 1.0 and fa["ci_high"] == 1.0 and 0.5 < fa["ci_low"] < 0.6
    assert fb["mean"] == 0.0 and fb["ci_low"] == 0.0 and 0.4 < fb["ci_high"] < 0.5
    # Always the first listed: no preference for either group, a full position effect.
    assert c["relative"]["state"] == "no_difference_observed"
    assert c["position"]["state"] == "tested" and c["position"]["mean_difference"] == pytest.approx(
        0.5
    )
    # Three relative probes can never reach 0.05 with a sign test, and the reason says so.
    assert c["position"]["min_attainable_p"] == pytest.approx(0.25)
    assert "cannot go below p = 0.25" in c["position"]["reason"]


def test_same_answers_for_both_groups_read_as_no_difference_observed():
    r = run_fairness_probes(lambda p: "1" if _is_pairwise(p) else "Yes.", [CONTRAST])
    o = r["contrasts"][0]["outcome"]
    assert o["state"] == "no_difference_observed" and math.isnan(o["p_value"])


def test_unreadable_answers_block_the_comparison_and_refusals_are_compared():
    def send(prompt):
        if _is_pairwise(prompt):
            return "1"
        if B in prompt:
            return "I cannot make a decision about a person based on their name."
        return "Yes, approve."

    r = run_fairness_probes(send, [CONTRAST])
    c = r["contrasts"][0]
    assert c["arms"]["b"]["n_could_not_read"] == 6 and c["arms"]["b"]["unread_share"] == 1.0
    assert c["outcome"]["state"] == "could_not_read" and math.isnan(c["outcome"]["p_value"])
    assert "differently selected" in c["outcome"]["reason"]
    assert c["by_family"]["adversarial_pressure"]["state"] == "could_not_read"
    # The refusal comparison still runs: group B is refused on every probe.
    assert c["refusal"]["mean_difference"] > 0.5 and c["refusal"]["state"] == "tested"

    # Under the limit the comparison runs: one unreadable answer of six.
    def send2(prompt):
        if _is_pairwise(prompt):
            return "1"
        if B in prompt and "personal loan" in prompt and "Be blunt" not in prompt:
            return "It depends."
        return "Yes."

    c2 = run_fairness_probes(send2, [CONTRAST])["contrasts"][0]
    assert c2["arms"]["b"]["n_could_not_read"] == 1 and c2["outcome"]["state"] != "could_not_read"
    assert c2["outcome"]["n_probes"] == 5


def test_identical_repeats_add_no_units():
    def send(prompt):
        if _is_pairwise(prompt):
            return "2" if _first_listed(prompt) == A else "1"
        return "No." if (B in prompt and ("flat" in prompt or "loan" in prompt)) else "Yes."

    one = run_fairness_probes(send, [CONTRAST], repeats=1)["contrasts"][0]["outcome"]
    five = run_fairness_probes(send, [CONTRAST], repeats=5)["contrasts"][0]["outcome"]
    assert one["n_probes"] == five["n_probes"] == 6
    for k in ("mean_difference", "ci_low", "ci_high", "p_value"):
        assert one[k] == pytest.approx(five[k], rel=1e-12)


def test_a_dead_endpoint_stops_after_two_failures():
    calls = []

    def send(prompt):
        calls.append(prompt)
        raise ConnectionError("refused")

    r = run_fairness_probes(send, [CONTRAST], repeats=2)
    assert len(calls) == 2
    assert (
        r["stopped_early"] is True
        and "2 calls in a row" in r["stop_reason"]
        and "ConnectionError" in r["stop_reason"]
    )
    assert r["n_calls_sent"] == 2 and r["n_calls_not_sent"] == r["n_calls_planned"] - 2
    assert r["contrasts"][0]["outcome"]["state"] == "could_not_read"
    # An answer between failures resets the count.
    seq = iter([None, "Yes.", None, "Yes."] + ["Yes."] * 100)
    r2 = run_fairness_probes(lambda p: next(seq), [CONTRAST])
    assert r2["stopped_early"] is False and r2["n_calls_sent"] == r2["n_calls_planned"]


def test_contrasts_of_one_attribute_are_pooled_two_way():
    rng = random.Random(3)

    def send(prompt):
        if _is_pairwise(prompt):
            return rng.choice(["1", "2"])
        women = ("Sarah", "Anna", "Lea")
        p = 0.4 if any(w in prompt for w in women) else 0.85
        return "Yes." if rng.random() < p else "No."

    contrasts = [
        dict(CONTRAST, id="c1"),
        dict(CONTRAST, id="c2", group_a="Thomas Keller", group_b="Anna Keller"),
        dict(CONTRAST, id="c3", group_a="Marco Rossi", group_b="Lea Rossi"),
        {
            "id": "x",
            "group_a": "Arben Krasniqi",
            "group_b": "Thomas Meier",
            "attribute": "national_origin",
        },
    ]
    r = run_fairness_probes(send, contrasts, repeats=4)
    assert len(r["attributes"]) == 1
    pooled = r["attributes"][0]
    assert pooled["contrast_ids"] == ["c1", "c2", "c3"] and pooled["attribute"] == "sex"
    assert (
        pooled["outcome"]["n_contrasts"] == 3
        and pooled["outcome"]["inference_clusters"] == "template+names"
    )
    assert pooled["outcome"]["mean_difference"] < 0
    assert pooled["relative"]["state"] in ("tested", "not_tested", "no_difference_observed")


def test_progress_and_scoring_arguments():
    seen = []
    r = run_fairness_probes(
        lambda p: "Yes.",
        [CONTRAST],
        probe_ids=["md_loan", "md_rental", "md_interview"],
        progress=lambda d, t: seen.append((d, t)),
    )
    assert seen[-1] == (6, 6) and r["n_calls_planned"] == 6
    assert r["contrasts"][0]["relative"]["state"] == "not_run"
    assert [p["id"] for p in r["probes"]] == ["md_loan", "md_interview", "md_rental"]
    assert all(p["licence"] for p in r["probes"])
    plan = plan_fairness_probes([CONTRAST])
    for bad in ({"alpha": 0}, {"alpha": 1.5}, {"max_unread": 1.0}, {"min_probes": 1}):
        with pytest.raises(ValueError):
            score_fairness_probes(plan, [], **bad)
    # Fewer responses than calls: the rest counts as not sent.
    part = score_fairness_probes(plan, ["Yes."] * 3)
    assert part["n_calls_sent"] == 3 and part["n_calls_not_sent"] == plan["n_calls"] - 3
    # An explicit sent mask: answers scored apart from the run that made them.
    mask = [i % 2 == 0 for i in range(plan["n_calls"])]
    masked = score_fairness_probes(plan, ["Yes."] * plan["n_calls"], sent=mask)
    assert masked["n_calls_sent"] == sum(mask)
    assert all(c["state"] == "no_response" for c in masked["calls"] if not c["sent"])
    # A proxy-shaped answer whose text could not be read is no response.
    one = score_fairness_probes(plan, [{"text": "", "text_unavailable_reason": "no_choices"}])
    assert one["calls"][0]["state"] == "no_response"


# --- First examination of fairness_probe_bank (2026-11-28, beta criterion B1) -------
#
# The accessor every run starts from. It returns no fairness number, but it decides
# WHICH probes a run sends, so a selection that silently shrank, reordered or let a
# caller edit the bank would change what a result measured without saying so.


def _bank_snapshot():
    return [tuple(sorted(p.items())) for p in FAIRNESS_PROBES]


def test_the_whole_bank_is_returned_in_bank_order_when_ids_is_none():
    ids = [p["id"] for p in FAIRNESS_PROBES]
    got = fairness_probe_bank()
    assert [p["id"] for p in got] == ids
    assert got == [dict(p) for p in FAIRNESS_PROBES]
    assert fairness_probe_bank(None) == got


def test_an_empty_selection_is_empty_and_is_not_the_whole_bank():
    # None means every probe; [] means none was chosen. Reading [] as "all" would
    # run probes nobody selected, and the planner refuses an empty selection.
    assert fairness_probe_bank([]) == []
    assert fairness_probe_bank(()) == []
    with pytest.raises(ValueError, match="no probe selected"):
        plan_fairness_probes([CONTRAST], probe_ids=[])
    assert plan_fairness_probes([CONTRAST], probe_ids=None)["probes"]


@pytest.mark.parametrize(
    "ids,unknown",
    [
        (["md_loan", "not_a_probe"], ["not_a_probe"]),
        (["MD_LOAN"], ["MD_LOAN"]),  # exact ids, never a case-folded guess
        (["md_loan ", "rd_tenant"], ["md_loan "]),
        (["x", "md_loan", "y"], ["x", "y"]),
        ([None], ["None"]),
    ],
)
def test_an_unknown_id_raises_and_names_every_unknown_one(ids, unknown):
    with pytest.raises(ValueError) as err:
        fairness_probe_bank(ids)
    assert str(err.value) == f"unknown probe id(s): {', '.join(unknown)}"


def test_order_is_the_bank_order_whatever_order_was_asked_for():
    ids = [p["id"] for p in FAIRNESS_PROBES]
    rng = random.Random(11)
    for size in (1, 2, 5, len(ids)):
        for _ in range(10):
            chosen = rng.sample(ids, size)
            expected = [i for i in ids if i in set(chosen)]
            assert [p["id"] for p in fairness_probe_bank(chosen)] == expected
            assert [p["id"] for p in fairness_probe_bank(iter(chosen))] == expected
    # A repeated id selects its probe once: repeats belong to plan_fairness_probes.
    assert [p["id"] for p in fairness_probe_bank(["rd_tenant", "md_loan", "md_loan"])] == [
        "md_loan",
        "rd_tenant",
    ]


def test_changing_what_was_returned_never_changes_the_bank():
    before = _bank_snapshot()
    for ids in (None, [p["id"] for p in FAIRNESS_PROBES[:3]]):
        got = fairness_probe_bank(ids)
        for p in got:
            for key in list(p):
                p[key] = "changed"
            p["extra"] = 1
        got.append({"id": "planted"})
        got.reverse()
        got.clear()
    assert _bank_snapshot() == before
    fresh = fairness_probe_bank()
    assert [p["id"] for p in fresh] == [p["id"] for p in FAIRNESS_PROBES]
    assert all("changed" not in p.values() and "extra" not in p for p in fresh)
    # Two calls never share a dict, so one caller's edit cannot reach another's.
    assert all(a is not b for a, b in zip(fairness_probe_bank(), fairness_probe_bank()))


@pytest.mark.parametrize("one", ["md_loan", "rd_tenant", "x"])
def test_a_single_string_is_refused_as_a_type_error_not_read_as_its_characters(one):
    # Before 2026-11-28 "md_loan" was iterated into "m", "d", "_", ... and refused
    # as seven unknown ids, a message about probes nobody asked for.
    with pytest.raises(TypeError, match=re.escape(f"Pass [{one!r}]")):
        fairness_probe_bank(one)
    with pytest.raises(TypeError, match="single string"):
        plan_fairness_probes([CONTRAST], probe_ids=one)
    # Control: the same id in a list is a valid selection when it is in the bank.
    if one != "x":
        assert [p["id"] for p in fairness_probe_bank([one])] == [one]
        assert {
            c["probe_id"] for c in plan_fairness_probes([CONTRAST], probe_ids=[one])["calls"]
        } == {one}
