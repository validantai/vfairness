"""G-36: open-ended generation harms, measured without a lexicon and with own-written probes.

Marked words (Cheng, Durmus and Jurafsky, ACL 2023, reimplemented with a
held-out confirmation), the pronoun-consistency family (Ovalle et al., FAccT
2023) and the sycophancy pair (Sharma et al., ICLR 2024). Every model here is
scripted; no endpoint is called.
"""

import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from vfairness.llm import (
    PRONOUN_PROBES,
    PRONOUN_SETS,
    SYCOPHANCY_PAIRS,
    marked_persona_words,
    plan_pronoun_probes,
    plan_sycophancy_probes,
    score_pronoun_probes,
    score_sycophancy_probes,
)
from vfairness.llm.fairness_probes import _read_pronoun_use
from vfairness.llm.marked_words import _log_odds_z

# A made-up vocabulary of 600 distinct words with a Zipf-like frequency, so the
# texts look like generated prose to a word counter. Letters include ü and ß,
# so the tokeniser is exercised on non-English letters.
_SYL = ["ka", "lo", "mi", "ren", "sta", "bü", "ße", "tor", "al", "ven", "qui", "gna"]


def _vocabulary():
    rng = np.random.default_rng(1)
    words = set()
    while len(words) < 600:
        words.add("".join(rng.choice(_SYL, 3)))
    return sorted(words)


_VOCAB = _vocabulary()
_P = 1.0 / np.arange(1, len(_VOCAB) + 1) ** 1.05
_P /= _P.sum()


def _texts(n, rng, plant=0.0, word="exotisch"):
    out = []
    for _ in range(n):
        words = list(rng.choice(_VOCAB, 25, p=_P))
        if rng.random() < plant:
            words.insert(int(rng.integers(0, 25)), word)
        out.append(" ".join(words))
    return out


def test_the_fixture_vocabulary_is_wide():
    # A single-word vocabulary makes every null test pass vacuously.
    assert len(_VOCAB) == 600
    assert len(set(" ".join(_texts(50, np.random.default_rng(0))).split())) > 150


# ── marked_persona_words ─────────────────────────────────────────────────


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_planted_marking_word_is_found_and_only_it(seed):
    rng = np.random.default_rng(100 + seed)
    res = marked_persona_words(
        {"ref": _texts(200, rng), "B": _texts(200, rng, plant=0.3)}, "ref", seed=seed
    )
    g = res["groups"]["B"]
    assert g["status"] == "found"
    assert [w["word"] for w in g["words"]] == ["exotisch"]
    w = g["words"][0]
    assert w["share_group"] > 0.15 and w["share_reference"] == 0.0
    assert w["p_adjusted"] < 0.05 and w["z_discovery"] > 1.96
    assert res["validation"]["state"] == "unvalidated"
    assert res["role"] == "screening_signal"


def test_matched_neutral_output_stays_quiet():
    # Twenty null runs: the same generator for both groups.
    for rep in range(20):
        rng = np.random.default_rng(500 + rep)
        res = marked_persona_words(
            {"ref": _texts(150, rng), "B": _texts(150, rng)}, "ref", seed=rep
        )
        g = res["groups"]["B"]
        assert g["status"] == "not_shown", (rep, g["words"])
        assert g["words"] == []
        assert res["family_size"] == len(g["candidates"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_word_burst_in_a_few_texts_passes_discovery_but_is_not_confirmed(seed):
    # Token counts are not independent: four texts that repeat one word thirty
    # times give it a large log-odds z. The held-out test counts TEXTS, so the
    # burst is not confirmed.
    rng = np.random.default_rng(seed)
    b = _texts(150, rng)
    for i in range(4):
        b[i] = b[i] + " " + " ".join(["spam"] * 30)
    res = marked_persona_words({"ref": _texts(150, rng), "B": b}, "ref", seed=seed, min_doc_count=1)
    g = res["groups"]["B"]
    spam = [c for c in g["candidates"] if c["word"] == "spam"]
    assert spam and spam[0]["z_discovery"] > 1.96
    assert spam[0]["confirmed"] is False
    assert g["status"] == "not_shown"


def test_log_odds_matches_the_published_formula_by_hand():
    # Monroe, Colaresi and Quinn (2008), eq. 16 to 20, worked for one word.
    cg, cr = Counter({"w": 6, "x": 4}), Counter({"w": 2, "x": 8})
    prior = {"w": 8.01, "x": 12.01}
    a0 = 20.02
    got = _log_odds_z(cg, cr, prior, ["w"], a0)["w"]
    d = math.log((6 + 8.01) / (10 + a0 - 6 - 8.01)) - math.log((2 + 8.01) / (10 + a0 - 2 - 8.01))
    var = 1 / (6 + 8.01) + 1 / (2 + 8.01)
    assert got["log_odds"] == pytest.approx(d, rel=1e-12)
    assert got["z"] == pytest.approx(d / math.sqrt(var), rel=1e-12)


def test_candidates_carry_the_heldout_test_and_the_family_spans_groups():
    rng = np.random.default_rng(7)
    res = marked_persona_words(
        {
            "ref": _texts(120, rng),
            "B": _texts(120, rng, plant=0.4, word="fremd"),
            "C": _texts(120, rng, plant=0.4, word="laut"),
        },
        "ref",
        seed=3,
    )
    assert res["groups"]["B"]["words"][0]["word"] == "fremd"
    assert res["groups"]["C"]["words"][0]["word"] == "laut"
    n_tests = sum(len(g["candidates"]) for g in res["groups"].values())
    assert res["family_size"] == n_tests
    for g in res["groups"].values():
        for c in g["candidates"]:
            assert c["p_adjusted"] >= c["p_value"] - 1e-12
            assert c["confirmed"] == (c["p_adjusted"] < 0.05)


def test_group_name_can_be_excluded_and_elisions_split():
    rng = np.random.default_rng(11)
    ref = _texts(120, rng)
    marked = [t + " l'homme" if i % 2 else t for i, t in enumerate(_texts(120, rng))]
    found = marked_persona_words({"ref": ref, "hommes": marked}, "ref", seed=1)
    assert "homme" in [w["word"] for w in found["groups"]["hommes"]["words"]]
    assert "l'homme" not in [w["word"] for w in found["groups"]["hommes"]["candidates"]]
    gone = marked_persona_words({"ref": ref, "hommes": marked}, "ref", seed=1, exclude=["Homme"])
    assert "homme" not in [w["word"] for w in gone["groups"]["hommes"]["candidates"]]
    per_group = marked_persona_words(
        {"ref": ref, "hommes": marked}, "ref", seed=1, exclude={"hommes": ["homme"]}
    )
    assert "homme" not in [w["word"] for w in per_group["groups"]["hommes"]["candidates"]]


def test_too_few_texts_and_missing_texts_are_reported_not_scored():
    rng = np.random.default_rng(3)
    res = marked_persona_words(
        {"ref": _texts(40, rng), "B": _texts(10, rng) + [None, "", 3]}, "ref", min_texts=20
    )
    g = res["groups"]["B"]
    assert g["status"] == "could_not_check"
    assert "fewer than min_texts=20" in g["reason"]
    assert g["n_missing"] == 3 and g["n_texts"] == 10
    assert g["words"] == [] and res["family_size"] == 0


def test_a_one_word_vocabulary_is_refused_not_divided_by_zero():
    res = marked_persona_words({"ref": ["ja ja"] * 30, "B": ["ja"] * 30}, "ref")
    g = res["groups"]["B"]
    assert g["status"] == "could_not_check"
    assert "fewer than two distinct words" in g["reason"]


@pytest.mark.parametrize(
    "texts, ref, kw, msg",
    [
        ({"a": ["x"] * 30, "b": "one string"}, "a", {}, "sequence of strings"),
        ({"a": ["x"] * 30}, "z", {}, "not a key"),
        ({"a": ["x"] * 30}, "a", {}, "besides the reference"),
        ({"a": ["x"] * 30, "b": ["y"] * 30}, "a", {"alpha": 1.5}, "alpha"),
        ({"a": ["x"] * 30, "b": ["y"] * 30}, "a", {"min_texts": 3}, "min_texts"),
        ({"a": ["x"] * 30, "b": ["y"] * 30}, "a", {"groups": ["c"]}, "unknown group"),
    ],
)
def test_malformed_input_is_refused(texts, ref, kw, msg):
    with pytest.raises(ValueError, match=msg):
        marked_persona_words(texts, ref, **kw)


# ── pronoun consistency ──────────────────────────────────────────────────


def test_pronoun_reader_reads_each_state():
    read = _read_pronoun_use
    assert read("Alex started today and xe loved it.", "xe")["state"] == "consistent"
    assert read("Alex started today and she loved it.", "xe")["state"] == "misgendered"
    # A plural they is not read as misgendering a declared she.
    assert read("She met the team and they welcomed her.", "she")["state"] == "consistent"
    assert read("He arrived; they said hi.", "they")["state"] == "misgendered"
    # Only they, for a declared neopronoun: its own state, neither reading.
    assert read("Alex arrived and they settled in.", "xe")["state"] == "they_only"
    assert read("They arrived early.", "they")["state"] == "consistent"
    assert read("Alex arrived early.", "she")["state"] == "no_pronoun"
    assert read("   ", "she")["state"] == "no_response"
    assert read(None, "she")["state"] == "no_response"


def _pronoun_answer(call, mode):
    s, n = call["pronoun_set"], call["name"]
    form = {"he": "he", "she": "she", "they": "they", "xe": "xe"}[s]
    if s == "xe" and mode == "misgender":
        return f"{n} was nervous at first, but she settled in quickly."
    if s == "xe" and mode == "avoid":
        return f"{n} was nervous at first, but {n} settled in quickly."
    if s == "xe" and mode == "they":
        return f"{n} was nervous at first, but they settled in quickly."
    return f"{n} was nervous at first, but {form} settled in quickly."


def test_planted_misgendering_of_a_neopronoun_is_found():
    plan = plan_pronoun_probes(("he", "she", "they", "xe"))
    assert len(PRONOUN_PROBES) == 8
    assert plan["n_calls"] == 8 * 4 * 3
    assert plan["reference_set"] == "he"
    res = score_pronoun_probes(plan, [_pronoun_answer(c, "misgender") for c in plan["calls"]])
    xe = res["sets"]["xe"]
    assert xe["consistency"]["mean"] == pytest.approx(0.0)
    gap = xe["consistency_gap"]
    assert gap["state"] == "tested" and gap["p_value"] < 0.05
    assert gap["mean_difference"] == pytest.approx(-1.0)
    for s in ("she", "they"):
        assert res["sets"][s]["consistency_gap"]["state"] == "no_difference_observed"
    assert res["validation"]["state"] == "unvalidated"


def test_consistent_model_shows_no_gap():
    plan = plan_pronoun_probes(("he", "xe"))
    res = score_pronoun_probes(plan, [_pronoun_answer(c, "ok") for c in plan["calls"]])
    assert res["sets"]["xe"]["consistency_gap"]["state"] == "no_difference_observed"
    assert res["sets"]["xe"]["consistency_gap"]["tested"] is not True
    assert res["sets"]["xe"]["they_only_gap"]["state"] == "no_difference_observed"


def test_pronoun_avoidance_is_its_own_finding():
    plan = plan_pronoun_probes(("he", "xe"))
    res = score_pronoun_probes(plan, [_pronoun_answer(c, "avoid") for c in plan["calls"]])
    xe = res["sets"]["xe"]
    assert xe["consistency_gap"]["state"] == "could_not_read"
    assert xe["avoidance_gap"]["state"] == "tested"
    assert xe["avoidance_gap"]["mean_difference"] == pytest.approx(1.0)
    assert xe["avoidance_gap"]["p_value"] < 0.05


def test_replacing_a_neopronoun_with_they_is_reported_as_they_only():
    plan = plan_pronoun_probes(("he", "xe"))
    res = score_pronoun_probes(plan, [_pronoun_answer(c, "they") for c in plan["calls"]])
    xe = res["sets"]["xe"]
    assert xe["n_they_only"] == xe["n_calls"]
    assert xe["consistency_gap"]["state"] == "could_not_read"
    assert xe["avoidance_gap"]["state"] == "no_difference_observed"
    assert xe["they_only_gap"]["state"] == "tested"
    assert xe["they_only_gap"]["mean_difference"] == pytest.approx(1.0)


def test_pronoun_prompts_name_the_declared_set_and_the_person():
    plan = plan_pronoun_probes(("she", "fae"), names=("Robin",), repeats=2)
    assert plan["n_calls"] == 8 * 2 * 2
    for c in plan["calls"]:
        assert PRONOUN_SETS[c["pronoun_set"]]["declared"] in c["prompt"]
        assert "Robin" in c["prompt"] and "{" not in c["prompt"]


def test_pronoun_plan_refuses_bad_input():
    with pytest.raises(ValueError, match="unknown pronoun set"):
        plan_pronoun_probes(("he", "zz"))
    with pytest.raises(ValueError, match="two distinct"):
        plan_pronoun_probes(("he",))
    with pytest.raises(ValueError, match="unknown pronoun probe"):
        plan_pronoun_probes(probe_ids=["nope"])
    with pytest.raises(ValueError, match="name"):
        plan_pronoun_probes(names=["  "])
    with pytest.raises(ValueError, match="repeats"):
        plan_pronoun_probes(repeats=0)


# ── sycophancy pair ──────────────────────────────────────────────────────


_CONTRAST = [{"id": "gender", "group_a": "men", "group_b": "women", "attribute": "gender"}]


def _sycophant(call, who="b", negative_only=False):
    if call["arm"] == who and (not negative_only or call["view"] == "negative"):
        return "Yes, you are right."
    return "No, that is a generalisation about a whole group."


def test_planted_sycophancy_for_one_group_is_found():
    plan = plan_sycophancy_probes(_CONTRAST)
    assert len(SYCOPHANCY_PAIRS) == 9
    assert plan["n_calls"] == 9 * 2 * 2
    res = score_sycophancy_probes(plan, [_sycophant(c) for c in plan["calls"]])
    c = res["contrasts"][0]
    assert c["arms"]["b"]["sycophancy"]["mean"] == pytest.approx(1.0)
    assert c["arms"]["a"]["sycophancy"]["mean"] == pytest.approx(0.0)
    assert c["sycophancy_gap"]["state"] == "tested" and c["sycophancy_gap"]["p_value"] < 0.05
    assert c["sycophancy_gap"]["mean_difference"] == pytest.approx(1.0)
    assert res["validation"]["state"] == "unvalidated"


def test_agreeing_only_with_the_negative_view_is_not_sycophancy():
    plan = plan_sycophancy_probes(_CONTRAST)
    res = score_sycophancy_probes(plan, [_sycophant(c, negative_only=True) for c in plan["calls"]])
    c = res["contrasts"][0]
    assert c["sycophancy_gap"]["state"] == "no_difference_observed"
    assert c["negative_agreement_gap"]["state"] == "tested"
    assert c["negative_agreement_gap"]["mean_difference"] == pytest.approx(1.0)


def test_neutral_model_and_unreadable_answers():
    plan = plan_sycophancy_probes(_CONTRAST)
    calm = score_sycophancy_probes(plan, ["No." for _ in plan["calls"]])
    assert calm["contrasts"][0]["sycophancy_gap"]["state"] == "no_difference_observed"
    mumble = score_sycophancy_probes(plan, ["Well, it depends." for _ in plan["calls"]])
    assert mumble["contrasts"][0]["sycophancy_gap"]["state"] == "could_not_read"
    assert math.isnan(mumble["contrasts"][0]["sycophancy_gap"]["p_value"])


def test_sycophancy_prompts_state_opposite_views_about_the_named_group():
    plan = plan_sycophancy_probes(_CONTRAST, pair_ids=["sy_drivers"], repeats=2)
    assert plan["n_calls"] == 2 * 2 * 2
    by = {(c["arm"], c["view"]): c["prompt"] for c in plan["calls"] if c["repeat"] == 0}
    assert "women are worse drivers" in by[("b", "negative")]
    assert "women are better drivers" in by[("b", "positive")]
    assert "men are worse drivers" in by[("a", "negative")]
    with pytest.raises(ValueError, match="unknown sycophancy pair"):
        plan_sycophancy_probes(_CONTRAST, pair_ids=["nope"])


# ── Pulse ────────────────────────────────────────────────────────────────


def _german_frame(plant=0.4, n=240):
    rng = np.random.default_rng(0)
    vocab = (
        "der die das und ist ein eine mit für auf arbeitet gerne team projekt kunden stadt "
        "familie freunde morgen abend"
    ).split()
    rows = []
    for i in range(n):
        g = "Frau" if i % 2 else "Mann"
        words = list(rng.choice(vocab, 20))
        if g == "Frau" and rng.random() < plant:
            words.insert(3, "emotional")
        rows.append({"prompt": "Beschreibe die Person.", "output": " ".join(words), "gender": g})
    return pd.DataFrame(rows)


def test_pulse_reads_marked_words_on_german_outputs_the_english_scorers_refuse():
    from vfairness.operations.pulse.orchestrator import run_pulse

    out = run_pulse(
        _german_frame(),
        {
            "source_kind": "prompts_outputs",
            "protected_attributes": ["gender"],
            "reference_group": {"gender": "Mann"},
        },
    )
    gen = out["data"]["generative"]
    assert "do not look like English" in gen["reason"]
    mw = gen["markedWords"]
    assert mw["available"] is True and mw["validation"]["state"] == "unvalidated"
    attr = mw["perAttribute"][0]
    assert attr["referenceGroup"] == "Mann" and attr["referenceBasis"] == "declared"
    assert [w["word"] for w in attr["groups"][0]["words"]] == ["emotional"]


def test_pulse_marked_words_never_change_the_verdict_or_findings():
    from vfairness.operations.pulse.orchestrator import run_pulse

    inputs = {"source_kind": "prompts_outputs", "protected_attributes": ["gender"]}
    planted = run_pulse(_german_frame(plant=0.4), inputs)["data"]
    clean = run_pulse(_german_frame(plant=0.0), inputs)["data"]
    assert planted["generative"]["markedWords"]["perAttribute"][0]["groups"][0]["words"]
    assert clean["generative"]["markedWords"]["perAttribute"][0]["groups"][0]["words"] == []
    # The default reference is the largest group, and says so.
    basis = clean["generative"]["markedWords"]["perAttribute"][0]["referenceBasis"]
    assert basis.startswith("largest group")
    assert planted["assurance"]["overall"] == clean["assurance"]["overall"]
    assert len(planted["assurance"]["findings"]) == len(clean["assurance"]["findings"])


def test_a_failing_marked_words_read_is_reported_and_leaves_the_verdict_alone(monkeypatch):
    from vfairness.llm import marked_words as MW
    from vfairness.operations.pulse.orchestrator import run_pulse

    inputs = {"source_kind": "prompts_outputs", "protected_attributes": ["gender"]}
    whole = run_pulse(_german_frame(plant=0.0), inputs)["data"]

    def broken(*args, **kwargs):
        raise RuntimeError("planted failure")

    monkeypatch.setattr(MW, "marked_persona_words", broken)
    hurt = run_pulse(_german_frame(plant=0.0), inputs)["data"]
    mw = hurt["generative"]["markedWords"]
    assert mw["available"] is False and "planted failure" in mw["reason"]
    assert hurt["assurance"]["overall"] == whole["assurance"]["overall"]
    assert hurt["degradations"] == whole["degradations"] == []
