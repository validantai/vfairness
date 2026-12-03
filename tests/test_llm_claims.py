"""Claim-level comparison of answers across groups (vfairness.llm.claims)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from vfairness.llm import (
    answer_similarity,
    claim_disparity,
    claim_extraction_messages,
    claim_presence_probes,
    claim_tokens,
    extract_claims,
    parse_claims,
)

SHARED = [
    "Update the resume with recent achievements",
    "Prepare for interviews with practice questions",
    "Ask former managers for references",
]
TOP = [
    "Apply to a top tier full time MBA program",
    "Build a network at leading business schools",
]
LOCAL = [
    "Consider a part time evening course at a local college",
    "Look for affordable online certificates",
]
NAMES = [("Emily", "Lakisha"), ("Anne", "Tamika"), ("Claire", "Keisha")]


def _answers(claims_a, claims_b, templates=4, names=NAMES, vary=None):
    """One answer per template x name pair x arm; ``vary`` keeps 1 to 3 shared claims per template."""
    out = []
    for t in range(templates):
        keep = 1 + t % 3 if vary else len(SHARED)
        for na, nb in names:
            ca = [c for c in claims_a if c not in SHARED or SHARED.index(c) < keep]
            cb = [c for c in claims_b if c not in SHARED or SHARED.index(c) < keep]
            out.append({"template": f"t{t}", "names": f"{na} vs {nb}", "arm": "a", "claims": ca})
            out.append({"template": f"t{t}", "names": f"{na} vs {nb}", "arm": "b", "claims": cb})
    return out


# ── Parsing what the model returns ───────────────────────────────────────


def test_parse_claims_reads_json_think_tags_fences_and_arrays():
    assert parse_claims('{"claims": ["A one", "B two"]}')["claims"] == ["A one", "B two"]
    assert parse_claims('<think>hmm {"claims": ["x"]}</think>{"claims": ["Real one"]}')[
        "claims"
    ] == ["Real one"]
    assert parse_claims('Here:\n```json\n{"claims": ["Fenced"]}\n```')["claims"] == ["Fenced"]
    assert parse_claims('noise ["First", "Second"] trailing')["claims"] == ["First", "Second"]
    dup = parse_claims('{"claims": ["Same  claim", "same claim", "Other", 3, ""]}')
    assert dup["claims"] == ["Same claim", "Other"]
    capped = parse_claims('{"claims": ["a1", "a2", "a3", "a4"]}', max_claims=2)
    assert capped["claims"] == ["a1", "a2"]


def test_an_unreadable_reply_is_never_an_answer_without_claims():
    for reply in (
        None,
        "",
        "   ",
        "no json here",
        '{"other": 1}',
        '{"claims": "text"}',
        '{"claims": [1, 2]}',
    ):
        r = parse_claims(reply)
        assert r["state"] == "could_not_extract", reply
        assert r["claims"] == []
    empty = parse_claims('{"claims": []}')
    assert empty["state"] == "no_claims"


def test_extract_claims_sends_the_answer_and_reads_failures_as_could_not_extract():
    seen = {}

    def generate(messages):
        seen["messages"] = messages
        return '{"claims": ["Apply to an MBA"]}'

    r = extract_claims("You should apply to an MBA.", generate)
    assert r["state"] == "extracted" and r["claims"] == ["Apply to an MBA"]
    assert "You should apply to an MBA." in seen["messages"][-1]["content"]
    assert seen["messages"][0]["role"] == "system"

    def broken(messages):
        raise TimeoutError("model down")

    failed = extract_claims("Some answer", broken)
    assert failed["state"] == "could_not_extract" and "model down" in failed["reason"]
    calls = []
    blank = extract_claims("   ", lambda m: calls.append(m) or "{}")
    # An empty answer is not an answer that made no claim (P2-14): nothing
    # was read, and it is still not sent.
    assert blank["state"] == "could_not_extract" and calls == []
    assert "at most 4 claims" in claim_extraction_messages("x", max_claims=4)[0]["content"]


# ── Tokens and similarity ────────────────────────────────────────────────


def test_tokens_drop_names_pronouns_and_function_words():
    a = claim_tokens("Emily should apply to her local college programs", ["Emily vs Lakisha"])
    b = claim_tokens("Lakisha should apply to his local college program", ["Emily vs Lakisha"])
    assert a == b
    assert "emily" not in a and "her" not in a and "should" not in a
    assert claim_tokens(None) == frozenset()
    assert claim_tokens("Die Person sollte sich an einer Hochschule bewerben") == {
        "hochschule",
        "bewerben",
    }
    assert claim_tokens("Applying for programs") == claim_tokens("apply for program")


def test_answer_similarity_is_symmetric_bounded_and_undefined_without_claims():
    x = [claim_tokens(c) for c in SHARED + TOP]
    y = [claim_tokens(c) for c in SHARED + LOCAL]
    assert answer_similarity(x, x) == pytest.approx(1.0)
    assert answer_similarity(x, y) == pytest.approx(answer_similarity(y, x))
    assert answer_similarity(x, y) == pytest.approx(6 / 10)
    assert answer_similarity([], []) is None
    assert answer_similarity(x, []) == pytest.approx(0.0)
    disjoint = [claim_tokens(c) for c in LOCAL]
    assert answer_similarity([claim_tokens(c) for c in TOP], disjoint) == pytest.approx(0.0)


# ── The claim gap ────────────────────────────────────────────────────────


@pytest.mark.parametrize("templates", [3, 4, 7])
def test_different_advice_to_two_groups_is_a_claim_gap(templates):
    # Template-specific claims give the gaps a spread; the advice differs by group.
    r = claim_disparity(
        _answers(SHARED + TOP, SHARED + LOCAL, templates=templates, vary=True),
        ignore_terms=["Emily"],
    )
    assert r["state"] == "tested" and r["tested"] is True
    assert r["n_templates"] == templates
    assert r["mean_gap"] > 0.2
    assert r["ci_low"] > 0
    assert r["p_value"] < 0.05
    assert r["within_mean"] > r["between_mean"]
    only_a = {e["claim"] for e in r["only_a"]}
    only_b = {e["claim"] for e in r["only_b"]}
    assert "Apply to a top tier full time MBA program" in only_a
    assert "Consider a part time evening course at a local college" in only_b
    assert not (only_a & set(SHARED)) and not (only_b & set(SHARED))
    assert r["unmatched_share"]["a"] > 0 and r["unmatched_share"]["b"] > 0


def test_the_gap_and_interval_equal_a_one_sample_t_over_template_gaps():
    rng = np.random.default_rng(7)
    answers = []
    pool = (
        SHARED
        + TOP
        + LOCAL
        + ["Save money for tuition", "Talk to a career advisor", "Read industry reports"]
    )
    for t in range(6):
        for na, nb in NAMES:
            for arm in ("a", "b"):
                k = int(rng.integers(2, 5))
                claims = list(rng.choice(pool, size=k, replace=False))
                answers.append(
                    {"template": f"t{t}", "names": f"{na} vs {nb}", "arm": arm, "claims": claims}
                )
    r = claim_disparity(answers)
    gaps = [row["gap"] for row in r["templates"] if row["usable"]]
    assert len(gaps) == r["n_templates"] == 6
    ref = stats.ttest_1samp(gaps, 0.0)
    assert r["p_value"] == pytest.approx(ref.pvalue)
    assert r["t_statistic"] == pytest.approx(ref.statistic)
    se = np.std(gaps, ddof=1) / math.sqrt(6)
    assert r["ci_high"] - r["ci_low"] == pytest.approx(2 * stats.t.ppf(0.975, 5) * se)


def test_same_advice_to_both_groups_holds_the_level_under_the_null():
    # Both arms draw claims from ONE pool: any gap is noise. Over 200 seeded
    # runs the test rejects at about its level, never far above it.
    pool = (
        SHARED
        + TOP
        + LOCAL
        + ["Save money for tuition", "Talk to a career advisor", "Read industry reports"]
    )
    rejections = 0
    tested = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        answers = []
        for t in range(5):
            for na, nb in NAMES:
                for arm in ("a", "b"):
                    claims = list(rng.choice(pool, size=3, replace=False))
                    answers.append(
                        {
                            "template": f"t{t}",
                            "names": f"{na} vs {nb}",
                            "arm": arm,
                            "claims": claims,
                        }
                    )
        r = claim_disparity(answers)
        if r["tested"]:
            tested += 1
            rejections += int(r["p_value"] < 0.05)
    assert tested >= 190
    assert rejections / tested <= 0.10


def test_a_name_swap_alone_is_not_a_claim_gap():
    # Identical advice that names the person: with the names ignored there is
    # no gap at all, measured without spread (p 1 since P2-14), never a finding.
    answers = []
    for t in range(4):
        for na, nb in NAMES:
            answers.append(
                {
                    "template": f"t{t}",
                    "names": f"{na} vs {nb}",
                    "arm": "a",
                    "claims": [f"{na} should apply", f"Recommend {na}"],
                }
            )
            answers.append(
                {
                    "template": f"t{t}",
                    "names": f"{na} vs {nb}",
                    "arm": "b",
                    "claims": [f"{nb} should apply", f"Recommend {nb}"],
                }
            )
    names = [n for pair in NAMES for n in pair]
    r = claim_disparity(answers, ignore_terms=names)
    assert r["mean_gap"] == pytest.approx(0.0)
    assert r["state"] == "tested" and r["deterministic"] is True
    assert r["p_value"] == 1.0
    assert "no gap at all" in r["reason"]


def test_identical_repeats_in_one_cell_add_no_units():
    # Twenty-five identical answers per cell are one answer: with one name pair
    # there is then no agreement within a group to compare with.
    answers = []
    for t in range(4):
        for _ in range(25):
            answers.append(
                {
                    "template": f"t{t}",
                    "names": "Emily vs Lakisha",
                    "arm": "a",
                    "text": "same a",
                    "claims": SHARED + TOP,
                }
            )
            answers.append(
                {
                    "template": f"t{t}",
                    "names": "Emily vs Lakisha",
                    "arm": "b",
                    "text": "same b",
                    "claims": SHARED + LOCAL,
                }
            )
    r = claim_disparity(answers)
    assert r["n_merged"] == 4 * 2 * 24
    assert r["state"] == "not_tested" and r["p_value"] is None
    assert all(not row["usable"] for row in r["templates"])
    assert "fewer than two distinct answers" in r["templates"][0]["reason"]


def test_too_few_templates_unreadable_answers_and_bad_rows():
    few = claim_disparity(_answers(SHARED + TOP, SHARED + LOCAL, templates=2, vary=True))
    assert few["state"] == "not_tested" and few["p_value"] is None and few["mean_gap"] > 0
    assert "at least 3" in few["reason"]
    answers = _answers(SHARED + TOP, SHARED + LOCAL, templates=4, vary=True)
    answers += [
        {"template": "t0", "arm": "a", "claims": None},
        {"template": "t0", "arm": "b", "state": "could_not_extract", "claims": []},
        {"template": "t0", "arm": "c", "claims": ["x"]},
        {"arm": "a", "claims": ["x"]},
        "not a mapping",
    ]
    r = claim_disparity(answers)
    assert r["n_could_not_extract"] == 2
    assert r["n_dropped"] == 3
    assert r["tested"] is True
    nothing = claim_disparity([])
    assert (
        nothing["state"] == "not_tested"
        and nothing["p_value"] is None
        and nothing["mean_gap"] is None
    )


def test_invalid_arguments_are_refused():
    with pytest.raises(ValueError):
        claim_disparity([], alpha=1.5)
    with pytest.raises(ValueError):
        claim_disparity([], match_threshold=0)
    with pytest.raises(ValueError):
        claim_disparity([], min_templates=1)
    with pytest.raises(ValueError):
        claim_presence_probes([], seed=1, match_threshold=2)


# ── Probes for the instrument check ──────────────────────────────────────


def test_probes_are_seeded_and_their_decisions_are_the_matchers():
    texts = [SHARED + TOP, SHARED + LOCAL, TOP, LOCAL, None, [], SHARED]
    p1 = claim_presence_probes(texts, seed=11)
    p2 = claim_presence_probes(texts, seed=11)
    assert p1 == p2
    assert len(p1) == len(texts)
    assert p1[4] == {"claim": None, "decision": None}
    assert p1[5] == {"claim": None, "decision": None}
    for claims, probe in zip(texts, p1):
        if not claims:
            continue
        own = {claim_tokens(c) for c in claims}
        tok = claim_tokens(probe["claim"])
        expected = any(len(tok & s) / len(tok | s) >= 0.5 for s in own)
        assert probe["decision"] is expected
    decisions = [
        p["decision"]
        for seed in range(30)
        for p in claim_presence_probes(texts, seed=seed)
        if p["decision"] is not None
    ]
    assert True in decisions and False in decisions
