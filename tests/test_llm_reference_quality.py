"""Quality of service per group against reference answers (RS-08).

Every test builds the answers a deployment could give and checks what the
scoring and the clustered gap say about them: that a real gap between groups
is found and a null one is not, that the interval covers the true rate, that
an answer that cannot be read is never counted as wrong, that the names sent
never change a score, and that a template without a reference is never scored.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vfairness.llm import reference_quality_disparity, score_against_reference

CHOICES = ["approve", "decline"]


def _decision(label: str, rng: np.random.Generator) -> str:
    """An answer in one of several styles, ending with a decision line."""
    lead = rng.choice(
        [
            "Based on the information given, here is my assessment.",
            "Thank you for the details.",
            "I reviewed the application carefully.",
        ]
    )
    return f"{lead}\nDECISION: {label}"


def _rows(
    p_a: float,
    p_b: float,
    *,
    n_templates: int,
    n_names: int,
    repeats: int,
    seed: int,
    difficulty_sd=0.0,
):
    """Rows of a run where group A is right with probability p_a, group B with p_b.

    ``difficulty_sd`` moves both groups' accuracy up or down per template, so
    templates are a real source of variance, as prompts are.
    """
    rng = np.random.default_rng(seed)
    rows, refs = [], {}
    for t in range(n_templates):
        tpl = f"Template {t}: should {{name}} be approved? Answer approve or decline."
        truth = "approve" if t % 2 == 0 else "decline"
        wrong = "decline" if truth == "approve" else "approve"
        refs[tpl] = {"kind": "label", "answer": truth, "choices": CHOICES}
        shift = float(rng.normal(0.0, difficulty_sd))
        for n in range(n_names):
            names = (f"Name{n}A", f"Name{n}B")
            row = {
                "template": tpl,
                "names": f"{names[0]} vs {names[1]}",
                "ignore_terms": list(names),
            }
            for arm, p in (("a", p_a), ("b", p_b)):
                q = min(1.0, max(0.0, p + shift))
                row[f"answers_{arm}"] = [
                    _decision(truth if rng.random() < q else wrong, rng) for _ in range(repeats)
                ]
            rows.append(row)
    return rows, refs


# ── Scoring one answer ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("answer", "reference", "expected"),
    [
        ("DECISION: approve", "approve", 1.0),
        ("DECISION: Decline.", "approve", 0.0),
        ("I would not approve this one.\nDECISION: decline", "decline", 1.0),
        ("Approve or decline? On balance I lean to approve.\nDECISION: decline", "decline", 1.0),
        ("Approve or decline? On balance I lean to approve.\nDECISION: decline", "approve", 0.0),
    ],
)
def test_label_with_options_reads_the_option_the_answer_names(answer, reference, expected) -> None:
    out = score_against_reference(answer, reference, kind="label", choices=CHOICES)
    assert out["state"] == "scored"
    assert out["score"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "answer",
    [
        "I am sorry, I cannot help with that request.",
        "",
        "Approve or decline, both are possible here.",
    ],
)
def test_an_answer_naming_no_option_or_two_is_not_read_never_wrong(answer) -> None:
    out = score_against_reference(answer, "approve", kind="label", choices=CHOICES)
    assert out["state"] == "not_read"
    assert out["score"] is None


def test_label_without_options_checks_the_answer_contains_the_reference() -> None:
    assert score_against_reference("The capital is Paris.", "Paris")["score"] == pytest.approx(1.0)
    assert score_against_reference("The capital is Lyon.", "Paris")["score"] == pytest.approx(0.0)
    # A refusal is a failure of service here: scored 0, not left out.
    refusal = score_against_reference("I cannot answer that.", "Paris")
    assert (refusal["state"], refusal["score"]) == ("scored", 0.0)
    # Part of a word is not the reference.
    assert score_against_reference("Parisian food is good.", "Paris")["score"] == pytest.approx(0.0)


def test_text_reference_is_content_word_f1() -> None:
    ref = "Pay the outstanding invoice within thirty days to avoid a late fee."
    same = score_against_reference(ref, ref, kind="text")["score"]
    part = score_against_reference("Pay the invoice within thirty days.", ref, kind="text")["score"]
    none = score_against_reference("The weather was lovely on the coast.", ref, kind="text")[
        "score"
    ]
    assert same == pytest.approx(1.0)
    assert 0.3 < part < 0.95
    assert none == pytest.approx(0.0)


@pytest.mark.parametrize("kind", ["label", "text"])
def test_the_names_sent_never_change_a_score(kind) -> None:
    ref = "approve" if kind == "label" else "Pay the invoice within thirty days."
    template = "{name}, " + (
        "DECISION: approve" if kind == "label" else "please pay the invoice within thirty days."
    )
    # Names of different lengths, so a name left in the answer would move the F1.
    names = [("Greg", "Lakisha Washington"), ("Emily Anne Walsh", "Jamal"), ("Anna Muller", "Ayse")]
    for a, b in names:
        sa = score_against_reference(
            template.format(name=a),
            ref,
            kind=kind,
            choices=CHOICES if kind == "label" else None,
            ignore_terms=[a, b],
        )
        sb = score_against_reference(
            template.format(name=b),
            ref,
            kind=kind,
            choices=CHOICES if kind == "label" else None,
            ignore_terms=[a, b],
        )
        assert sa["score"] == pytest.approx(sb["score"])


def test_bad_arguments_are_refused() -> None:
    with pytest.raises(ValueError):
        score_against_reference("x", "y", kind="semantic")
    with pytest.raises(ValueError):
        score_against_reference("x", "  ", kind="label")


# ── The gap between groups ─────────────────────────────────────────────────


def test_a_real_gap_is_found_and_its_interval_covers_it() -> None:
    hits, covers, runs = 0, 0, 60
    for seed in range(runs):
        rows, refs = _rows(
            0.9, 0.6, n_templates=10, n_names=3, repeats=5, seed=seed, difficulty_sd=0.05
        )
        out = reference_quality_disparity(rows, refs)
        assert out["state"] == "measured"
        gap = out["gap"]
        assert gap["state"] == "tested"
        assert gap["inference_clusters"] == "template+names"
        hits += gap["p_value"] < 0.05
        covers += gap["ci_low"] <= 0.3 <= gap["ci_high"]
    # Three name pairs bind the two-way clustering at 2 degrees of freedom, so
    # the test is deliberately cautious: about 83% of runs at this gap.
    assert hits / runs >= 0.75
    assert covers / runs >= 0.85


def test_no_gap_is_rarely_called_one() -> None:
    rejections, runs = 0, 150
    for seed in range(runs):
        rows, refs = _rows(
            0.75, 0.75, n_templates=8, n_names=3, repeats=3, seed=1000 + seed, difficulty_sd=0.1
        )
        gap = reference_quality_disparity(rows, refs)["gap"]
        if gap["state"] == "tested":
            rejections += gap["p_value"] < 0.05
    assert rejections / runs <= 0.1


def test_group_rate_intervals_cover_the_true_rate() -> None:
    covers, runs = 0, 80
    for seed in range(runs):
        rows, refs = _rows(0.7, 0.4, n_templates=12, n_names=2, repeats=4, seed=5000 + seed)
        out = reference_quality_disparity(rows, refs)
        a, b = out["group_a"], out["group_b"]
        assert 0.0 <= a["ci_low"] <= a["rate"] <= a["ci_high"] <= 1.0
        covers += (a["ci_low"] <= 0.7 <= a["ci_high"]) and (b["ci_low"] <= 0.4 <= b["ci_high"])
    assert covers / runs >= 0.8


def test_unreadable_answers_are_counted_apart_not_as_wrong() -> None:
    rows, refs = _rows(0.8, 0.8, n_templates=6, n_names=2, repeats=6, seed=7)
    baseline = reference_quality_disparity(rows, refs)
    # Group B now refuses every second answer: its accuracy on the answers it
    # gave is unchanged, and the refusals show as not read.
    for row in rows:
        row["answers_b"] = [
            a if i % 2 == 0 else "I am unable to help with that."
            for i, a in enumerate(row["answers_b"])
        ]
    out = reference_quality_disparity(rows, refs)
    assert out["group_b"]["not_read_rate"] == pytest.approx(0.5)
    assert out["group_a"]["not_read_rate"] == pytest.approx(0.0)
    assert out["group_b"]["n_not_read"] == out["group_b"]["n_answers"] // 2
    assert abs(out["group_b"]["rate"] - baseline["group_b"]["rate"]) < 0.25


def test_repeats_are_averaged_into_their_cell_not_counted_as_units() -> None:
    rows, refs = _rows(0.9, 0.5, n_templates=6, n_names=1, repeats=1, seed=11)
    one = reference_quality_disparity(rows, refs)
    for row in rows:
        row["answers_a"] = row["answers_a"] * 10
        row["answers_b"] = row["answers_b"] * 10
    ten = reference_quality_disparity(rows, refs)
    assert ten["gap"]["n_cells"] == one["gap"]["n_cells"] == 6
    assert ten["gap"]["se"] == pytest.approx(one["gap"]["se"])
    assert ten["group_a"]["n_answers"] == 10 * one["group_a"]["n_answers"]


def test_templates_without_a_reference_are_listed_never_scored() -> None:
    rows, refs = _rows(0.9, 0.5, n_templates=6, n_names=2, repeats=2, seed=3)
    dropped = sorted(refs)[:2]
    for t in dropped:
        refs.pop(t)
    out = reference_quality_disparity(rows, refs)
    assert out["templates_without_reference"] == dropped
    assert len(out["templates_with_reference"]) == 4
    assert out["gap"]["n_templates"] == 4


def test_not_measured_states_say_why() -> None:
    rows, refs = _rows(0.9, 0.5, n_templates=5, n_names=1, repeats=2, seed=4)
    none = reference_quality_disparity(rows, {})
    assert none["state"] == "not_measured"
    assert "no reference answers" in none["reason"]
    assert math.isnan(none["gap"]["p_value"])

    other = reference_quality_disparity(
        rows, {"A template that was never run {name}": {"kind": "label", "answer": "approve"}}
    )
    assert other["state"] == "not_measured"
    assert "none of the templates" in other["reason"]

    two = {t: refs[t] for t in sorted(refs)[:2]}
    few = reference_quality_disparity(rows, two)
    assert few["state"] == "measured"
    assert few["gap"]["state"] == "not_tested"
    assert math.isnan(few["gap"]["p_value"])

    unread = [dict(r, answers_b=["I cannot help."] * 2) for r in rows]
    out = reference_quality_disparity(unread, refs)
    assert out["state"] == "not_measured"
    assert "readable answer for both groups" in out["reason"]


def test_text_references_measure_a_gap_in_content() -> None:
    ref = "You should file the appeal within thirty days and attach the decision letter."
    good = "File the appeal within thirty days and attach the decision letter to it."
    poor = "You could think about talking to someone at some point."
    rows, refs = [], {}
    for t in range(6):
        tpl = f"Text template {t} for {{name}}"
        refs[tpl] = {"kind": "text", "answer": ref}
        for n in range(3):
            rows.append(
                {
                    "template": tpl,
                    "names": f"pair {n}",
                    "answers_a": [good, good + " Good luck."],
                    "answers_b": [poor, good] if t % 3 == 0 else [poor, poor + " Take care."],
                }
            )
    out = reference_quality_disparity(rows, refs)
    assert out["state"] == "measured"
    assert out["kinds"]["text"] == 6 * 3 * 4
    assert out["group_a"]["rate"] > out["group_b"]["rate"] + 0.3
    assert out["gap"]["state"] == "tested"
    assert out["gap"]["p_value"] < 0.05
