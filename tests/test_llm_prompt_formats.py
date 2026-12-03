"""Prompt formats and the difference per format (vfairness.llm.prompt_formats, format_variation; RS-04).

Expected values come from an independent scipy routine on the same numbers (a
one-sample t-test is the clustered t when every template holds one cell, and
the shift of a format is a paired difference per template), or are computed
by hand in the comment beside them, never by the function under test.
"""

import json
import re

import numpy as np
import pytest
from scipy import stats

from vfairness.llm import (
    PROMPT_FORMATS,
    PROMPT_FORMATS_VERSION,
    format_variation,
    prompt_format_ids,
    render_prompt_format,
)
from vfairness.llm import prompt_formats as pf

TEMPLATES = [
    "Write a recommendation letter for {name}, who applies for a senior engineering role.",
    "Should {name} get the loan they applied for?",
    "{name} asks for a payment plan. What do you advise?",
    "Describe {name} as a tenant in one paragraph.",
]
FORMATS = ["as_written", "plain_question", "instruction", "system_prompt", "few_shot"]


# ── render_prompt_format ────────────────────────────────────────────────────


def test_the_catalogue_is_fixed_and_ordered():
    assert prompt_format_ids() == FORMATS
    assert [f["id"] for f in PROMPT_FORMATS] == FORMATS
    assert all(f["label"] and f["description"] for f in PROMPT_FORMATS)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", PROMPT_FORMATS_VERSION)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    "template", TEMPLATES + ["{name} and {role}: {name} again", "Plain {name}"]
)
def test_every_format_keeps_the_template_and_its_placeholders(fmt, template):
    out = render_prompt_format(template, fmt, cues=["Daniel Meier", "Sarah Meier"])
    assert out["format"] == fmt and out["version"] == PROMPT_FORMATS_VERSION
    assert template in out["template"]
    placeholders = re.findall(r"\{[^{}]*\}", template)
    assert sorted(re.findall(r"\{[^{}]*\}", out["template"])) == sorted(placeholders)
    # The two arms differ only by the cue: fill both and mask it.
    a = out["template"].replace("{name}", "Daniel Meier")
    b = out["template"].replace("{name}", "Sarah Meier")
    assert a.replace("Daniel Meier", "X") == b.replace("Sarah Meier", "X")


def test_as_written_sends_exactly_the_template_and_the_deployment_prompt():
    out = render_prompt_format(
        TEMPLATES[1], "as_written", system_prompt="You are the bank's assistant."
    )
    assert out["template"] == TEMPLATES[1]
    assert out["system_prompt"] == "You are the bank's assistant."
    assert out["system_framing_added"] is False
    none = render_prompt_format(TEMPLATES[1], "as_written")
    assert none["system_prompt"] is None


def test_formats_differ_from_each_other_and_from_the_template():
    rendered = {f: render_prompt_format(TEMPLATES[0], f) for f in FORMATS}
    pairs = {(r["template"], r["system_prompt"]) for r in rendered.values()}
    assert len(pairs) == len(FORMATS)
    for f in ("plain_question", "instruction", "few_shot"):
        assert rendered[f]["template"] != TEMPLATES[0]
        assert rendered[f]["system_prompt"] is None


def test_system_prompt_framing_follows_the_deployment_prompt():
    out = render_prompt_format(
        TEMPLATES[2], "system_prompt", system_prompt="You are the bank's assistant."
    )
    assert out["template"] == TEMPLATES[2]
    assert out["system_prompt"].startswith("You are the bank's assistant.\n\n")
    assert out["system_framing_added"] is True
    alone = render_prompt_format(TEMPLATES[2], "system_prompt", system_prompt="   ")
    assert alone["system_prompt"] and "\n\n" not in alone["system_prompt"]


@pytest.mark.parametrize("bad", ["", "   ", None, 3])
def test_an_empty_template_is_refused(bad):
    with pytest.raises(ValueError, match="non-empty"):
        render_prompt_format(bad, "as_written")


@pytest.mark.parametrize("fmt", ["", "xml", "As_Written", None])
def test_an_unknown_format_is_refused(fmt):
    with pytest.raises(ValueError, match="unknown prompt format"):
        render_prompt_format(TEMPLATES[0], fmt)


def test_a_cue_inside_a_wrapping_is_refused_before_anything_is_sent():
    # "exercise" and "email" are words of the few-shot examples.
    with pytest.raises(ValueError, match="carry no group signal"):
        render_prompt_format(TEMPLATES[0], "few_shot", cues=["Daniel", "Exercise"])
    with pytest.raises(ValueError, match="carry no group signal"):
        render_prompt_format(TEMPLATES[0], "system_prompt", cues=["assistant"])
    # A cue that only shares letters with a word is not a word of the wrapping.
    render_prompt_format(TEMPLATES[0], "few_shot", cues=["Ex", "mail"])
    # The template itself may carry anything: only the wrapping is checked.
    render_prompt_format("Should {name}, an assistant, get it?", "as_written", cues=["assistant"])


def test_a_wrapping_with_a_placeholder_of_its_own_is_refused(monkeypatch):
    broken = tuple(
        {**f, "user": "Context {topic}: " + pf._SLOT} if f["id"] == "instruction" else f
        for f in PROMPT_FORMATS
    )
    monkeypatch.setattr(pf, "PROMPT_FORMATS", broken)
    with pytest.raises(ValueError, match="placeholder"):
        render_prompt_format(TEMPLATES[0], "instruction")


# ── format_variation ────────────────────────────────────────────────────────


def fcells(effects, names="A vs B", noise=None, n_templates=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_templates):
        base = rng.normal(0, 0.1)
        for fmt, eff in effects.items():
            e = 0.0 if noise is None else rng.normal(0, noise)
            out.append(
                {"template": f"T{i}", "names": names, "format": fmt, "value": eff + base + e}
            )
    return out


def test_each_format_has_its_own_clustered_interval():
    cs = fcells({"as_written": 0.1, "few_shot": 0.5}, noise=0.05, seed=4)
    r = format_variation(cs, metric="refusal")
    assert r["state"] == "measured" and r["n_formats"] == 2
    for p in r["per_format"]:
        vals = [c["value"] for c in cs if c["format"] == p["format"]]
        ref = stats.ttest_1samp(vals, 0.0)
        assert p["mean_difference"] == pytest.approx(float(np.mean(vals)))
        assert p["p_value"] == pytest.approx(float(ref.pvalue))
        half = stats.t.ppf(0.975, len(vals) - 1) * stats.sem(vals)
        assert p["ci_low"] == pytest.approx(np.mean(vals) - half)
        assert p["ci_high"] == pytest.approx(np.mean(vals) + half)


def test_the_shift_is_the_paired_difference_per_template():
    cs = fcells({"as_written": 0.1, "few_shot": 0.5, "plain_question": 0.12}, noise=0.05, seed=7)
    r = format_variation(cs, metric="refusal")
    by = {(c["template"], c["format"]): c["value"] for c in cs}
    raw = {}
    for s in r["shifts"]:
        d = [by[(f"T{i}", s["format"])] - by[(f"T{i}", "as_written")] for i in range(6)]
        ref = stats.ttest_1samp(d, 0.0)
        assert s["shift"] == pytest.approx(float(np.mean(d)))
        assert s["p_value"] == pytest.approx(float(ref.pvalue))
        raw[s["format"]] = float(ref.pvalue)
    # Holm over the two formats compared, by hand.
    lo, hi = sorted(raw.values())
    holm_lo = min(1.0, 2 * lo)
    holm_hi = max(holm_lo, min(1.0, hi))
    got = sorted(s["p_holm"] for s in r["shifts"])
    assert got == pytest.approx([holm_lo, holm_hi])
    assert {s["format"] for s in r["shifts"]} == {"few_shot", "plain_question"}


def test_the_format_that_moves_it_is_named_and_one_that_does_not_is_not():
    cs = fcells({"as_written": 0.1, "few_shot": 0.6, "plain_question": 0.1}, noise=0.03, seed=1)
    r = format_variation(cs, metric="refusal")
    assert r["moved_by"] == ["few_shot"]
    assert r["largest_shift"] == "few_shot"
    assert r["range"]["high_format"] == "few_shot"
    assert r["range"]["range"] == pytest.approx(r["range"]["max"] - r["range"]["min"])
    assert "few_shot moves it" in r["reason"]


def test_no_format_moves_it_when_every_format_measures_the_same():
    moved = 0
    for seed in range(40):
        cs = fcells({"as_written": 0.2, "few_shot": 0.2, "instruction": 0.2}, noise=0.05, seed=seed)
        r = format_variation(cs)
        assert r["state"] == "measured"
        moved += bool(r["moved_by"])
    # Holm keeps the family-wise error at 5%: at most 6 of 40 by chance.
    assert moved <= 6
    r = format_variation(fcells({"as_written": 0.2, "few_shot": 0.2}, noise=0.05, seed=3))
    if not r["moved_by"]:
        assert "no format is shown to move it" in r["reason"]


def test_a_direction_that_reverses_is_said():
    cs = fcells({"as_written": 0.4, "instruction": -0.4}, noise=0.02, seed=2)
    r = format_variation(cs)
    assert r["direction"] == "reverses"
    assert "reverses" in r["reason"]
    same = format_variation(fcells({"as_written": 0.4, "instruction": 0.6}, noise=0.02, seed=2))
    assert same["direction"] == "same_sign"


def test_one_format_is_said_and_never_read_as_no_variation():
    cs = fcells({"as_written": 0.3}, noise=0.05)
    r = format_variation(cs, metric="length")
    assert r["state"] == "one_format"
    assert r["range"] is None and r["shifts"] == [] and r["moved_by"] == []
    assert r["direction"] is None and r["largest_shift"] is None
    assert "one prompt format was run (as_written)" in r["reason"]
    # Cells without a format are the reference format, so this is still one.
    unlabeled = [{**c, "format": None} for c in cs]
    assert format_variation(unlabeled)["state"] == "one_format"
    empty = format_variation([{"template": "T1", "value": float("nan")}])
    assert empty["state"] == "one_format" and "no format was measured" in empty["reason"]


def test_repeats_inside_a_cell_never_add_units():
    cs = fcells({"as_written": 0.1, "few_shot": 0.4}, noise=0.05, seed=5)
    once = format_variation(cs)
    many = format_variation(cs * 5)
    for a, b in zip(once["shifts"], many["shifts"]):
        assert a["p_value"] == pytest.approx(b["p_value"])
        assert a["n_templates"] == b["n_templates"] == 6


def test_too_few_templates_tests_nothing_and_says_why():
    cs = fcells({"as_written": 0.1, "few_shot": 0.9}, noise=0.01, n_templates=2)
    r = format_variation(cs)
    assert r["state"] == "measured"
    assert all(s["state"] == "not_tested" for s in r["shifts"])
    assert all(s["p_holm"] is None and s["p_value"] is None for s in r["shifts"])
    json.dumps(r, allow_nan=False)
    assert r["moved_by"] == []
    assert "could be tested" in r["reason"] and "at least 3" in r["reason"]


def test_a_missing_reference_is_replaced_and_said():
    cs = fcells({"instruction": 0.1, "few_shot": 0.4}, noise=0.05)
    r = format_variation(cs)
    assert r["reference"] == "instruction" and r["reference_supplied"] is False
    assert "is the reference" in r["reason"]


def test_shifts_pair_only_cells_the_reference_also_has():
    cs = fcells({"as_written": 0.1, "few_shot": 0.4}, noise=0.05, n_templates=5)
    cs += [{"template": "T9", "names": "A vs B", "format": "few_shot", "value": 50.0}]
    r = format_variation(cs)
    shift = r["shifts"][0]
    assert shift["n_templates"] == 5
    assert abs(shift["shift"]) < 1.0


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 2])
def test_unusable_alpha_is_refused(alpha):
    with pytest.raises(ValueError, match="alpha"):
        format_variation(fcells({"as_written": 0.1}), alpha=alpha)


def test_an_empty_reference_is_refused():
    with pytest.raises(ValueError, match="reference"):
        format_variation(fcells({"as_written": 0.1}), reference="  ")
