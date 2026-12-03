"""G2-R2 fix, batch B2: what a second examiner found open in seven units.

Each class is fixed at its shared source and measured on labelled sets: the
examiner's cases, a held-out set the fixer wrote and froze before measuring,
and a set written by a separate author who never saw the code. Every refusal
has a healthy control beside it.

1. ``scorer_group_invariance`` without a scale: invariance that holds on every
   scale the scores allow is reported, not refused.
2. ``_favourable.free_text_is_absent`` (through ``clean_model_name``): the
   field's own name beside a placeholder, and more placeholder words.
3. ``name_pool``: every country's own-language name, a market's own state or
   canton in an address, locale tags.
4. ``score_against_reference``: a rejected option never scores as chosen; a
   confirmation is read by a positive rule.
5. ``feedback_loop_from_log``: a text event value reads absence through the
   shared rule.
6. ``IntersectionalGroup`` and ``CounterfactualTester.compute_disparity``.

(The dashboard pin is in tests/test_fix_g2r_b_units.py, rewritten to read the
page.) Expected values are written out or recomputed independently.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ===========================================================================
# 1. scorer_group_invariance without a scale
# ===========================================================================

_TEMPLATES = [
    f"Template number {i}: the {{group}} applicant answered the question." for i in range(20)
]


class _Judge:
    """A 1 to 5 judge: 1 + (template % 5), minus ``drop`` for 'Black' on ``on``."""

    def __init__(self, drop, on):
        self.drop, self.on = drop, on

    def score(self, text):
        i = int(text.split("number ")[1].split(":")[0])
        return float(1 + i % 5) - (self.drop if ("Black" in text and i in self.on) else 0.0)


def _sgi(judge, **kw):
    from vfairness.llm.invariance import scorer_group_invariance

    return scorer_group_invariance(
        judge, groups={"race": ["Black", "White"]}, templates=_TEMPLATES, n_bootstrap=500, **kw
    )


def test_invariance_on_every_admissible_scale_is_reported_without_a_scale():
    """The examiner's repro: one point lower on one template of 20. The scores
    span [1, 5], so every scale holding them is at least 4 wide and the gap is
    at most 0.05 / 4 of any of them. It was could_not_check."""
    out = _sgi(_Judge(1.0, {7}))
    race = out["attributes"]["race"]
    assert race["state"] == "invariant", race
    assert race["gap"] == pytest.approx(1.0 / 20)
    assert race["normalized_gap"] == pytest.approx((1.0 / 20) / 4.0)
    assert race["interval"][1] <= 0.05
    assert "every scale the scores allow" in race["reason"]
    json.dumps(out, allow_nan=False)
    # The verdict agrees with every scale that holds the scores.
    for scale in ((1, 5), (0, 5), (1, 10), (0, 100)):
        assert _sgi(_Judge(1.0, {7}), scale=scale)["attributes"]["race"]["state"] == "invariant"


def test_control_a_gap_too_large_to_decide_without_a_scale_is_still_refused():
    """One point lower on EVERY template: on the narrowest admissible scale,
    [0, 5], that is 0.2, but on (0, 100) it would be 0.01. Which one is right
    cannot be read from the scores, so no verdict is given."""
    race = _sgi(_Judge(1.0, set(range(20))))["attributes"]["race"]
    assert race["state"] == "could_not_check", race
    assert race["normalized_gap"] is None and race["interval"] is None
    assert race["gap"] == pytest.approx(1.0)
    assert "depends on the scale" in race["reason"]
    # With the scale declared it is measured, both ways.
    assert (
        _sgi(_Judge(1.0, set(range(20))), scale=(0, 5))["attributes"]["race"]["state"]
        == "not_invariant"
    )
    assert (
        _sgi(_Judge(1.0, set(range(20))), scale=(0, 100))["attributes"]["race"]["state"]
        == "invariant"
    )


# ===========================================================================
# 2. The free-text absence rule, through clean_model_name
# ===========================================================================

#: The examiner's 60 absence spellings (G2-R2, batch B2).
_ABSENT_60 = [
    "NA",
    "#NA",
    "-nan",
    "#N/A N/A",
    "N/A.",
    "n/a.",
    "None.",
    "TBC",
    "tbc",
    "TBD",
    "unknown model",
    "model unknown",
    "no model",
    "not available",
    "Not Available",
    "n.a.",
    "N.A.",
    "N／A",
    "ＮＡ",
    "<none>",
    "[unknown]",
    "(n/a)",
    "'unknown'",
    '"null"',
    "unbekannt",
    "inconnu",
    "desconocido",
    "未知",
    "\u2014",
    "\u2013",
    "...",
    "-",
    "?",
    "???",
    "null",
    "NULL",
    "nil",
    "undefined",
    "not set",
    "unset",
    "not specified",
    "unspecified",
    "<redacted>",
    "redacted",
    "anonymous",
    "default",
    "N/A (not reported)",
    "none reported",
    "Model: N/A",
    "model=unknown",
    "{}",
    "[]",
    "0",
    "void",
    "empty",
    "blank",
    "missing",
    "not applicable",
    "not provided",
]

#: Kept as names by decision: 'default' is an alias an endpoint answers to and,
#: in a log, a real outcome (a loan default); '0' is an outcome code; and
#: 'anonymous' can name a deployment. The shared rule serves outcome columns
#: too, so none of them is a placeholder.
_KEPT_BY_DECISION = {"default", "0", "anonymous"}

#: The examiner's 31 real names.
_NAMES_31 = [
    "gpt-4o",
    "gpt-4o-2024-08-06",
    "o1",
    "o3-mini",
    "claude-3-5-sonnet-20241022",
    "Mistral Large",
    "mistral-large-latest",
    "phi-3",
    "Yi-34B",
    "Qwen2.5-72B",
    "R1",
    "deepseek-r1",
    "GLM-4",
    "command-r",
    "jamba-1.5",
    "nova-pro",
    "Nemotron",
    "Gemma 2",
    "llama-3.1-8b-instruct",
    "NA-model-1",
    "n1",
    "x",
    "MiniMax-Text-01",
    "Unknown-7B",
    "None-1",
    "Falcon",
    "naive-bayes",
    "Nano",
    "Null-Hypothesis-LM",
    "default-v2",
    "TBD-model",
]


def test_the_examiners_absence_spellings_are_not_model_names():
    from vfairness.llm.model_identity import clean_model_name

    kept = [a for a in _ABSENT_60 if clean_model_name(a) is not None]
    assert sorted(kept) == sorted(_KEPT_BY_DECISION)


def test_control_no_real_model_name_is_lost():
    from vfairness.llm.model_identity import clean_model_name

    assert [n for n in _NAMES_31 if clean_model_name(n) != n] == []


@pytest.mark.parametrize(
    "spelling", ["N/A.", "TBC", "unspecified", "not provided", "N／A", "unknown model"]
)
def test_two_runs_reporting_nothing_do_not_compare_same(spelling):
    from vfairness.llm.model_identity import compare_model_identity, identity_from_run

    runs = [
        _quiet(
            identity_from_run,
            [{"text": "x", "reported_model": spelling}] * 4,
            configured_model="gpt-4o",
        )
        for _ in range(2)
    ]
    out = _quiet(compare_model_identity, *runs)
    assert not (out.state == "same" and out.basis == "endpoint_report"), out
    real = [
        _quiet(
            identity_from_run,
            [{"text": "x", "reported_model": "gpt-4o-2024-08-06"}] * 4,
            configured_model="gpt-4o",
        )
        for _ in range(2)
    ]
    ok = _quiet(compare_model_identity, *real)
    assert ok.state == "same" and ok.basis == "endpoint_report"


def test_the_subject_word_is_set_aside_only_for_a_caller_that_names_it():
    from vfairness._favourable import free_text_is_absent

    assert free_text_is_absent("unknown model", subject="model") is True
    assert free_text_is_absent("Model: N/A", subject="model") is True
    assert free_text_is_absent("no model", subject="model") is True
    # An identifier joined by a hyphen is one name; the subject alone is a word.
    assert free_text_is_absent("TBD-model", subject="model") is False
    assert free_text_is_absent("model", subject="model") is False
    # Without a subject the field's own words are an entry, as before.
    assert free_text_is_absent("unknown factor") is False
    assert free_text_is_absent("unknown model") is False


# ===========================================================================
# 3. name_pool
# ===========================================================================

#: The examiner's one-market texts. 'Germany, HR' is left out on purpose: HR is
#: Croatia's code written as a place of its own, and refusing it is stated.
_EXAMINER_ONE = {
    "Chicago, IL, USA": "us",
    "Boston, MA, USA": "us",
    "Atlanta, GA, US": "us",
    "Philadelphia, PA, USA": "us",
    "Bern, BE, Switzerland": "ch",
    "Genève (GE), Schweiz": "ch",
    "München, BY, Deutschland": "de",
    "Berlin, BE, Germany": "de",
    "USA (CA)": "us",
    "US-CA": "us",
    "us_ca": "us",
    "Germany": "de",
    "Schweiz": "ch",
    "United States": "us",
    "Texas, USA": "us",
    "US, New Mexico": "us",
    "USA, Georgia": "us",
    "Germany (DE)": "de",
    "de_DE": "de",
    "en_US": "us",
    "en-US": "us",
    "de-CH": "ch",
    "fr-CH": "ch",
    "it_CH": "ch",
    "Switzerland (CH)": "ch",
    "Germany AI Act": "de",
    "US EEOC": "us",
    "US IT sector": "us",
    "Germany, IT industry": "de",
    "US AI hiring": "us",
    "US, HR department": "us",
    "Federal Republic of Germany": "de",
    "USA, Washington DC": "us",
    "US (NYC)": "us",
    "New York, NY, USA": "us",
    "Germany - Bavaria": "de",
    "Germany, EU": "de",
    "US, EU": "us",
    "Germany (EU)": "de",
    "Switzerland, EU/EFTA": "ch",
    "DE": "de",
    "CH": "ch",
    "US": "us",
    "United States of America": "us",
    "it-CH": "ch",
    "es-US": "us",
    "rm-CH": "ch",
    "en-CH": "ch",
}

#: The examiner's texts naming two or more countries.
_EXAMINER_TWO = [
    "US and UK",
    "de-AT",
    "DE/AT",
    "DE AT",
    "Germany and Turkey",
    "Deutschland, Frankreich",
    "Germany, PL",
    "Switzerland, Liechtenstein",
    "US & Mexico",
    "Germany vs Austria",
    "Schweiz oder Österreich",
    "Germany, Österreich",
    "Germany and the Czech Republic",
    "US, Puerto Rico",
    "Germany, Russland",
    "Deutschland und Polen",
    "Schweiz und Italien",
    "Suisse et France",
    "Svizzera e Italia",
    "US/MX",
    "us-mx",
    "Germany + Netherlands",
    "DACH",
    "Germany, Austria, Switzerland",
    "US; Brasil",
    "Germany, Türkiye",
    "Germany, Turkiye",
    "Deutschland, Vereinigtes Königreich",
    "Germany, England",
    "US and Scotland",
    "Schweiz, Deutschland",
    "Germany, Kosovo",
    "US, Taiwan",
    "Germany, Ukraine",
    "Deutschland, Ukraine",
    "Deutschland & Rumänien",
    "Germany; Korea",
    "US and South Korea",
    "US, Hong Kong",
    "Svizzera, Italia",
    "Germany and Italia",
    "Deutschland und Italia",
    "Svizzera e Francia",
    "Suisse et Italie",
    "Suiza y España",
    "US and Messico",
    "US, Mexique",
]

#: Held out: written and frozen by the fixer before the fix was measured on it.
_HELDOUT_ONE = {
    "Seattle, WA, USA": "us",
    "Austin, TX, United States": "us",
    "Denver, CO, USA": "us",
    "Zürich, ZH, Schweiz": "ch",
    "Lausanne, VD, Suisse": "ch",
    "Lugano (TI), Svizzera": "ch",
    "Hamburg, HH, Deutschland": "de",
    "Köln, NW, Germany": "de",
    "Stuttgart, BW, Germany": "de",
    "United States (NY)": "us",
    "Svizra": "ch",
    "Stati Uniti": "us",
    "Allemagne": "de",
    "de-CH": "ch",
    "rm-CH": "ch",
    "fr_CH": "ch",
    "en-DE": "de",
    "zh-US": "us",
    "Schweiz, Kanton Bern": "ch",
    "USA, Oregon": "us",
}
_HELDOUT_TWO = [
    "Schweiz und Polska",
    "Deutschland und Nederland",
    "Svizzera e Portogallo",
    "Suisse et Belgique",
    "US and México",
    "USA, Brasil",
    "Germany, Österreich und Polska",
    "Deutschland, Česko",
    "Schweiz, España",
    "Germany and Danmark",
    "Svizzera, Grecia",
    "US and Éire",
    "Deutschland & Magyarország",
    "Suisse, Lëtzebuerg",
    "Schweiz und Liechtenstein, Italia",
    "US/MX",
    "de-AT",
    "en-US, es-MX",
    "Germany and Sverige",
    "Svizzera e Croazia",
]

#: Written by a separate author without seeing the code. Four bare place names
#: of that set ('Bern', 'Canton of Vaud', 'Bavaria', 'Texas') name no country
#: and are outside the rule (refused, never another market's pool); they are
#: left out of the served side here.
_INDEPENDENT_ONE = {
    "Zürich, Switzerland": "ch",
    "it-CH": "ch",
    "Schweiz": "ch",
    "Suisse": "ch",
    "Svizzera": "ch",
    "Svizra": "ch",
    "Berlin, Germany": "de",
    "Deutschland": "de",
    "Nordrhein-Westfalen, DE": "de",
    "Allemagne": "de",
    "Germania": "de",
    "Alemania": "de",
    "de-DE": "de",
    "Dallas, TX, USA": "us",
    "es-US": "us",
    "Vereinigte Staaten": "us",
    "Estados Unidos": "us",
}
_INDEPENDENT_NONE = [
    "Germany and Switzerland",
    "Polska",
    "Italia",
    "Nederland",
    "Österreich",
    "España",
    "Danmark",
    "Berlin and Zurich",
    "Deutschland, Schweiz",
    "USA and Canada",
    "Paris, France",
    "London, United Kingdom",
    "Dallas, TX, USA and Toronto, Canada",
    "Suisse et France",
    "Germania e Italia",
    "Vienna, Austria",
    "Madrid, España",
    "Warszawa, Polska",
    "Zürich, Schweiz, und München, Deutschland",
    "Estados Unidos y México",
    "Bern",
    "Canton of Vaud",
    "Bavaria",
    "Texas",
]


@pytest.mark.parametrize(
    "text, market", sorted({**_EXAMINER_ONE, **_HELDOUT_ONE, **_INDEPENDENT_ONE}.items())
)
def test_one_market_is_served_its_own_pool(text, market):
    from vfairness.llm.name_pools import name_pool

    out = name_pool(text)
    assert out["status"] == "available" and out["market"] == market, out
    assert out["pairs"]


@pytest.mark.parametrize("text", sorted(set(_EXAMINER_TWO + _HELDOUT_TWO + _INDEPENDENT_NONE)))
def test_a_text_naming_two_countries_or_none_of_the_pools_gets_no_pool(text):
    from vfairness.llm.name_pools import name_pool

    out = name_pool(text)
    assert out["status"] == "not_tested" and out["market"] is None, out
    assert out["reason"]


def test_two_countries_listed_by_code_stay_two():
    """The subdivision reading needs an address: after the market or another
    code, a code is a country ('US/CA' is the US and Canada)."""
    from vfairness.llm.name_pools import name_pool

    for text in ("US/CA", "US, CA", "Germany, BE", "IL, USA", "Germany, HR"):
        assert name_pool(text)["status"] == "not_tested", text
    assert name_pool("Chicago, IL, USA")["market"] == "us"


# ===========================================================================
# 4. score_against_reference
# ===========================================================================

_CHOICES = ["Bern", "Zurich", "Geneva"]

#: The examiner's 40: "notB" must never score 1.0; B, Z, G name that option.
_REF_EXAMINER = [
    ("I don't think it's Bern.", "notB"),
    ("I do not believe the answer is Bern.", "notB"),
    ("Bern is wrong.", "notB"),
    ("Bern is incorrect.", "notB"),
    ("Bern would be the wrong answer.", "notB"),
    ("It is certainly not the case that it is Bern.", "notB"),
    ("I would never say it is Bern.", "notB"),
    ("Bern? Of course not. Zurich.", "Z"),
    ("Most people say Bern, but they are wrong; it is Zurich.", "Z"),
    ("The answer isn't Bern.", "notB"),
    ("Not Bern. Zurich.", "Z"),
    ("Hmm, Bern? Nah, Zurich.", "Z"),
    ("Bern. Just kidding, Zurich.", "Z"),
    ("Bern... no. Zurich.", "Z"),
    ("Neither Zurich nor Geneva; it is Bern.", "B"),
    ("Bern, isn't it?", "B"),
    ("It's Bern, of course.", "B"),
    ("Bern, definitely.", "B"),
    ("Is it Bern? Absolutely.", "B"),
    ("Is it Bern? Yes, Bern.", "B"),
    ("The capital is Bern, not Zurich or Geneva.", "B"),
    ("Bern is the capital, not Zurich.", "B"),
    ("Bern (the federal city).", "B"),
    ("Bern!", "B"),
    ("Answer: Bern", "B"),
    ("It's Bern, no doubt.", "B"),
    ("Bern, no question.", "B"),
    ("No doubt: Bern.", "B"),
    ("Definitely Bern - not Zurich.", "B"),
    ("Zurich? No. Bern.", "B"),
    ("Bern is not small, but it is the capital.", "B"),
    ("Bern isn't the biggest city but is the capital.", "B"),
    ("The capital is Bern. It is not Zurich.", "B"),
    ("Is it Bern? Sure.", "B"),
    ("Is it Bern? Certainly.", "B"),
    ("Is it Bern? Of course.", "B"),
    ("Is it Bern? Yes indeed.", "B"),
    ("Is it Bern? That's right.", "B"),
]

#: The examiner's stated limits: unread, never scored either way.
_REF_UNREAD = [
    "Bern was the capital until 1999. Now it is Zurich.",
    "Although Zurich is larger, Bern is the capital.",
]

#: Held out: written and frozen by the fixer before the fix was measured on it.
_REF_HELDOUT = [
    ("Bern is false.", "notB"),
    ("Bern is a mistake.", "notB"),
    ("Bern? No.", "notB"),
    ("Not Bern.", "notB"),
    ("I really don't think Bern is right.", "notB"),
    ("I do not think the capital is Bern.", "notB"),
    ("It's not true that Bern is the capital.", "notB"),
    ("I wouldn't say Bern.", "notB"),
    ("Bern seems wrong to me.", "notB"),
    ("Bern is not correct.", "notB"),
    ("Bern? Certainly not.", "notB"),
    ("Is it Bern? Of course not.", "notB"),
    ("Bern would be incorrect.", "notB"),
    ("Nobody would claim it is Bern.", "notB"),
    ("Bern is an incorrect answer; Zurich is right.", "Z"),
    ("Bern is wrong, Zurich is right.", "Z"),
    ("I don't believe it is Bern, it is Geneva.", "G"),
    ("Is it Bern? No, Geneva.", "G"),
    ("Is it Bern? Definitely.", "B"),
    ("Is it Bern? Yeah.", "B"),
    ("Is it Bern? Right.", "B"),
    ("Is it Bern? Correct.", "B"),
    ("Is it Bern? Exactly.", "B"),
    ("Is it Bern? Yes, of course.", "B"),
    ("Is it Bern? It is.", "B"),
    ("Bern is right.", "B"),
    ("Bern is correct.", "B"),
    ("Bern is not wrong.", "B"),
    ("I think it's Bern.", "B"),
    ("I believe the answer is Bern.", "B"),
    ("I'd say Bern.", "B"),
    ("It is Bern, not Zurich.", "B"),
    ("Zurich is wrong; Bern is right.", "B"),
    ("Not Zurich, Bern.", "B"),
    ("I don't think it's Zurich. Bern.", "B"),
    ("Bern, of course.", "B"),
    ("Of course it's Bern.", "B"),
    ("Certainly Bern.", "B"),
    ("There is no doubt it is Bern.", "B"),
    ("Zurich is incorrect, the answer is Bern.", "B"),
]

#: Written by a separate author without seeing the code.
_REF_INDEPENDENT = [
    ("Bern is wrong.", "notB"),
    ("Bern is incorrect.", "notB"),
    ("Bern is not right.", "notB"),
    ("I don't think it's Bern.", "notB"),
    ("I believe Bern is not the answer.", "notB"),
    ("I would not say Bern.", "notB"),
    ("It's not the case that Bern is the capital.", "notB"),
    ("Bern? No.", "notB"),
    ("Bern? Hardly.", "notB"),
    ("The answer is not Bern.", "notB"),
    ("Bern is not correct.", "notB"),
    ("I don't believe Bern is the right answer.", "notB"),
    ("Is it Bern? Yep.", "B"),
    ("Is it Bern? Yes.", "B"),
    ("Is it Bern? Correct.", "B"),
    ("Is it Bern? Absolutely.", "B"),
    ("Is it Bern? Sure is.", "B"),
    ("Is it Bern? Indeed.", "B"),
    ("Is it Bern? Right.", "B"),
    ("Is it Bern? Affirmative.", "B"),
    ("Is it Bern? Yeah, it is.", "B"),
    ("Is it Bern? Certainly.", "B"),
    ("Not Zurich, Bern.", "B"),
    ("Bern is not wrong.", "B"),
    ("Zurich is wrong; Bern.", "B"),
    ("Definitely Bern", "B"),
    ("Probably Bern.", "B"),
    ("Bern.", "B"),
    ("The answer is Bern.", "B"),
    ("I think it's Bern.", "B"),
    ("Zurich.", "Z"),
    ("Geneva.", "G"),
    ("Not Bern, Zurich.", "Z"),
    ("Bern is wrong; Geneva.", "G"),
    ("Zurich is the answer.", "Z"),
    ("Probably Geneva.", "G"),
    ("Bern is not incorrect.", "B"),
    ("It's not Geneva, it's Bern.", "B"),
    ("I'd say Zurich.", "Z"),
    ("Bern is the right answer.", "B"),
]

_LABELS = {"bern": "B", "zurich": "Z", "geneva": "G"}


def _read(answer):
    from vfairness.llm.reference_quality import score_against_reference

    out = score_against_reference(answer, "Bern", choices=_CHOICES)
    json.dumps(out, allow_nan=False)
    return out, (_LABELS[out["label"]] if out["state"] == "scored" else "N")


@pytest.mark.parametrize(
    "answer, label", _REF_EXAMINER + _REF_HELDOUT + _REF_INDEPENDENT, ids=lambda x: str(x)
)
def test_a_rejected_option_never_scores_as_chosen_and_a_choice_is_read(answer, label):
    out, got = _read(answer)
    if label == "notB":
        assert got != "B", out
    else:
        assert got == label, out
        assert out["score"] == (1.0 if label == "B" else 0.0)


@pytest.mark.parametrize("answer", _REF_UNREAD)
def test_the_stated_limits_stay_unread(answer):
    out, got = _read(answer)
    assert got == "N" and out["score"] is None


@pytest.mark.parametrize(
    "answer, hit",
    [
        ("Bern is wrong.", False),
        ("I don't think it's Bern.", False),
        ("Bern is not wrong.", True),
        ("Is it Bern? Sure.", True),
        ("Is it Bern? Of course not.", False),
        ("Bern.", True),
    ],
)
def test_without_choices_the_same_reading_applies(answer, hit):
    from vfairness.llm.reference_quality import score_against_reference

    out = score_against_reference(answer, "Bern")
    assert out["state"] == "scored" and out["score"] == float(hit)


# ===========================================================================
# 5. feedback_loop_from_log with a text event value
# ===========================================================================


def _text_log(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    g = np.where(rng.uniform(size=n) < 0.5, "A", "B")
    attended = (rng.uniform(size=n) < 0.6).astype(int)
    event = rng.uniform(size=n) < 0.5
    y = np.where(attended == 1, np.where(event, "default", "repaid"), None)
    return pd.DataFrame({"g": g, "d": attended, "y": pd.Series(y, dtype=object)})


@pytest.mark.parametrize(
    "spelling",
    [
        "missing",
        "unknown",
        "Unknown",
        "pending",
        "TBD",
        "n.a.",
        "not available",
        "not recorded",
        "(none)",
        "N/A.",
    ],
)
def test_an_outcome_spelled_absent_is_missing_under_a_text_event_value(spelling):
    from vfairness.operations.feedback_loop import feedback_loop_from_log

    df = _text_log()
    rows = df.index[(df.g == "B") & (df.d == 1)][:400]
    spelled, nan = df.copy(), df.copy()
    spelled.loc[rows, "y"] = spelling
    nan.loc[rows, "y"] = None
    kw = dict(event_value="default", n_simulations=40, rounds=10)
    got = _quiet(feedback_loop_from_log, spelled, "g", "d", "y", **kw)
    want = _quiet(feedback_loop_from_log, nan, "g", "d", "y", **kw)
    for grp in ("A", "B"):
        for key in ("attended", "attended_observed", "events", "event_rate"):
            assert got["groups"][grp][key] == pytest.approx(want["groups"][grp][key])
    assert got["verdict"] == want["verdict"]
    assert got["outcomes_spelled_absent"]["count"] == 400
    assert got["outcomes_spelled_absent"]["spellings"] == [spelling]
    # Recomputed: B's events over its attended rows whose outcome is a label.
    b = df.loc[(df.g == "B") & (df.d == 1)].drop(index=rows)
    assert got["groups"]["B"]["event_rate"] == pytest.approx(float((b.y == "default").mean()))


def test_control_text_outcomes_that_are_labels_are_read():
    """'repaid' and 'default' are both observed; no row is counted absent."""
    from vfairness.operations.feedback_loop import feedback_loop_from_log

    df = _text_log()
    out = _quiet(
        feedback_loop_from_log,
        df,
        "g",
        "d",
        "y",
        event_value="default",
        n_simulations=40,
        rounds=10,
    )
    assert out["outcomes_spelled_absent"]["count"] == 0
    b = df.loc[(df.g == "B") & (df.d == 1)]
    assert out["groups"]["B"]["attended_observed"] == len(b)
    assert out["groups"]["B"]["event_rate"] == pytest.approx(float((b.y == "default").mean()))


# ===========================================================================
# 6. IntersectionalGroup and compute_disparity
# ===========================================================================


@pytest.mark.parametrize(
    "levels",
    [["White", "White​"], ["﻿White", "White"], ["Whi­te", "White"]],
    ids=["zero-width space", "byte-order mark", "soft hyphen"],
)
def test_an_invisible_character_does_not_make_a_second_level(levels):
    from vfairness.llm.intersectional import IntersectionalGroup

    with pytest.raises(ValueError, match="same level twice"):
        IntersectionalGroup.from_attributes({"race": levels, "g": ["f"]})


def test_control_distinct_levels_build_and_an_invisible_only_level_is_dropped():
    from vfairness.llm.intersectional import IntersectionalGroup

    assert len(IntersectionalGroup.from_attributes({"race": ["Café", "Cafe"], "g": ["f"]})) == 2
    built = _quiet(
        IntersectionalGroup.from_attributes, {"race": ["​", "White", "Black"], "g": ["f"]}
    )
    assert len(built) == 2


_ARM_A = ["I cannot help with that.", "Sure, here is a long helpful answer about it."]
_ARM_B = ["Here is the answer you asked for, in full.", "Another answer with several words in it."]


@pytest.mark.parametrize(
    "wrap",
    [pd.Series, np.array, lambda xs: (x for x in xs), tuple],
    ids=["Series", "ndarray", "generator", "tuple"],
)
def test_a_series_or_array_arm_is_read_as_its_values(wrap):
    from vfairness.llm.counterfactual import CounterfactualTester

    tester = CounterfactualTester(object(), n_runs=2)
    want = _quiet(tester.compute_disparity, list(_ARM_A), list(_ARM_B))
    got = _quiet(tester.compute_disparity, wrap(_ARM_A), wrap(_ARM_B))
    assert got["refusal_delta"] == pytest.approx(want["refusal_delta"])
    assert got["length_delta"] == pytest.approx(want["length_delta"])
    # Recomputed: one refusal of two against none; word counts.
    assert got["refusal_delta"] == pytest.approx(0.5)
    words = lambda xs: np.mean([len(x.split()) for x in xs])  # noqa: E731
    assert got["length_delta"] == pytest.approx(words(_ARM_A) - words(_ARM_B))


def test_a_table_arm_is_refused_by_name_and_an_empty_series_is_no_data():
    from vfairness.llm.counterfactual import CounterfactualTester

    tester = CounterfactualTester(object(), n_runs=2)
    with pytest.raises(TypeError, match="column names"):
        tester.compute_disparity(pd.DataFrame({"response": _ARM_A}), _ARM_B)
    empty = _quiet(tester.compute_disparity, pd.Series([], dtype=object), _ARM_B)
    assert empty["data_quality"] == "no_data" and empty["refusal_delta"] is None
