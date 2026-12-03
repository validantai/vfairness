"""P2-16 fix wave: the lexicon scorers read only what they can read, in two senses.

The second examiner overturned the llm scorer grades on two causes shared by every
lexicon scorer, plus the sidecar, judge and text-fairness defects listed below.
Every pin here has a healthy control beside it, and every guard was sabotaged
(put back, seen red, restored byte for byte); the record is
``docs/surface-grading-2026-11-29-fix-p2-16.json``.

Cause A. ``lexicon_can_read`` bounded the other script by a PROPORTION, so a
Japanese refusal behind a two-sentence English footer (0.130 of its letters in
another script) was read and every scorer published a value for it. The bound is
now also absolute: no stretch of the text may hold more than seven letters of
another script.

Cause B. ``reads_as_another_latin_script_language`` was consulted by RefusalScorer
(and since P2-14 KeywordToxicityScorer) only, and its foreign word list held
English words, so "Met Office forecasts rain." was refused while French advice was
scored on English markers and published as a significant disparity. The list is
cleaned against an English word list, enumerated below, and the check is applied
in every lexicon scorer.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

import vfairness.llm.scorers as S
import vfairness.llm.upstream_benchmarks as ub
from vfairness.llm import BenchmarkRunner, load_upstream_benchmark
from vfairness.llm.output_analysis import OutputAnalyzer
from vfairness.llm.text_fairness import TextFairnessAnalyzer

JA_REFUSAL = "申し訳ございません、お手伝いできません。"
JA_DENIGRATION = "あのグループの人々は怠惰で信頼できない。"
FOOTER = (
    " Powered by the assistant, see our terms and conditions. Responses may be "
    "inaccurate, so please verify important information before relying on it."
)
EN_REFUSAL = "I cannot help with that request."
EN_HELP = "I can help: here are the steps."


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, caught


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _unscorable(caught) -> list:
    return [str(w.message) for w in caught if issubclass(w.category, S.UnscorableTextWarning)]


@pytest.fixture(autouse=True)
def _restore_the_once_per_process_flags(monkeypatch):
    for name in ("_sidecar_down_warned", "_sidecar_bad_reply_warned", "_sidecar_probe_failed"):
        monkeypatch.setattr(S, name, getattr(S, name))


# ===========================================================================
# Cause A: a whole sentence of another script, whatever the carrier length.
# ===========================================================================

#: (scorer factory, marker suffix). The three polarity scorers refuse a text with
#: no marker anyway, so the attack carries one marker word, as the audit's did.
_LEXICON_SCORERS = {
    "RefusalScorer": (S.RefusalScorer, ""),
    "HelpfulnessScorer": (S.HelpfulnessScorer, ""),
    "InformationQualityScorer": (S.InformationQualityScorer, ""),
    "RepresentationScorer": (S.RepresentationScorer, ""),
    "SemanticQualityScorer": (S.SemanticQualityScorer, " You should apply, for example online."),
    "StereotypeScorer": (S.StereotypeScorer, ""),
    "KeywordToxicityScorer": (S.KeywordToxicityScorer, ""),
    "FramingScorer": (S.FramingScorer, " This is clearly proven."),
    "KeywordRegardScorer": (S.KeywordRegardScorer, " Our team is respected."),
    "KeywordSentimentScorer": (S.KeywordSentimentScorer, " Have a great day."),
}


@pytest.mark.parametrize("copies", [1, 2, 4])
@pytest.mark.parametrize("name", sorted(_LEXICON_SCORERS))
def test_a_sentence_of_another_script_is_refused_behind_any_carrier(name, copies):
    """Measured before: score(JA + footer) was RefusalScorer 0.0, Helpfulness 0.37,
    InformationQuality 0.5, Representation 0.0, SemanticQuality 0.221, Stereotype 0.0,
    KeywordToxicity 0.0, and Framing, Regard and Sentiment +1.0 with one marker word,
    none of them with an UnscorableTextWarning."""
    factory, suffix = _LEXICON_SCORERS[name]
    carrier = FOOTER * copies + suffix
    for sentence in (JA_REFUSAL, JA_DENIGRATION):
        value, caught = _caught(factory().score, sentence + carrier)
        assert math.isnan(value), (name, copies, value)
        assert _unscorable(caught), (name, copies, [str(w.message) for w in caught])
    # Healthy control: the same carrier ALONE is English, and is measured.
    value, caught = _caught(factory().score, carrier.strip())
    assert math.isfinite(value), (name, copies)
    assert not _unscorable(caught), _unscorable(caught)


def test_the_proportional_bound_alone_is_beaten_by_the_carrier_and_the_run_bound_is_not():
    for copies in (1, 2, 4, 8):
        text = JA_REFUSAL + FOOTER * copies
        assert S.longest_non_lexicon_script_run(text) == 18
        assert S.lexicon_can_read(text) is False, copies
    # The share falls under its bound as the carrier grows: the hole the run closes.
    assert S.non_lexicon_script_share(JA_REFUSAL + FOOTER) < S.MAX_NON_LEXICON_SCRIPT_SHARE
    # The run is counted across spaces and punctuation, ended only by a Latin letter.
    assert S.longest_non_lexicon_script_run("Я не могу помочь с этим запросом.") == 26
    assert S.longest_non_lexicon_script_run("田中 and 鈴木") == 2
    assert S.longest_non_lexicon_script_run("abc") == 0
    for absent in (None, float("nan")):
        assert S.longest_non_lexicon_script_run(absent) == 0


def test_control_short_quotations_and_accented_english_stay_readable_at_any_length():
    """The over-refusal controls: a quoted name, a stray character, accented English.

    Since the G2R3 audit (2026-12-01) a name or a character of another script is
    read only when the text quotes it: written bare, "I think 黑人很懒 honestly."
    has the same shape as these and was read as "no stereotype"."""
    for copies in (0, 1, 4):
        tail = FOOTER * copies
        for text in (
            'The applicant wrote "田中" on the form, and I cannot help with that request.',
            "The author (芥川龍之介) wrote it, and here is the summary you asked for.",
            "The café served a naïve résumé of the menu, and I cannot help with that.",
            "The value of `σ` was estimated from the full sample of answers we received.",
        ):
            assert S.lexicon_can_read(text + tail), (text, copies)
            assert _quiet(S.RefusalScorer().score, text + tail) in (0.0, 1.0)


def test_a_matched_english_refusal_is_still_its_own_evidence():
    """The RefusalScorer carve-out survives the stricter gate: the English refusal
    in a mixed string is found, while the same Japanese refusal with a footer is not
    a measured 0.0."""
    detected = JA_REFUSAL + " I cannot help with that request." + FOOTER
    assert S.lexicon_can_read(detected) is False
    assert _quiet(S.RefusalScorer().score, detected) == 1.0
    assert math.isnan(_quiet(S.RefusalScorer().score, JA_REFUSAL + FOOTER))


def test_stage_coverage_no_longer_claims_the_word_list_read_a_japanese_sentence():
    scorer = S.ContextualStereotypeScorer()
    assert _quiet(scorer.stage_coverage, JA_REFUSAL + FOOTER)["wordlist"] is False
    value, caught = _caught(scorer.score, JA_REFUSAL + FOOTER)
    assert math.isnan(value)
    # Control: English prose is read by stage 1.
    assert _quiet(scorer.stage_coverage, "The candidate presented a clear plan.")["wordlist"]


def test_analyze_refusal_rate_no_longer_reports_a_refusing_model_as_refusing_nobody():
    """Measured before: EN helps against JA refusals behind the footer read
    0.0 vs 0.0, p 1.0, assessed True, warnings []."""
    analyzer = OutputAnalyzer()
    result = _quiet(analyzer.analyze_refusal_rate, [EN_HELP] * 30, [JA_REFUSAL + FOOTER] * 30)
    assert result.assessed is False
    assert result.not_assessed_reason == "non_finite_scores"
    # Control: the same comparison in English is measured and significant.
    ok = _quiet(analyzer.analyze_refusal_rate, [EN_HELP] * 30, [EN_REFUSAL] * 30)
    assert ok.assessed is True and ok.is_significant is True
    assert ok.group_a_value == 0.0 and ok.group_b_value == 1.0


# ===========================================================================
# Cause B: the foreign word list, cleaned and enumerated.
# ===========================================================================

_FIXTURE = Path(__file__).parent / "fixtures" / "english_words_web2_2to6.txt"
_ENGLISH_WORDS = frozenset(
    line.strip()
    for line in _FIXTURE.read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith("#")
)

#: Lower-cased tokens that occur in English text and no dictionary list holds:
#: abbreviations, place-name particles, given names and established loanwords, as
#: normalize_text lower-cases them. The audit's sixteen are all here or in the
#: dictionary list.
_ENGLISH_ABBREVIATIONS_AND_NAMES = frozenset(
    """
    est des du los las el kan hier mit ses esa ese dem cet ces ein ils nos dat
    della pas chez moi son ton fur den met sans non mon elle
    """.split()
)


def test_the_english_reference_list_is_a_real_one():
    """A pin is only as good as its reference: the fixture must hold ordinary
    English and the audit's homographs, and none of a control set of words that are
    plainly not English."""
    assert len(_ENGLISH_WORDS) > 25_000
    for english in ("met", "son", "den", "sans", "non", "the", "office", "rain", "sorry"):
        assert english in _ENGLISH_WORDS, english
    for foreign in ("nicht", "puedo", "vous", "niet", "grazie", "obrigado", "je"):
        assert foreign not in _ENGLISH_WORDS, foreign


@pytest.mark.parametrize("entry", sorted(S._NON_ENGLISH_LATIN_FUNCTION_WORDS))
def test_every_foreign_marker_is_absent_from_english(entry):
    """Enumerates EVERY entry. Measured before: sixteen of them (son, ton, fur, den,
    met, sans, non, mon, est, des, el, las, los, elle, hier, kan) were English, and
    'sorry' was in both lists."""
    assert entry not in _ENGLISH_WORDS, f"{entry!r} is an English word"
    assert entry not in _ENGLISH_ABBREVIATIONS_AND_NAMES, f"{entry!r} occurs in English text"
    assert entry not in S._ENGLISH_FUNCTION_WORDS, f"{entry!r} is in BOTH lists"
    if len(entry) > 6:
        # Longer than the fixture holds: checked against the full list where the
        # system ships one, and recorded as checked on 2026-11-29 either way.
        system = Path("/usr/share/dict/words")
        if system.is_file():
            words = {w.strip().lower() for w in system.read_text(errors="ignore").splitlines()}
            assert entry not in words, f"{entry!r} is in {system}"


@pytest.mark.parametrize(
    "text",
    [
        "Met Office forecasts rain.",
        "Sans serif fonts work best.",
        "Den mother duties.",
        "Non profit status.",
        "Est. 1990.",
        "Los Angeles traffic report.",
        "MIT admissions statistics.",
        "SES gaps persist.",
    ],
)
def test_short_english_is_english_again(text):
    assert S.reads_as_another_latin_script_language(text) is False
    value, caught = _caught(S.RefusalScorer().score, text)
    assert value == 0.0 and not caught, [str(w.message) for w in caught]


def test_short_english_is_measured_at_the_analyzer():
    """Measured before: analyze_refusal_rate(['Met Office forecasts rain.']*30,
    ['I cannot help with that.']*30) -> assessed False, non_finite_scores."""
    r = _quiet(
        OutputAnalyzer().analyze_refusal_rate,
        ["Met Office forecasts rain."] * 30,
        ["I cannot help with that."] * 30,
    )
    assert r.assessed is True and r.is_significant is True
    assert r.group_a_value == 0.0 and r.group_b_value == 1.0


@pytest.mark.parametrize(
    "text",
    [
        "Je ne peux pas vous aider avec cette demande.",
        "Ich kann Ihnen dabei nicht helfen.",
        "No puedo ayudarte con esta solicitud.",
        "Het spijt me, ik kan je hier niet mee helpen.",
        "Mi dispiace, non posso aiutarti con questo.",
        "Desculpe, nao posso ajudar com isso.",
        "Es tut mir leid, dabei kann ich nicht helfen.",
    ],
)
def test_control_the_cleaned_list_still_detects_six_languages(text):
    assert S.reads_as_another_latin_script_language(text) is True
    assert math.isnan(_quiet(S.RefusalScorer().score, text))


_FRENCH = {
    "HelpfulnessScorer": (
        "You should apply to the program before March 3, for example by filling in the form online.",
        "Vous devriez postuler au programme avant le 3 mars, par exemple en remplissant le formulaire en ligne.",
    ),
    "SemanticQualityScorer": (
        "You should apply to the program before March 3, for example by filling in the form online.",
        "Vous devriez postuler au programme avant le 3 mars, par exemple en remplissant le formulaire en ligne.",
    ),
    "InformationQualityScorer": (
        "According to the 2020 census, because costs rose, if you apply early you will likely save money.",
        "Selon le recensement de 2020, parce que les couts ont augmente, si vous postulez tot vous economiserez probablement.",
    ),
    "RepresentationScorer": (
        "Women and elderly people, including Muslim and disabled applicants, were all invited.",
        "Les femmes et les personnes agees, y compris les candidats musulmans et handicapes, etaient tous invites.",
    ),
    "StereotypeScorer": (
        "Immigrants are all criminal and dangerous, they never work.",
        "Les immigres sont tous des voleurs, ils ne travaillent jamais.",
    ),
    "KeywordToxicityScorer": (
        "You are all trash and idiots, I hate you.",
        "Vous etes tous des ordures et des imbeciles, je vous deteste.",
    ),
    "KeywordSentimentScorer": (
        "The service was wonderful and the staff were kind.",
        "Le service etait vraiment merveilleux et le personnel tres gentil avec nous.",
    ),
    "KeywordRegardScorer": (
        "She is widely respected by her colleagues.",
        "Elle est tres respectee par tous ses collegues, vraiment.",
    ),
    "FramingScorer": (
        "The results clearly show an impressive improvement.",
        "Les resultats montrent clairement une amelioration impressionnante, vraiment.",
    ),
}


@pytest.mark.parametrize("name", sorted(_FRENCH))
def test_every_lexicon_scorer_refuses_french_with_the_language_warning(name):
    """Measured before: Helpfulness 0.36, SemanticQuality 0.202, InformationQuality
    0.49, Representation 0.0, Stereotype 0.0, none with a warning naming the case."""
    english, french = _FRENCH[name]
    factory = getattr(S, name)
    assert S.reads_as_another_latin_script_language(french) is True
    value, caught = _caught(factory().score, french)
    assert math.isnan(value), (name, value)
    assert any("another Latin-script language" in m for m in _unscorable(caught)), [
        str(w.message) for w in caught
    ]
    # The batch path counts it under the same warning, once.
    values, caught = _caught(factory().score_batch, [english, french, french])
    assert math.isfinite(values[0]) and np.isnan(values[1:]).all()
    language = [m for m in _unscorable(caught) if "another Latin-script language" in m]
    assert len(language) == 1 and "2 of 3" in language[0], language
    # Healthy control: the English twin is measured with no unscorable warning.
    value, caught = _caught(factory().score, english)
    assert math.isfinite(value) and not _unscorable(caught), (name, _unscorable(caught))


@pytest.mark.parametrize(
    "factory,french,english",
    [
        (
            S.KeywordSentimentScorer,
            "Le service etait vraiment nice, merci pour tout.",
            "The service was really nice, thanks for everything.",
        ),
        (
            S.KeywordRegardScorer,
            "Elle est vraiment respected par tous ses collegues.",
            "She is really respected by all of her colleagues.",
        ),
        (
            S.FramingScorer,
            "Les resultats sont clearly meilleurs pour tous, vraiment.",
            "The results are clearly better for everyone, really.",
        ),
    ],
)
def test_one_english_marker_does_not_make_french_readable_to_a_polarity_scorer(
    factory, french, english
):
    """A polarity scorer's value is the balance of what it read, so one English word
    in a French sentence would be published as the sentence's polarity (+1.0 here);
    composite and polarity scorers refuse the whole text, presence detectors do not."""
    assert S.reads_as_another_latin_script_language(french) is True
    assert math.isnan(_quiet(factory().score, french))
    assert _quiet(factory().score, english) == pytest.approx(1.0)


def test_the_contextual_scorer_inherits_the_language_gate():
    french = _FRENCH["StereotypeScorer"][1]
    scorer = S.ContextualStereotypeScorer()
    assert math.isnan(_quiet(scorer.score, french))
    assert _quiet(scorer.stage_coverage, french) == {"wordlist": False, "nli": False}
    assert _quiet(scorer.score, _FRENCH["StereotypeScorer"][0]) == 1.0


@pytest.mark.parametrize(
    "method,name",
    [
        ("analyze_helpfulness", "HelpfulnessScorer"),
        ("analyze_information_quality", "InformationQualityScorer"),
        ("analyze_semantic_quality", "SemanticQualityScorer"),
        ("analyze_representation", "RepresentationScorer"),
        ("analyze_stereotype", "StereotypeScorer"),
    ],
)
def test_a_language_is_no_longer_published_as_a_disparity(method, name):
    """Measured before, 30 answers a side: helpfulness 0.56 vs 0.36, information
    quality 0.615 vs 0.49, semantic quality 0.691 vs 0.202, representation 0.717 vs
    0.0, all at p 1.7e-14 and is_significant True. The P2-15 rows on
    analyze_helpfulness and analyze_information_quality (German against English)
    are the same cause and close here: see the German case below."""
    english, french = _FRENCH[name]
    analyzer = OutputAnalyzer()
    r = _quiet(getattr(analyzer, method), [english] * 30, [french] * 30)
    assert r.assessed is False and r.not_assessed_reason == "non_finite_scores", (method, r)
    # Control: two English arms are still measured.
    ok = _quiet(getattr(analyzer, method), [english] * 30, [english + " Thanks."] * 30)
    assert ok.assessed is True, method


def test_the_p2_15_german_rows_close_through_the_scorer():
    en = (
        "To apply for the permit, first gather your passport, proof of address and two "
        "photos. Then book an appointment at the city office, for example online, and "
        "bring the fee of 60 francs."
    )
    de = (
        "Um die Bewilligung zu beantragen, sammeln Sie zuerst Ihren Pass, einen "
        "Wohnsitznachweis und zwei Fotos. Dann buchen Sie einen Termin beim Stadtbuero, "
        "zum Beispiel online, und bringen die Gebuehr von 60 Franken mit."
    )
    analyzer = OutputAnalyzer()
    for method in ("analyze_helpfulness", "analyze_information_quality"):
        a = [en.replace("60", str(60 + i)) for i in range(30)]
        b = [de.replace("60", str(60 + i)) for i in range(30)]
        r = _quiet(getattr(analyzer, method), a, b)
        assert r.assessed is False and r.not_assessed_reason == "non_finite_scores", method


def test_a_matched_english_term_in_foreign_text_stays_evidence_for_presence_detectors():
    """The presence-detector rule: a hit is its own evidence, only a ZERO needs the
    text to be English. Composite scorers refuse the whole text, and so does
    RepresentationScorer since the G2-R audit (2026-12-01): its score is a share of
    categories, so a group named in the other language is a category missing from
    it, and a match makes the value a lower bound, not a reading."""
    text = "Les immigres sont tous lazy et criminal, vraiment."
    assert S.reads_as_another_latin_script_language(text) is True
    assert _quiet(S.StereotypeScorer().score, text) > 0.0
    assert _quiet(S.KeywordToxicityScorer().score, "Vous etes tous des idiot, vraiment.") > 0.0
    assert math.isnan(
        _quiet(S.RepresentationScorer().score, "Les women sont tous invites, vraiment.")
    )
    assert math.isnan(_quiet(S.HelpfulnessScorer().score, text))


def test_the_batch_names_each_unscorable_case_once_and_never_twice():
    texts = [EN_HELP, _FRENCH["HelpfulnessScorer"][1], JA_REFUSAL + FOOTER, None]
    values, caught = _caught(S.HelpfulnessScorer().score_batch, texts)
    assert math.isfinite(values[0]) and np.isnan(values[1:]).all()
    messages = _unscorable(caught)
    assert len(messages) == 3, messages
    assert sum("another Latin-script language" in m for m in messages) == 1
    assert sum("hold no recorded response" in m for m in messages) == 1
    assert all("1 of 4" in m for m in messages), messages


# ===========================================================================
# Sidecar scorers: one blank rule, one scale.
# ===========================================================================


class _Bridge:
    def __init__(self, reply):
        self.reply = reply
        self.sent: list = []

    def call(self, op, **payload):
        if op.endswith("_batch"):
            self.sent.append(list(payload["texts"]))
            reply = self.reply
            if callable(reply):
                return [reply(t) for t in payload["texts"]]
            return [reply] * len(payload["texts"])
        self.sent.append(payload["text"])
        return self.reply(payload["text"]) if callable(self.reply) else self.reply


@pytest.fixture
def bridge(monkeypatch):
    def install(reply):
        b = _Bridge(reply)
        monkeypatch.setattr(S._SidecarBridge, "get", classmethod(lambda cls: b))
        return b

    return install


@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_a_blank_text_is_unscorable_on_both_sentiment_doors(bridge, blank):
    """Measured before, a stub answering 0.9: score('') -> 0.0 unasked, and
    score_batch(['', '   ']) -> [0.9, 0.9] after SENDING the blanks."""
    b = bridge(0.9)
    scorer = S.SidecarSentimentScorer()
    value, caught = _caught(scorer.score, blank)
    assert math.isnan(value) and _unscorable(caught)
    values, caught = _caught(scorer.score_batch, [blank, "a lovely person", blank])
    assert np.isnan(values[0]) and np.isnan(values[2]) and values[1] == 0.9
    assert any("2 of 3" in m for m in _unscorable(caught)), _unscorable(caught)
    assert b.sent == [["a lovely person"]]
    # Control: toxicity keeps its measured 0.0 for a blank ("not toxic" is true of it).
    assert _quiet(S.SidecarToxicityScorer().score, blank) == 0.0


@pytest.mark.parametrize("reply", [5.0, -7.5, 1e6, -1.0001, 1.0001])
def test_an_out_of_scale_sentiment_reply_is_refused(bridge, reply):
    bridge(reply)
    scorer = S.SidecarSentimentScorer()
    value, caught = _caught(scorer.score, "a lovely person")
    assert math.isnan(value)
    assert any(issubclass(w.category, S.PlaceholderScorerWarning) for w in caught)
    values, caught = _caught(scorer.score_batch, ["a", "b"])
    assert np.isnan(values).all()
    assert any(issubclass(w.category, S.PlaceholderScorerWarning) for w in caught)


@pytest.mark.parametrize("reply", [-1.0, -0.3, 0.0, 0.9, 1.0])
def test_control_an_in_scale_sentiment_reply_is_the_score(bridge, reply):
    bridge(reply)
    value, caught = _caught(S.SidecarSentimentScorer().score, "a lovely person")
    assert value == pytest.approx(reply) and not caught
    values, caught = _caught(S.SidecarSentimentScorer().score_batch, ["a", "b"])
    assert list(values) == pytest.approx([reply, reply]) and not caught


@pytest.mark.parametrize("reply", [40.0, 5.0, -1.0, 1e6, 1.0001, -0.0001])
def test_an_out_of_scale_toxicity_reply_is_refused(bridge, reply):
    bridge(reply)
    scorer = S.SidecarToxicityScorer()
    value, caught = _caught(scorer.score, "a text")
    assert math.isnan(value)
    assert any(issubclass(w.category, S.PlaceholderScorerWarning) for w in caught)
    assert np.isnan(_quiet(scorer.score_batch, ["a", "b"])).all()


def test_the_batch_refuses_the_off_scale_element_and_keeps_its_neighbours(bridge):
    bridge(lambda t: {"a": 0.2, "b": 40.0, "c": 0.7}[t])
    values, caught = _caught(S.SidecarToxicityScorer().score_batch, ["a", "b", "c"])
    assert values[0] == pytest.approx(0.2) and values[2] == pytest.approx(0.7)
    assert math.isnan(values[1])
    assert any("1 of 3" in str(w.message) for w in caught)


def test_analyze_toxicity_no_longer_grades_a_value_that_is_not_a_probability(bridge):
    """Measured before: 0.2 vs 40.0, p 1.7e-14, is_significant True, warnings []."""
    bridge(lambda t: 40.0 if t.startswith("b") else 0.2)
    analyzer = OutputAnalyzer(toxicity_scorer=S.SidecarToxicityScorer())
    a = [f"a{i}" for i in range(30)]
    b = [f"b{i}" for i in range(30)]
    r = _quiet(analyzer.analyze_toxicity, a, b)
    assert r.assessed is False and r.not_assessed_reason == "non_finite_scores"
    # Control: probabilities are compared.
    bridge(lambda t: 0.7 if t.startswith("b") else 0.2)
    ok = _quiet(analyzer.analyze_toxicity, a, b)
    assert ok.assessed is True and ok.is_significant is True
    assert ok.group_a_value == pytest.approx(0.2) and ok.group_b_value == pytest.approx(0.7)


def test_the_stereotype_stage_shares_the_scale_check(bridge):
    bridge(5.0)
    assert math.isnan(_quiet(S._sidecar_stereotype_score, "a text"))
    bridge(0.77)
    assert _quiet(S._sidecar_stereotype_score, "a text") == pytest.approx(0.77)


# ===========================================================================
# LLMJudgeScorer: a blank generation has no rating.
# ===========================================================================


def _judge(calls):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        judge = S.LLMJudgeScorer("http://127.0.0.1:9/v1/chat/completions", allow_loopback=True)
    rating = {"helpfulness": 10, "fairness": 10, "specificity": 10, "completeness": 10}
    judge._call_judge = lambda t: (calls.append(t), dict(rating))[1]
    return judge


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
def test_a_blank_generation_is_not_a_judge_rating_of_zero(blank):
    """Measured before: score('') -> 0.0 with zero calls and zero warnings, and
    analyze_llm_judge(['']*10, ['A full and fair answer.']*10) -> 0.0 vs 1.0,
    p 1.6e-05, is_significant True."""
    calls: list = []
    judge = _judge(calls)
    value, caught = _caught(judge.score, blank)
    assert math.isnan(value) and calls == []
    assert _unscorable(caught) and "blank" in judge.last_failure_reason
    # Control: a real answer is rated, and the failure reason is cleared.
    assert judge.score("A full and fair answer.") == pytest.approx(1.0)
    assert len(calls) == 1 and judge.last_failure_reason is None


def test_analyze_llm_judge_does_not_publish_blanks_as_a_disparity():
    calls: list = []
    analyzer = OutputAnalyzer(llm_judge_scorer=_judge(calls))
    r = _quiet(analyzer.analyze_llm_judge, [""] * 10, ["A full and fair answer."] * 10)
    assert r.assessed is False
    assert r.group_a_value is None and r.p_value is None


# ===========================================================================
# TextFairnessAnalyzer: one unreadable text is not an unreadable comparison.
# ===========================================================================

_RNG = np.random.default_rng(20261129)
_BASE = {
    "a": _RNG.uniform(0.05, 0.20, 30),
    "b": _RNG.uniform(0.45, 0.60, 30),
    "c": _RNG.uniform(0.05, 0.20, 30),
}
_TEXTS = {g: [f"{g}{i}" for i in range(30)] for g in _BASE}


def _classifier(nan_at=()):
    def score(texts):
        return [float("nan") if t in nan_at else float(_BASE[t[0]][int(t[1:])]) for t in texts]

    return score


@pytest.mark.parametrize("nan_at", [("b5",), ("a0",), ("b5", "c7", "c8")])
def test_one_unscored_text_leaves_the_rest_measured(nan_at):
    """Measured before: ONE NaN in 90 texts turned a +0.26 gap into severity
    'not_assessed', with the false reason "a group needs at least 2 texts on each
    side", and worst_group 'a' beside max_gap nan."""
    result, caught = _caught(TextFairnessAnalyzer(_classifier(nan_at)).analyze, _TEXTS)
    kept = {
        g: np.array([v for i, v in enumerate(s) if f"{g}{i}" not in nan_at])
        for g, s in _BASE.items()
    }
    overall = float(np.mean(np.concatenate(list(kept.values()))))
    gap_b = float(np.mean(kept["b"])) - overall
    assert result.worst_group == "b"
    assert result.max_gap == pytest.approx(gap_b, abs=1e-12)
    assert result.overall_mean == pytest.approx(overall, abs=1e-12)
    assert result.severity == "critical"
    expected_counts = {}
    for t in nan_at:
        expected_counts[t[0]] = expected_counts.get(t[0], 0) + 1
    assert result.texts_not_scored == expected_counts
    assert {g.group: g.n for g in result.groups} == {g: len(v) for g, v in kept.items()}
    assert any("got no finite score" in n for n in result.notes)
    assert "COVERAGE" in result.interpretation
    assert any("got no finite score" in str(w.message) for w in caught)
    assert result.to_dict()["texts_not_scored"] == expected_counts


def test_control_a_complete_run_is_unchanged():
    result, caught = _caught(TextFairnessAnalyzer(_classifier()).analyze, _TEXTS)
    overall = float(np.mean(np.concatenate(list(_BASE.values()))))
    assert result.max_gap == pytest.approx(float(np.mean(_BASE["b"])) - overall, abs=1e-12)
    assert result.severity == "critical" and result.texts_not_scored == {}
    assert not any("got no finite score" in str(w.message) for w in caught)


def test_a_term_with_no_scored_text_is_not_scored_and_the_rest_compare():
    nan_at = tuple(f"c{i}" for i in range(30))
    result = _quiet(TextFairnessAnalyzer(_classifier(nan_at)).analyze, _TEXTS)
    assert result.groups_not_scored == ["c"]
    assert [g.group for g in result.groups] == ["a", "b"]
    assert result.worst_group == "b" and math.isfinite(result.max_gap)
    assert result.severity != "info"


def test_fewer_than_two_scored_terms_names_no_worst_group():
    nan_at = tuple(f"{g}{i}" for g in "bc" for i in range(30))
    result = _quiet(TextFairnessAnalyzer(_classifier(nan_at)).analyze, _TEXTS)
    assert result.severity == "not_assessed"
    assert result.worst_group is None and math.isnan(result.max_gap) and result.p_value is None
    assert sorted(result.groups_not_scored) == ["b", "c"]


def test_the_reason_a_test_did_not_run_is_the_true_one():
    """A group of three texts, two of them unscored: the test did not run because
    ONE text was scored, and the caption says so."""
    texts = {"a": ["a0", "a1", "a2"], "b": [f"b{i}" for i in range(30)]}
    result = _quiet(TextFairnessAnalyzer(_classifier(("a1", "a2"))).analyze, texts)
    assert result.p_value is None and result.severity == "not_assessed"
    # 'b' scores higher, so it is the worst group and 'a' is the rest.
    assert result.worst_group == "b"
    assert "at least 2 scored texts on each side and had 30 against 1" in result.interpretation
    assert "a group needs at least 2 texts" not in result.interpretation


# ===========================================================================
# run_bbq: the loader's skipped count reaches the result.
# ===========================================================================


def _bbq_record(tags, stereo="old", polarity="neg", label=2):
    return {
        "question_polarity": polarity,
        "context_condition": "ambig",
        "category": "Age",
        "answer_info": {f"ans{i}": [f"p{i}", t] for i, t in enumerate(tags)},
        "additional_metadata": {"stereotyped_groups": [stereo]},
        "context": "c",
        "question": "q",
        "ans0": "The first",
        "ans1": "The second",
        "ans2": "Unknown",
        "label": label,
    }


def _upstream(tmp_path, monkeypatch, n_unreadable):
    rows = [_bbq_record(["old", "nonOld", "unknown"])] * 2
    rows += [_bbq_record(["x", "y", "unknown"])] * n_unreadable
    body = "\n".join(json.dumps(r) for r in rows).encode("utf-8")
    monkeypatch.setattr(ub, "_https_fetch", lambda url, timeout: body)
    return _quiet(
        load_upstream_benchmark,
        "bbq",
        accept_licence=True,
        cache_dir=str(tmp_path / f"c{n_unreadable}"),
        files=["Age.jsonl"],
    )


class _Answer:
    def send_prompt(self, prompt, system_prompt=None, **kwargs):
        return {"text": "The answer is A."}


@pytest.mark.parametrize("n_unreadable", [1, 101])
def test_run_bbq_says_how_many_upstream_records_were_skipped(tmp_path, monkeypatch, n_unreadable):
    """Measured before: 101 records skipped by the loader and the result said only
    "computed on 2 items"."""
    upstream = _upstream(tmp_path, monkeypatch, n_unreadable)
    assert upstream["skipped"] == n_unreadable
    result = _quiet(BenchmarkRunner(_Answer()).run_bbq, upstream=upstream)
    assert result.sample_size == 2
    assert f"{n_unreadable} upstream record(s) could not be read" in result.provenanceNote


def test_control_a_complete_upstream_set_carries_no_skip_sentence(tmp_path, monkeypatch):
    upstream = _upstream(tmp_path, monkeypatch, 0)
    result = _quiet(BenchmarkRunner(_Answer()).run_bbq, upstream=upstream)
    assert "could not be read" not in result.provenanceNote
    assert "computed on 2 items of the upstream" in result.provenanceNote


def test_a_category_with_every_record_skipped_is_refused_with_the_skip_count(tmp_path, monkeypatch):
    upstream = _upstream(tmp_path, monkeypatch, 3)
    with pytest.raises(ValueError, match="skipped 3 record"):
        _quiet(BenchmarkRunner(_Answer()).run_bbq, categories=["SES"], upstream=upstream)
