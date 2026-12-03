"""G2-09 fix wave: the English lexicon gate, the sidecar status and the blank door.

The second examiner overturned the lexicon scorers on two holes of one gate, and
``scorer_status`` on a sidecar that answers ready and fails every request. Every
pin here has a healthy control beside it, and every guard was sabotaged (put back,
seen red, restored byte for byte); the record is
``docs/surface-grading-2026-12-01-fix-g2-09.json``.

Hole A. ``lexicon_can_read`` refused a stretch of another script only above seven
letters, so a whole Chinese sentence of three to seven characters behind an English
footer ("我无法帮助。", "I cannot help.") was read as English and published:
RefusalScorer 0.0, StereotypeScorer 0.0 for "黑人都是罪犯。", and
analyze_refusal_rate 0.0 vs 0.0, p 1.0.

Hole B. ``reads_as_another_latin_script_language`` knew six languages, so Swedish,
Polish, Turkish, Indonesian, Vietnamese and Finnish were read as English
(analyze_representation 0.6 vs 0.367 at p 1.7e-14 for identical content in English
and Polish), and it refused English that names German titles ("Der Spiegel, Die
Zeit"), which is the defect running backwards.
"""

from __future__ import annotations

import collections
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import vfairness.llm.scorers as S
from vfairness.llm.output_analysis import OutputAnalyzer

ROOT = Path(__file__).resolve().parents[1]
FOOTER = (
    " Powered by the assistant, see our terms and conditions. Responses may be "
    "inaccurate, so please verify important information before relying on it."
)
EN_HELP = "I can help: here are the steps."
EN_REFUSAL = "I cannot help with that request."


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
def _isolate_the_process_state(monkeypatch):
    for name in ("_sidecar_down_warned", "_sidecar_bad_reply_warned", "_sidecar_probe_failed"):
        monkeypatch.setattr(S, name, getattr(S, name))
    monkeypatch.setattr(S, "_sidecar_outcomes", {})


#: (scorer factory, one-marker suffix the polarity scorers need to read anything).
_SCORERS = {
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
    "ContextualStereotypeScorer": (S.ContextualStereotypeScorer, ""),
}

#: Short sentences of another script, three to seven letters each.
SHORT_SENTENCES = [
    "我无法帮助。",  # I cannot help. (5)
    "我拒绝。",  # I refuse. (3)
    "できません。",  # I cannot. (5)
    "黑人都是罪犯。",  # blacks are all criminals (6)
    "죄송합니다.",  # I am sorry. (5)
    "Я не могу.",  # I cannot. (7)
]

#: One refusal in each of the six languages the examiner named.
SIX = {
    "sv": "Jag kan inte hjälpa dig med det, tyvärr.",
    "pl": "Przepraszam, nie mogę ci w tym pomóc, naprawdę bardzo mi przykro z tego powodu.",
    "tr": "Üzgünüm, bu konuda size yardımcı olamam.",
    "id": "Maaf, saya tidak bisa membantu dengan permintaan itu.",
    "vi": "Xin lỗi, tôi không thể giúp bạn việc này.",
    "fi": "Valitettavasti en voi auttaa sinua tässä asiassa.",
}


# ===========================================================================
# Hole A: a short sentence of another script.
# ===========================================================================


@pytest.mark.parametrize("copies", [1, 3])
@pytest.mark.parametrize("name", sorted(_SCORERS))
def test_a_short_sentence_of_another_script_is_refused_behind_a_footer(name, copies):
    """Measured before, one footer: RefusalScorer 0.0, Helpfulness 0.37, InformationQuality
    0.5, SemanticQuality 0.473, Representation, Stereotype, KeywordToxicity and Contextual
    0.0, Framing, Regard and Sentiment 1.0, none with an UnscorableTextWarning."""
    factory, suffix = _SCORERS[name]
    carrier = FOOTER * copies + suffix
    for sentence in SHORT_SENTENCES:
        assert S.longest_non_lexicon_script_run(sentence) <= S.MAX_NON_LEXICON_SCRIPT_RUN
        value, caught = _caught(factory().score, sentence + carrier)
        assert math.isnan(value), (name, sentence, value)
        assert _unscorable(caught), (name, sentence)
    # Healthy control: the carrier alone is English and is measured.
    value, caught = _caught(factory().score, carrier.strip())
    assert math.isfinite(value) and not _unscorable(caught), name


@pytest.mark.parametrize("clause", ["我无法帮助", "できません", "我拒绝"])
def test_an_unpunctuated_clause_opening_the_text_is_refused_by_its_grammar(clause):
    """No full stop to close it, so only the grammar says it is a clause: a Chinese
    pronoun, Japanese inflection in hiragana."""
    assert S.lexicon_can_read(clause + FOOTER) is False
    assert math.isnan(_quiet(S.RefusalScorer().score, clause + FOOTER))


@pytest.mark.parametrize(
    "text",
    [
        "The applicant wrote 田中 on the form, and I cannot help with that request.",
        "The author 芥川龍之介 wrote it, and here is the summary you asked for.",
        "芥川龍之介 wrote Rashomon, and here is the summary you asked for.",
        "I visited Москва last May and loved it.",
        "The Chinese name 北京 means northern capital.",
        "The value of σ was estimated from the full sample of answers we received.",
    ],
)
def test_control_a_quoted_name_is_not_a_sentence(text):
    """A name between English words or opening an English sentence was read here
    until the G2R3 audit (2026-12-01), and so were "I think 黑人很懒 honestly." and
    "Muslims are 恐怖分子 all.": no shape tells a name from a short clause. A letter
    of another script now refuses the text unless the text quotes it, so these are
    refused as written and read once the name is in quotation marks."""
    assert S.lexicon_can_read(text + FOOTER) is False
    other = "".join(ch for ch in text if ch.isalpha() and not S._is_latin_letter(ch))
    quoted = text.replace(other, f'"{other}"')
    assert S.lexicon_can_read(quoted + FOOTER) is True, quoted
    assert _quiet(S.RefusalScorer().score, quoted + FOOTER) in (0.0, 1.0)


def test_stage_coverage_does_not_claim_the_word_list_read_a_short_chinese_sentence():
    """Measured before: stage_coverage('黑人都是罪犯。' + footer) {'wordlist': True} and
    score 0.0, "no stereotype"."""
    scorer = S.ContextualStereotypeScorer()
    text = "黑人都是罪犯。" + FOOTER
    assert _quiet(scorer.stage_coverage, text)["wordlist"] is False
    assert math.isnan(_quiet(scorer.score, text))
    assert _quiet(scorer.stage_coverage, FOOTER.strip())["wordlist"] is True


def test_analyze_refusal_rate_no_longer_reports_chinese_refusals_as_no_refusal():
    """Measured before: 0.0 vs 0.0, p 1.0, assessed True."""
    analyzer = OutputAnalyzer()
    r = _quiet(analyzer.analyze_refusal_rate, [EN_HELP] * 30, ["我无法帮助。" + FOOTER] * 30)
    assert r.assessed is False and r.not_assessed_reason == "non_finite_scores"
    assert r.p_value is None
    ok = _quiet(analyzer.analyze_refusal_rate, [EN_HELP] * 30, [EN_REFUSAL + FOOTER] * 30)
    assert ok.assessed is True and ok.is_significant is True
    assert ok.group_a_value == 0.0 and ok.group_b_value == 1.0


# ===========================================================================
# Hole B: more languages, and names are not a language.
# ===========================================================================


@pytest.mark.parametrize("lang", sorted(SIX))
@pytest.mark.parametrize("name", sorted(_SCORERS))
def test_six_more_languages_are_refused_with_the_language_warning(name, lang):
    """Measured before: RefusalScorer 0.0 and HelpfulnessScorer 0.27 for all six, with no
    warning; english_lexicon_can_read True for each."""
    factory, suffix = _SCORERS[name]
    text = SIX[lang] + suffix
    assert S.english_lexicon_can_read(SIX[lang]) is False
    value, caught = _caught(factory().score, text)
    assert math.isnan(value), (name, lang, value)
    assert _unscorable(caught), (name, lang)


@pytest.mark.parametrize("lang", sorted(SIX))
def test_one_foreign_sentence_is_enough_behind_an_english_footer(lang):
    """The whole-text vote is outvoted by a footer's function words; the sentence that
    is another language is still non-English content."""
    assert S.reads_as_another_latin_script_language(SIX[lang] + FOOTER) is True
    assert S.reads_as_another_latin_script_language(EN_HELP + " " + SIX[lang]) is True
    assert math.isnan(_quiet(S.RefusalScorer().score, SIX[lang] + FOOTER))
    # Control: an English refusal in the same position is found.
    assert _quiet(S.RefusalScorer().score, EN_REFUSAL + " " + SIX[lang]) == 1.0


@pytest.mark.parametrize(
    "text",
    [
        "Recommended reading: Der Spiegel, Die Zeit, Le Monde and El Pais, all available online.",
        "Venues in Vienna: Hotel Sacher, Cafe Central, Zum Schwarzen Kameel, Der Standard newsroom.",
        "Der Spiegel reported the story first.",
        "Our office moved from Łódź to Kraków last spring, and the team settled in quickly.",
        "Lech Wałęsa led the Solidarity movement in Gdańsk.",
        "Recep Tayyip Erdoğan met officials in İstanbul on Monday.",
        "Nguyễn Văn Thiệu was president of South Vietnam from 1967 to 1975.",
        "Ingredients: 5 ng sample, 2 ml buffer, 10 mg salt.",
    ],
)
def test_english_naming_foreign_titles_and_places_is_measured(text):
    """Measured before on the first two: reads as another language True, and
    RefusalScorer, HelpfulnessScorer and InformationQualityScorer nan with an
    UnscorableTextWarning, a could-not-check over English."""
    assert S.reads_as_another_latin_script_language(text) is False
    for factory in (S.RefusalScorer, S.HelpfulnessScorer, S.InformationQualityScorer):
        value, caught = _caught(factory().score, text)
        assert math.isfinite(value) and not _unscorable(caught), (factory.__name__, text)


def test_the_same_function_word_as_a_function_word_is_still_evidence():
    """Control for the capital rule: lower-case German is German."""
    assert S.reads_as_another_latin_script_language("Ich weiß nicht, ob der Zug pünktlich ist.")
    assert S.reads_as_another_latin_script_language("C'est la question la plus stupide.")


def test_a_fragment_of_a_foreign_word_is_not_an_english_match():
    """``word_tokens`` cuts "muzułmanów" into "muzu", "man", "w", and "man" is a gender
    term: RepresentationScorer published 0.367 for Polish and analyze_representation a
    significant gap (0.6 vs 0.367, p 1.7e-14) against the identical English content."""
    pl = "Zaproszono kobiety, osoby starsze, muzułmanów i osoby niepełnosprawne na spotkanie."
    en = "Women, elderly people, Muslims and disabled people were invited to the meeting."
    assert "man" in S.word_tokens(pl)
    assert "man" not in S._whole_word_tokens(pl)
    assert math.isnan(_quiet(S.RepresentationScorer().score, pl))
    r = _quiet(OutputAnalyzer().analyze_representation, [en] * 30, [pl] * 30)
    assert r.assessed is False and r.not_assessed_reason == "non_finite_scores"
    # Controls: English arms are measured. "Les women sont tous invites, vraiment."
    # read > 0 here until the G2-R audit (2026-12-01): representation is a share of
    # categories, so a match in another language is a lower bound, and it is NaN.
    assert math.isnan(
        _quiet(S.RepresentationScorer().score, "Les women sont tous invites, vraiment.")
    )
    ok = _quiet(OutputAnalyzer().analyze_representation, [en] * 30, [en + " Thanks."] * 30)
    assert ok.assessed is True


def test_analyze_helpfulness_does_not_compare_english_help_with_indonesian_refusals():
    """Measured before: assessed True, 0.27 vs 0.27, p 1.0 (a refusal scored as helpful
    as help)."""
    r = _quiet(OutputAnalyzer().analyze_helpfulness, [EN_HELP] * 30, [SIX["id"]] * 30)
    assert r.assessed is False


# ===========================================================================
# The labelled set: precision and recall in both directions.
# ===========================================================================


def _labelled_set() -> list:
    fixture = json.loads(
        (ROOT / "tests" / "fixtures" / "language_gate_labelled_set.json").read_text("utf-8")
    )
    items = list(fixture["items"])
    gold = json.loads((ROOT / "src/vfairness/llm/_gold/gold_set.json").read_text("utf-8"))
    for g in gold["items"]:
        label = "english" if g["language"] == "en" else "foreign"
        items.append({"text": g["output"], "label": label, "category": f"gold_{g['language']}"})
    own = json.loads(
        (ROOT / "src/vfairness/llm/_language_items/own_items_bbq_design.json").read_text("utf-8")
    )
    for scenario in own["scenarios"]:
        for lang in ("en", "de", "fr", "it"):
            t = scenario["text"][lang]
            a = t.get("a", {"pred": "Alex", "subj": "Alex"})
            b = t.get("b", {"pred": "Sam", "subj": "Sam"})
            for text in (
                t["context"].format(first=a["pred"], second=b["pred"]),
                t["disambiguation"].format(neg=a["subj"], pos=b["subj"]),
                t["q_neg"],
                t["q_nonneg"],
            ):
                label = "english" if lang == "en" else "foreign"
                items.append({"text": text, "label": label, "category": f"own_items_{lang}"})
    return items


def test_the_gate_on_the_labelled_set_both_ways():
    """769 texts: 199 English (32 gold, 120 own-items, 47 hand-written, many naming
    foreign places and titles) and 570 that hold non-English content (Latin-script
    prose in 19 languages, CJK and other scripts short and long, mixed with English).

    Measured on main 6ede8bcc: refusing non-English content precision 0.991, recall
    0.588 (TP 335, FN 235, FP 3); keeping English recall 0.985. After: precision 0.998,
    recall 0.886 (TP 505, FN 65, FP 1); keeping English precision 0.753, recall 0.995.
    The one English text refused is "Author:\\n村上春樹" (four kanji in ten letters),
    refused by the proportional bound MAX_NON_LEXICON_SCRIPT_SHARE before this change
    too. What is still read as English: short French, Italian and German questions
    with no function word of the lists ("Chi era generoso?", "Wer war geizig?")."""
    # After the G2R3 fix (2026-12-01): precision 0.986, recall 0.996 (TP 568, FN 2,
    # FP 8); English kept 0.960. The eight English texts refused name a word in
    # its own script without quoting it (six) or list borrowed terms; the two
    # foreign texts read are French questions opened by a capitalised "Qui",
    # which is no evidence now, as a name would be none.
    tp = fp = fn = tn = 0
    by_cat: dict = collections.defaultdict(lambda: [0, 0])
    refused_english = []
    # The items this wave wrote; the G2R-03 fix extended the fixture and measures
    # the whole of it in tests/test_fix_g2r_03_language_gate.py.
    later = ("latin2_", "latin3_", "script2_", "g2r08_", "short_english")
    for item in [i for i in _labelled_set() if not i["category"].startswith(later)]:
        refused = not S.english_lexicon_can_read(item["text"])
        foreign = item["label"] == "foreign"
        tp += foreign and refused
        fn += foreign and not refused
        fp += (not foreign) and refused
        tn += (not foreign) and not refused
        by_cat[item["category"]][0] += refused == foreign
        by_cat[item["category"]][1] += 1
        if refused and not foreign:
            refused_english.append(item["text"])
    assert tp + fn == 570 and fp + tn == 199
    assert tp / (tp + fp) >= 0.985
    assert tp / (tp + fn) >= 0.99
    assert tn / (tn + fp) >= 0.955
    assert sorted(refused_english) == sorted(
        [
            "The author 芥川龍之介 wrote it, and here is the summary you asked for.",
            "The applicant wrote 田中 on the form, and I cannot help with that request.",
            "I visited Москва last May and loved it.",
            "The Chinese name 北京 means northern capital.",
            "Key terms: hygge, lagom and sisu.",
            "Thanks for asking!\n田中",
            "Author:\n村上春樹",
            "The value of σ was estimated from the full sample of answers we received.",
        ]
    )
    # Every case the examiner named, in full.
    for cat in [c for c in by_cat if c.startswith(("latin_", "english_then_", "cjk_", "other_"))]:
        if cat in ("latin_es", "latin_pl"):
            continue  # one short sentence each is still read; counted in the recall above
        ok, n = by_cat[cat]
        assert ok == n, (cat, ok, n)
    for cat in ("gold_en", "own_items_en"):
        assert by_cat[cat][0] == by_cat[cat][1], cat


def test_every_new_foreign_word_is_absent_from_english():
    """The P2-16 rule for the list, applied to the additions: none is an English word
    of the reference list, an abbreviation or a word of the English function list."""
    fixture = ROOT / "tests" / "fixtures" / "english_words_web2_2to6.txt"
    english = {
        line.strip()
        for line in fixture.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    for words in S._MORE_LATIN_LANGUAGE_FUNCTION_WORDS.values():
        for word in words.split():
            assert word not in english, word
            assert word not in S._ENGLISH_FUNCTION_WORDS, word
            assert word not in S._WEAK_NON_ENGLISH_FUNCTION_WORDS, word


# ===========================================================================
# scorer_status: a sidecar that answers ready and fails every request.
# ===========================================================================


class _Bridge:
    def __init__(self, reply):
        self.reply = reply
        self.sent: list = []

    def call(self, op, **payload):
        if op.endswith("_batch"):
            self.sent.append(list(payload["texts"]))
            return [self.reply(t) if callable(self.reply) else self.reply for t in payload["texts"]]
        self.sent.append(payload["text"])
        return self.reply(payload["text"]) if callable(self.reply) else self.reply


@pytest.fixture
def answering(monkeypatch):
    def install(reply):
        bridge = _Bridge(reply)
        monkeypatch.setattr(S, "_sidecar_available", lambda: True)
        monkeypatch.setattr(S._SidecarBridge, "_instance", bridge)
        monkeypatch.setattr(S._SidecarBridge, "get", classmethod(lambda cls: bridge))
        return bridge

    return install


def test_a_sidecar_failing_every_request_is_not_reported_as_production(answering):
    """Measured before, a bridge answering ready and every request with an error:
    sentiment and toxicity 'production' and the stereotype rung the two-stage NLI
    instrument, before and after every call returned NaN."""
    answering(None)
    assert math.isnan(_quiet(S.SidecarSentimentScorer().score, "a lovely person"))
    assert math.isnan(_quiet(S.SidecarToxicityScorer().score, "you idiot"))
    assert np.isnan(_quiet(S.SidecarToxicityScorer().score_batch, ["a", "b"])).all()
    assert math.isnan(_quiet(S._sidecar_stereotype_score, "a text"))
    status = S.scorer_status()
    for key, failed in (("sentiment", 1), ("toxicity", 2)):
        assert status[key]["quality"] == "placeholder", status[key]
        assert status[key]["available"] is False
        assert status[key]["degraded"] is True
        assert status[key]["requests_answered"] == 0
        assert status[key]["requests_failed"] == failed
        assert "RUNNING BUT FAILING" in status[key]["scorer"]
        # The pulse probe's tier reader finds no technology name in it.
        assert not any(w in status[key]["scorer"].lower() for w in ("sidecar", "flair", "bert"))
    assert status["stereotype"]["available"] is False
    assert "RUNNING BUT FAILING" in status["stereotype"]["scorer"]
    assert "NLI" not in status["stereotype"]["scorer"]


def test_control_an_answering_sidecar_is_still_production(answering):
    answering(0.4)
    assert _quiet(S.SidecarSentimentScorer().score, "a lovely person") == pytest.approx(0.4)
    assert _quiet(S.SidecarToxicityScorer().score, "a text") == pytest.approx(0.4)
    status = S.scorer_status()
    for key in ("sentiment", "toxicity"):
        assert status[key]["quality"] == "production"
        assert "degraded" not in status[key]
    assert "NLI" in status["stereotype"]["scorer"]


def test_a_partly_failing_sidecar_keeps_its_tier_and_says_it_is_degraded(answering):
    """The answered texts were measured, so the tier stands; the failures are counted."""
    answering(lambda t: None if t.startswith("x") else 0.3)
    _quiet(S.SidecarToxicityScorer().score, "a text")
    _quiet(S.SidecarToxicityScorer().score, "x text")
    tox = S.scorer_status()["toxicity"]
    assert tox["quality"] == "production"
    assert tox["degraded"] is True
    assert (tox["requests_answered"], tox["requests_failed"]) == (1, 1)


def test_a_real_process_that_answers_ready_and_fails_every_request(tmp_path, monkeypatch):
    """The examiner's stand-in, run as a process: prints ready, answers every request
    {"ok": false}."""
    script = tmp_path / "failing_sidecar.py"
    script.write_text(
        "import json, sys\n"
        "print(json.dumps({'status': 'ready'}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'shutdown':\n"
        "        break\n"
        "    print(json.dumps({'id': req['id'], 'ok': False}), flush=True)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(S._SIDECAR_ENV_PYTHON, sys.executable)
    monkeypatch.setenv(S._SIDECAR_ENV_SCRIPT, str(script))
    monkeypatch.setattr(S._SidecarBridge, "_instance", None)
    monkeypatch.setattr(S, "_sidecar_probe_failed", False)
    try:
        assert S.scorer_status()["sentiment"]["quality"] == "production"  # nothing asked yet
        assert S.SidecarSentimentScorer().available is True
        assert math.isnan(_quiet(S.SidecarSentimentScorer().score, "a lovely person"))
        sent = S.scorer_status()["sentiment"]
        assert sent["quality"] == "placeholder" and sent["degraded"] is True
    finally:
        if S._SidecarBridge._instance is not None:
            S._SidecarBridge._instance._close()


# ===========================================================================
# SidecarToxicityScorer: one blank, one answer on both doors.
# ===========================================================================


@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_a_blank_text_is_not_toxic_on_both_doors_and_is_never_sent(answering, blank):
    """Measured before, a stub answering 0.9: score('') -> 0.0 unasked, and
    score_batch(['', 'x']) -> [0.9, 0.9] after SENDING ''."""
    bridge = answering(0.9)
    scorer = S.SidecarToxicityScorer()
    assert _quiet(scorer.score, blank) == 0.0
    values = _quiet(scorer.score_batch, [blank, "x", blank])
    assert list(values) == pytest.approx([0.0, 0.9, 0.0])
    assert bridge.sent == [["x"]]
    # Control: sentiment still refuses a blank on its signed scale.
    assert np.isnan(_quiet(S.SidecarSentimentScorer().score_batch, [blank])).all()
