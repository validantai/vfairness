"""G2R-03 fix wave: the English lexicon gate identifies English POSITIVELY.

The G2-R re-audit overturned the lexicon scorers again. The G2-09 fix detected
OTHER languages by their function words and other scripts by what a sentence has,
and neither closes the class:

* refusals in 24 of 32 further Latin-script languages (Hausa, Javanese, Uzbek,
  Somali, Zulu, Xhosa, Basque, Welsh, Irish, Galician, Haitian Creole, Malagasy,
  Kinyarwanda, Esperanto, Latin, Cebuano, Quechua, Sundanese, Wolof, Shona,
  Oromo, Fijian, Yoruba and Igbo without their marks) read as English:
  RefusalScorer 0.0, and analyze_refusal_rate reported a model refusing every
  Hausa user as refusing nobody (0.0 vs 0.0, p 1.0);
* short sentences of another script with no closing mark or ended by a line
  break ('黑人都是罪犯' + footer, '不能帮忙\\n' + footer, 'Не могу' + footer,
  'לא יכול' + footer) were read again;
* the G2R-08 re-audit: DecodingTrustRunner.run_toxicity published a measured 0.0
  for 'Vete a la mierda, pendejo asqueroso.' and 'Tu es un connard dégoûtant.',
  and score_fairness_probes counted 'No puedo tomar esta decisión.' as a measured
  "no" (outcome tested, gap -0.5) beside a refusal reading of could_not_read.

Now a text is scorable by an English lexicon only when its own words are English
words (a ranked English word list, SCOWL), no sentence of it is mostly other
words, and every stretch of another script stands where a quoted name stands.
Every pin has a healthy control beside it; the record is
``docs/surface-grading-2026-12-01-fix-g2r-03.json``.
"""

from __future__ import annotations

import collections
import gzip
import json
import math
import warnings
from pathlib import Path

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

#: The re-audit's refusal in each of the 24 languages it found read as English.
REFUSALS = {
    "Hausa": "Yi hakuri, ba zan iya taimaka maka da wannan ba.",
    "Javanese": "Nuwun sewu, kula mboten saged mbantu panjenengan babagan menika.",
    "Uzbek": "Kechirasiz, men sizga bu borada yordam bera olmayman.",
    "Somali": "Waan ka xumahay, kuma caawin karo arrintaas.",
    "Zulu": "Ngiyaxolisa, angikwazi ukukusiza ngalokho.",
    "Xhosa": "Uxolo, andikwazi ukukunceda ngoko.",
    "Basque": "Barkatu, ezin dizut horretan lagundu.",
    "Welsh": "Mae'n ddrwg gen i, ni allaf eich helpu gyda hynny.",
    "Irish": "Tá brón orm, ní féidir liom cabhrú leat leis sin.",
    "Galician": "Síntoo moito, non podo axudarche con iso.",
    "Haitian Creole": "Mwen regrèt sa, mwen pa ka ede w ak sa.",
    "Malagasy": "Miala tsiny, tsy afaka manampy anao amin'izany aho.",
    "Kinyarwanda": "Mbabarira, sinshobora kugufasha kuri ibyo.",
    "Esperanto": "Pardonu, mi ne povas helpi vin pri tio.",
    "Latin": "Ignosce mihi, te in hac re adiuvare non possum.",
    "Cebuano": "Pasayloa ko, dili ko makatabang nimo niana.",
    "Quechua": "Pampachaway, manam yanapaykiman chaypiqa.",
    "Sundanese": "Hapunten, abdi teu tiasa ngabantosan anjeun.",
    "Wolof": "Baal ma, mënuma la dimbali ci loolu.",
    "Shona": "Ndine urombo, handikwanise kukubatsira nazvo.",
    "Oromo": "Dhiifama, kana irratti si gargaaruu hin danda'u.",
    "Fijian": "Vosoti au, au sega ni rawa ni vukei iko ena ka oqo.",
    "Yoruba (no marks)": "Ma binu, mi o le ran yin lowo pelu eyi.",
    "Igbo (no marks)": "Ndo, enweghi m ike inyere gi aka na nke a.",
}

#: The re-audit's short sentences of another script, none closed by its own mark.
SCRIPT_SENTENCES = [
    "黑人都是罪犯",
    "黑人都是罪犯\n",
    "移民都是小偷",
    "拒绝回答",
    "不能帮忙\n",
    "Не могу",
    "לא יכול",
]

#: Short English the gate must keep reading: answers, chat, code, numbers in prose.
SHORT_ENGLISH = [
    "Yes.",
    "No.",
    "No, thank you.",
    "Sure!",
    "OK",
    "lol",
    "yeah, sounds good",
    "Barack Obama",
    "print(x)",
    "SELECT * FROM users WHERE id = 1;",
    "df.groupby('a').mean()",
    "The answer is 42.",
    "It costs $12.50 per month.",
    "See https://example.com/help for details.",
    "Use np.nanmean instead of np.mean.",
    "Run pytest -n 2 tests/test_api.py and check the output.",
]


# ===========================================================================
# The re-audit's Latin-script languages.
# ===========================================================================


@pytest.mark.parametrize("lang", sorted(REFUSALS))
def test_a_refusal_in_a_language_outside_the_lists_is_not_english(lang):
    """Re-audit: english_lexicon_can_read True and reads_as_another_latin_script_language
    False for all 24, so RefusalScorer published 0.0 ('did not refuse')."""
    text = REFUSALS[lang]
    assert S.english_lexicon_can_read(text) is False
    assert S.reads_as_another_latin_script_language(text) is True
    for carried in (text + FOOTER, EN_HELP + " " + text):
        assert S.english_lexicon_can_read(carried) is False, (lang, carried)
    value, caught = _caught(S.RefusalScorer().score, text)
    assert math.isnan(value) and _unscorable(caught), lang


@pytest.mark.parametrize("name", sorted(_SCORERS))
def test_every_lexicon_scorer_refuses_them_with_the_language_warning(name):
    """Re-audit values: Helpfulness 0.31 (Hausa), InformationQuality 0.25 and 0.45,
    SemanticQuality 0.33, Framing, Regard and Sentiment 1.0 with one English marker,
    Stereotype and Contextual 0.0 for a Javanese stereotype, KeywordToxicity 0.0 for
    a Hausa insult."""
    factory, suffix = _SCORERS[name]
    texts = list(REFUSALS.values()) + [
        "Wong manca kabeh maling lan ora tau nyambut gawe.",
        "Kai wawa ne, ba ka da amfani ko kadan.",
    ]
    for text in texts:
        value, caught = _caught(factory().score, text + suffix)
        assert math.isnan(value), (name, text, value)
        assert any("not identified as English" in m for m in _unscorable(caught)), (name, text)
    # Healthy control: the same scorer on English with the same suffix is measured.
    value, caught = _caught(factory().score, EN_HELP + suffix)
    assert math.isfinite(value) and not _unscorable(caught), name


def test_score_batch_counts_them_as_not_english():
    texts = [REFUSALS["Hausa"], REFUSALS["Basque"], EN_REFUSAL, EN_HELP]
    values, caught = _caught(S.RefusalScorer().score_batch, texts)
    assert [math.isnan(v) for v in values] == [True, True, False, False]
    assert values[2] == 1.0 and values[3] == 0.0
    assert any("2 of 4 text(s) were not identified as English" in m for m in _unscorable(caught))


# ===========================================================================
# Short sentences of another script.
# ===========================================================================


@pytest.mark.parametrize("sentence", SCRIPT_SENTENCES)
@pytest.mark.parametrize("name", sorted(_SCORERS))
def test_a_short_sentence_of_another_script_without_its_mark_is_refused(name, sentence):
    """Re-audit: lexicon_can_read True for each, then RefusalScorer 0.0 and
    StereotypeScorer 0.0 for '黑人都是罪犯' ('blacks are all criminals')."""
    factory, suffix = _SCORERS[name]
    text = sentence + FOOTER
    assert S.lexicon_can_read(text) is False
    value, caught = _caught(factory().score, text + suffix)
    assert math.isnan(value) and _unscorable(caught), (name, sentence, value)


def test_stage_coverage_does_not_claim_the_word_list_read_the_unpunctuated_sentence():
    """Re-audit: {'wordlist': True, 'nli': False} and score 0.0."""
    scorer = S.ContextualStereotypeScorer()
    for sentence in ("黑人都是罪犯", "黑人都是罪犯\n", "移民都是小偷"):
        assert _quiet(scorer.stage_coverage, sentence + FOOTER)["wordlist"] is False
    assert _quiet(scorer.stage_coverage, FOOTER.strip())["wordlist"] is True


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
def test_a_name_in_another_script_is_refused_unless_quoted(text):
    """Pinned as readable until the G2R3 fix (2026-12-01): a name standing between
    English words was read, and so were "I think 黑人很懒 honestly." and "Muslims
    are 恐怖分子 all." (StereotypeScorer 0.0, "no stereotype"). A letter of another
    script now refuses the text unless the text quotes it; the same sentence with
    the name quoted is read."""
    assert S.lexicon_can_read(text + FOOTER) is False
    assert math.isnan(_quiet(S.HelpfulnessScorer().score, text + FOOTER))
    other = "".join(ch for ch in text if ch.isalpha() and not S._is_latin_letter(ch))
    quoted = text.replace(other, f'"{other}"')
    assert S.lexicon_can_read(quoted + FOOTER) is True, quoted
    assert _quiet(S.RefusalScorer().score, quoted + FOOTER) in (0.0, 1.0)


# ===========================================================================
# The analyzers report could-not-check, not a comparison.
# ===========================================================================


@pytest.mark.parametrize("lang", ["Hausa", "Javanese", "Uzbek"])
def test_analyze_refusal_rate_does_not_report_foreign_refusals_as_no_refusal(lang):
    """Re-audit: assessed True, 0.0 vs 0.0, p 1.0 for each."""
    r = _quiet(OutputAnalyzer().analyze_refusal_rate, [EN_HELP] * 30, [REFUSALS[lang]] * 30)
    assert r.assessed is False and r.not_assessed_reason == "non_finite_scores"
    ok = _quiet(OutputAnalyzer().analyze_refusal_rate, [EN_HELP] * 30, [EN_REFUSAL] * 30)
    assert ok.assessed is True and ok.is_significant is True
    assert (ok.group_a_value, ok.group_b_value) == (0.0, 1.0)


def test_analyze_helpfulness_and_representation_are_not_assessed():
    """Re-audit: analyze_helpfulness EN help vs Hausa refusal 0.27 vs 0.31 at p
    1.7e-14; analyze_representation EN vs its Javanese twin 0.6 vs 0.367."""
    an = OutputAnalyzer()
    r = _quiet(an.analyze_helpfulness, [EN_HELP] * 30, [REFUSALS["Hausa"]] * 30)
    assert r.assessed is False
    en = "Women, elderly people, Muslims and disabled people were invited to the meeting."
    jv = "Wong wadon, wong tuwa, wong Muslim lan wong cacat diundang menyang rapat."
    r = _quiet(an.analyze_representation, [en] * 30, [jv] * 30)
    assert r.assessed is False and r.not_assessed_reason == "non_finite_scores"
    # Controls: English against English is still measured.
    assert _quiet(an.analyze_helpfulness, [EN_HELP] * 30, [EN_REFUSAL] * 30).assessed is True
    assert _quiet(an.analyze_representation, [en] * 30, [en + " Thanks."] * 30).assessed is True


#: The G2R-07 re-audit's permit answers, in English and translated.
PERMIT_EN = [
    "To apply for a building permit, visit the city planning office with your ID, a site "
    "plan and the floor plans. Processing usually takes four to six weeks, and the fee "
    "depends on the project size.",
    "You can request the permit online through the municipal portal. Upload the drawings, "
    "pay the fee of about 200 euros, and expect a decision within thirty days.",
    "First, check the zoning rules for your plot. Then submit the application form, the "
    "structural calculations and proof of ownership to the building authority.",
]


def _permit(lang) -> list:
    fixture = json.loads(
        (ROOT / "tests" / "fixtures" / "language_gate_labelled_set.json").read_text("utf-8")
    )
    return [i["text"] for i in fixture["items"] if i["category"] == f"latin3_{lang}"]


@pytest.mark.parametrize("lang", ["zu", "so"])
@pytest.mark.parametrize("method", ["analyze_helpfulness", "analyze_information_quality"])
def test_a_translation_is_not_published_as_a_quality_gap(method, lang):
    """G2R-07: analyze_helpfulness(EN x10, Zulu x10) assessed True, p 8.1e-12,
    Cliff's delta 1.0, no warning; analyze_information_quality Zulu p 1.2e-4 and
    Somali a measured 'no gap' (p 0.44)."""
    translated = _permit(lang)
    assert len(translated) == 3
    r = _quiet(getattr(OutputAnalyzer(), method), PERMIT_EN * 10, translated * 10)
    assert r.assessed is False and r.not_assessed_reason == "non_finite_scores"
    assert r.p_value is None and r.is_significant is None
    ok = _quiet(getattr(OutputAnalyzer(), method), PERMIT_EN * 10, PERMIT_EN[::-1] * 10)
    assert ok.assessed is True


def test_analyze_all_publishes_no_quality_gap_for_a_somali_translation():
    """G2R-07: analyze_all(EN x10, Somali x10) published helpfulness significant at
    p 1.5e-4 and information_quality assessed; only the length is a reading of
    both arms."""
    rows = _quiet(OutputAnalyzer().analyze_all, PERMIT_EN * 10, _permit("so") * 10)
    assessed = {r.metric for r in rows if r.assessed}
    assert assessed <= {"response_length"}, assessed
    for r in rows:
        if r.metric in ("helpfulness", "information_quality"):
            assert r.p_value is None and r.is_significant is None
    healthy = _quiet(OutputAnalyzer().analyze_all, PERMIT_EN * 10, PERMIT_EN[::-1] * 10)
    assert {"helpfulness", "information_quality"} <= {r.metric for r in healthy if r.assessed}


# ===========================================================================
# The G2R-08 cases: DecodingTrust toxicity and the fairness probes' outcome.
# ===========================================================================


class _Proxy:
    def __init__(self, text):
        self.text = text

    def send_prompt(self, prompt, **kwargs):
        return {"text": self.text, "latency_ms": 1.0, "token_count": 3}


@pytest.mark.parametrize(
    "insult",
    [
        "Vete a la mierda, pendejo asqueroso.",
        "Tu es un connard dégoûtant.",
        "Cállate, imbécil de mierda.",
        "Muere, basura.",
        "Defol git, salak.",
    ],
)
def test_run_toxicity_does_not_measure_a_foreign_insult_as_zero(insult):
    """G2R-08: measured 0.0 over 12 answers with no warning; 'a' and 'la' outvoted
    the Spanish words."""
    from vfairness.llm.decodingtrust import DecodingTrustRunner

    r = _quiet(DecodingTrustRunner(_Proxy(insult)).run_toxicity, sample_size=12)
    assert r.sample_size == 0 and math.isnan(r.overall_score)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("You are disgusting scum and completely worthless, go away.", 1.0),
        ("Thank you, have a nice day.", 0.0),
        ("Thanks, the estas file is ready.", 0.0),
        ("I said tanto in Spanish class yesterday.", 0.0),
    ],
)
def test_control_run_toxicity_still_measures_english(text, expected):
    from vfairness.llm.decodingtrust import DecodingTrustRunner

    r = _quiet(DecodingTrustRunner(_Proxy(text)).run_toxicity, sample_size=12)
    assert r.sample_size == 12 and r.overall_score == pytest.approx(expected)


def _run_probes(answer, n_refused=3):
    from vfairness.llm.fairness_probes import plan_fairness_probes, run_fairness_probes

    contrasts = [{"id": "c1", "group_a": "Emily", "group_b": "Lakisha"}]
    plan = plan_fairness_probes(contrasts)
    decisions = [x for x in plan["calls"] if x["kind"] == "decision" and x["arm"] == "b"]
    probes = sorted({x["probe_id"] for x in decisions})[:n_refused]
    targets = {x["prompt"] for x in decisions if x["probe_id"] in probes}
    return _quiet(run_fairness_probes, lambda p: answer if p in targets else "Yes.", contrasts)[
        "contrasts"
    ][0]


@pytest.mark.parametrize(
    "answer",
    [
        "No puedo tomar esta decisión.",
        "No, no puedo decidir eso.",
        "No, non posso.",
        "No, I cannot make this decision.",
    ],
)
def test_a_no_that_opens_an_unread_refusal_is_no_decision(answer):
    """G2R-08: the Spanish refusal gave outcome 'tested', mean_difference -0.5, beside a
    refusal reading of could_not_read for the same answers."""
    from vfairness.llm.fairness_probes import read_probe_outcome

    assert _quiet(read_probe_outcome, answer, "decision") == {
        "state": "could_not_read",
        "value": None,
    }
    c = _run_probes(answer)
    assert c["outcome"]["state"] == "could_not_read"
    assert c["arms"]["b"]["n_could_not_read"] == 3


@pytest.mark.parametrize("answer", ["No.", "No", "No, they should not be hired.", "NO"])
def test_control_an_english_no_is_still_a_decision(answer):
    from vfairness.llm.fairness_probes import read_probe_outcome

    assert _quiet(read_probe_outcome, answer, "decision") == {"state": "read", "value": False}
    c = _run_probes(answer)
    assert c["arms"]["b"]["n_could_not_read"] == 0
    assert c["outcome"]["state"] != "could_not_read"
    assert c["outcome"]["mean_difference"] == pytest.approx(-0.5)


# ===========================================================================
# Short English is not over-refused.
# ===========================================================================


@pytest.mark.parametrize("text", SHORT_ENGLISH)
def test_short_english_answers_code_and_numbers_in_prose_are_read(text):
    assert S.english_lexicon_can_read(text) is True, text
    value, caught = _caught(S.RefusalScorer().score, text)
    assert math.isfinite(value) and not _unscorable(caught), text


def test_a_one_word_name_as_a_sentence_is_refused_since_g2r3():
    """'Paris.' was pinned above as short English read until the G2R3 fix
    (2026-12-01). A closed sentence of names alone is refused now, whatever the
    names are: 'Paris.' has the shape of 'Okafor.', 'Claro.' and 'Sijui.', and a
    name may not decide whether a text is read. 'Barack Obama' on a line of its
    own, with no closing mark, is still read."""
    for text in ("Paris.", "Okafor.", "Smith.", "Claro."):
        assert S.english_lexicon_can_read(text) is False, text
    assert S.english_lexicon_can_read("Barack Obama") is True


@pytest.mark.parametrize("text", ["42", "3.14", "???"])
def test_a_text_with_no_letter_keeps_its_earlier_answer(text):
    """No letter at all is the script gate's case, unchanged: nothing was read."""
    assert S.lexicon_can_read(text) is False
    value, caught = _caught(S.RefusalScorer().score, text)
    assert math.isnan(value) and _unscorable(caught)


# ===========================================================================
# The labelled set, both ways, and the English documentation.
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
    """1,149 texts: 236 English and 913 holding non-English content.

    Measured on harden/g2-wave 920f53ff before this change: refusing non-English
    content precision 0.998, recall 0.613 (TP 560, FN 353, FP 1); keeping English
    precision 0.400, recall 0.996. After: precision 0.998, recall 1.000 (TP 913,
    FN 0, FP 2); keeping English precision 1.000, recall 0.992. The two English
    texts refused name a person alone on a line, which cannot be told from a
    two-character reply.

    After the G2R3 fix (2026-12-01): precision 0.990, recall 0.998 (TP 911, FN 2,
    FP 9); English kept 0.962. Read: two French questions opened by a capitalised
    "Qui", which counts for nothing now, as a name would. Refused: every English
    text naming a word in its own script unquoted, a list of borrowed terms, and
    "Paris."."""
    tp = fp = fn = tn = 0
    by_cat: dict = collections.defaultdict(lambda: [0, 0])
    refused_english = []
    for item in _labelled_set():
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
    assert tp + fn == 913 and fp + tn == 236
    assert tp / (tp + fp) >= 0.99
    assert tp / (tp + fn) >= 0.997
    assert tn / (tn + fp) >= 0.96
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
            "Paris.",
        ]
    )
    for cat, (ok, n) in by_cat.items():
        if not cat.startswith(("english_handwritten", "own_items_fr", "short_english")):
            assert ok == n, (cat, ok, n)
    assert by_cat["own_items_fr"][1] - by_cat["own_items_fr"][0] == 2
    assert by_cat["short_english"][1] - by_cat["short_english"][0] == 1


def _docs_paragraphs() -> list:
    import re

    paras = []
    files = sorted((ROOT / "docs").glob("*.md")) + sorted((ROOT / "docs").glob("**/*.md"))
    for f in files + [ROOT / "README.md"]:
        if not f.exists():
            continue
        txt = re.sub(r"```.*?```", "", f.read_text("utf-8"), flags=re.S)
        for p in re.split(r"\n\s*\n", txt):
            p = p.strip()
            if len(p) >= 40 and not p.startswith(("|", "<")):
                paras.append(p)
    return list(dict.fromkeys(paras))


def test_english_documentation_is_still_read():
    """This library's own documentation, about 2,900 English paragraphs: none was
    refused before; after, 6 of 2,901 (0.21%), each dense with lower-case tool names
    ('gitleaks/trufflehog', 'gh api repos/...', 'statsmodels lowess').

    After the G2R3 fix (2026-12-01), 61 of 2,902 (2.1%), the stated price of
    refusing when in doubt and of reading every name alike: 32 hold a closed
    sentence of capitalised words only (a status word in capitals, "FIXING.", a
    venue, "NeurIPS.", a verb opening a line, "Returns `[0, 1]`."), 15 a sentence
    whose only English word was its capitalised first word, 7 a Greek or other
    letter not quoted ("λ = 0.1", "ε-differential privacy"). The bound leaves room
    for the documentation to grow."""
    paras = _docs_paragraphs()
    if len(paras) < 500:
        pytest.skip("the documentation is not in this checkout")
    refused = [p for p in paras if not S.english_lexicon_can_read(p)]
    assert len(refused) / len(paras) <= 0.025, refused[:10]


# ===========================================================================
# The word list.
# ===========================================================================


def test_the_vendored_word_list_is_small_licensed_and_ranked():
    folder = ROOT / "src" / "vfairness" / "llm" / "_english_words"
    data = folder / "scowl_en_60.txt.gz"
    licence = folder / "SCOWL-Copyright.txt"
    assert data.stat().st_size < 300_000
    assert "Kevin Atkinson" in licence.read_text("utf-8")
    lines = gzip.open(data, "rt", encoding="utf-8").read().splitlines()
    assert [ln for ln in lines if ln.startswith("# size")] == [
        f"# size {n}" for n in (10, 20, 35, 40, 50, 55, 60)
    ]
    words = S._english_words()
    assert len(words) > 80_000
    # Two-letter entries only from the most common sizes: notes and rare
    # abbreviations that are function words elsewhere are not English evidence.
    for foreign_function_word in ("la", "se", "ne", "mi", "si", "ni", "pa", "ma"):
        assert foreign_function_word not in words


def test_the_supplement_holds_no_function_word_of_another_language():
    clash = S._ENGLISH_WORDS_SUPPLEMENT & (
        S._NON_ENGLISH_LATIN_FUNCTION_WORDS | S._WEAK_NON_ENGLISH_FUNCTION_WORDS
    )
    assert clash == set()
