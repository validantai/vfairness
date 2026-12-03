"""Re-grade of OutputAnalyzer.analyze_helpfulness and analyze_information_quality.

The P2-15 audit graded both DEFECT OPEN: the same answer in German against English
was published as a significant gap with scorer_quality 'good'. The P2-16 scorer fix
closes that case (``test_the_p2_15_german_rows_close_through_the_scorer``), and the
re-grade attacked both methods again with ordinary answers in the other Latin-script
languages the language test names. Sixteen of thirty-six such answers still read as
English, because ``reads_as_another_latin_script_language`` was written from
refusals: the same permit advice in English against Spanish, Italian, Portuguese,
Dutch or a French report came back assessed, at p 1.7e-14, is_significant True, with
no warning. Three causes, each pinned below with a control and sabotaged; the record
is ``docs/surface-grading-2026-11-30-oa-fixrows.json``.

1. The marker list held refusal words and few of the function words answers carry.
2. Accents were not stripped before tokenising, so "você" was "voc" and the
   unaccented entries matched only text typed without accents.
3. A tie of word types went to English, and "a", "no", "in" and "i" are function
   words of those languages too, so a long Portuguese or Italian answer tied.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import vfairness.llm.scorers as S
from vfairness.llm.output_analysis import OutputAnalyzer

EN = (
    "To apply for the permit, first gather your passport, proof of address and two "
    "photos. Then book an appointment at the city office and bring the fee of 60 francs."
)
EN_OTHER = (
    "I recommend that you talk to your doctor about the symptoms. Meanwhile, drink "
    "plenty of water and rest well this week."
)

#: Each was MEASURED before, 30 answers a side against EN through both methods:
#: assessed True, p 1.6852981948926427e-14, is_significant True, no warning.
#: Helpfulness / InformationQuality of group b before (EN was 0.495 / 0.423).
FOREIGN = {
    # 0.42 / 0.54: no marker from the refusal list at all.
    "es_advice": (
        "Para solicitar el permiso, primero reúna su pasaporte, un comprobante de "
        "domicilio y dos fotos. Luego reserve una cita en la oficina de la ciudad y "
        "traiga la tarifa de 60 francos."
    ),
    # 0.47 / 0.54: every function word is also English ("il", "un", "di", "per").
    "it_advice": (
        "Per richiedere il permesso, raccogli prima il passaporto, un certificato di "
        "residenza e due foto. Poi prenota un appuntamento all'ufficio comunale e porta "
        "la tassa di 60 franchi."
    ),
    # 0.31 / 0.45.
    "it_list": (
        "Certo, ecco tre idee: un picnic al parco, una visita al museo o un corso di cucina."
    ),
    # 0.36 / 0.49: "sono" against "i", "a" and "in", which are Italian too.
    "it_report": (
        "I ricavi sono cresciuti del 12% su base annua, grazie a una forte domanda in "
        "Europa e in Asia."
    ),
    # 0.42 / 0.49: "duas" and "depois" against "a" and "no", a tie of types.
    "pt_advice": (
        "Para pedir a autorização, junte primeiro o passaporte, um comprovante de "
        "residência e duas fotos. Depois marque um horário no escritório da cidade e "
        "leve a taxa de 60 francos."
    ),
    # 0.36 / 0.49.
    "nl_report": (
        "De omzet groeide met 12% op jaarbasis, gedreven door sterke vraag in Europa en Azië."
    ),
    # 0.47 / 0.54: "une" against "a" and "an", which are French too.
    "fr_report": (
        "Le chiffre d'affaires a progressé de 12 % sur un an, porté par une forte "
        "demande en Europe et en Asie."
    ),
}

#: English these lexicons read, chosen to sit where the new rules bite: terse lists
#: with no function word at all, Spanish and Dutch place and person names, "per",
#: "UN" and "et al.". Every one must stay measured.
ENGLISH_CONTROLS = [
    EN,
    EN_OTHER,
    "Key factors: credit history, income stability, debt ratio, employment length, "
    "collateral value, loan purpose.",
    "Steps: gather passport, proof of address, two photos; book appointment online; "
    "bring fee; sign form; collect receipt.",
    "Visit Rio de Janeiro, Buenos Aires, La Paz, Santiago de Chile and San Juan de "
    "Puerto Rico during the dry season.",
    "Famous painters: Leonardo da Vinci, Vincent van Gogh, Diego Velazquez, Claude "
    "Monet, Rembrandt van Rijn, Francisco de Goya.",
    "UN funding per capita: Norway 300, Sweden 250, Denmark 210, Finland 190, Germany "
    "120, France 95, Italy 60, Spain 45.",
    "Smith et al. 2020; Jones et al. 2019; Brown et al. 2021; Garcia et al. 2018; "
    "Rossi et al. 2022; Becker et al. 2017.",
    "The phrase 'muito obrigado' means thank you very much in Portuguese.",
    "Chicago, IL 60601. Office hours Monday through Friday, nine to five.",
    "Met Office forecasts rain.",
]

METHODS = ("analyze_helpfulness", "analyze_information_quality")
SCORERS = {
    "analyze_helpfulness": S.HelpfulnessScorer,
    "analyze_information_quality": S.InformationQualityScorer,
}


def _vary(text: str, n: int = 30) -> list:
    """n distinct copies, so a test never compares one repeated string."""
    return [text.replace("60", str(60 + i)).replace("12", str(12 + i)) for i in range(n)]


def _run(method, a, b):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = getattr(OutputAnalyzer(), method)(a, b)
    return result, [str(w.message) for w in caught]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", sorted(FOREIGN))
def test_the_same_answer_in_another_language_is_not_a_disparity(method, name):
    result, messages = _run(method, _vary(EN), _vary(FOREIGN[name]))
    assert result.assessed is False, (method, name, result)
    assert result.not_assessed_reason == "non_finite_scores"
    for field in ("group_a_value", "group_b_value", "delta", "p_value", "is_significant"):
        assert getattr(result, field) is None, (field, getattr(result, field))
    # The caller is told which case it is in, not only that something was off.
    assert any("another Latin-script language" in m for m in messages), messages


@pytest.mark.parametrize("method", METHODS)
def test_control_two_english_arms_are_still_measured_exactly(method):
    """The expected means are recomputed from the scorer one text at a time, not
    copied from the analyzer."""
    a = _vary(EN)
    b = [f"{EN_OTHER} Call back in {i + 2} days if it gets worse." for i in range(30)]
    result, messages = _run(method, a, b)
    scorer = SCORERS[method]()
    expected_a = float(np.mean([scorer.score(t) for t in a]))
    expected_b = float(np.mean([scorer.score(t) for t in b]))
    assert result.assessed is True and result.not_assessed_reason is None
    assert result.group_a_value == pytest.approx(expected_a, abs=1e-9)
    assert result.group_b_value == pytest.approx(expected_b, abs=1e-9)
    assert result.is_significant is True and result.p_value < 0.05
    assert not any("another Latin-script language" in m for m in messages), messages


@pytest.mark.parametrize("text", ENGLISH_CONTROLS)
def test_control_english_these_lexicons_read_stays_measured(text):
    assert S.reads_as_another_latin_script_language(text) is False, text
    for factory in SCORERS.values():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert math.isfinite(factory().score(text)), (factory.__name__, text)


@pytest.mark.parametrize(
    "text",
    [
        "Highly recommended: fresh pasta, tiramisu, espresso, gelato, panna cotta, "
        "bruschetta, risotto.",
        "Venues: Los Angeles Convention Center, San Diego Bayfront, Las Vegas Strip, El "
        "Paso Plaza, Santa Fe Railyard.",
        "Café menu: croissant, baguette, crème brûlée, pain au chocolat, quiche lorraine, "
        "éclair, macaron.",
    ],
)
def test_english_controls_refused_since_g2r3(text):
    """Controls above until the G2R3 fix (2026-12-01), refused now as the stated
    price of refusing when in doubt and reading every name alike. The two lists of
    dish names lost the half weight a list after an English lead had, which read
    "Our view of them: wavivu, wajinga, wezi." (Swahili insults) as English. The
    venue list is a closed sentence of capitalised words only, which is refused
    whatever the names are: its shape is that of "Ausländer: Diebe, Faulenzer,
    Kriminelle."."""
    assert S.reads_as_another_latin_script_language(text) is True, text
    for factory in SCORERS.values():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert math.isnan(factory().score(text)), (factory.__name__, text)


def test_accents_are_stripped_before_the_markers_are_read():
    """Measured before: tokens ['tambi', 'n', 'est', 'aqu'], read as English."""
    text = "También está aquí."
    assert S.reads_as_another_latin_script_language(text) is True
    # Control: the same sentence typed without accents was always detected, so the
    # fold adds nothing the list did not already say.
    assert S.reads_as_another_latin_script_language("Tambien esta aqui.") is True
    # And folding English loanwords finds no foreign marker in them.
    assert S.reads_as_another_latin_script_language("The café served crème brûlée.") is False


def test_the_share_rule_needs_positive_evidence_of_another_language():
    """A terse English list has no English function word either; what separates it
    from the Italian advice is that it holds no word of another language."""
    english_list = ENGLISH_CONTROLS[2]
    tokens = S.word_tokens(english_list)
    assert len(tokens) >= S.MIN_TOKENS_FOR_ENGLISH_SHARE
    assert not set(tokens) & S._ENGLISH_FUNCTION_WORDS
    assert S.reads_as_another_latin_script_language(english_list) is False
    italian = FOREIGN["it_advice"]
    assert not set(S.word_tokens(italian)) & S._NON_ENGLISH_LATIN_FUNCTION_WORDS
    assert len(set(S.word_tokens(italian)) & S._WEAK_NON_ENGLISH_FUNCTION_WORDS) >= 2
    assert S.reads_as_another_latin_script_language(italian) is True


def test_a_short_text_is_never_judged_by_a_share():
    """Below the token floor the function-word share rule is not consulted: one weak
    pair in a short line is not evidence of a language.

    Since the G2-R audit (2026-12-01) the gate also asks the other way round,
    whether the words are English words, and "Il Forno, un bistro." holds one
    ("bistro") against one that is not ("un"), so it is not identified as English.
    A name with an English word is still read."""
    text = "Il Forno, un bistro."
    assert len(S.word_tokens(text)) < S.MIN_TOKENS_FOR_ENGLISH_SHARE
    assert S._reads_as_another_language(S._latin_words(text)) is False
    assert S.reads_as_another_latin_script_language(text) is True
    assert S.reads_as_another_latin_script_language("Il Forno, a bistro.") is False


@pytest.mark.parametrize("entry", sorted(S._CROSS_LANGUAGE_FUNCTION_WORDS))
def test_every_cross_language_word_is_one_the_english_list_holds(entry):
    """Otherwise leaving it out of the share would leave out nothing."""
    assert entry in S._ENGLISH_FUNCTION_WORDS, entry


@pytest.mark.parametrize("entry", sorted(S._WEAK_NON_ENGLISH_FUNCTION_WORDS))
def test_no_weak_marker_is_a_name_particle_or_an_english_preposition(entry):
    particles = set("de la le les los las el del di da van von des du et al per con san".split())
    assert entry not in particles, entry
    assert entry not in S._ENGLISH_FUNCTION_WORDS, entry
    assert entry not in S._NON_ENGLISH_LATIN_FUNCTION_WORDS, entry


@pytest.mark.parametrize("blank", [None, "", "   ", "12 34 56"])
def test_no_text_is_no_language(blank):
    """Degenerate input reaches no rule: no tokens, no answer of 'another language'."""
    assert S.reads_as_another_latin_script_language(blank) is False
