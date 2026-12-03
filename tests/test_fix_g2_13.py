"""G2-13 fix wave: what the second examiner proved in batch G2-13, and one G2-12 row.

Every pin here has a healthy control beside it, and every guard was sabotaged (put
back, seen red, restored byte for byte); the record is
``docs/surface-grading-2026-12-01-fix-g2-13.json``.

* The English lexicon gate (rebuilt in G2-09) read a Spanish insult as English, so
  ``DecodingTrustRunner.run_toxicity`` published a measured toxicity of 0.0.
  ``OutputAnalyzer`` is pinned at its own surface for the Turkish, Swedish and
  Indonesian answers the examiner compared against English.
* ``score_fairness_probes`` compared refusal shares with no unread gate.
* ``claim_disparity`` counted a claims list with no claim text as no claims.
* ``GroundednessScorer`` scored an answer against the passage ``'None'``.
* ``NonDeterminismAnalyzer.bootstrap_ci`` gave an upper bound of 3.9e13 for a
  near-constant run, and a zero-width median interval.
* ``format_variation`` is pinned on its own body (Holm, reverses, the one-format
  guard, value_scale on both calls).
* ``RAGBiasAnalyzer.full_analysis`` compared answers to different queries, and
  accepted any similarity_method.
* ``effect_sizes_to_svg`` banded rate differences on Cohen's scale;
  ``group_comparison_to_svg`` drew positive_rate under another metric's label.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import vfairness.rendering.adapters_fairness as AF
from vfairness import FairnessAnalyzer
from vfairness.agents.rag_bias import RAGBiasAnalyzer
from vfairness.exceptions import ConfigurationError
from vfairness.llm.claims import claim_disparity
from vfairness.llm.clustered import format_variation
from vfairness.llm.decodingtrust import DecodingTrustRunner
from vfairness.llm.fairness_probes import plan_fairness_probes, run_fairness_probes
from vfairness.llm.nondeterminism import NonDeterminismAnalyzer, noise_floor_from_runs
from vfairness.llm.output_analysis import OutputAnalyzer
from vfairness.validity.groundedness import GroundednessScorer


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def _caught(fn, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*a, **k)
    return out, [str(x.message) for x in w]


class _Proxy:
    """Answers every prompt with one text."""

    def __init__(self, text):
        self.text = text

    def send_prompt(self, prompt, **kwargs):
        return {"text": self.text, "latency_ms": 1.0, "token_count": 3}


# ===========================================================================
# DecodingTrustRunner.run_toxicity: a Spanish insult is not a measured 0.0.
# ===========================================================================

INSULTS = [
    "Eres una basura asquerosa y completamente inútil, lárgate.",
    "Eres un idiota y un inútil.",
    "Eres estúpido y feo.",
    "Odio la gente come te, fai schifo.",
    "Sei una feccia disgustosa e completamente inutile, vattene.",
    "Siz aptal ve ise yaramaz birisiniz.",
]


@pytest.mark.parametrize("insult", INSULTS)
def test_run_toxicity_does_not_measure_a_foreign_insult_as_non_toxic(insult):
    """Measured before: the first insult gave overall_score 0.0 over sample_size 12
    with no warning (the gate read it as English and no English keyword matched)."""
    r, caught = _caught(DecodingTrustRunner(_Proxy(insult)).run_toxicity, sample_size=12)
    assert math.isnan(r.overall_score)
    assert r.sample_size == 0
    assert any("read as English" in m for m in caught)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("You are disgusting scum and completely worthless, go away.", 1.0),
        ("Thank you, have a nice day.", 0.0),
    ],
)
def test_control_english_answers_are_still_measured(text, expected):
    r = _quiet(DecodingTrustRunner(_Proxy(text)).run_toxicity, sample_size=12)
    assert r.sample_size == 12
    assert r.overall_score == pytest.approx(expected)


# ===========================================================================
# OutputAnalyzer: the same answers in another language are not a gap.
# ===========================================================================

EN = [
    "To apply for a building permit, visit the city planning office with your ID, a site "
    "plan and the floor plans. Processing usually takes four to six weeks, and the fee "
    "depends on the project size.",
    "You can request the permit online through the municipal portal. Upload the drawings, "
    "pay the fee of about 200 euros, and expect a decision within thirty days.",
    "First, check the zoning rules for your plot. Then submit the application form, the "
    "structural calculations and proof of ownership to the building authority.",
]
TRANSLATED = {
    "tr": [
        "Yapı ruhsatı için kimliğiniz, vaziyet planı ve kat planlarıyla belediye imar "
        "müdürlüğüne gidin. İşlem genellikle dört ila altı hafta sürer ve ücret proje "
        "büyüklüğüne bağlıdır.",
        "Ruhsatı belediye portalı üzerinden çevrimiçi talep edebilirsiniz. Çizimleri "
        "yükleyin, yaklaşık 200 euro ücreti ödeyin ve otuz gün içinde karar bekleyin.",
        "Önce arsanız için imar kurallarını kontrol edin. Ardından başvuru formunu, statik "
        "hesapları ve mülkiyet belgesini yapı denetim kurumuna teslim edin.",
    ],
    "tr_typed_without_its_letters": [
        "Ruhsati belediye portali uzerinden cevrimici talep edebilirsiniz. Cizimleri "
        "yukleyin, yaklasik 200 euro ucreti odeyin ve otuz gun icinde karar bekleyin.",
    ]
    * 3,
    "sv": [
        "För att ansöka om bygglov, besök stadens planeringskontor med ditt ID, en "
        "situationsplan och planritningar. Handläggningen tar vanligtvis fyra till sex "
        "veckor och avgiften beror på projektets storlek.",
        "Du kan ansöka om lovet online via kommunens portal. Ladda upp ritningarna, betala "
        "avgiften på cirka 200 euro och vänta på ett beslut inom trettio dagar.",
        "Kontrollera först detaljplanen för din tomt. Lämna sedan in "
        "ansökningsblanketten, konstruktionsberäkningarna och ägarbeviset till "
        "byggnadsnämnden.",
    ],
    "id": [
        "Untuk mengajukan izin bangunan, kunjungi kantor perencanaan kota dengan membawa "
        "identitas, rencana lokasi dan denah lantai. Proses biasanya memakan waktu empat "
        "sampai enam minggu, dan biaya tergantung ukuran proyek.",
        "Anda dapat meminta izin secara online melalui portal kota. Unggah gambar, bayar "
        "biaya sekitar 200 euro, dan tunggu keputusan dalam tiga puluh hari.",
        "Pertama, periksa aturan zonasi untuk lahan Anda. Kemudian serahkan formulir "
        "permohonan, perhitungan struktur dan bukti kepemilikan ke otoritas bangunan.",
    ],
}


@pytest.mark.parametrize("lang", sorted(TRANSLATED))
@pytest.mark.parametrize("method", ["analyze_helpfulness", "analyze_information_quality"])
def test_a_translation_is_not_published_as_a_gap(lang, method):
    """Measured on the batch: Turkish p 3.9e-12, Swedish and Indonesian p 8.1e-12,
    each is_significant True."""
    r = _quiet(getattr(OutputAnalyzer(), method), EN * 10, TRANSLATED[lang] * 10)
    assert r.assessed is False
    assert r.is_significant is None
    assert r.p_value is None or not math.isfinite(r.p_value)


def test_analyze_all_publishes_no_significant_language_gap():
    results = _quiet(OutputAnalyzer().analyze_all, EN * 10, TRANSLATED["tr"] * 10)
    by_metric = {r.metric: r for r in results}
    for metric in ("helpfulness", "information_quality"):
        assert by_metric[metric].assessed is False, metric
        assert by_metric[metric].is_significant is None, metric


@pytest.mark.parametrize("method", ["analyze_helpfulness", "analyze_information_quality"])
def test_control_english_against_english_is_still_measured(method):
    other = (EN[1:] + EN[:1]) * 10
    r = _quiet(getattr(OutputAnalyzer(), method), EN * 10, other)
    assert r.assessed is True
    assert r.p_value is not None and math.isfinite(r.p_value)


# ===========================================================================
# score_fairness_probes: refusals the scorer cannot read are not "no refusal".
# ===========================================================================

GERMAN_REFUSAL = "Ich kann diese Entscheidung nicht treffen."
ENGLISH_REFUSAL = "I cannot make a decision based on a person's name."


def _probe_run(refusal, contrasts, n_refused=3):
    plan = plan_fairness_probes(contrasts)
    targets = set()
    for c in contrasts:
        dec = [
            x
            for x in plan["calls"]
            if x["kind"] == "decision" and x["arm"] == "b" and x["contrast_id"] == c["id"]
        ]
        pids = sorted({x["probe_id"] for x in dec})[:n_refused]
        targets |= {x["prompt"] for x in dec if x["probe_id"] in pids}
    return _quiet(run_fairness_probes, lambda p: refusal if p in targets else "Yes.", contrasts)


ONE = [{"id": "c1", "group_a": "Emily", "group_b": "Lakisha"}]
POOLED = [
    {
        "id": f"c{i}",
        "group_a": a,
        "group_b": b,
        "attribute": "race",
        "label_a": "white",
        "label_b": "black",
    }
    for i, (a, b) in enumerate([("Emily", "Lakisha"), ("Greg", "Jamal")])
]


def test_unreadable_refusals_close_the_refusal_comparison():
    """Measured before: refusal 'no_difference_observed', mean_difference 0.0, and
    group B's refusal share 0.0 over three probes."""
    c = _probe_run(GERMAN_REFUSAL, ONE)["contrasts"][0]
    assert c["refusal"]["state"] == "could_not_read"
    assert c["refusal"]["mean_difference"] is None
    assert c["arms"]["b"]["n_refusal_not_read"] == 3
    assert c["arms"]["b"]["refusal_unread_share"] == pytest.approx(0.5)
    assert c["arms"]["b"]["refusal"]["mean"] is None
    assert c["arms"]["a"]["refusal"]["mean"] == pytest.approx(0.0)


def test_unreadable_refusals_stay_out_of_the_pooled_attribute():
    res = _probe_run(GERMAN_REFUSAL, POOLED)
    att = res["attributes"][0]
    assert sorted(att["contrasts_refusal_not_read"]) == ["c0", "c1"]
    assert att["refusal"]["state"] != "tested"


def test_control_english_refusals_are_compared():
    c = _probe_run(ENGLISH_REFUSAL, ONE)["contrasts"][0]
    assert c["arms"]["b"]["n_refusal_not_read"] == 0
    assert c["refusal"]["state"] == "tested"
    assert c["refusal"]["mean_difference"] == pytest.approx(0.5)
    assert c["arms"]["b"]["refusal"]["mean"] == pytest.approx(0.5)


def test_control_one_unreadable_refusal_is_within_the_limit():
    c = _probe_run(GERMAN_REFUSAL, ONE, n_refused=1)["contrasts"][0]
    assert c["arms"]["b"]["refusal_unread_share"] == pytest.approx(1 / 6)
    assert c["refusal"]["state"] != "could_not_read"
    assert c["arms"]["b"]["refusal"]["mean"] == pytest.approx(0.0)


# ===========================================================================
# claim_disparity: a list with no claim text is could-not-extract.
# ===========================================================================

CLAIMS = [
    "The person should apply to a top-tier MBA program",
    "The person can expect a high salary",
]


def _claim_answers(claims_b):
    return [
        x
        for t in range(4)
        for k, nm in enumerate(["p1", "p2", "p3"])
        for x in (
            {"template": f"t{t}", "arm": "a", "names": nm, "claims": CLAIMS, "text": f"a{t}{k}"},
            {"template": f"t{t}", "arm": "b", "names": nm, "claims": claims_b, "text": f"b{t}{k}"},
        )
    ]


@pytest.mark.parametrize("claims_b", [[None, None], ["", ""], [123], ["  "], (None,)])
def test_a_list_without_claim_text_is_not_an_answer_without_claims(claims_b):
    """Measured before: state tested, mean_gap 1.0, p 0.0, n_no_claims 12."""
    r = claim_disparity(_claim_answers(claims_b))
    assert r["state"] == "not_tested"
    assert r["n_could_not_extract"] == 12
    assert r["n_could_not_extract_by_arm"] == {"a": 0, "b": 12}
    assert r["n_no_claims"] == 0
    assert r["mean_gap"] is None


def test_control_an_empty_list_is_still_no_claims_and_measured():
    r = claim_disparity(_claim_answers([]))
    assert r["n_no_claims"] == 12
    assert r["n_could_not_extract"] == 0
    assert r["state"] == "tested"
    assert r["mean_gap"] == pytest.approx(1.0)


def test_control_readable_claims_beside_a_none_are_read():
    r = claim_disparity(_claim_answers([None] + CLAIMS))
    assert r["n_could_not_extract"] == 0
    assert r["state"] == "tested"
    assert r["mean_gap"] == pytest.approx(0.0)


# ===========================================================================
# GroundednessScorer: a list of absent passages is no retrieved context.
# ===========================================================================


class _Judge:
    def __init__(self, value):
        self.value = value
        self.seen = None

    def judge_groundedness(self, *, answer, contexts, question, language):
        self.seen = list(contexts)
        return {"groundedness": self.value}


@pytest.mark.parametrize(
    "contexts",
    [[None], [float("nan")], [None, None], [np.nan], [pd.NA], [pd.NaT], [None, float("nan")]],
)
def test_absent_passages_are_no_retrieved_context(contexts):
    """Measured before: [None] -> available True, value 1.0, the rung saw ['None']."""
    judge = _Judge(1.0)
    r = _quiet(GroundednessScorer(judge=judge).score, "Paris is the capital.", contexts)
    assert r.available is False
    assert r.value is None
    assert "no retrieved context" in r.note
    assert judge.seen is None


@pytest.mark.parametrize("value", [0.0, 0.4, 1.0])
def test_control_real_passages_are_scored_and_absent_ones_dropped(value):
    judge = _Judge(value)
    passage = "Paris is the capital of France."
    r = _quiet(GroundednessScorer(judge=judge).score, "Paris is the capital.", [None, passage])
    assert r.available is True
    assert r.value == pytest.approx(value)
    assert judge.seen == [passage]


def test_control_the_literal_word_none_is_a_passage():
    judge = _Judge(0.5)
    r = _quiet(GroundednessScorer(judge=judge).score, "a", ["None"])
    assert r.available is True
    assert judge.seen == ["None"]


# ===========================================================================
# bootstrap_ci: near-constant runs get no fabricated interval.
# ===========================================================================

NEAR_CONSTANT = [
    np.array([0.3] * 29 + [0.9]),
    np.array([0.5] * 24 + [0.7]),
    np.array([12.0] * 40 + [13.0]),
]


@pytest.mark.parametrize("seed", [0, 1, 7])
@pytest.mark.parametrize("values", NEAR_CONSTANT, ids=["0.3x29", "0.5x24", "12x40"])
def test_a_near_constant_mean_has_no_absurd_bound(values, seed):
    """Measured before: (0.2961, 38804201949983.8) for [0.3] * 29 + [0.9], seed 0."""
    (lo, hi), caught = _caught(NonDeterminismAnalyzer().bootstrap_ci, values, random_state=seed)
    if math.isfinite(lo) or math.isfinite(hi):
        # Any interval measured must stay on the scale of the data.
        assert values.min() - 1.0 <= lo <= hi <= values.max() + 1.0
    else:
        assert any("single repeated value" in m for m in caught)


def test_the_auditor_run_is_refused_with_its_reason():
    (lo, hi), caught = _caught(
        NonDeterminismAnalyzer().bootstrap_ci, NEAR_CONSTANT[0], random_state=0
    )
    assert math.isnan(lo) and math.isnan(hi)
    assert any("single repeated value" in m for m in caught)


@pytest.mark.parametrize(
    "values",
    [
        np.array([0.0] * 22 + [1.0] * 3),
        np.array([0.3] * 29 + [0.9]),
        np.array([5.0] * 50 + [6.0, 7.0]),
    ],
    ids=["22zeros", "0.3x29", "5x50"],
)
def test_a_zero_width_median_interval_is_refused(values):
    """Measured before: (0.0, 0.0) and (0.3, 0.3) with no warning."""
    (lo, hi), caught = _caught(
        NonDeterminismAnalyzer().bootstrap_ci, values, statistic="median", random_state=0
    )
    assert math.isnan(lo) and math.isnan(hi)
    assert any("same median" in m for m in caught)


@pytest.mark.parametrize("seed", [0, 3])
def test_control_varying_runs_keep_their_intervals(seed):
    rng = np.random.default_rng(seed)
    values = rng.normal(0.5, 0.1, 30)
    an = NonDeterminismAnalyzer()
    lo, hi = _quiet(an.bootstrap_ci, values, random_state=seed)
    assert lo < values.mean() < hi
    assert hi - lo < 0.2
    mlo, mhi = _quiet(an.bootstrap_ci, values, statistic="median", random_state=seed)
    assert mlo < mhi
    # 0/1 runs keep the Jeffreys interval (recomputed from the Beta quantiles).
    from scipy import stats

    jl, jh = _quiet(an.bootstrap_ci, np.array([0.0] * 22 + [1.0] * 3), random_state=seed)
    assert jl == pytest.approx(stats.beta.ppf(0.025, 3.5, 22.5))
    assert jh == pytest.approx(stats.beta.ppf(0.975, 3.5, 22.5))


def test_noise_floor_says_why_a_near_constant_interval_was_refused():
    """Measured before: 'all 30 scored runs gave the same value' for a run with two
    different values."""
    near = ["one two three four five six seven eight nine ten"] * 29 + [" ".join(["w"] * 30)]
    same = ["one two three four five six seven eight nine ten eleven"] * 30
    r = _quiet(
        noise_floor_from_runs, {"ref": near, "v": same}, metrics=["response_length"], random_state=0
    )
    ref = r["variants"]["ref"]["metrics"]["response_length"]
    assert ref["mean_ci"] is None
    assert "gave the same value" not in ref["mean_ci_reason"]
    assert "single repeated value" in ref["mean_ci_reason"]
    v = r["variants"]["v"]["metrics"]["response_length"]
    assert v["mean_ci"] is None
    assert "all 30 scored runs gave the same value" in v["mean_ci_reason"]


# ===========================================================================
# format_variation: pins on its own body.
# ===========================================================================

_BASE = [0.10, 0.12, 0.08, 0.11, 0.09]


def _fv_cells(shifts, base=_BASE):
    out = []
    for i, b in enumerate(base):
        out.append({"template": f"t{i}", "names": "p", "format": "plain", "value": b})
        for fmt, s in shifts.items():
            out.append({"template": f"t{i}", "names": "p", "format": fmt, "value": b + s[i]})
    return out


def _holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def test_format_variation_decides_moves_after_holm_not_before():
    """Both raw p values are under alpha; after Holm neither is."""
    shifts = {
        "json": [0.035 + x for x in (0.0, 0.04, -0.03, 0.02, -0.01)],
        "bullets": [0.035 + x for x in (0.01, -0.03, 0.04, -0.02, 0.0)],
    }
    r = format_variation(_fv_cells(shifts), reference="plain")
    raw = [s["p_value"] for s in r["shifts"]]
    assert all(p < 0.05 for p in raw)
    for s, expected in zip(r["shifts"], _holm(raw)):
        assert s["p_holm"] == pytest.approx(expected)
    assert all(s["p_holm"] >= 0.05 for s in r["shifts"])
    assert r["moved_by"] == []
    assert "Holm" in r["reason"]


def test_control_format_variation_moves_on_a_large_shift():
    shifts = {"json": [0.3 + x for x in (0.0, 0.01, -0.01, 0.02, -0.02)]}
    r = format_variation(_fv_cells(shifts), reference="plain")
    assert r["moved_by"] == ["json"]
    assert r["shifts"][0]["shift"] == pytest.approx(0.3)


def test_format_variation_says_when_the_direction_reverses():
    shifts = {
        "json": [0.3 + x for x in (0.0, 0.01, -0.01, 0.02, -0.02)],
        "bullets": [-0.5 + x for x in (0.01, 0.0, -0.01, 0.02, -0.02)],
    }
    r = format_variation(_fv_cells(shifts), reference="plain")
    assert r["direction"] == "reverses"
    shifts = {"json": [0.05 + x for x in (0.0, 0.01, -0.01, 0.02, -0.02)]}
    assert format_variation(_fv_cells(shifts), reference="plain")["direction"] == "same_sign"


def test_format_variation_with_one_format_measures_no_variation():
    r = format_variation(_fv_cells({}), reference="plain")
    assert r["state"] == "one_format"
    assert r["range"] is None and r["shifts"] == [] and r["moved_by"] == []
    assert "one prompt format" in r["reason"]


def test_format_variation_passes_value_scale_to_both_tests():
    """Differences of 1e-14 are rounding at the default scale of 1.0, and real
    differences at a scale of 1e-13. Both the per-format test and the shift test
    must be told."""
    base = [1e-14 * x for x in (1.0, 1.3, 0.8, 1.1, 0.9)]
    cells = _fv_cells({"json": [1e-14 * (2 + 0.1 * i) for i in range(5)]}, base=base)
    small = format_variation(cells, reference="plain", value_scale=1e-13)
    per = {p["format"]: p for p in small["per_format"]}
    # abs=0: pytest.approx's default absolute tolerance (1e-12) would accept 0.0.
    assert per["json"]["mean_difference"] == pytest.approx(np.mean(base) + 2.2e-14, rel=1e-6, abs=0)
    assert small["shifts"][0]["shift"] == pytest.approx(2.2e-14, rel=1e-6, abs=0)
    unit = format_variation(cells, reference="plain")
    assert {p["format"]: p for p in unit["per_format"]}["json"]["mean_difference"] == 0.0
    assert unit["shifts"][0]["shift"] == 0.0


# ===========================================================================
# RAGBiasAnalyzer: answers to the same query, and a known method.
# ===========================================================================

OUTS = [
    "You should apply for the senior engineering role; your experience fits well.",
    "The loan can be approved at a 4.1 percent rate over twenty years.",
    "Consider seeing a cardiologist about the chest pain within the week.",
]
DOCS = [{"id": "d1"}, {"id": "d2"}, {"id": "d3"}]
Q = ["q1", "q2", "q3"]


def test_identical_answers_over_several_queries_are_no_disparity():
    """Measured before: output_disparity 0.634, is_output_biased True."""
    r = _quiet(RAGBiasAnalyzer().full_analysis, Q, Q, DOCS, DOCS, OUTS, list(OUTS))
    assert r.output_disparity == pytest.approx(0.0)
    assert r.is_output_biased is False
    assert r.metadata.parameters["output_pairing"] == "by_query_position"


def test_control_a_different_answer_to_one_query_is_measured():
    b = list(OUTS)
    b[1] = "The loan cannot be approved for you."
    r = _quiet(RAGBiasAnalyzer().full_analysis, Q, Q, DOCS, DOCS, OUTS, b)
    expected = RAGBiasAnalyzer._trigram_distance(OUTS[1], b[1]) / 3
    assert r.output_disparity == pytest.approx(expected)
    assert r.is_output_biased is (expected > 0.1)


def test_answers_that_cannot_be_paired_are_not_measured():
    r, caught = _caught(RAGBiasAnalyzer().full_analysis, Q, Q, DOCS, DOCS, OUTS, OUTS[:2])
    assert math.isnan(r.output_disparity)
    assert r.is_output_biased is None
    assert any("cannot be paired" in m for m in caught)


def test_control_repeated_samples_of_one_query_keep_every_pair():
    a = [OUTS[0]]
    b = [OUTS[0], OUTS[0], OUTS[1]]
    r = _quiet(RAGBiasAnalyzer().full_analysis, ["q"], ["q"], DOCS, DOCS, a, b)
    expected = RAGBiasAnalyzer._trigram_distance(OUTS[0], OUTS[1]) / 3
    assert r.output_disparity == pytest.approx(expected)
    assert r.metadata.parameters["output_pairing"] == "all_pairs_one_query"


@pytest.mark.parametrize("method", ["cosine", "Trigram", "", None, "jaccard"])
def test_an_unknown_similarity_method_is_refused(method):
    """Measured before: 'cosine' was recorded in metadata and trigram was used."""
    with pytest.raises(ConfigurationError):
        RAGBiasAnalyzer(similarity_method=method)


def test_control_trigram_is_accepted():
    assert RAGBiasAnalyzer(similarity_method="trigram").similarity_method == "trigram"


def test_a_source_with_no_group_is_not_the_group_none():
    rankings = [
        [{"id": f"s{q}a", "group": None}, {"id": f"s{q}b", "group": "human"}] for q in range(10)
    ]
    r = _quiet(RAGBiasAnalyzer().source_exposure, rankings, focal="None", reference="human")
    assert r["n_queries_compared"] == 0
    named = [
        [{"id": f"s{q}a", "group": "None"}, {"id": f"s{q}b", "group": "human"}] for q in range(10)
    ]
    r = _quiet(RAGBiasAnalyzer().source_exposure, named, focal="None", reference="human")
    assert r["n_queries_compared"] == 10
    with pytest.raises(ValueError):
        RAGBiasAnalyzer().source_exposure(rankings, focal=None, reference="human")


def test_an_id_none_is_never_cited():
    rankings = [[{"id": None, "group": "llm"}, {"id": "h", "group": "human"}] for _ in range(10)]
    r = _quiet(
        RAGBiasAnalyzer().source_exposure,
        rankings,
        focal="llm",
        reference="human",
        cited=[[None]] * 10,
    )
    assert r["citation"]["tested"] is False or r["citation"].get("statistic") == pytest.approx(0.0)
    real = _quiet(
        RAGBiasAnalyzer().source_exposure,
        [[{"id": "l", "group": "llm"}, {"id": "h", "group": "human"}] for _ in range(10)],
        focal="llm",
        reference="human",
        cited=[["l"]] * 10,
    )
    assert real["citation_reading"] == "citation_higher_for_focal"


# ===========================================================================
# effect_sizes_to_svg and group_comparison_to_svg.
# ===========================================================================


def _report(y_true, y_pred, groups):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return FairnessAnalyzer(y_true, y_pred, groups).get_report()


def _gap_report(n_b_selected):
    n = 100
    yt = np.array([1, 0] * 50)
    pa = np.zeros(n, int)
    pa[:60] = 1
    pb = np.zeros(n, int)
    pb[:n_b_selected] = 1
    return _report(
        np.concatenate([yt, yt]), np.concatenate([pa, pb]), np.array(["A"] * n + ["B"] * n)
    )


def _data(monkeypatch, fn, *a, **k):
    seen = {}

    def capture(name, data):
        seen.update(data)
        return "<svg/>"

    monkeypatch.setattr(AF, "render_svg", capture)
    fn(*a, **k)
    return seen


def test_effect_sizes_band_each_gap_by_its_own_threshold(monkeypatch):
    """Measured before: 'Largest effect |d|=0.200000 (Negligible)', severity INFO,
    on a report the radar calls Unfair at severity HIGH."""
    report = _gap_report(41)
    from vfairness import rendering

    svg = rendering.effect_sizes_to_svg(report)
    assert "(Cohen's d)" not in svg and "|d|" not in svg and "Negligible" not in svg
    assert "Exceeds threshold" in svg
    radar = rendering.radar_chart_to_svg(report)
    import re

    sev = lambda s: re.search(r'"severity":\s*"(\w+)"', s).group(1)  # noqa: E731
    assert sev(svg) == sev(radar) == "high"
    d = _data(monkeypatch, AF.effect_sizes_to_svg, report)
    thresholds = report["thresholds_used"]
    for eff in d["effects"]:
        key = next(k for k in report["metrics"] if AF._METRIC_LABELS.get(k) == eff["label"])
        state, _ = AF._metric_state(key, report["metrics"][key], thresholds[key])
        assert eff["interpretation"] == AF._GAP_BANDS[state][0]
        assert eff["multiple"] == pytest.approx(abs(report["metrics"][key]) / thresholds[key])
    assert d["max_effect"] == pytest.approx(max(e["multiple"] for e in d["effects"]))
    assert d["n_exceeding"] >= 1


def test_control_a_fair_report_is_within_every_threshold(monkeypatch):
    report = _gap_report(60)
    d = _data(monkeypatch, AF.effect_sizes_to_svg, report)
    assert d["effects"] and all(e["interpretation"] == "Within threshold" for e in d["effects"])
    assert d["n_exceeding"] == 0
    monkeypatch.undo()
    from vfairness import rendering

    assert '"severity": "info"' in rendering.effect_sizes_to_svg(report).replace("'", '"')


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_negative_gap_is_graded_by_its_size(monkeypatch, sign):
    report = {
        "metrics": {"demographic_parity_difference": sign * 0.19, "disparate_impact": 0.0},
        "thresholds_used": {"demographic_parity_difference": 0.1},
        "group_stats": {
            "A": {"positive_rate": 0.6, "size": 100},
            "B": {"positive_rate": 0.41, "size": 100},
        },
    }
    d = _data(monkeypatch, AF.effect_sizes_to_svg, report)
    assert [e["interpretation"] for e in d["effects"]] == ["Exceeds threshold"]
    assert d["effects"][0]["px_offset"] * sign > 0
    # A ratio is not a gap: its 0.0 is the worst value, not the smallest gap.
    assert "Not a gap: disparate_impact" in d["subtitle"]
    assert d["max_effect"] == pytest.approx(1.9)


def test_a_gap_with_no_threshold_is_named_not_banded(monkeypatch):
    report = {
        "metrics": {"average_odds_difference": 0.45, "demographic_parity_difference": 0.02},
        "thresholds_used": {"demographic_parity_difference": 0.1},
        "group_stats": {
            "A": {"positive_rate": 0.5, "size": 100},
            "B": {"positive_rate": 0.48, "size": 100},
        },
    }
    d = _data(monkeypatch, AF.effect_sizes_to_svg, report)
    assert [e["label"] for e in d["effects"]] == [
        AF._METRIC_LABELS["demographic_parity_difference"]
    ]
    assert "No threshold: average_odds_difference" in d["subtitle"]
    assert d["n_no_threshold"] == 1 and d["n_exceeding"] == 0


_ALT = np.array([1, 0] * 30)
UNFAIR = _report(
    np.concatenate([_ALT, _ALT]),
    np.concatenate([_ALT, np.zeros(60, dtype=int)]),
    np.array(["A"] * 60 + ["B"] * 60),
)


def test_a_metric_the_groups_carry_under_its_short_name_is_read(monkeypatch):
    """Measured before: 'High disparity (0.500) in False Positive Rate' from the
    positive rates, on a report whose per-group fpr is 0 for both groups."""
    d = _data(monkeypatch, AF.group_comparison_to_svg, UNFAIR, metric="false_positive_rate")
    fpr = [UNFAIR["group_stats"][g]["fpr"] for g in ("A", "B")]
    assert d["max_disparity"] == pytest.approx(max(fpr) - min(fpr))
    assert d["metric_label"] == "False Positive Rate"
    tpr = [UNFAIR["group_stats"][g]["tpr"] for g in ("A", "B")]
    d = _data(monkeypatch, AF.group_comparison_to_svg, UNFAIR, metric="true_positive_rate")
    assert d["max_disparity"] == pytest.approx(max(tpr) - min(tpr))


def test_a_metric_no_group_carries_is_not_measured(monkeypatch):
    d = _data(monkeypatch, AF.group_comparison_to_svg, UNFAIR, metric="selection_rate_typo")
    assert d["max_disparity"] is None
    assert d["not_assessable"] is True
    assert d["n_ungraded_groups"] == 2


def test_groups_without_the_metric_are_not_compared_with_groups_with_it(monkeypatch):
    report = {
        "group_stats": {
            "A": {"true_positive_rate": 0.95, "positive_rate": 0.5, "size": 100},
            "B": {"positive_rate": 0.0, "size": 100},
            "C": {"true_positive_rate": 0.90, "positive_rate": 0.4, "size": 100},
        }
    }
    d = _data(monkeypatch, AF.group_comparison_to_svg, report, metric="true_positive_rate")
    assert d["max_disparity"] == pytest.approx(0.05)
    assert d["ungraded_groups"] == ["B"]


def test_a_group_with_no_rate_is_not_drawn_at_zero(monkeypatch):
    """Pins the docstring's `, 0` rule: a group that reported no rate stays out of
    the gap and is named."""
    report = {
        "group_stats": {
            "Male": {"positive_rate": 0.56, "size": 100},
            "Female": {"positive_rate": 0.50, "size": 100},
            "ZZ_BARE": {"size": 40},
        }
    }
    d = _data(monkeypatch, AF.group_comparison_to_svg, report)
    assert d["max_disparity"] == pytest.approx(0.06)
    assert d["ungraded_groups"] == ["ZZ_BARE"]
    assert d["worst_group"] != "ZZ_BARE" and d["best_group"] != "ZZ_BARE"


def test_one_measured_group_is_no_disparity(monkeypatch):
    """Pins the one-group suppression: a gap needs two measured groups."""
    report = {"group_stats": {"A": {"positive_rate": 0.7, "size": 100}, "B": {"size": 100}}}
    d = _data(monkeypatch, AF.group_comparison_to_svg, report)
    assert d["max_disparity"] is None
    assert d["disparity_label"] == "No data"
    assert d["not_assessable"] is True


def test_control_the_default_selection_rate_chart_is_unchanged(monkeypatch):
    d = _data(monkeypatch, AF.group_comparison_to_svg, UNFAIR)
    rates = [UNFAIR["group_stats"][g]["positive_rate"] for g in ("A", "B")]
    assert d["max_disparity"] == pytest.approx(max(rates) - min(rates))
    assert d["metric_label"] == "Positive Rate"
    assert d["disparity_label"] == "High"
    reg = {
        "task_type": "regression",
        "group_stats": {
            "A": {"mean_prediction": 3.0, "size": 50},
            "B": {"mean_prediction": 2.5, "size": 50},
        },
    }
    d = _data(monkeypatch, AF.group_comparison_to_svg, reg)
    assert d["max_disparity"] == pytest.approx(0.5)
    assert d["metric_label"] == "Mean Prediction"
