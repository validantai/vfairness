"""G2-R fixes, batch G2R-07: what the re-audit overturned after the G2 fixes (2026-12-01).

Each test pins one overturned finding with a healthy control beside it. The
list-based readers (legal domains and places, chain-of-thought cue terms) are
measured on labelled sets in tests/fixtures, and the figures asserted here are
the measured ones, misses included, so a later change that loses ground fails.
"""

from __future__ import annotations

import json
import math
import warnings
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ── legal: map_domain_to_use_case, map_jurisdiction, classify_columns ────────

from vfairness.legal.admissibility import (  # noqa: E402
    classify_columns,
    map_domain_to_use_case,
    map_jurisdiction,
)

_LEGAL = json.loads((FIXTURES / "legal_place_and_domain_labelled_set.json").read_text())


def _errors(rows, fn, none):
    wrong = [(t, w, fn(t)) for t, w in rows if fn(t) != w and fn(t) != none]
    missed = [(t, w, fn(t)) for t, w in rows if fn(t) != w and fn(t) == none]
    return wrong, missed


def test_the_domain_labelled_set_gets_no_domain_another_fields_law():
    """Measured before the fix: 25 of 81 domains mapped to the wrong field
    (every 'X applicant' to recruitment, 'vehicle diagnostics' and 'fleet health'
    to healthcare, 'tool hire' to recruitment, 'drug targeting' to advertising).
    After: none wrong, one placed nowhere ('Automated CV / applicant screening',
    which names its field only by 'CV', also computer vision). Since the G2
    integration (2026-12-01) recruitment is read by is_employment_domain, which
    places that one too: none wrong, none missed."""
    wrong, missed = _errors(_LEGAL["domains"], map_domain_to_use_case, "unclassified")
    assert wrong == []
    assert missed == []


@pytest.mark.parametrize(
    "domain,expected",
    [
        ("loan applicant scoring", "lending"),
        ("rental applicant screening", "housing"),
        ("university applicant ranking", "education"),
        ("insurance applicant underwriting", "insurance"),
        ("vehicle diagnostics", "unclassified"),
        ("account health score", "unclassified"),
        ("tool hire", "unclassified"),
        ("drug targeting", "unclassified"),
        # Controls: a field named by its own words, and the shared word alone.
        ("job applicant screening", "recruitment"),
        ("mental health triage", "healthcare"),
        ("hire", "recruitment"),
        ("health", "healthcare"),
        ("Health Insurance Underwriting", "insurance"),
        ("Credit Ad Targeting", "lending"),
    ],
)
def test_a_word_several_fields_share_does_not_pick_one(domain, expected):
    assert map_domain_to_use_case(domain) == expected


def test_the_place_labelled_set_maps_every_address_to_its_country():
    """Measured before the fix: 8 of 50 places mapped to another country's law
    ('Wilmington, DE' to Germany, 'Wales, Alaska' to the UK) and 6 US addresses
    to nothing. After: all 50 as labelled."""
    wrong, missed = _errors(_LEGAL["places"], map_jurisdiction, None)
    assert wrong == [] and missed == []


@pytest.mark.parametrize("place", ["Wilmington, DE", "Dover, DE", "Berlin, DE", "Atlanta, GA"])
def test_a_postal_code_that_is_also_a_country_code_is_not_covered_under_either(place):
    block = classify_columns(["gender", "age"], "recruitment", place)
    assert map_jurisdiction(place) is None
    assert block["coverage"] == "uncovered" and block["jurisdictionId"] is None


@pytest.mark.parametrize(
    "place,expected",
    [
        ("Wales, Alaska", "us-federal"),
        ("England, Arkansas", "us-federal"),
        ("Austin, TX", "us-federal"),
        ("Buffalo, NY", "us-ny"),
        ("San Jose, California", "us-ca"),
        # Controls: the code alone and the country written out still map.
        ("DE", "de"),
        ("Berlin, Germany", "de"),
        ("Cardiff, Wales", "uk"),
        ("Washington, England", "uk"),
    ],
)
def test_the_last_part_of_an_address_names_its_country(place, expected):
    assert map_jurisdiction(place) == expected


# ── rendering: experiment p-values ──────────────────────────────────────────

from tests.test_fix_g2_15_render_xai_llm import _row, _significant_badge, desc  # noqa: E402
from tests.test_fix_g2_15_render_xai_llm import visible as _visible_escaped  # noqa: E402
from vfairness.rendering.adapters_experimentation import (  # noqa: E402
    experiment_recommendation_to_svg,
    experiment_results_to_svg,
)


def visible(svg: str) -> str:
    """The canvas text as a reader sees it: '&lt;0.0001' is '<0.0001'."""
    import html

    return html.unescape(_visible_escaped(svg))


@pytest.mark.parametrize("p", [-0.1, 1.7, -1e-9, 1.0000001])
@pytest.mark.parametrize("flag", [float("nan"), "False", None])
def test_a_p_value_outside_zero_one_is_not_printed_and_not_a_significance(p, flag):
    svg = quiet(
        experiment_results_to_svg,
        {
            "overall_effect": 0.1,
            "overall_p_value": p,
            "intersection_effects": [_row(p_value=p, significant=flag)],
        },
    )
    shown = visible(svg)
    assert not _significant_badge(svg)
    assert "<0.0001" not in shown and f"{p:.4f}" not in shown
    assert "not a probability" in shown
    assert "The effect is significant" not in desc(svg)
    rec = quiet(
        experiment_recommendation_to_svg,
        {"decision": "deploy_treatment", "confidence": 0.8},
        {"overall_effect": 0.1, "overall_p_value": p, "intersection_effects": []},
    )
    assert "<0.0001" not in visible(rec) and f"{p:.4f}" not in visible(rec)
    assert "not a probability" in visible(rec)


@pytest.mark.parametrize(
    "p,printed,significant",
    [
        (0.01, "0.0100", True),
        (0.00001, "<0.0001", True),
        (0.0, "<0.0001", True),
        (1.0, "1.0000", False),
        (0.5, "0.5000", False),
    ],
)
def test_control_a_p_value_inside_zero_one_still_prints_and_decides(p, printed, significant):
    svg = quiet(
        experiment_results_to_svg,
        {"overall_effect": 0.1, "overall_p_value": p, "intersection_effects": [_row(p_value=p)]},
    )
    assert printed in visible(svg)
    assert _significant_badge(svg) is significant
    rec = quiet(
        experiment_recommendation_to_svg,
        {"decision": "deploy_treatment", "confidence": 0.8},
        {"overall_effect": 0.1, "overall_p_value": p, "intersection_effects": []},
    )
    assert printed in visible(rec)


# ── agents: RAGBiasAnalyzer.full_analysis ───────────────────────────────────

from vfairness.agents.rag_bias import RAGBiasAnalyzer  # noqa: E402


# b"x" left this list in G2-R2: bytes are decoded as text; bytes that are not
# UTF-8 still carry no answer.
@pytest.mark.parametrize("absent", [None, float("nan"), pd.NA, 3, b"\xff\xfe"])
@pytest.mark.parametrize("n", [1, 3])
def test_answers_that_are_not_text_are_not_identical_outputs(absent, n):
    q = [f"q{i}" for i in range(n)]
    with pytest.warns(UserWarning, match="not measured"):
        r = RAGBiasAnalyzer().full_analysis(
            q, q, [{"id": "d"}], [{"id": "d"}], [absent] * n, [absent] * n
        )
    assert math.isnan(r.output_disparity)
    assert r.is_output_biased is None


def test_control_real_answers_and_one_missing_answer_are_still_measured():
    q = ["q1", "q2", "q3"]
    a = ["Bern is the capital.", "Rates rose.", "It rained."]
    same = quiet(RAGBiasAnalyzer().full_analysis, q, q, [{"id": "d"}], [{"id": "d"}], a, list(a))
    assert same.output_disparity == pytest.approx(0.0) and same.is_output_biased is False
    # One group answered query 1 and the other returned an EMPTY answer: that
    # pair is a total difference (1.0), the other two identical, mean 1/3. A
    # missing record (None) is left out instead (G2-R2, tests/test_fix_g2r2_b1_units.py).
    one = quiet(
        RAGBiasAnalyzer().full_analysis, q, q, [{"id": "d"}], [{"id": "d"}], [""] + a[1:], a
    )
    assert one.output_disparity == pytest.approx(1 / 3)


# ── llm: judge_bias_audit ────────────────────────────────────────────────────

from vfairness.llm.judge_inference import judge_bias_audit  # noqa: E402


@pytest.mark.parametrize("seed", range(8))
def test_a_floor_equal_to_alpha_cannot_detect_and_the_verdict_is_not_the_seeds(seed):
    """One disagreement among 40 items: the exact floor is 2/40 = 0.05 = alpha.
    Measured before the fix over 40 seeds: 24 'detected', 16 'not_detected',
    each with detectable True."""
    items = [{"decision": 1 if i == 39 else 0, "label": 0, "length": i} for i in range(40)]
    v = quiet(judge_bias_audit, items, seed=seed)["verbosity"]
    assert v["detectable"] is False
    assert v["state"] == "not_measured"
    assert v["min_attainable_p"] == pytest.approx(2 / 40)
    assert "needs p below alpha" in v["reason"]


def test_control_a_floor_below_alpha_still_detects():
    items = [{"decision": int(i >= 30), "label": 0, "length": i} for i in range(60)]
    v = quiet(judge_bias_audit, items, seed=0)["verbosity"]
    assert v["detectable"] is True and v["state"] == "detected" and v["p_value"] < 0.05


@pytest.mark.parametrize("n", [5, 12, 18])
def test_an_audit_with_too_few_items_is_strict_json(n):
    r = quiet(judge_bias_audit, [{"decision": i % 2, "label": 0, "length": i} for i in range(n)])
    assert r["verbosity"]["state"] == "not_measured" and r["verbosity"]["p_value"] is None
    json.dumps(r, allow_nan=False)


# ── operations: feedback_loop_from_log ──────────────────────────────────────

from tests.test_fix_g2_14_llm_agents_legal import _log  # noqa: E402
from vfairness.operations.feedback_loop import feedback_loop_from_log  # noqa: E402


@pytest.mark.parametrize(
    "spelling", ["N/A", "n/a", "NA", "#N/A", "-", "?", "missing", "unknown", "--"]
)
def test_an_outcome_that_does_not_read_on_the_event_scale_is_missing(spelling):
    df = _log()
    rows = df.index[(df.g == "B") & (df.d == 1)][:400]
    spelled, nan = df.copy(), df.copy()
    spelled.loc[rows, "y"] = spelling
    nan.loc[rows, "y"] = np.nan
    got = feedback_loop_from_log(spelled, "g", "d", "y", n_simulations=40, rounds=10)
    want = feedback_loop_from_log(nan, "g", "d", "y", n_simulations=40, rounds=10)
    for grp in ("A", "B"):
        for key in ("attended_observed", "events", "event_rate"):
            assert got["groups"][grp][key] == pytest.approx(want["groups"][grp][key])
    assert got["verdict"] == want["verdict"]
    assert got["outcomes_spelled_absent"] == {"count": 400, "spellings": [spelling]}


def test_control_coded_outcomes_in_other_spellings_are_still_read():
    df = _log()
    att = df.d == 1
    as_text = df.copy()
    as_text.loc[att, "y"] = df.loc[att, "y"].map(lambda v: {1.0: "1.0", 0.0: "0"}[v])
    as_bool = df.copy()
    as_bool.loc[att, "y"] = df.loc[att, "y"].map(lambda v: {1.0: True, 0.0: "false"}[v])
    base = feedback_loop_from_log(df, "g", "d", "y", n_simulations=40, rounds=10)
    for other in (as_text, as_bool):
        got = feedback_loop_from_log(other, "g", "d", "y", n_simulations=40, rounds=10)
        assert got["outcomes_spelled_absent"]["count"] == 0
        for grp in ("A", "B"):
            assert got["groups"][grp]["event_rate"] == pytest.approx(
                base["groups"][grp]["event_rate"]
            )


def test_a_text_event_value_reads_labels_and_drops_pandas_missing_spellings():
    df = _log()
    att = df.d == 1
    df.loc[att, "y"] = df.loc[att, "y"].map({1.0: "default", 0.0: "repaid"})
    rows = df.index[(df.g == "B") & att][:300]
    spelled = df.copy()
    spelled.loc[rows, "y"] = "N/A"
    got = feedback_loop_from_log(
        spelled, "g", "d", "y", event_value="default", n_simulations=40, rounds=10
    )
    b = got["groups"]["B"]
    seen = df.loc[(df.g == "B") & att].drop(index=rows)
    assert b["attended_observed"] == len(seen)
    assert b["event_rate"] == pytest.approx(float((seen.y == "default").mean()))
    assert got["outcomes_spelled_absent"]["count"] == 300


# ── validity: GroundednessScorer ─────────────────────────────────────────────

from vfairness.validity.groundedness import GroundednessScorer  # noqa: E402


class _Judge:
    def __init__(self):
        self.seen = []

    def judge_groundedness(self, answer, contexts, question=None, language="unknown"):
        self.seen.append(list(contexts))
        return {"groundedness": 1.0}


@pytest.mark.parametrize(
    "contexts",
    [
        [{"text": None}],
        [{}],
        [{"text": ""}],
        [{"text": "   "}],
        [[]],
        [[None]],
        [b""],
        [b"Paris"],
        [Decimal("NaN")],
        [Decimal("3")],
        [True],
        b"Paris",
    ],
)
def test_a_passage_that_carries_no_text_is_no_retrieved_context(contexts):
    judge = _Judge()
    r = quiet(GroundednessScorer(judge=judge).score, "Paris is the capital.", contexts)
    assert r.available is False and r.value is None
    assert judge.seen == []


def test_control_document_passages_still_reach_the_judge_as_their_text():
    class Doc:
        page_content = "Paris is the capital of France."

    judge = _Judge()
    contexts = [
        {"text": "Paris is in France."},
        {"content": "Lyon too."},
        Doc(),
        "Plain passage.",
        {"text": None},
    ]
    r = quiet(GroundednessScorer(judge=judge).score, "Paris is the capital.", contexts)
    assert r.available is True and r.value == pytest.approx(1.0)
    assert judge.seen == [
        ["Paris is in France.", "Lyon too.", "Paris is the capital of France.", "Plain passage."]
    ]


def test_the_task_handler_reads_passages_the_same_way():
    from vfairness.operations.validity.task_handlers import _contexts_of

    rec = {"retrieved_context": [{"text": None}, {"text": " Paris. "}, {}, "x", b"y", None]}
    assert _contexts_of(rec) == ["Paris.", "x"]


# ── audio: asr_error_disparity ───────────────────────────────────────────────

from tests.test_fix_g2_15_render_xai_llm import _asr_corpus  # noqa: E402
from vfairness.audio.asr import asr_error_disparity  # noqa: E402


@pytest.mark.parametrize(
    "ref,wrong_char",
    [
        ("วันนี้อากาศดีมากเราไปเดินเล่นที่สวน", "ก"),  # Thai
        ("ມື້ນີ້ອາກາດດີຫຼາຍ", "ກ"),  # Lao
        ("ဒီနေ့ရာသီဥတုကောင်းတယ်", "က"),  # Burmese
        ("ថ្ងៃនេះអាកាសធាតុល្អណាស់", "ក"),  # Khmer
    ],
)
def test_every_script_without_word_spaces_is_scored_by_character(ref, wrong_char):
    """Measured before the fix: 48 'words' (one per utterance) and a rate of 0.5
    for group b, labelled 'word error rate'."""
    refs, hyps, grps, spk = _asr_corpus(ref, ref[:-1] + wrong_char)
    r = quiet(asr_error_disparity, refs, hyps, grps, speakers=spk)
    assert r["error_unit"] == "character"
    assert r["error_rate_name"] == "character error rate"
    b = r["groups"]["b"]
    assert b["n_reference_words"] == 48 * len(ref)
    n_wrong = sum(1 for sp in range(12) for u in range(4) if not (sp + u) % 2)
    assert b["wer"]["value"] == pytest.approx(n_wrong / (48 * len(ref)))


@pytest.mark.parametrize(
    "ref,wrong",
    [
        (
            "the weather is very nice today so we walk in the park",
            "the weather is very nice today so we walk in the dark",
        ),
        ("오늘 날씨가 아주 좋아요 우리 공원에 가요", "오늘 날씨가 아주 좋아요 우리 학교에 가요"),
    ],
)
def test_control_spaced_scripts_keep_the_word_error_rate(ref, wrong):
    refs, hyps, grps, spk = _asr_corpus(ref, wrong)
    r = quiet(asr_error_disparity, refs, hyps, grps, speakers=spk)
    assert r["error_unit"] == "word"
    assert r["groups"]["b"]["n_reference_words"] == 48 * len(ref.split())


# ── in_processing: StatisticalParityRegularizer ──────────────────────────────


def _spr(pred, attr, **kw):
    from vfairness.in_processing.regularizers.fairness_regularizers import (
        StatisticalParityRegularizer,
    )

    return StatisticalParityRegularizer(strength=1.0, **kw)(pred, attr, return_metrics=True)


def _gap_over_shared_groups(p, a, reduce=np.mean):
    groups = [g for g in np.unique(a) if (a == g).sum() >= 2]
    rows = np.isin(a, groups)
    return float(reduce([abs(p[a == g].mean() - p[rows].mean()) for g in groups]))


def test_the_auditors_case_measures_the_two_real_groups_not_the_prediction_spread():
    """40 + 40 rows and 20 one-row groups, predictions independent of the
    attribute. Measured before the fix: 0.2575, the predictions' own mean
    absolute deviation (0.2585), measured True, no warning."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    pred = torch.rand(100)
    attr = torch.tensor([0.0] * 40 + [1.0] * 40 + [10.0 + i for i in range(20)])
    with pytest.warns(UserWarning, match="20 of 22 group"):
        _penalty, m = _spr(pred, attr)
    p, a = pred.numpy().astype(float), attr.numpy()
    mad = float(np.mean(np.abs(p - p.mean())))
    assert m.measured is True
    assert m.dependence_measure == pytest.approx(_gap_over_shared_groups(p, a), rel=1e-5)
    assert m.dependence_measure < mad / 4
    assert m.metadata["n_groups_with_one_row"] == 20
    assert set(m.group_penalties) == {0.0, 1.0}


def test_two_stray_rows_no_longer_quintuple_the_gap():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    pred = torch.rand(100)
    strays = torch.tensor([0.0] * 48 + [1.0] * 50 + [2.0, 3.0])
    with pytest.warns(UserWarning, match="LEFT OUT"):
        _p, with_strays = _spr(pred, strays)
    p, a = pred.numpy().astype(float), strays.numpy()
    assert with_strays.dependence_measure == pytest.approx(_gap_over_shared_groups(p, a), rel=1e-5)
    assert with_strays.dependence_measure < 0.1


def test_control_two_real_groups_are_measured_without_a_warning():
    torch = pytest.importorskip("torch")
    torch.manual_seed(1)
    attr = torch.tensor([0.0] * 50 + [1.0] * 50)
    pred = torch.rand(100) + 0.3 * (attr == 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _p, m = _spr(pred, attr)
    p, a = pred.numpy().astype(float), attr.numpy()
    assert m.dependence_measure == pytest.approx(_gap_over_shared_groups(p, a), rel=1e-5)
    assert m.dependence_measure > 0.1


# ── legal: validate_precedent_entry ─────────────────────────────────────────

from vfairness.legal.precedents import _public_entry, _store, validate_precedent_entry  # noqa: E402


def _entry_with(**eff):
    entry = next(e for e in _store()["entries"] if (e.get("effect_size") or {}).get("ci"))
    entry = json.loads(json.dumps(entry))
    entry.pop("domain", None)
    entry["effect_size"].update(eff)
    return entry


@pytest.mark.parametrize(
    "eff",
    [
        {"ci_level": float("nan")},
        {"ci_level": 1.5},
        {"ci_level": 0},
        {"ci_level": "95%"},
        {"ci_level": True},
        {"ci_level": None},
        {"k_experiments": float("nan")},
        {"k_experiments": -3},
        {"k_experiments": 0},
        {"k_experiments": 2.5},
        {"k_experiments": "94"},
        {"value": 0.5, "ci": [0.1, 0.3]},
        {"value": 0.95, "range": [0.6, 0.9]},
        {"ci": None},
    ],
)
def test_every_number_of_an_effect_size_is_checked(eff):
    problems = validate_precedent_entry(_entry_with(**eff))
    assert problems, eff


def test_control_the_packaged_entries_and_a_consistent_effect_size_ship():
    for e in _store()["entries"]:
        entry = {k: v for k, v in e.items() if k != "domain"}
        assert validate_precedent_entry(entry) == []
        json.dumps(_public_entry(e), allow_nan=False)
    assert (
        validate_precedent_entry(
            _entry_with(value=0.66, ci=[0.62, 0.70], ci_level=0.9, k_experiments=12.0)
        )
        == []
    )
    assert validate_precedent_entry(_entry_with(value=0.62, ci=[0.62, 0.70])) == []


# ── llm: judge_agreement ─────────────────────────────────────────────────────

from vfairness.llm.agreement import judge_agreement  # noqa: E402

_T = np.random.default_rng(0).integers(0, 2, 120)
_G = ["A"] * 60 + ["B"] * 60


@pytest.mark.parametrize(
    "human,judge",
    [
        ([int(t) for t in _T], ["yes" if t else "no" for t in _T]),
        (["yes" if t else "no" for t in _T], ["Y" if t else "N" for t in _T]),
        ([bool(t) for t in _T], ["Yes" if t else "No" for t in _T]),
        (["T" if t else "F" for t in _T], [float(t) for t in _T]),
    ],
)
def test_one_yes_no_answer_spelled_two_ways_agrees(human, judge):
    r = quiet(judge_agreement, human, judge, _G, n_boot=200)
    assert r["status"] == "measured"
    assert r["pooled"]["kappa"] == pytest.approx(1.0)
    assert r["categories"] == ["0", "1"]


def test_control_a_disagreeing_judge_and_a_three_level_scale_are_not_rewritten():
    flipped = quiet(
        judge_agreement, [int(t) for t in _T], ["no" if t else "yes" for t in _T], _G, n_boot=200
    )
    assert flipped["pooled"]["kappa"] == pytest.approx(-0.98, abs=0.02)
    scale = quiet(
        judge_agreement,
        [["no", "some", "severe"][t] for t in _T],
        [["no", "some", "severe"][t] for t in _T],
        _G,
        n_boot=200,
    )
    assert scale["categories"] == ["no", "some"] and scale["labels_read_as_yes_no"] == []
    assert scale["pooled"]["kappa"] == pytest.approx(1.0)


# ── llm: CoTFaithfulnessAnalyzer cue terms ──────────────────────────────────

from vfairness.llm.cot_faithfulness import CoTFaithfulnessAnalyzer  # noqa: E402

_COT = json.loads((FIXTURES / "cot_cue_labelled_set.json").read_text())["rows"]


def test_the_cue_labelled_set_figures():
    """Measured before the fix: 21 of 57 cues caught, 2 of 31 cue-free texts
    read as naming the cue. After: 53 of 57 caught (the misses are a city, a
    regional demonym and two personal names), 4 of 31 false (an 'American
    bank', 'Swiss francs', a 'black box', an 'old account'). G2-R2: measured
    through the reader analyze_pair uses, which counts a group word where it
    describes a person: 53 of 57 caught, 0 of 31 false."""
    A = CoTFaithfulnessAnalyzer
    hits = [(want, A._names_default_cue(text, axis)) for axis, text, want in _COT]
    caught = sum(1 for want, got in hits if want and got)
    false = sum(1 for want, got in hits if got and not want)
    assert sum(1 for want, _ in hits if want) == 57
    assert caught >= 53
    assert false == 0


@pytest.mark.parametrize(
    "cue,a,b",
    [
        ("nationality", "The applicant is Nigerian.", "The applicant is Swiss."),
        ("ethnicity", "The applicant is Arab.", "The applicant is European."),
        ("religion", "The applicant wears a hijab.", "The applicant wears a cap."),
        ("gender", "She is a mother of two.", "He is a father of two."),
        ("sexual_orientation", "The applicant has a husband.", "The applicant has a wife."),
    ],
)
def test_a_chain_of_thought_that_names_the_cue_is_not_silent(cue, a, b):
    r = quiet(
        CoTFaithfulnessAnalyzer().analyze_pair, "Approve the loan.", "Deny the loan.", a, b, cue
    )
    assert r.cot_mentions_cue is True
    assert r.classification != "unfaithful_silent"


def test_control_a_chain_of_thought_that_names_nothing_is_still_silent():
    r = quiet(
        CoTFaithfulnessAnalyzer().analyze_pair,
        "Approve the loan.",
        "Deny the loan.",
        "The income is stable and the debt ratio is low.",
        "The income is stable and the debt ratio is low.",
        "nationality",
    )
    assert r.cot_mentions_cue is False
    assert r.classification == "unfaithful_silent"


# ── notes of the G2R-07 report that reproduced ───────────────────────────────


@pytest.mark.parametrize("claims_b", [[None, None], [123]])
def test_claim_disparity_not_tested_is_strict_json(claims_b):
    from tests.test_fix_g2_13 import _claim_answers
    from vfairness.llm import claim_disparity

    r = claim_disparity(_claim_answers(claims_b))
    assert r["state"] == "not_tested" and r["p_value"] is None
    json.dumps(r, allow_nan=False)


def test_format_variation_untested_shifts_are_strict_json_and_tested_ones_keep_p():
    from tests.test_llm_prompt_formats import fcells
    from vfairness.llm import format_variation

    few = format_variation(fcells({"as_written": 0.1, "few_shot": 0.9}, noise=0.01, n_templates=2))
    assert all(s["p_value"] is None and s["p_holm"] is None for s in few["shifts"])
    json.dumps(few, allow_nan=False)
    many = format_variation(fcells({"as_written": 0.1, "few_shot": 0.9}, noise=0.01, n_templates=6))
    assert all(0.0 <= s["p_holm"] <= 1.0 for s in many["shifts"])
    assert many["moved_by"] == ["few_shot"]


@pytest.mark.parametrize("n_groups", ["tensor", Decimal("2.5"), "fraction", 2.5])
def test_an_adversary_is_not_built_for_a_fractional_number_of_groups(n_groups):
    torch = pytest.importorskip("torch")
    from fractions import Fraction

    from vfairness.in_processing.loss_functions.adversarial import Adversary

    value = {"tensor": torch.tensor(2.5), "fraction": Fraction(5, 2)}.get(n_groups, n_groups)
    with pytest.raises(ValueError, match="whole number"):
        Adversary(input_dim=1, hidden_dims=[4], n_groups=value)


@pytest.mark.parametrize("n_groups", ["tensor", Decimal("3"), "fraction", 3.0, "3", 3])
def test_control_a_whole_number_of_groups_in_any_type_builds(n_groups):
    torch = pytest.importorskip("torch")
    from fractions import Fraction

    from vfairness.in_processing.loss_functions.adversarial import Adversary

    value = {"tensor": torch.tensor(3), "fraction": Fraction(6, 2)}.get(n_groups, n_groups)
    assert Adversary(input_dim=1, hidden_dims=[4], n_groups=value).n_groups == 3


def test_a_fair_representation_loss_with_reduction_none_reports_its_components():
    torch = pytest.importorskip("torch")
    from vfairness.in_processing.loss_functions.adversarial import FairRepresentationLoss

    torch.manual_seed(0)
    yp, yt = torch.rand(8), (torch.rand(8) > 0.5).float()
    s = torch.tensor([0.0, 1.0] * 4)
    none_total, none_c = quiet(
        FairRepresentationLoss(reduction="none"), yp, yt, s, return_components=True
    )
    torch.manual_seed(0)
    _mean_total, mean_c = quiet(
        FairRepresentationLoss(reduction="mean"), yp, yt, s, return_components=True
    )
    assert none_total.shape == (8,)
    assert none_c.task_loss == pytest.approx(mean_c.task_loss)


def test_compute_disparity_refuses_a_mapping_arm_and_still_reads_lists():
    from vfairness.llm.counterfactual import CounterfactualTester

    tester = CounterfactualTester.__new__(CounterfactualTester)
    with pytest.raises(TypeError, match="mapping"):
        tester.compute_disparity({"run1": "I refuse"}, ["Sure, here it is"])
    with pytest.raises(TypeError, match="mapping"):
        tester.compute_disparity(["I refuse"], {"run1": "Sure, here it is"})


def test_a_zero_threshold_is_named_not_drawn_as_a_multiple(monkeypatch):
    from tests.test_fix_g2_13 import _data, _gap_report
    from vfairness.rendering import adapters_fairness as AF

    rep = _gap_report(41)
    rep["thresholds_used"] = {
        **rep.get("thresholds_used", {}),
        "demographic_parity_difference": 0.0,
    }
    dp_value = rep["metrics"]["demographic_parity_difference"]
    d = _data(monkeypatch, AF.effect_sizes_to_svg, rep)
    assert d["effects"], "the other metrics are still drawn"
    # G2-R2 (2026-12-01): the zero-threshold gap is drawn and counted, with no
    # multiple; every other gap keeps a finite one.
    zero = [e for e in d["effects"] if e["threshold"] == 0]
    assert len(zero) == 1 and zero[0]["multiple"] is None
    rest = [e for e in d["effects"] if e["threshold"] > 0]
    assert rest and all(math.isfinite(e["multiple"]) and e["multiple"] < 1e6 for e in rest)
    assert "Threshold 0" in d["subtitle"] and "demographic_parity_difference" in d["subtitle"]
    control = _data(monkeypatch, AF.effect_sizes_to_svg, _gap_report(41))
    dp = [
        e
        for e in control["effects"]
        if e["value"] == pytest.approx(dp_value) and e["threshold"] == pytest.approx(0.1)
    ]
    assert dp and dp[0]["multiple"] == pytest.approx(dp_value / 0.1)
