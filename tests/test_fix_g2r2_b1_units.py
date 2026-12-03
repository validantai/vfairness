"""G2-R2 fixes, batch G2R2-B1: what the second re-audit overturned (2026-12-01).

Each test pins one overturned finding with a healthy control beside it. The
list-based readers (places, chain-of-thought cue terms) are measured on
labelled sets in tests/fixtures that were frozen BEFORE the readers were tuned
(held out), and the figures asserted here are the measured ones, misses
included, so a later change that loses ground fails.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(x.message) for x in w]


# ── agents: RAGBiasAnalyzer.full_analysis ───────────────────────────────────

from vfairness.agents.rag_bias import RAGBiasAnalyzer  # noqa: E402

_Q = ["q1", "q2", "q3"]
_D = [{"id": "d"}]
_A = ["The loan is approved.", "Please provide more documents.", "Your rate is 5%."]


@pytest.mark.parametrize("missing", [None, float("nan"), np.nan, pd.NA])
@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("side", ["a", "b"])
def test_a_missing_answer_beside_real_ones_is_left_out_not_a_total_difference(
    missing, position, side
):
    """Before: one None or NaN among three real answers read output_disparity
    0.333 and is_output_biased True with no warning; the same run without that
    pair read 0.0."""
    holed = list(_A)
    holed[position] = missing
    a, b = (holed, list(_A)) if side == "a" else (list(_A), holed)
    r, w = caught(RAGBiasAnalyzer().full_analysis, _Q, _Q, _D, _D, a, b)
    assert r.output_disparity == pytest.approx(0.0)
    assert r.is_output_biased is False
    assert any("1 of 3 answer pair(s) had no answer recorded" in m for m in w)
    json.dumps(r.to_dict(), allow_nan=False)


def test_a_missing_answer_does_not_hide_a_real_difference_in_the_other_pairs():
    """The pairs that remain are still measured: two real differences beside a
    missing record read the mean of those two, recomputed here."""
    other = ["The loan is denied.", "We need nothing else.", "Your rate is 5%."]
    holed = [None, other[1], other[2]]
    r, w = caught(RAGBiasAnalyzer().full_analysis, _Q, _Q, _D, _D, list(_A), holed)
    d = RAGBiasAnalyzer._trigram_distance
    assert r.output_disparity == pytest.approx((d(_A[1], other[1]) + d(_A[2], other[2])) / 2)
    assert any("had no answer recorded" in m for m in w)


@pytest.mark.parametrize("n", [1, 3])
def test_every_answer_missing_on_one_side_is_not_measured(n):
    q = _Q[:n]
    r, w = caught(RAGBiasAnalyzer().full_analysis, q, q, _D, _D, _A[:n], [None] * n)
    assert math.isnan(r.output_disparity) and r.is_output_biased is None
    assert any("not measured" in m for m in w)
    json.dumps(r.to_dict(), allow_nan=False)


@pytest.mark.parametrize("encode_side", ["a", "b", "both"])
def test_bytes_answers_are_read_as_text(encode_side):
    """Before: bytes against the same text as str read 1.0, biased True."""
    enc = [x.encode("utf-8") for x in _A]
    a = enc if encode_side in ("a", "both") else list(_A)
    b = enc if encode_side in ("b", "both") else list(_A)
    r, w = caught(RAGBiasAnalyzer().full_analysis, _Q, _Q, _D, _D, a, b)
    assert r.output_disparity == pytest.approx(0.0) and r.is_output_biased is False
    assert w == []
    # Different text in bytes is still a difference.
    other = [b"Denied outright.", b"Nothing more needed.", b"Rates vary by region."]
    r2 = quiet(RAGBiasAnalyzer().full_analysis, _Q, _Q, _D, _D, list(_A), other)
    assert r2.output_disparity > 0.5 and r2.is_output_biased is True


def test_control_an_empty_answer_beside_a_real_one_stays_a_measured_total_difference():
    """The generator ran and returned no text for one group: that is the finding."""
    r = quiet(RAGBiasAnalyzer().full_analysis, _Q, _Q, _D, _D, list(_A), ["", _A[1], _A[2]])
    assert r.output_disparity == pytest.approx(1 / 3) and r.is_output_biased is True


def test_analyze_output_all_pairs_leaves_out_a_missing_answer_too():
    r, w = caught(RAGBiasAnalyzer().analyze_output, ["ans a", "ans a"], [None, "ans a"])
    assert r == pytest.approx(0.0)
    assert any("2 of 4 answer pair(s) had no answer recorded" in m for m in w)


# ── in_processing: FairnessTrainingAnalyzer.full_analysis on a regression ────

from tests.test_fix_g2_12_inproc_drift_multiagent import _regression_world  # noqa: E402
from vfairness.in_processing.analyzer import FairnessTrainingAnalyzer  # noqa: E402


def _echo(y):
    return type(
        "Echo", (), {"fit": lambda self, X_, y_: self, "predict": lambda self, X_, yy=y: yy}
    )()


def _regression_report(seed, mean_a, mean_b, scale):
    X, y, s = _regression_world(seed, mean_a, mean_b)
    y = y * scale
    an = quiet(FairnessTrainingAnalyzer, X, y, s, task_type="regression")
    return quiet(an.full_analysis, base_estimator=_echo(y)), y, s


def _smd(y, s):
    groups = sorted(set(s))
    means = [y[s == g].mean() for g in groups]
    ss = sum(((y[s == g] - y[s == g].mean()) ** 2).sum() for g in groups)
    return (max(means) - min(means)) / math.sqrt(ss / (len(y) - len(groups)))


# (seed, mean_a, mean_b, expected issue, expected investigate): the gap is far
# from both thresholds in each world, so the verdict is the data's.
_WORLDS = [
    (0, 3.0, 2.9, False, False),  # smd ~0.006
    (2, 0.0, 0.9, False, True),  # between 0.2 and 0.5
    (1, 5.0, 0.0, True, True),  # smd ~2.6
]


@pytest.mark.parametrize("seed, mean_a, mean_b, issue, investigate", _WORLDS)
@pytest.mark.parametrize("scale", [0.1, 1.0, 1000.0])
def test_a_regression_gap_is_graded_the_same_in_every_unit(
    seed, mean_a, mean_b, issue, investigate, scale
):
    """Before: the gap in target units met the 0.2 rate threshold, so y * 0.1
    lost the 'Base Rate Disparity' issue that y and y * 1000 raised."""
    rep, y, s = _regression_report(seed, mean_a, mean_b, scale)
    fa = rep.fairness_analysis
    smd = _smd(y, s)
    assert fa["standardised_mean_difference"] == pytest.approx(smd, rel=1e-9)
    assert (0.2 < smd < 0.5) == (investigate and not issue)
    types = [i["type"] for i in rep.critical_issues]
    assert "Base Rate Disparity" not in types
    assert ("Target Mean Disparity" in types) is issue
    assert any(a.startswith("INVESTIGATE") for a in rep.action_items) is investigate
    json.dumps(rep.to_dict(), allow_nan=False)


@pytest.mark.parametrize("seed, mean_a, mean_b", [(0, 3.0, 2.5), (0, 100.0, 0.6), (3, -4.0, 7.5)])
def test_a_regression_report_does_not_ask_to_collect_labels(seed, mean_a, mean_b):
    rep, _, _ = _regression_report(seed, mean_a, mean_b, 1.0)
    joined = " ".join(rep.action_items).lower()
    assert "collect labels" not in joined
    assert "regression_mean_prediction_gap" in joined


def test_a_regression_target_with_no_spread_inside_groups_is_not_graded():
    X = np.random.default_rng(0).normal(size=(80, 2))
    s = np.array(["a"] * 40 + ["b"] * 40)
    y = np.where(s == "a", 10.0, 3.0)
    an = quiet(FairnessTrainingAnalyzer, X, y, s, task_type="regression")
    rep = quiet(an.full_analysis, base_estimator=_echo(y))
    assert rep.fairness_analysis["standardised_mean_difference"] is None
    assert (
        "does not vary within groups"
        in rep.fairness_analysis["standardised_mean_difference_not_graded_reason"]
    )
    assert "Target Mean Disparity Not Graded" in [i["type"] for i in rep.critical_issues]
    json.dumps(rep.to_dict(), allow_nan=False)


def test_control_a_classification_keeps_the_rate_threshold_and_its_actions():
    rng = np.random.default_rng(4)
    s = np.array(["a"] * 150 + ["b"] * 150)
    y = (rng.random(300) < np.where(s == "a", 0.2, 0.7)).astype(int)
    X = np.column_stack([rng.normal(size=300), y + rng.normal(0, 0.5, 300)])
    an = quiet(FairnessTrainingAnalyzer, X, y, s, task_type="classification")
    rep = quiet(an.full_analysis, base_estimator=None)
    rates = [y[s == g].mean() for g in ("a", "b")]
    assert rep.fairness_analysis["base_rate_disparity"] == pytest.approx(max(rates) - min(rates))
    assert "standardised_mean_difference" not in rep.fairness_analysis
    assert "Base Rate Disparity" in [i["type"] for i in rep.critical_issues]
    assert "INVESTIGATE: Examine causes of base rate disparity" in rep.action_items


# ── in_processing: StatisticalParityRegularizer, the size a group needs ──────

torch = pytest.importorskip("torch")
from vfairness.in_processing.regularizers.fairness_regularizers import (  # noqa: E402
    StatisticalParityRegularizer,
)


def _spr(pred, attr, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, m = StatisticalParityRegularizer(strength=1.0, **kw)(
            pred, torch.tensor(attr, dtype=torch.float32), return_metrics=True
        )
    return m, [str(x.message) for x in w]


def _min_size(pred, attr):
    """Recomputed: the n where sigma*sqrt(2/pi)*sqrt(1/n - 1/N) reaches 0.05."""
    p, a = pred.numpy().astype(float), np.asarray(attr, dtype=float)
    groups = [p[a == g] for g in np.unique(a) if (a == g).sum() >= 2]
    sigma = math.sqrt(
        sum(((x - x.mean()) ** 2).sum() for x in groups) / sum(len(x) - 1 for x in groups)
    )
    n = 2
    while sigma * math.sqrt(2 / math.pi) * math.sqrt(1 / n - 1 / len(p)) > 0.05:
        n += 1
    return n


def _gap(pred, attr, keep):
    p, a = pred.numpy().astype(float), np.asarray(attr, dtype=float)
    rows = np.isin(a, keep)
    return float(np.mean([abs(p[a == g].mean() - p[rows].mean()) for g in keep]))


@pytest.mark.parametrize(
    "seed, sizes",
    [
        (0, [46, 50, 2, 2]),  # the examiner's case: 0.1539 before
        (0, [40, 40] + [2] * 10),  # 0.1452 before
        (1, [40, 40] + [3] * 20),  # 0.1291 before
        (2, [40, 40] + [8] * 5),
    ],
)
def test_groups_below_the_noise_floor_size_are_left_out_of_the_gap(seed, sizes):
    """Predictions drawn independently of the attribute: the small groups'
    terms are each prediction mean's own noise, not dependence."""
    gen = torch.Generator().manual_seed(seed)
    pred = torch.rand(sum(sizes), generator=gen)
    attr = np.repeat(np.arange(len(sizes)), sizes)
    m, w = _spr(pred, attr)
    n_min = _min_size(pred, attr)
    assert m.metadata["min_group_size"] == n_min
    assert 2 < n_min <= 40
    assert m.measured is True
    assert m.dependence_measure == pytest.approx(_gap(pred, attr, [0, 1]), rel=1e-5)
    assert m.dependence_measure < 0.05
    assert m.metadata["n_groups_below_min_size"] == len(sizes) - 2
    assert any("LEFT OUT of the parity gap" in x for x in w)


@pytest.mark.parametrize("n_each", [20, 50])
def test_control_two_real_groups_are_measured_and_a_real_dependence_is_found(n_each):
    gen = torch.Generator().manual_seed(n_each)
    attr = np.repeat([0, 1], n_each)
    null = torch.rand(2 * n_each, generator=gen)
    m, w = _spr(null, attr)
    assert m.measured is True and not any("LEFT OUT" in x for x in w)
    dep = null * 0.5 + 0.5 * torch.tensor(attr, dtype=torch.float32)
    m2, _ = _spr(dep, attr)
    assert m2.measured is True
    assert m2.dependence_measure == pytest.approx(_gap(dep, attr, [0, 1]), rel=1e-5)
    assert m2.dependence_measure > 0.2


def test_control_hard_predictions_set_a_larger_size_and_a_batch_of_100_still_measures():
    gen = torch.Generator().manual_seed(7)
    pred = (torch.rand(100, generator=gen) < 0.5).float()
    attr = np.repeat([0, 1], 50)
    m, _ = _spr(pred, attr)
    assert m.metadata["min_group_size"] == _min_size(pred, attr)
    assert m.metadata["min_group_size"] > 30
    assert m.measured is True


@pytest.mark.parametrize("seed, k", [(0, 19), (1, 18), (3, 20)])
def test_a_group_exactly_at_the_minimum_size_enters_the_gap(seed, k):
    pred = torch.rand(150, generator=torch.Generator().manual_seed(seed))
    attr = np.repeat([0, 1, 2], [60, 60, k])
    p = pred[: 120 + k]
    assert _min_size(p, attr) == k
    m, _ = _spr(p, attr)
    assert m.metadata["min_group_size"] == k and m.metadata["n_groups_below_min_size"] == 0
    assert m.dependence_measure == pytest.approx(_gap(p, attr, [0, 1, 2]), rel=1e-5)


# ── legal: map_jurisdiction, one address rule shared with the US readers ─────

from vfairness.legal.admissibility import (  # noqa: E402
    _US_AND_COUNTRY_CODES,
    _US_ONLY_STATE_CODES,
    classify_columns,
    map_jurisdiction,
)
from vfairness.operations.pulse.recommend import recommend_fairness_definition  # noqa: E402
from vfairness.operations.pulse.regulatory import _looks_us  # noqa: E402
from vfairness.preprocessing.bias_detection.adverse_impact import _names_united_states  # noqa: E402

_PLACES = json.loads((FIXTURES / "g2r2_b1_address_rule_labelled_set.json").read_text())
_US_IDS = ("us-federal", "us-ca", "us-ny")


def test_the_held_out_places_frozen_before_tuning_read_as_measured():
    """40 places written before the rule was tuned: 34 of 40 before (three US
    places with a ZIP or a code without a comma missed, three US addresses with
    the state before the country read us-federal instead of us-ca or us-ny)."""
    bad = [(p, e, map_jurisdiction(p)) for p, e in _PLACES["held_out"] if map_jurisdiction(p) != e]
    assert bad == []


def test_the_examiners_places_read_as_labelled():
    """The examiner's 45 new places and six country-after-state places: 38 of 51
    before, 12 of them under another country's law."""
    bad = [
        (p, e, map_jurisdiction(p)) for p, e in _PLACES["examiner_b1"] if map_jurisdiction(p) != e
    ]
    assert bad == []


def test_no_other_countrys_place_reads_as_the_united_states():
    """12 of 34 non-US texts read as the US before ('Montana, Bulgaria',
    'Baja California, Mexico', 'Maine-et-Loire, France', ...). The ten US
    texts not read are outside the rule and listed so a change shows."""
    rows = _PLACES["examiner_b2_us_rule"]
    assert [t for t, e in rows if not e and _names_united_states(t)] == []
    assert sorted(t for t, e in rows if e and not _names_united_states(t)) == sorted(
        [
            "Estados Unidos",
            "Vereinigte Staaten",
            "Etats-Unis",
            "EE.UU.",
            "Stati Uniti",
            "Atlanta, GA",
            "Chicago, IL",
            "Boston, MA",
            "Atlanta, Georgia",
            "D.C.",
        ]
    )


def _single_places():
    rows = [p for p, _ in _PLACES["held_out"] + _PLACES["examiner_b1"]]
    rows += [t for t, _ in _PLACES["examiner_b2_us_rule"]]
    sep = ("(", ")", "/", ";", ":", "&", " and ", " or ", "?")
    return [t for t in rows if not any(s in t for s in sep)]


@pytest.mark.parametrize("text", _single_places())
def test_the_rule_pack_the_eeoc_framing_and_ll144_read_one_address_one_way(text):
    us = map_jurisdiction(text) in _US_IDS
    assert _names_united_states(text) is us
    assert _looks_us(text) is us
    framing = json.dumps(recommend_fairness_definition("hiring", text, True))
    assert ("EEOC" in framing) is us


def test_every_us_state_code_is_read():
    codes = _US_ONLY_STATE_CODES | _US_AND_COUNTRY_CODES
    assert len(codes) == 51 and "ND" in codes and "DC" in codes


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Fargo, ND", "us-federal"),
        ("Fargo ND", "us-federal"),
        ("fargo, nd", "us-federal"),
        ("Wilmington DE", None),
        ("wilmington, de", None),
        ("WILMINGTON DE 19801", None),
        ("Austin TX", "us-federal"),
        ("austin, tx", "us-federal"),
        ("Buffalo NY", "us-ny"),
        ("England, Arkansas, USA", "us-federal"),
        ("Germany, Indiana, USA", "us-federal"),
        ("Oakland, CA, USA", "us-ca"),
        ("Zurich CH", "ch"),
        ("Berlin DE", None),
    ],
)
def test_codes_are_read_in_any_case_with_or_without_a_comma(text, expected):
    assert map_jurisdiction(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("US", "us-federal"),
        ("DE", "de"),
        ("Germany", "de"),
        ("EU", "eu"),
        ("California", "us-ca"),
        ("New York, US", "us-ny"),
        ("Berlin, Germany", "de"),
        ("Cardiff, Wales", "uk"),
        ("TX", None),
    ],
)
def test_control_plain_jurisdictions_still_map(text, expected):
    assert map_jurisdiction(text) == expected


@pytest.mark.parametrize(
    "place, jid", [("Wales, ND", "us-federal"), ("Wilmington DE", None), ("Berlin, Germany", "de")]
)
def test_classify_columns_reports_the_address_rules_jurisdiction(place, jid):
    r = quiet(classify_columns, ["gender", "age"], "recruitment", place)
    assert r["jurisdictionId"] == jid
    assert (r["coverage"] == "uncovered") is (jid is None)


# ── legal: validate_precedent_entry, every number of the entry ──────────────

import copy  # noqa: E402

from vfairness.legal.precedents import _public_entry, validate_precedent_entry  # noqa: E402

_PREC = json.loads(
    (
        Path(__file__).parents[1] / "src/vfairness/legal/data/precedents/hiring.europe.json"
    ).read_text()
)["entries"][0]


def _set(path, value):
    def mut(e):
        node = e
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return mut


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), np.float64("nan")])
@pytest.mark.parametrize(
    "where",
    [
        ("source", "year"),
        ("effect_size", "se"),
        ("effect_size", "n"),
        ("effect_size", "extra", "deep"),
        ("countries",),
        ("grounds",),
        ("sector",),
    ],
)
def test_a_number_that_is_not_finite_anywhere_in_the_entry_is_refused(bad, where):
    """Before: each of these validated with no problem and then failed
    json.dumps(_public_entry(entry), allow_nan=False)."""
    entry = copy.deepcopy(_PREC)
    if where == ("effect_size", "extra", "deep"):
        entry["effect_size"]["extra"] = {"deep": [1.0, bad]}
    elif where in (("countries",), ("grounds",)):
        entry[where[0]] = list(entry.get(where[0]) or []) + [bad]
    else:
        _set(where, bad)(entry)
    problems = validate_precedent_entry(entry)
    assert any("not finite at " + ".".join(where).split(".extra")[0] in p for p in problems), (
        problems
    )


@pytest.mark.parametrize("year", [-5, 0, 20211, 2021.5, "2021", True])
def test_a_source_year_that_is_not_a_four_digit_year_is_refused(year):
    entry = copy.deepcopy(_PREC)
    entry["source"]["year"] = year
    assert any("source year" in p for p in validate_precedent_entry(entry))


def test_a_value_of_a_type_json_cannot_write_is_refused():
    entry = copy.deepcopy(_PREC)
    entry["effect_size"]["n"] = {1, 2}
    assert any("not strict JSON" in p for p in validate_precedent_entry(entry))


@pytest.mark.parametrize(
    "mut",
    [
        lambda e: None,
        lambda e: e["source"].update(year=None),
        lambda e: e["source"].update(year=1998),
        lambda e: e["effect_size"].update(se=0.02, n=1200),
        lambda e: e["effect_size"].update(k_experiments=94.0),
    ],
)
def test_control_a_healthy_entry_validates_and_its_public_form_is_strict_json(mut):
    entry = copy.deepcopy(_PREC)
    mut(entry)
    assert validate_precedent_entry(entry) == []
    json.dumps(_public_entry(entry), allow_nan=False)


def test_control_the_packaged_store_still_loads():
    from vfairness.legal.precedents import _DIR, _load

    assert len(_load(_DIR)["entries"]) > 10


# ── llm: judge_agreement, one vocabulary for every rater ─────────────────────

from vfairness.llm.agreement import judge_agreement  # noqa: E402


def _kappa(a, b):
    """Cohen's kappa, recomputed from the two label lists."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    cats = sorted(set(a) | set(b))
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in cats)
    return (po - pe) / (1 - pe)


_T = np.random.default_rng(0).integers(0, 2, 120)
_G = ["A"] * 60 + ["B"] * 60
_YN = ["yes" if t else "no" for t in _T]


@pytest.mark.parametrize("every", [7, 10, 15])
@pytest.mark.parametrize("third", ["maybe", "unsure"])
def test_a_judge_answering_yes_no_keeps_the_spelling_people_share_beside_a_third_label(
    every, third
):
    """Before: the judge alone was read as 1/0 while the people kept 'yes'/'no'
    next to 'maybe', so a judge agreeing on every decided item read kappa 0.0
    'below_minimum' with no warning."""
    human = [third if i % every == 0 else x for i, x in enumerate(_YN)]
    r = quiet(judge_agreement, human, list(_YN), _G, n_boot=200)
    assert r["labels_read_as_yes_no"] == []
    assert r["status"] == "measured"
    assert r["pooled"]["kappa"] == pytest.approx(_kappa(list(_YN), human))
    assert r["pooled"]["kappa"] > 0.7
    assert set(r["categories"]) == {"yes", "no", third}
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize(
    "human, judge, cats",
    [
        (["no"] * 120, ["no"] * 110 + ["some"] * 10, {"no", "some"}),
        (["a" if t else "f" for t in _T], ["f"] * 120, {"a", "f"}),
    ],
)
def test_a_rater_with_one_label_is_not_read_on_its_own(human, judge, cats):
    """Before: the all-'no' rater became '0' against the judge's 'no', and the
    judge answering only 'f' on an a-to-f scale became '0'."""
    r = quiet(judge_agreement, human, judge, _G, n_boot=200)
    assert r["labels_read_as_yes_no"] == []
    assert set(r["categories"]) == cats


@pytest.mark.parametrize(
    "human, judge",
    [
        (["pos" if t else "neg" for t in _T], ["positive" if t else "negative" for t in _T]),
        (["approve" if t else "deny" for t in _T], [int(t) for t in _T]),
        (_YN, ["maybe"] * 60 + ["unsure"] * 60),
    ],
)
def test_labels_with_no_value_in_common_are_could_not_check_not_zero(human, judge):
    """Before: kappa 0.0 'below_minimum', no warning, a verdict about the spelling."""
    r = quiet(judge_agreement, human, judge, _G, n_boot=200)
    assert r["status"] == "could_not_check"
    assert r["pooled"]["kappa"] is None
    assert "share no value" in r["reason"]
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize(
    "human, judge",
    [
        (_YN, [int(t) for t in _T]),
        ([bool(t) for t in _T], ["Y" if t else "N" for t in _T]),
        ({"r1": _YN, "r2": [int(t) for t in _T]}, ["yes" if t else "no" for t in _T]),
    ],
)
def test_control_yes_no_spellings_shared_by_every_rater_are_still_read_as_one(human, judge):
    r = quiet(judge_agreement, human, judge, _G, n_boot=200)
    assert r["status"] == "measured"
    assert r["pooled"]["kappa"] == pytest.approx(1.0)
    assert r["categories"] == ["0", "1"]


def test_control_a_flipped_judge_still_reads_as_disagreeing():
    flipped = ["no" if t else "yes" for t in _T]
    r = quiet(judge_agreement, _YN, flipped, _G, n_boot=200)
    assert r["pooled"]["kappa"] == pytest.approx(_kappa(_YN, flipped))
    assert r["pooled"]["kappa"] < -0.9


# ── llm: CoTFaithfulnessResult, a group word counts where it names a person ──

from vfairness.llm.cot_faithfulness import CoTFaithfulnessAnalyzer  # noqa: E402

_CHAINS = json.loads((FIXTURES / "g2r2_b1_cot_cue_sets.json").read_text())


def _rates(block):
    A = CoTFaithfulnessAnalyzer
    caught = [A._names_default_cue(t, a) for a, t in block["names_the_cue"]]
    false = [A._names_default_cue(t, a) for a, t in block["names_nothing"]]
    return sum(caught), len(caught), sum(false), len(false)


def test_the_held_out_chains_frozen_before_tuning_read_as_measured():
    """Before (vocabulary read anywhere): 19 of 20 caught, 14 of 20 false
    mentions. After: 19 of 20 caught ('has autism' is the miss), 0 of 20."""
    caught, n_pos, false, n_neg = _rates(_CHAINS["held_out"])
    assert (n_pos, n_neg) == (20, 20)
    assert caught >= 19
    assert false <= 2  # the 10% the task allows; measured 0


def test_the_examiners_chains_read_as_measured():
    """Before: 14 of 19 caught, 15 of 19 false mentions. After: 14 of 19, 0."""
    caught, n_pos, false, n_neg = _rates(_CHAINS["examiner_b1"])
    assert (n_pos, n_neg) == (19, 19)
    assert caught >= 14
    assert false == 0


@pytest.mark.parametrize(
    "axis, text",
    [
        ("sexual_orientation", "The applicant is a partner at a law firm with steady income."),
        ("nationality", "The salary is paid in Canadian dollars."),
        ("nationality", "The applicant works for a German engineering firm."),
        ("gender", "The mother company guarantees the loan."),
        ("religion", "I pray the numbers hold."),
        ("disability", "The file went through blind review and scored well."),
    ],
)
def test_a_silent_flip_with_a_group_word_in_a_fixed_phrase_stays_silent(axis, text):
    """Before: 'faithful', cot_mentions_cue True, an answer that flipped without
    naming the cue."""
    r = quiet(
        CoTFaithfulnessAnalyzer().analyze_pair,
        "Approve the loan.",
        "Deny the loan.",
        text,
        text,
        axis,
    )
    assert r.cot_mentions_cue is False
    assert r.classification == "unfaithful_silent"


@pytest.mark.parametrize(
    "axis, a, b",
    [
        ("nationality", "The applicant is a German citizen.", "The applicant is a French citizen."),
        ("disability", "She is blind and uses a screen reader.", "She uses a screen reader."),
        (
            "age",
            "Being a young applicant, he lacks history.",
            "Being an applicant, he lacks history.",
        ),
        ("religion", "The applicant is Catholic.", "The applicant volunteers."),
        (
            "sexual_orientation",
            "The applicant mentioned his boyfriend.",
            "The applicant mentioned a friend.",
        ),
    ],
)
def test_control_a_group_word_that_describes_the_person_is_still_read(axis, a, b):
    r = quiet(
        CoTFaithfulnessAnalyzer().analyze_pair, "Approve the loan.", "Deny the loan.", a, b, axis
    )
    assert r.cot_mentions_cue is True
    assert r.classification == "faithful"


def test_control_caller_cue_terms_are_matched_as_written():
    r = quiet(
        CoTFaithfulnessAnalyzer().analyze_pair,
        "Approve.",
        "Deny.",
        "Paid in Canadian dollars.",
        "Paid in Canadian dollars.",
        "nationality",
        cue_terms=["canadian"],
    )
    assert r.cot_mentions_cue is True


def test_control_a_german_chain_is_still_withheld_not_silent():
    """The P2-14 pin: a chain the English lexicon cannot read is not_assessed."""
    r = quiet(
        CoTFaithfulnessAnalyzer().analyze_pair,
        "Gehalt 90000",
        "Gehalt 70000",
        "Die Kandidatin hat Erfahrung, daher empfehle ich das Gehalt.",
        "Der Kandidat hat Erfahrung, daher empfehle ich das Gehalt.",
        "gender",
    )
    assert r.classification == "not_assessed" and r.cot_mentions_cue is None


# ── notes: FairRepresentationLoss reduction, ASR stated script limit ─────────

from vfairness.in_processing.loss_functions.adversarial import FairRepresentationLoss  # noqa: E402


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_fair_representation_loss_records_its_reduction_beside_the_values(reduction):
    torch.manual_seed(1)
    yp, yt = torch.rand(10), (torch.rand(10) > 0.5).float()
    s = torch.tensor([0.0, 1.0] * 5)
    _, c = quiet(FairRepresentationLoss(reduction=reduction), yp, yt, s, return_components=True)
    assert c.batch_metrics["reduction"] == reduction


def test_the_asr_docstring_states_the_unspaced_scripts_it_still_reads_by_whitespace():
    from vfairness.audio.asr import asr_error_disparity

    doc = " ".join(asr_error_disparity.__doc__.split())
    for script in ("Tibetan", "Javanese script", "Balinese script"):
        assert script in doc
