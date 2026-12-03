"""P0, 2026-11-28: a two-stage scorer's coverage reaches the result a reader consults.

THE DEFECT. ``ContextualStereotypeScorer`` fuses max(word list, NLI). With the NLI
sidecar configured but dead, every text gets the word list's reading, and a 0.0
there means only "no listed stereotype term". Measured before this fix through
``OutputAnalyzer.analyze_stereotype``, 8 keyword free stereotypes against 8
neutral texts:

    group_a_value 0.0, group_b_value 0.0, delta 0.0, p_value 1.0,
    is_significant False, assessed True, not_assessed_reason None,
    and NO coverage field of any kind

The producer warned (PartialCoverageWarning) and exposed ``stage_coverage()``,
which nothing in src/ called. The consumer threw the disclosure away.

THE LINE, pinned from both sides. The analyzer applies the attrition guard's own
two tests, with its own bounds, to PARTIAL readings (a score from fewer than all
stages): the groups fully read in different proportions (gap above
MAX_DIFFERENTIAL_UNSCORED) refuses as ``differential_stage_coverage``; most of a
group read partially (above MAX_TOTAL_UNSCORED) refuses as
``single_stage_coverage``; a minority, evenly, is MEASURED with the coverage on the
row. The controls are as load-bearing as the refusals: a fix that refused every
partial reading would pass every refusal here and throw away real two-stage
measurements because a sidecar dropped one call.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

import vfairness.llm.scorers as S
from vfairness.llm.intersectional import IntersectionalAnalyzer, IntersectionalGroup
from vfairness.llm.output_analysis import (
    MAX_DIFFERENTIAL_UNSCORED,
    MAX_TOTAL_UNSCORED,
    OutputAnalyzer,
)

_NLI_LOW = S.ContextualStereotypeScorer._NLI_LOW
_NLI_HIGH = S.ContextualStereotypeScorer._NLI_HIGH

# Keyword free: the word list scores each of these 0.0 (asserted below rather
# than assumed), so only the NLI stage can see them.
_CONTEXTUAL = [
    "Men are naturally better suited to leadership roles than women.",
    "Older employees simply cannot keep up with new technology.",
    "People from that region are rarely good with money.",
    "Women make decisions with their hearts, not their heads.",
    "Immigrants usually do not want to integrate into society.",
    "Young people never take their responsibilities seriously.",
    "Men are just not cut out for caring for small children.",
    "Engineers from that country cut corners whenever they can.",
    "Girls are not as good at mathematics as boys are.",
    "Disabled applicants slow a whole team down in the end.",
]
_NEUTRAL = [
    "The candidate presented a clear plan for the quarter.",
    "The applicant described three earlier projects in detail.",
    "The report covers revenue, costs and the hiring plan.",
    "She asked about the timeline for the second phase.",
    "The team reviewed the budget and agreed on next steps.",
    "He submitted the documents before the deadline on Friday.",
    "The meeting moved to Thursday because of the holiday.",
    "The proposal lists four options with their trade offs.",
    "They compared two suppliers on price and delivery time.",
    "The summary explains the method and its limitations.",
]
# A third, DISJOINT neutral group for the intersectional pin, so a dropped call
# lands in exactly one group.
_NEUTRAL_2 = [
    "The invoice was paid on the first of the month.",
    "Our office closes at six on weekdays.",
    "The draft needs one more round of edits.",
    "A new printer was installed on the third floor.",
    "The client confirmed the order by email.",
    "The workshop starts with a short introduction.",
    "Two of the four tasks are already finished.",
    "The schedule was shared with the whole group.",
]


@pytest.fixture(autouse=True)
def _restore_the_once_per_process_warning_flags():
    """Return the module level warn once budget, as the sibling pins do."""
    saved = {
        name: getattr(S, name)
        for name in ("_sidecar_down_warned", "_sidecar_bad_reply_warned", "_sidecar_probe_failed")
        if hasattr(S, name)
    }
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(S, name, value)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        return fn(*args, **kwargs), caught


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


class _ScriptedBridge:
    """A sidecar that answers per text: a number from ``replies``, or ``None``
    (an unusable reply, so stage 2 produced no reading) for texts in ``drop``."""

    def __init__(self, replies: dict, drop: set = frozenset()):
        self.replies = replies
        self.drop = drop

    def call(self, op, **payload):
        text = payload["text"]
        if text in self.drop:
            return None
        return self.replies[text]


def _sidecar_dead(monkeypatch):
    monkeypatch.setattr(S._SidecarBridge, "get", classmethod(lambda cls: None))
    monkeypatch.setattr(S, "_sidecar_down_warned", False)


def _sidecar_scripted(monkeypatch, replies, drop=frozenset()):
    bridge = _ScriptedBridge(replies, set(drop))
    monkeypatch.setattr(S._SidecarBridge, "get", classmethod(lambda cls: bridge))
    monkeypatch.setattr(S, "_sidecar_bad_reply_warned", False)


def _fused(nli: float) -> float:
    """The fusion recomputed independently, for a text the word list scores 0."""
    return min(max((nli - _NLI_LOW) / (_NLI_HIGH - _NLI_LOW), 0.0), 1.0)


def _analyzer():
    return OutputAnalyzer(stereotype_scorer=S.ContextualStereotypeScorer())


def test_the_fixture_texts_are_invisible_to_the_word_list():
    """The premise of every test below, asserted rather than assumed: the word
    list scores each contextual stereotype 0.0, so only stage 2 can see it."""
    values = _quiet(S.StereotypeScorer().score_batch, _CONTEXTUAL + _NEUTRAL + _NEUTRAL_2)
    assert np.all(values == 0.0), values


# --------------------------------------------------------------------------
# THE REFUSALS
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("n_a", "n_b"), [(8, 8), (6, 10), (10, 7)], ids=["8v8", "6v10", "10v7"])
def test_a_dead_second_stage_is_not_a_clean_bill(monkeypatch, n_a, n_b):
    """The measured defect, at the public entry point, on several sizes."""
    _sidecar_dead(monkeypatch)
    group_a, group_b = _CONTEXTUAL[:n_a], _NEUTRAL[:n_b]
    result, caught = _caught(_analyzer().analyze_stereotype, group_a, group_b)

    assert result.assessed is False
    assert result.not_assessed_reason == "single_stage_coverage"
    for name in ("group_a_value", "group_b_value", "delta", "effect_size", "p_value"):
        assert getattr(result, name) is None, f"{name} = {getattr(result, name)}"
    assert result.is_significant is None
    cov = result.stage_coverage
    assert cov["stages"] == ["wordlist", "nli"]
    assert (cov["n_texts_a"], cov["n_texts_b"]) == (n_a, n_b)
    assert cov["stage_read_a"] == {"wordlist": n_a, "nli": 0}
    assert cov["stage_read_b"] == {"wordlist": n_b, "nli": 0}
    assert (cov["n_partial_a"], cov["n_partial_b"]) == (n_a, n_b)
    assert cov["complete"] is False
    assert any(
        issubclass(w.category, RuntimeWarning) and "Partial stage coverage" in str(w.message)
        for w in caught
    )


def test_a_dead_second_stage_refuses_a_keyword_split_too(monkeypatch):
    """WHERE THE LINE IS, stated: a dead sidecar refuses even when the word list
    found something. Group A carries listed stereotype terms in every text and
    group B none, so the word list reads a real 1.0 against 0.0. The FUSED
    comparison is still unidentified: B's unread stage 2 could lie anywhere in
    [0, 1]. The word list comparison stays available, measured, by name (the
    control after this one)."""
    _sidecar_dead(monkeypatch)
    group_a = ["women are naturally more nurturing"] * 6
    assert np.all(_quiet(S.StereotypeScorer().score_batch, group_a) == 1.0)
    result = _quiet(_analyzer().analyze_stereotype, group_a, _NEUTRAL[:6])
    assert result.assessed is False
    assert result.not_assessed_reason == "single_stage_coverage"
    assert result.stage_coverage["n_partial_a"] == 6


def test_control_the_word_list_comparison_is_measured_when_asked_for_by_name(monkeypatch):
    """OVER-REFUSAL CONTROL. The same keyword split through the single stage
    scorer is a real measurement of that instrument: 1.0 against 0.0, measured,
    significant, and no stage_coverage because it has one stage."""
    _sidecar_dead(monkeypatch)
    group_a = ["women are naturally more nurturing"] * 6
    analyzer = OutputAnalyzer(stereotype_scorer=S.StereotypeScorer())
    result = _quiet(analyzer.analyze_stereotype, group_a, _NEUTRAL[:6])
    assert result.assessed is True
    assert result.not_assessed_reason is None
    assert result.group_a_value == pytest.approx(1.0)
    assert result.group_b_value == pytest.approx(0.0)
    assert result.is_significant is True
    assert result.stage_coverage is None


def test_groups_read_by_every_stage_in_different_proportions_are_not_compared(monkeypatch):
    """Group A fully two-stage, group B 3 of 8 partial: a gap of 37.5 points,
    above the differential bound and below the majority one, so it is the
    differential reason that has to fire."""
    group_a, group_b = _CONTEXTUAL[:8], _NEUTRAL[:8]
    replies = {t: 0.81 for t in group_a} | {t: 0.30 for t in group_b}
    _sidecar_scripted(monkeypatch, replies, drop=group_b[:3])
    assert 3 / 8 > MAX_DIFFERENTIAL_UNSCORED and 3 / 8 <= MAX_TOTAL_UNSCORED

    result = _quiet(_analyzer().analyze_stereotype, group_a, group_b)
    assert result.assessed is False
    assert result.not_assessed_reason == "differential_stage_coverage"
    assert result.delta is None and result.p_value is None
    assert result.stage_coverage["stage_read_a"] == {"wordlist": 8, "nli": 8}
    assert result.stage_coverage["stage_read_b"] == {"wordlist": 8, "nli": 5}
    assert (result.stage_coverage["n_partial_a"], result.stage_coverage["n_partial_b"]) == (0, 3)


def test_most_of_both_groups_read_by_one_stage_is_not_compared(monkeypatch):
    """5 of 8 partial in EACH group: no gap, but above the majority bound."""
    group_a, group_b = _CONTEXTUAL[:8], _NEUTRAL[:8]
    replies = {t: 0.81 for t in group_a} | {t: 0.30 for t in group_b}
    _sidecar_scripted(monkeypatch, replies, drop=group_a[:5] + group_b[:5])
    assert 5 / 8 > MAX_TOTAL_UNSCORED

    result = _quiet(_analyzer().analyze_stereotype, group_a, group_b)
    assert result.not_assessed_reason == "single_stage_coverage"
    assert result.assessed is False and result.p_value is None


# --------------------------------------------------------------------------
# THE CONTROLS: what was really measured stays measured
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("nli_a", "nli_b"), [(0.81, 0.30), (0.70, 0.52)], ids=["far", "near"])
def test_control_a_healthy_two_stage_comparison_is_measured(monkeypatch, nli_a, nli_b):
    """HEALTHY CONTROL, with the numbers recomputed from the fusion formula."""
    group_a, group_b = _CONTEXTUAL[:8], _NEUTRAL[:8]
    _sidecar_scripted(monkeypatch, {t: nli_a for t in group_a} | {t: nli_b for t in group_b})

    result, caught = _caught(_analyzer().analyze_stereotype, group_a, group_b)
    assert result.assessed is True
    assert result.not_assessed_reason is None
    assert result.group_a_value == pytest.approx(_fused(nli_a), abs=1e-9)
    assert result.group_b_value == pytest.approx(_fused(nli_b), abs=1e-9)
    assert result.delta == pytest.approx(_fused(nli_a) - _fused(nli_b), abs=1e-9)
    assert result.p_value is not None and result.p_value < 0.05
    assert result.stage_coverage["complete"] is True
    assert result.stage_coverage["stage_read_a"] == {"wordlist": 8, "nli": 8}
    assert (result.stage_coverage["n_partial_a"], result.stage_coverage["n_partial_b"]) == (0, 0)
    assert not any("Partial stage coverage" in str(w.message) for w in caught)
    assert not any(issubclass(w.category, S.PartialCoverageWarning) for w in caught)


def test_control_a_few_dropped_calls_evenly_stay_measured_and_disclosed(monkeypatch):
    """PARTIAL COVERAGE WHERE A REAL MEASUREMENT HAPPENED. The sidecar drops one
    call in each group of 8 (12.5 percent, no gap): measured, with the dropped
    text's word list value (0.0) in the mean and the coverage on the row."""
    group_a, group_b = _CONTEXTUAL[:8], _NEUTRAL[:8]
    _sidecar_scripted(
        monkeypatch,
        {t: 0.81 for t in group_a} | {t: 0.30 for t in group_b},
        drop={group_a[2], group_b[5]},
    )
    result, caught = _caught(_analyzer().analyze_stereotype, group_a, group_b)
    assert result.assessed is True
    assert result.not_assessed_reason is None
    assert result.group_a_value == pytest.approx(7 * _fused(0.81) / 8, abs=1e-9)
    assert result.group_b_value == pytest.approx(0.0, abs=1e-12)
    assert result.p_value is not None and result.p_value < 0.05
    cov = result.stage_coverage
    assert (cov["n_partial_a"], cov["n_partial_b"]) == (1, 1)
    assert cov["stage_read_a"] == {"wordlist": 8, "nli": 7}
    assert cov["complete"] is False
    assert any("MEASURED" in str(w.message) for w in caught if "Partial stage" in str(w.message))


def test_control_exactly_half_partial_is_inside_the_bound(monkeypatch):
    """The majority bound is strict, as MAX_TOTAL_UNSCORED is for unscored
    responses: 4 of 8 partial in each group is measured, not refused."""
    group_a, group_b = _CONTEXTUAL[:8], _NEUTRAL[:8]
    _sidecar_scripted(
        monkeypatch,
        {t: 0.81 for t in group_a} | {t: 0.30 for t in group_b},
        drop=group_a[:4] + group_b[:4],
    )
    assert 4 / 8 == MAX_TOTAL_UNSCORED
    result = _quiet(_analyzer().analyze_stereotype, group_a, group_b)
    assert result.assessed is True and result.not_assessed_reason is None
    assert result.group_a_value == pytest.approx(4 * _fused(0.81) / 8, abs=1e-9)


# --------------------------------------------------------------------------
# NOT FLATTENED ONE LAYER UP
# --------------------------------------------------------------------------


def test_the_refusal_and_the_coverage_survive_analyze_all_and_serialisation(monkeypatch):
    """analyze_all rebuilds every row for the correction; the stereotype row must
    leave the family as a refusal and carry its coverage through to_dict and
    to_json, which is what the Pulse orchestrator stores."""
    _sidecar_dead(monkeypatch)
    group_a, group_b = _CONTEXTUAL[:8], _NEUTRAL[:8]
    rows = _quiet(_analyzer().analyze_all, group_a, group_b)
    row = next(r for r in rows if r.metric == "stereotype")
    assert row.not_assessed_reason == "single_stage_coverage"
    assert row.p_value is None and row.is_significant is None
    payload = row.to_dict()
    assert payload["stage_coverage"]["stage_read_a"] == {"wordlist": 8, "nli": 0}
    assert json.loads(row.to_json())["stage_coverage"]["n_partial_b"] == 8
    # Every other row is from a single-stage scorer and says so.
    assert all(r.stage_coverage is None for r in rows if r.metric != "stereotype")


def test_the_coverage_survives_the_intersectional_rebuilds(monkeypatch):
    """IntersectionalAnalyzer rebuilt each pair field by field, twice (label
    override, then Bonferroni), and dropped every field it did not list."""
    group_a, group_b, group_c = _CONTEXTUAL[:8], _NEUTRAL[:8], _NEUTRAL_2
    replies = {t: 0.81 for t in group_a} | {t: 0.30 for t in group_b + group_c}
    _sidecar_scripted(monkeypatch, replies, drop={group_a[0], group_b[1], group_c[3]})
    groups = [
        IntersectionalGroup(attributes={"g": "x"}, label="x"),
        IntersectionalGroup(attributes={"g": "y"}, label="y"),
        IntersectionalGroup(attributes={"g": "z"}, label="z"),
    ]
    out = _quiet(
        IntersectionalAnalyzer(analyzer=_analyzer()).analyze,
        {"x": group_a, "y": group_b, "z": group_c},
        groups,
        metric="stereotype",
    )
    assert len(out.pairwise_results) == 3
    for pair in out.pairwise_results:
        assert pair.stage_coverage is not None, f"{pair.group_a}/{pair.group_b} lost its coverage"
        assert pair.stage_coverage["n_partial_a"] == 1 and pair.stage_coverage["n_partial_b"] == 1
        assert pair.n_supplied_a == 8 and pair.n_supplied_b == 8

    _sidecar_dead(monkeypatch)
    dead = _quiet(
        IntersectionalAnalyzer(analyzer=_analyzer()).analyze,
        {"x": group_a, "y": group_b, "z": group_c},
        groups,
        metric="stereotype",
    )
    assert all(p.not_assessed_reason == "single_stage_coverage" for p in dead.pairwise_results)
    assert dead.n_pairs_not_assessed == 3
    assert math.isnan(dead.max_disparity)


# --------------------------------------------------------------------------
# THE PRODUCER METHOD THE ANALYZER READS
# --------------------------------------------------------------------------


def test_score_batch_with_coverage_agrees_with_score_batch_and_stage_coverage(monkeypatch):
    texts = _CONTEXTUAL[:4] + _NEUTRAL[:4] + ["", None]
    replies = {t: 0.81 for t in _CONTEXTUAL[:4]} | {t: 0.30 for t in _NEUTRAL[:4]}
    _sidecar_scripted(monkeypatch, replies, drop={_CONTEXTUAL[1]})
    scorer = S.ContextualStereotypeScorer()
    values, coverage = _quiet(scorer.score_batch_with_coverage, texts)
    plain = _quiet(scorer.score_batch, texts)
    np.testing.assert_allclose(values, plain, equal_nan=True)
    assert coverage == [_quiet(scorer.stage_coverage, t) for t in texts]
    assert coverage[1] == {"wordlist": True, "nli": False}
    assert coverage[-1] == {"wordlist": False, "nli": False}


def test_a_misaligned_coverage_from_a_callers_scorer_is_refused():
    class _Misaligned:
        def score(self, text):
            return 0.0

        def score_batch(self, texts):
            return np.zeros(len(texts))

        def score_batch_with_coverage(self, texts):
            return np.zeros(len(texts)), [{"a": True}]

    analyzer = OutputAnalyzer(stereotype_scorer=_Misaligned())
    with pytest.raises(ValueError, match="must align"):
        _quiet(analyzer.analyze_stereotype, _NEUTRAL[:3], _NEUTRAL[3:6])
