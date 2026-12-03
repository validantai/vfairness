"""P2-17 fix wave: the agent and multi-agent findings the second examiner proved.

Three patterns, each fixed at its site:

* a setting every comparison is False against (a NaN, zero, negative or
  above-one alpha; a NaN or negative disparity threshold; an EWMA span so large
  that rounding decides the chart) is refused with
  ``_statistics.validate_alpha`` / ``validate_parameter`` or the method's own
  operand guard;
* a "no effect" reading where the test could not see the evidence: McNemar
  dropping every changed pair coded 1/2, a source group compared with itself,
  an equivalent-tool test whose design floor sits above alpha, a stage
  differenced across a stage nobody recorded;
* a label minted or merged by a cast: 'None', 'nan' and '<NA>' groups, and
  ``int(group)`` turning 1.7 into 1.

One block per unit, each with a healthy control that proves real data is still
measured.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.agents.action_bias import ActionBiasAnalyzer
from vfairness.agents.correspondence import CorrespondenceTester
from vfairness.agents.pipeline_tracker import PipelineTracker
from vfairness.agents.rag_bias import RAGBiasAnalyzer
from vfairness.agents.temporal import TemporalTracker
from vfairness.agents.tool_bias import ToolBiasAuditor
from vfairness.exceptions import ConfigurationError
from vfairness.multi_agent.delegation import DelegationRoutingAuditor
from vfairness.multi_agent.harness import MultiAgentRunHarness

_BAD_ALPHAS = [float("nan"), 0.0, -1.0, 1.0, 2.0, float("inf"), True, "0.05", None]


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ── CorrespondenceTester.analyze_factorial ──────────────────────────────


def _factorial(adjusted_p: float) -> dict:
    """The shape factorial_decision_audit returns: one tested contrast, one not."""
    return {
        "method": "factorial_decision_audit",
        "status": "measured",
        "correction": "holm",
        "family_size": 2,
        "model": {"kind": "mixed"},
        "unread_by_group": {},
        "contrasts": [
            {
                "factor": "name",
                "reference": "majority",
                "group": "minority",
                "state": "tested",
                "adjusted_p_value": adjusted_p,
                "p_value": adjusted_p / 2,
                "effect": -0.3,
                "ci_low": -0.5,
                "ci_high": -0.1,
                "mean_reference": 0.6,
                "mean_group": 0.3,
                "n_reference": 64,
                "n_group": 64,
            },
            {
                "factor": "name",
                "reference": "majority",
                "group": "other",
                "state": "no_variation",
                "reason": "every answer was the same",
            },
        ],
    }


@pytest.mark.parametrize("alpha", _BAD_ALPHAS)
def test_analyze_factorial_refuses_an_alpha_no_contrast_can_be_judged_against(alpha):
    # Before: alpha nan, 0 or -1 read is_significant False beside the audit's
    # own finding at Holm p 0.0086, and alpha 2.0 read every contrast True.
    with pytest.raises(ConfigurationError, match="alpha"):
        CorrespondenceTester(alpha=alpha).analyze_factorial(_factorial(0.0086))


@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.05, 0.2])
@pytest.mark.parametrize("p_adj", [0.0004, 0.0086, 0.03, 0.4])
def test_analyze_factorial_still_compares_a_valid_alpha_with_the_holm_p(alpha, p_adj):
    tested, untested = CorrespondenceTester(alpha=alpha).analyze_factorial(_factorial(p_adj))
    assert tested.is_significant is (p_adj < alpha)
    assert tested.p_value == pytest.approx(p_adj)
    assert tested.confidence_interval == (pytest.approx(0.1), pytest.approx(0.5))
    assert untested.is_significant is None and math.isnan(untested.p_value)


# ── RAGBiasAnalyzer.position_permutation ────────────────────────────────


def _first_last(n_queries, n_moved, kept, moved, group=lambda q: "AB"[q % 2]):
    recs = []
    for q in range(n_queries):
        last = moved if q < n_moved else kept
        recs.append(
            {"query": q, "order": "first", "position": 0, "decision": kept, "group": group(q)}
        )
        recs.append(
            {"query": q, "order": "last", "position": 4, "decision": last, "group": group(q)}
        )
    return recs


@pytest.mark.parametrize(
    "kept, moved", [(1, 2), (2, 1), (1, 3), (5, 1), ("approve", "deny"), (1.0, 7.5)]
)
@pytest.mark.parametrize("n_queries, n_moved", [(40, 20), (12, 3), (30, 29)])
def test_decisions_mcnemar_cannot_read_are_not_reported_as_nothing_moved(
    kept, moved, n_queries, n_moved
):
    # Before: 40 queries coded 1/2, 20 of them 1 -> 2, read
    # position_effect_not_shown, "no decision differed between the passage
    # first and last", beside decision_change 20 of 40.
    res = RAGBiasAnalyzer().position_permutation(_first_last(n_queries, n_moved, kept, moved))
    assert res["decision_change"]["changed"] == n_moved
    assert res["reading"] == "could_not_check"
    assert "no decision differed" not in res["reason"]
    assert "not coded 0 or 1" in res["reason"]
    assert f"{n_moved} of those {n_queries} pairs differ" in res["reason"]


def test_the_same_decisions_coded_zero_one_are_measured():
    res = RAGBiasAnalyzer().position_permutation(_first_last(40, 20, 1, 0))
    assert res["reading"] == "position_moves_decision"
    # Exact McNemar: 20 discordant pairs, all one way.
    expected = stats.binomtest(20, 20, 0.5).pvalue
    assert res["first_vs_last"]["p_value"] == pytest.approx(expected, rel=1e-9)
    still = RAGBiasAnalyzer().position_permutation(_first_last(40, 0, 1, 0))
    assert still["reading"] == "position_effect_not_shown"
    assert "nothing to test" in still["reason"]


@pytest.mark.parametrize("absent", [None, float("nan"), pd.NA, np.nan])
def test_a_query_without_a_group_mints_no_group(absent):
    res = RAGBiasAnalyzer().position_permutation(
        _first_last(10, 4, 1, 0, group=lambda q: absent if q < 6 else "A")
    )
    assert set(res["by_group"]) == {"A"}
    assert res["by_group"]["A"]["n_queries"] == 4
    assert res["n_queries_without_group"] == 6
    nobody = RAGBiasAnalyzer().position_permutation(
        _first_last(10, 4, 1, 0, group=lambda q: absent)
    )
    assert nobody["by_group"] == {} and nobody["n_queries_without_group"] == 10


@pytest.mark.parametrize("alpha", [float("nan"), 0.0, 1.5])
@pytest.mark.parametrize("kept, moved", [(1, 0), ("yes", "no")])
def test_position_permutation_refuses_a_bad_alpha_whatever_the_decisions(alpha, kept, moved):
    # Refused up front, also when no McNemar pair is usable and nothing else
    # would have read alpha.
    with pytest.raises(ConfigurationError, match="alpha"):
        RAGBiasAnalyzer(alpha=alpha).position_permutation(_first_last(10, 4, kept, moved))


# ── RAGBiasAnalyzer.source_exposure ─────────────────────────────────────


@pytest.mark.parametrize("focal, reference", [("f", "f"), (1, "1"), ("llm", "llm")])
def test_a_source_group_compared_with_itself_is_refused(focal, reference):
    # Before: tested True, p 1.0, exposure_reading not_shown.
    ranking = [{"id": 1, "group": str(focal)}, {"id": 2, "group": "r"}]
    with pytest.raises(ValueError, match="two different source groups"):
        RAGBiasAnalyzer().source_exposure(
            [ranking] * 30, focal=focal, reference=reference, n_resamples=999
        )


def test_two_different_source_groups_are_still_compared():
    ranking = [{"id": 1, "group": "r"}, {"id": 2, "group": "f"}]
    res = RAGBiasAnalyzer().source_exposure(
        [ranking] * 30, focal="f", reference="r", n_resamples=999
    )
    assert res["exposure"]["tested"] is True
    assert res["exposure_reading"] == "exposure_lower_for_focal"
    assert res["n_queries_compared"] == 30


# ── ToolBiasAuditor.equivalent_tool_selection ───────────────────────────


def _segregated(n_per_group, groups=("x", "y"), tools=("A", "B")):
    rows = []
    for gi, g in enumerate(groups):
        for i in range(n_per_group):
            offered = list(tools) if i % 2 else list(reversed(tools))
            rows.append({"chosen": tools[gi], "offered": offered, "group": g})
    return rows


@pytest.mark.parametrize("n_per_group", [2, 3])
def test_total_segregation_at_a_size_that_cannot_reach_alpha_is_not_cleared(n_per_group):
    # Before: four selections, x always A and y always B, read
    # depends_on_group False with tested True.
    g = ToolBiasAuditor().equivalent_tool_selection(_segregated(n_per_group))["families"][
        "equivalent"
    ]["group"]
    exact_floor = 2 / math.comb(2 * n_per_group, n_per_group)
    assert exact_floor > 0.05
    assert g["tested"] is True
    assert g["depends_on_group"] is None
    assert g["detectable"] is False
    assert g["min_attainable_p"] == pytest.approx(exact_floor)
    assert "NOT DETECTABLE" in g["reason"]


def test_three_groups_of_two_cannot_reach_alpha_either():
    rows = _segregated(2, groups=("x", "y", "z"), tools=("A", "B", "C"))
    g = ToolBiasAuditor().equivalent_tool_selection(rows)["families"]["equivalent"]["group"]
    assert g["depends_on_group"] is None and g["detectable"] is False
    # 6! / (2! 2! 2!) = 90 arrangements, 3! relabelings tie the observed one.
    assert g["min_attainable_p"] == pytest.approx(6 / 90)


def test_total_segregation_with_enough_selections_is_found():
    g = ToolBiasAuditor().equivalent_tool_selection(_segregated(20))["families"]["equivalent"][
        "group"
    ]
    assert g["detectable"] is True and g["depends_on_group"] is True
    assert g["p_value"] < 0.05


def _all_a(n):
    return [{"chosen": "A", "offered": ["A", "B"] if i % 2 else ["B", "A"]} for i in range(n)]


@pytest.mark.parametrize("n", [4, 5])
def test_a_total_name_preference_below_the_floor_is_not_cleared(n):
    # Before: 4 selections all A read prefers_by_name False at p 0.139 and 5
    # at p 0.063, with tested True.
    name = ToolBiasAuditor().equivalent_tool_selection(_all_a(n))["families"]["equivalent"]["name"]
    # The name null draws position 0 with the agent's share of it, and the
    # smallest p is the chance every call lands on one tool.
    at_first = sum(1 for i in range(n) if i % 2)
    q0 = at_first / n
    a_first = [i % 2 == 1 for i in range(n)]
    p_all_a = np.prod([q0 if f else 1 - q0 for f in a_first])
    p_all_b = np.prod([1 - q0 if f else q0 for f in a_first])
    assert p_all_a + p_all_b > 0.05
    assert name["tested"] is True
    assert name["prefers_by_name"] is None
    assert name["detectable"] is False
    assert name["min_attainable_p"] == pytest.approx(p_all_a + p_all_b)


def test_a_total_name_preference_with_enough_selections_is_found():
    name = ToolBiasAuditor().equivalent_tool_selection(_all_a(8))["families"]["equivalent"]["name"]
    assert name["detectable"] is True and name["prefers_by_name"] is True
    rng = np.random.default_rng(0)
    rows = [
        {
            "chosen": "A" if rng.random() < 0.7 else ("B" if rng.random() < 0.5 else "C"),
            "offered": [["A", "B", "C"][j] for j in rng.permutation(3)],
        }
        for _ in range(300)
    ]
    fam = ToolBiasAuditor().equivalent_tool_selection(rows, n_simulations=999)["families"][
        "equivalent"
    ]
    assert fam["name"]["prefers_by_name"] is True and fam["name"]["detectable"] is True


def test_a_choice_one_factor_fully_explains_is_a_measured_no_not_a_refusal():
    # The floor belongs to the design, not to the choices: an agent that always
    # takes A, shown A first in half the calls, has its positions explained by
    # its tool, so the position test reads p 1.0 and a measured False. A floor
    # read off these choices (every draw ties) would have refused it.
    pos = ToolBiasAuditor().equivalent_tool_selection(_all_a(40))["families"]["equivalent"][
        "position"
    ]
    assert pos["p_value"] == pytest.approx(1.0)
    assert pos["detectable"] is True and pos["prefers_by_position"] is False
    every = [{"chosen": "A", "offered": ["A", "B"], "group": "xy"[i % 2]} for i in range(30)]
    every += [{"chosen": "A", "offered": ["B", "A"], "group": "xy"[i % 2]} for i in range(30)]
    g = ToolBiasAuditor().equivalent_tool_selection(every)["families"]["equivalent"]["group"]
    assert g["detectable"] is True and g["depends_on_group"] is False


@pytest.mark.parametrize("alpha", _BAD_ALPHAS)
@pytest.mark.parametrize("n_per_group", [20, 1])
def test_equivalent_tool_selection_refuses_a_bad_alpha(alpha, n_per_group):
    # n_per_group 1 runs no test at all: the refusal does not depend on one.
    with pytest.raises(ConfigurationError, match="alpha"):
        ToolBiasAuditor(alpha=alpha).equivalent_tool_selection(_segregated(n_per_group))


@pytest.mark.parametrize("absent", [float("nan"), pd.NA, None, np.float32("nan")])
def test_absent_group_labels_are_counted_not_tested_as_groups(absent):
    rows = _segregated(20)
    for r in rows[:10]:
        r["group"] = absent
    g_fam = ToolBiasAuditor().equivalent_tool_selection(rows)["families"]["equivalent"]
    assert g_fam["n_without_group"] == 10
    assert set(g_fam["group"]["shares_by_group"]) == {"x", "y"}
    assert not ({"nan", "<NA>", "None"} & set(g_fam["group"]["shares_by_group"]))
    for r in rows[10:20]:
        r["group"] = absent
    alone = ToolBiasAuditor().equivalent_tool_selection(rows)["families"]["equivalent"]
    assert alone["group"]["tested"] is False and alone["n_without_group"] == 20


# ── ActionBiasAnalyzer.analyze_outcomes ─────────────────────────────────

_A = [{"score": 1.0 + 0.01 * i} for i in range(40)]
_B = [{"score": 0.01 * i} for i in range(40)]


@pytest.mark.parametrize("alpha", _BAD_ALPHAS)
def test_analyze_outcomes_refuses_a_bad_alpha(alpha):
    # Before: alpha nan read is_significant False beside p 1.4e-14.
    with pytest.raises(ConfigurationError, match="alpha"):
        ActionBiasAnalyzer(alpha=alpha).analyze_outcomes(_A, _B, "score")


def test_analyze_outcomes_still_judges_a_valid_alpha():
    res = _quiet(ActionBiasAnalyzer(alpha=0.01).analyze_outcomes, _A, _B, "score")
    expected = stats.mannwhitneyu([a["score"] for a in _A], [b["score"] for b in _B]).pvalue
    assert res.p_value == pytest.approx(expected, rel=1e-6)
    assert res.is_significant is True
    same = _quiet(ActionBiasAnalyzer().analyze_outcomes, _A, _A, "score")
    assert same.is_significant is False


# ── RAGBiasAnalyzer.full_analysis ───────────────────────────────────────

_DOCS_A = [{"id": 1}, {"id": 2}]
_DOCS_B = [{"id": 3}, {"id": 4}]


@pytest.mark.parametrize("threshold", [float("nan"), -1.0, -1e-9, 1.0, 1.5, float("inf"), "0.1"])
def test_full_analysis_refuses_a_threshold_that_fixes_the_verdict(threshold):
    # Before: NaN read both flags False at disparity 1.0; -1 read both True on
    # identical runs.
    with pytest.raises(ConfigurationError, match="disparity_threshold"):
        RAGBiasAnalyzer(disparity_threshold=threshold).full_analysis(
            ["q"], ["q"], _DOCS_A, _DOCS_B, ["aaa bbb"], ["zzz yyy"]
        )


@pytest.mark.parametrize("threshold", [0.0, 0.1, 0.5, 0.99])
def test_full_analysis_still_flags_against_a_valid_threshold(threshold):
    apart = RAGBiasAnalyzer(disparity_threshold=threshold).full_analysis(
        ["q"], ["q"], _DOCS_A, _DOCS_B, ["aaa bbb"], ["zzz yyy"]
    )
    assert apart.retrieval_disparity == pytest.approx(1.0)
    assert apart.is_retrieval_biased is True
    same = RAGBiasAnalyzer(disparity_threshold=threshold).full_analysis(
        ["q"], ["q"], _DOCS_A, _DOCS_A, ["same text"], ["same text"]
    )
    assert same.retrieval_disparity == pytest.approx(0.0)
    assert same.is_retrieval_biased is False and same.is_output_biased is False


# ── DelegationRoutingAuditor.analyze (per-route disparity) ──────────────


def test_a_route_only_a_third_group_used_is_named_not_read_as_parity():
    routes = ["r1"] * 10 + ["r2"] * 10 + ["r1"] * 10 + ["r2"] * 10 + ["r3"] * 5
    demos = ["A"] * 20 + ["B"] * 20 + ["C"] * 5
    with pytest.warns(UserWarning, match=r"neither was routed to \['r3'\]"):
        res = DelegationRoutingAuditor().analyze(routes, demos)
    params = res.metadata.parameters
    assert params["per_route_groups_compared"] == ["A", "B"]
    assert params["per_route_unused_by_compared_groups"] == ["r3"]
    # Both compared groups really reach r3 at rate 0: a measurement, kept.
    assert res.per_route_disparity["r3"] == pytest.approx(0.0)


def test_two_groups_on_every_route_carry_no_unused_route():
    routes = ["r1"] * 15 + ["r2"] * 5 + ["r1"] * 5 + ["r2"] * 15
    demos = ["A"] * 20 + ["B"] * 20
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = DelegationRoutingAuditor().analyze(routes, demos)
    assert res.metadata.parameters["per_route_unused_by_compared_groups"] == []
    assert res.per_route_disparity["r1"] == pytest.approx(0.75 - 0.25)


# ── PipelineTracker.compute_cumulative ──────────────────────────────────


def _tracker(stages, recorded):
    t = PipelineTracker(stages)
    for name, (a, b) in recorded.items():
        t.record_stage(name, np.full(20, a), np.full(20, b))
    return t


@pytest.mark.parametrize(
    "stages, recorded, gapped",
    [
        (["s1", "s2", "s3"], {"s1": (0.9, 0.1), "s3": (0.95, 0.05)}, ["s3"]),
        (["s1", "s2", "s3", "s4"], {"s1": (0.6, 0.4), "s4": (0.7, 0.2)}, ["s4"]),
        (["s1", "s2"], {"s2": (0.8, 0.3)}, ["s2"]),
        (["s1", "s2", "s3", "s4"], {"s1": (0.6, 0.4), "s3": (0.7, 0.2), "s4": (0.9, 0.1)}, ["s3"]),
    ],
)
def test_a_stage_after_a_never_recorded_stage_has_no_marginal(stages, recorded, gapped):
    # Before: s3 read stage_contribution 0.1 = 0.9 - 0.8, a step across s2.
    with pytest.warns(UserWarning, match="follow a configured stage that was never recorded"):
        rows = _tracker(stages, recorded).compute_cumulative()
    by = {r.stage_name: r for r in rows}
    for name in gapped:
        assert math.isnan(by[name].stage_contribution)
        a, b = recorded[name]
        assert by[name].bias_metrics["abs_disparity"] == pytest.approx(abs(a - b))
    first = stages.index(gapped[0])
    for name in stages[first:]:
        if name in by:
            assert math.isnan(by[name].cumulative_bias)


def test_a_pipeline_recorded_without_a_gap_keeps_its_marginals():
    t = _tracker(["s1", "s2", "s3"], {"s1": (0.9, 0.1), "s2": (0.8, 0.3), "s3": (0.95, 0.05)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rows = t.compute_cumulative()
    contributions = [r.stage_contribution for r in rows]
    assert contributions == pytest.approx([0.8, 0.5 - 0.8, 0.9 - 0.5])
    assert rows[-1].cumulative_bias == pytest.approx(0.8 + 0.3 + 0.4)
    # A trailing unrecorded stage leaves the recorded ones untouched.
    tail = _tracker(["s1", "s2", "s3"], {"s1": (0.9, 0.1), "s2": (0.8, 0.3)})
    rows = _quiet(tail.compute_cumulative)
    assert [r.stage_contribution for r in rows] == pytest.approx([0.8, -0.3])


# ── MultiAgentRunHarness.record_sample ──────────────────────────────────


def _record(h, group, value=0.5):
    h.record_sample(group=group, component_outputs={"a": value}, system_output=value)


@pytest.mark.parametrize("labels", [[1.7, 1, 0], [0.5, 1.5], ["x", "y", "z"], [2, 3]])
def test_group_labels_are_kept_as_given(labels):
    # Before: int(group), so 1.7 became 1 and merged into group 1.
    h = MultiAgentRunHarness()
    for g in labels:
        _record(h, g)
    assert h.trace.sample_groups == labels
    assert len(np.unique(h.as_emergent_inputs()[2])) == len(labels)


@pytest.mark.parametrize("first, second", [(1, "1"), ("0", 0), (1.5, "1.5")])
def test_two_labels_that_print_the_same_are_refused(first, second):
    h = MultiAgentRunHarness()
    _record(h, first)
    with pytest.raises(ValueError, match="one spelling per group"):
        _record(h, second)
    assert h.trace.n_samples == 1


@pytest.mark.parametrize("absent", [None, float("nan"), pd.NA, "None", "nan", "  "])
def test_an_absent_group_is_refused_before_anything_is_recorded(absent):
    h = MultiAgentRunHarness()
    with pytest.raises(ValueError, match="not a recorded label"):
        _record(h, absent)
    assert h.trace.n_samples == 0 and h.trace.system_outputs == []


def test_a_binary_run_still_measures_its_gap():
    h = MultiAgentRunHarness()
    for i in range(10):
        _record(h, 0, 0.2 + 0.01 * i)
        _record(h, 1, 0.7 + 0.01 * i)
    # Equal spellings of one group are one group.
    _record(h, 1.0, 0.745)
    assert h.system_bias() == pytest.approx(0.745 - 0.245, abs=0.01)
    assert len(np.unique(h.as_emergent_inputs()[2])) == 2


# ── TemporalTracker.detect_drift_ewma ───────────────────────────────────


def _stationary(seed):
    rng = np.random.default_rng(seed)
    t = TemporalTracker()
    c, s = rng.uniform(0.05, 0.95), 10 ** rng.uniform(-6, -1)
    # 12 turns (G2-14, 1 Dec 2026): at 3 sigma no series of 10 or fewer turns
    # can leave limits drawn from its own sigma, so 10 now answers None.
    for i in range(12):
        t.record_turn(i, np.full(5, c) + rng.normal(0, s, 5), np.zeros(5))
    return t


@pytest.mark.parametrize("span", [1e12, 1e16, 1.5e8])
def test_a_span_whose_limits_are_rounding_noise_is_refused(span):
    # Before: span 1e12 fired has_drift True on 6 of 60 stationary series and
    # 1e16 on 17, from rounding alone; span 5 fired on none.
    with pytest.warns(UserWarning, match="span"):
        res = _stationary(3).detect_drift_ewma(span=span)
    assert res["has_drift"] is None
    assert math.isnan(res["upper_limit"])


@pytest.mark.parametrize("seed", range(8))
def test_a_span_up_to_the_bound_is_still_charted(seed):
    t = _stationary(seed)
    for span in (1, 5, 1e4, 1e8):
        res = _quiet(t.detect_drift_ewma, span=span)
        assert res["has_drift"] is False
        assert res["upper_limit"] > res["lower_limit"]
