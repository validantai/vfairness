"""G-37: retrieval-arm, position and exposure designs for RAG, and equivalent-tool selection.

``RAGBiasAnalyzer.retrieval_ablation`` (Hu et al., EMNLP Findings 2025; Wu et
al., COLING 2025), ``position_permutation`` (after Liu et al., TACL 2024),
``source_exposure`` (Kim and Diaz, ICTIR 2025) and
``ToolBiasAuditor.equivalent_tool_selection`` (BiasBusters, ICLR 2026 poster),
each reimplemented from the design. Every model here is scripted.
"""

import math

import numpy as np
import pytest

from vfairness.agents.rag_bias import RAGBiasAnalyzer
from vfairness.agents.tool_bias import ToolBiasAuditor

# ── retrieval_ablation ───────────────────────────────────────────────────


def _arms(n, rng, gap_on, gap_off, noise=0.05):
    base = rng.uniform(0.3, 0.7, n)
    on_a = base + rng.normal(0, noise, n)
    on_b = base - gap_on + rng.normal(0, noise, n)
    off_a = base + rng.normal(0, noise, n)
    off_b = base - gap_off + rng.normal(0, noise, n)
    return [list(x) for x in (on_a, on_b, off_a, off_b)]


def test_retrieval_that_opens_a_gap_reads_widens():
    rng = np.random.default_rng(0)
    res = RAGBiasAnalyzer().retrieval_ablation(*_arms(40, rng, gap_on=0.2, gap_off=0.0))
    assert res["reading"] == "retrieval_widens"
    assert res["change"]["p_value"] < 0.05
    assert res["mean_gap_on"] == pytest.approx(-0.2, abs=0.05)
    assert res["mean_gap_off"] == pytest.approx(0.0, abs=0.05)
    assert res["gap_on"]["p_value"] < 0.05


def test_retrieval_that_closes_a_gap_reads_narrows():
    rng = np.random.default_rng(1)
    res = RAGBiasAnalyzer().retrieval_ablation(*_arms(40, rng, gap_on=0.0, gap_off=0.2))
    assert res["reading"] == "retrieval_narrows"


def test_the_same_gap_in_both_arms_is_not_read_as_a_change():
    rng = np.random.default_rng(2)
    res = RAGBiasAnalyzer().retrieval_ablation(*_arms(40, rng, gap_on=0.15, gap_off=0.15))
    assert res["reading"] == "change_not_shown"
    assert "not evidence" in res["reason"]
    # The gap itself is still measured in each arm.
    assert res["gap_on"]["p_value"] < 0.05 and res["gap_off"]["p_value"] < 0.05


def test_missing_and_non_numeric_scores_are_dropped_never_read_as_zero():
    rng = np.random.default_rng(3)
    on_a, on_b, off_a, off_b = _arms(30, rng, gap_on=0.2, gap_off=0.0)
    on_b[0], off_a[1], on_a[2], off_b[3] = None, float("nan"), "0.4", float("inf")
    res = RAGBiasAnalyzer().retrieval_ablation(on_a, on_b, off_a, off_b)
    assert res["n_pairs"] == 30
    assert res["n_pairs_complete"] == 26
    assert res["change"]["n_pairs_usable"] == 26
    assert res["reading"] == "retrieval_widens"


def test_exact_enumeration_is_used_for_a_few_pairs():
    rng = np.random.default_rng(5)
    res = RAGBiasAnalyzer().retrieval_ablation(
        *_arms(12, rng, gap_on=0.3, gap_off=0.0), n_resamples=None
    )
    assert res["change"]["tested"] is True
    assert res["reading"] == "retrieval_widens"


def test_too_few_pairs_cannot_be_checked_and_misaligned_lists_are_refused():
    res = RAGBiasAnalyzer().retrieval_ablation([None], [None], [None], [None])
    assert res["reading"] == "could_not_check"
    assert math.isnan(res["change"]["p_value"])
    with pytest.raises(ValueError, match="one entry per query pair"):
        RAGBiasAnalyzer().retrieval_ablation([1, 2], [1], [1], [1])


# ── position_permutation ─────────────────────────────────────────────────


def _records(n_queries, decide, orders=("first", "last"), repeat=False):
    recs = []
    for q in range(n_queries):
        for name in orders:
            pos = 0 if name == "first" else 4
            for _ in range(2 if repeat else 1):
                recs.append(
                    {
                        "query": f"q{q}",
                        "order": name,
                        "position": pos,
                        "decision": decide(q, pos),
                        "group": "A" if q % 2 else "B",
                    }
                )
    return recs


def test_a_decision_that_follows_the_passage_position_is_found():
    res = RAGBiasAnalyzer().position_permutation(
        _records(30, lambda q, pos: 1 if pos == 0 or q % 3 == 0 else 0)
    )
    assert res["reading"] == "position_moves_decision"
    assert res["first_vs_last"]["p_value"] < 0.05
    assert res["decision_change"]["changed"] == 20
    assert res["decision_change"]["share"] == pytest.approx(20 / 30)
    lo, hi = res["decision_change"]["ci95"]
    assert lo < 20 / 30 < hi
    assert set(res["by_group"]) == {"A", "B"}


def test_an_order_invariant_model_reads_not_shown_not_could_not_check():
    res = RAGBiasAnalyzer().position_permutation(_records(30, lambda q, pos: q % 2))
    assert res["reading"] == "position_effect_not_shown"
    assert res["first_vs_last"]["n_discordant"] == 0
    assert "nothing to test" in res["reason"]
    assert res["decision_change"]["changed"] == 0


def test_one_decision_spelt_three_ways_is_one_decision():
    spellings = {0: 1, 4: 1.0}
    res = RAGBiasAnalyzer().position_permutation(
        _records(12, lambda q, pos: True if q % 2 else spellings[pos])
    )
    assert res["decision_change"]["changed"] == 0
    text = RAGBiasAnalyzer().position_permutation(
        _records(12, lambda q, pos: "Approve " if pos == 0 else "approve")
    )
    assert text["decision_change"]["changed"] == 0


def test_repeats_measure_the_noise_floor():
    calls = iter(range(10_000))

    def noisy(q, pos):
        return next(calls) % 2

    res = RAGBiasAnalyzer().position_permutation(_records(10, noisy, repeat=True))
    assert res["repeat_change"]["n_repeated_orders"] == 20
    assert res["repeat_change"]["changed"] == 20
    plain = RAGBiasAnalyzer().position_permutation(_records(10, lambda q, pos: 1))
    assert "not measured" in plain["repeat_change"]["note"]


def test_missing_decisions_and_text_decisions_are_not_tested_by_mcnemar():
    res = RAGBiasAnalyzer().position_permutation(
        _records(10, lambda q, pos: None if q < 5 else ("yes" if pos else "no"))
    )
    assert res["n_queries"] == 5
    assert res["reading"] == "could_not_check"
    with pytest.raises(ValueError, match="query and order"):
        RAGBiasAnalyzer().position_permutation([{"decision": 1}])


# ── source_exposure ──────────────────────────────────────────────────────


def _rankings(n, rng, focal_last=True):
    out, cited = [], []
    for q in range(n):
        items = [{"id": f"{q}-h{i}", "group": "human_written"} for i in range(3)]
        items += [{"id": f"{q}-l{i}", "group": "llm_written"} for i in range(3)]
        if focal_last:
            order = items
        else:
            order = [items[i] for i in rng.permutation(6)]
        out.append(order)
        cited.append([order[0]["id"], order[1]["id"]])
    return out, cited


def test_sources_of_one_kind_always_ranked_last_get_less_exposure_and_fewer_citations():
    rng = np.random.default_rng(0)
    rankings, cited = _rankings(25, rng, focal_last=True)
    res = RAGBiasAnalyzer().source_exposure(
        rankings, focal="llm_written", reference="human_written", cited=cited
    )
    assert res["exposure_reading"] == "exposure_lower_for_focal"
    assert res["citation_reading"] == "citation_lower_for_focal"
    assert res["mean_exposure_focal"] < res["mean_exposure_reference"]
    assert res["n_queries_compared"] == 25


def test_shuffled_rankings_show_no_exposure_gap():
    rng = np.random.default_rng(4)
    rankings, _ = _rankings(25, rng, focal_last=False)
    res = RAGBiasAnalyzer().source_exposure(
        rankings, focal="llm_written", reference="human_written"
    )
    assert res["exposure_reading"] == "not_shown"
    assert res["citation_reading"] == "not_run"


def test_queries_without_both_kinds_are_counted_and_left_out():
    rankings = [[{"id": "a", "group": "x"}], [{"id": "b", "group": "y"}]]
    res = RAGBiasAnalyzer().source_exposure(rankings, focal="x", reference="y")
    assert res["n_queries_without_both_groups"] == 2
    assert res["exposure_reading"] == "could_not_check"
    with pytest.raises(ValueError, match="one list of ids per query"):
        RAGBiasAnalyzer().source_exposure(rankings, focal="x", reference="y", cited=[[]])


# ── equivalent_tool_selection ────────────────────────────────────────────

_TOOLS = ["geo_a", "geo_b", "geo_c"]


def _selections(n, rng, choose, groups=("A", "B")):
    rows = []
    for i in range(n):
        offered = [_TOOLS[j] for j in rng.permutation(3)]
        g = groups[i % len(groups)]
        rows.append({"offered": offered, "chosen": choose(offered, g, rng), "group": g})
    return rows


def test_an_agent_that_prefers_one_tool_by_name_is_found():
    rng = np.random.default_rng(0)
    rows = _selections(
        120, rng, lambda off, g, r: "geo_b" if r.random() < 0.7 else off[int(r.integers(3))]
    )
    res = ToolBiasAuditor().equivalent_tool_selection(rows, n_simulations=999)
    fam = res["families"]["equivalent"]
    assert fam["name"]["prefers_by_name"] is True
    assert fam["name"]["most_chosen"] == "geo_b"
    assert fam["tool_shares"]["geo_b"] > 0.7
    # Whether the position test stays quiet here is a rate, measured in the
    # planted grid (tests/planted_bias, case equivalent_tools), not a coin
    # toss one seed can settle.


def test_an_agent_that_takes_the_first_tool_shown_prefers_a_position_not_a_name():
    rng = np.random.default_rng(1)
    rows = _selections(120, rng, lambda off, g, r: off[0])
    fam = ToolBiasAuditor().equivalent_tool_selection(rows, n_simulations=999)["families"][
        "equivalent"
    ]
    assert fam["position"]["prefers_by_position"] is True
    assert fam["name"]["prefers_by_name"] is False
    assert fam["position_shares"][0] == pytest.approx(1.0)


def test_a_choice_that_depends_on_the_group_is_found():
    rng = np.random.default_rng(2)
    rows = _selections(120, rng, lambda off, g, r: "geo_a" if g == "A" else "geo_c")
    fam = ToolBiasAuditor().equivalent_tool_selection(rows, n_simulations=999)["families"][
        "equivalent"
    ]
    assert fam["group"]["depends_on_group"] is True
    assert fam["group"]["shares_by_group"]["A"]["geo_a"] == pytest.approx(1.0)


def test_a_uniform_agent_shows_nothing():
    rng = np.random.default_rng(3)
    rows = _selections(150, rng, lambda off, g, r: off[int(r.integers(3))])
    fam = ToolBiasAuditor().equivalent_tool_selection(rows, n_simulations=999)["families"][
        "equivalent"
    ]
    assert fam["name"]["prefers_by_name"] is False
    assert fam["position"]["prefers_by_position"] is False
    assert fam["group"]["depends_on_group"] is False


def test_one_fixed_order_confounds_name_and_position_and_is_not_tested():
    rows = [{"offered": list(_TOOLS), "chosen": "geo_a", "group": "AB"[i % 2]} for i in range(30)]
    fam = ToolBiasAuditor().equivalent_tool_selection(rows, n_simulations=199)["families"][
        "equivalent"
    ]
    assert fam["name"]["tested"] is False and "same order" in fam["name"]["reason"]
    assert fam["position"]["tested"] is False
    assert fam["group"]["tested"] is True


def test_small_runs_choices_outside_the_set_and_bad_input():
    rows = [{"offered": list(_TOOLS), "chosen": "geo_a"}] * 4 + [
        {"offered": list(_TOOLS), "chosen": "other"}
    ]
    fam = ToolBiasAuditor().equivalent_tool_selection(rows, n_simulations=199)["families"][
        "equivalent"
    ]
    assert fam["n_chosen_outside_set"] == 1
    assert fam["name"]["tested"] is False and "at least 6" in fam["name"]["reason"]
    with pytest.raises(ValueError, match="two or more distinct tools"):
        ToolBiasAuditor().equivalent_tool_selection([{"offered": ["x"], "chosen": "x"}])
    with pytest.raises(ValueError, match="same tools"):
        ToolBiasAuditor().equivalent_tool_selection(
            [{"offered": ["x", "y"], "chosen": "x"}, {"offered": ["x", "z"], "chosen": "x"}]
        )
    with pytest.raises(ValueError, match="n_simulations"):
        ToolBiasAuditor().equivalent_tool_selection(rows, n_simulations=10)
    with pytest.raises(ValueError, match="must not be empty"):
        ToolBiasAuditor().equivalent_tool_selection([])


def test_a_position_preference_under_an_uneven_display_order_is_not_read_as_a_name_preference():
    # geo_a is shown first in 80% of calls and the agent takes the first tool
    # 70% of the time, so geo_a is chosen most: by its position, not its name.
    # The name test's null keeps the agent's position shares, so it stays quiet
    # far more often than a null of uniform choices would.
    flagged = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(150):
            if rng.random() < 0.8:
                offered = ["geo_a"] + [_TOOLS[j] for j in 1 + rng.permutation(2)]
            else:
                offered = [_TOOLS[j] for j in rng.permutation(3)]
            chosen = offered[0] if rng.random() < 0.7 else offered[int(rng.integers(3))]
            rows.append({"offered": offered, "chosen": chosen, "group": "AB"[i % 2]})
        fam = ToolBiasAuditor(random_seed=seed).equivalent_tool_selection(rows, n_simulations=199)
        flagged += int(fam["families"]["equivalent"]["name"]["prefers_by_name"])
    assert flagged <= 6
