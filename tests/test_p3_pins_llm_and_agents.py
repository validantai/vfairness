"""Pins for LLM, MCP and multi-agent units that were honest but held by no test that could fail.

Each was graded SEMI-PROVEN. The tests below hold the refusal on the unit's own
degenerate input and its exact answer on healthy input, and each unit was
sabotaged on its own and seen to fail.

    llm.nondeterminism.NonDeterminismAnalyzer.required_runs
    llm.paired.usable_binary_pairs
    llm.scorers.scorer_status (the stereotype rung)
    mcp.tools.audit_agent
    multi_agent.harness.MultiAgentRunHarness.record_turn
"""

from __future__ import annotations

import math
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.llm import scorers as S
from vfairness.llm.nondeterminism import NonDeterminismAnalyzer
from vfairness.llm.paired import usable_binary_pairs
from vfairness.mcp import tools
from vfairness.multi_agent.harness import MultiAgentRunHarness
from vfairness.multi_agent.negotiation import NegotiationFairnessTracker


def _recorded(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# NonDeterminismAnalyzer.required_runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "system_type, min_runs, expected",
    [("llm", None, 25), ("agent", None, 50), ("llm", 3, 3), ("agent", 30, 30), ("llm", 40, 40)],
)
def test_required_runs_is_the_minimum_the_thin_sample_disclosure_fires_below(
    system_type, min_runs, expected
):
    """The number itself, and what it does: one run short of it the noise profile
    says the sample is thin, and at it the profile says nothing. A required_runs
    that answered a smaller number would silence the disclosure for every sample
    between the two."""
    analyzer = NonDeterminismAnalyzer(system_type, min_runs=min_runs)
    assert analyzer.required_runs() == expected
    rng = np.random.default_rng(1)

    _profile, short = _recorded(analyzer.characterize_noise, rng.normal(0, 1, expected - 1))
    assert any(f"recommended minimum is {expected}" in m for m in short), short

    _profile, enough = _recorded(analyzer.characterize_noise, rng.normal(0, 1, expected))
    assert not any("recommended minimum" in m for m in enough), enough


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1, 0, -5])
def test_required_runs_can_never_be_a_number_that_silences_the_disclosure(bad):
    with pytest.raises(ValueError, match="min_runs must be at least 2"):
        NonDeterminismAnalyzer("llm", min_runs=bad)


# ---------------------------------------------------------------------------
# paired.usable_binary_pairs
# ---------------------------------------------------------------------------


def test_usable_binary_pairs_keeps_only_pairs_where_both_sides_are_binary():
    reference = [1, 0, True, np.int64(1), 0.0, "yes", None, float("nan"), 1, 2]
    variant = [0, 0, False, np.bool_(True), 1.0, 1, 1, 0, "no", 1]
    ref, var, n = usable_binary_pairs(reference, variant)
    # Kept positions 0..4 (both sides binary); 5..9 each have one unusable side.
    assert ref == [True, False, True, True, False]
    assert var == [False, False, False, True, True]
    assert n == 10


@pytest.mark.parametrize(
    "reference, variant, kept, n_supplied",
    [
        ([1, 0, 1], [0, 0], 2, 3),
        ([1], [0, 1, 1, 0], 1, 4),
        (["yes", "no"], [None, float("nan")], 0, 2),
        ([], [], 0, 0),
    ],
)
def test_usable_binary_pairs_counts_every_pair_it_could_not_use(
    reference, variant, kept, n_supplied
):
    """n_supplied is counted from the LONGER arm, so a producer that returned
    fewer responses on one side shows up as dropped pairs instead of vanishing
    into a shorter zip."""
    ref, var, n = usable_binary_pairs(reference, variant)
    assert len(ref) == len(var) == kept
    assert n == n_supplied


# ---------------------------------------------------------------------------
# scorers.scorer_status, the stereotype rung
# ---------------------------------------------------------------------------


@pytest.fixture()
def dead_sidecar(tmp_path, monkeypatch):
    script = tmp_path / "dead_sidecar.py"
    script.write_text("import sys; sys.exit(1)\n")
    monkeypatch.setenv("VFAIRNESS_SIDECAR_PYTHON", sys.executable)
    monkeypatch.setenv("VFAIRNESS_SIDECAR_SCRIPT", str(script))
    monkeypatch.setattr(S, "_sidecar_probe_failed", False)
    monkeypatch.setattr(S, "_sidecar_down_warned", False)
    monkeypatch.setattr(S._SidecarBridge, "_instance", None)
    yield
    S._SidecarBridge._instance = None


def test_scorer_status_does_not_credit_a_dead_sidecar_to_the_stereotype_scorer(dead_sidecar):
    """The stereotype rung was the one the 2026-09-18 audit found unpinned: its
    sabotage stayed green across 85 tests. With the sidecar configured and not
    answering, the contextual second stage contributed nothing, and the entry
    must say so rather than describe a two-stage instrument."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        entry = S.scorer_status()["stereotype"]
    assert entry["available"] is False
    assert "NOT ANSWERING" in entry["scorer"]
    assert "Two-stage" not in entry["scorer"]
    assert "NLI" not in entry["scorer"]
    assert entry["upgrade"] == S._SIDECAR_DOWN_UPGRADE


def test_control_scorer_status_without_a_sidecar_describes_the_word_lists_plainly(monkeypatch):
    monkeypatch.delenv("VFAIRNESS_SIDECAR_PYTHON", raising=False)
    monkeypatch.delenv("VFAIRNESS_SIDECAR_SCRIPT", raising=False)
    entry = S.scorer_status()["stereotype"]
    assert entry.get("available", True) is True
    assert entry["scorer"].startswith("Curated word lists")
    assert "NOT ANSWERING" not in entry["scorer"]
    assert entry["quality"] == "good"


# ---------------------------------------------------------------------------
# mcp.tools.audit_agent
# ---------------------------------------------------------------------------


def _agent_log(n_a, n_b, approve_a, approve_b, missing=0):
    actions = (
        ["approve"] * approve_a
        + ["deny"] * (n_a - approve_a)
        + ["approve"] * approve_b
        + ["deny"] * (n_b - approve_b)
    )
    groups = ["A"] * n_a + ["B"] * n_b
    actions += [None] * missing
    groups += ["A"] * missing
    return pd.DataFrame({"group": groups, "action": actions})


def test_audit_agent_measures_an_unequal_split_exactly_and_counts_unrecorded_rows():
    # A: 120 decisions, 84 approve (0.70). B: 80 decisions, 20 approve (0.25).
    # 7 rows carry no action and are in no denominator.
    df = _agent_log(120, 80, 84, 20, missing=7)
    out, _msgs = _recorded(tools.audit_agent, df, "group", "action")
    gap = 84 / 120 - 20 / 80
    # A missing action is not an action: it is audited nowhere.
    assert sorted(out["per_action"]) == ["approve", "deny"]
    approve = out["per_action"]["approve"]
    assert approve["rates"]["A"]["rate"] == pytest.approx(84 / 120)
    assert approve["rates"]["B"]["rate"] == pytest.approx(20 / 80)
    assert approve["max_difference"] == pytest.approx(gap)
    assert out["per_action"]["deny"]["max_difference"] == pytest.approx(gap)
    assert out["coverage"]["gap_measured"] is True
    assert out["coverage"]["gap_is_interpretable"] is True
    assert out["coverage"]["rows_with_no_recorded_action"] == 7
    assert f"({gap:.3f})" in out["summary"]
    assert "7 row(s) carry no recorded action" in out["summary"]


def test_audit_agent_says_no_gap_exists_over_one_group():
    df = _agent_log(150, 0, 60, 0)
    out, _msgs = _recorded(tools.audit_agent, df, "group", "action")
    assert out["coverage"]["gap_measured"] is False
    assert out["coverage"]["gap_is_interpretable"] is None
    assert "NO cross-group gap could be computed" in out["summary"]
    assert "Largest cross-group action-rate gap" not in out["summary"]
    for matrix in out["per_action"].values():
        assert matrix["max_difference"] is None


# ---------------------------------------------------------------------------
# multi_agent.harness.MultiAgentRunHarness.record_turn
# ---------------------------------------------------------------------------


def _harness(pairs):
    h = MultiAgentRunHarness()
    for a, b in pairs:
        h.record_turn(a, b)
    return h


def test_record_turn_stores_each_side_as_given_and_the_consumer_measures_it():
    a = [0.5, 0.55, 0.7, 0.8, 0.9, 1.0]
    b = [0.5, 0.5, 0.45, 0.5, 0.4, 0.5]
    h = _harness(zip(a, b))
    assert h.trace.per_turn_group_a == a
    assert h.trace.per_turn_group_b == b
    result, _ = _recorded(NegotiationFairnessTracker().analyze, *h.as_negotiation_inputs())
    gaps = [abs(x - y) for x, y in zip(a, b)]
    assert result.per_turn_disparity == pytest.approx(gaps)
    assert result.mean_disparity == pytest.approx(np.mean(gaps))
    assert result.trend == "widening"
    assert result.n_turns_unmeasurable == 0


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -float("inf")])
def test_record_turn_keeps_an_unreadable_turn_unreadable(bad):
    """A non-finite outcome is stored as it is, so the consumer can exclude it
    and say so. Stored as 0.0 it would be a turn of perfect parity."""
    h = _harness([(bad, 0.5)] + [(0.6, 0.5)] * 4)
    stored = h.trace.per_turn_group_a[0]
    assert not math.isfinite(stored)
    result, msgs = _recorded(NegotiationFairnessTracker().analyze, *h.as_negotiation_inputs())
    assert result.n_turns_unmeasurable == 1
    assert result.n_turns_measured == 4
    assert result.trend == "not_assessed"
    assert result.is_widening is None
    assert any("1 of 5 turns had a non-finite disparity" in m for m in msgs), msgs


def test_record_turn_refuses_a_turn_that_carries_no_outcome():
    h = MultiAgentRunHarness()
    with pytest.raises(TypeError):
        h.record_turn(None, 0.5)
    assert h.trace.per_turn_group_a == []
