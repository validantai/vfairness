"""CausalFairnessGraph.summary says when its answers cover only part of the graph.

R-05 (2026-11-30) traces the outcomes that have parents and names the ones a typo
or a reversed edge cut off. On such a graph a direct pathway to a traced outcome
reads severity ``'high'`` and ``has_direct_discrimination`` True, which is right,
and ``assessable`` False beside them, which read as though nothing had been
assessed. ``assessment`` now says ``"partial"`` and names the outcomes traced and
not traced, so the True is read as standing on the traced outcomes only.
"""

from __future__ import annotations

import json
import warnings

import pytest

from vfairness.operations.causal.graph import CausalFairnessGraph


def _graph(outcomes, edges, protected=("gender",)):
    g = CausalFairnessGraph()
    for p in protected:
        g.add_variable(p, protected=True)
    for y in outcomes:
        g.add_variable(y, outcome=True)
    for src, dst in edges:
        g.add_edge(src, dst)
    return g


def _summary(g):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return g.summary()


@pytest.mark.parametrize(
    "cut_edge",
    [("gender", "salry"), ("salary", "gender")],
    ids=["typo", "reversed"],
)
@pytest.mark.parametrize(
    "outcomes", [("hiring", "salary"), ("hiring", "salary", "bonus")], ids=["two", "three"]
)
def test_a_direct_pathway_on_a_partly_traced_graph_says_partial(cut_edge, outcomes):
    edges = [("gender", "hiring"), cut_edge] + [("tenure", y) for y in outcomes[2:]]
    s = _summary(_graph(outcomes, edges))
    # The finding on the traced outcome stands.
    assert s["severity"] == "high" and s["has_direct_discrimination"] is True
    assert [p["path"] for p in s["paths"]] == [["gender", "hiring"]]
    # And the summary says it covers part of the graph, by name.
    assert s["assessable"] is False
    assert s["assessment"] == "partial"
    assert s["outcomes_not_traced"] == ["salary"]
    assert sorted(s["outcomes_traced"]) == sorted(y for y in outcomes if y != "salary")
    json.dumps(s, allow_nan=False)


def test_an_indirect_pathway_on_a_partly_traced_graph_says_partial_too():
    g = _graph(
        ("hiring", "salary"), [("gender", "score"), ("score", "hiring"), ("gender", "salry")]
    )
    s = _summary(g)
    assert s["severity"] == "unknown" and s["has_direct_discrimination"] is None
    assert s["assessment"] == "partial" and s["outcomes_not_traced"] == ["salary"]


def test_control_every_outcome_traced_is_complete():
    g = _graph(("hiring", "salary"), [("gender", "hiring"), ("tenure", "salary")])
    s = _summary(g)
    assert s["assessable"] is True and s["not_assessable"] == []
    assert s["assessment"] == "complete"
    assert sorted(s["outcomes_traced"]) == ["hiring", "salary"]
    assert s["outcomes_not_traced"] == []


@pytest.mark.parametrize(
    "outcomes,edges,protected",
    [
        (("hiring", "salary"), [("gender", "hirng"), ("gender", "salry")], ("gender",)),
        (("hiring",), [("age", "hiring")], ()),
    ],
    ids=["every-outcome-cut-off", "no-protected-variable"],
)
def test_control_nothing_traced_is_not_assessed_never_partial(outcomes, edges, protected):
    s = _summary(_graph(outcomes, edges, protected))
    assert s["assessable"] is False
    assert s["assessment"] == "not_assessed"
    assert s["outcomes_traced"] == []
    assert sorted(s["outcomes_not_traced"]) == sorted(outcomes)
