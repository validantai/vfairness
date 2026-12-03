"""G2-05 overturn closed at integration: implied_independencies refuses a cyclic graph.

The G2-05 examiner overturned ``implied_independencies`` PROVEN -> DEFECT OPEN: a
graph that is a cycle returned ``[]``, the same answer a fully connected DAG gives
when it genuinely implies nothing, and other cyclic graphs raised NetworkXError,
so the answer depended on the cycle's shape. Measured before the fix: a 2-cycle,
a self loop and a 3-cycle gave ``[]``; a 3-cycle with a tail and a 2-cycle beside
an independent pair raised ``NetworkXError: graph should be directed acyclic``.
"""

from __future__ import annotations

import pytest

nx = pytest.importorskip("networkx")

from vfairness.operations.causal import implied_independencies  # noqa: E402

CYCLIC = {
    "two_cycle": [("X", "Y"), ("Y", "X")],
    "self_loop": [("X", "X"), ("X", "Y")],
    "three_cycle": [("A", "B"), ("B", "C"), ("C", "A")],
    "three_cycle_with_tail": [("A", "B"), ("B", "C"), ("C", "A"), ("C", "D"), ("E", "D")],
    "cycle_beside_independent_pair": [("A", "B"), ("B", "A"), ("C", "D")],
}


@pytest.mark.parametrize("name", sorted(CYCLIC))
@pytest.mark.parametrize("observed", [None, "all"])
def test_a_cyclic_graph_is_refused_with_the_reason(name, observed):
    g = nx.DiGraph(CYCLIC[name])
    obs = [str(n) for n in g.nodes()] if observed == "all" else None
    with pytest.raises(
        ValueError, match="has a cycle, so its implied independencies are undefined"
    ):
        implied_independencies(g, obs)


def test_control_a_dag_still_yields_its_statements():
    # X -> M -> Y implies X independent of Y given M, and nothing else.
    got = implied_independencies(nx.DiGraph([("X", "M"), ("M", "Y")]))
    assert len(got) == 1
    s = got[0]
    assert {s["x"], s["y"]} == {"X", "Y"} and s["given"] == ["M"]


def test_control_a_dag_that_implies_nothing_still_returns_an_empty_list():
    # Fully connected: no statement exists, and the empty list is that measurement.
    assert implied_independencies(nx.DiGraph([("X", "M"), ("M", "Y"), ("X", "Y")])) == []
