"""scm_counterfactual_fairness: counterfactual fairness computed from a stated causal graph.

Healthy input: data generated from a known linear structural causal model, so
the true counterfactual change is known in closed form and the estimate must
recover it, with an interval that covers it. Degenerate input: a graph without
a path from the protected attribute to the outcome is answered as such, never
as a measured zero; a cycle, a missing column, a non-numeric node, a protected
attribute with causes, one group only and too few rows are refused.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vfairness.operations.causal.scm_counterfactual import (
    NO_CAUSAL_PATH,
    scm_counterfactual_fairness,
)


def _world(n=2000, direct=0.8, via=1.5, seed=1):
    """A -> M -> Y and A -> Y, linear with independent noise.

    Setting A from 0 to 1 moves M by `via` (coefficient 1.0 of A on M times 1.5)
    and Y by direct + 0.5 * via, for every person: the true counterfactual
    change of Y is direct + 0.5 * via exactly.
    """
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, size=n)
    m = 1.5 * a * (via / 1.5) + rng.normal(0, 1, n)
    y = direct * a + 0.5 * m + rng.normal(0, 1, n)
    return pd.DataFrame(
        {"group": np.where(a == 1, "B", "A"), "income": m, "score": y, "age": rng.normal(40, 10, n)}
    )


EDGES = [("group", "income"), ("income", "score"), ("group", "score")]


def test_recovers_the_known_counterfactual_change_with_an_interval_that_covers_it():
    df = _world()
    r = scm_counterfactual_fairness(
        df, EDGES, "group", "score", "A", "B", n_bootstrap=400, random_state=3
    )
    true_change = 0.8 + 0.5 * 1.5
    assert r.state == "measured"
    assert r.mean_change == pytest.approx(true_change, abs=0.12)
    lo, hi = r.mean_change_interval
    assert lo < true_change < hi
    assert r.n_reference == int((df["group"] == "A").sum())
    assert set(r.descendants) == {"income", "score"}
    assert r.equations["score"]["group"] == pytest.approx(0.8, abs=0.15)


def test_a_fair_world_has_no_change_and_the_interval_covers_zero():
    df = _world(direct=0.0, via=0.0)
    r = scm_counterfactual_fairness(
        df, EDGES, "group", "score", "A", "B", n_bootstrap=300, random_state=3
    )
    assert abs(r.mean_change) < 0.12
    assert r.mean_change_interval[0] < 0 < r.mean_change_interval[1]


def test_the_flip_rate_counts_decisions_that_would_change():
    df = _world()
    r = scm_counterfactual_fairness(
        df, EDGES, "group", "score", "A", "B", threshold=1.0, n_bootstrap=200
    )
    ref = df[df["group"] == "A"]
    # Recomputed: every reference person's score rises by about 1.55 under the change.
    expected = float(np.mean((ref["score"] < 1.0) & (ref["score"] + 1.55 >= 1.0)))
    assert r.flip_rate == pytest.approx(expected, abs=0.05)
    assert r.flip_rate_interval[0] <= r.flip_rate <= r.flip_rate_interval[1]


def test_no_path_from_the_protected_attribute_is_answered_as_such_not_as_zero():
    df = _world()
    r = scm_counterfactual_fairness(df, [("income", "score")], "group", "score", "A", "B")
    assert r.state == NO_CAUSAL_PATH
    assert r.mean_change is None and r.flip_rate is None
    assert any("no directed path" in a for a in r.assumptions)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(edges=[("income", "score"), ("score", "income"), ("group", "score")]), "cycle"),
        (dict(edges=EDGES + [("zip", "score")]), "not columns"),
        (dict(edges=EDGES + [("age", "group")]), "has causes"),
        (dict(reference_value="A", counterfactual_value="A"), "the same"),
        # A group the data do not hold; three or more groups are measured
        # (tests/test_causal_group_contrasts.py).
        (dict(counterfactual_value="C"), "must hold both values"),
        (dict(min_per_group=5000), "Too few complete rows"),
        (dict(edges=[("group", "group")]), "itself"),
    ],
)
def test_refusals(kwargs, match):
    df = _world(n=400)
    args = dict(
        data=df,
        edges=EDGES,
        protected="group",
        outcome="score",
        reference_value="A",
        counterfactual_value="B",
    )
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        scm_counterfactual_fairness(**args)


def test_a_non_numeric_node_is_refused():
    df = _world(n=400)
    df["income"] = df["income"].map(lambda v: "high" if v > 0 else "low")
    with pytest.raises(ValueError, match="not numeric"):
        scm_counterfactual_fairness(df, EDGES, "group", "score", "A", "B")


def test_reproducible_with_a_seed():
    df = _world(n=600)
    a = scm_counterfactual_fairness(
        df, EDGES, "group", "score", "A", "B", n_bootstrap=100, random_state=9
    )
    b = scm_counterfactual_fairness(
        df, EDGES, "group", "score", "A", "B", n_bootstrap=100, random_state=9
    )
    assert a.to_dict() == b.to_dict()
