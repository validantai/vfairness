"""G2R-03 fix wave, causal half: what the G2-R re-audit found in ``operations.causal``.

Each defect was reproduced on the integration branch before the fix, and each pin
carries a healthy control so a guard that refuses everything cannot pass.

* ``compute_counterfactual``: only a factual value that arrived as TEXT was read
  and checked, so a record whose treatment is None, NaN or infinite reached the
  fitted mechanisms as it was. With T in {0, 1} and factual {T: NaN, Y: 15} the
  answer was effect 0.0 with notes [] (seed 0; T = inf the same at seed 1), and
  ``handle_counterfactual`` carried it as success with effect 0.0.
* ``e_value_from_risk_ratio(True)`` answered 1.0: a flag read as the ratio 1.
* ``implied_independencies`` refused an undirected graph with the cycle message.
* ``scm_counterfactual_fairness`` dropped bootstrap resamples that could not
  answer without counting them unless fewer than the minimum remained.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

nx = pytest.importorskip("networkx")
pytest.importorskip("dowhy")

from vfairness.operations.causal.counterfactual import compute_counterfactual  # noqa: E402
from vfairness.operations.causal.graph_tests import (  # noqa: E402
    e_value_from_risk_ratio,
    implied_independencies,
)
from vfairness.operations.causal.scm_counterfactual import (  # noqa: E402
    scm_counterfactual_fairness,
)
from vfairness.operations.causal.task_handlers import handle_counterfactual  # noqa: E402


def _gml(nodes, edges):
    parts = ["graph [", "  directed 1"]
    parts += [f'  node [ id {i} label "{n}" ]' for i, n in enumerate(nodes)]
    idx = {n: i for i, n in enumerate(nodes)}
    parts += [f"  edge [ source {idx[a]} target {idx[b]} ]" for a, b in edges]
    return "\n".join(parts + ["]"])


TY = _gml(["T", "Y"], [("T", "Y")])
TMY = _gml(["T", "M", "Y"], [("T", "M"), ("M", "Y"), ("T", "Y")])


def _ty(seed, n=400):
    r = np.random.default_rng(seed)
    t = r.integers(0, 2, n).astype(float)
    return pd.DataFrame({"T": t, "Y": 3 * t + r.normal(0, 0.1, n)})


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# --------------------------------------------------------------------------- counterfactual


@pytest.mark.parametrize("seed", [0, 1, 2, 4])
@pytest.mark.parametrize("held", [None, float("nan"), np.nan, float("inf"), -np.inf, pd.NA])
def test_a_missing_or_infinite_factual_treatment_is_refused_by_name(seed, held):
    """Re-audit: {T: NaN, Y: 15} answered effect 0.0, notes [] (seed 0); inf the same at
    seed 1; the other seeds raised a library traceback. Now refused, naming 'T'."""
    res = _quiet(compute_counterfactual, TY, _ty(seed), "T", "Y", {"T": held, "Y": 15.0}, 1)
    assert res.effect is None and res.counterfactual_value is None
    assert any("'T'" in n and ("absent" in n or "not a finite number" in n) for n in res.notes)
    assert not any(n.startswith("Counterfactual raised") for n in res.notes)
    json.dumps(res.to_dict(), allow_nan=False)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("held", [None, float("nan"), float("inf")])
def test_a_missing_mediator_value_is_refused_too(seed, held):
    """The same reading for every variable the noise is recovered from, not only T."""
    r = np.random.default_rng(seed)
    t = r.integers(0, 2, 400).astype(float)
    m = t + r.normal(0, 0.5, 400)
    d = pd.DataFrame({"T": t, "M": m, "Y": 2 * t + m + r.normal(0, 0.1, 400)})
    res = _quiet(compute_counterfactual, TMY, d, "T", "Y", {"T": 0.0, "M": held, "Y": 1.0}, 1)
    assert res.effect is None
    assert any("'M'" in n for n in res.notes)


@pytest.mark.parametrize("seed", [0, 2, 4, 5])
def test_the_handler_carries_the_refusal_not_a_zero_effect(seed):
    """Re-audit: handle_counterfactual with factual {T: null} answered success true,
    effect 0.0, notes [] for seeds 0, 2, 4."""
    env = _quiet(
        handle_counterfactual,
        {
            "serialized": {"gml": TY},
            "dataset_ref": {"inline_csv": _ty(seed).to_csv(index=False)},
            "options": {
                "treatment": "T",
                "outcome": "Y",
                "factual": {"T": None, "Y": 15.0},
                "intervention_value": 1,
            },
        },
    )
    text = json.dumps(env, allow_nan=False)
    # A refusal comes back as success true with no effect and its reason in notes,
    # the envelope the platform words (#226, CM-60); see test_fix_g2r2_03_counterfactual.
    assert env["success"] is True, text
    data = env["data"]
    assert data["effect"] is None and data["counterfactual_value"] is None
    assert any("'T'" in n and "absent" in n for n in data["notes"]), text


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("held, to", [(0.0, 1), (1.0, 0), (0, 1), ("1", 0)])
def test_control_a_finite_factual_treatment_is_still_measured(seed, held, to):
    """Healthy control: Y = 3T + noise, so the effect of moving T by (to - held) is
    3 * (to - held), recomputed here from the generating slope."""
    d = _ty(seed)
    h = float(held)
    res = _quiet(compute_counterfactual, TY, d, "T", "Y", {"T": held, "Y": 3.0 * h}, to)
    assert res.effect is not None
    assert res.effect == pytest.approx(3.0 * (to - h), abs=0.15)


# --------------------------------------------------------------------------- E-value


@pytest.mark.parametrize("flag", [True, False, np.True_, np.False_])
def test_a_boolean_is_no_risk_ratio(flag):
    """Re-audit: e_value_from_risk_ratio(True) answered 1.0."""
    with pytest.raises(TypeError, match="boolean"):
        e_value_from_risk_ratio(flag)


@pytest.mark.parametrize("rr", [1.8, 0.5, 1, np.int64(2), np.float32(1.8)])
def test_control_numbers_keep_the_closed_form(rr):
    r = float(rr) if float(rr) >= 1 else 1 / float(rr)
    assert e_value_from_risk_ratio(rr) == pytest.approx(r + math.sqrt(r * (r - 1)), rel=1e-6)


# --------------------------------------------------------------------------- implied independencies


@pytest.mark.parametrize(
    "graph",
    [nx.Graph([("x", "y")]), nx.Graph([("x", "m"), ("m", "y")]), nx.MultiGraph([("a", "b")])],
)
def test_an_undirected_graph_is_named_as_such(graph):
    """Re-audit: refused with 'has a cycle', a defect the graph does not have."""
    with pytest.raises(ValueError, match="not a directed graph") as info:
        implied_independencies(graph)
    assert "cycle" not in str(info.value)


def test_control_a_cycle_keeps_its_own_reason_and_a_dag_its_statements():
    with pytest.raises(ValueError, match="has a cycle"):
        implied_independencies(nx.DiGraph([("x", "y"), ("y", "x")]))
    got = implied_independencies(nx.DiGraph([("x", "m"), ("m", "y")]))
    assert [({s["x"], s["y"]}, s["given"]) for s in got] == [({"x", "y"}, ["m"])]


# --------------------------------------------------------------------------- SCM bootstrap

EDGES = [("A", "M"), ("M", "Y"), ("A", "Y")]


def _near_determined(seed=2, n=600):
    """M = 1[A = b] except two rows of group b with M = 0: the counterfactual is
    identified in the full data and in the resamples that keep one of those rows,
    and not in the resamples that lose both."""
    r = np.random.default_rng(seed)
    a = np.where(r.random(n) < 0.5, "a", "b")
    m = (a == "b").astype(float)
    m[np.flatnonzero(a == "b")[:2]] = 0.0
    y = 1.0 * (a == "b") + 2.0 * m + np.random.default_rng(9).normal(0, 1, n)
    return pd.DataFrame({"A": a, "M": m, "Y": y})


def _healthy(seed=0, n=600):
    r = np.random.default_rng(seed)
    a = np.where(r.random(n) < 0.5, "a", "b")
    m = (a == "b") + r.normal(0, 1, n)
    return pd.DataFrame({"A": a, "M": m, "Y": 1.0 * (a == "b") + 2.0 * m + r.normal(0, 1, n)})


def _unanswerable_count(df, n_boot, seed):
    """Recount, outside the library, how many resamples lose both odd rows of group b
    (the only rows that keep M from being determined by A in group b)."""
    rng = np.random.default_rng(seed)
    odd = set(np.flatnonzero((df.A == "b").to_numpy() & (df.M == 0.0).to_numpy()))
    ref = (df.A == "a").to_numpy()
    alt = (df.A == "b").to_numpy()
    n = 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(df), size=len(df))
        if ref[idx].sum() < 2 or alt[idx].sum() < 2:
            continue
        n += not (set(idx.tolist()) & odd)
    return n


@pytest.mark.parametrize("seed", [0, 3])
def test_resamples_that_cannot_answer_are_counted_and_said(seed):
    """Re-audit: 0.667 [-0.82, 2.13] with notes [] although part of the 200 resamples
    were skipped."""
    df = _near_determined()
    res = scm_counterfactual_fairness(
        df, EDGES, "A", "Y", "a", "b", n_bootstrap=200, unfair_paths=[["A", "Y"]], random_state=seed
    )
    expected = _unanswerable_count(df, 200, seed)
    assert expected > 0
    said = [n for n in res.notes if "resamples" in n and "could not answer" in n]
    assert len(said) == 1, res.notes
    assert f"{expected} could not answer" in said[0]
    assert f"rests on {200 - expected} of 200 resamples" in said[0]
    assert res.mean_change_interval is not None
    json.dumps(res.to_dict(), allow_nan=False)


def test_control_healthy_data_keeps_its_interval_with_no_skip_note():
    res = scm_counterfactual_fairness(
        _healthy(), EDGES, "A", "Y", "a", "b", n_bootstrap=60, unfair_paths=[["A", "Y"]]
    )
    assert res.mean_change_interval is not None
    assert not [n for n in res.notes if "resamples" in n]
    # The direct arrow A -> Y carries 1.0 in the generating equations.
    assert res.mean_change == pytest.approx(1.0, abs=0.25)
