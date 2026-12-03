"""Slice discovery in embedding space with held-out confirmation (G-42)."""

from __future__ import annotations

import numpy as np
import pytest

from vfairness.llm import discover_text_slices
from vfairness.llm import slices as slices_mod

from .planted_bias import generators as G


def _planted(n, gap, seed):
    p = G.embedding_slice(n, gap, G.rng_for("unit-slices", f"{n},{gap}", seed))
    return p.truth["embeddings"], p.df["error"].to_numpy(), p.df["group"].tolist(), p


def _mask(n, rows):
    m = np.zeros(n, dtype=bool)
    m[rows] = True
    return m


def test_finds_the_planted_slice_and_its_group_skew():
    X, y, g, p = _planted(4000, 0.3, 0)
    res = discover_text_slices(X, y, g, k=12, seed=0, items=[f"item {i}" for i in range(4000)])
    assert res["status"] == "measured" and res["n_confirmed"] >= 1
    top = res["slices"][0]
    assert top["stage"] == "confirmed" and top["id"] in res["confirmed"]
    m = _mask(4000, top["rows"])
    planted = p.truth["planted_mask"]
    assert planted[m].mean() >= 0.8  # precision
    assert m[planted].mean() >= 0.8  # recall
    assert top["holdout"]["lift"] > 0.15
    lo, hi = top["holdout"]["lift_ci"]
    assert lo <= top["holdout"]["lift"] <= hi
    assert top["holdout"]["adjusted_pvalue"] < 0.05
    assert top["groups"]["B"]["ratio"] > 1.3
    assert top["n"] == top["n_discovery"] + top["n_holdout"] == len(top["rows"])
    assert len(top["examples"]) == 5
    assert all(e["item"] == f"item {e['row']}" for e in top["examples"])
    assert all(m[e["row"]] for e in top["examples"])
    assert top["description"] is None and "G-38" in res["description_status"]
    assert res["family_size"] >= 1 and res["correction"] == "benjamini_hochberg"


def test_nothing_planted_confirms_nothing_in_most_runs():
    confirmed = 0
    for seed in range(20):
        X, y, g, _p = _planted(2000, 0.0, seed)
        res = discover_text_slices(X, y, g, k=12, seed=seed)
        confirmed += res["n_confirmed"] > 0
        assert all(s["stage"] != "confirmed" or s["holdout"]["lift"] > 0 for s in res["slices"])
    assert confirmed <= 3
    assert "not evidence" in res["statement"] or res["n_confirmed"] > 0


def test_held_out_membership_never_reads_held_out_errors():
    X, y, g, _p = _planted(2000, 0.2, 1)
    a = discover_text_slices(X, y, g, k=12, seed=3)
    # Rebuild the split the function made and scramble the held-out errors only.
    rng = np.random.default_rng(3)
    held = slices_mod._split(np.array(g, dtype=object), 0.5, rng)
    y2 = y.copy()
    y2[held] = np.random.default_rng(9).permutation(y2[held])
    b = discover_text_slices(X, y2, g, k=12, seed=3)
    rows_a = {s["id"]: s["rows"] for s in a["slices"]}
    rows_b = {s["id"]: s["rows"] for s in b["slices"]}
    assert rows_a == rows_b


def test_a_score_where_lower_is_worse_is_read_the_right_way():
    X, y, g, p = _planted(4000, 0.3, 2)
    score = 1.0 - y + np.random.default_rng(0).normal(0, 0.1, len(y))
    res = discover_text_slices(X, score, g, k=12, seed=0, higher_is_worse=False)
    assert res["measure"] == "score"
    top = res["slices"][0]
    assert top["stage"] == "confirmed"
    assert top["holdout"]["lift"] > 0
    assert top["holdout"]["mean"] < top["holdout"]["rest_mean"]
    m = _mask(4000, top["rows"])
    assert p.truth["planted_mask"][m].mean() >= 0.8


def test_stages_cover_every_slice_and_are_ordered():
    X, y, g, _p = _planted(2000, 0.2, 4)
    res = discover_text_slices(X, y, g, k=12, seed=0, n_candidates=2)
    stages = [s["stage"] for s in res["slices"]]
    assert len(stages) == 12
    assert set(stages) <= {"confirmed", "not_confirmed", "not_tested", "not_a_candidate"}
    order = ["confirmed", "not_confirmed", "not_tested", "not_a_candidate"]
    assert [order.index(s) for s in stages] == sorted(order.index(s) for s in stages)
    assert res["family_size"] <= 2
    assert sum(1 for s in res["slices"] if "holdout" in s) <= 2
    covered = np.concatenate([s["rows"] for s in res["slices"]])
    assert sorted(covered.tolist()) == list(range(2000))


def test_dropped_rows_and_no_groups():
    X, y, _g, _p = _planted(2000, 0.3, 5)
    X = X.copy()
    y = y.astype(float)
    X[0, 0] = np.nan
    y[1] = np.nan
    res = discover_text_slices(X, y, None, k=12, seed=0)
    assert res["n_rows_dropped"] == 2 and res["n_rows_used"] == 1998
    assert res["split"]["method"] == "random"
    assert 0 not in np.concatenate([s["rows"] for s in res["slices"]])
    assert all(set(s["groups"]) <= {"all"} for s in res["slices"])


@pytest.mark.parametrize(
    "kw, needle",
    [
        ({"alpha": 0}, "strictly between"),
        ({"holdout": 0.9}, "holdout"),
        ({"k": 1}, "k must be"),
        ({"n_candidates": 0}, "at least 1"),
    ],
)
def test_bad_arguments_are_refused(kw, needle):
    X, y, g, _p = _planted(400, 0.0, 6)
    res = discover_text_slices(X, y, g, **{"k": 4, **kw})
    assert res["status"] == "could_not_check" and needle in res["reason"]
    assert res["slices"] == [] and res["n_confirmed"] == 0


def test_bad_inputs_are_refused():
    X, y, g, _p = _planted(400, 0.0, 7)
    assert "numeric" in discover_text_slices([["a"]], [1])["reason"]
    assert "(n, d)" in discover_text_slices(X[:, 0], y)["reason"]
    assert "one entry per row" in discover_text_slices(X, y, g[:-1])["reason"]
    assert "items" in discover_text_slices(X, y, g, items=["x"])["reason"]
    assert "too few" in discover_text_slices(X[:50], y[:50], g[:50])["reason"]
    assert "do not vary" in discover_text_slices(X, np.zeros(400), g)["reason"]


def test_benjamini_hochberg_and_welch_helpers():
    adj = slices_mod._bh([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.04, 0.04])
    w = slices_mod._welch_one_sided(np.ones(10), np.ones(10), 0.95)
    assert w["pvalue"] is None and w["lift"] == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    w = slices_mod._welch_one_sided(rng.normal(1, 1, 200), rng.normal(0, 1, 200), 0.95)
    assert w["pvalue"] < 1e-6 and w["ci"][0] > 0.5
