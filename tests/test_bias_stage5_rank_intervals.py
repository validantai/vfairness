"""G-51: rank intervals and tie groups for a ranking of findings.

rank_intervals recomputes each finding's shortfall on resampled rows and
returns confidence sets for ranks (Mogstad et al. 2024) beside the bootstrap
rank percentiles (Goldstein and Spiegelhalter 1996). Pulse's verdict list gains
tie groups read from the intervals it already has, with nothing else changed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError
from vfairness.operations.pulse.orchestrator import _ranked_with_ties
from vfairness.preprocessing.bias_detection import BiasDetector, rank_intervals


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _frame(n, gaps, seed, share=0.2):
    rng = np.random.default_rng(seed)
    cols, findings = {}, []
    for j, g in enumerate(gaps):
        k = int(round(n * share))
        a = np.array(["B"] * k + ["A"] * (n - k), dtype=object)
        rng.shuffle(a)
        cols[f"a{j}"] = a
        cols[f"o{j}"] = (rng.random(n) < np.where(a == "B", 0.5 - g, 0.5)).astype(int)
        findings.append(
            {
                "id": f"f{j}",
                "attribute": f"a{j}",
                "outcome": f"o{j}",
                "group": "B",
                "reference": "A",
            }
        )
    theta = np.array([round(n * share) * g for g in gaps])
    truth = {
        f"f{j}": (int(1 + (theta > theta[j]).sum()), int((theta >= theta[j]).sum()))
        for j in range(len(gaps))
    }
    return pd.DataFrame(cols), findings, truth


def _by_id(out):
    return {f["id"]: f for f in out["findings"]}


def test_shortfall_and_difference_are_computed_by_hand():
    df = pd.DataFrame(
        {
            "a": ["A"] * 10 + ["B"] * 5 + ["A"] * 4 + ["B"] * 6,
            "y": [1] * 8 + [0] * 2 + [1] * 1 + [0] * 4 + [1] * 2 + [0] * 2 + [1] * 3 + [0] * 3,
            "c": ["X"] * 25,
        }
    )
    # A: 10 of 14 favourable; B: 4 of 11. Shortfall = (10/14 - 4/11) * 11.
    f = [
        {"id": "a", "attribute": "a", "outcome": "y", "group": "B", "reference": "A"},
        {"id": "c", "attribute": "a", "outcome": "y", "group": "A", "reference": "B"},
    ]
    out = rank_intervals(df, f, n_boot=200)
    est = {r["id"]: r["estimate"] for r in out["findings"]}
    assert est["a"] == pytest.approx((10 / 14 - 4 / 11) * 11)
    assert est["c"] == pytest.approx((4 / 11 - 10 / 14) * 14)
    out = rank_intervals(df, f, n_boot=200, measure="difference")
    assert _by_id(out)["a"]["estimate"] == pytest.approx(10 / 14 - 4 / 11)
    assert _by_id(out)["a"]["point_rank"] == 1


def test_well_separated_findings_get_single_ranks_and_their_own_tie_groups():
    df, f, truth = _frame(20000, [0.25, 0.12, 0.0], seed=1)
    out = rank_intervals(df, f, n_boot=400, seed=1)
    assert out["status"] == "measured"
    by = _by_id(out)
    assert [by[k]["rank_interval"] for k in ("f0", "f1", "f2")] == [[1, 1], [2, 2], [3, 3]]
    assert all(by[k]["stable"] for k in by)
    assert len(out["tie_groups"]) == 3
    assert by["f0"]["indistinguishable_from"] == []


def test_equal_shortfalls_stay_one_tie_group_with_every_rank_possible():
    df, f, truth = _frame(4000, [0.06] * 4, seed=2)
    out = rank_intervals(df, f, n_boot=400, seed=2)
    assert len(out["tie_groups"]) == 1
    assert all(r["rank_interval"] == [1, 4] for r in out["findings"])
    assert not any(r["stable"] for r in out["findings"])


def test_rank_intervals_cover_the_true_ranges_over_seeds():
    hits = total = 0
    all_hits = 0
    for seed in range(25):
        df, f, truth = _frame(3000, [0.12, 0.06, 0.06, 0.0], seed=100 + seed)
        out = rank_intervals(df, f, n_boot=300, seed=seed, method="simultaneous")
        ok_all = True
        for r in out["findings"]:
            lo, hi = truth[r["id"]]
            c = r["rank_interval"][0] <= lo and hi <= r["rank_interval"][1]
            hits += int(c)
            total += 1
            ok_all &= c
        all_hits += int(ok_all)
    assert hits / total >= 0.9
    assert all_hits >= 20  # 25 seeds at a 90% simultaneous level


def test_bootstrap_rank_percentiles_miss_tied_ranks_where_the_rank_sets_hold():
    pct = mog = total = 0
    for seed in range(15):
        df, f, truth = _frame(3000, [0.06] * 5, seed=300 + seed)
        out = rank_intervals(df, f, n_boot=300, seed=seed)
        for r in out["findings"]:
            lo, hi = truth[r["id"]]
            total += 1
            mog += int(r["rank_interval"][0] <= lo and hi <= r["rank_interval"][1])
            p = r["bootstrap_rank_percentiles"]
            pct += int(p[0] <= lo and hi <= p[1])
    assert mog / total >= 0.85
    assert pct / total < 0.6


def test_simultaneous_sets_are_at_least_as_wide_as_marginal_ones():
    df, f, _ = _frame(3000, [0.12, 0.08, 0.05, 0.02, 0.0], seed=7)
    m = _by_id(rank_intervals(df, f, n_boot=400, seed=3))
    s = rank_intervals(df, f, n_boot=400, seed=3, method="simultaneous")
    for r in s["findings"]:
        assert r["rank_interval"][0] <= m[r["id"]]["rank_interval"][0]
        assert r["rank_interval"][1] >= m[r["id"]]["rank_interval"][1]
    assert len(set(s["critical_values"].values())) == 1


def test_findings_from_the_disparity_analysis_are_accepted():
    df, _f, _t = _frame(6000, [0.20, 0.05, 0.10], seed=4)
    res = _quiet(
        lambda: BiasDetector(
            df, ["a0", "a1", "a2"], outcome_column="o0", feature_columns=[]
        ).analyze_disparities()
    )
    outcome = [r for r in res if str(getattr(r.disparity_type, "value", "")) == "outcome"]
    assert outcome
    out = rank_intervals(df, outcome, n_boot=200)
    rows = [r for r in out["findings"] if r["status"] == "measured"]
    assert all(r["outcome"] == "o0" for r in rows)
    assert {r["attribute"] for r in rows} <= {"a0", "a1", "a2"}
    dicts = rank_intervals(df, [r.to_dict() for r in outcome], n_boot=200)
    assert [r["estimate"] for r in dicts["findings"]] == [r["estimate"] for r in out["findings"]]


def test_clusters_are_resampled_whole_and_widen_the_intervals():
    rng = np.random.default_rng(5)
    n_cl, size = 300, 20
    cl = np.repeat(np.arange(n_cl), size)
    a = np.repeat(rng.choice(["A", "B"], size=n_cl, p=[0.7, 0.3]), size)
    rows = {"cl": cl, "a": a}
    findings = []
    for j, g in enumerate([0.15, 0.10, 0.05]):
        level = np.repeat(rng.random(n_cl) < np.where(a[::size] == "B", 0.5 - g, 0.5), size)
        rows[f"o{j}"] = level.astype(int)
        findings.append(
            {"id": f"f{j}", "attribute": "a", "outcome": f"o{j}", "group": "B", "reference": "A"}
        )
    df = pd.DataFrame(rows)
    plain = rank_intervals(df, findings, n_boot=300, seed=1)
    clus = rank_intervals(df, findings, n_boot=300, seed=1, cluster_column="cl")
    assert clus["n_clusters"] == n_cl
    width = lambda o: sum(r["estimate_ci"][1] - r["estimate_ci"][0] for r in o["findings"])  # noqa: E731
    assert width(clus) > 2 * width(plain)


def test_unmeasurable_findings_are_listed_and_two_are_needed():
    df, f, _ = _frame(1000, [0.1, 0.0], seed=6)
    bad = {"id": "x", "attribute": "nope", "outcome": "o0", "group": "B", "reference": "A"}
    out = rank_intervals(df, [*f, bad], n_boot=200)
    by = _by_id(out)
    assert by["x"]["status"] == "not_rankable" and "not a column" in by["x"]["reason"]
    assert out["status"] == "measured"
    out = rank_intervals(df, [f[0], bad], n_boot=200)
    assert out["status"] == "could_not_check"
    text = df.assign(o0=np.where(df.o0 == 1, "yes", "no"))
    out = rank_intervals(text, f, n_boot=200)
    assert _by_id(out)["f0"]["status"] == "not_rankable"
    f2 = [dict(f[0], favourable_value="yes"), f[1]]
    assert rank_intervals(text, f2, n_boot=200)["status"] == "measured"
    for kw in ({"method": "x"}, {"measure": "x"}, {"level": 0.3}, {"n_boot": 50}):
        with pytest.raises(ConfigurationError):
            rank_intervals(df, f, **kw)


def test_pulse_ties_chain_overlapping_intervals_and_leave_unplaced_rows_out():
    rows = [
        {"attribute": "a", "worstGroup": "x", "gap": 0.30, "tone": "critical",
         "significant": True, "ciLow": 0.22, "ciHigh": 0.38},
        {"attribute": "b", "worstGroup": "y", "gap": 0.25, "tone": "critical",
         "significant": True, "ciLow": 0.18, "ciHigh": 0.32},
        {"attribute": "c", "worstGroup": "z", "gap": 0.08, "tone": "warn",
         "significant": True, "ciLow": 0.02, "ciHigh": 0.14},
        {"attribute": "d", "worstGroup": "w", "gap": 0.05, "tone": "pass",
         "significant": False, "ciLow": None, "ciHigh": None},
    ]  # fmt: skip
    ranked, note = _ranked_with_ties(rows)
    assert [r["tieGroup"] for r in ranked] == [1, 1, 2, None]
    assert note["notPlaced"] == ["d"] and note["groups"] == 2
    for r, v in zip(ranked, rows):
        assert {k: r[k] for k in ("attribute", "worstGroup", "gap", "tone", "significant")} == {
            k: v[k] for k in ("attribute", "worstGroup", "gap", "tone", "significant")
        }


def test_pulse_verdict_carries_tie_groups_beside_the_unchanged_list():
    from vfairness.operations.pulse import run_pulse

    rng = np.random.default_rng(9)
    n = 3000
    df = pd.DataFrame(
        {
            "sex": rng.choice(["F", "M"], size=n),
            "region": rng.choice(["n", "s", "e"], size=n),
        }
    )
    p = np.where(df.sex == "F", 0.35, 0.55) - np.where(df.region == "s", 0.05, 0.0)
    df["prediction"] = (rng.random(n) < p).astype(int)
    out = _quiet(lambda: run_pulse(df, {"protected_attributes": ["sex", "region"]}))
    verdict = out["data"]["verdict"]
    assert verdict["ranked"]
    assert all("tieGroup" in r for r in verdict["ranked"])
    assert verdict["rankTies"]["method"].startswith("overlap")
    gaps = [r["gap"] for r in verdict["ranked"]]
    assert gaps == sorted(gaps, reverse=True)
