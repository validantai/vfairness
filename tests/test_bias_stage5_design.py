"""G-06: weights, clusters and post-stratification to a reference population.

Hajek rates with a cluster-robust linearised variance, Kish effective sizes,
raking to population margins (the platform's ``benchmarks`` shape) and the
disparity in the sample and in the served population side by side; the
disparity and representation modules and BiasDetector honour
``weight_column`` and ``cluster_column``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics import (
    design_difference,
    design_group_rates,
    design_wald_test,
    kish_effective_n,
    poststratified_disparity,
    rake,
)
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import (
    BiasDetector,
    analyze_statistical_disparities,
    detect_representation_bias,
)


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _clustered(n_people, gap, seed):
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B"], size=n_people)
    p = rng.beta(np.where(g == "B", 1 - 2 * gap, 1.0), np.where(g == "B", 1 + 2 * gap, 1.0))
    k = rng.integers(1, 20, size=n_people)
    return pd.DataFrame(
        {
            "person": np.repeat(np.arange(n_people), k),
            "group": np.repeat(g, k),
            "approved": (rng.random(k.sum()) < np.repeat(p, k)).astype(int),
        }
    )


def test_kish_effective_size_by_hand():
    assert kish_effective_n([1, 1, 2, 4]) == pytest.approx(64 / 22)
    assert kish_effective_n(np.ones(10)) == pytest.approx(10)
    assert kish_effective_n([]) == 0.0


def test_hajek_rate_and_cluster_robust_variance_by_hand():
    # Group A: clusters 0 (y 1, 1) and 1 (y 0); group B: clusters 2 (1, 0) and 3 (0).
    y = [1, 1, 0, 1, 0, 0]
    g = ["A", "A", "A", "B", "B", "B"]
    cl = [0, 0, 1, 2, 2, 3]
    w = [1, 1, 2, 1, 1, 1]
    est = design_group_rates(y, g, weights=w, clusters=cl)
    pa = (1 + 1) / 4
    pb = 1 / 3
    assert est["groups"]["A"]["rate"] == pytest.approx(pa)
    assert est["groups"]["B"]["rate"] == pytest.approx(pb)
    # influence values, summed within clusters
    ua = np.array([(1 - pa) * 2 / 4, -2 * pa / 4, 0, 0])
    ub = np.array([0, 0, ((1 - pb) + (0 - pb)) / 3, (0 - pb) / 3])
    # Each cluster total is scaled by the Bell-McCaffrey factor (G2-R2,
    # 2026-12-01): f^2 = S_c / (S_c (1 - 2 pi_c) + pi_c^2 S_g), with r = w / W_g,
    # pi_c the cluster's sum of r and S_c its sum of r^2. Group A: r = 1/4, 1/4,
    # 1/2, so pi = 1/2, 1/2 and S = 1/8, 1/4 of S_g = 3/8: f^2 = 4/3, 8/3.
    # Group B (equal weights): f^2 = 1 / (1 - pi) = 3, 3/2.
    fa2 = np.array([4 / 3, 8 / 3, 0, 0])
    fb2 = np.array([0, 0, 3, 3 / 2])
    assert est["covariance"][0][0] == pytest.approx(fa2 @ (ua * ua))
    assert est["covariance"][1][1] == pytest.approx(fb2 @ (ub * ub))
    assert est["covariance"][0][1] == pytest.approx(np.sqrt(fa2 * fb2) @ (ua * ub))
    assert est["n_clusters"] == 4 and est["df"] == 3
    assert est["groups"]["A"]["n_effective"] == pytest.approx(16 / 6)
    d = design_difference(est, "B", "A")
    assert d["value"] == pytest.approx(pb - pa)


def test_equal_weights_and_no_clusters_give_the_plain_rates():
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.3).astype(int)
    g = rng.choice(["A", "B"], size=400)
    est = design_group_rates(y, g)
    for lab in ("A", "B"):
        m = g == lab
        p = y[m].mean()
        assert est["groups"][lab]["rate"] == pytest.approx(p)
        n = m.sum()
        assert est["covariance"][0 if lab == "A" else 1][0 if lab == "A" else 1] == pytest.approx(
            p * (1 - p) / (n - 1) * 400 / 399 * (n - 1) / n, rel=0.02
        )
        assert est["groups"][lab]["design_effect"] == pytest.approx(1.0, abs=0.01)


def test_clustered_nulls_hold_the_level_only_with_the_clusters():
    design = rows = 0
    for seed in range(60):
        df = _clustered(150, 0.0, 10 + seed)
        est = design_group_rates(df.approved, df.group, clusters=df.person)
        design += int(design_wald_test(est, "A")["pvalue"] < 0.05)
        naive = design_group_rates(df.approved, df.group)
        rows += int(design_wald_test(naive, "A")["pvalue"] < 0.05)
    assert design <= 8
    assert rows >= 15


def test_weights_undo_unequal_sampling():
    rng = np.random.default_rng(2)
    big = 40000
    age = np.where(rng.random(big) < 0.3, "young", "old")
    grp = np.where(rng.random(big) < 0.5, "A", "B")
    y = (rng.random(big) < np.where((age == "old") & (grp == "B"), 0.3, 0.5)).astype(int)
    incl = np.where(age == "young", 0.8, 0.2)
    take = rng.random(big) < incl
    est = design_group_rates(y[take], grp[take], weights=1 / incl[take])
    gap = design_difference(est, "B", "A")
    assert gap["value"] == pytest.approx(-0.14, abs=0.03)
    assert gap["ci"][0] <= -0.14 <= gap["ci"][1]
    plain = design_difference(design_group_rates(y[take], grp[take]), "B", "A")
    assert abs(plain["value"] + 0.14) > 0.05


def test_raking_matches_two_margins_and_lists_what_it_cannot_place():
    rng = np.random.default_rng(3)
    n = 2000
    df = pd.DataFrame(
        {
            "age": rng.choice(["Young", "old"], size=n, p=[0.8, 0.2]),
            "region": rng.choice(["n", "s", "x"], size=n, p=[0.5, 0.45, 0.05]),
        }
    )
    margins = {"age": {"young": 0.3, "OLD": 0.7}, "region": {"n": 40, "s": 60}}
    out = rake(df, margins)
    assert out["status"] == "raked" and out["converged"]
    w = out["weights"]
    assert out["unmatched_values"]["region"] == ["x"]
    assert out["rows_left_out"] == int((df.region == "x").sum())
    assert np.all(w[(df.region == "x").to_numpy()] == 0)
    share = lambda c, v: w[(df[c].str.lower() == v).to_numpy()].sum() / w.sum()  # noqa: E731
    assert share("age", "old") == pytest.approx(0.7, abs=1e-6)
    assert share("region", "s") == pytest.approx(0.6, abs=1e-6)
    assert out["margins_used"]["region"] == {"n": 0.4, "s": 0.6}
    assert out["kish_n_effective"] < out["rows_used"]
    absent = rake(df, {"age": {"young": 0.5, "old": 0.3, "middle": 0.2}})
    assert absent["status"] == "could_not_check" and "middle" in absent["reason"]
    with pytest.raises(ConfigurationError):
        rake(df, {"nope": {"a": 1}})


def test_poststratified_disparity_recovers_the_population_gap():
    rng = np.random.default_rng(4)
    n = 4000
    age = np.where(rng.random(n) < 0.8, "young", "old")
    grp = np.where(rng.random(n) < 0.5, "A", "B")
    p = np.where(age == "young", 0.5, np.where(grp == "B", 0.3, 0.6))
    df = pd.DataFrame({"age": age, "group": grp, "approved": (rng.random(n) < p).astype(int)})
    out = poststratified_disparity(
        df, "approved", "group", {"age": {"young": 0.3, "old": 0.7}}, n_bootstrap=200
    )
    assert out["status"] == "measured"
    assert out["reference_group"] == "A" and out["direction_basis"].startswith("assumed")
    pop = out["population"]["comparisons"][0]
    samp = out["sample"]["comparisons"][0]
    assert pop["ci"][0] <= -0.21 <= pop["ci"][1]
    assert not (samp["ci"][0] <= -0.21 <= samp["ci"][1])
    assert out["shift"][0]["change"] < -0.1
    assert out["raking"]["kish_n_effective"] < n


def test_poststratification_with_clusters_and_refusals():
    df = _clustered(200, 0.1, 5)
    df["band"] = np.where(df.person % 3 == 0, "a", "b")
    out = poststratified_disparity(
        df,
        "approved",
        "group",
        {"band": {"a": 0.5, "b": 0.5}},
        cluster_column="person",
        reference_group="A",
        n_bootstrap=150,
    )
    assert out["status"] == "measured"
    assert "clusters" in out["interval_method"]
    three = df.assign(approved=df.approved + (df.person % 7 == 0))
    assert (
        poststratified_disparity(three, "approved", "group", {"band": {"a": 1}}, n_bootstrap=100)[
            "status"
        ]
        == "could_not_check"
    )
    with pytest.raises(ConfigurationError):
        poststratified_disparity(df, "approved", "group", {"band": {"a": 1}}, strata=["zzz"])


def test_bias_detector_reads_disparities_under_the_declared_clusters():
    df = _clustered(300, 0.1, 6)
    rows = _quiet(
        lambda: BiasDetector(
            df, ["group"], prediction_column="approved", feature_columns=[]
        ).analyze_disparities(include_intersectional=False)
    )
    clus = _quiet(
        lambda: BiasDetector(
            df,
            ["group"],
            prediction_column="approved",
            feature_columns=[],
            cluster_column="person",
        ).analyze_disparities(include_intersectional=False)
    )
    r = next(x for x in clus if x.feature == "approved")
    assert r.design["applied"] and r.design["cluster_column"] == "person"
    assert r.design["n_clusters"] == 300
    assert "Korn and Graubard" in r.test_name
    assert r.pvalue > r.design["rows"]["pvalue"]
    for g in r.group_statistics.values():
        assert g["design_effect"] > 2
        assert g["n_effective_design"] < g["n"]
    assert r.to_dict()["design"]["applied"] is True
    lo, hi = r.confidence_interval
    plain = next(x for x in rows if x.feature == "approved")
    assert (hi - lo) > 1.5 * (plain.confidence_interval[1] - plain.confidence_interval[0])
    assert plain.design is None


def test_weights_change_the_disparity_rates_and_design_columns_are_never_tested():
    rng = np.random.default_rng(7)
    n = 3000
    grp = rng.choice(["A", "B"], size=n)
    y = (rng.random(n) < np.where(grp == "B", 0.35, 0.5)).astype(int)
    w = np.where(grp == "B", 3.0, 1.0)
    df = pd.DataFrame({"group": grp, "approved": y, "w": w, "branch": rng.integers(0, 60, n)})
    res = _quiet(
        lambda: analyze_statistical_disparities(
            df, ["group"], significance_level=0.05, weight_column="w", cluster_column="branch"
        )
    )
    assert {r.feature for r in res} <= {"approved"}
    r = next(x for x in res if x.feature == "approved")
    assert r.group_statistics["B"]["weight_total"] == pytest.approx(3 * (grp == "B").sum())
    assert r.group_statistics["B"]["n_effective"] == pytest.approx((grp == "B").sum())
    with pytest.raises(ConfigurationError):
        analyze_statistical_disparities(df, ["group"], weight_column="nope")
    with pytest.raises(ConfigurationError):
        BiasDetector(df, ["group"], prediction_column="approved", weight_column="group")


def test_representation_is_read_on_the_weighted_rows():
    rng = np.random.default_rng(8)
    n = 2000
    sex = rng.choice(["F", "M"], size=n, p=[0.2, 0.8])
    w = np.where(sex == "F", 4.0, 1.0)  # F sampled at a quarter of M's rate
    df = pd.DataFrame({"sex": sex, "w": w})
    bench = {"sex": {"F": 0.5, "M": 0.5}}
    plain = _quiet(lambda: detect_representation_bias(df, ["sex"], benchmarks=bench))[0]
    weighted = _quiet(
        lambda: detect_representation_bias(df, ["sex"], benchmarks=bench, weight_column="w")
    )[0]
    assert plain.underrepresented_groups
    assert weighted.group_distributions["F"] == pytest.approx(0.5, abs=0.03)
    assert not weighted.underrepresented_groups
    assert weighted.design["rows"]["severity"] == plain.severity.value
    assert weighted.to_dict()["design"]["applied"] is True
    assert plain.design is None


def test_pulse_reads_the_declared_design_beside_unchanged_rows():
    from vfairness.operations.pulse import run_pulse

    df = _clustered(250, 0.1, 9)
    df = df.rename(columns={"approved": "prediction"})
    base = _quiet(lambda: run_pulse(df, {"protected_attributes": ["group"]}))
    with_design = _quiet(
        lambda: run_pulse(df, {"protected_attributes": ["group"], "cluster_column": "person"})
    )
    row0 = next(r for r in base["data"]["perVariable"] if r["attribute"] == "group")
    row1 = next(r for r in with_design["data"]["perVariable"] if r["attribute"] == "group")
    assert "design" not in row0
    block = row1["design"]
    assert block["available"] and block["nClusters"] == 250
    assert block["gap"] == pytest.approx(row0["gap"], abs=1e-9)
    assert (block["ciHigh"] - block["ciLow"]) > (row0["ciHigh"] - row0["ciLow"])
    for k in ("gap", "ciLow", "ciHigh", "tone", "significant"):
        assert row1[k] == row0[k]
    missing = _quiet(
        lambda: run_pulse(df, {"protected_attributes": ["group"], "weight_column": "nope"})
    )
    r = next(r for r in missing["data"]["perVariable"] if r["attribute"] == "group")
    assert r["design"]["available"] is False


def test_the_wald_f_needs_more_clusters_than_groups():
    est = design_group_rates([1, 0, 1, 0], ["A", "B", "C", "A"], clusters=[0, 1, 1, 0])
    t = design_wald_test(est, "A")
    assert t["pvalue"] is None and "too few clusters" in t["test"]
    # One cluster: no variance, written as None (not a bare NaN) with the reason.
    one = design_group_rates([1, 0], ["A", "A"], clusters=[0, 0])
    assert one["covariance"][0][0] is None and "one cluster" in one["variance_reason"]


def test_every_bootstrap_draw_is_raked_again():
    # Raked on the age-by-group cell, each group's age mix is fixed by the
    # margins, and the outcome is age itself: every re-raked draw gives each
    # group a rate of exactly 0.7, so the population interval has no width.
    rng = np.random.default_rng(11)
    n = 1500
    age = np.where(rng.random(n) < 0.6, "young", "old")
    grp = np.where(rng.random(n) < 0.5, "A", "B")
    df = pd.DataFrame({"group": grp, "cell": [f"{g}_{a}" for g, a in zip(grp, age)]})
    df["approved"] = (age == "old").astype(int)
    margins = {"cell": {"A_old": 0.35, "A_young": 0.15, "B_old": 0.35, "B_young": 0.15}}
    out = poststratified_disparity(df, "approved", "group", margins, n_bootstrap=100)
    for g in ("A", "B"):
        lo, hi = out["population"]["groups"][g]["interval"]
        assert lo == pytest.approx(0.7, abs=1e-6) and hi == pytest.approx(0.7, abs=1e-6)
    assert out["sample"]["groups"]["A"]["rate"] == pytest.approx((age[grp == "A"] == "old").mean())


def test_raking_on_the_compared_attribute_alone_leaves_its_rates():
    rng = np.random.default_rng(12)
    n = 2000
    grp = rng.choice(["A", "B"], size=n, p=[0.8, 0.2])
    df = pd.DataFrame({"group": grp, "approved": (rng.random(n) < 0.4).astype(int)})
    out = poststratified_disparity(
        df, "approved", "group", {"group": {"A": 0.5, "B": 0.5}}, n_bootstrap=100
    )
    for g in ("A", "B"):
        assert out["population"]["groups"][g]["rate"] == pytest.approx(
            out["sample"]["groups"][g]["rate"]
        )
    assert out["shift"][0]["change"] == pytest.approx(0.0, abs=1e-12)


def test_design_columns_are_not_screened_as_proxies():
    rng = np.random.default_rng(13)
    n = 2000
    g = rng.choice(["A", "B"], n)
    df = pd.DataFrame(
        {
            "group": g,
            "approved": rng.integers(0, 2, n),
            "w": np.where(g == "B", 3.0, 1.0) + rng.normal(0, 0.01, n),
        }
    )
    plain = _quiet(lambda: BiasDetector(df, ["group"], prediction_column="approved"))
    assert "w" in [p.feature for p in _quiet(plain.identify_proxies)]
    d = _quiet(lambda: BiasDetector(df, ["group"], prediction_column="approved", weight_column="w"))
    assert "w" not in [p.feature for p in _quiet(d.identify_proxies)]
