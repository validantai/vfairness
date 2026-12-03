"""G-04: small groups are disclosed, then estimated by partial pooling.

Disclosure: an intersectional cell below ``min_group_size`` leaves the test but
not the record, and representation gates each group rather than the
attribute's total. Estimation: ``pooled_group_rates`` returns the raw and the
pooled rate side by side, with intervals that keep their coverage.
"""

from __future__ import annotations

import builtins
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics.small_groups import (
    POOLED_ESTIMATE_USE,
    intersection_cell_counts,
    pooled_group_rates,
)
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import (
    analyze_statistical_disparities,
    detect_representation_bias,
)


def _intersection_frame(seed: int = 0, n: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "sex": rng.choice(["F", "M"], n),
            "race": rng.choice(["A", "B", "C"], n, p=[0.6, 0.39, 0.01]),
            "approved": rng.integers(0, 2, n),
        }
    )


# --- disclosure: statistical.py -------------------------------------------------


def test_intersection_cells_below_minimum_are_disclosed_with_counts():
    df = _intersection_frame()
    ledger: list = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        analyze_statistical_disparities(
            df, ["sex", "race"], ["approved"], include_quality_analysis=False, test_ledger=ledger
        )
    row = next(r for r in ledger if r["subject"].startswith("Intersection"))
    cells = {c["cell"]: c for c in row["excluded_cells"]}
    truth = df.groupby(["sex", "race"]).size()
    assert set(cells) == {"F_C", "M_C"}
    for cell in cells.values():
        sex, race = cell["levels"]["sex"], cell["levels"]["race"]
        assert cell["n"] == int(truth.loc[(sex, race)])
        assert cell["n"] < 30
        assert "not tested" in cell["reason"]
    texts = " ".join(str(w.message) for w in caught)
    assert "Intersection(sex, race)" in texts and "M_C" in texts


def test_intersection_result_carries_excluded_cells():
    # A real gap among the big cells, so the intersectional result is returned.
    df = _intersection_frame(seed=1, n=4000)
    rng = np.random.default_rng(2)
    df["approved"] = (rng.random(len(df)) < np.where(df["sex"] == "F", 0.3, 0.6)).astype(int)
    res = analyze_statistical_disparities(
        df, ["sex", "race"], ["approved"], include_quality_analysis=False
    )
    inter = [r for r in res if r.protected_attribute.startswith("Intersection")]
    assert inter, "the planted gap should be found across the cells"
    assert {c["cell"] for c in inter[0].excluded_cells} == {"F_C", "M_C"}
    assert inter[0].to_dict()["excluded_cells"] == inter[0].excluded_cells
    marginal = [r for r in res if r.protected_attribute == "sex"]
    assert marginal and marginal[0].excluded_cells is None


def test_no_cell_excluded_gives_an_empty_list_not_none():
    rng = np.random.default_rng(3)
    n = 1200
    df = pd.DataFrame(
        {
            "sex": rng.choice(["F", "M"], n),
            "race": rng.choice(["A", "B"], n),
            "approved": rng.integers(0, 2, n),
        }
    )
    ledger: list = []
    analyze_statistical_disparities(
        df, ["sex", "race"], ["approved"], include_quality_analysis=False, test_ledger=ledger
    )
    row = next(r for r in ledger if r["subject"].startswith("Intersection"))
    assert row["excluded_cells"] == []


# --- disclosure: representation.py ---------------------------------------------


def _rep_frame() -> pd.DataFrame:
    return pd.DataFrame({"race": ["White"] * 600 + ["Black"] * 398 + ["Other"] * 1 + ["Asian"] * 1})


def test_one_row_group_expected_to_be_tiny_is_flagged_not_graded():
    # Benchmark expects 3 rows of 'Other'; 1 is observed. Graded alone that is
    # a ratio of 0.33, CRITICAL; on 3 expected rows it is noise either way.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = detect_representation_bias(
            _rep_frame(),
            ["race"],
            benchmarks={"race": {"White": 0.6, "Black": 0.396, "Other": 0.003, "Asian": 0.001}},
        )[0]
    flagged = {g["group"]: g for g in res.groups_below_minimum}
    assert set(flagged) == {"other", "asian"}
    assert flagged["other"]["count"] == 1
    assert flagged["other"]["expected_count"] == pytest.approx(3.0)
    lo, hi = flagged["other"]["share_ci"]
    assert lo < 0.001 < hi
    assert all(g["group"] not in flagged for g in res.underrepresented_groups)
    assert res.severity.value == "adequate"
    assert any("too small to grade" in str(w.message) for w in caught)
    assert res.to_dict()["groups_below_minimum"] == res.groups_below_minimum


def test_one_row_group_where_many_are_expected_is_still_graded():
    # Benchmark expects 130 rows of 'Other'; 1 observed is a measured shortfall.
    res = detect_representation_bias(
        _rep_frame(),
        ["race"],
        benchmarks={"race": {"White": 0.5, "Black": 0.3, "Other": 0.13, "Asian": 0.07}},
    )[0]
    assert {g["group"] for g in res.underrepresented_groups} >= {"other", "asian"}
    assert res.groups_below_minimum == []
    assert res.severity.value == "critical"


def test_without_benchmark_small_groups_are_listed():
    res = detect_representation_bias(_rep_frame(), ["race"])[0]
    assert {g["group"] for g in res.groups_below_minimum} == {"other", "asian"}
    assert all(g["expected_count"] is None for g in res.groups_below_minimum)


# --- estimation: pooled_group_rates --------------------------------------------


def _counts(seed: int, n=(300, 200, 100, 40, 15, 8, 5, 3), a=4.0, b=6.0):
    rng = np.random.default_rng(seed)
    n = np.asarray(n)
    p = rng.beta(a, b, size=len(n))
    k = rng.binomial(n, p)
    return {f"g{i}": (int(k[i]), int(n[i])) for i in range(len(n))}, p


def test_raw_and_pooled_side_by_side_and_shrinkage_falls_with_n():
    counts, _p = _counts(0)
    res = pooled_group_rates(counts, min_group_size=30)
    assert res["status"] == "measured"
    assert res["use"] == POOLED_ESTIMATE_USE
    cells = sorted(res["cells"], key=lambda c: c["n"])
    for c in cells:
        assert c["raw_rate"] == pytest.approx(c["events"] / c["n"])
        lo, hi = c["raw_interval"]
        assert lo <= c["raw_rate"] <= hi
        plo, phi = c["pooled_interval"]
        assert plo <= c["pooled_rate"] <= phi
        assert 0.0 < c["shrinkage_weight"] < 1.0
        assert c["below_minimum"] == (c["n"] < 30)
        # The pooled rate lies between the raw rate and the prior mean (up to
        # the mixing over the prior's own posterior, which can move it a hair).
        mean = res["priors"][0]["mean"]
        assert (
            min(c["raw_rate"], mean) - 0.01 <= c["pooled_rate"] <= max(c["raw_rate"], mean) + 0.01
        )
    weights = [c["shrinkage_weight"] for c in cells]
    assert all(w1 >= w2 - 1e-12 for w1, w2 in zip(weights, weights[1:]))


@pytest.mark.parametrize("concentration", [0.5, 1.0, 4.0])
def test_fixed_prior_matches_aif360_smoothed_base_rate(concentration):
    sk = pytest.importorskip("aif360.sklearn.metrics")
    rng = np.random.default_rng(5)
    g = rng.choice(["a", "b", "c", "d"], 400, p=[0.5, 0.3, 0.15, 0.05])
    y = (rng.random(400) < 0.4).astype(int)
    for lab in "abcd":  # AIF360 counts the classes present per group
        assert len(set(y[g == lab])) == 2
    counts = {lab: (int(y[g == lab].sum()), int((g == lab).sum())) for lab in "abcd"}
    res = pooled_group_rates(counts, prior=(concentration / 2, concentration / 2))
    for c in res["cells"]:
        want = sk.smoothed_base_rate(y[g == c["cell"]], concentration=concentration)
        assert c["pooled_rate"] == pytest.approx(want, rel=1e-12)


def test_pooled_intervals_cover_the_true_rate_of_small_cells():
    # A compact version of the planted-bias run (tests/planted_bias, case
    # small_groups): 60 data sets of eight cells, rates drawn from Beta(4, 6).
    hit = total = 0
    for seed in range(60):
        counts, p = _counts(100 + seed)
        res = pooled_group_rates(counts)
        for i, c in enumerate(res["cells"]):
            if c["n"] < 30:
                lo, hi = c["pooled_interval"]
                hit += int(lo <= p[i] <= hi)
                total += 1
    coverage = hit / total
    # 240 small cells: a 95% interval's coverage measured on them lies above
    # 0.88 unless it is below nominal by more than Monte Carlo error.
    assert coverage >= 0.88, coverage


def test_one_prior_per_depth_and_a_borrowed_one_for_a_thin_depth():
    cells = [
        {"cell": "a", "depth": 1, "events": 40, "n": 100},
        {"cell": "b", "depth": 1, "events": 55, "n": 100},
        {"cell": "c", "depth": 1, "events": 30, "n": 90},
        {"cell": "a+x", "depth": 2, "events": 3, "n": 9},
        {"cell": "b+x", "depth": 2, "events": 6, "n": 11},
    ]
    res = pooled_group_rates(cells)
    by_depth = {p["depth"]: p for p in res["priors"]}
    assert set(by_depth) == {1, 2}
    assert by_depth[1]["borrowed"] is False
    assert by_depth[2]["borrowed"] is True
    one = pooled_group_rates(cells, depth_prior=False)
    assert [p["depth"] for p in one["priors"]] == ["all"]


def test_too_few_cells_is_could_not_check():
    res = pooled_group_rates({"a": (3, 10), "b": (5, 12)})
    assert res["status"] == "could_not_check"
    assert "at least 3 cells" in res["reason"]
    assert all(c["pooled_rate"] is None for c in res["cells"])
    assert res["cells"][0]["raw_rate"] == pytest.approx(0.3)


@pytest.mark.parametrize(
    "bad",
    [{"a": (5, 3)}, {"a": (-1, 3)}, {"a": ("x", 3)}, "not counts"],
)
def test_invalid_counts_raise(bad):
    with pytest.raises(ConfigurationError):
        pooled_group_rates(bad)


def test_unknown_method_and_bad_prior_raise():
    counts, _ = _counts(1)
    with pytest.raises(ConfigurationError):
        pooled_group_rates(counts, method="mrp")
    with pytest.raises(ConfigurationError):
        pooled_group_rates(counts, prior=(0.0, 1.0))


def test_identical_cells_are_pooled_to_the_common_rate():
    counts = {f"g{i}": (n // 2, n) for i, n in enumerate([400, 300, 200, 10, 4, 2])}
    res = pooled_group_rates(counts)
    for c in res["cells"]:
        assert c["pooled_rate"] == pytest.approx(0.5, abs=0.02)
        lo, hi = c["pooled_interval"]
        assert lo < 0.5 < hi


# --- cell counts and Route B ---------------------------------------------------


def test_intersection_cell_counts_match_groupby():
    df = _intersection_frame(seed=4)
    out = intersection_cell_counts(df, "approved", ["sex", "race"])
    assert out["status"] == "measured"
    assert out["direction_basis"] == "assumed: 1 is favourable"
    pairs = [c for c in out["cells"] if c["depth"] == 2]
    truth = df.groupby(["sex", "race"])["approved"].agg(["sum", "size"])
    assert len(pairs) == len(truth)
    for c in pairs:
        row = truth.loc[(c["levels"]["sex"], c["levels"]["race"])]
        assert (c["events"], c["n"]) == (int(row["sum"]), int(row["size"]))
    singles = [c for c in out["cells"] if c["depth"] == 1]
    assert len(singles) == 2 + 3


def test_intersection_cell_counts_refuses_an_undeclared_text_outcome():
    df = _intersection_frame()
    df["approved"] = np.where(df["approved"] == 1, "yes", "no")
    out = intersection_cell_counts(df, "approved", ["sex"])
    assert out["status"] == "could_not_check"
    declared = intersection_cell_counts(df, "approved", ["sex"], favourable_value="yes")
    assert declared["status"] == "measured" and declared["direction_basis"] == "declared"


def _maihda_cells(seed: int = 1):
    rng = np.random.default_rng(seed)
    n = 3000
    d = pd.DataFrame(
        {
            "a": rng.choice(["x", "y"], n),
            "b": rng.choice(["p", "q", "r"], n, p=[0.6, 0.3, 0.1]),
            "c": rng.choice(["u", "v", "w"], n, p=[0.7, 0.25, 0.05]),
        }
    )
    eta = -0.2 + 0.5 * (d.a == "y") - 0.4 * (d.b == "r") + 0.3 * (d.c == "w")
    d["y"] = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    cells = intersection_cell_counts(d, "y", ["a", "b", "c"])["cells"]
    return [c for c in cells if c["depth"] == 3]


def test_maihda_route_returns_main_effects_beside_the_pooled_rate():
    pytest.importorskip("statsmodels")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pooled_group_rates(_maihda_cells(), method="maihda")
    assert res["status"] == "measured", res["reason"]
    assert res["method"] == "maihda_logistic"
    assert res["model"]["attributes"] == ["a", "b", "c"]
    for c in res["cells"]:
        lo, hi = c["pooled_interval"]
        assert lo <= c["pooled_rate"] <= hi
        assert 0.0 < c["main_effects_rate"] < 1.0
        assert 0.0 <= c["shrinkage_weight"] <= 1.0
    small = min(res["cells"], key=lambda c: c["n"])
    big = max(res["cells"], key=lambda c: c["n"])
    assert small["shrinkage_weight"] > big["shrinkage_weight"]


def test_maihda_without_statsmodels_is_could_not_check(monkeypatch):
    real_import = builtins.__import__

    def _no_statsmodels(name, *args, **kwargs):
        if name.startswith("statsmodels"):
            raise ImportError("no statsmodels")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_statsmodels)
    res = pooled_group_rates(_maihda_cells(), method="maihda")
    assert res["status"] == "could_not_check"
    assert "statsmodels" in res["reason"]


def test_maihda_needs_named_levels():
    pytest.importorskip("statsmodels")
    counts, _ = _counts(2)
    res = pooled_group_rates(counts, method="maihda")
    assert res["status"] == "could_not_check"
    assert "level per attribute" in res["reason"]


# --- Pulse: context only -------------------------------------------------------


def test_pulse_attaches_pooled_estimates_to_small_groups_only():
    from vfairness.operations.pulse.orchestrator import _attach_pooled_estimates

    groups = [
        {"label": "a", "n": 400, "rate": 0.5, "tier": "reliable"},
        {"label": "b", "n": 300, "rate": 0.4, "tier": "reliable"},
        {"label": "c", "n": 120, "rate": 0.45, "tier": "reliable"},
        {"label": "d", "n": 12, "rate": 0.25, "tier": "underpowered"},
        {"label": "e", "n": 4, "rate": 0.0, "tier": "invalid"},
    ]
    row = {"attribute": "eth", "groups": [dict(g) for g in groups], "gap": 0.1, "significant": True}
    before = {k: v for k, v in row.items() if k != "groups"}
    _attach_pooled_estimates([row], None, pd.DataFrame(), ["eth"], np.array([0, 1]), 30)
    assert {k: row[k] for k in before} == before
    with_pool = {g["label"] for g in row["groups"] if "pooledEstimate" in g}
    assert with_pool == {"d", "e"}
    e = next(g for g in row["groups"] if g["label"] == "e")
    assert e["rate"] == 0.0  # the raw rate is untouched
    assert e["pooledEstimate"]["rate"] > 0.0
    assert e["pooledEstimate"]["rawRate"] == pytest.approx(0.0)
    assert row["pooledEstimates"]["use"] == POOLED_ESTIMATE_USE


def test_pulse_pooling_skips_non_binary_decisions():
    from vfairness.operations.pulse.orchestrator import _attach_pooled_estimates

    row = {"groups": [{"label": "d", "n": 5, "rate": 0.3, "tier": "invalid"}]}
    _attach_pooled_estimates([row], None, pd.DataFrame(), ["eth"], np.array([0.2, 0.7]), 30)
    assert "pooledEstimates" not in row
