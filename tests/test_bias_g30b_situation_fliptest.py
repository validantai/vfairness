"""G-30b: situation testing and the quantile FlipTest (evaluation/vfairness_metrics/individual.py).

Each reading must find what it claims, stay quiet when nothing is there, say
why it could not read, and take the similarity space from what the user
declared. The planted-bias cases ``situation_testing`` and
``fliptest_quantile`` measure false alarms and power over many seeds.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics.individual import (
    FLIP_BATCH_ROWS,
    FLIP_MAX_ROWS,
    FLIP_PERMUTATIONS,
    NO_COMPARED_GROUP,
    NO_DECISIONS,
    NO_MODEL_ACCESS,
    NO_REFERENCE_GROUP,
    NO_SIMILARITY_FEATURES,
    TOO_FEW_ROWS,
    _neighbour_rates,
    _quantile_map,
    _stratified_sample,
    fliptest_quantile,
    situation_testing,
)
from vfairness.preprocessing.bias_detection import BiasDetector


def _frame(n: int, gap: float, seed: int, proxy: float = 0.8, groups=("A", "B")):
    """Decisions from two features; group B shifted on ``x`` and, with ``gap``, disfavoured."""
    rng = np.random.default_rng(seed)
    g = rng.choice(list(groups), n)
    x = rng.normal(size=n) + np.where(g == "B", -proxy, 0.0)
    z = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(1.2 * x + 0.5 * z - np.where(g == "B", gap, 0.0))))
    d = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"group": g, "x": x, "z": z, "decision": d})


# ── Situation testing ────────────────────────────────────────────────────


def test_neighbour_rates_count_k_of_each_group_by_hand():
    # Six pooled rows on a line; row 0 looks at rows 1..5 by distance, itself last.
    order = np.array([[1, 2, 3, 4, 5, 0]])
    is_own = np.array([True, True, False, True, False, False])
    fav = np.array([False, True, False, False, True, True])
    own, other = _neighbour_rates(order, is_own, fav, 2)
    # Own neighbours 1 and 3: one favourable. Other neighbours 2 and 4: rows 2, 4 -> 0 and 1.
    assert own[0] == pytest.approx(0.5)
    assert other[0] == pytest.approx(0.5)
    # A narrow first read must give the same answer as a full one.
    order_long = np.tile(np.arange(1, 40), (3, 1))
    order_long = np.column_stack([order_long, np.zeros(3, int)])
    is_own_long = np.zeros(40, bool)
    is_own_long[[1, 39]] = True  # the second own neighbour is far away
    fav_long = np.arange(40) % 2 == 1
    o, r = _neighbour_rates(order_long, is_own_long, fav_long, 2)
    assert o[0] == pytest.approx(1.0)  # rows 1 and 39 are both odd, both favourable
    assert r[0] == pytest.approx(0.5)  # rows 2 and 3


def test_every_row_of_a_disfavoured_group_is_flagged_when_its_twins_were_favoured():
    # Each B row sits next to an A row with the same x; A favoured, B not.
    x = np.repeat(np.arange(30, dtype=float), 2)
    g = np.tile(["A", "B"], 30)
    d = (g == "A").astype(int)
    df = pd.DataFrame({"group": g, "x": x})
    r = situation_testing(df, d, "group", k=2, min_rows=10, n_resamples=50)
    c = r["comparisons"][0]
    assert r["available"] and r["reference_group"] in ("A", "B")
    r = situation_testing(df, d, "group", reference_group="A", k=2, min_rows=10, n_resamples=50)
    c = r["comparisons"][0]
    assert c["group"] == "B" and c["n_unfavourable"] == 30
    assert c["mean_gap"] == pytest.approx(1.0)
    assert c["n_flagged"] == 30 and c["flagged_share"] == pytest.approx(1.0)
    assert c["reading"] == "worse_than_similar_reference"
    assert {f["index"] for f in c["flagged"]} == set(np.flatnonzero(g == "B"))
    assert all(f["rate_reference"] == pytest.approx(1.0) for f in c["flagged"])


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_proxy_without_a_gap_at_equal_features_stays_quiet(seed):
    # B is lower on x, so B is favoured less overall, but not at equal x and z.
    df = _frame(700, 0.0, seed)
    r = situation_testing(df, df["decision"], "group", reference_group="A", exclude=["decision"])
    c = r["comparisons"][0]
    assert c["reading"] == "not_shown", c["reason"]
    assert abs(c["gap_adjusted"]) < 0.06
    assert c["gap_interval"][0] <= 0.0 <= c["gap_interval"][1]


def test_a_gap_at_equal_features_is_found_and_the_right_group_named():
    df = _frame(900, 1.2, 4, groups=("A", "B", "C"))
    r = situation_testing(
        df, df["decision"], "group", reference_group="A", feature_columns=["x", "z"]
    )
    by = {c["group"]: c for c in r["comparisons"]}
    assert by["B"]["reading"] == "worse_than_similar_reference"
    assert by["B"]["gap_adjusted"] > 0.1
    assert by["B"]["flagged_share"] > by["B"]["null_flagged_share"]
    lo, hi = by["B"]["flagged_share_ci95"]
    assert lo <= by["B"]["flagged_share"] <= hi
    assert by["C"]["reading"] == "not_shown"
    assert r["reading"] == "worse_than_similar_reference"
    # The reverse comparison reads the opposite direction.
    rev = situation_testing(
        df[df["group"] != "C"],
        df.loc[df["group"] != "C", "decision"],
        "group",
        reference_group="B",
        feature_columns=["x", "z"],
    )
    assert rev["comparisons"][0]["reading"] == "better_than_similar_reference"


def test_only_rows_with_the_unfavourable_decision_are_flagged():
    df = _frame(900, 1.2, 4)
    r = situation_testing(
        df, df["decision"], "group", reference_group="A", feature_columns=["x", "z"]
    )
    c = r["comparisons"][0]
    assert c["n_flagged"] > 0
    assert all(df.loc[f["index"], "decision"] == 0 for f in c["flagged"])
    assert all(f["gap"] >= 0.3 - 1e-9 for f in c["flagged"])


@pytest.mark.parametrize("seed", [0, 1, 3])
def test_groups_that_barely_overlap_are_not_read(seed):
    # B sits far left of A, where A is sparse: B's nearest A rows are unlike B,
    # so the raw gap is large with nothing planted at equal x. The null absorbs
    # part of it; the rest is why the reading is withheld.
    rng = np.random.default_rng(seed)
    n = 600
    g = rng.choice(["A", "B"], n)
    x = np.where(g == "B", rng.normal(-2.5, 0.6, n), rng.normal(0, 1, n))
    d = (rng.random(n) < 1 / (1 + np.exp(-2.5 * (x + 2)))).astype(int)
    r = situation_testing(pd.DataFrame({"group": g, "x": x}), d, "group", reference_group="A")
    c = r["comparisons"][0]
    assert c["overlap"]["median_distance_ratio"] >= 2.0
    assert c["reading"] == "could_not_check" and "overlap too little" in c["reason"]
    assert c["null_mean_gap"] > 0.02
    assert c["gap_adjusted"] == pytest.approx(c["mean_gap"] - c["null_mean_gap"])


def test_moderate_overlap_is_read():
    df = _frame(700, 0.0, 2)
    r = situation_testing(df, df["decision"], "group", reference_group="A", exclude=["decision"])
    assert r["comparisons"][0]["overlap"]["median_distance_ratio"] < 2.0


def test_the_similarity_space_is_what_the_user_declared():
    df = _frame(400, 0.0, 5).assign(colour=lambda d: np.where(d["z"] > 0, "red", "blue"))
    leg = situation_testing(
        df,
        df["decision"],
        "group",
        legitimate_columns=["x"],
        feature_columns=["x", "z"],
        n_resamples=30,
    )
    assert leg["features_used"] == ["x"]
    assert leg["similarity_basis"] == "declared legitimate variables"
    feat = situation_testing(
        df, df["decision"], "group", feature_columns=["x", "z"], n_resamples=30
    )
    assert feat["features_used"] == ["x", "z"]
    assert feat["similarity_basis"] == "columns with the feature role"
    every = situation_testing(df, df["decision"], "group", exclude=["decision"], n_resamples=30)
    assert "group" not in every["features_used"] and "decision" not in every["features_used"]
    assert set(every["features_used"]) == {"x", "z", "colour"}
    assert every["similarity_basis"].startswith("every other column")


def test_situation_testing_says_why_it_could_not_read():
    df = _frame(400, 0.0, 6)
    few = situation_testing(df.head(50), df["decision"].head(50), "group")
    assert not few["available"] and few["reason_code"] == TOO_FEW_ROWS
    none = situation_testing(df[["group"]], df["decision"], "group")
    assert none["reason_code"] == NO_SIMILARITY_FEATURES
    absent = situation_testing(
        df, df["decision"], "group", reference_group="Z", exclude=["decision"]
    )
    assert absent["reason_code"] == NO_REFERENCE_GROUP
    one = df.assign(group="A")
    only = situation_testing(one, one["decision"], "group", exclude=["decision"])
    assert only["reason_code"] == NO_COMPARED_GROUP
    small = df.copy()
    small.loc[small.index[:395], "group"] = "A"
    small.loc[small.index[395:], "group"] = "B"
    s = situation_testing(
        small, small["decision"], "group", reference_group="A", exclude=["decision"]
    )
    assert s["comparisons"][0]["reading"] == "could_not_check"
    assert "5 rows in 'B'" in s["comparisons"][0]["reason"]
    assert s["reading"] == "could_not_check"
    with pytest.raises(ValueError):
        situation_testing(df, df["decision"], "group", alpha=1.5)


def test_rows_without_a_decision_or_group_are_dropped_and_counted():
    df = _frame(400, 0.0, 7)
    d = np.array(df["decision"], dtype=float)
    d[:10] = np.nan
    df.loc[df.index[10:15], "group"] = None
    r = situation_testing(df, d, "group", exclude=["decision"], n_resamples=30)
    assert r["n_rows"] == 385 and r["n_dropped"] == 15


def test_situation_testing_is_reproducible_and_samples_above_the_cap():
    df = _frame(600, 0.5, 8)
    a = situation_testing(df, df["decision"], "group", exclude=["decision"], sample_cap=300)
    b = situation_testing(df, df["decision"], "group", exclude=["decision"], sample_cap=300)
    assert a["sampled"] and a["n_evaluated"] == 300
    assert a["comparisons"][0]["p_value"] == b["comparisons"][0]["p_value"]
    assert a["comparisons"][0]["mean_gap"] == b["comparisons"][0]["mean_gap"]


# ── Quantile FlipTest ────────────────────────────────────────────────────


def test_quantile_map_moves_each_value_to_the_same_reference_quantile():
    out = _quantile_map(
        pd.Series([4.0, 1.0, np.nan, 2.0, 3.0]), pd.Series([40.0, 10.0, 30.0, 20.0])
    )
    assert out[0] == pytest.approx(40.0) and out[1] == pytest.approx(10.0)
    assert np.isnan(out[2])
    assert out[3] == pytest.approx(20.0) and out[4] == pytest.approx(30.0)
    # Every mapped value is one the reference group holds.
    many = _quantile_map(pd.Series(np.linspace(0, 1, 37)), pd.Series([1.0, 5.0, 9.0]))
    assert set(np.unique(many)) <= {1.0, 5.0, 9.0}


def _proxy_model(d):
    return 1 / (1 + np.exp(-(1.2 * d["x"] + 0.5 * d["z"])))


def test_a_model_that_reads_a_proxy_favours_the_counterparts():
    df = _frame(1000, 0.0, 9)
    r = fliptest_quantile(
        df,
        "group",
        _proxy_model,
        reference_group="A",
        model_features=["x", "z"],
        hold_columns=["z"],
    )
    c = r["comparisons"][0]
    assert r["moved"] == ["x"] and r["held"] == ["z"]
    assert c["reading"] == "counterparts_favoured"
    assert c["n_positive"] > 50 and c["n_negative"] == 0
    shift = next(s for s in c["shifts"] if s["feature"] == "x")
    assert shift["mean_shift"] > 0.5 and shift["mean_shift_positive_flips"] > 0
    # The base scores, the counterparts, and the permuted splits in calls of
    # at most FLIP_BATCH_ROWS rows.
    n_b = c["n_rows"]
    per_call = FLIP_BATCH_ROWS // n_b
    assert r["model_calls"] == 2 + -(-FLIP_PERMUTATIONS // per_call)
    assert (
        r["cost"]["rows_scored"]
        == r["cost"]["estimated_rows_scored"]
        == 1000 + n_b * (FLIP_PERMUTATIONS + 1)
    )
    assert not r["cost"]["sampled"]
    lo, hi = c["null_net_flip_interval"]
    assert lo < c["net_flip_rate"] and hi < c["net_flip_rate"]


def test_a_model_that_reads_only_held_variables_never_flips():
    df = _frame(1000, 0.0, 10)
    r = fliptest_quantile(
        df,
        "group",
        lambda d: (d["z"] > 0).astype(float),
        reference_group="A",
        model_features=["x", "z"],
        hold_columns=["z"],
    )
    c = r["comparisons"][0]
    assert c["n_flipped"] == 0 and c["reading"] == "not_shown"
    assert c["p_value"] == pytest.approx(1.0)


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_equal_distributions_stay_quiet_although_one_run_flips_one_way(seed):
    # Two samples of one distribution still differ, so the mapping moves every
    # counterpart the same way and the flips of a run share one sign. A sign
    # test would call that a finding; the permutation null carries it.
    df = _frame(1000, 0.0, seed, proxy=0.0)
    r = fliptest_quantile(df, "group", _proxy_model, reference_group="A", model_features=["x", "z"])
    c = r["comparisons"][0]
    assert c["reading"] == "not_shown", c["reason"]
    lo, hi = c["null_net_flip_interval"]
    assert lo <= c["net_flip_rate"] <= hi


def test_a_model_that_reads_the_attribute_itself_flips_on_it():
    df = _frame(800, 0.0, 14, proxy=0.0)

    def direct(d):
        return ((d["z"] + np.where(d["group"] == "A", 0.8, 0.0)) > 0.4).astype(float)

    r = fliptest_quantile(
        df, "group", direct, reference_group="A", model_features=["group", "z"], hold_columns=["z"]
    )
    c = r["comparisons"][0]
    assert c["reading"] == "counterparts_favoured" and c["n_negative"] == 0
    assert r["moved"] == []


def test_categories_are_kept_and_named_and_missing_access_is_said():
    df = _frame(300, 0.0, 15).assign(colour=lambda d: np.where(d["z"] > 0, "red", "blue"))
    r = fliptest_quantile(
        df, "group", _proxy_model, reference_group="A", model_features=["x", "z", "colour"]
    )
    assert [n["feature"] for n in r["not_moved"]] == ["colour"]
    none = fliptest_quantile(df, "group", None)
    assert not none["available"] and none["reason_code"] == NO_MODEL_ACCESS
    raw = fliptest_quantile(df, "group", lambda d: 10 * d["x"], model_features=["x"])
    assert raw["reason_code"] == NO_DECISIONS and raw["score_scale"] == "raw"
    tiny = df.copy()
    tiny.loc[tiny.index[:290], "group"] = "A"
    tiny.loc[tiny.index[290:], "group"] = "B"
    t = fliptest_quantile(
        tiny, "group", _proxy_model, reference_group="A", model_features=["x", "z"]
    )
    assert t["comparisons"][0]["reading"] == "could_not_check" and t["reading"] == "could_not_check"
    with pytest.raises(ValueError):
        fliptest_quantile(df, "group", _proxy_model, model_features=["nope"])


class _Counting:
    """A model that records the size of every call it receives."""

    def __init__(self):
        self.calls = []

    def __call__(self, d):
        self.calls.append(len(d))
        return _proxy_model(d)


def test_the_row_cap_holds_and_the_result_names_it():
    df = _frame(5000, 0.0, 30)
    model = _Counting()
    r = fliptest_quantile(
        df, "group", model, reference_group="A", model_features=["x", "z"], hold_columns=["z"]
    )
    cost = r["cost"]
    assert cost["sampled"] and cost["rows_available"] == 5000
    assert cost["rows_used"] <= FLIP_MAX_ROWS
    assert model.calls[0] == cost["rows_used"]
    assert f"{cost['rows_used']} of 5000 rows" in cost["note"]
    assert max(model.calls) <= FLIP_BATCH_ROWS
    assert cost["largest_call_rows"] == max(model.calls)
    assert cost["model_calls"] == r["model_calls"] == len(model.calls)
    assert cost["rows_scored"] == sum(model.calls) == cost["estimated_rows_scored"]
    # Two groups at the defaults: at most 1,000 + 100 x 1,000 rows are scored.
    assert sum(model.calls) <= FLIP_MAX_ROWS * (FLIP_PERMUTATIONS + 2)
    assert r["comparisons"][0]["n_rows"] < 1000
    assert r["reading"] == "counterparts_favoured"


def test_batches_and_permutations_follow_the_settings():
    df = _frame(800, 0.0, 31)
    model = _Counting()
    r = fliptest_quantile(
        df,
        "group",
        model,
        reference_group="A",
        model_features=["x", "z"],
        n_permutations=20,
        batch_rows=1000,
        max_rows=600,
    )
    n_b = r["comparisons"][0]["n_rows"]
    assert r["cost"]["rows_used"] == 600 and r["comparisons"][0]["n_permutations"] == 20
    assert all(n <= max(1000, n_b) for n in model.calls[2:])
    assert len(model.calls) == 2 + -(-20 // (1000 // n_b))
    with pytest.raises(ValueError):
        fliptest_quantile(df, "group", model, model_features=["x"], max_rows=1)


def test_the_stratified_sample_keeps_small_groups_and_never_exceeds_the_cap():
    rng = np.random.default_rng(0)
    labels = np.array(["A"] * 4900 + ["B"] * 100 + ["missing"] * 50, dtype=object)
    take, sampled = _stratified_sample(labels, 1000, 100, rng)
    assert sampled and len(take) <= 1000
    assert (labels[take] == "B").sum() == 100 and (labels[take] == "missing").sum() == 0
    many = np.array([f"g{i % 30}" for i in range(3000)], dtype=object)
    take, _ = _stratified_sample(many, 200, 100, rng)
    assert len(take) <= 200 and len(set(many[take])) == 30
    small, sampled = _stratified_sample(labels[:900], 1000, 100, rng)
    assert not sampled and len(small) == 900


def test_situation_testing_states_its_cost():
    df = _frame(700, 0.0, 32)
    r = situation_testing(df, df["decision"], "group", exclude=["decision"], sample_cap=500)
    cost = r["cost"]
    assert cost["model_calls"] == 0 and cost["sampled"] and cost["rows_evaluated"] == 500
    assert cost["comparisons"] == 1 and "500 of 700" in cost["note"]


# ── BiasDetector ─────────────────────────────────────────────────────────


def _audit(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BiasDetector(df, ["group"], prediction_column="decision", **kw).full_audit(
            include_historical=False, include_proxies=False, include_individual=True
        )


def test_the_detector_carries_situation_testing_and_says_the_fliptest_needs_the_model():
    df = _frame(700, 1.2, 16)
    ind = _audit(df, feature_columns=["x", "z"]).individual
    st = ind["situation_testing"]["group"]
    direct = situation_testing(
        df,
        df["decision"].to_numpy(dtype=float),
        "group",
        feature_columns=["x", "z"],
        exclude=["decision"],
    )
    assert st["reading"] == direct["reading"] == "worse_than_similar_reference"
    assert st["comparisons"][0]["mean_gap"] == pytest.approx(direct["comparisons"][0]["mean_gap"])
    assert ind["fliptest"]["status"] == "not_run" and "model access" in ind["fliptest"]["reason"]


def test_the_detector_holds_declared_legitimate_variables_and_runs_the_fliptest():
    df = _frame(700, 0.0, 17)
    ind = _audit(
        df,
        legitimate_factors=["z"],
        predict_fn=_proxy_model,
        model_features=["x", "z"],
    ).individual
    st = ind["situation_testing"]["group"]
    assert st["features_used"] == ["z"]
    ft = ind["fliptest"]["group"]
    assert ft["held"] == ["z"] and ft["moved"] == ["x"]
    assert ft["cost"]["max_rows"] == FLIP_MAX_ROWS
    assert ft["reading"] == "counterparts_favoured"


def test_the_detector_passes_the_fliptest_bounds_and_records_them():
    df = _frame(3000, 0.0, 33)
    model = _Counting()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = BiasDetector(
            df, ["group"], prediction_column="decision", predict_fn=model, model_features=["x", "z"]
        ).full_audit(
            include_historical=False,
            include_proxies=False,
            include_individual=True,
            fliptest_max_rows=400,
            fliptest_permutations=9,
        )
    ft = report.individual["fliptest"]["group"]
    assert ft["cost"]["rows_used"] <= 400 and ft["cost"]["sampled"]
    assert ft["comparisons"][0]["n_permutations"] == 9
    # The FlipTest's own calls: at most 400 base rows and 10 x the compared group.
    assert ft["cost"]["rows_scored"] <= 400 * 11
    t = report.metadata["run_manifest"]["thresholds"]["individual"]
    assert t["fliptest_max_rows"] == 400 and t["fliptest_permutations"] == 9
