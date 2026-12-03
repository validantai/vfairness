"""G-23: the outcome test and its infra-marginality guard.

Planted frames: a decision maker sees a score (logistic of z) and a private
signal u, and selects when the risk logistic(z + u) clears a bar that may
differ by group. Groups may also differ in their risk distribution (mu).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vfairness import outcome_test as top_level
from vfairness.evaluation.vfairness_metrics import outcome_test, predictive_parity_difference
from vfairness.evaluation.vfairness_metrics.outcome_test import BAR_READINGS, CAVEATS


def _logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def _frame(n, mu=(0.0, 0.0), t=(0.5, 0.5), seed=0):
    rng = np.random.default_rng(seed)
    b = np.zeros(n, dtype=bool)
    b[n // 2 :] = True
    rng.shuffle(b)
    z = rng.normal(size=n) + np.where(b, mu[1], mu[0])
    r = _logistic(z + rng.normal(size=n))
    d = (r > np.where(b, t[1], t[0])).astype(int)
    y = np.where(d == 1, (rng.random(n) < r).astype(float), np.nan)
    return pd.DataFrame(
        {"group": np.where(b, "B", "A"), "decision": d, "success": y, "score": _logistic(z)}
    )


def _run(df, **kw):
    kw.setdefault("reference", "A")
    return outcome_test(df["decision"], df["success"], df["group"], **kw)


def test_exported_at_the_top_level():
    assert top_level is outcome_test


def test_infra_marginality_naive_gap_is_not_read_as_a_different_bar():
    """Same bar, A's risk distribution higher: the naive test says A faced the
    higher bar (wrong); at equal score nothing differs."""
    df = _frame(12000, mu=(0.8, -0.4), seed=1)
    res = _run(df, score=df["score"], selection_is_favourable=True)
    (c,) = res["comparisons"]
    assert c["naive"]["state"] == "gap_shown"
    assert c["naive"]["difference"]["value"] < 0
    assert c["bar"]["naive_higher_bar_group"] == "A"
    assert c["risk_distribution"]["difference"] < 0
    assert c["success_at_equal_score"]["state"] == "no_gap_shown"
    assert c["selection_at_equal_score"]["state"] == "no_gap_shown"
    assert c["bar"]["reading"] == "naive_gap_not_seen_at_equal_score"
    assert c["bar"]["higher_bar_group"] is None
    assert c["bar"]["disadvantaged_group"] is None
    assert "infra-marginality" in c["bar"]["plain"]
    assert "not evidence" in res["statement"]


def test_plain_band_means_would_name_a_bar_in_the_same_frame():
    """The guard's band comparison at equal score is what keeps the infra-marginal
    frame quiet: with plain band means it names a group."""
    df = _frame(40000, mu=(0.8, -0.4), seed=1)
    guarded = _run(df, score=df["score"])["comparisons"][0]
    plain = _run(df, score=df["score"], adjustment="none")["comparisons"][0]
    assert guarded["bar"]["higher_bar_group"] is None
    assert plain["bar"]["reading"] == "different_bar_shown"


def test_different_bar_is_named_and_the_disadvantaged_group_follows_the_declaration():
    df = _frame(10000, t=(0.5, 0.6), seed=2)
    fav = _run(df, score=df["score"], selection_is_favourable=True)["comparisons"][0]
    assert fav["bar"]["reading"] == "different_bar_shown"
    assert fav["bar"]["higher_bar_group"] == "B"
    assert fav["bar"]["disadvantaged_group"] == "B"
    kinds = {e["comparison"] for e in fav["bar"]["evidence"]}
    assert "selection_at_equal_score" in kinds
    adv = _run(df, score=df["score"], selection_is_favourable=False)["comparisons"][0]
    assert adv["bar"]["higher_bar_group"] == "B"
    assert adv["bar"]["disadvantaged_group"] == "A"
    und = _run(df, score=df["score"])["comparisons"][0]
    assert und["bar"]["disadvantaged_group"] is None
    assert und["bar"]["higher_bar_group"] == "B"


def test_reversed_case_naive_names_the_wrong_group_guard_the_right_one():
    df = _frame(20000, mu=(1.0, -0.2), t=(0.45, 0.55), seed=3)
    c = _run(df, score=df["score"])["comparisons"][0]
    assert c["naive"]["state"] == "gap_shown"
    assert c["bar"]["naive_higher_bar_group"] == "A"
    assert c["bar"]["higher_bar_group"] == "B"


def test_without_a_score_the_bar_is_not_identified_and_caveats_ride_along():
    df = _frame(8000, mu=(0.8, -0.4), seed=4)
    res = _run(df)
    c = res["comparisons"][0]
    assert res["score_given"] is False
    assert c["risk_distribution"] is None and c["success_at_equal_score"] is None
    assert c["bar"]["reading"] == "not_identified_without_score"
    assert c["bar"]["higher_bar_group"] is None
    assert c["bar"]["naive_higher_bar_group"] == "A"
    assert "not evidence" in c["bar"]["plain"]
    assert res["caveats"] == CAVEATS
    assert "Simoiu" in res["caveats"][0] and "Canay" in res["caveats"][1]
    assert "predictive_parity_difference" in res["scope"]


def test_caveats_and_scope_ride_on_a_refusal_too():
    res = outcome_test(["x", "y"] * 20, [1, 0] * 20, ["A", "B"] * 20)
    assert res["status"] == "could_not_check"
    assert res["caveats"] and res["scope"] and res["limits"]


def test_equal_bar_equal_risk_is_quiet():
    df = _frame(10000, seed=5)
    c = _run(df, score=df["score"])["comparisons"][0]
    assert c["bar"]["reading"] in ("no_different_bar_shown", "naive_gap_not_seen_at_equal_score")
    assert c["bar"]["higher_bar_group"] is None


def test_for_a_models_own_decisions_the_naive_gap_is_predictive_parity():
    rng = np.random.default_rng(6)
    n = 4000
    g = np.where(rng.random(n) < 0.5, "A", "B")
    p = _logistic(rng.normal(size=n) + 0.4 * (g == "B"))
    y = (rng.random(n) < p).astype(int)
    pred = (p > 0.5).astype(int)
    res = outcome_test(pred, y, g, reference="A")
    naive = res["comparisons"][0]["naive"]["difference"]["value"]
    ppd = predictive_parity_difference(y, pred, g)
    assert abs(abs(naive) - ppd) < 1e-12


def test_several_attributes_are_corrected_across_attributes():
    df = _frame(6000, seed=7)
    rng = np.random.default_rng(7)
    groups = pd.DataFrame(
        {"group": df["group"], "age": np.where(rng.random(len(df)) < 0.5, "young", "old")}
    )
    res = outcome_test(df["decision"], df["success"], groups, score=df["score"])
    assert set(res["attributes"]) == {"group", "age"}
    assert res["corrections"]["naive"]["family_size"] == 2
    assert res["corrections"]["at_equal_score"]["family_size"] == 4
    assert {c["attribute"] for c in res["comparisons"]} == {"group", "age"}
    for c in res["comparisons"]:
        assert c["naive"]["adjusted_pvalue"] >= c["naive"]["pvalue"]
        assert c["bar"]["reading"] in BAR_READINGS
    as_dict = outcome_test(
        df["decision"], df["success"], {"group": df["group"].tolist(), "age": groups["age"]}
    )
    assert set(as_dict["attributes"]) == {"group", "age"}


def test_group_rates_carry_wilson_intervals_and_counts():
    df = _frame(3000, seed=8)
    res = _run(df)
    a = res["attributes"]["group"]["groups"]["A"]
    assert a["n"] == 1500
    lo, hi = a["success_rate"]["ci"]
    assert lo < a["success_rate"]["value"] < hi
    assert a["n_selected"] == a["n_selected_with_outcome"]
    assert res["n_selected_without_outcome"] == 0


def test_a_hard_threshold_given_is_never_straddled_and_raises_no_bar():
    """A model-like hard cut on the score with groups at different scores: the
    selection rate inside every band is 0 or 1 for both groups."""
    rng = np.random.default_rng(9)
    n = 10000
    b = rng.random(n) < 0.5
    s = _logistic(rng.normal(size=n) + np.where(b, -0.4, 0.8))
    d = (s > 0.5).astype(int)
    y = np.where(d == 1, (rng.random(n) < s).astype(float), np.nan)
    g = np.where(b, "B", "A")
    c = outcome_test(d, y, g, score=s, threshold=0.5, reference="A")["comparisons"][0]
    sel = c["selection_at_equal_score"]
    for row in sel["per_band"]:
        assert row["score_high"] <= 0.5 or row["score_low"] >= 0.5
    assert c["bar"]["higher_bar_group"] is None


def test_text_decisions_need_their_selected_value():
    df = _frame(3000, seed=10)
    dec = np.where(df["decision"] == 1, "approve", "reject")
    out = np.where(df["success"] == 1, "repaid", np.where(df["success"] == 0, "default", None))
    refused = outcome_test(dec, out, df["group"])
    assert refused["status"] == "could_not_check" and "selected_value" in refused["reason"]
    ok = outcome_test(
        dec, out, df["group"], selected_value="approve", success_value="repaid", reference="A"
    )
    base = _run(df)
    assert ok["status"] == "measured"
    assert ok["comparisons"][0]["naive"]["difference"]["value"] == pytest.approx(
        base["comparisons"][0]["naive"]["difference"]["value"]
    )


def test_selected_rows_without_an_outcome_are_counted_not_used():
    df = _frame(3000, seed=11)
    sel = df.index[df["decision"] == 1][:25]
    df.loc[sel, "success"] = np.nan
    res = _run(df)
    assert res["n_selected_without_outcome"] == 25
    assert res["n_selected_with_outcome"] == res["n_selected"] - 25


def test_small_groups_and_missing_reference_are_said():
    df = _frame(2000, seed=12)
    df.loc[df.index[:5], "group"] = "C"
    res = _run(df)
    below = res["attributes"]["group"]["groups_below_minimum"]
    assert [x["group"] for x in below] == ["C"]
    bad = _run(df, reference="Z")
    assert bad["status"] == "could_not_check"
    assert "declared reference group" in bad["attributes"]["group"]["reason"]


def test_bad_arguments_raise():
    df = _frame(200, seed=13)
    with pytest.raises(ValueError):
        _run(df, adjustment="cubic")
    with pytest.raises(ValueError):
        _run(df, n_bands=0)
    with pytest.raises(ValueError):
        _run(df, score=df["score"], threshold=0.5, near_threshold_share=0.0)
    with pytest.raises(ValueError):
        outcome_test([1, 0, 1], [1, 0], ["A", "B", "A"])


def test_a_text_selected_value_on_numeric_decisions_is_refused():
    df = _frame(500, seed=14)
    res = outcome_test(df["decision"], df["success"], df["group"], selected_value="approve")
    assert res["status"] == "could_not_check"
    assert "not among its numeric values" in res["reason"]
