"""G-13: the training label tested against a second measure of the construct.

The planted frames follow Obermeyer et al. (2019): a score calibrated for its
label (cost), a second measure (health conditions) that is worse for one group
at equal score, or not.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness import label_choice_test as top_level
from vfairness.preprocessing.bias_detection import (
    LABEL_CHOICE_ADJUSTMENTS,
    detect_specification_bias,
    label_choice_test,
)


def _frame(n: int, gap: float, seed: int, *, binary: bool = False, shift: float = 0.5):
    rng = np.random.default_rng(seed)
    b = np.zeros(n, dtype=bool)
    b[n // 2 :] = True
    rng.shuffle(b)
    s = rng.normal(size=n) - shift * b
    y = s + gap * b + rng.normal(size=n)
    if binary:
        y = (y > 1.0).astype(int)
    return pd.DataFrame(
        {
            "group": np.where(b, "B", "A"),
            "score": s,
            "cost": s + rng.normal(size=n),
            "conditions": y,
        }
    )


def _run(df, **kw):
    kw.setdefault("construct_measure", "conditions")
    kw.setdefault("reference_group", "A")
    kw.setdefault("n_bootstrap", 199)
    return label_choice_test(df, score="score", protected_attribute="group", **kw)


def test_exported_at_the_top_level():
    assert top_level is label_choice_test
    assert LABEL_CHOICE_ADJUSTMENTS == ("within_bin_linear", "none")


def test_finds_a_planted_gap_and_names_the_group_worse_off():
    res = _run(_frame(4000, 0.3, 1), higher_is_worse=True, label="cost")
    assert res["status"] == "measured"
    (c,) = res["comparisons"]
    assert c["group"] == "B" and c["reference_group"] == "A"
    assert c["state"] == "gap_shown"
    assert c["direction"] == "higher"
    assert c["worse_off"] == "B"
    lo, hi = c["pooled_gap"]["ci"]
    assert lo < 0.3 < hi
    assert "does worse on the second measure" in c["plain"]
    assert res["direction_basis"] == "declared"
    assert res["binning"]["n_bins"] == 10 and c["bins_used"] == 10


def test_higher_is_worse_false_names_the_other_group():
    res = _run(_frame(4000, 0.3, 1), higher_is_worse=False)
    assert res["comparisons"][0]["worse_off"] == "A"


def test_undeclared_direction_names_no_group():
    res = _run(_frame(4000, 0.3, 1))
    c = res["comparisons"][0]
    assert c["state"] == "gap_shown" and c["worse_off"] is None
    assert res["direction_basis"].startswith("not declared")
    assert "was not declared" in c["plain"]


def test_a_score_gap_between_groups_alone_is_not_a_label_gap():
    """Groups differ in score (B lower) and the measure follows the score in the
    same way for both: at equal score there is nothing, even at large n."""
    res = _run(_frame(40000, 0.0, 2, shift=1.0))
    c = res["comparisons"][0]
    assert c["state"] == "no_gap_shown"
    assert abs(c["pooled_gap"]["value"]) < 0.05


def test_plain_decile_means_read_the_score_gap_as_a_label_gap():
    """The defect the default guards against: without the comparison at equal
    score inside each band, the same null frame shows a gap."""
    res = _run(_frame(40000, 0.0, 2, shift=1.0), adjustment="none")
    assert res["comparisons"][0]["state"] == "gap_shown"


def test_binary_second_measure():
    res = _run(_frame(8000, 0.4, 3, binary=True), higher_is_worse=True)
    c = res["comparisons"][0]
    assert res["binary_measure"] is True
    assert c["state"] == "gap_shown" and c["worse_off"] == "B"
    assert 0.0 < c["pooled_gap"]["value"] < 1.0


def test_could_not_check_without_a_second_measure():
    res = _run(_frame(500, 0.0, 4), construct_measure=None)
    assert res["status"] == "could_not_check"
    assert "No second measure" in res["reason"]
    assert res["comparisons"] == []
    assert res["limits"]


@pytest.mark.parametrize(
    "kw, words",
    [
        ({"construct_measure": "missing"}, "not in the frame"),
        ({"construct_measure": "score"}, "the score itself"),
        ({"construct_measure": "cost", "label": "cost"}, "training label"),
        ({"reference_group": "Z"}, "declared reference group"),
    ],
)
def test_refusals_say_why(kw, words):
    res = _run(_frame(500, 0.0, 5), **kw)
    assert res["status"] == "could_not_check"
    assert words in res["reason"]


def test_a_text_measure_is_refused():
    df = _frame(500, 0.0, 6)
    df["conditions"] = np.where(df["conditions"] > 0, "sick", "well")
    res = _run(df)
    assert res["status"] == "could_not_check" and "not numeric" in res["reason"]


def test_bool_measure_reads_as_zero_one():
    df = _frame(4000, 0.4, 7)
    df["conditions"] = df["conditions"] > 1.0
    res = _run(df)
    assert res["status"] == "measured" and res["binary_measure"] is True


def test_three_groups_are_corrected_together_and_small_groups_listed():
    df = _frame(6000, 0.0, 8)
    rng = np.random.default_rng(8)
    df.loc[rng.choice(len(df), 2000, replace=False), "group"] = "C"
    df.loc[df.index[:10], "group"] = "D"
    res = _run(df)
    assert res["family_size"] == 2
    assert {c["group"] for c in res["comparisons"]} == {"B", "C"}
    assert res["groups_below_minimum"] == [{"group": "D", "n": 10}]
    for c in res["comparisons"]:
        assert c["adjusted_pvalue"] >= c["pvalue"]


def test_reference_defaults_to_the_largest_group():
    df = _frame(3000, 0.0, 9)
    df.loc[df.index[:400], "group"] = "A"
    res = _run(df, reference_group=None)
    assert res["reference_basis"] == "assumed: the largest group"
    assert res["reference_group"] == df["group"].value_counts().idxmax()


def test_bins_without_both_groups_are_dropped_and_listed():
    """B sits only in the upper half of the scores: the lower bands hold no B,
    so they are dropped and the comparison rests on the shared bands."""
    df = _frame(6000, 0.0, 10, shift=0.0)
    df = df[(df["group"] == "A") | (df["score"] > 0.0)].reset_index(drop=True)
    res = _run(df)
    c = res["comparisons"][0]
    assert c["bins_dropped"], "the lower bands hold no B"
    assert all(r["n_group"] < 10 for r in c["bins_dropped"])
    assert c["share_of_rows_in_used_bins"] < 1.0
    assert c["state"] in ("no_gap_shown", "gap_shown")


def test_no_shared_band_is_could_not_check():
    df = _frame(3000, 0.0, 11, shift=0.0)
    df.loc[df["group"] == "B", "score"] += 100.0
    res = _run(df, n_bins=4)
    assert res["comparisons"][0]["state"] == "could_not_check"
    assert res["status"] == "could_not_check"


def test_few_distinct_scores_band_by_value():
    df = _frame(4000, 0.3, 12)
    df["score"] = np.round(df["score"]).clip(-2, 2)
    res = _run(df)
    assert res["binning"]["method"] == "distinct_values"
    assert res["binning"]["n_bins"] == 5


def test_same_seed_same_answer_and_rows_dropped_counted():
    df = _frame(2000, 0.2, 13)
    df.loc[df.index[:7], "conditions"] = np.nan
    a, b = _run(df, random_state=4), _run(df, random_state=4)
    assert a["comparisons"][0]["pooled_gap"] == b["comparisons"][0]["pooled_gap"]
    assert a["n_rows_dropped"] == 7 and a["n_rows_used"] == 1993


def test_bad_arguments_raise():
    df = _frame(200, 0.0, 14)
    with pytest.raises(ValueError):
        _run(df, adjustment="cubic")
    with pytest.raises(ValueError):
        _run(df, n_bins=0)


def test_the_name_based_prompt_points_to_this_test():
    df = pd.DataFrame({"health_cost": np.arange(60) % 7, "x": np.arange(60) % 5})
    res = detect_specification_bias(df, outcome="health_cost")
    (proxy,) = [f for f in res["findings"] if f["kind"] == "proxy_target"]
    assert "label_choice_test" in proxy["plain"]


def _pulse_frame():
    df = _frame(2400, 0.4, 15)
    df["probability"] = 1.0 / (1.0 + np.exp(-df["score"]))
    df["prediction"] = (df["probability"] > 0.5).astype(int)
    df["label"] = (df["cost"] > 0).astype(int)
    return df.drop(columns=["score", "cost"])


def test_pulse_label_screen_carries_label_choice_only_when_asked():
    from vfairness.operations.pulse import run_pulse

    df = _pulse_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = run_pulse(df, {"protected_attributes": ["group"]})
        asked = run_pulse(
            df,
            {
                "protected_attributes": ["group"],
                "second_outcome_measure": "conditions",
                "secondOutcomeHigherIsWorse": True,
            },
        )
        missing = run_pulse(df, {"protected_attributes": ["group"], "secondOutcomeMeasure": "nope"})
    assert "labelChoice" not in plain["data"]["labelQuality"]
    lc = asked["data"]["labelQuality"]["labelChoice"]
    assert lc["available"] is True and lc["scoreColumn"] == "probability"
    (attr,) = lc["perAttribute"]
    (comp,) = attr["comparisons"]
    assert comp["state"] == "gap_shown" and comp["worseOff"] == "B"
    miss = missing["data"]["labelQuality"]["labelChoice"]
    assert miss["available"] is False and "not a column" in miss["reason"]
