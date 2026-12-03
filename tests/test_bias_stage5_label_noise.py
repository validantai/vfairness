"""G-14: group-wise label noise from out-of-fold probabilities.

``groupwise_label_noise`` reads the confident joint of recorded and likely true
labels (Northcutt et al., JAIR 2021) per group, from probabilities a model
produced without seeing each row's label, and compares the groups' noise rates.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import BiasDetector, groupwise_label_noise
from vfairness.preprocessing.bias_detection import label_noise as ln

FAV_TO_UNFAV = "favourable_recorded_unfavourable"
UNFAV_TO_FAV = "unfavourable_recorded_favourable"


def _noisy(n: int, flip_b: float, seed: int, flip_a: float = 0.0) -> pd.DataFrame:
    """True label from two features (same in both groups); favourable labels of
    each group recorded as unfavourable with prob flip_a / flip_b."""
    rng = np.random.default_rng(seed)
    g = np.array(["A"] * (n // 2) + ["B"] * (n - n // 2), dtype=object)
    rng.shuffle(g)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y_true = (rng.random(n) < 1.0 / (1.0 + np.exp(-3.0 * (x1 + x2)))).astype(int)
    flip = np.where(g == "B", flip_b, flip_a)
    y = np.where((y_true == 1) & (rng.random(n) < flip), 0, y_true)
    return pd.DataFrame({"group": g, "x1": x1, "x2": x2, "approved": y})


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def test_confident_joint_counts_by_the_published_rule():
    # Recorded labels and probabilities of the favourable label, by hand.
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p1 = np.array([0.1, 0.2, 0.9, 0.5, 0.8, 0.9, 0.3, 0.6])
    t0, t1 = ln._thresholds(p1, y)
    # t0 = mean P(unfavourable) among recorded 0 = mean(0.9, 0.8, 0.1, 0.5) = 0.575
    # t1 = mean P(favourable) among recorded 1 = mean(0.8, 0.9, 0.3, 0.6) = 0.65
    assert t0 == pytest.approx(0.575) and t1 == pytest.approx(0.65)
    a = ln._confident_joint(p1, y, t0, t1)
    # rows: p0 = .9 .8 .1 .5 .2 .1 .7 .4 ; class 0 when p0 >= .575, class 1 when p1 >= .65
    assert list(a) == [0, 0, 1, -1, 1, 1, 0, -1]
    r = ln._noise_rates(a, y)
    # C = [[2, 1], [1, 2]]; calibrated rows scale to the 4 recorded per class:
    # cal = [[8/3, 4/3], [4/3, 8/3]]; P(rec 0 | true 1) = (4/3) / (4/3 + 8/3) = 1/3.
    assert r[FAV_TO_UNFAV] == pytest.approx(1 / 3)
    assert r[UNFAV_TO_FAV] == pytest.approx(1 / 3)
    assert r["_c01"] == 1 and r["_c10"] == 1
    # Unbalanced rows, where the calibration matters: 6 recorded 0 of which 3
    # are confidently placed, 4 recorded 1 all placed. C = [[2, 1], [1, 3]];
    # calibrated row 0 = [2, 1] * 6 / 3 = [4, 2], row 1 = [1, 3].
    y2 = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    a2 = np.array([0, 0, 1, -1, -1, -1, 1, 1, 1, 0])
    r2 = ln._noise_rates(a2, y2)
    assert r2[FAV_TO_UNFAV] == pytest.approx(2 / 5)  # uncalibrated would be 1/4
    assert r2[UNFAV_TO_FAV] == pytest.approx(1 / 5)  # uncalibrated would be 1/3


def test_finds_the_group_whose_favourable_labels_were_recorded_unfavourable():
    df = _noisy(4000, 0.3, seed=1)
    res = groupwise_label_noise(df, label="approved", protected_attribute="group")
    assert res["status"] == "measured"
    assert res["probabilities"]["source"] == "out_of_fold_model"
    assert res["probabilities"]["model_auc"] > 0.8
    b = res["groups"]["B"][FAV_TO_UNFAV]
    a = res["groups"]["A"][FAV_TO_UNFAV]
    assert b["value"] > a["value"] + 0.15
    assert b["ci"][0] <= 0.3 <= b["ci"][1] + 0.05
    comp = {(c["group"], c["direction"]): c for c in res["comparisons"]}
    assert comp[("B", FAV_TO_UNFAV)]["state"] == "higher"
    assert comp[("B", UNFAV_TO_FAV)]["state"] in ("no_difference_shown", "not_material")
    assert (
        res["groups"]["B"]["n_suspect_favourable_recorded_unfavourable"]
        > (res["groups"]["A"]["n_suspect_favourable_recorded_unfavourable"])
    )
    assert "screen, not proof" in res["limits"]
    assert "'B' has more likely favourable outcomes recorded as unfavourable" in res["statement"]


def test_a_small_shift_in_the_unplanted_direction_is_not_material():
    """Heavy noise in one group moves the shared model a little for everyone."""
    df = _noisy(8000, 0.3, seed=13)
    raw = groupwise_label_noise(
        df, label="approved", protected_attribute="group", min_difference=0.0
    )
    floor = groupwise_label_noise(df, label="approved", protected_attribute="group")
    rev_raw = next(c for c in raw["comparisons"] if c["direction"] == UNFAV_TO_FAV)
    rev = next(c for c in floor["comparisons"] if c["direction"] == UNFAV_TO_FAV)
    fwd = next(c for c in floor["comparisons"] if c["direction"] == FAV_TO_UNFAV)
    # No unfavourable label was recorded favourable in either group, yet the
    # estimates differ significantly by a couple of points.
    assert rev_raw["state"] in ("higher", "lower") and abs(rev_raw["difference"]) < 0.05
    assert rev["state"] == "not_material"
    assert fwd["state"] == "higher" and floor["min_difference"] == 0.05


def test_nothing_planted_rarely_shows_a_difference():
    hits = 0
    for seed in range(20):
        res = groupwise_label_noise(
            _noisy(2000, 0.0, seed=50 + seed),
            label="approved",
            protected_attribute="group",
            n_bootstrap=200,
            random_state=seed,
        )
        assert res["status"] == "measured"
        hits += int(any(c["state"] in ("higher", "lower") for c in res["comparisons"]))
    # P(any) about 0.05 per run; Bin(20, 0.05) exceeds 4 with probability < 0.003.
    assert hits <= 4


def test_equal_noise_in_both_groups_is_not_a_difference():
    df = _noisy(4000, 0.25, seed=3, flip_a=0.25)
    res = groupwise_label_noise(df, label="approved", protected_attribute="group")
    assert all(c["state"] == "no_difference_shown" for c in res["comparisons"])
    for g in ("A", "B"):
        assert 0.1 < res["groups"][g][FAV_TO_UNFAV]["value"] < 0.4


def test_in_sample_probabilities_are_refused_out_of_sample_ones_used():
    df = _noisy(2000, 0.3, seed=4)
    df["p"] = 1.0 / (1.0 + np.exp(-3.0 * (df.x1 + df.x2)))
    refused = groupwise_label_noise(
        df, label="approved", protected_attribute="group", probabilities="p"
    )
    assert refused["status"] == "could_not_check"
    assert "out of sample" in refused["reason"] and refused["groups"] == {}
    used = groupwise_label_noise(
        df,
        label="approved",
        protected_attribute="group",
        probabilities="p",
        probabilities_out_of_sample=True,
    )
    assert used["status"] == "measured"
    assert used["probabilities"]["source"].startswith("supplied")
    with pytest.raises(ConfigurationError):
        groupwise_label_noise(
            df,
            label="approved",
            protected_attribute="group",
            probabilities=[0.5, 0.5],
            probabilities_out_of_sample=True,
        )


def test_features_that_cannot_predict_the_label_are_could_not_check():
    df = _noisy(2000, 0.3, seed=5)
    rng = np.random.default_rng(0)
    df["x1"], df["x2"] = rng.normal(size=len(df)), rng.normal(size=len(df))
    res = groupwise_label_noise(df, label="approved", protected_attribute="group")
    assert res["status"] == "could_not_check" and "AUROC" in res["reason"]
    assert res["probabilities"]["model_auc"] < 0.6


def test_the_model_never_sees_the_group_it_judges():
    df = _noisy(2000, 0.0, seed=6)
    res = groupwise_label_noise(
        df, label="approved", protected_attribute="group", features=["group", "x1", "x2"]
    )
    assert res["probabilities"]["features_used"] == ["x1", "x2"]
    assert res["probabilities"]["features_skipped"][0]["column"] == "group"
    excl = groupwise_label_noise(
        df.assign(other=df.x1 > 0),
        label="approved",
        protected_attribute="group",
        exclude=["other"],
    )
    assert "other" not in excl["probabilities"]["features_used"]


def test_small_groups_and_unreadable_labels_say_why():
    df = _noisy(2000, 0.0, seed=7)
    df.loc[:9, "group"] = "C"
    res = groupwise_label_noise(df, label="approved", protected_attribute="group")
    assert {"group": "C", "n": 10} in res["groups_below_minimum"]
    assert "C" not in res["groups"]
    one = groupwise_label_noise(df.assign(group="A"), label="approved", protected_attribute="group")
    assert one["status"] == "could_not_check" and "fewer than two groups" in one["reason"]
    three = groupwise_label_noise(
        df.assign(approved=np.arange(len(df)) % 3), label="approved", protected_attribute="group"
    )
    assert three["status"] == "could_not_check"
    with pytest.raises(ConfigurationError):
        groupwise_label_noise(df, label="nope", protected_attribute="group")


def test_declared_favourable_value_turns_the_directions_round():
    df = _noisy(3000, 0.3, seed=8)
    flipped = df.assign(approved=1 - df.approved)
    res = groupwise_label_noise(
        flipped, label="approved", protected_attribute="group", favourable_values={"approved": 0}
    )
    assert res["direction_basis"] == "declared" and res["favourable_value"] == 0
    comp = {(c["group"], c["direction"]): c["state"] for c in res["comparisons"]}
    assert comp[("B", FAV_TO_UNFAV)] == "higher"


def test_same_seed_same_answer():
    df = _noisy(1500, 0.2, seed=9)
    a = groupwise_label_noise(df, label="approved", protected_attribute="group", random_state=3)
    b = groupwise_label_noise(df, label="approved", protected_attribute="group", random_state=3)
    assert a["groups"] == b["groups"] and a["comparisons"] == b["comparisons"]


def test_full_audit_reads_label_noise_when_asked():
    df = _noisy(3000, 0.3, seed=10)
    det = BiasDetector(df, ["group"], label_column="approved")
    off = _quiet(lambda: det.full_audit())
    assert off.label_noise["status"] == "not_run"
    on = _quiet(lambda: det.full_audit(include_label_noise=True))
    res = on.label_noise["attributes"]["group"]
    assert on.label_noise["status"] == "measured"
    assert any(c["state"] == "higher" and c["group"] == "B" for c in res["comparisons"])
    assert "label_noise" in on.to_dict()
    no_label = _quiet(
        lambda: BiasDetector(df, ["group"], prediction_column="approved").full_audit(
            include_label_noise=True
        )
    )
    assert no_label.label_noise["status"] == "not_run"


def test_pulse_label_screen_carries_the_label_noise_block():
    from vfairness.operations.pulse import run_pulse

    df = _noisy(2400, 0.35, seed=11)
    df = df.rename(columns={"approved": "label"})
    df["prediction"] = (df.x1 + df.x2 > 0).astype(int)
    out = _quiet(lambda: run_pulse(df, {"protected_attributes": ["group"]}))
    lq = out["data"]["labelQuality"]
    block = lq["labelNoise"]
    assert block["available"] is True
    entry = block["perAttribute"][0]
    assert entry["attribute"] == "group" and entry["status"] == "measured"
    assert "prediction" not in entry["featuresUsed"]
    higher = [c for c in entry["comparisons"] if c["state"] == "higher"]
    assert higher and higher[0]["group"] == "B"
    assert higher[0]["direction"] == FAV_TO_UNFAV
    assert "label errors the features cannot see" in lq["notCovered"]


def test_confident_joint_matches_cleanlab_when_installed():
    """cleanlab (Apache-2.0 from 2.9.0) as a test oracle only; skipped without it."""
    cleanlab = pytest.importorskip("cleanlab.count")
    rng = np.random.default_rng(12)
    n = 600
    y = rng.integers(0, 2, n)
    p1 = np.clip(np.where(y == 1, 0.7, 0.3) + rng.normal(0, 0.2, n), 0.01, 0.99)
    probs = np.column_stack([1 - p1, p1])
    want = cleanlab.compute_confident_joint(y, probs, calibrate=False)
    t0, t1 = ln._thresholds(p1, y)
    a = ln._confident_joint(p1, y, t0, t1)
    got = np.array([[np.sum((y == i) & (a == j)) for j in (0, 1)] for i in (0, 1)])
    assert np.array_equal(got, want)
