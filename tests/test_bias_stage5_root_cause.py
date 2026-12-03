"""G-29: is a group's error gap variance, model class or noise?"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from vfairness.evaluation.vfairness_metrics import root_cause as R
from vfairness.evaluation.vfairness_metrics.root_cause import disparity_root_cause


def _frame(n: int, kind: str, seed: int) -> pd.DataFrame:
    """Groups A/B at 50/50 in separate regions of x2; the label follows x1.

    noise: B's labels flipped with probability 0.2 (a floor no model removes).
    model_class: B's label follows |x1| > 0.8, which a linear model cannot fit.
    none: the same rule for both groups.
    """
    rng = np.random.default_rng(seed)
    g = np.where(np.arange(n) < n // 2, "A", "B")
    rng.shuffle(g)
    b = g == "B"
    x1 = rng.normal(size=n)
    x2 = np.where(b, rng.normal(2.0, 1.0, n), rng.normal(-2.0, 1.0, n))
    if kind == "model_class":
        logit = np.where(b, 4 * (np.abs(x1) - 0.8), 4 * x1)
    else:
        logit = 4 * x1
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    if kind == "noise":
        y = np.where(b & (rng.random(n) < 0.2), 1 - y, y)
    return pd.DataFrame({"group": g, "x1": x1, "x2": x2, "y": y})


def _run(df, **kw):
    base = dict(
        label="y",
        protected_attribute="group",
        estimator=LogisticRegression(),
        reference_group="A",
        n_bootstrap=200,
        random_state=0,
    )
    base.update(kw)
    return disparity_root_cause(df, **base)


def test_noisier_labels_are_read_as_noise():
    res = _run(_frame(4000, "noise", 1))
    c = res["comparisons"][0]
    assert res["status"] == "measured"
    assert c["group"] == "B" and c["reference_group"] == "A"
    assert c["state"] == "attributed"
    assert c["dominant"] == "noise"
    assert c["remedy_family"] == "collect_features"
    assert c["diagnosis_class"] == "measurement_repair"
    assert c["diagnosis_alternatives"] == ["label_audit"]
    # B's flips add 0.2 * (1 - 2 * Bayes error) to its error; Bayes error about 0.1.
    assert 0.08 < c["parts"]["noise"]["value"] < 0.26
    assert "Neither more data nor a more flexible model" in c["plain"]


def test_a_boundary_the_model_class_cannot_draw_is_read_as_model_class():
    res = _run(_frame(4000, "model_class", 2))
    c = res["comparisons"][0]
    assert c["state"] == "attributed"
    assert c["dominant"] == "model_class"
    assert c["remedy_family"] == "change_model"
    assert c["diagnosis_class"] == "model_or_threshold"
    assert c["parts"]["model_class"]["ci"][0] > 0


def test_no_gap_is_not_attributed_and_has_no_share():
    res = _run(_frame(4000, "none", 3))
    c = res["comparisons"][0]
    assert c["state"] == "no_gap_shown"
    assert c["dominant"] is None and c["remedy_family"] is None
    for part in c["parts"].values():
        assert part["share"]["value"] is None
        assert "reaches zero" in part["share"]["reason"]


def test_the_parts_add_up_to_the_gap():
    res = _run(_frame(3000, "noise", 4))
    for c in res["comparisons"]:
        total = sum(p["value"] for p in c["parts"].values())
        assert total == pytest.approx(c["gap"]["value"], abs=1e-9)
        if c["state"] != "no_gap_shown":
            shares = sum(p["share"]["value"] for p in c["parts"].values())
            assert shares == pytest.approx(1.0, abs=1e-9)


def test_learning_curve_floor_is_hand_worked():
    n = np.array([500.0, 1000.0, 2000.0, 4000.0])
    err = 0.1 + 0.5 * n**-0.5
    floor, a = R._floor(n, err, 0.5)
    assert floor == pytest.approx(0.1, abs=1e-9)
    assert a == pytest.approx(0.5, abs=1e-9)
    # An error that rises with more data has no variance part: a is held at 0.
    floor2, a2 = R._floor(n, 0.2 - 0.5 * n**-0.5, 0.5)
    assert a2 == pytest.approx(0.0, abs=1e-12)
    assert floor2 == pytest.approx(float(np.mean(0.2 - 0.5 * n**-0.5)), abs=1e-9)


def _variance_frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = np.where(np.arange(n) < n // 2, "A", "B")
    rng.shuffle(g)
    y = (rng.random(n) < 0.5).astype(int)
    return pd.DataFrame(
        {
            "group": g,
            "truth": y,
            "u": rng.random(n),
            "region": (g == "B").astype(int),
            "y": y,
        }
    )


def _learner_that_errs_on_b(c: float):
    """Errs on B rows at rate c / sqrt(training rows), never on A: pure variance."""

    def train(X, y, seed, params):
        rate = c / np.sqrt(len(X))

        def predict(Z):
            wrong = (Z["region"].to_numpy() == 1) & (Z["u"].to_numpy() < rate)
            return np.where(wrong, 1 - Z["truth"].to_numpy(), Z["truth"].to_numpy())

        return predict

    return train


def _perfect(X, y, seed, params):
    return lambda Z: Z["truth"].to_numpy()


def test_an_error_that_shrinks_with_data_is_read_as_variance():
    df = _variance_frame(6000, 5)
    res = disparity_root_cause(
        df,
        label="y",
        protected_attribute="group",
        train=_learner_that_errs_on_b(8.0),
        flexible_train=_perfect,
        reference_group="A",
        n_seeds=1,
        n_bootstrap=200,
    )
    c = res["comparisons"][0]
    expected = 8.0 / np.sqrt(res["n_train"][-1])
    assert c["gap"]["value"] == pytest.approx(expected, abs=0.03)
    assert c["dominant"] == "variance"
    assert c["remedy_family"] == "collect_data"
    assert c["diagnosis_class"] == "data_collection"
    assert c["parts"]["variance"]["value"] == pytest.approx(c["gap"]["value"], abs=0.02)
    assert abs(c["parts"]["noise"]["value"]) < 1e-9
    assert res["models"] == {"audited": "training callable", "flexible": "training callable"}


def test_a_finite_horizon_leaves_part_of_the_variance_in_the_remainder():
    df = _variance_frame(6000, 6)
    kw = dict(
        label="y",
        protected_attribute="group",
        train=_learner_that_errs_on_b(8.0),
        flexible_train=_learner_that_errs_on_b(8.0),
        reference_group="A",
        n_seeds=1,
        n_bootstrap=100,
    )
    inf = disparity_root_cause(df, **kw)["comparisons"][0]
    ten = disparity_root_cause(df, data_multiple=10.0, **kw)["comparisons"][0]
    assert ten["parts"]["variance"]["value"] < inf["parts"]["variance"]["value"]
    # At ten times the data the curve term is 1/sqrt(10) of today's.
    assert ten["parts"]["noise"]["value"] == pytest.approx(
        ten["gap"]["value"] / np.sqrt(10.0), abs=0.01
    )


def test_seed_spread_is_reported():
    res = _run(_frame(3000, "noise", 7), n_seeds=3)
    s = res["comparisons"][0]["seed_spread"]
    assert len(s["gaps"]) == 3
    assert s["low"] <= s["high"]
    assert isinstance(s["sign_stable"], bool)


def test_fnr_reads_only_favourable_labels():
    res = _run(_frame(4000, "noise", 8), error="fnr")
    assert res["error"] == "fnr"
    df = _frame(4000, "noise", 8)
    n_pos_b = int(((df["group"] == "B") & (df["y"] == 1)).sum())
    c = res["comparisons"][0]
    assert c["n_group"] < n_pos_b  # held-out favourable rows only


def test_refusals_and_bad_arguments():
    df = _frame(600, "none", 9)
    no_model = disparity_root_cause(df, label="y", protected_attribute="group")
    assert no_model["status"] == "could_not_check"
    assert "model class" in no_model["reason"]
    small = _run(df.iloc[:100])
    assert small["status"] == "could_not_check"
    with pytest.raises(ValueError):
        _run(df, fractions=(0.5, 1.0))
    with pytest.raises(ValueError):
        _run(df, fractions=(0.2, 0.4, 0.8))
    with pytest.raises(ValueError):
        _run(df, fractions=(0.6, 0.3, 1.0))
    with pytest.raises(ValueError):
        _run(df, error="auc")


def test_default_reference_is_the_largest_group():
    df = _frame(3000, "none", 10)
    df.loc[df.index[:400], "group"] = "C"
    res = disparity_root_cause(
        df, label="y", protected_attribute="group", estimator=LogisticRegression(), n_bootstrap=50
    )
    assert res["reference_basis"] == "largest group"
    sizes = res["comparisons"][0]["n_reference"]
    assert all(sizes >= c["n_group"] for c in res["comparisons"])


def test_a_negative_gap_shows_only_parts_wholly_below_zero():
    # With the noisy group as reference the gap is negative; a part counts as
    # shown only when its whole interval lies below zero, never when it merely
    # starts below zero.
    res = _run(_frame(4000, "noise", 11), reference_group="B")
    c = res["comparisons"][0]
    assert c["gap"]["value"] < 0
    assert c["dominant"] == "noise"
    for part in c["parts"].values():
        assert part["shown"] == (part["ci"][1] < 0)
    assert any(p["ci"][0] < 0 < p["ci"][1] for p in c["parts"].values())
