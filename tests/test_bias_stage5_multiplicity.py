"""G-28: predictive multiplicity and the less-discriminatory-alternative probe."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from vfairness.evaluation.vfairness_metrics import multiplicity as M
from vfairness.evaluation.vfairness_metrics.multiplicity import alternative_model_probe

FOUND = "less_discriminatory_alternative_found"
NONE = "none_found_in_this_search"


def _frame(n: int, kind: str, seed: int) -> pd.DataFrame:
    """lda: u is group-shifted and adds little accuracy; equal: nothing differs."""
    rng = np.random.default_rng(seed)
    g = np.where(np.arange(n) < n // 2, "A", "B")
    rng.shuffle(g)
    b = g == "B"
    z = rng.normal(size=n)
    u = rng.normal(np.where(b, -1.0, 1.0), 1.0) if kind == "lda" else rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(2.0 * z + 0.2 * u)))).astype(int)
    return pd.DataFrame({"group": g, "z": z, "u": u, "y": y})


def _probe(df, **kw):
    base = dict(
        label="y",
        protected_attribute="group",
        estimator=LogisticRegression(),
        feature_sets=[["z"]],
        n_seeds=2,
        n_resamples=2,
        n_bootstrap=400,
        tolerance=0.02,
    )
    base.update(kw)
    return alternative_model_probe(df, **base)


def test_planted_alternative_is_found_and_names_the_feature_subset():
    res = _probe(_frame(20000, "lda", 1), random_state=1)
    assert res["status"] == "measured"
    assert res["verdict"] == FOUND
    least = res["least_disparate"]
    assert least["features"] == ["z"]
    assert least["confirmed"] is True
    assert least["reduction"]["value"] > 0.05
    assert least["reduction"]["lower_bound"] > 0.01
    assert least["accuracy_difference"]["lower_bound"] > -0.02
    ref = res["reference"]["confirmation"]["metrics"]["selection_rate_difference"]
    alt = least["confirmation"]["metrics"]["selection_rate_difference"]
    assert ref - alt == pytest.approx(least["reduction"]["value"], abs=1e-9)
    assert "confirmed on rows no choice had seen" in res["statement"]


def test_nothing_planted_finds_nothing_and_says_it_is_not_proof():
    res = _probe(_frame(4000, "equal", 2), random_state=2)
    assert res["status"] == "measured"
    assert res["verdict"] == NONE
    assert "does not show that none exists" in res["statement"]


def test_every_metric_is_listed_for_reference_and_alternative():
    res = _probe(_frame(20000, "lda", 3), random_state=3, metric="selection_rate_ratio")
    assert res["metric"] == "selection_rate_ratio"
    assert set(res["metrics_computed"]) == set(M.METRICS)
    for block in (res["reference"]["confirmation"], res["least_disparate"]["confirmation"]):
        assert set(block["metrics"]) == set(M.METRICS)
        assert all(v is not None for v in block["metrics"].values())


def test_search_budget_and_set_are_reported():
    df = _frame(3000, "equal", 4)
    res = _probe(df, param_grid={"C": [0.1, 1.0]}, n_seeds=3, n_resamples=3, max_models=10)
    s = res["search"]
    assert s["budget_exhausted"] is True
    assert s["n_models_fitted"] == 11  # the reference plus the budget
    assert s["param_grid"] == {"C": [0.1, 1.0]}
    assert res["rashomon_set"]["size"] <= 11
    assert res["split"]["train_rows"] + res["split"]["selection_rows"] + res["split"][
        "confirmation_rows"
    ] == len(df)


def test_a_much_less_accurate_model_is_not_in_the_near_optimal_set():
    # u alone predicts little: a u-only model has no gap but loses far more than
    # the tolerance, so it must not be chosen.
    df = _frame(6000, "equal", 5)
    res = _probe(df, feature_sets=[["u"]], tolerance=0.01, random_state=5)
    least = res["least_disparate"]
    assert least is None or least["features"] != ["u"]


def test_hand_worked_ambiguity_and_discrepancy():
    ref = np.array([1, 1, 0, 0, 1, 0, 1, 0], dtype=float)
    m1 = np.array([1, 0, 0, 0, 1, 0, 1, 0], dtype=float)  # changes row 1
    m2 = np.array([1, 1, 1, 0, 1, 0, 1, 1], dtype=float)  # changes rows 2 and 7
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    gc = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    out = M._multiplicity(
        ref,
        [m1, m2],
        y,
        gc,
        ["A", "B"],
        np.array([True, True]),
        "selection_rate_difference",
        [],
        0.95,
    )
    assert out["ambiguity"]["value"] == pytest.approx(3 / 8)
    assert out["discrepancy"]["value"] == pytest.approx(2 / 8)
    assert out["by_group"]["A"]["ambiguity"] == pytest.approx(2 / 4)
    assert out["by_group"]["B"]["ambiguity"] == pytest.approx(1 / 4)
    # gaps: ref A .5 B .5 -> 0; m1 A .25 B .5 -> .25; m2 A .75 B .75 -> 0
    assert out["metric_range"]["low"] == pytest.approx(0.0)
    assert out["metric_range"]["high"] == pytest.approx(0.25)


def _rows(n, rate_a, rate_b):
    a = np.zeros(n)
    a[: int(round(rate_a * n))] = 1
    b = np.zeros(n)
    b[: int(round(rate_b * n))] = 1
    return np.concatenate([a, b])


def test_an_alternative_that_overshoots_to_the_other_side_is_not_confirmed():
    n = 2000
    gc = np.repeat([0, 1], n)
    y = np.concatenate([np.ones(n), np.ones(n)]).astype(int)
    ref = _rows(n, 0.6, 0.4)  # gap 0.2, A higher
    over = _rows(n, 0.35, 0.65)  # gap 0.3 the other way: larger in size
    small = _rows(n, 0.52, 0.48)  # gap 0.04
    strata = np.array([f"{a}|{b}" for a, b in zip(gc, y)])
    draws = M._bootstrap_indices(strata, 300, 0)
    keep = np.array([True, True])
    # Every label is 1, so accuracy is the selection rate; allow any accuracy loss.
    kw = dict(tolerance=1.0, min_improvement=0.0, orient=(0, 1))
    bad = M._confirm(ref, over, y, gc, 2, keep, "selection_rate_difference", draws, 0.95, **kw)
    good = M._confirm(ref, small, y, gc, 2, keep, "selection_rate_difference", draws, 0.95, **kw)
    assert bad["confirmed"] is False
    assert good["confirmed"] is True
    assert good["reduction"]["value"] == pytest.approx(0.16)


def test_route_outputs_finds_a_group_offset_only_with_group_thresholds():
    rng = np.random.default_rng(6)
    n = 4000
    g = np.where(rng.random(n) < 0.5, "A", "B")
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * z))).astype(int)
    score = 1 / (1 + np.exp(-(2 * z + np.where(g == "B", -0.6, 0.6))))
    df = pd.DataFrame({"group": g, "score": score, "y": y})
    res = alternative_model_probe(
        df, label="y", protected_attribute="group", scores="score", random_state=6
    )
    assert res["route"] == "outputs"
    fams = {f["family"]: f for f in res["families"]}
    assert fams["attribute_aware"]["verdict"] == FOUND
    assert fams["attribute_blind"]["verdict"] == NONE
    assert res["found_in"] == ["attribute_aware"]
    assert "protected attribute at decision time" in res["statement"]
    t = fams["attribute_aware"]["least_disparate"]["thresholds"]
    assert t["A"] > t["B"]  # B's offset is undone by a lower bar for B
    assert res["correction"].startswith("bonferroni")


def test_route_outputs_reads_recorded_decisions_as_the_reference():
    rng = np.random.default_rng(7)
    n = 3000
    g = np.where(rng.random(n) < 0.5, "A", "B")
    s = rng.random(n)
    y = (rng.random(n) < s).astype(int)
    df = pd.DataFrame({"group": g, "s": s, "y": y, "dec": np.where(s >= 0.7, "approve", "decline")})
    res = alternative_model_probe(
        df,
        label="y",
        protected_attribute="group",
        scores="s",
        decisions="dec",
        favourable_values={"dec": "approve"},
        random_state=7,
    )
    assert res["status"] == "measured"
    assert "recorded decisions" in res["reference"]["description"]
    rate = (df["dec"] == "approve").mean()
    got = np.mean([v for v in res["reference"]["confirmation"]["group_rates"].values()])
    assert got == pytest.approx(rate, abs=0.05)


def test_declared_favourable_value_zero_is_honoured():
    df = _frame(3000, "equal", 8)
    df["y"] = 1 - df["y"]
    res = _probe(df, favourable_values={"y": 0}, random_state=8)
    assert res["favourable_value"] == 0
    assert res["direction_basis"] == "declared"


@pytest.mark.parametrize(
    "kw, needle",
    [
        ({"estimator": None}, "model class"),
        ({"estimator": None, "route": "outputs"}, "score column"),
    ],
)
def test_refusals_say_why(kw, needle):
    res = _probe(_frame(500, "equal", 9), **kw)
    assert res["status"] == "could_not_check"
    assert res["verdict"] is None
    assert needle in res["reason"]


def test_one_group_or_a_three_valued_label_is_refused():
    df = _frame(800, "equal", 10)
    one = df.assign(group="A")
    assert _probe(one)["status"] == "could_not_check"
    three = df.assign(y=np.arange(len(df)) % 3)
    res = _probe(three)
    assert res["status"] == "could_not_check"
    assert "distinct value" in res["reason"]


def test_the_protected_attribute_is_never_a_feature():
    df = _frame(2000, "equal", 11)
    res = _probe(df, features=["z", "u", "group"])
    assert "group" not in res["features_used"]
    assert any(s["column"] == "group" for s in res["features_skipped"])


def test_a_training_callable_works_and_probabilities_are_thresholded():
    df = _frame(3000, "lda", 12)

    def train(X, y, seed, params):
        m = LogisticRegression().fit(X, y)
        return lambda Z: m.predict_proba(Z)[:, 1]

    res = alternative_model_probe(
        df,
        label="y",
        protected_attribute="group",
        train=train,
        features=["z", "u"],
        feature_sets=[["z"]],
        n_seeds=1,
        n_resamples=2,
        n_bootstrap=200,
    )
    assert res["status"] == "measured"
    assert res["search"]["model_class"] == "training callable"
    acc = res["reference"]["confirmation"]["accuracy"]
    assert 0.6 < acc < 0.95


def test_bad_arguments_raise():
    df = _frame(300, "equal", 13)
    with pytest.raises(ValueError):
        _probe(df, metric="accuracy")
    with pytest.raises(ValueError):
        _probe(df, route="sideways")
    with pytest.raises(ValueError):
        _probe(df, holdout_fraction=1.0)
    with pytest.raises(ValueError):
        _probe(df, tolerance=-0.1)


def test_pulse_carries_the_multiplicity_reading_beside_the_sweep():
    from vfairness.operations.pulse.orchestrator import run_pulse

    rng = np.random.default_rng(1)
    n = 3000
    g = np.where(rng.random(n) < 0.5, "A", "B")
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * z))).astype(int)
    p = 1 / (1 + np.exp(-(2 * z + np.where(g == "B", -0.6, 0.6))))
    df = pd.DataFrame(
        {
            "gender": g,
            "income": z,
            "probability": p,
            "prediction": (p >= 0.5).astype(int),
            "label": y,
        }
    )
    inputs = {"prediction_column": "prediction", "protected_attributes": ["gender"]}
    with pytest.warns():
        out = run_pulse(df, dict(inputs, label_column="label"))
    m = out["data"]["pareto"]["multiplicity"]
    assert m["available"] is True
    assert m["attribute"] == "gender"
    assert m["foundIn"] == ["attribute_aware"]
    fams = {f["family"]: f for f in m["families"]}
    assert fams["attribute_aware"]["usesProtectedAttribute"] is True
    assert fams["attribute_aware"]["leastDisparate"]["confirmed"] is True
    assert 0.0 <= fams["attribute_blind"]["ambiguity"]["value"] <= 1.0
    with pytest.warns():
        free = run_pulse(df.drop(columns=["label"]), inputs)
    fm = free["data"]["pareto"]["multiplicity"]
    assert fm["available"] is False
    assert "ground-truth" in fm["reason"]


@pytest.mark.parametrize("metric", M.METRICS)
def test_threshold_tables_agree_with_deciding_row_by_row(metric):
    # The outputs route scores every threshold combination from per-group count
    # tables; each must equal the gap and accuracy of the decisions themselves,
    # including a group left out of the search that keeps the reference decision.
    rng = np.random.default_rng(14)
    n = 900
    gc = rng.integers(0, 3, n)
    s = rng.random(n)
    y = (rng.random(n) < s).astype(int)
    ref = (s >= 0.5).astype(float)
    keep = np.array([True, True, False])
    idx = [0, 1]
    per = [np.unique(np.quantile(s[gc == i], np.linspace(0.1, 0.9, 7))) for i in idx]
    combo = M._cartesian([len(t) for t in per])
    tables = [M._count_table(s[gc == i], y[gc == i], per[p]) for p, i in enumerate(idx)]
    out = gc == 2
    acc, gap = M._evaluate(tables, combo, metric, n, float((ref[out] == y[out]).sum()))
    assert combo.shape[0] == len(per[0]) * len(per[1])
    for j in rng.choice(combo.shape[0], 12, replace=False):
        thr = np.array([per[0][combo[j, 0]], per[1][combo[j, 1]], np.inf])
        t = thr[gc]
        dec = np.where(np.isinf(t), ref, (s >= t).astype(float))
        assert acc[j] == pytest.approx(float((dec == y).mean()), abs=1e-12)
        want = M._gap(M._metrics(dec, y, gc, 3, keep), metric)
        assert gap[j] == pytest.approx(np.inf if want is None else want, abs=1e-12)


def test_route_outputs_with_three_groups_reads_a_bounded_sample_of_the_set():
    rng = np.random.default_rng(15)
    n = 6000
    g = rng.choice(["A", "B", "C"], n)
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * z))).astype(int)
    shift = np.select([g == "A", g == "B"], [0.5, -0.5], 0.0)
    df = pd.DataFrame({"group": g, "score": 1 / (1 + np.exp(-(2 * z + shift))), "y": y})
    res = alternative_model_probe(
        df, label="y", protected_attribute="group", scores="score", random_state=15
    )
    aware = {f["family"]: f for f in res["families"]}["attribute_aware"]
    assert aware["status"] == "measured"
    assert aware["n_candidates"] > 10_000
    m = aware["multiplicity"]
    assert m["members_read"] <= M._MAX_MEMBERS_READ < m["set_size"]
    assert m["members_sampled"] is True
    assert "can only be lower" in m["sampling_note"]
    assert aware["verdict"] == FOUND
