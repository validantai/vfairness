"""G-18: differential prediction (Cleary) and feature-level DIF (Swaminathan and Rogers).

Each behaviour is pinned on a planted frame whose answer is known: a shared
prediction line under a score gap (nothing to find), a raised intercept, a
changed slope, an item with uniform or non-uniform DIF under group impact.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from vfairness.evaluation.vfairness_metrics import _stats_engine  # noqa: E402
from vfairness.evaluation.vfairness_metrics.differential_prediction import (  # noqa: E402
    differential_prediction,
    feature_dif,
)


def _frame(n, *, c=0.0, d=0.0, binary=True, seed=0):
    rng = np.random.default_rng(seed)
    g = np.where(np.arange(n) % 2 == 0, "A", "B")
    b = (g == "B").astype(float)
    z = rng.normal(size=n) - 0.5 * b
    eta = z + c * b + d * b * z
    if binary:
        y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
        s = 1 / (1 + np.exp(-z))
    else:
        y = eta + rng.normal(size=n)
        s = z
    return y, s, g


def _items(n, dif="none", seed=0):
    rng = np.random.default_rng(seed)
    g = np.where(np.arange(n) % 2 == 0, "A", "B")
    b = g == "B"
    trait = rng.normal(size=n) + 0.5 * b
    cols = {"group": g}
    for j, diff in enumerate(np.linspace(-1.5, 1.5, 10)):
        a = np.ones(n)
        shift = np.zeros(n)
        if j == 0 and dif == "uniform":
            shift = 0.5 * b
        if j == 0 and dif == "non_uniform":
            a = np.where(b, 0.4, 1.6)
        p = 1 / (1 + np.exp(-(a * (trait - diff - shift))))
        cols[f"i{j}"] = (rng.random(n) < p).astype(int)
    return pd.DataFrame(cols)


ITEMS = [f"i{j}" for j in range(10)]


class TestDifferentialPrediction:
    def test_a_shared_line_under_a_score_gap_is_not_differential_prediction(self):
        y, s, g = _frame(6000, seed=1)
        res = differential_prediction(y, s, g, reference="A")
        assert res["available"] is True
        assert res["status"] == "not_shown"
        assert res["groups"]["B"]["prediction_direction"] == "not_shown"
        assert res["n"] == 6000 and res["n_per_group"] == {"A": 3000, "B": 3000}

    def test_a_raised_intercept_is_found_and_the_group_named_under_predicted(self):
        y, s, g = _frame(6000, c=0.4, seed=2)
        res = differential_prediction(y, s, g, reference="A")
        assert res["status"] == "found"
        assert res["tests"]["intercepts"]["pvalue"] < 0.05
        assert res["groups"]["B"]["prediction_direction"] == "under_predicted"
        assert res["groups"]["A"]["prediction_direction"] == "over_predicted"
        lo, hi = res["groups"]["B"]["intercept_difference"]["ci"]
        assert lo <= 0.4 <= hi and lo > 0

    def test_a_changed_slope_is_read_by_the_slope_test(self):
        y, s, g = _frame(10000, d=0.4, seed=3)
        res = differential_prediction(y, s, g, reference="A")
        assert res["tests"]["slopes"]["pvalue"] < 0.05
        lo, hi = res["groups"]["B"]["slope_difference"]["ci"]
        assert lo <= 0.4 <= hi and lo > 0

    def test_only_slopes_apart_gives_a_direction_that_depends_on_the_score(self):
        # Centred at zero for both groups, so the intercepts match exactly.
        rng = np.random.default_rng(4)
        n = 8000
        g = np.where(np.arange(n) % 2 == 0, "A", "B")
        z = rng.normal(size=n)
        y = z * np.where(g == "B", 1.6, 1.0) + rng.normal(size=n)
        res = differential_prediction(y, z, g, reference="A")
        assert res["status"] == "found"
        if res["tests"]["intercepts"]["pvalue"] >= 0.05:
            assert res["groups"]["B"]["prediction_direction"] == "depends_on_score"

    def test_a_continuous_outcome_is_fitted_linearly_with_f_tests(self):
        y, s, g = _frame(3000, c=0.3, binary=False, seed=5)
        res = differential_prediction(y, s, g, reference="A")
        assert res["model"] == "linear"
        assert res["predictor"] == "score"
        assert res["tests"]["omnibus"]["test"] == "F"
        assert res["status"] == "found"

    def test_linear_differences_equal_separate_per_group_fits(self):
        """Reference parity: the interaction model's differences are the
        differences of each group's own least-squares line."""
        y, s, g = _frame(2000, c=0.2, d=0.3, binary=False, seed=6)
        res = differential_prediction(y, s, g, reference="A")
        centre = res["predictor_centred_at"]
        slopes, ints = {}, {}
        for k in ("A", "B"):
            m = g == k
            slope, intercept = np.polyfit(s[m] - centre, y[m], 1)
            slopes[k], ints[k] = slope, intercept
        b = res["groups"]["B"]
        assert b["slope_difference"]["value"] == pytest.approx(slopes["B"] - slopes["A"], abs=1e-9)
        assert b["intercept_difference"]["value"] == pytest.approx(ints["B"] - ints["A"], abs=1e-9)

    def test_a_probability_score_is_read_on_the_logit_scale(self):
        y, s, g = _frame(2000, seed=7)
        assert differential_prediction(y, s, g)["predictor"] == "logit(score)"
        assert differential_prediction(y, s, g, score_transform="none")["predictor"] == "score"

    def test_the_reference_is_declared_or_assumed_and_says_which(self):
        y, s, g = _frame(2000, seed=8)
        g = np.where((g == "B") & (np.arange(len(g)) % 4 == 1), "A", g)
        assumed = differential_prediction(y, s, g)
        assert assumed["reference_group"] == "A"
        assert assumed["reference_basis"].startswith("assumed")
        declared = differential_prediction(y, s, g, reference="B")
        assert declared["reference_group"] == "B" and declared["reference_basis"] == "declared"

    def test_rows_without_a_group_are_dropped_and_counted(self):
        y, s, g = _frame(2000, seed=9)
        g = g.astype(object)
        g[:10] = None
        g[10:15] = "NaN"
        g[15:20] = "Unknown"
        res = differential_prediction(y, s, g)
        assert res["n_dropped"] == 15
        # A real but tiny group is listed, not silently dropped.
        assert "Unknown" in res["groups_excluded"]

    @pytest.mark.parametrize(
        "case",
        ["one_group", "constant_score", "tiny_groups", "separated"],
    )
    def test_degenerate_input_is_could_not_check_never_a_clean_result(self, case):
        y, s, g = _frame(400, seed=10)
        if case == "one_group":
            g = np.array(["A"] * len(g))
        elif case == "constant_score":
            s = np.full(len(s), 0.4)
        elif case == "tiny_groups":
            g = np.where(np.arange(len(g)) < 395, "A", "B")
        else:
            y = (s > 0.5).astype(int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = differential_prediction(y, s, g)
        assert res["status"] == "could_not_check"
        assert res["available"] is False
        assert res["reason"]

    def test_without_statsmodels_it_says_so(self, monkeypatch):
        # Patched where the function looks it up, so a module reloaded by
        # another test cannot leave the patch on a stale copy.
        monkeypatch.setitem(
            differential_prediction.__globals__, "statsmodels_available", lambda: False
        )
        y, s, g = _frame(400, seed=11)
        res = differential_prediction(y, s, g)
        assert res["available"] is False
        assert "vfairness[stats]" in res["reason"]

    def test_every_group_carries_a_power_warning_slot(self):
        y, s, g = _frame(300, seed=12)
        res = differential_prediction(y, s, g)
        assert all("power_warning" in e for e in res["groups"].values())
        assert res["groups"]["B"]["power_warning"] is not None


class TestFeatureDif:
    def test_no_item_is_flagged_under_impact_alone(self):
        res = feature_dif(_items(5000, seed=1), ITEMS, "total_score", "group", reference="A")
        assert res["status"] == "not_shown"
        assert res["family_size"] == 10

    def test_uniform_dif_is_found_and_named_uniform(self):
        res = feature_dif(_items(5000, "uniform", seed=2), ITEMS, "total_score", "group")
        by = {r["feature"]: r for r in res["features"]}
        assert by["i0"]["status"] == "found"
        assert by["i0"]["dif_type"] == "uniform"
        # B finds i0 harder at the same total score: a negative shift.
        assert by["i0"]["group_shift"]["B"]["value"] < 0
        assert [r["feature"] for r in res["features"] if r["status"] == "found"] == ["i0"]

    def test_non_uniform_dif_is_found_and_named_non_uniform(self):
        res = feature_dif(_items(5000, "non_uniform", seed=3), ITEMS, "total_score", "group")
        by = {r["feature"]: r for r in res["features"]}
        assert by["i0"]["status"] == "found"
        assert by["i0"]["dif_type"] == "non_uniform"

    def test_purification_takes_a_flagged_item_out_of_the_matching_score(self):
        res = feature_dif(_items(5000, "non_uniform", seed=3), ITEMS, "total_score", "group")
        assert res["purification_rounds"] and "i0" in res["purification_rounds"][0]

    def test_the_total_test_is_corrected_across_features(self):
        res = feature_dif(_items(2000, "uniform", seed=4), ITEMS, "total_score", "group")
        for r in res["features"]:
            t = r["tests"]["total"]
            assert t["adjusted_pvalue"] >= t["pvalue"] - 1e-12
            assert t["family_size"] == 10

    def test_an_ordinal_feature_gets_an_ordinal_model_and_text_is_refused(self):
        df = _items(2000, seed=5)
        rng = np.random.default_rng(5)
        df["likert"] = rng.integers(1, 6, len(df))
        df["colour"] = rng.choice(["red", "green", "blue"], len(df))
        res = feature_dif(df, ["likert", "colour"], "total_score", "group")
        by = {r["feature"]: r for r in res["features"]}
        assert by["likert"]["model"] == "ordinal_logistic"
        assert by["colour"]["status"] == "could_not_check"

    def test_a_column_can_be_the_matching_variable(self):
        df = _items(2000, "uniform", seed=6)
        df["criterion"] = df[ITEMS].sum(axis=1) + np.random.default_rng(6).normal(size=len(df))
        res = feature_dif(df, ITEMS, "criterion", "group")
        assert res["matching"] == "criterion"
        assert res["available"] is True

    def test_bad_columns_raise(self):
        df = _items(200, seed=7)
        with pytest.raises(ValueError):
            feature_dif(df, ["nope"], "total_score", "group")
        with pytest.raises(ValueError):
            feature_dif(df, ITEMS, "total_score", "group", correction="holm")

    def test_without_statsmodels_it_says_so(self, monkeypatch):
        monkeypatch.setitem(feature_dif.__globals__, "statsmodels_available", lambda: False)
        res = feature_dif(_items(200, seed=8), ITEMS, "total_score", "group")
        assert res["available"] is False and "vfairness[stats]" in res["reason"]


class TestStatsEngine:
    def test_finite_or_none_refuses_what_json_cannot_hold_as_a_number(self):
        assert _stats_engine.finite_or_none(0.25) == pytest.approx(0.25)
        for bad in (float("nan"), float("inf"), None, "x"):
            assert _stats_engine.finite_or_none(bad) is None

    def test_statsmodels_available_says_false_when_it_cannot_be_imported(self, monkeypatch):
        import sys

        assert _stats_engine.statsmodels_available() is True
        monkeypatch.setitem(sys.modules, "statsmodels.api", None)
        assert _stats_engine.statsmodels_available() is False

    def test_nagelkerke_is_scaled_to_reach_one(self):
        """Cox and Snell's R squared cannot exceed 1 - L0^(2/n) (0.75 for a balanced
        0/1 outcome); Nagelkerke divides by that ceiling, so a near-perfect
        predictor reads close to 1 and never above it."""
        rng = np.random.default_rng(1)
        x = rng.normal(size=2000)
        X = np.column_stack([np.ones(2000), x])
        strong = (rng.random(2000) < 1 / (1 + np.exp(-6 * x))).astype(int)
        weak = (rng.random(2000) < 1 / (1 + np.exp(-0.3 * x))).astype(int)
        r_strong = _stats_engine.nagelkerke(_stats_engine.fit(strong, X, ["c", "x"], "logistic"))
        r_weak = _stats_engine.nagelkerke(_stats_engine.fit(weak, X, ["c", "x"], "logistic"))
        assert 0.8 < r_strong < 1.0
        assert 0.0 < r_weak < 0.05

    def test_a_separation_warning_marks_the_fit_unreadable(self, monkeypatch):
        """statsmodels may flag separation and still report convergence; the
        engine must not read such a fit."""
        import statsmodels.api as sm
        from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

        real = sm.Logit

        class Flagging(real):  # type: ignore[misc, valid-type]
            def fit(self, *a, **k):
                warnings.warn("Perfect separation detected", PerfectSeparationWarning)
                return super().fit(*a, **k)

        monkeypatch.setattr(sm, "Logit", Flagging)
        rng = np.random.default_rng(2)
        x = rng.normal(size=300)
        y = (rng.random(300) < 0.5).astype(int)
        f = _stats_engine.fit(y, np.column_stack([np.ones(300), x]), ["c", "x"], "logistic")
        assert f.converged is False
        assert "separated" in f.reason

    def test_compare_refuses_a_fit_that_did_not_converge(self):
        x = np.linspace(-1, 1, 100)
        y = (x > 0).astype(int)
        X = np.column_stack([np.ones(100), x])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            big = _stats_engine.fit(y, X, ["c", "x"], "logistic")
            small = _stats_engine.fit(y, X[:, :1], ["c"], "logistic")
        assert big.converged is False
        assert _stats_engine.compare(big, small)["pvalue"] is None


class TestFullAudit:
    def _df(self, c=0.4):
        y, s, g = _frame(3000, c=c, seed=21)
        rng = np.random.default_rng(21)
        return pd.DataFrame(
            {
                "group": g,
                "score": s,
                "label": y,
                "x1": rng.normal(size=len(y)),
                "item": (rng.random(len(y)) < 0.5).astype(int),
            }
        )

    def test_a_label_and_a_score_run_the_cleary_test(self):
        from vfairness.preprocessing.bias_detection import BiasDetector

        det = BiasDetector(self._df(), ["group"], label_column="label", score_column="score")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = det.full_audit()
        dp = rep.differential_prediction
        assert dp["status"] == "measured"
        assert dp["attributes"]["group"]["status"] == "found"
        assert "differential_prediction" in rep.modules_run
        assert rep.to_dict()["differential_prediction"]["status"] == "measured"
        assert rep.feature_dif["status"] == "not_run"

    def test_without_a_score_it_does_not_run_and_says_why(self):
        from vfairness.preprocessing.bias_detection import BiasDetector

        det = BiasDetector(self._df(), ["group"], label_column="label")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = det.full_audit()
        assert rep.differential_prediction["status"] == "not_run"
        assert "score_column" in rep.differential_prediction["reason"]

    def test_feature_dif_runs_on_request_matched_on_the_label(self):
        from vfairness.preprocessing.bias_detection import BiasDetector

        det = BiasDetector(
            self._df(),
            ["group"],
            label_column="label",
            score_column="score",
            feature_columns=["x1", "item"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = det.full_audit(include_feature_dif=True)
        fd = rep.feature_dif
        assert fd["status"] == "measured"
        assert fd["attributes"]["group"]["matching"] == "label"
        assert {r["feature"] for r in fd["attributes"]["group"]["features"]} == {"x1", "item"}


def test_pulse_calibration_row_carries_the_cleary_test():
    from vfairness.operations.pulse.orchestrator import _differential_prediction_row

    y, s, g = _frame(3000, c=0.4, seed=31)
    row = _differential_prediction_row(y, s, g, 30)
    assert row["available"] is True
    assert row["status"] == "found"
    b = next(r for r in row["groups"] if r["group"] == "B")
    assert b["predictionDirection"] == "under_predicted"
    assert set(row["tests"]) == {"omnibus", "slopes", "intercepts"}
    bad = _differential_prediction_row(y, s, np.array(["A"] * len(y)), 30)
    assert bad["available"] is False and bad["reason"]


def test_purification_stops_when_half_the_features_are_flagged():
    # A rest score under impact flags clean items (the reason the total score
    # is the default); purification must not then strip the score bare.
    res = feature_dif(_items(2000, "uniform", seed=4), ITEMS, "rest_score", "group")
    assert res["purification_note"] and "stopped" in res["purification_note"]
    assert all(len(r) * 2 < 10 for r in res["purification_rounds"])
