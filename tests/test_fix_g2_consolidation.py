"""G2 consolidation (2026-12-01): the library leftovers collected while the G2 fix
waves ran, each reproduced before it was changed.

Every class pins one unit's defect beside a HEALTHY CONTROL that asserts a real
number is still measured, so a guard that refuses everything cannot pass. The
measured "before" of each is in its docstring; the sabotage of each fix is in
docs/surface-grading-2026-12-01-fix-g2-consolidation.json.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import warnings
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError, InvalidDataError


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def _caught(fn, *a, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn(*a, **kw)
    return out, [str(w.message) for w in rec]


# ── statistical.detect_temporal_drift ───────────────────────────────────────────


class TestTemporalDriftTopLineWhenAPeriodIsUnread:
    """MEASURED BEFORE: 200 rows over two instants, decisions read in one period
    and missing in the other. The entry and the screen read severity 'pass' and the
    summary "No material temporal drift in the assessed attributes", over a
    selection rate nobody could compare."""

    N = 100
    GENDER = ["m"] * 50 + ["f"] * 50
    DATES = ["2024-01-01"] * N + ["2024-06-01"] * N
    HALF = [1] * 25 + [0] * 25 + [1] * 25 + [0] * 25

    def _run(self, decision: List[Any]):
        from vfairness.preprocessing.bias_detection.statistical import detect_temporal_drift

        df = pd.DataFrame(
            {"d": self.DATES, "gender": self.GENDER + self.GENDER, "decision": decision}
        )
        return _quiet(detect_temporal_drift, df, ["gender"], time_column="d", prediction="decision")

    @pytest.mark.parametrize("lost", ["late", "early"])
    def test_a_period_with_no_readable_decision_is_not_graded(self, lost):
        decision = self.HALF + [None] * self.N if lost == "late" else [None] * self.N + self.HALF
        res = self._run(decision)
        entry = res["drift"][0]
        assert entry["severity"] == "not_assessed"
        assert res["severity"] == "not_assessed"
        assert "No material temporal drift" not in res["summary"]
        assert "NOT graded" in res["summary"]
        assert "could not be compared between the periods" in entry["notAssessedReason"]
        # The counts behind it are the real ones, in the order of the periods.
        expected = (
            "(100 readable decision(s) in the earliest, 0 in the latest"
            if lost == "late"
            else ("(0 readable decision(s) in the earliest, 100 in the latest")
        )
        assert expected in entry["notAssessedReason"]

    def test_too_few_decisions_in_both_periods_says_the_rate_was_not_assessed(self):
        thin = [1, 0, 1, 0, 1] + [None] * 95
        res = self._run(thin + thin)
        # Nothing could be compared that was lost: the mix stays graded, the top
        # line no longer reads as a clean selection rate.
        assert res["drift"][0]["severity"] == "pass"
        assert "selection rate was NOT assessed" in res["summary"]
        assert "No material temporal drift" not in res["summary"]

    def test_control_readable_periods_still_read_no_drift_with_the_real_rates(self):
        res = self._run(self.HALF + self.HALF)
        entry = res["drift"][0]
        assert entry["selectionRateStatus"] == "measured"
        assert entry["selectionRateFirst"] == pytest.approx(0.5)
        assert entry["selectionRateLast"] == pytest.approx(0.5)
        assert res["severity"] == "pass"
        assert res["summary"].startswith("No material temporal drift")

    def test_control_a_real_drift_still_warns(self):
        late = [1] * 45 + [0] * 5 + [1] * 45 + [0] * 5
        res = self._run(self.HALF + late)
        assert res["severity"] == "warn"


# ── proxy_use.assess_proxy_use, fairness_decomposition, shapley_matrix ─────────


def _proxy_frame():
    rng = np.random.default_rng(0)
    n = 300
    g = rng.choice(["a", "b"], n)
    df = pd.DataFrame(
        {
            "g": g,
            "zip": np.where(g == "a", 1.0, 0.0) + rng.normal(0, 0.3, n),
            "inc": rng.normal(0, 1, n),
        }
    )

    def predict(X):
        return 1 / (1 + np.exp(-(2 * X["zip"].to_numpy() + 0.5 * X["inc"].to_numpy())))

    return df, predict


class TestAnAttributionBudgetThatMeasuresNothingIsRefusedByName:
    """MEASURED BEFORE: assess_proxy_use(n_permutations=0) and -2 came back
    could_not_check with "check that `predict` returns finite scores", blaming the
    model; 1.5 and True were run as 1 ordering, and shapley_matrix(n_permutations=1.5)
    divided one ordering by 1.5, so every contribution was two thirds of its size."""

    @pytest.mark.parametrize("bad", [0, -2, 1.5, True, float("nan")])
    def test_assess_proxy_use_refuses_the_budget(self, bad):
        from vfairness.preprocessing.bias_detection.proxy_use import assess_proxy_use

        df, predict = _proxy_frame()
        with pytest.raises(ConfigurationError, match="n_permutations"):
            _quiet(
                assess_proxy_use, df, "g", {"zip": 0.8}, predict, ["zip", "inc"],
                n_permutations=bad, n_bootstrap=20,
            )  # fmt: skip

    @pytest.mark.parametrize("bad", [0, 2.5, True])
    def test_fairness_decomposition_refuses_the_budget(self, bad):
        from vfairness.evaluation.vfairness_metrics.fairness_decomposition import (
            fairness_decomposition,
        )

        X = np.random.default_rng(1).normal(size=(40, 2))
        with pytest.raises(ConfigurationError, match="n_permutations"):
            fairness_decomposition(lambda Z: Z[:, 0], X, ["a", "b"] * 20, n_permutations=bad)

    @pytest.mark.parametrize("bad", [1.5, True, np.float64(2.5)])
    def test_shapley_matrix_refuses_a_fractional_budget(self, bad):
        from vfairness.evaluation.vfairness_metrics.attribution import (
            FeatureAttributionExplainer,
        )

        X = np.random.default_rng(7).normal(size=(50, 3))
        ex = FeatureAttributionExplainer(lambda Z: Z @ np.array([2.0, 0.5, 0.1]))
        with pytest.raises(ConfigurationError, match="whole number"):
            ex.shapley_matrix(X[:2], background=X, n_permutations=bad)

    @pytest.mark.parametrize("n_perm", [1, 2, np.int64(3), 2.0])
    def test_control_a_whole_budget_is_measured_and_additive(self, n_perm):
        from vfairness.evaluation.vfairness_metrics.attribution import (
            FeatureAttributionExplainer,
        )

        X = np.random.default_rng(7).normal(size=(50, 3))
        w = np.array([2.0, 0.5, 0.1])
        ex = FeatureAttributionExplainer(lambda Z: Z @ w)
        out = ex.shapley_matrix(X[:4], background=X, n_permutations=n_perm)
        values = np.asarray(out["values"])
        # A linear model's exact Shapley value is w_j (x_j - mean_j), whatever the
        # number of orderings: computed here, not read off the output.
        assert values == pytest.approx((X[:4] - X.mean(axis=0)) * w, abs=1e-9)
        assert out["n_permutations"] == int(n_perm)

    def test_control_assess_proxy_use_still_measures(self):
        from vfairness.preprocessing.bias_detection.proxy_use import assess_proxy_use

        df, predict = _proxy_frame()
        res = _quiet(
            assess_proxy_use, df, "g", {"zip": 0.8, "inc": 0.0}, predict, ["zip", "inc"],
            n_permutations=10, n_bootstrap=50,
        )  # fmt: skip
        assert res["status"] == "measured"
        states = {f["feature"]: f["state"] for f in res["features"]}
        assert states["zip"] == "used_by_model"
        assert res["decomposition"]["n_permutations"] == 10


# ── linear_proxy.linear_proxy_use ───────────────────────────────────────────────


class TestANonFiniteCoefficientIsNotAModel:
    """MEASURED BEFORE: {'x1': nan, 'x2': 0.5} returned status 'measured' with
    model_association NaN; inf the same."""

    @staticmethod
    def _frame():
        rng = np.random.default_rng(1)
        n = 400
        z = rng.integers(0, 2, n)
        return pd.DataFrame({"z": z, "x1": z + rng.normal(0, 0.5, n), "x2": rng.normal(0, 1, n)})

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
    @pytest.mark.parametrize("which", ["x1", "x2"])
    def test_it_is_could_not_check_naming_the_feature(self, bad, which):
        from vfairness.preprocessing.bias_detection.linear_proxy import linear_proxy_use

        coefs = {"x1": 1.0, "x2": 0.5}
        coefs[which] = bad
        res = _quiet(linear_proxy_use, self._frame(), "z", coefs, n_bootstrap=50)
        assert res["status"] == "could_not_check"
        assert res["state"] == "could_not_check"
        assert f"['{which}']" in res["reason"]
        assert "model_association" not in res or res["model_association"] is None

    def test_control_finite_coefficients_are_measured(self):
        from vfairness.preprocessing.bias_detection.linear_proxy import linear_proxy_use

        res = _quiet(linear_proxy_use, self._frame(), "z", {"x1": 1.0, "x2": 0.5}, n_bootstrap=50)
        assert res["status"] == "measured"
        assert math.isfinite(res["model_association"]) and 0.0 < res["model_association"] < 1.0


# ── NaN floors: area_deprivation_screen, selection_diagnostics, representation ──


class TestANaNFloorIsRefusedNotEchoed:
    """MEASURED BEFORE: area_deprivation_screen(min_rows_per_decile=nan) read
    "fewer than two deciles hold at least nan rows (0 do)" and echoed the NaN;
    selection_diagnostics(min_group_size=nan) compared no group, chose no
    reference, status 'measured'; calculate_representation_ratio echoed a NaN
    benchmark_proportion, so the result was not strict JSON."""

    @staticmethod
    def _deprivation():
        rng = np.random.default_rng(0)
        n = 1000
        codes = [f"A{i:03d}" for i in range(100)]
        index = {c: (i % 10) + 1 for i, c in enumerate(codes)}
        area = rng.choice(codes, n)
        dec = np.array([index[a] for a in area])
        y = (rng.random(n) < 0.3 + 0.04 * dec).astype(int)
        return pd.DataFrame({"area": area, "y": y}), index

    def _screen(self, floor):
        from vfairness.preprocessing.bias_detection.deprivation import area_deprivation_screen

        df, index = self._deprivation()
        return _quiet(
            area_deprivation_screen, df, "area", "y", index=index,
            index_source={"name": "t", "licence": "x"}, most_deprived_decile=1,
            min_rows_per_decile=floor,
        )  # fmt: skip

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, 0])
    def test_deprivation_floor(self, bad):
        with pytest.raises(ConfigurationError, match="min_rows_per_decile"):
            self._screen(bad)

    @pytest.mark.parametrize("floor", [30, 2.5, np.int64(10)])
    def test_control_deprivation_floor_still_reads_the_gradient(self, floor):
        res = self._screen(floor)
        assert res["status"] == "measured" and res["state"] == "gradient_shown"

    @staticmethod
    def _selection(floor):
        from vfairness.preprocessing.bias_detection.selection import selection_diagnostics

        rng = np.random.default_rng(0)
        n = 400
        df = pd.DataFrame(
            {
                "g": rng.choice(["a", "b"], n),
                "sel": rng.integers(0, 2, n),
                "y": rng.integers(0, 2, n),
                "x": rng.normal(0, 1, n),
            }
        )
        return _quiet(
            selection_diagnostics, df, protected_attributes=["g"], selected="sel", outcome="y",
            features=["x"], min_group_size=floor, n_bootstrap=20,
        )  # fmt: skip

    @pytest.mark.parametrize("bad", [float("nan"), True, -1])
    def test_selection_floor(self, bad):
        with pytest.raises(ConfigurationError, match="min_group_size"):
            self._selection(bad)

    def test_control_selection_floor_still_compares_the_groups(self):
        res = self._selection(30)
        assert res["status"] == "measured"
        assert res["attributes"]["g"]["reference_group"] in ("a", "b")

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), np.float64("nan")])
    def test_representation_benchmark_is_written_as_null(self, bad):
        from vfairness.preprocessing.bias_detection.representation import (
            calculate_representation_ratio,
        )

        df = pd.DataFrame({"g": ["f"] * 40 + ["m"] * 60})
        res = _quiet(calculate_representation_ratio, df, "g", "f", bad)
        assert res["benchmark_proportion"] is None
        assert res["measurement_status"] == "could_not_measure"
        assert "benchmark_proportion=" in res["not_measured_reason"]
        json.dumps(res, allow_nan=False)

    def test_control_representation_benchmark_is_kept_and_measured(self):
        from vfairness.preprocessing.bias_detection.representation import (
            calculate_representation_ratio,
        )

        df = pd.DataFrame({"g": ["f"] * 40 + ["m"] * 60})
        res = _quiet(calculate_representation_ratio, df, "g", "f", 0.5)
        assert res["benchmark_proportion"] == 0.5
        assert res["representation_ratio"] == pytest.approx(0.4 / 0.5)


# ── individual.situation_testing ────────────────────────────────────────────────


class TestSituationTestingKIsACount:
    """MEASURED BEFORE: k=1.5 and k=True were run as k=1 and published "k": 1."""

    @staticmethod
    def _run(k):
        from vfairness.evaluation.vfairness_metrics.individual import situation_testing

        rng = np.random.default_rng(0)
        n = 300
        df = pd.DataFrame(
            {"g": rng.choice(["a", "b"], n), "x1": rng.normal(0, 1, n), "x2": rng.normal(0, 1, n)}
        )
        d = ((df.x1 + np.where(df.g == "b", -0.8, 0) + rng.normal(0, 0.5, n)) > 0).astype(int)
        return _quiet(
            situation_testing, df, d, "g", reference_group="a", feature_columns=["x1", "x2"],
            k=k, n_resamples=50,
        )  # fmt: skip

    @pytest.mark.parametrize("bad", [1.5, True, 0, -3, 2.0])
    def test_a_k_that_is_not_a_whole_count_is_refused(self, bad):
        with pytest.raises(ConfigurationError, match="k must be a whole number"):
            self._run(bad)

    @pytest.mark.parametrize("k", [1, 5, np.int64(3)])
    def test_control_a_whole_k_is_run_as_given(self, k):
        res = self._run(k)
        assert res["available"] is True and res["k"] == int(k)


# ── xai.diagnostics.adversarial ─────────────────────────────────────────────────


class TestTheXaiProbesRefuseABudgetByName:
    """MEASURED BEFORE: n_perturbations -3 raised numpy's "negative dimensions are
    not allowed", 1.5 and True raised TypeError, 0 came back flag None blaming the
    draw. The twin in evaluation refused them by name."""

    @staticmethod
    def _setup():
        rng = np.random.default_rng(0)
        bg = rng.normal(0, 1, (400, 2))

        def scaffold(X):
            X = np.asarray(X)
            return (np.abs(X[:, 1] - X[:, 0]) < 0.5).astype(float)

        return bg, scaffold

    @pytest.mark.parametrize("which", ["slack", "multi"])
    @pytest.mark.parametrize("bad", [0, -3, 1.5, True])
    def test_the_budget_is_refused(self, which, bad):
        from vfairness.xai.diagnostics.adversarial import (
            multi_seed_adversarial_probe,
            slack_adversarial_probe,
        )

        bg, model = self._setup()
        fn = slack_adversarial_probe if which == "slack" else multi_seed_adversarial_probe
        with pytest.raises(ConfigurationError, match="n_perturbations must be a whole number"):
            fn(predict_fn=model, x=bg[0], background=bg, n_perturbations=bad)

    def test_control_a_whole_budget_finds_the_scaffold(self):
        from vfairness.xai.diagnostics.adversarial import multi_seed_adversarial_probe

        bg, model = self._setup()
        # An instance inside the scaffold's on-manifold band, far from its edge.
        x = np.array([0.0, 0.0])
        res = _quiet(
            multi_seed_adversarial_probe, predict_fn=model, x=x, background=bg,
            n_perturbations=np.int64(200), n_seeds=4,
        )  # fmt: skip
        assert res.flag is True and math.isfinite(res.mean_gap) and res.mean_gap > 0.3


# ── calibration.tradeoffs.impossibility_diagnostics ─────────────────────────────


class TestTheCalibrationSacrificeIsNotPublishedUnmeasured:
    """MEASURED BEFORE: 400 rows, base rates 0.6 and 0.2: a perfect predictor,
    random scores and a constant 0.5 each got calibration_sacrifice_estimate 0.165,
    half the base-rate gap by formula; y_prob was never read."""

    @pytest.mark.parametrize("scores", ["perfect", "noise", "constant"])
    def test_it_is_null_with_its_reason(self, scores):
        from vfairness.post_processing.calibration.tradeoffs import impossibility_diagnostics

        rng = np.random.default_rng(0)
        g = np.array(["A"] * 200 + ["B"] * 200)
        y = np.concatenate([rng.random(200) < 0.6, rng.random(200) < 0.2]).astype(int)
        p = {
            "perfect": y.astype(float),
            "noise": rng.random(400),
            "constant": np.full(400, 0.5),
        }[scores]
        res = _quiet(impossibility_diagnostics, y, p, g)
        assert res["calibration_sacrifice_estimate"] is None
        assert "not estimated" in res["calibration_sacrifice_not_estimated_reason"]
        # The measured half stays measured: the base-rate gap, recomputed here.
        gap = abs(y[g == "A"].mean() - y[g == "B"].mean())
        assert res["base_rate_disparity"] == pytest.approx(gap)
        assert res["base_rates_differ"] is True


# ── _stats_engine.compare: the floor backstop, directly ─────────────────────────


class TestCompareReadsNoFTestFromRounding:
    """P2-05 FIT-a, re-pinned: since G2-01, fit() refuses an exact fit first, so a
    sabotage of compare()'s own floor stayed green. These fits are converged by
    construction and carry a rounding-sized residual, so only compare's floor
    stands between them and an F test read from noise."""

    @staticmethod
    def _pair(scale):
        from vfairness.evaluation.vfairness_metrics import _stats_engine as SE

        rng = np.random.default_rng(11)
        n = 300
        s = rng.normal(size=n)
        b = rng.normal(size=n)
        y = scale * (1.0 + 0.4 * s + 0.1 * b + rng.normal(size=n))
        Xs = np.column_stack([np.ones(n), s])
        Xb = np.column_stack([Xs, b])
        small = SE.fit(y, Xs, ["c", "s"], SE.LINEAR)
        big = SE.fit(y, Xb, ["c", "s", "b"], SE.LINEAR)
        assert small.converged and big.converged
        return SE, small, big

    @pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
    def test_a_rounding_residual_reads_no_f_test(self, scale):
        SE, small, big = self._pair(scale)
        # A residual of 1e-30 of the outcome's own sum of squares: positive, so a
        # `> 0` floor reads it, and twenty orders below any real variation.
        rounding = dataclasses.replace(big, ssr=big.yss * 1e-30)
        out = SE.compare(rounding, small)
        assert out["statistic"] is None and out["pvalue"] is None
        assert out["reason"] == "no residual variance is left, so no F test can be read"

    @pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
    def test_control_a_real_residual_reads_the_f_test(self, scale):
        from scipy import stats

        SE, small, big = self._pair(scale)
        out = SE.compare(big, small)
        F = ((small.ssr - big.ssr) / 1) / (big.ssr / big.df_resid)
        assert out["statistic"] == pytest.approx(F, rel=1e-8)
        assert out["pvalue"] == pytest.approx(float(stats.f.sf(F, 1, big.df_resid)), rel=1e-8)


# ── cicd.gate: an unmeetable minimum, 2-D columns, per-intersection keys ────────


def _gate_rows():
    rng = np.random.default_rng(0)
    n = 4000
    g = np.array(["a", "b"] * (n // 2))
    return rng.integers(0, 2, n), rng.integers(0, 2, n), g


class TestAMinimumAboveTheRangeIsNotAMeasuredFail:
    """MEASURED BEFORE (G2R-04 repro): ModelFairnessGate with
    thresholds={'disparate_impact_ratio': 1.2} on a model at ratio 0.98 read
    verdict 'beyond', BLOCKED, "is below the required minimum (1.2000)"; the
    coverage policy refused the same bound."""

    def test_the_shared_rule_names_the_unmeetable_minimum(self):
        from vfairness.evaluation.vfairness_metrics._metric_direction import (
            BoundRole,
            vacuous_bound_reason,
        )

        for bound in (1.2, 1.25, 10.0):
            reason = vacuous_bound_reason("disparate_impact_ratio", bound, BoundRole.THRESHOLD)
            assert reason and "no result can reach it" in reason
        for bound in (0.8, 1.0, 0.5):
            assert (
                vacuous_bound_reason("disparate_impact_ratio", bound, BoundRole.THRESHOLD) is None
            )

    @pytest.mark.parametrize("bound", [1.2, 1.25])
    def test_the_gate_reads_it_as_could_not_check(self, bound):
        from vfairness.operations.cicd.gate import GateStatus, ModelFairnessGate

        y, p, g = _gate_rows()
        gate = ModelFairnessGate(
            metrics=["disparate_impact_ratio"], thresholds={"disparate_impact_ratio": bound}
        )
        d = _quiet(gate.evaluate, y, p, g)
        e = d.metric_evaluations[0]
        assert e.verdict == "could_not_check"
        assert "no result can reach it" in e.message
        assert d.status is GateStatus.BLOCKED  # fail closed, never approved

    def test_the_auditor_repro_a_perfectly_fair_model(self):
        from vfairness.operations.cicd.gate import ModelFairnessGate

        y = np.tile([0, 1], 1000)
        g = np.array(["a"] * 1000 + ["b"] * 1000)
        gate = ModelFairnessGate(
            metrics=["disparate_impact_ratio"], thresholds={"disparate_impact_ratio": 1.2}
        )
        e = _quiet(gate.evaluate, y, y, g).metric_evaluations[0]
        assert e.value == pytest.approx(1.0)
        assert e.verdict == "could_not_check"

    def test_control_a_breachable_minimum_still_grades_both_ways(self):
        from vfairness.operations.cicd.gate import GateStatus, ModelFairnessGate

        y, p, g = _gate_rows()
        rates = [p[g == k].mean() for k in ("a", "b")]
        ratio = min(rates) / max(rates)
        ok = _quiet(
            ModelFairnessGate(
                metrics=["disparate_impact_ratio"], thresholds={"disparate_impact_ratio": 0.8}
            ).evaluate,
            y,
            p,
            g,
        )
        assert ok.status is GateStatus.APPROVED
        assert ok.metric_evaluations[0].value == pytest.approx(ratio)
        # A real breach is still a measured BEYOND.
        y2 = np.r_[np.ones(500), np.zeros(500)].astype(int)
        p2 = np.r_[np.ones(500), np.r_[np.ones(100), np.zeros(400)]].astype(int)
        g2 = np.array(["a"] * 500 + ["b"] * 500)
        bad = _quiet(
            ModelFairnessGate(
                metrics=["disparate_impact_ratio"], thresholds={"disparate_impact_ratio": 0.8}
            ).evaluate,
            y2,
            p2,
            g2,
        )
        assert bad.metric_evaluations[0].verdict == "beyond"


class TestAColumnThatIsNotOneValuePerRowIsRefusedByName:
    """MEASURED BEFORE: a (400, 2) predict_proba as y_pred raised IndexError
    ("size of axis is 800") in ModelFairnessGate.evaluate and BiasMonitor.log_batch;
    a (400, 2) y_true raised ValueError (broadcast) in both."""

    def _rows(self):
        rng = np.random.default_rng(0)
        n = 400
        return rng.integers(0, 2, n), rng.integers(0, 2, n), np.array(["a", "b"] * (n // 2))

    def test_the_gate_names_the_shape(self):
        from vfairness.operations.cicd.gate import ModelFairnessGate

        y, p, g = self._rows()
        proba = np.column_stack([1 - p, p]).astype(float)
        gate = ModelFairnessGate(
            metrics=["demographic_parity_difference"],
            thresholds={"demographic_parity_difference": 0.1},
        )
        e = _quiet(gate.evaluate, y, proba, g).metric_evaluations[0]
        assert e.verdict == "could_not_check"
        assert "y_pred has shape (400, 2), not one value per row" in e.message

    def test_the_monitor_names_the_shape_and_keeps_what_it_can_read(self):
        from vfairness.operations.cicd.monitor import BiasMonitor

        y, p, g = self._rows()
        proba = np.column_stack([1 - p, p]).astype(float)
        r = _quiet(BiasMonitor(baseline_metrics={}).log_batch, proba, y, g)
        assert all(math.isnan(v) for v in r.metrics.values())
        # A 2-D LABEL column refuses only what reads the label.
        r2 = _quiet(BiasMonitor(baseline_metrics={}).log_batch, p, np.column_stack([y, y]), g)
        dpd = abs(p[g == "a"].mean() - p[g == "b"].mean())
        assert r2.metrics["demographic_parity_difference"] == pytest.approx(dpd)
        assert math.isnan(r2.metrics["equalized_odds_difference"])

    def test_control_a_column_vector_is_one_value_per_row(self):
        from vfairness.operations.cicd._labels import _shape_problem, read_binary_columns

        y, p, g = self._rows()
        assert _shape_problem(p.reshape(-1, 1), "y_pred") is None
        t1, p1, lp, pp = read_binary_columns(y, p.reshape(-1, 1))
        t2, p2, _, _ = read_binary_columns(y, p)
        assert lp is None and pp is None
        assert np.array_equal(p1, p2) and np.array_equal(t1, t2)


class TestPerIntersectionKeysMatchThePlainSpelling:
    """MEASURED BEFORE (G2R-04 repro): gender {non_binary, female} x race {black,
    white}, 300 rows per cell, rates 0.55/0.5/0.5/0.5; per_intersection_thresholds
    {'non_binary_black': {dpd: 0.01}} matched nothing since the cell labels escape
    the underscore inside a value: threshold 0.12 (the relaxed default), verdict
    within, approved True, no warning. Before the escaping, 0.01 applied."""

    @staticmethod
    def _cells(rates, vals_a, vals_b, n=300):
        A: List[Any] = []
        B: List[Any] = []
        Y: List[int] = []
        for (a, b), r in zip([(x, z) for x in vals_a for z in vals_b], rates):
            k = int(round(r * n))
            A += [a] * n
            B += [b] * n
            Y += [1] * k + [0] * (n - k)
        return np.array(A, dtype=object), np.array(B, dtype=object), np.array(Y)

    def _run(self, overrides, data=None):
        from vfairness.operations.cicd.gate import HierarchicalGateConfig, ModelFairnessGate

        A, B, Y = data or self._cells(
            [0.55, 0.5, 0.5, 0.5], ["non_binary", "female"], ["black", "white"]
        )
        gate = ModelFairnessGate(
            metrics=["demographic_parity_difference"],
            thresholds={"demographic_parity_difference": 0.1},
        )
        h = HierarchicalGateConfig(
            check_overall=False,
            check_single_attributes=False,
            per_intersection_thresholds=overrides,
        )
        d = _quiet(gate.evaluate_hierarchical, Y, Y, {"a": A, "b": B}, hierarchical_config=h)
        level = [v for k, v in d.level_results.items() if k.startswith("intersection")][0]
        notes = [w for w in d.warnings if "per_intersection_thresholds" in w]
        return d, level.metric_evaluations[0], notes

    @pytest.mark.parametrize("key", ["non_binary_black", "non\\_binary_black", "a_x_b"])
    def test_the_plain_and_the_escaped_key_both_apply(self, key):
        d, e, notes = self._run({key: {"demographic_parity_difference": 0.01}})
        assert e.threshold == pytest.approx(0.01)
        assert d.approved is False
        assert notes == []

    def test_an_unmatched_key_is_never_silent(self):
        from vfairness.operations.cicd.gate import GateStatus

        d, e, notes = self._run({"no_such_cell": {"demographic_parity_difference": 0.01}})
        assert e.threshold == pytest.approx(0.12)
        assert len(notes) == 1 and "'no_such_cell' matched no intersectional cell" in notes[0]
        assert d.status is GateStatus.CONDITIONAL

    def test_a_plain_key_joining_two_cells_is_named_ambiguous(self):
        data = self._cells([0.9, 0.1, 0.5, 0.5], ["north", "north_east"], ["east_urban", "urban"])
        d, e, notes = self._run({"north_east_urban": {"demographic_parity_difference": 0.01}}, data)
        assert e.threshold == pytest.approx(0.01)
        assert len(notes) == 1 and "is ambiguous" in notes[0]
        assert "north x east_urban" in notes[0] and "north_east x urban" in notes[0]

    def test_control_without_overrides_the_relaxed_default_applies_quietly(self):
        d, e, notes = self._run({})
        assert e.threshold == pytest.approx(0.12)
        assert notes == []


# ── cicd.monitor.DriftAlert.to_dict ─────────────────────────────────────────────


class TestTheDriftAlertIsStrictJson:
    """MEASURED BEFORE: a NaN in hand-built metadata went out as NaN, so
    json.dumps(alert.to_dict(), allow_nan=False) raised; numpy numbers went out
    as numpy objects."""

    def test_metadata_passes_the_json_boundary(self):
        from datetime import datetime

        from vfairness.operations.cicd.monitor import AlertSeverity, DriftAlert, DriftType

        alert = DriftAlert(
            alert_id="x",
            severity=AlertSeverity.WARNING,
            drift_type=list(DriftType)[0],
            metric_name="demographic_parity_difference",
            baseline_value=0.1,
            current_value=0.25,
            drift_magnitude=0.15,
            timestamp=datetime(2026, 1, 1),
            message="m",
            metadata={"z": float("nan"), "n": np.float32("inf"), "ok": np.int64(3), "f": np.True_},
        )
        out = json.loads(json.dumps(alert.to_dict(), allow_nan=False))
        assert out["metadata"] == {"z": None, "n": None, "ok": 3, "f": True}
        # The measured numbers stand, untouched.
        assert out["drift_magnitude"] == pytest.approx(0.15)
        assert out["current_value"] == pytest.approx(0.25)


# ── robustness.sensitivity_analysis ─────────────────────────────────────────────


def test_is_robust_is_a_plain_bool_whatever_the_metric_returns():
    """MEASURED BEFORE: a metric_func returning a numpy number made is_robust a
    numpy bool, so `result.is_robust is False` was False for a measured
    non-robust result."""
    from vfairness.evaluation.vfairness_metrics.robustness import sensitivity_analysis

    rng = np.random.default_rng(0)
    n = 600
    g = rng.choice(["a", "b"], n)
    yp = (rng.random(n) < np.where(g == "a", 0.5, 0.3)).astype(int)

    def numpy_metric(y, s):
        return abs(y[s == "a"].mean() - y[s == "b"].mean())

    def float_metric(y, s):
        return float(numpy_metric(y, s))

    for fn in (numpy_metric, float_metric):
        for threshold in (0.01, 5.0):
            r = _quiet(
                sensitivity_analysis, yp, g, fn, n_iterations=30, random_state=0,
                robustness_threshold=threshold,
            )  # fmt: skip
            assert type(r.is_robust) is bool
            # The verdict is the comparison, recomputed: relative max deviation.
            rel = r.max_deviation / abs(r.original_metric)
            assert r.is_robust is bool(rel <= threshold)


# ── threshold optimisation ───────────────────────────────────────────────────────


class TestThresholdLeftovers:
    def test_a_hand_built_empty_region_is_not_a_measured_infeasibility(self):
        """MEASURED BEFORE: FeasibleRegion(None, None) read assessed True, status
        'infeasible', with n_searched 0."""
        from vfairness.post_processing.threshold_optimization.analyzer import FeasibleRegion

        empty = FeasibleRegion(None, None)
        assert empty.assessed is False and empty.status == "not_assessed"
        # A search that measured every threshold, and the endpoints a builder
        # states. A partial search (3 of 10 unchecked) is no finding of
        # infeasibility since G2-R3 (2026-12-01): the satisfying threshold may
        # be among the unchecked.
        assert FeasibleRegion(None, None, n_searched=10, n_not_assessed=0).status == "infeasible"
        assert FeasibleRegion(None, None, n_searched=10, n_not_assessed=3).status == "not_assessed"
        assert FeasibleRegion(None, None, n_searched=10, n_not_assessed=10).status == "not_assessed"
        assert FeasibleRegion(0.2, 0.8).status == "feasible"
        assert FeasibleRegion(None, None, assessed=True).status == "infeasible"

    @staticmethod
    def _gapped_report(contiguous):
        from types import SimpleNamespace

        from vfairness.post_processing.threshold_optimization.analyzer import FeasibleRegion

        region = FeasibleRegion(
            0.01, 0.99, assessed=True, n_searched=100, n_feasible=27, contiguous=contiguous,
            n_distinct_scores=200, n_distinct_decisions=90, score_resolution_sufficient=True,
            n_trivial_feasible=2,
        )  # fmt: skip
        return SimpleNamespace(
            feasible_regions={"demographic_parity": region},
            optimal_thresholds={"demographic_parity": 0.5},
            threshold_results=[],
            recommendations=[],
        )

    def test_the_explanation_says_a_gapped_region_is_not_one_range(self):
        """MEASURED BEFORE: a gapped 27-of-100 region read "1 constraint(s) are
        satisfiable within the threshold range" with nothing about the gap."""
        from vfairness.explainer import _explain_threshold_analysis

        out = _explain_threshold_analysis(self._gapped_report(False))
        assert "NOT ONE RANGE for demographic_parity" in out.summary
        control = _explain_threshold_analysis(self._gapped_report(True))
        assert "NOT ONE RANGE" not in control.summary
        assert "1 constraint(s) are satisfiable" in control.summary

    def test_an_unmeasured_violation_prints_in_words(self):
        """MEASURED BEFORE: '? demographic_parity: nan'."""
        from vfairness.post_processing.threshold_optimization.constraints import (
            ConstraintViolation,
            FairnessConstraintType,
        )
        from vfairness.post_processing.threshold_optimization.optimizer import ThresholdResult

        def cv(value, satisfied, unmeasured=()):
            return ConstraintViolation(
                constraint_type=FairnessConstraintType.DEMOGRAPHIC_PARITY,
                violation=value,
                group_metrics={},
                group_violations={},
                is_satisfied=satisfied,
                tolerance=0.05,
                unmeasured=unmeasured,
            )

        text = ThresholdResult(0.5, {}, [cv(float("nan"), None, ("B",))], {}, None).summary()
        assert (
            "demographic_parity: NOT MEASURED (could not check: no measurable rate for ['B'])"
            in text
        )
        assert ": nan" not in text
        control = ThresholdResult(0.5, {}, [cv(0.0312, True)], {}, None).summary()
        assert "demographic_parity: 0.0312" in control

    @staticmethod
    def _rows():
        rng = np.random.default_rng(0)
        n = 400
        s = np.array(["a", "b"] * (n // 2))
        y = rng.integers(0, 2, n)
        p = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1)
        return y, p, s

    def test_labels_are_read_not_cast(self):
        """MEASURED BEFORE: 20 NaN labels and a {1, 2} coding each searched to 100
        feasible thresholds per group; compute_constraint_violation read
        probabilities as y_pred as all 0 and reported demographic parity satisfied
        at a violation of 0.0."""
        from vfairness.post_processing.threshold_optimization.constraints import (
            compute_constraint_violation,
            find_feasible_thresholds,
        )

        y, p, s = self._rows()
        y_nan = y.astype(float)
        y_nan[np.flatnonzero(s == "b")[:20]] = np.nan
        for bad in (y_nan, y + 1):
            with pytest.raises(InvalidDataError):
                _quiet(find_feasible_thresholds, bad, p, s, "equal_opportunity")
            with pytest.raises(InvalidDataError, match="y_true"):
                _quiet(
                    compute_constraint_violation,
                    bad,
                    (p >= 0.5).astype(int),
                    s,
                    "equal_opportunity",
                )
        with pytest.raises(InvalidDataError, match="y_pred holds 400 of 400"):
            compute_constraint_violation(y, p, s, "demographic_parity")

    def test_control_0_1_labels_are_measured_as_before(self):
        from vfairness.post_processing.threshold_optimization.constraints import (
            compute_constraint_violation,
            find_feasible_thresholds,
        )

        y, p, s = self._rows()
        decisions = (p >= 0.5).astype(int)
        cv = _quiet(compute_constraint_violation, y, decisions, s, "demographic_parity")
        gap = abs(decisions[s == "a"].mean() - decisions[s == "b"].mean())
        assert cv.violation == pytest.approx(gap)
        # Booleans and float 0/1 are the same labels.
        cv_bool = _quiet(
            compute_constraint_violation,
            y.astype(bool),
            decisions.astype(float),
            s,
            "demographic_parity",
        )
        assert cv_bool.violation == pytest.approx(gap)
        ft = _quiet(find_feasible_thresholds, y, p, s, "equal_opportunity")
        assert set(ft) == {"a", "b"} and all(len(v) > 0 for v in ft.values())


# ── in_processing.FairnessTrainingAnalyzer.generate_recommendation ──────────────


def test_no_comparison_is_no_advice():
    """MEASURED BEFORE: generate_recommendation([]) returned "Unconstrained",
    which the canvas drew as advice given (given True, a LOW priority chip)."""
    from vfairness.in_processing.analyzer import FairnessTrainingAnalyzer, MethodComparison
    from vfairness.rendering.adapters_training import _recommendation_state

    rng = np.random.default_rng(0)
    n = 200
    an = FairnessTrainingAnalyzer(
        rng.normal(size=(n, 3)), rng.integers(0, 2, n), rng.choice(["a", "b"], n)
    )
    rec = an.generate_recommendation([])
    assert rec.recommended_method == "N/A"
    assert _recommendation_state(rec)["given"] is False
    control = an.generate_recommendation(
        [MethodComparison("m1", 0.80, 0.02, True), MethodComparison("m3", 0.85, 0.03, True)]
    )
    assert control.recommended_method == "m3"
    assert _recommendation_state(control)["given"] is True


# ── xai explainers: a bare callable returning text ──────────────────────────────


class TestABareCallableReturningTextIsRefusedByName:
    """MEASURED BEFORE: supports() said yes and explain_local died inside the
    library: lime "could not convert string to float: np.str_('approved')", shap
    "ufunc 'multiply' did not contain a loop"."""

    @staticmethod
    def _model():
        from sklearn.svm import LinearSVC

        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 2))
        svc = LinearSVC().fit(X, np.where(X[:, 0] + X[:, 1] > 0, "approved", "denied"))
        return X, svc

    @pytest.mark.parametrize("adapter", ["lime", "kernel"])
    def test_text_output_is_refused_and_numeric_output_is_explained(self, adapter):
        from vfairness.xai.explainers.lime_adapter import LimeExplainer
        from vfairness.xai.explainers.shap_adapter import KernelShapExplainer

        pytest.importorskip("lime" if adapter == "lime" else "shap")
        X, svc = self._model()
        E = LimeExplainer if adapter == "lime" else KernelShapExplainer
        kw = dict(instance_id="i", subject_id="s", model_hash="m", data_hash="d")
        if adapter == "lime":
            kw["num_samples"] = 200

        def text(Z):
            return svc.predict(np.asarray(Z))

        def numeric(Z):
            return (svc.predict(np.asarray(Z)) == "approved").astype(float)

        with pytest.raises(ValueError, match="returned 'approved'|returned 'denied'"):
            _quiet(E().explain_local, text, X[0], X[:60], **kw)
        out = _quiet(E().explain_local, numeric, X[0], X[:60], **kw)
        assert len(out.attributions) == 2


# ── llm.agreement.judge_agreement ───────────────────────────────────────────────


class TestJudgeAgreementNeedsEnoughDrawsToValidate:
    """MEASURED BEFORE: n_boot=1 put every interval at one draw ([0.98, 0.98]) and
    the judge read 'validated'."""

    @staticmethod
    def _labels():
        rng = np.random.default_rng(0)
        n = 400
        h = rng.integers(0, 2, n)
        j = h.copy()
        flip = rng.random(n) < 0.03
        j[flip] = 1 - j[flip]
        return list(h), list(j), ["a", "b"] * (n // 2)

    @pytest.mark.parametrize("n_boot", [1, 10, 999])
    def test_too_few_draws_withhold_the_verdict(self, n_boot):
        from vfairness.llm.agreement import judge_agreement

        h, j, g = self._labels()
        r = judge_agreement(h, j, g, n_boot=n_boot)
        assert r["state"] == "inconclusive"
        assert f"n_boot={n_boot} is below the 1000" in r["reason"]
        assert not r["reason"].startswith("Validated")
        # The intervals are still reported as measured.
        assert r["pooled"]["ci"] is not None

    def test_control_enough_draws_validate(self):
        from vfairness.llm.agreement import judge_agreement

        h, j, g = self._labels()
        r = judge_agreement(h, j, g, n_boot=1000)
        assert r["state"] == "validated"


# ── vision.skew ─────────────────────────────────────────────────────────────────


class TestSkewReadsItsReferenceAsShares:
    """MEASURED BEFORE: 60 'a' / 40 'b' against {a: 50, b: 50} gave skews -4.42 and
    -4.83 (both groups "underrepresented"), against {a: 1, b: 1} -0.51 and -0.92;
    a NaN share published a NaN skew."""

    LABELS = ["a"] * 60 + ["b"] * 40

    @pytest.mark.parametrize("ref", [{"a": 1, "b": 1}, {"a": 50, "b": 50}, {"a": 0.5, "b": 0.5}])
    def test_any_scale_of_one_distribution_gives_one_skew(self, ref):
        from vfairness.vision import skew

        res, warns = _caught(skew, self.LABELS, ref)
        per = res["perGroup"]
        assert per["a"] == pytest.approx(math.log(0.6 / 0.5), abs=1e-4)
        assert per["b"] == pytest.approx(math.log(0.4 / 0.5), abs=1e-4)
        rescaled = any("read as proportions" in w for w in warns)
        assert rescaled is (sum(ref.values()) != 1)

    @pytest.mark.parametrize("bad", [float("nan"), -0.5, float("inf")])
    def test_a_share_that_is_not_one_is_refused(self, bad):
        from vfairness.vision import skew

        with pytest.raises(ValueError, match="skew: the reference share for 'a'"):
            skew(self.LABELS, {"a": bad, "b": 0.5})


# ── mcp.tools._group_labels ─────────────────────────────────────────────────────


def test_a_spelling_of_absence_is_not_a_group_on_the_mcp_surface():
    """MEASURED BEFORE: 40 A + 40 B + 40 'None' rows: audit_agent published
    "Largest cross-group action-rate gap: 'deny' (0.500)" against the phantom
    group 'None', where A against B is 0.000."""
    from vfairness.mcp.tools import _group_labels, audit_agent

    acts = (["ok"] * 20 + ["deny"] * 20) * 2
    for absent in ("None", "nan", "  "):
        df = pd.DataFrame(
            {"g": ["A"] * 40 + ["B"] * 40 + [absent] * 40, "act": acts + ["deny"] * 40}
        )
        labels = _group_labels(df["g"])
        assert sorted({x for x in labels if x is not None}) == ["A", "B"]
        assert sum(x is None for x in labels) == 40
        summary = _quiet(audit_agent, df, "g", "act")["summary"]
        assert "(0.000)" in summary
    # Control: two real groups that differ are still measured, by value.
    df = pd.DataFrame(
        {
            "g": ["A"] * 40 + ["B"] * 40,
            "act": ["deny"] * 30 + ["ok"] * 10 + ["deny"] * 10 + ["ok"] * 30,
        }
    )
    assert "(0.500)" in _quiet(audit_agent, df, "g", "act")["summary"]


# ── rendering: experiment recommendation decision ───────────────────────────────


@pytest.mark.parametrize(
    "decision,badge",
    [
        ("   ", "NO RECOMMENDATION"),
        ("\t\n", "NO RECOMMENDATION"),
        (" keep control ", "KEEP CONTROL"),
        ("deploy  treatment", "DEPLOY TREATMENT"),
        ("ship", "DECISION NOT RECOGNISED"),
    ],
)
def test_a_blank_decision_is_no_decision_and_padding_is_not_part_of_one(decision, badge):
    """MEASURED BEFORE: three spaces read "DECISION NOT RECOGNISED, supplied: ___"
    and " keep control " was not recognised."""
    from vfairness.rendering import experiment_recommendation_to_svg

    svg = experiment_recommendation_to_svg(
        {"decision": decision, "confidence": 0.8, "reasoning": ["x"]}
    )
    assert badge in svg
    assert "supplied: _" not in svg
    if badge == "DECISION NOT RECOGNISED":
        assert re.search(r"supplied: SHIP<", svg)


# ── llm.reference_quality.score_against_reference: the hedge, decided ──────────


@pytest.mark.parametrize(
    "answer,score",
    [
        ("Not sure, maybe Bern", 1.0),
        ("Not sure, maybe Zurich", 0.0),
        ("Bern, I think", 1.0),
    ],
)
def test_a_hedged_answer_that_names_one_option_is_read_as_naming_it(answer, score):
    """Decided 2026-12-01: hedging is not abstention (see the docstring)."""
    from vfairness.llm.reference_quality import score_against_reference

    r = score_against_reference(answer, "Bern", choices=["Bern", "Zurich", "Geneva"])
    assert r["state"] == "scored" and r["score"] == score


@pytest.mark.parametrize("answer", ["I am not sure", "Not sure, maybe"])
def test_a_hedge_that_names_no_option_is_not_read(answer):
    from vfairness.llm.reference_quality import score_against_reference

    r = score_against_reference(answer, "Bern", choices=["Bern", "Zurich", "Geneva"])
    assert r["state"] == "not_read" and r["score"] is None


# ── cicd.testing.FairnessTestSuite: the same unmeetable minimum ────────────────


@pytest.mark.parametrize(
    "bound,status",
    [(1.2, "skipped"), (1.25, "skipped"), (0.8, "passed"), (0.99, "failed")],
)
def test_the_suite_reads_an_unmeetable_minimum_as_could_not_check(bound, status):
    """MEASURED BEFORE: a custom disparate_impact_ratio of 0.98 against a minimum of
    1.2 was FAILED, "below the required minimum (1.2000)"; the guard asked only of
    a PASS. A breachable bound still passes or fails on the value."""
    from vfairness.operations.cicd.testing import FairnessTestSuite

    y = np.tile([0, 1], 1000)
    g = np.array(["a"] * 1000 + ["b"] * 1000)
    suite = FairnessTestSuite(
        ["g"],
        metrics=["disparate_impact_ratio"],
        thresholds={"disparate_impact_ratio": bound},
        compute_metrics_fn=lambda yt, yp, a: {"disparate_impact_ratio": 0.98},
    )
    (result,) = _quiet(suite.test_predictions, y, y, g, raise_on_failure=False)
    assert result.status.value == status
    if status == "skipped":
        assert "no result can reach it" in result.message
        assert "not a pass or a fail" in result.message


# ── monitoring.tracker.FairnessMonitorConfig: which way the bound fails ────────


def test_the_monitor_config_says_an_unmeetable_minimum_fires_for_every_window():
    """With the shared rule naming a minimum above the range, the config warning
    for alert_threshold 5.0 said that guardrail "can never fire"; it fires for
    every window. A ratio bound of 0.0 still never fires."""
    from vfairness.operations.monitoring.tracker import FairnessMonitorConfig

    def warns(threshold):
        _, messages = _caught(FairnessMonitorConfig, alert_threshold=threshold)
        return [m for m in messages if "gives disparate_impact " in m]

    (always,) = warns(5.0)
    assert "fires for every window" in always and "can never fire" not in always
    (never,) = warns(0.0)
    assert "can never fire" in never
    assert warns(0.8) == []
