"""G2-R2 batch 04 (2026-12-01): the defects a second examiner found in the G2-R fixes.

Each class pins one unit beside a HEALTHY CONTROL that asserts real data is still
measured, so a guard that refuses everything cannot pass. The measured "before" is
in each docstring; the sabotage of each fix is in
docs/surface-grading-2026-12-01-fix-g2r2-04.json.
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import pytest


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def _caught(fn, *a, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn(*a, **kw)
    return out, [str(w.message) for w in rec]


# ── cicd._labels.read_binary_columns: one value per row ────────────────────────


def _rows(n=400):
    rng = np.random.default_rng(0)
    return rng.integers(0, 2, n), rng.integers(0, 2, n), np.array(["a", "b"] * (n // 2))


def _hand_dpd(p, g):
    # Recomputed from the 0/1 decisions themselves, not from any library reader.
    return abs(np.mean(p[g == "a"]) - np.mean(p[g == "b"]))


def _gate_dpd(y_true, y_pred, g):
    from vfairness.operations.cicd.gate import ModelFairnessGate

    gate = ModelFairnessGate(
        metrics=["demographic_parity_difference"],
        thresholds={"demographic_parity_difference": 0.1},
    )
    return _quiet(gate.evaluate, y_true, y_pred, g).metric_evaluations[0]


def _suite_dpd(y_true, y_pred, g):
    from vfairness.operations.cicd.testing import FairnessTestSuite

    suite = FairnessTestSuite(["g"], thresholds={"demographic_parity_difference": 0.1})
    (result,) = [
        r
        for r in _quiet(suite.test_predictions, y_true, y_pred, g, raise_on_failure=False)
        if r.metric_name == "demographic_parity_difference"
    ]
    return result


def _monitor(y_true, y_pred, g):
    from vfairness.operations.cicd.monitor import BiasMonitor

    return _quiet(BiasMonitor(baseline_metrics={}).log_batch, y_pred, y_true, g).metrics


# Every shape that holds one value per row, written the ways callers write it.
_ONE_PER_ROW = {
    "1-D": lambda v: v,
    "row vector (1, n)": lambda v: v.reshape(1, -1),
    "column vector (n, 1)": lambda v: v.reshape(-1, 1),
    "(n, 1, 1)": lambda v: v.reshape(-1, 1, 1),
    "one-row DataFrame": lambda v: pd.DataFrame(v.reshape(1, -1)),
    "one-column DataFrame": lambda v: pd.DataFrame({"p": v}),
    "list": lambda v: v.tolist(),
}
# And every shape that does not: two axes longer than one.
_NOT_ONE_PER_ROW = {
    "predict_proba (n, 2)": lambda v: np.column_stack([1 - v, v]).astype(float),
    "two rows (2, n)": lambda v: np.vstack([v, v]),
    "(1, n, 2)": lambda v: np.stack([1 - v, v], axis=-1)[None],
    "two-column DataFrame": lambda v: pd.DataFrame({"p0": 1 - v, "p1": v}),
}


class TestARowVectorIsOneValuePerRow:
    """MEASURED BEFORE (G2-R2): 400 rows, hand dpd 0.0200. A (1, 400) row vector of
    0/1 decisions, which the three callers measured as 0.0200 before the G2 shape
    rule, read as ONE NaN row: ModelFairnessGate.evaluate and
    FairnessTestSuite.test_predictions raised IndexError ("size of axis is 1 but
    ... boolean axis is 400") and BiasMonitor.log_batch reported dpd NaN, naming
    the shape. A (2, 400) matrix was refused by name but still raised IndexError
    in the gate and the suite, because the NaN column took its length from the
    matrix's first axis."""

    @pytest.mark.parametrize("shape", sorted(_ONE_PER_ROW))
    def test_the_gate_measures_it(self, shape):
        y, p, g = _rows()
        e = _gate_dpd(y, _ONE_PER_ROW[shape](p), g)
        assert e.verdict != "could_not_check", e.message
        assert e.value == pytest.approx(_hand_dpd(p, g), abs=1e-12)
        assert e.value == pytest.approx(0.0200, abs=1e-9)

    @pytest.mark.parametrize("shape", sorted(_ONE_PER_ROW))
    def test_the_suite_measures_it(self, shape):
        y, p, g = _rows()
        r = _suite_dpd(y, _ONE_PER_ROW[shape](p), g)
        assert r.status.value == "passed", r.message
        assert r.actual_value == pytest.approx(_hand_dpd(p, g), abs=1e-12)

    @pytest.mark.parametrize("shape", sorted(_ONE_PER_ROW))
    def test_the_monitor_measures_it(self, shape):
        y, p, g = _rows()
        m = _monitor(y, _ONE_PER_ROW[shape](p), g)
        assert m["demographic_parity_difference"] == pytest.approx(_hand_dpd(p, g), abs=1e-12)
        # The label column in the same shape is read as labels too.
        m2 = _monitor(_ONE_PER_ROW[shape](y), p, g)
        assert math.isfinite(m2["equalized_odds_difference"])
        assert m2["equalized_odds_difference"] == pytest.approx(
            _monitor(y, p, g)["equalized_odds_difference"], abs=1e-12
        )

    @pytest.mark.parametrize("shape", sorted(_NOT_ONE_PER_ROW))
    def test_a_matrix_is_refused_by_name_on_all_three(self, shape):
        y, p, g = _rows()
        bad = _NOT_ONE_PER_ROW[shape](p)
        e = _gate_dpd(y, bad, g)
        assert e.verdict == "could_not_check"
        assert "not one value per row" in e.message
        r = _suite_dpd(y, bad, g)
        assert r.status.value == "skipped" and "not one value per row" in r.message
        assert math.isnan(_monitor(y, bad, g)["demographic_parity_difference"])

    def test_a_label_matrix_refuses_only_what_reads_the_label(self):
        y, p, g = _rows()
        m = _monitor(np.vstack([y, y]), p, g)
        assert m["demographic_parity_difference"] == pytest.approx(_hand_dpd(p, g))
        assert math.isnan(m["equalized_odds_difference"])
        assert _gate_dpd(np.vstack([y, y]), p, g).value == pytest.approx(_hand_dpd(p, g))

    def test_the_reader_keeps_the_rows_of_the_group_column(self):
        from vfairness.operations.cicd._labels import _shape_problem, read_binary_columns

        y, p, _ = _rows()
        for shape, make in _ONE_PER_ROW.items():
            assert _shape_problem(make(p), "y_pred") is None, shape
            t1, p1, lp, pp = read_binary_columns(y, make(p))
            assert lp is None and pp is None and np.array_equal(p1, p), shape
        for shape, make in _NOT_ONE_PER_ROW.items():
            _, p1, _, pp = read_binary_columns(y, make(p), 400)
            assert pp and "not one value per row" in pp and p1.shape == (400,), shape
            assert np.isnan(p1).all()


# ── experimentation: the cluster-level test holds its level ────────────────────


def _cluster_frames(seed, n_treated, n_control, sizes=(40, 40), effect=0.0, binary=False):
    """Whole clusters randomised; a cluster effect N(0, 1) on the outcome's scale
    (the logit for a binary outcome); rows alternate between groups f and m."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_treated + n_control):
        treated = c < n_treated
        m = int(rng.integers(sizes[0], sizes[1] + 1))
        lin = rng.normal(0, 1) + (effect if treated else 0.0)
        for i in range(m):
            if binary:
                y = float(rng.random() < 1 / (1 + math.exp(-lin)))
            else:
                y = lin + rng.normal(0, 1)
            rows.append({"cl": c, "g": "f" if i % 2 else "m", "t": int(treated), "y": y})
    df = pd.DataFrame(rows)
    return df[df.t == 0].drop(columns="t"), df[df.t == 1].drop(columns="t")


def _cluster_run(c, t, seed, correction="none"):
    from vfairness.operations.experimentation.experiment import (
        DesignType,
        ExperimentConfig,
        FairnessExperiment,
    )

    cfg = ExperimentConfig(
        design_type=DesignType.CLUSTER,
        cluster_column="cl",
        n_bootstrap=50,
        random_state=seed,
        min_group_size=2,
        correction_method=correction,
    )
    return _quiet(FairnessExperiment(c, t, ["g"], "y", config=cfg).run_full_analysis)


class TestTheClusterTestHoldsItsLevelAtUnequalClusterCounts:
    """MEASURED BEFORE (G2-R2), 2,000 null runs each, Welch's t on cluster means: at
    2 treated v 10 control clusters of 40 the overall test rejected 0.097 and the
    95% interval missed 0.097, per intersection 0.099, heterogeneity false
    positives 0.112; 10 v 2 0.101; binary 2 v 8 0.101. Welch estimates the
    variance of a 2-cluster arm from one degree of freedom and its
    Satterthwaite df does not carry that. After, the pooled t on cluster means
    (2,000 runs per design, see the wave file): every design within 0.040 to
    0.062. Here 300 runs per design, nominal 15, bound 27 (above 0.09 fails)."""

    @pytest.mark.parametrize(
        "n_t,n_c,binary",
        [(2, 10, False), (10, 2, False), (2, 8, True)],
        ids=["2v10", "10v2", "bin2v8"],
    )
    def test_no_effect_rejects_at_about_alpha(self, n_t, n_c, binary):
        rej = miss = het = ix = ix_n = 0
        for seed in range(300):
            sizes = (20, 200) if binary else (40, 40)
            r = _cluster_run(*_cluster_frames(seed, n_t, n_c, sizes, binary=binary), seed)
            rej += r.overall_p_value < 0.05
            lo, hi = r.overall_ci
            miss += not (lo <= 0.0 <= hi)
            # The interval is the inverted test: they cannot disagree.
            assert (not (lo <= 0.0 <= hi)) == (r.overall_p_value < 0.05)
            het += bool(r.heterogeneity_detected)
            for e in r.intersection_effects:
                ix_n += 1
                ix += e.p_value < 0.05
        assert rej <= 27 and miss <= 27, (rej, miss)
        assert het <= 27, het
        assert ix <= 0.09 * ix_n, (ix, ix_n)

    def test_the_cluster_result_is_the_pooled_t_on_cluster_means_recomputed(self):
        # The cluster randomisation test since G2-R3 (2026-12-01): the pooled t
        # failed at unequal cluster sizes. The name is kept for the wave files.
        from tests.test_fix_g2r3_stats_experiments import cluster_values, reference_p

        def _ref(tf, cf, shift=0.0):
            rows_t = [g.y.to_numpy(float) for _, g in tf.groupby("cl")]
            rows_c = [g.y.to_numpy(float) for _, g in cf.groupby("cl")]
            m, s = cluster_values(rows_t + rows_c)
            return reference_p(m, s, [True] * len(rows_t) + [False] * len(rows_c), shift)

        c, t = _cluster_frames(3, 3, 8, sizes=(10, 120), effect=0.7)
        r = _cluster_run(c, t, 3)
        mt, mc = t.groupby("cl").y.mean(), c.groupby("cl").y.mean()
        assert r.overall_effect == pytest.approx(mt.mean() - mc.mean(), abs=1e-12)
        assert r.overall_p_value == pytest.approx(_ref(t, c), abs=1e-12)
        lo, hi = r.overall_ci
        eps = 1e-5 * (hi - lo)
        assert _ref(t, c, lo + eps) >= 0.05 > _ref(t, c, lo - eps)
        assert _ref(t, c, hi - eps) >= 0.05 > _ref(t, c, hi + eps)
        for e in r.intersection_effects:
            tc, cc = t[t.g == e.intersection[0]], c[c.g == e.intersection[0]]
            assert e.p_value == pytest.approx(_ref(tc, cc), abs=1e-12)
        assert "randomisation test" in r.metadata["cluster_test"]

    def test_the_spillover_test_holds_its_level_at_unequal_cluster_counts(self):
        """The same Welch t on cluster means sat in ExperimentAnalysis.
        spillover_detection; it called the same pooled t, and since G2-R3 the same
        cluster randomisation test. No spillover, 2 pure-control against 10 mixed
        clusters, 300 runs, nominal 15."""
        from tests.test_fix_g2r3_stats_experiments import cluster_values, reference_p
        from vfairness.operations.experimentation.analysis import ExperimentAnalysis
        from vfairness.operations.experimentation.experiment import (
            ExperimentConfig,
            FairnessExperiment,
        )

        hits = 0
        for seed in range(300):
            rng = np.random.default_rng(seed)
            n_pure, k, rows = 2, 12, 40
            cl = np.repeat(np.arange(k), rows)
            mixed = cl >= n_pure
            treated = mixed & (np.tile(np.arange(rows), k) % 2 == 0)
            y = np.repeat(rng.normal(0, 0.5, k), rows) + rng.normal(0, 1, len(cl))
            df = pd.DataFrame({"cl": cl, "g": "f", "t": treated.astype(int), "y": y})
            c, t = df[df.t == 0].drop(columns="t"), df[df.t == 1].drop(columns="t")
            exp = FairnessExperiment(
                c, t, ["g"], "y", config=ExperimentConfig(n_bootstrap=50, min_group_size=1)
            )
            out = _quiet(ExperimentAnalysis(None, experiment=exp).spillover_detection, "cl")
            if seed == 0:
                m, s = cluster_values([g.y.to_numpy(float) for _, g in c.groupby("cl")])
                expected = reference_p(m, s, [k >= 2 for k in range(12)])
                assert out["p_value"] == pytest.approx(expected, abs=1e-6)
            hits += bool(out["spillover_detected"])
        assert hits <= 27, hits

    def test_control_a_real_effect_is_still_found_at_unequal_counts(self):
        """Healthy control: an effect of 2.5 cluster sd at 3 v 8 clusters of 40 is
        found (the pooled t's power there is 0.90 by the noncentral t, df 9), and
        the interval covers it."""
        found = cover = 0
        for seed in range(60):
            r = _cluster_run(*_cluster_frames(seed, 3, 8, effect=2.5), seed)
            found += r.overall_p_value < 0.05
            lo, hi = r.overall_ci
            cover += lo <= 2.5 <= hi
        assert found >= 46, found
        assert cover >= 51, cover


# ── monitoring.tracker.FairnessMonitorConfig: which way each bound fails ───────


def _bound_warnings(threshold):
    from vfairness.operations.monitoring.tracker import FairnessMonitorConfig

    _, messages = _caught(FairnessMonitorConfig, alert_threshold=threshold)
    return {
        metric: [m for m in messages if f"gives {metric} " in m]
        for metric in ("disparate_impact", "demographic_parity")
    }


class TestEachBoundIsJudgedInItsOwnDirection:
    """MEASURED BEFORE (G2-R2): the consequence test was ``bound > 1.0`` for both
    roles, but the difference band 1 - alert_threshold is a MAXIMUM. So
    alert_threshold=-1.0, the class's own example of a guardrail that can never
    fire, warned that the demographic_parity alert "fires for every window,
    including a perfectly equal one"; -0.5 the same."""

    @pytest.mark.parametrize("threshold", [-1.0, -0.5, -1e-9, 0.0])
    def test_a_maximum_above_the_range_can_never_fire(self, threshold):
        (dp,) = _bound_warnings(threshold)["demographic_parity"]
        assert "can never fire" in dp and "fires for every window" not in dp

    @pytest.mark.parametrize("threshold", [5.0, 1.5, 1.0000001])
    def test_a_minimum_above_the_range_fires_for_every_window(self, threshold):
        w = _bound_warnings(threshold)
        (di,) = w["disparate_impact"]
        assert "fires for every window" in di and "can never fire" not in di
        # The band is negative there; that is the separate negative-band warning,
        # not a vacuous maximum.
        assert w["demographic_parity"] == []

    @pytest.mark.parametrize("threshold", [-1.0, 0.0])
    def test_a_minimum_at_or_below_zero_can_never_fire(self, threshold):
        (di,) = _bound_warnings(threshold)["disparate_impact"]
        assert "can never fire" in di and "fires for every window" not in di

    @pytest.mark.parametrize("threshold", [0.8, 1.0, 0.5, 0.01])
    def test_control_a_breachable_bound_is_silent(self, threshold):
        assert _bound_warnings(threshold) == {"disparate_impact": [], "demographic_parity": []}


# ── threshold_optimization.FeasibleRegion: stated means a number ───────────────


class TestANaNEndpointIsNotAStatedRegion:
    """MEASURED BEFORE (G2-R2): FeasibleRegion(nan, nan) read assessed True and
    status 'feasible' over n_searched 0; FeasibleRegion(None, 0.8) read
    'infeasible' with an upper endpoint given."""

    @pytest.mark.parametrize(
        "lower,upper",
        [(float("nan"), float("nan")), (None, 0.8), (0.2, None), (0.2, float("nan")),
         (float("inf"), 0.9)],
    )  # fmt: skip
    def test_unreadable_endpoints_are_not_assessed(self, lower, upper):
        from vfairness.post_processing.threshold_optimization.analyzer import FeasibleRegion

        for kw in ({}, {"assessed": True}, {"n_searched": 10, "n_not_assessed": 3}):
            region = FeasibleRegion(lower, upper, **kw)
            assert region.status == "not_assessed", kw
            assert region.assessed is False, kw

    def test_the_report_does_not_print_or_recommend_it_as_a_range(self):
        from types import SimpleNamespace

        from vfairness.post_processing.threshold_optimization.analyzer import (
            FeasibleRegion,
            ThresholdAnalysisReport,
            ThresholdAnalyzer,
        )

        region = FeasibleRegion(float("nan"), float("nan"), n_searched=10)
        report = SimpleNamespace(
            feasible_regions={"demographic_parity": region},
            optimal_thresholds={},
            threshold_results=[],
            recommendations=[],
        )
        text = ThresholdAnalysisReport.summary(report)
        assert "demographic_parity: NOT ASSESSED" in text
        assert "nan" not in text.lower().replace("not assessed", "")
        recs = ThresholdAnalyzer._generate_recommendations(
            None, [], {}, {"demographic_parity": region}, ["demographic_parity"]
        )
        assert not any("No single threshold" in r for r in recs)

    def test_control_measured_endpoints_and_the_empty_region(self):
        from vfairness.post_processing.threshold_optimization.analyzer import FeasibleRegion

        assert FeasibleRegion(0.2, 0.8).status == "feasible"
        assert FeasibleRegion(np.float32(0.2), np.float64(0.8)).status == "feasible"
        assert FeasibleRegion(0, 1).status == "feasible"
        assert FeasibleRegion(None, None).status == "not_assessed"
        assert FeasibleRegion(None, None, assessed=True).status == "infeasible"
        assert FeasibleRegion(None, None, n_searched=10, n_not_assessed=0).status == "infeasible"
        # A partial search is not assessed (G2-R3, 2026-12-01).
        assert FeasibleRegion(None, None, n_searched=10, n_not_assessed=3).status == "not_assessed"


# ── cicd.monitor.DriftAlert.to_dict: what JSON cannot hold is converted ────────


class TestDriftAlertMetadataIsWrittenAsJson:
    """MEASURED BEFORE (G2-R2): a pd.Series, a pd.Timestamp or an np.int64 dict key
    in hand-built metadata made json.dumps(alert.to_dict()) raise TypeError."""

    def _alert(self, metadata):
        from vfairness.operations.cicd.monitor import AlertSeverity, DriftAlert, DriftType

        return DriftAlert(
            alert_id="x",
            severity=AlertSeverity.WARNING,
            drift_type=list(DriftType)[0],
            metric_name="demographic_parity_difference",
            baseline_value=0.1,
            current_value=0.25,
            drift_magnitude=0.15,
            timestamp=datetime(2026, 1, 1),
            message="m",
            metadata=metadata,
        )

    def test_series_timestamps_and_numpy_keys_reach_strict_json(self):
        metadata = {
            "ser": pd.Series([1.0, np.nan, 3.0]),
            "ts": pd.Timestamp("2026-01-02 03:04:05"),
            np.int64(7): 0.5,
            "nested": {np.int32(2): [pd.Timestamp("2026-03-01"), np.datetime64("2026-04-01")]},
            "frame": pd.DataFrame({"a": [1, 2], "b": [np.nan, 0.5]}),
            "index": pd.Index(["x", "y"]),
            "nat": pd.NaT,
        }
        out = json.loads(json.dumps(self._alert(metadata).to_dict(), allow_nan=False))
        md = out["metadata"]
        assert md["ser"] == [1.0, None, 3.0]
        assert md["ts"] == "2026-01-02T03:04:05"
        assert md["7"] == 0.5
        assert md["nested"] == {"2": ["2026-03-01T00:00:00", "2026-04-01T00:00:00"]}
        assert md["frame"] == [{"a": 1, "b": None}, {"a": 2, "b": 0.5}]
        assert md["index"] == ["x", "y"]
        assert md["nat"] is None
        # The object itself is not touched.
        assert isinstance(metadata["ser"], pd.Series) and np.int64(7) in metadata

    def test_control_plain_metadata_and_measured_numbers_pass_unchanged(self):
        out = self._alert({"batch_count": 3, "total_samples": 400, "z": 0.0}).to_dict()
        assert out["metadata"] == {"batch_count": 3, "total_samples": 400, "z": 0.0}
        assert out["drift_magnitude"] == pytest.approx(0.15)
        assert json.loads(json.dumps(out, allow_nan=False))["current_value"] == pytest.approx(0.25)
