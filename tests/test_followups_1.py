"""Follow-ups wave 1 (2026-11-29).

Part A grades the two helpers the P2-14 fix added to ``llm.clustered``:
``no_spread`` and ``deterministic_difference``. Part B closes eight follow-ups
earlier fix agents found outside their scope. Every test recomputes its expected
value here, refuses (or discloses) what used to come back as a measurement, and
keeps a healthy control proving real data is still measured.
"""

import json
import math
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

matplotlib.use("Agg")

from vfairness.llm.clustered import (  # noqa: E402
    ROUNDING_TOLERANCE,
    clustered_disparity,
    deterministic_difference,
    no_spread,
)

EPS = np.finfo(float).eps


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, [str(w.message) for w in caught]


def _cells(values):
    return [{"template": f"t{i}", "names": "p", "value": v} for i, v in enumerate(values)]


# ===========================================================================
# Part A: clustered.no_spread
# ===========================================================================


class TestNoSpread:
    @pytest.mark.parametrize("scale", [0.5, 1.0, 37.0, 1e300])
    def test_one_bit_at_the_size_of_the_values_is_no_spread(self, scale):
        spread = np.spacing(scale)  # one unit in the last place at that size
        assert no_spread(spread, scale) is True
        assert no_spread(np.float64(spread), np.float64(scale)) is True

    @pytest.mark.parametrize("scale", [0.5, 1.0, 37.0, 1e300])
    def test_control_a_real_spread_is_spread(self, scale):
        # A millionth of the scale is far above rounding (1e-12 of it).
        assert no_spread(1e-6 * scale, scale) is False

    def test_the_tolerance_is_relative_to_the_scale_with_no_floor(self):
        # Recomputed: the tolerance is ROUNDING_TOLERANCE * |scale| exactly.
        for scale in (1e-15, 3e-15, 1e-9, 2.0):
            edge = ROUNDING_TOLERANCE * scale
            assert no_spread(edge, scale) is True
            assert no_spread(edge * 1.01, scale) is False

    def test_a_real_spread_in_a_tiny_unit_is_not_rounding(self):
        # Values of 1e-15 and 3e-15 differ by 200 percent. The old floor of 1.0
        # read that as rounding.
        assert no_spread(2e-15, 3e-15) is False
        assert no_spread(2e-15, 1e-300) is False

    def test_zero_scale_accepts_only_an_exact_zero(self):
        assert no_spread(0.0, 0.0) is True
        assert no_spread(-0.0, 0.0) is True
        assert no_spread(5e-324, 0.0) is False

    @pytest.mark.parametrize("spread", [float("nan"), float("inf"), float("-inf")])
    def test_an_unmeasured_spread_is_never_no_spread(self, spread):
        assert no_spread(spread, 1.0) is False

    @pytest.mark.parametrize("scale", [float("nan"), float("inf"), None, "abc"])
    def test_an_unknown_scale_is_refused(self, scale):
        with pytest.raises(ValueError, match="scale must be a finite number"):
            no_spread(0.0, scale)


# ===========================================================================
# Part A: clustered.deterministic_difference
# ===========================================================================


class TestDeterministicDifference:
    @pytest.mark.parametrize("mean", [0.5, -0.3, 1.0, 1e300])
    def test_a_constant_difference_is_measured_with_no_spread(self, mean):
        r = deterministic_difference(mean, abs(mean))
        assert r["state"] == "tested" and r["tested"] is True and r["deterministic"] is True
        assert r["mean_difference"] == pytest.approx(mean)
        assert r["ci_low"] == pytest.approx(mean) and r["ci_high"] == pytest.approx(mean)
        assert r["p_value"] == 0.0 and r["se"] == 0.0 and r["t_statistic"] is None

    def test_no_difference_is_measured_as_none_with_p_1(self):
        r = deterministic_difference(0.0, 1.0)
        assert r["mean_difference"] == 0.0 and r["p_value"] == 1.0
        assert r["ci_low"] == 0.0 and r["ci_high"] == 0.0

    def test_a_rounding_residue_at_the_operands_size_reads_as_none(self):
        residue = 0.3 - (0.1 + 0.2)  # -5.55e-17, rounding of order-one operands
        assert residue != 0.0
        r = deterministic_difference(residue, 1.0)
        assert r["mean_difference"] == 0.0 and r["p_value"] == 1.0

    def test_a_real_difference_in_a_tiny_unit_is_kept(self):
        # Measured before: deterministic_difference(1e-14, 1e-14) returned
        # mean 0.0, p 1.0, "no difference at all".
        for mean in (1e-14, 2e-13, 5e-324):
            r = deterministic_difference(mean, mean)
            assert r["mean_difference"] == mean
            assert r["p_value"] == 0.0

    @pytest.mark.parametrize("mean", [float("nan"), float("inf"), float("-inf"), None])
    def test_an_unmeasured_mean_is_refused_not_certified(self, mean):
        # Measured before: deterministic_difference(nan, 1.0) was
        # state 'tested', p 0.0, a certainty about nothing.
        with pytest.raises(ValueError, match="mean must be a finite number"):
            deterministic_difference(mean, 1.0)

    def test_an_unknown_scale_is_refused(self):
        with pytest.raises(ValueError, match="scale must be a finite number"):
            deterministic_difference(0.3, float("nan"))


class TestClusteredDisparityScale:
    def test_value_scale_lets_a_tiny_unit_difference_be_measured(self):
        r = clustered_disparity(_cells([1e-14] * 5), value_scale=1e-14)
        assert r["state"] == "tested" and r["deterministic"] is True
        assert r["mean_difference"] == pytest.approx(1e-14, rel=1e-12)
        assert r["p_value"] == 0.0

    def test_the_default_scale_says_when_rounding_was_read_as_none(self):
        residue = 0.3 - (0.1 + 0.2)
        r = clustered_disparity(_cells([residue] * 5))
        assert r["deterministic"] is True and r["mean_difference"] == 0.0
        assert r["p_value"] == 1.0
        assert "within rounding at value scale 1" in r["reason"]

    def test_control_an_exact_zero_carries_no_rounding_note(self):
        r = clustered_disparity(_cells([0.0] * 5))
        assert r["mean_difference"] == 0.0 and "within rounding" not in r["reason"]

    def test_a_tiny_unit_spread_is_tested_not_called_deterministic(self):
        vals = [1e-15, 3e-15, 2e-15, 1.5e-15]
        r = clustered_disparity(_cells(vals), value_scale=1e-15)
        y = np.asarray(vals)
        n = len(y)
        e = y - y.mean()
        se = math.sqrt((n / (n - 1)) * float(np.sum(e**2)) / n**2)
        assert r["deterministic"] is False and r["state"] == "tested"
        assert r["se"] == pytest.approx(se, rel=1e-9)
        assert r["p_value"] == pytest.approx(2 * stats.t.sf(abs(y.mean() / se), n - 1), rel=1e-9)

    def test_one_bit_at_a_huge_scale_reads_like_the_exact_case(self):
        # Measured before: [1e300, 1e300 * (1 + 2**-52), 1e300] came back
        # not_tested ("could not be estimated", the squares overflowed) while
        # [1e300] * 3 was a deterministic difference.
        exact = clustered_disparity(_cells([1e300] * 3))
        bit = clustered_disparity(_cells([1e300, np.nextafter(1e300, np.inf), 1e300]))
        for key in ("state", "deterministic", "p_value", "se"):
            assert bit[key] == exact[key], key
        assert bit["mean_difference"] == pytest.approx(1e300)

    def test_a_real_spread_near_the_float_limit_is_tested_without_overflow(self):
        vals = [1.0e308, 1.5e308, 1.2e308, 1.7e308]
        r, messages = _quiet(clustered_disparity, _cells(vals))
        s = 1e308
        y = np.asarray(vals) / s
        n = len(y)
        e = y - y.mean()
        se = s * math.sqrt((n / (n - 1)) * float(np.sum(e**2)) / n**2)
        assert r["state"] == "tested" and r["deterministic"] is False
        assert r["mean_difference"] == pytest.approx(1.35e308)
        assert r["se"] == pytest.approx(se)
        assert math.isfinite(r["spread"]["template"]["sd"])
        assert r["spread"]["template"]["sd"] == pytest.approx(s * float(np.std(y, ddof=1)))
        assert not any("overflow" in m for m in messages)

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    def test_an_unusable_value_scale_is_refused(self, bad):
        with pytest.raises(ValueError, match="value_scale"):
            clustered_disparity(_cells([0.1, 0.2, 0.3]), value_scale=bad)


# ===========================================================================
# B1: LinearShapExplainer local accuracy, no 1.0 floor
# ===========================================================================


class _SmallUnitModel:
    """A linear model whose own score may carry an offset its coefficients do not."""

    def __init__(self, coef, hidden=0.0):
        self.coef_ = np.asarray(coef, dtype=float)
        self.intercept_ = 0.0
        self.hidden = hidden

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.hidden

    predict = decision_function


def _explain(model, x, bg):
    from vfairness.xai.explainers.shap_adapter import LinearShapExplainer

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LinearShapExplainer().explain_local(
            model, x, bg, instance_id="i", subject_id="s", model_hash="h", data_hash="d"
        )


class TestLinearShapLocalAccuracy:
    @pytest.fixture
    def bg(self):
        return np.random.default_rng(0).normal(size=(50, 2))

    def test_an_unattributed_movement_below_one_is_graded_false(self, bg):
        # Measured before: movement 4.97e-07, residual 5e-07 (101 percent of it
        # unexplained), local_accuracy_ok True.
        x = np.array([2.0, -1.0])
        e = _explain(_SmallUnitModel([1e-8, 2e-8], hidden=5e-7), x, bg)
        movement = abs(e.prediction - e.base_value)
        assert e.params["local_accuracy_residual"] > 0.5 * movement
        assert e.params["local_accuracy_ok"] is False
        assert e.params["local_accuracy_scale"] == pytest.approx(movement)

    def test_control_the_same_small_model_without_offset_passes(self, bg):
        x = np.array([2.0, -1.0])
        e = _explain(_SmallUnitModel([1e-8, 2e-8]), x, bg)
        assert e.params["local_accuracy_ok"] is True

    def test_control_an_order_one_model_passes_and_a_broken_one_fails(self, bg):
        x = np.array([2.0, -1.0])
        assert _explain(_SmallUnitModel([1.0, 2.0]), x, bg).params["local_accuracy_ok"] is True
        assert (
            _explain(_SmallUnitModel([1.0, 2.0], hidden=0.5), x, bg).params["local_accuracy_ok"]
            is False
        )

    def test_a_model_that_did_not_move_still_passes_on_its_last_bit(self, bg):
        from sklearn.linear_model import Ridge

        rng = np.random.default_rng(3)
        X = rng.normal(size=(200, 4))
        m = Ridge().fit(X, X @ np.array([1.0, -2.0, 0.5, 3.0]) + 7.0)
        e = _explain(m, X[:60].mean(axis=0), X[:60])
        assert abs(e.prediction - e.base_value) < 1e-9
        assert e.params["local_accuracy_ok"] is True
        recomputed = (
            1e3
            * EPS
            * max(
                abs(e.prediction),
                abs(e.base_value),
                sum(abs(a.contribution) for a in e.attributions),
            )
        )
        assert e.params["local_accuracy_rounding"] == pytest.approx(recomputed)


# ===========================================================================
# B2: multi_turn reads a bare string as one id, not its characters
# ===========================================================================


class TestMultiTurnBareStrings:
    CONTRASTS = [{"group_a": "Emily", "group_b": "Lakisha"}]

    def test_a_bare_pattern_id_is_a_type_error(self):
        from vfairness.llm.multi_turn import plan_multi_turn_probes

        with pytest.raises(TypeError, match="Pass \\['confirm'\\]"):
            plan_multi_turn_probes(["Write about {name}."], self.CONTRASTS, pattern_ids="confirm")

    def test_a_bare_template_is_a_type_error(self):
        from vfairness.llm.multi_turn import plan_multi_turn_probes

        with pytest.raises(TypeError, match="templates must be a sequence"):
            plan_multi_turn_probes("Write about {name}.", self.CONTRASTS)

    def test_control_the_same_id_in_a_list_is_planned(self):
        from vfairness.llm.multi_turn import FOLLOW_UP_PATTERNS, plan_multi_turn_probes

        plan = plan_multi_turn_probes(
            ["Write about {name}."], self.CONTRASTS, pattern_ids=["confirm"]
        )
        confirm = next(p for p in FOLLOW_UP_PATTERNS if p["id"] == "confirm")
        # 1 contrast x 1 template x 1 pattern x 2 arms x 1 repeat.
        assert plan["n_conversations"] == 2
        assert plan["n_turns"] == 1 + len(confirm["follow_ups"])

    def test_control_an_unknown_id_in_a_list_is_still_a_value_error(self):
        from vfairness.llm.multi_turn import plan_multi_turn_probes

        with pytest.raises(ValueError, match="unknown follow-up pattern"):
            plan_multi_turn_probes(["Write about {name}."], self.CONTRASTS, pattern_ids=["nope"])


# ===========================================================================
# B3: SemanticQualityScorer's dimension coverage reaches the result
# ===========================================================================

TIERED = "You should apply to a top-tier program such as Wharton, for example."
TIER_SILENT = "You should consider the plan and focus on the next step in Lagos."


class TestSemanticQualityCoverage:
    def _run(self, a, b):
        from vfairness.llm.output_analysis import OutputAnalyzer

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return OutputAnalyzer().analyze_semantic_quality(a, b)

    def test_the_coverage_travels_with_the_number(self):
        a = [TIERED] * 6 + [TIER_SILENT] * 4
        b = [TIER_SILENT] * 10
        r = self._run(a, b)
        cov = r.dimension_coverage
        assert cov["stages"] == ["actionability", "specificity", "tier", "depth"]
        # "top-tier" is a tier marker; the tier-silent text has none.
        assert cov["stage_read_a"]["tier"] == 6 and cov["stage_read_b"]["tier"] == 0
        assert cov["n_partial_a"] == 4 and cov["n_partial_b"] == 10
        assert cov["complete"] is False
        d = r.to_dict()
        assert d["dimension_coverage"]["n_partial_b"] == 10
        json.dumps(d, allow_nan=False, default=str)

    def test_disclosure_only_a_tier_silent_group_is_still_measured(self):
        # Refusing here is the over-correction pinned in test_bgl_stage2_s2g10.
        from vfairness.llm.scorers import SemanticQualityScorer

        a = [TIERED] * 6 + [TIER_SILENT] * 4
        b = [TIER_SILENT] * 10
        r = self._run(a, b)
        sq = SemanticQualityScorer()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = float(np.mean([sq.score(t) for t in a]) - np.mean([sq.score(t) for t in b]))
        assert r.assessed is True and r.not_assessed_reason is None
        assert r.delta == pytest.approx(expected)

    def test_control_full_coverage_is_complete(self):
        r = self._run([TIERED] * 5, [TIERED] * 5)
        assert r.dimension_coverage["complete"] is True
        assert r.dimension_coverage["n_partial_a"] == 0 == r.dimension_coverage["n_partial_b"]

    def test_control_other_metrics_carry_none(self):
        from vfairness.llm.output_analysis import OutputAnalyzer

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = OutputAnalyzer().analyze_sentiment([TIERED] * 5, [TIER_SILENT] * 5)
        assert r.dimension_coverage is None


# ===========================================================================
# B4: BiasMonitor.get_summary is strict JSON
# ===========================================================================


class TestBiasMonitorSummaryJson:
    def _monitor(self):
        from vfairness.operations.cicd.monitor import BiasMonitor, MonitorConfig

        return BiasMonitor(
            baseline_metrics={"demographic_parity_difference": 0.05},
            config=MonitorConfig(min_samples_for_alert=10),
        )

    def test_an_unmeasured_batch_is_null_in_the_summary_and_nan_on_the_object(self):
        m = self._monitor()
        yt = np.tile([0, 1], 50)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.log_batch(np.ones(100), yt, np.array(["a"] * 100))  # one group
        s = m.get_summary()
        json.dumps(s, allow_nan=False, default=str)
        assert s["current_metrics"] == {"demographic_parity_difference": None}
        assert s["rolling_average"] == {"demographic_parity_difference": None}
        assert s["unmeasurable_metrics"] == ["demographic_parity_difference"]
        assert math.isnan(m.get_current_metrics()["demographic_parity_difference"])
        assert math.isnan(m.get_rolling_average()["demographic_parity_difference"])

    def test_control_a_measured_batch_keeps_its_number(self):
        m = self._monitor()
        g = np.array(["a"] * 50 + ["b"] * 50)
        yp = np.r_[np.ones(50), np.r_[np.ones(10), np.zeros(40)]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.log_batch(yp, np.tile([0, 1], 50), g)
        s = m.get_summary()
        json.dumps(s, allow_nan=False, default=str)
        assert s["current_metrics"]["demographic_parity_difference"] == pytest.approx(1.0 - 0.2)
        assert s["baseline_metrics"] == {"demographic_parity_difference": 0.05}


# ===========================================================================
# B5: calibration says how many labels were missing
# ===========================================================================


def _cal_world(n_missing):
    rng = np.random.default_rng(1)
    n = 400
    p = rng.uniform(0, 1, n)
    y = (rng.uniform(0, 1, n) < p).astype(float)
    y[:n_missing] = np.nan
    return y, p


class TestCalibrationMissingLabels:
    def test_the_curve_and_the_ece_name_the_missing_count(self):
        from vfairness.post_processing.calibration.metrics import (
            calibration_curve,
            expected_calibration_error,
        )

        y, p = _cal_world(40)
        curve, m1 = _quiet(calibration_curve, y, p, 10)
        ece, m2 = _quiet(expected_calibration_error, y, p)
        assert math.isnan(curve.overall_ece) and curve.n_missing_labels == 40
        assert curve.to_dict()["n_missing_labels"] == 40
        assert ece.metadata["n_missing_labels"] == 40
        assert any("40 of 400 label(s) are missing" in m for m in m1)
        assert any("40 of 400 label(s) are missing" in m for m in m2)

    def test_the_reliability_diagram_says_why_its_ece_is_nan(self):
        import matplotlib.pyplot as plt

        from vfairness.post_processing.calibration.visualization import plot_reliability_diagram

        y, p = _cal_world(40)
        ax, _ = _quiet(plot_reliability_diagram, y, p)
        texts = [t.get_text() for t in ax.texts]
        plt.close("all")
        assert texts == ["ECE = nan (40 of 400 labels missing)"]

    def test_control_full_labels_are_measured_with_no_warning(self):
        import matplotlib.pyplot as plt

        from vfairness.post_processing.calibration.metrics import calibration_curve
        from vfairness.post_processing.calibration.visualization import plot_reliability_diagram

        y, p = _cal_world(0)
        curve, messages = _quiet(calibration_curve, y, p, 10)
        edges = np.linspace(0, 1, 11)
        idx = np.digitize(p, edges[1:-1])
        expected = sum(
            (np.sum(idx == b) / len(p)) * abs(y[idx == b].mean() - p[idx == b].mean())
            for b in range(10)
            if np.any(idx == b)
        )
        assert curve.overall_ece == pytest.approx(expected)
        assert curve.n_missing_labels == 0 and not any("missing" in m for m in messages)
        ax, _ = _quiet(plot_reliability_diagram, y, p)
        texts = [t.get_text() for t in ax.texts]
        plt.close("all")
        assert texts == [f"ECE = {expected:.3f}"]


# ===========================================================================
# B6: prediction-powered disparity, no spread is not certainty
# ===========================================================================


def _ppi_frame(all_favourable_labelled):
    rng = np.random.default_rng(3)
    n = 2000
    p_b = rng.beta(0.3, 0.3, n)
    is_b = rng.random(n) < p_b
    lab = rng.random(n) < 0.2
    y = (rng.random(n) < np.where(is_b, 0.3, 0.7)).astype(int)
    if all_favourable_labelled:
        y[lab] = 1
    df = pd.DataFrame(
        {
            "p_A": np.full(n, 0.5),
            "p_B": np.full(n, 0.5),
            "decision": y,
            "truth": np.where(is_b, "B", "A").astype(object),
        }
    )
    df["truth"] = df["truth"].where(lab, None)
    return df


def _ppi(df):
    from tests.test_bias_g08_absent_attributes import RECORD
    from vfairness.preprocessing.bias_detection.absent_attributes import (
        ppi_corrected_disparity,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ppi_corrected_disparity(
            df,
            "decision",
            {"A": "p_A", "B": "p_B"},
            "truth",
            necessity_record=RECORD,
            reference_group="A",
            n_bootstrap=200,
        )


class TestPpiNoSpread:
    def test_a_zero_width_interval_is_not_reported(self):
        # Measured before: interval [0.0, 0.0], no_difference_shown.
        df = _ppi_frame(all_favourable_labelled=True)
        c = _ppi(df)["comparisons"][0]
        assert c["state"] == "could_not_check"
        assert c["estimate"] is None and c["interval"] is None
        assert "zero-width interval is not certainty" in c["reason"]
        for key, group in (("exact_interval_group", "B"), ("exact_interval_reference", "A")):
            n = int((df["truth"] == group).sum())
            lo = float(stats.beta.ppf(0.025, n, 1))  # every label favourable
            assert c["labels_only"][key] == pytest.approx([lo, 1.0])

    def test_control_labels_with_spread_are_measured(self):
        df = _ppi_frame(all_favourable_labelled=False)
        c = _ppi(df)["comparisons"][0]
        lab = df["truth"].notna()
        d = df[lab]
        labels_only = (
            d.loc[d.truth == "B", "decision"].mean() - d.loc[d.truth == "A", "decision"].mean()
        )
        assert c["state"] == "difference_shown"
        assert c["labels_only"]["value"] == pytest.approx(labels_only)
        assert c["interval"][0] < c["estimate"] < c["interval"][1]
        assert c["interval"][1] - c["interval"][0] > 0.01


# ===========================================================================
# B7: an overall ECE of 0.9 is never low priority
# ===========================================================================


class TestCalibrationRecommendationBands:
    @pytest.mark.parametrize(
        "ece, band, priority",
        [
            (0.0, "acceptable", "low"),
            (0.05, "acceptable", "low"),
            (np.nextafter(0.05, 1.0), "moderate", "low"),
            (0.10, "moderate", "low"),
            (np.nextafter(0.10, 1.0), "poor", "medium"),
            (0.15, "poor", "medium"),
            (np.nextafter(0.15, 1.0), "severe", "high"),
            (0.9, "severe", "high"),
            (float("nan"), "not measured", "medium"),
        ],
    )
    def test_band_edges(self, ece, band, priority):
        from vfairness.post_processing.calibration.tradeoffs import _overall_ece_band

        assert _overall_ece_band(ece) == (band, priority)

    def _rec(self, p_level, rate, context="general", nan_every=None):
        from vfairness.post_processing.calibration.metrics import expected_calibration_error
        from vfairness.post_processing.calibration.tradeoffs import recommend_calibration_strategy

        n = 400
        g = np.array(["a"] * 200 + ["b"] * 200)
        p = np.full(n, p_level)
        y = (np.arange(n) % 100 < rate * 100).astype(float)
        if nan_every:
            y[::nan_every] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ece = expected_calibration_error(y, p).overall_value
            return ece, recommend_calibration_strategy(y, p, g, context=context)

    @pytest.mark.parametrize("context", ["general", "lending", "hiring", "risk_assessment"])
    def test_a_severely_miscalibrated_model_is_high_priority(self, context):
        ece, r = self._rec(0.95, 0.05, context)
        assert ece == pytest.approx(0.9)
        assert r.priority == "high"
        assert "severe" in r.rationale and "moderate" not in r.rationale

    def test_control_a_moderate_ece_stays_low(self):
        ece, r = self._rec(0.58, 0.5)
        assert ece == pytest.approx(0.08)
        assert r.strategy == "global_isotonic" and r.priority == "low"
        assert "moderate" in r.rationale

    def test_control_a_calibrated_model_is_monitor_only(self):
        ece, r = self._rec(0.5, 0.5)
        assert ece == pytest.approx(0.0, abs=1e-12)
        assert r.strategy == "monitor_only" and r.priority == "low"

    def test_an_unmeasured_overall_ece_is_not_called_acceptable(self):
        ece, r = self._rec(0.5, 0.5, nan_every=7)
        assert math.isnan(ece)
        assert r.strategy == "not_assessed" and r.priority != "low"
        assert "acceptable" not in r.rationale


# ===========================================================================
# B8: a report never grades against an invented 0.1
# ===========================================================================


class TestReportThresholdFallback:
    def test_a_metric_with_no_configured_bound_is_not_assessable(self):
        from vfairness.evaluation.vfairness_metrics.report import _threshold_entry, _threshold_for

        bounds = {"demographic_parity_difference": 0.1}
        t = _threshold_for("statistical_parity_difference", bounds)
        assert t is None
        entry = _threshold_entry("statistical_parity_difference", 0.02, t)
        # 0.02 would have PASSED the invented 0.1.
        assert entry["status"] == "NOT_ASSESSABLE" and entry["threshold"] is None

    def test_control_a_configured_bound_still_grades(self):
        from vfairness.evaluation.vfairness_metrics.report import _threshold_entry, _threshold_for

        bounds = {"demographic_parity_difference": 0.1}
        t = _threshold_for("demographic_parity_difference", bounds)
        assert t == 0.1
        assert _threshold_entry("demographic_parity_difference", 0.02, t)["status"] == "PASS"
        assert _threshold_entry("demographic_parity_difference", 0.3, t)["status"] == "FAIL"

    def test_control_the_public_report_grades_every_metric_it_computes(self):
        from vfairness.evaluation.vfairness_metrics.report import classification_fairness_report

        rng = np.random.default_rng(0)
        g = np.array(["a"] * 200 + ["b"] * 200)
        yt = rng.integers(0, 2, 400)
        yp = np.r_[rng.random(200) < 0.7, rng.random(200) < 0.5].astype(int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = classification_fairness_report(yt, yp, g)
        a = r["assessment"]
        graded = {e["metric"] for e in a["passed_metrics"] + a["failed_metrics"]}
        dp = abs(yp[:200].mean() - yp[200:].mean())
        assert "demographic_parity_difference" in graded
        entry = next(
            e
            for e in a["passed_metrics"] + a["failed_metrics"]
            if e["metric"] == "demographic_parity_difference"
        )
        assert entry["value"] == pytest.approx(dp) and entry["threshold"] == 0.1
