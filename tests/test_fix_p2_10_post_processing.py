"""P2-10 fix wave: post-processing (calibration and reweighting).

The second examiner proved each of these on the integration branch. Every test
below drives the public function on data whose answer is recomputed here by
hand, refuses the input that used to come back as a measurement, and keeps a
healthy control that proves real data is still measured.
"""

import math
import warnings

import numpy as np
import pytest

from vfairness.exceptions import ConfigurationError, InvalidDataError
from vfairness.post_processing.calibration import CalibrationAnalyzer
from vfairness.post_processing.calibration.group_calibrator import GroupCalibrationResult
from vfairness.post_processing.calibration.methods import (
    BetaCalibrator,
    HistogramBinning,
    IsotonicCalibrator,
    PlattScaling,
    TemperatureScaling,
)
from vfairness.post_processing.calibration.metrics import (
    brier_score_decomposition,
    calibration_curve,
    ece_confidence_intervals,
    expected_calibration_error,
    integrated_calibration_index,
    integrated_calibration_index_with_ci,
    maximum_calibration_error,
    multicalibration,
)
from vfairness.post_processing.calibration.tradeoffs import (
    analyze_calibration_fairness_tradeoff,
    calibration_vs_error_parity,
    impossibility_diagnostics,
    mitigation_pareto,
    recommend_calibration_strategy,
)
from vfairness.post_processing.reweighting.analyzer import ReweightingAnalyzer
from vfairness.post_processing.reweighting.reweighter import PredictionReweighter


def _messages(caught):
    return [str(w.message) for w in caught]


def _calibrated_two_groups():
    """Two exactly calibrated 120-row groups whose base rates differ.

    A: 100 rows at 0.2 (20 positive) and 20 rows at 0.6 (12 positive).
    B: 20 rows at 0.2 (4 positive) and 100 rows at 0.6 (60 positive).
    At the 0.5 cut the 0.6 rows are the positive decisions, so by hand:
    TPR A = 12/32, TPR B = 60/64, FPR A = 8/88, FPR B = 40/56.
    """
    p_a = np.r_[np.full(100, 0.2), np.full(20, 0.6)]
    y_a = np.r_[np.ones(20), np.zeros(80), np.ones(12), np.zeros(8)]
    p_b = np.r_[np.full(20, 0.2), np.full(100, 0.6)]
    y_b = np.r_[np.ones(4), np.zeros(16), np.ones(60), np.zeros(40)]
    groups = np.array(["A"] * 120 + ["B"] * 120)
    return np.r_[y_a, y_b], np.r_[p_a, p_b], groups


TPR_GAP = 60 / 64 - 12 / 32
FPR_GAP = 40 / 56 - 8 / 88

NOT_A_THRESHOLD = [float("nan"), float("inf"), -float("inf"), 2.0, -0.5, 50, True, "0.5", None]


# ---------------------------------------------------------------------------
# calibration_vs_error_parity: the threshold
# ---------------------------------------------------------------------------


class TestCalibrationVsErrorParityThreshold:
    def test_a_measured_conflict_at_a_real_threshold(self):
        y, p, g = _calibrated_two_groups()
        result = calibration_vs_error_parity(y, p, g, threshold=0.5)
        assert result["tpr_disparity"] == pytest.approx(TPR_GAP)
        assert result["fpr_disparity"] == pytest.approx(FPR_GAP)
        assert result["conflict_exists"] is True

    @pytest.mark.parametrize("threshold", NOT_A_THRESHOLD)
    def test_a_threshold_that_decides_nothing_is_refused(self, threshold):
        """NaN, inf, 2.0 or -0.5 decided every row the same way, so both gaps
        were 0.0 and a measured conflict came back as conflict_exists False."""
        y, p, g = _calibrated_two_groups()
        with pytest.raises(ConfigurationError, match="threshold"):
            calibration_vs_error_parity(y, p, g, threshold=threshold)

    @pytest.mark.parametrize("threshold", [0.0, 1.0, 0.3, np.float64(0.7)])
    def test_every_threshold_in_the_unit_interval_is_still_measured(self, threshold):
        y, p, g = _calibrated_two_groups()
        result = calibration_vs_error_parity(y, p, g, threshold=threshold)
        decided = (p >= float(threshold)).astype(int)
        tpr = [decided[(g == k) & (y == 1)].mean() for k in ("A", "B")]
        assert result["tpr_disparity"] == pytest.approx(max(tpr) - min(tpr))


# ---------------------------------------------------------------------------
# analyze_calibration_fairness_tradeoff: the threshold sweep
# ---------------------------------------------------------------------------


class TestTradeoffThresholdSweep:
    def test_a_real_sweep_measures_the_fpr_gap(self):
        y, p, g = _calibrated_two_groups()
        result = analyze_calibration_fairness_tradeoff(y, p, g, thresholds=[0.5])
        points = result.to_dict()["pareto_points"]
        assert len(points) == 1
        assert points[0]["fairness_violation"] == pytest.approx(FPR_GAP)
        assert points[0]["threshold"] == pytest.approx(0.5)

    @pytest.mark.parametrize(
        "thresholds",
        [[float("nan")], [float("nan"), 0.5], [0.5, float("inf")], [1.5], [-0.1, 0.5], ["0.5"]],
    )
    def test_a_threshold_that_decides_nothing_never_reaches_the_frontier(self, thresholds):
        """``p >= nan`` rejects everyone, so every FPR was 0 and that point
        dominated the real one and became the whole Pareto frontier."""
        y, p, g = _calibrated_two_groups()
        with pytest.raises(ConfigurationError, match="thresholds"):
            analyze_calibration_fairness_tradeoff(y, p, g, thresholds=thresholds)

    def test_an_empty_sweep_is_refused_by_name_not_by_index_error(self):
        y, p, g = _calibrated_two_groups()
        with pytest.raises(ConfigurationError, match="thresholds"):
            analyze_calibration_fairness_tradeoff(y, p, g, thresholds=[])

    def test_the_default_sweep_still_runs(self):
        y, p, g = _calibrated_two_groups()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = analyze_calibration_fairness_tradeoff(y, p, g)
        assert len(result.metrics_at_thresholds) == 17
        assert all(math.isfinite(pt.fairness_violation) for pt in result.pareto_points)


# ---------------------------------------------------------------------------
# impossibility_diagnostics: labels and supplied base rates
# ---------------------------------------------------------------------------


def _base_rate_groups():
    """A base rate 72/120 = 0.6, B base rate 48/120 = 0.4."""
    y = np.r_[np.ones(72), np.zeros(48), np.ones(48), np.zeros(72)]
    p = np.tile(np.linspace(0.05, 0.95, 40), 6)
    g = np.array(["A"] * 120 + ["B"] * 120)
    return y, p, g


class TestImpossibilityDiagnosticsLabels:
    def test_healthy_labels_give_the_theorem(self):
        y, p, g = _base_rate_groups()
        diag = impossibility_diagnostics(y, p, g)
        assert diag["base_rates"]["A"] == pytest.approx(0.6)
        assert diag["base_rates"]["B"] == pytest.approx(0.4)
        assert diag["impossibility_applies"] is True

    @pytest.mark.parametrize("recode", [lambda y: y + 1, lambda y: 2 * y - 1, lambda y: y * 3])
    def test_labels_that_are_not_zero_one_are_refused(self, recode):
        """1/2 coding gave base rates 1.6 and 1.4 and flipped the verdict to
        False; -1/1 gave a negative base rate."""
        y, p, g = _base_rate_groups()
        with pytest.raises(InvalidDataError, match="0 and 1"):
            impossibility_diagnostics(recode(y), p, g)

    @pytest.mark.parametrize(
        "base_rates",
        [
            {"A": True, "B": False},
            {"A": 1.5, "B": 0.2},
            {"A": 0.6, "B": -0.1},
            {"A": float("inf"), "B": 0.4},
            {"A": "0.6", "B": 0.4},
            {"A": None, "B": 0.4},
        ],
    )
    def test_a_supplied_base_rate_that_is_not_a_rate_is_refused(self, base_rates):
        y, p, g = _base_rate_groups()
        with pytest.raises(ConfigurationError, match="base_rates"):
            impossibility_diagnostics(y, p, g, base_rates=base_rates)

    def test_a_supplied_rate_is_used_and_a_nan_rate_stays_unmeasured(self):
        y, p, g = _base_rate_groups()
        diag = impossibility_diagnostics(y, p, g, base_rates={"A": 0.7, "B": np.float64(0.2)})
        assert diag["base_rate_disparity"] == pytest.approx(0.5)
        assert diag["impossibility_applies"] is True
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            unmeasured = impossibility_diagnostics(
                y, p, g, base_rates={"A": 0.7, "B": float("nan")}
            )
        assert unmeasured["impossibility_applies"] is None
        assert unmeasured["groups_without_measured_base_rate"] == ["B"]


# ---------------------------------------------------------------------------
# mitigation_pareto: labels, score scale, and a zero gap
# ---------------------------------------------------------------------------


def _pareto_data():
    rng = np.random.default_rng(1)
    g = np.array(["A"] * 200 + ["B"] * 200)
    p = np.r_[rng.beta(3, 2, 200), rng.beta(2, 3, 200)]
    y = (rng.random(400) < p).astype(int)
    return y, p, g


class TestMitigationPareto:
    def test_healthy_labels_measure_accuracy_against_ground_truth(self):
        y, p, g = _pareto_data()
        out = mitigation_pareto(y, p, g)
        assert out["available"] is True and out["labelAware"] is True
        assert out["points"][0]["accuracy"] == pytest.approx(
            float(((p >= 0.5).astype(int) == y).mean()), abs=1e-4
        )

    def test_boolean_and_numeric_text_labels_are_the_same_labels(self):
        y, p, g = _pareto_data()
        reference = mitigation_pareto(y, p, g)["points"][0]["accuracy"]
        assert mitigation_pareto(y.astype(bool), p, g)["points"][0]["accuracy"] == reference
        assert mitigation_pareto(y.astype(float), p, g)["points"][0]["accuracy"] == reference

    @pytest.mark.parametrize("recode", [lambda y: y + 1, lambda y: 2 * y - 1, lambda y: y * 0.5])
    def test_numeric_labels_that_are_not_zero_one_are_refused(self, recode):
        """1/2 coding went through ``yt0 >= 0.5`` so every row was a positive:
        labelAware True and accuracy 0.5075 against a real 0.7025."""
        y, p, g = _pareto_data()
        out = mitigation_pareto(recode(y).astype(float), p, g)
        assert out["available"] is False
        assert "not a 0 or 1" in out["reason"]
        assert "points" not in out

    @pytest.mark.parametrize("scale", [100.0, 2.0])
    def test_scores_outside_the_unit_interval_are_refused(self, scale):
        """0..100 scores were cut at 0.5, so the baseline gap came out 0.0 and
        the summary called the disparity structural."""
        y, p, g = _pareto_data()
        out = mitigation_pareto(y, p * scale, g)
        assert out["available"] is False
        assert "[0, 1]" in out["reason"]

    def test_a_measured_zero_gap_is_not_called_structural(self):
        """Identical score distributions in both groups: the measured baseline
        gap is 0.0 and there is nothing to reduce, which is not the same
        finding as a gap no mitigation can move."""
        p = np.tile(np.linspace(0.05, 0.95, 50), 8)
        g = np.array(["A"] * 200 + ["B"] * 200)
        y = (p > 0.5).astype(int)
        out = mitigation_pareto(y, p, g)
        assert out["available"] is True
        assert out["baselineGap"] == pytest.approx(0.0, abs=1e-12)
        assert "the disparity is structural" not in out["summary"]
        assert "consider data-level fixes" not in out["summary"]
        assert "no material selection-rate gap" in out["summary"]

    def test_a_real_gap_still_reads_as_a_cut(self):
        y, p, g = _pareto_data()
        out = mitigation_pareto(y, p, g)
        gap = abs((p[g == "A"] >= 0.5).mean() - (p[g == "B"] >= 0.5).mean())
        assert out["baselineGap"] == pytest.approx(gap, abs=1e-4)
        assert out["summary"].startswith("The selection-rate gap can be cut from")


# ---------------------------------------------------------------------------
# n_bins and the interval level on every binning entry point
# ---------------------------------------------------------------------------


def _ece_data():
    rng = np.random.default_rng(2)
    p = rng.random(200)
    y = (rng.random(200) < p).astype(float)
    g = np.array(["A"] * 100 + ["B"] * 100)
    return y, p, g


NOT_A_BIN_COUNT = [0, -3, 2.5, True, "10", None]


class TestBinCountAndLevel:
    @pytest.mark.parametrize("n_bins", NOT_A_BIN_COUNT)
    def test_ece_intervals_refuse_a_bin_count_that_bins_nothing(self, n_bins):
        """n_bins=0 gave every group ECE 0.0, CI [0.0, 0.0], near_null True:
        perfect calibration measured over no bins."""
        y, p, g = _ece_data()
        with pytest.raises((ValueError, TypeError), match="n_bins"):
            ece_confidence_intervals(y, p, g, n_bins=n_bins, n_bootstrap=40)

    @pytest.mark.parametrize(
        "call",
        [
            lambda y, p, g, k: expected_calibration_error(y, p, g, n_bins=k),
            lambda y, p, g, k: maximum_calibration_error(y, p, g, n_bins=k),
            lambda y, p, g, k: calibration_curve(y, p, n_bins=k),
            lambda y, p, g, k: brier_score_decomposition(y, p, n_bins=k),
            lambda y, p, g, k: multicalibration(y, p, g, n_bins=k),
        ],
    )
    @pytest.mark.parametrize("n_bins", [0, -1])
    def test_every_binning_entry_point_refuses_zero_bins(self, call, n_bins):
        y, p, g = _ece_data()
        with pytest.raises(ValueError, match="n_bins"):
            call(y, p, g, n_bins)

    def test_one_bin_is_a_real_measurement(self):
        y, p, g = _ece_data()
        ece = expected_calibration_error(y, p, n_bins=1).overall_value
        assert ece == pytest.approx(abs(y.mean() - p.mean()))
        assert maximum_calibration_error(y, p, n_bins=np.int64(1)).overall_value == pytest.approx(
            abs(y.mean() - p.mean())
        )

    @pytest.mark.parametrize("ci", [0.0, 1.0, 1.5, -0.2, float("nan"), 95, True, "0.95"])
    def test_ece_intervals_refuse_a_level_that_is_not_a_probability(self, ci):
        """ci=0.0 gave a zero-width interval that excluded the point estimate,
        with unstable False."""
        y, p, g = _ece_data()
        with pytest.raises(ConfigurationError, match="ci"):
            ece_confidence_intervals(y, p, g, ci=ci, n_bootstrap=40)

    def test_a_real_interval_is_still_measured(self):
        y, p, g = _ece_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = ece_confidence_intervals(y, p, g, n_bootstrap=60, ci=0.9, random_state=0)
        for group in ("A", "B"):
            row = out[group]
            mask = g == group
            assert row["ece"] == pytest.approx(
                expected_calibration_error(y[mask], p[mask]).overall_value
            )
            assert row["ci_lower"] < row["ci_upper"]


# ---------------------------------------------------------------------------
# BaseCalibrator: the single-class gate reads the WEIGHTED labels
# ---------------------------------------------------------------------------


CALIBRATORS = [
    HistogramBinning,
    BetaCalibrator,
    PlattScaling,
    IsotonicCalibrator,
    TemperatureScaling,
]


def _calibrator_data():
    rng = np.random.default_rng(3)
    p = rng.random(200)
    y = (rng.random(200) < p).astype(float)
    return y, p


class TestWeightedSingleClassGate:
    @pytest.mark.parametrize("cls", CALIBRATORS)
    def test_weights_that_zero_one_class_leave_a_single_class_fit(self, cls):
        """HistogramBinning mapped everything to 0.0 with fit_result.warnings
        [] when the weights zeroed every positive row."""
        y, p = _calibrator_data()
        weights = (y == 0).astype(float)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            calibrator = cls().fit(y, p, sample_weight=weights)
        assert any("SINGLE class" in w for w in calibrator.fit_result.warnings), cls.__name__
        assert any("SINGLE class" in m for m in _messages(caught))

    @pytest.mark.parametrize("cls", CALIBRATORS)
    def test_weights_that_keep_both_classes_are_not_flagged(self, cls):
        y, p = _calibrator_data()
        weights = np.ones_like(p)
        weights[:10] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calibrator = cls().fit(y, p, sample_weight=weights)
        assert not any("SINGLE class" in w for w in calibrator.fit_result.warnings)

    def test_an_unweighted_single_class_is_still_flagged(self):
        y, p = _calibrator_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calibrator = HistogramBinning().fit(np.zeros_like(y), p)
        assert any("SINGLE class" in w for w in calibrator.fit_result.warnings)


# ---------------------------------------------------------------------------
# Serialisers: null for an unmeasured number, never 0.0
# ---------------------------------------------------------------------------


class TestSerialisers:
    def test_a_bin_without_labels_is_null_in_the_curve_payload(self):
        p = np.linspace(0.01, 0.99, 100)
        y = (p > 0.5).astype(float)
        y[p < 0.3] = np.nan
        curve = calibration_curve(y, p, n_bins=10)
        payload = curve.to_dict()
        assert np.isnan(curve.prob_true[0]), "the object keeps NaN"
        assert payload["prob_true"][0] is None, "an unmeasured bin is not a rate of 0"
        assert payload["prob_true"][-1] == pytest.approx(1.0)
        assert payload["overall_ece"] is None

    def test_a_measured_curve_payload_is_unchanged(self):
        p = np.linspace(0.01, 0.99, 100)
        y = (p > 0.5).astype(float)
        payload = calibration_curve(y, p, n_bins=10).to_dict()
        assert payload["prob_true"][0] == pytest.approx(0.0)
        assert payload["prob_true"][-1] == pytest.approx(1.0)
        assert isinstance(payload["overall_ece"], float)

    def test_a_group_improvement_that_was_not_measured_is_null(self):
        result = GroupCalibrationResult(
            "isotonic",
            2,
            ["a", "b"],
            {"a": 0.1, "b": float("nan")},
            {"a": 0.02, "b": 0.0},
            {"a": 0.08, "b": float("nan")},
            float("nan"),
            unmeasurable_groups={"b": "non_finite_output"},
        )
        payload = result.to_dict()
        assert math.isnan(result.improvement["b"]), "the object keeps NaN"
        assert payload["improvement"]["b"] is None
        assert payload["pre_calibration_ece"]["b"] is None
        assert payload["overall_improvement"] is None
        assert payload["improvement"]["a"] == pytest.approx(0.08)
        assert payload["post_calibration_ece"]["b"] == 0.0, "a measured 0.0 stays 0.0"

    def test_the_recommendation_payload_carries_the_priority_it_was_given(self):
        """Forcing ``priority`` to 'low' in the payload is the all-clear the
        H-06 wrapper exists to prevent."""
        rng = np.random.default_rng(5)
        p = rng.random(230)
        y = (rng.random(230) < p).astype(float)
        g = np.array(["A"] * 200 + ["B"] * 30)
        g[-10:] = "C"  # a 10-row group below the 30-row gate
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rec = recommend_calibration_strategy(y, p, g)
        assert "C" in rec.not_assessed_groups
        assert rec.priority in ("medium", "high")
        assert rec.to_dict()["priority"] == rec.priority

        y_bad = np.r_[np.zeros(100), np.ones(100)]
        p_bad = np.r_[np.full(100, 0.9), np.full(100, 0.1)]
        g_bad = np.array(["A", "B"] * 100)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bad = recommend_calibration_strategy(y_bad, p_bad, g_bad, context="healthcare")
        assert bad.priority == "high"
        assert bad.to_dict()["priority"] == "high"


# ---------------------------------------------------------------------------
# Producers that turned an unlabelled group into 0.0
# ---------------------------------------------------------------------------


def _unlabelled_b():
    """A: 200 exactly calibrated rows (0.2 x100 with 20 positive, 0.8 x100 with
    80 positive). B: the same scores and NO label at all."""
    p_a = np.r_[np.full(100, 0.2), np.full(100, 0.8)]
    y_a = np.r_[np.ones(20), np.zeros(80), np.ones(80), np.zeros(20)]
    y = np.r_[y_a, np.full(200, np.nan)]
    p = np.r_[p_a, p_a]
    g = np.array(["A"] * 200 + ["B"] * 200)
    return y, p, g


class TestUnlabelledGroupProducers:
    def test_multicalibration_does_not_pass_a_group_with_no_ground_truth(self):
        y, p, g = _unlabelled_b()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = multicalibration(y, p, g)
        assert math.isnan(result.group_max["B"])
        assert result.uncovered_groups == ["B"]
        assert result.is_multicalibrated is None
        assert any("'B'" in m for m in _messages(caught)), "B is named as uncovered"
        assert any("carry no label" in m for m in _messages(caught))

    def test_multicalibration_control_b_labelled(self):
        y, p, g = _unlabelled_b()
        y = y.copy()
        y[200:] = 0.0
        result = multicalibration(y, p, g)
        assert result.alpha == pytest.approx(0.8)
        assert result.is_multicalibrated is False

    def test_multicalibration_measures_the_labelled_rows_of_a_partly_labelled_group(self):
        y, p, g = _unlabelled_b()
        y = y.copy()
        # B's first 50 rows at 0.2 carry 10 positives; its 0.8 rows stay unlabelled.
        y[200:250] = np.r_[np.ones(10), np.zeros(40)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = multicalibration(y, p, g)
        assert result.group_max["B"] == pytest.approx(0.0, abs=1e-12)
        assert result.uncovered_groups == []

    def test_ici_disparity_is_not_zero_when_a_group_has_no_labels(self):
        y, p, g = _unlabelled_b()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = integrated_calibration_index(y, p, g)
        assert math.isnan(result.ici_disparity)
        assert result.most_miscalibrated_group == "" and result.least_miscalibrated_group == ""
        assert result.has_significant_disparity is None
        assert result.uncovered_groups == ["B"]
        assert any("B" in m for m in _messages(caught))

    def test_ici_spread_covers_only_the_measured_groups(self):
        y, p, g = _unlabelled_b()
        p_c = np.r_[np.full(100, 0.2), np.full(100, 0.8)]
        y_c = np.zeros(200)
        y3 = np.r_[y, y_c]
        p3 = np.r_[p, p_c]
        g3 = np.r_[g, np.array(["C"] * 200)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = integrated_calibration_index(y3, p3, g3)
            a_alone = integrated_calibration_index(
                y3[g3 == "A"], p3[g3 == "A"], bandwidth=result.bandwidth
            ).overall_ici
            c_alone = integrated_calibration_index(
                y3[g3 == "C"], p3[g3 == "C"], bandwidth=result.bandwidth
            ).overall_ici
        assert result.ici_disparity == pytest.approx(abs(c_alone - a_alone))
        assert result.most_miscalibrated_group == "C"
        assert result.least_miscalibrated_group == "A"
        assert result.has_significant_disparity is True, "a breach on partial evidence stands"

    def test_ici_interval_on_an_unlabelled_group_is_not_zero_zero(self):
        y, p, g = _unlabelled_b()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = integrated_calibration_index_with_ci(y, p, g, n_bootstrap=30, random_state=0)
        assert not math.isfinite(out.point_estimate)
        assert not (out.upper_bound == 0.0 and out.lower_bound == 0.0)

    def test_mce_of_an_unlabelled_group_is_nan_not_zero(self):
        y, p, g = _unlabelled_b()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = maximum_calibration_error(y, p, g)
        assert math.isnan(result.group_values["B"])
        assert result.n_groups_compared == 1
        assert result.is_well_calibrated is None

    def test_mce_control_both_groups_labelled(self):
        y, p, g = _unlabelled_b()
        y = y.copy()
        y[200:] = 0.0
        result = maximum_calibration_error(y, p, g)
        assert result.group_values["A"] == pytest.approx(0.0, abs=1e-12)
        assert result.group_values["B"] == pytest.approx(0.8)
        assert result.n_groups_compared == 2


# ---------------------------------------------------------------------------
# ReweightingAnalyzer
# ---------------------------------------------------------------------------


def _reweighting_data():
    rng = np.random.default_rng(4)
    p = np.r_[rng.beta(3, 2, 150), rng.beta(2, 3, 150)]
    y = (rng.random(300) < p).astype(int)
    g = np.array(["A"] * 150 + ["B"] * 150)
    return y, p, g


class TestReweightingAnalyzer:
    def test_healthy_data_is_measured(self):
        y, p, g = _reweighting_data()
        result = ReweightingAnalyzer(y, p, g).analyze_method("multiplicative")
        assert result.original_performance["accuracy"] == pytest.approx(
            float(((p >= 0.5).astype(int) == y).mean())
        )
        gap = abs((p[g == "A"] >= 0.5).mean() - (p[g == "B"] >= 0.5).mean())
        assert result.original_fairness["demographic_parity_diff"] == pytest.approx(gap)

    @pytest.mark.parametrize("recode", [lambda y: y + 1, lambda y: 2 * y - 1, lambda y: y * 0.5])
    def test_labels_that_are_not_zero_one_are_refused(self, recode):
        """1/2 coding gave accuracy 0.14 against a real 0.69 and an ECE above 1."""
        y, p, g = _reweighting_data()
        with pytest.raises(InvalidDataError, match="not a 0 or 1"):
            ReweightingAnalyzer(recode(y).astype(float), p, g)

    def test_text_and_boolean_labels_read_as_the_same_labels(self):
        y, p, g = _reweighting_data()
        reference = ReweightingAnalyzer(y, p, g).analyze_method("multiplicative")
        for coded in (y.astype(bool), y.astype(str)):
            other = ReweightingAnalyzer(coded, p, g).analyze_method("multiplicative")
            assert other.original_performance["accuracy"] == pytest.approx(
                reference.original_performance["accuracy"]
            )

    @pytest.mark.parametrize("scale", [100.0, -1.0])
    def test_scores_outside_the_unit_interval_are_refused(self, scale):
        y, p, g = _reweighting_data()
        with pytest.raises(InvalidDataError, match=r"\[0, 1\]"):
            ReweightingAnalyzer(y, p * scale, g)

    @pytest.mark.parametrize(
        "weights",
        [
            lambda g: (g == "A").astype(float),
            lambda g: np.where(g == "A", 0.01, 100.0),
            lambda g: np.full(g.size, np.nan),
        ],
    )
    def test_a_weighting_the_analysis_would_ignore_is_refused(self, weights):
        """sample_weight was stored and never read, so a weighting that zeroes
        a group gave results byte-identical to the unweighted run."""
        y, p, g = _reweighting_data()
        with pytest.raises((NotImplementedError, ValueError), match="sample_weight"):
            ReweightingAnalyzer(y, p, g, sample_weight=weights(g))

    def test_a_uniform_weighting_is_the_unweighted_analysis(self):
        y, p, g = _reweighting_data()
        plain = ReweightingAnalyzer(y, p, g).analyze_method("multiplicative")
        uniform = ReweightingAnalyzer(y, p, g, sample_weight=np.full(g.size, 2.0)).analyze_method(
            "multiplicative"
        )
        assert uniform.trade_off_score == pytest.approx(plain.trade_off_score)

    def test_a_one_row_group_does_not_drive_the_parity_gap(self):
        """A 1-row group C with rate 1.0 drove the gap to 0.64 with no size floor."""
        y, p, g = _reweighting_data()
        y1, p1, g1 = np.append(y, 1), np.append(p, 0.99), np.append(g, "C")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            analyzer = ReweightingAnalyzer(y1, p1, g1)
            result = analyzer.analyze_method("multiplicative")
        gap = abs((p[g == "A"] >= 0.5).mean() - (p[g == "B"] >= 0.5).mean())
        assert result.original_fairness["demographic_parity_diff"] == pytest.approx(gap)
        assert math.isnan(result.original_fairness["group_rates"]["C"])
        assert result.original_fairness["groups_below_min_group_size"] == ["C"]
        assert any("C" in m and "min_group_size" in m for m in _messages(caught))
        assert analyzer.groups_below_min_group_size == ["C"]

    def test_only_one_group_above_the_floor_cannot_be_ranked(self):
        y, p, g = _reweighting_data()
        keep = np.r_[np.arange(150), np.arange(150, 160)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = ReweightingAnalyzer(y[keep], p[keep], g[keep]).full_analysis()
        assert report.method_results == []
        assert report.metadata["groups_below_min_group_size"] == ["B"]
        assert all("NotMeasurable" in r or "Error" in r for r in report.failed_methods.values())

    def test_a_smaller_floor_lets_the_group_back_in(self):
        y, p, g = _reweighting_data()
        keep = np.r_[np.arange(150), np.arange(150, 160)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = ReweightingAnalyzer(
                y[keep], p[keep], g[keep], min_group_size=5
            ).analyze_method("multiplicative")
        gk, pk = g[keep], p[keep]
        gap = abs((pk[gk == "A"] >= 0.5).mean() - (pk[gk == "B"] >= 0.5).mean())
        assert result.original_fairness["demographic_parity_diff"] == pytest.approx(gap)

    def test_an_unmeasured_calibration_arm_makes_the_trade_off_nan(self):
        """``max(0.0, nan)`` is 0.0, which entered the trade-off as "this
        method cost no calibration"."""

        class OffScale(PredictionReweighter):
            def transform(self, y_prob, sensitive_attr):
                return np.asarray(y_prob, dtype=float) + 2.0

        y, p, g = _reweighting_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = ReweightingAnalyzer(y, p, g).analyze_method(OffScale())
        assert math.isfinite(result.original_performance["accuracy"])
        assert math.isfinite(result.adjusted_performance["accuracy"])
        assert math.isnan(result.calibration_metrics["adjusted_ece"])
        assert math.isnan(result.trade_off_score)


# ---------------------------------------------------------------------------
# CalibrationAnalyzer.full_analysis on missing labels
# ---------------------------------------------------------------------------


class TestCalibrationAnalyzerMissingLabels:
    def test_missing_labels_are_refused_with_a_reason(self):
        y, p, g = _ece_data()
        y = y.copy()
        y[:5] = np.nan
        with pytest.raises(InvalidDataError, match="5 of 200"):
            CalibrationAnalyzer(y, p, g).full_analysis()

    def test_a_labelled_frame_is_analysed(self):
        y, p, g = _ece_data()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = CalibrationAnalyzer(y, p, g).full_analysis()
        assert report.data_info["n_positive"] == int(y.sum())
        assert report.overall_metrics["ece"] == pytest.approx(
            expected_calibration_error(y, p).overall_value
        )
