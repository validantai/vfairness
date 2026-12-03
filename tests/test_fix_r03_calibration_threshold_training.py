"""R-03 fix wave: calibration trade-off, feasible thresholds, training and proxies.

Every defect below was reproduced by running it before the fix; each test names
what it measured and carries a healthy control, so a guard that refuses
everything cannot pass this file.

* ``TradeoffAnalysisResult.tradeoff_severity`` graded the base-rate spread over
  the groups that cleared ``min_group_size`` and ignored the group the gate kept
  out: "minimal" and "GOOD NEWS" over a subset whose missing group flips it to
  "severe".
* ``FeasibleThresholds.get`` / ``setdefault`` refused only the ``str()`` of a
  group label, so ``get(1, [])`` on an integer-coded attribute returned ``[]``
  for a group that was NOT assessed, and ``setdefault`` inserted it.
* ``recommend_calibration_strategy`` said "group disparities are within 0.05"
  when the disparity was never measured.
* ``ReweightingAnalyzer.full_analysis`` reported ``no_method_reduced_disparity``
  False when every method failed.
* ``FairnessTrainingAnalyzer.evaluate_baseline`` graded a constant baseline
  ``constraint_satisfied`` True with no degeneracy flag.
* ``ThresholdAnalyzer.find_feasible_region`` reported a region satisfied only by
  the accept-everybody cut as feasible, with no caveat.
* ``CorrelationPenalty`` reported dependence +-1.0, measured, from two rows.
* ``BaseFairnessLoss`` accepted any ``reduction`` and read it as 'none'.
* both ``identify_proxy_variables`` accepted a NaN ``correlation_threshold``.
* ``integrated_calibration_index`` refused a whole group over one missing label.
* Pins for three serialisers that forwarded an unmeasured number faithfully but
  were held by no test: ``IntegratedCalibrationResult.to_dict`` (the debiased
  fields), ``ThresholdImpactResult.to_dict`` (performance metrics) and
  ``TrainingMetrics.to_dict`` (``avg_fairness_loss``). Since FU-06 the dict
  writes None for it (strict JSON) and the object keeps its NaN.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError
from vfairness.post_processing.calibration.metrics import (
    integrated_calibration_index,
    integrated_calibration_index_with_ci,
)
from vfairness.post_processing.calibration.tradeoffs import (
    analyze_calibration_fairness_tradeoff,
    recommend_calibration_strategy,
)
from vfairness.post_processing.reweighting.analyzer import ReweightingAnalyzer
from vfairness.post_processing.threshold_optimization.analyzer import (
    FeasibleRegion,
    ThresholdAnalyzer,
    _region_not_a_search,
    _region_to_dict,
)
from vfairness.post_processing.threshold_optimization.constraints import (
    FeasibleThresholds,
    find_feasible_thresholds,
)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(w.message) for w in caught]


# --------------------------------------------------------------------------
# 1. TradeoffAnalysisResult: a clean grade over a subset of the groups
# --------------------------------------------------------------------------


def _tradeoff_frame(rate_a: float, rate_b: float, with_c: bool, seed: int = 3):
    """A and B of 200 rows with EXACT base rates, plus C of 20 rows all positive."""
    rng = np.random.default_rng(seed)
    y = np.r_[
        np.r_[np.ones(int(200 * rate_a)), np.zeros(200 - int(200 * rate_a))],
        np.r_[np.ones(int(200 * rate_b)), np.zeros(200 - int(200 * rate_b))],
    ].astype(int)
    p = rng.uniform(0.05, 0.95, 400)
    g = np.array(["A"] * 200 + ["B"] * 200)
    if with_c:
        y = np.r_[y, np.ones(20, int)]
        p = np.r_[p, np.full(20, 0.9)]
        g = np.r_[g, ["C"] * 20]
    return y, p, g


def _base_rate_spread(y, g, groups):
    rates = [float(np.mean(y[g == k])) for k in groups]
    return max(rates) - min(rates)


def test_a_clean_tradeoff_over_a_subset_is_not_graded_minimal():
    y, p, g = _tradeoff_frame(0.5, 0.5, with_c=True)
    result = _quiet(analyze_calibration_fairness_tradeoff, y, p, g)
    assert result.base_rate_disparity == pytest.approx(_base_rate_spread(y, g, "AB"), abs=1e-12)
    assert result.uncovered_groups == ["C"]
    assert result.tradeoff_severity == "not assessed"
    assert result.recommendations[0].startswith("NOT ASSESSED")
    assert "C" in result.recommendations[0]
    assert not any("GOOD NEWS" in r for r in result.recommendations)
    d = result.to_dict()
    assert d["tradeoff_severity"] == "not assessed"
    assert d["uncovered_groups"] == ["C"]
    assert d["severity_is_lower_bound"] is False
    json.dumps(d, default=str)

    # The left-out group decides the comparison: let it in and it is severe.
    let_in = _quiet(analyze_calibration_fairness_tradeoff, y, p, g, min_group_size=10)
    assert let_in.base_rate_disparity == pytest.approx(_base_rate_spread(y, g, "ABC"), abs=1e-12)
    assert let_in.uncovered_groups == []
    assert let_in.tradeoff_severity == "severe"


def test_a_clean_tradeoff_over_every_group_is_still_minimal():
    y, p, g = _tradeoff_frame(0.5, 0.52, with_c=False)
    result = _quiet(analyze_calibration_fairness_tradeoff, y, p, g)
    assert result.base_rate_disparity == pytest.approx(0.02, abs=1e-12)
    assert result.uncovered_groups == []
    assert result.tradeoff_severity == "minimal"
    assert result.recommendations[0].startswith("GOOD NEWS")
    assert result.to_dict()["severity_is_lower_bound"] is False


def test_a_band_over_a_subset_keeps_its_grade_and_says_it_is_a_floor():
    y, p, g = _tradeoff_frame(0.5, 0.6, with_c=True)
    moderate = _quiet(analyze_calibration_fairness_tradeoff, y, p, g)
    assert moderate.base_rate_disparity == pytest.approx(0.1, abs=1e-12)
    assert moderate.tradeoff_severity == "moderate"
    assert moderate.severity_is_lower_bound is True
    assert moderate.to_dict()["severity_is_lower_bound"] is True
    assert "covers only the groups compared" in moderate.recommendations[0]

    y, p, g = _tradeoff_frame(0.2, 0.6, with_c=True)
    severe = _quiet(analyze_calibration_fairness_tradeoff, y, p, g)
    assert severe.tradeoff_severity == "severe"  # a breach is kept, it can only rise
    assert severe.severity_is_lower_bound is False

    y, p, g = _tradeoff_frame(0.5, 0.6, with_c=False)
    control = _quiet(analyze_calibration_fairness_tradeoff, y, p, g)
    assert control.tradeoff_severity == "moderate"
    assert control.severity_is_lower_bound is False
    assert "covers only" not in control.recommendations[0]


# --------------------------------------------------------------------------
# 2 and 3. FeasibleThresholds: every accessor normalises the group key
# --------------------------------------------------------------------------


def _int_coded(no_negatives_in=(1,), n_groups=2, seed=6):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), 200)
    p = rng.uniform(0.02, 0.98, g.size)
    y = (rng.uniform(size=g.size) < p).astype(int)
    for k in no_negatives_in:
        y[g == k] = 1  # FPR is 0/0 for this group
    return y, p, g


@pytest.mark.parametrize("key", [1, np.int64(1), np.int32(1), "1"])
def test_a_not_assessed_group_is_refused_under_the_callers_own_label(key):
    y, p, g = _int_coded(n_groups=3)
    ft = _quiet(find_feasible_thresholds, y, p, g, "false_positive_parity")
    assert "1" in ft.not_assessable and "1" not in ft.feasible
    for call in (
        lambda: ft.get(key, []),
        lambda: ft.get(key),
        lambda: ft[key],
        lambda: ft.pop(key, []),
    ):
        with pytest.raises(KeyError, match="NOT assessed"):
            call()
    copy = FeasibleThresholds(dict(ft), not_assessable=ft.not_assessable)
    with pytest.raises(KeyError, match="NOT assessed"):
        copy.setdefault(key, [])
    assert key not in copy and "1" not in copy.feasible
    assert copy.to_dict()["not_assessable"].keys() == {"1"}


def test_an_assessed_group_is_read_under_the_callers_own_label():
    y, p, g = _int_coded(n_groups=3)
    ft = _quiet(find_feasible_thresholds, y, p, g, "false_positive_parity")
    measured = ft["0"]
    assert measured, "group 0 must be a real, non-empty measurement for this control"
    for key in (0, np.int64(0), "0"):
        assert ft.get(key) == measured
        assert ft[key] == measured
        assert key in ft
    # An unknown group behaves as dict.get always has.
    assert ft.get(7, "default") == "default"
    assert 7 not in ft


def test_a_hand_built_mapping_keyed_by_non_strings_behaves_as_a_dict():
    ft = FeasibleThresholds({1: [0.1], "1": [0.9]}, not_assessable={2: "no negatives"})
    assert ft.get(1) == [0.1]  # an exact key wins over its str()
    assert ft["1"] == [0.9]
    with pytest.raises(KeyError, match="NOT assessed"):
        ft.get(2, [])
    assert ft.setdefault(3, [0.5]) == [0.5] and ft[3] == [0.5]


# --------------------------------------------------------------------------
# recommend_calibration_strategy: no "within 0.05" for an unmeasured disparity
# --------------------------------------------------------------------------


def _miscalibrated(n=300, seed=11):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < 0.5).astype(int)  # the scores carry nothing
    return y, p


def test_the_strategy_does_not_call_an_unmeasured_disparity_within_005():
    y, p = _miscalibrated()
    rec = _quiet(recommend_calibration_strategy, y, p, np.array(["A"] * y.size))
    assert rec.disparity_assessed is False
    assert "within 0.05" not in rec.rationale
    assert "disparity between groups was not measured" in rec.rationale


def test_the_strategy_qualifies_a_spread_over_a_subset_and_keeps_a_real_one():
    y, p = _miscalibrated()
    # The same rows twice, so the two groups' ECEs are identical: disparity 0.0.
    yy, pp = np.r_[y, y], np.r_[p, p]
    gg = np.array(["A"] * y.size + ["B"] * y.size)
    control = _quiet(recommend_calibration_strategy, yy, pp, gg)
    assert control.disparity_assessed is True
    assert "group disparities are within 0.05" in control.rationale

    yc = np.r_[yy, np.zeros(15, int)]
    pc = np.r_[pp, np.full(15, 0.95)]
    gc = np.r_[gg, ["C"] * 15]
    subset = _quiet(recommend_calibration_strategy, yc, pc, gc)
    assert "group disparities are within 0.05" not in subset.rationale
    assert "does not cover every group" in subset.rationale
    assert subset.not_assessed_groups == ["C"]


# --------------------------------------------------------------------------
# ReweightingAnalyzer.full_analysis: nothing compared is neither True nor False
# --------------------------------------------------------------------------


def test_no_method_reduced_disparity_is_none_when_every_method_failed():
    y, p = _miscalibrated(n=200)
    report = _quiet(lambda: ReweightingAnalyzer(y, p, np.array(["a"] * y.size)).full_analysis())
    assert report.method_results == [] and report.failed_methods
    assert report.metadata["no_method_reduced_disparity"] is None
    assert report.to_dict()["metadata"]["no_method_reduced_disparity"] is None
    assert "NOT A MITIGATION" not in report.summary()

    rng = np.random.default_rng(5)
    g = np.array(["A", "B"])[rng.integers(0, 2, 300)]
    ps = np.clip(rng.uniform(0, 1, 300) + np.where(g == "A", 0.15, -0.15), 0, 1)
    ys = (rng.uniform(size=300) < ps).astype(int)
    healthy = _quiet(lambda: ReweightingAnalyzer(ys, ps, g).full_analysis())
    assert healthy.comparison_summary
    assert isinstance(healthy.metadata["no_method_reduced_disparity"], bool)


# --------------------------------------------------------------------------
# FairnessTrainingAnalyzer.evaluate_baseline: a constant baseline is vacuous
# --------------------------------------------------------------------------


def _training_frame(seed=2, n=240):
    rng = np.random.default_rng(seed)
    g = np.array(["a", "b"])[rng.integers(0, 2, n)]
    X = np.c_[rng.normal(size=n), (g == "a").astype(float)]
    y = (rng.uniform(size=n) < np.where(g == "a", 0.7, 0.3)).astype(int)
    return X, y, g


def test_a_constant_baseline_carries_the_degeneracy_flag():
    from vfairness.in_processing.analyzer import FairnessTrainingAnalyzer

    X, y, g = _training_frame()
    analyzer = FairnessTrainingAnalyzer(X, y, g)
    baseline, messages = _caught(analyzer.evaluate_baseline, y_pred=np.ones(y.size, dtype=int))
    assert baseline.constraint_satisfied is True  # the measurement itself is real
    assert baseline.parameters["degenerate_constant_predictions"] is True
    assert baseline.parameters["n_prediction_classes"] == 1
    assert any("ONE label" in m for m in messages)

    real = np.where(g == "a", 1, 0)
    control, control_messages = _caught(analyzer.evaluate_baseline, y_pred=real)
    assert control.parameters["degenerate_constant_predictions"] is False
    assert control.parameters["n_prediction_classes"] == 2
    assert not any("ONE label" in m for m in control_messages)

    # Regression has no 0/1 decisions: the rule does not apply, so the flag is None.
    target = X[:, 0] * 2.0 + 1.0
    regression = FairnessTrainingAnalyzer(X, target, g, task_type="regression")
    flat, flat_messages = _caught(regression.evaluate_baseline, y_pred=np.full(y.size, 1.0))
    assert flat.parameters["degenerate_constant_predictions"] is None
    assert not any("ONE label" in m for m in flat_messages)


def test_the_report_carries_the_vacuous_baseline_to_its_summary():
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression

    from vfairness.in_processing.analyzer import FairnessTrainingAnalyzer

    X, y, g = _training_frame()
    constant = DummyClassifier(strategy="constant", constant=1)
    report = _quiet(
        FairnessTrainingAnalyzer(X, y, g).full_analysis,
        constant,
        include_comparisons=False,
        include_tradeoffs=False,
    )
    assert report.baseline_metrics["degenerate_constant_predictions"] is True
    assert "VACUOUS" in report.summary()

    healthy = _quiet(
        FairnessTrainingAnalyzer(X, y, g).full_analysis,
        LogisticRegression(),
        include_comparisons=False,
        include_tradeoffs=False,
    )
    assert healthy.baseline_metrics["degenerate_constant_predictions"] is False
    assert "VACUOUS" not in healthy.summary()


# --------------------------------------------------------------------------
# find_feasible_region: a region satisfied only by the trivial cut
# --------------------------------------------------------------------------


def _only_trivial_frame():
    """The audit's frame: 300 rows, group A's scores shifted up and B's down by 0.1,
    clipped to [0.01, 0.99]. The clip puts rows of both groups on 0.01."""
    rng = np.random.default_rng(9)
    g = np.array(["A", "B"])[rng.integers(0, 2, 300)]
    p = np.clip(rng.uniform(0, 1, 300) + np.where(g == "A", 0.1, -0.1), 0.01, 0.99)
    y = (rng.uniform(size=300) < p).astype(int)
    return y, p, g


def test_a_region_satisfied_only_by_the_accept_everybody_cut_says_so():
    y, p, g = _only_trivial_frame()
    analyzer = ThresholdAnalyzer(y, p, g)
    region, messages = _caught(analyzer.find_feasible_region, "demographic_parity")
    # Recomputed independently: the demographic-parity gap at every grid cut,
    # against the default tolerance of 0.05.
    satisfying, trivial = 0, 0
    for t in np.linspace(0.01, 0.99, 100):
        d = p >= t
        if abs(d[g == "A"].mean() - d[g == "B"].mean()) <= 0.05:
            satisfying += 1
            trivial += int(d.sum() in (0, d.size))
    assert satisfying >= 1 and trivial == satisfying
    assert region.status == "feasible"  # the measurement on those cuts is real
    assert region.n_feasible == satisfying
    assert region.n_trivial_feasible == trivial
    assert region.only_trivial_cuts is True
    assert _region_not_a_search(region) is True
    assert any("every row on one side" in m for m in messages)
    d = _region_to_dict(region)
    assert d["only_trivial_cuts"] is True and d["n_trivial_feasible"] == region.n_feasible

    report = _quiet(analyzer.full_analysis)
    dp_line = [ln for ln in report.summary().splitlines() if "demographic_parity: [" in ln]
    assert dp_line and "NOT A FINDING" in dp_line[0]
    assert any("not a usable threshold" in r for r in report.recommendations)
    assert not any("is narrow" in r and "demographic_parity" in r for r in report.recommendations)


def test_a_region_with_real_cuts_is_not_flagged():
    rng = np.random.default_rng(8)
    half = rng.uniform(0.02, 0.98, 150)
    p = np.r_[half, half]  # identical score distributions: DP holds at real cuts
    y = (rng.uniform(size=300) < p).astype(int)
    g = np.array(["A"] * 150 + ["B"] * 150)
    region = _quiet(ThresholdAnalyzer(y, p, g).find_feasible_region, "demographic_parity")
    assert region.n_feasible > region.n_trivial_feasible
    assert region.only_trivial_cuts is False
    assert _region_not_a_search(region) is False
    # A hand-built region carries no count and is not evidence either way.
    assert FeasibleRegion(0.2, 0.3).only_trivial_cuts is False


# --------------------------------------------------------------------------
# CorrelationPenalty, BaseFairnessLoss reduction
# --------------------------------------------------------------------------


def test_a_two_row_correlation_is_not_a_measured_dependence():
    torch = pytest.importorskip("torch")
    from vfairness.in_processing.regularizers.fairness_regularizers import CorrelationPenalty

    for preds in ([0.3, 0.7], [0.7, 0.3], [0.1, 0.9]):
        _, metrics = _quiet(
            CorrelationPenalty(0.1), torch.tensor(preds), torch.tensor([0, 1]), return_metrics=True
        )
        assert math.isnan(metrics.dependence_measure)
        assert metrics.measured is False

    preds = np.array([0.3, 0.7, 0.4, 0.9, 0.2])
    sens = np.array([0, 1, 0, 1, 1])
    _, metrics = _quiet(
        CorrelationPenalty(0.1),
        torch.tensor(preds, dtype=torch.float32),
        torch.tensor(sens),
        return_metrics=True,
    )
    expected = float(np.corrcoef(preds, sens)[0, 1])
    assert metrics.measured is True
    assert abs(metrics.dependence_measure) == pytest.approx(abs(expected), abs=1e-4)


@pytest.mark.parametrize("bad", ["banana", "Mean", "SUM", "", None, 1])
def test_an_unknown_reduction_is_refused(bad):
    pytest.importorskip("torch")
    from vfairness.in_processing.loss_functions.fairness_losses import DemographicParityLoss

    with pytest.raises(ValueError, match="reduction must be"):
        DemographicParityLoss(0.5, reduction=bad)


def test_the_three_documented_reductions_are_honoured():
    torch = pytest.importorskip("torch")
    from vfairness.in_processing.loss_functions.fairness_losses import DemographicParityLoss

    torch.manual_seed(0)
    yp, yt, s = torch.rand(20), (torch.rand(20) < 0.5).float(), torch.randint(0, 2, (20,))
    shapes = {}
    for reduction in ("mean", "sum", "none"):
        out = _quiet(DemographicParityLoss(0.5, reduction=reduction), yp, yt, s)
        shapes[reduction] = tuple(out.shape)
    assert shapes == {"mean": (), "sum": (), "none": (20,)}


# --------------------------------------------------------------------------
# identify_proxy_variables: a NaN threshold is refused in both screens
# --------------------------------------------------------------------------


def _proxy_frame(seed=11, n=500):
    rng = np.random.default_rng(seed)
    race = rng.integers(0, 2, n)
    return pd.DataFrame(
        {
            "race": race,
            "income": race * 2 + rng.normal(size=n) * 0.3,
            "noise": rng.normal(size=n),
        }
    )


def _screens():
    from vfairness.preprocessing.bias_detection.proxy import identify_proxy_variables as bd
    from vfairness.preprocessing.feature_engineering.correlation import (
        identify_proxy_variables as fe,
    )

    return {"bias_detection": bd, "feature_engineering": fe}


BAD_THRESHOLDS = [float("nan"), float("inf"), -0.1, 1.5, True, "0.3"]


@pytest.mark.parametrize("bad", BAD_THRESHOLDS)
def test_the_bias_detection_screen_refuses_a_threshold_that_cannot_gate(bad):
    with pytest.raises(ConfigurationError, match="correlation_threshold"):
        _quiet(_screens()["bias_detection"], _proxy_frame(), ["race"], correlation_threshold=bad)


@pytest.mark.parametrize("bad", BAD_THRESHOLDS)
def test_the_feature_engineering_screen_reports_a_threshold_that_cannot_gate(bad):
    """This module answers a setting that cannot gate as a could-not-check, as its
    find_proxy_chains does (P2-13), so FeatureEngineeringAnalyzer still runs."""
    result, messages = _caught(
        _screens()["feature_engineering"], _proxy_frame(), ["race"], correlation_threshold=bad
    )
    assert len(result) == 0
    assert result.complete is False
    assert "correlation_threshold" in result.not_screened_reason
    assert any("correlation_threshold" in m for m in messages)


@pytest.mark.parametrize("screen", ["bias_detection", "feature_engineering"])
def test_a_real_threshold_still_screens(screen):
    for threshold in (0.0, 0.3, 1):
        found = _quiet(
            _screens()[screen], _proxy_frame(), ["race"], correlation_threshold=threshold
        )
        if threshold < 1:
            assert "income" in [r.feature for r in found]
        assert getattr(found, "complete", True) is True


@pytest.mark.parametrize("bad", [float("nan"), 0.0, -0.05, 1.5])
def test_a_significance_level_that_cannot_gate_is_reported_by_feature_engineering(bad):
    fe = _screens()["feature_engineering"]
    result = _quiet(fe, _proxy_frame(), ["race"], significance_level=bad)
    assert len(result) == 0 and result.complete is False
    assert "significance_level" in result.not_screened_reason
    healthy = _quiet(fe, _proxy_frame(), ["race"], significance_level=1.0)
    assert "income" in [r.feature for r in healthy] and healthy.complete is True


# --------------------------------------------------------------------------
# integrated_calibration_index: measured on the labelled rows
# --------------------------------------------------------------------------


def _ici_frame(seed=11, n=400):
    rng = np.random.default_rng(seed)
    g = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < p).astype(float)
    return y, p, g


def test_one_missing_label_does_not_refuse_its_group():
    y, p, g = _ici_frame()
    y[250] = np.nan
    result, messages = _caught(integrated_calibration_index, y, p, g)
    keep = np.isfinite(y)
    # Recomputed independently: the same call on the labelled rows alone, at the
    # bandwidth the first call chose.
    dropped = _quiet(
        integrated_calibration_index, y[keep], p[keep], g[keep], bandwidth=result.bandwidth
    )
    for k in ("A", "B"):
        assert result.group_ici[k] == pytest.approx(dropped.group_ici[k], rel=1e-12)
        assert result.group_ici_debiased[k] == pytest.approx(
            dropped.group_ici_debiased[k], rel=1e-9
        )
    assert result.overall_ici == pytest.approx(dropped.overall_ici, rel=1e-12)
    assert result.ici_disparity_debiased == pytest.approx(dropped.ici_disparity_debiased, rel=1e-9)
    assert result.uncovered_groups == []
    assert result.n_missing_labels == 1
    assert result.to_dict()["n_missing_labels"] == 1
    assert any("1 of 400 row(s) carry no label" in m for m in messages)

    interval = _quiet(integrated_calibration_index_with_ci, y, p, g, n_bootstrap=50, random_state=0)
    assert math.isfinite(interval.lower_bound) and math.isfinite(interval.upper_bound)
    assert interval.point_estimate == pytest.approx(result.ici_disparity_debiased, rel=1e-9)
    # The interval resamples the same labelled rows: the same call on the dropped
    # frame, same seed and bandwidth, gives the same per-group standard errors.
    ref = _quiet(
        integrated_calibration_index_with_ci,
        y[keep],
        p[keep],
        g[keep],
        bandwidth=result.bandwidth,
        n_bootstrap=50,
        random_state=0,
    )
    ses = interval.metadata["group_plug_in_standard_error"]
    assert all(math.isfinite(v) for v in ses.values())
    assert ses == pytest.approx(ref.metadata["group_plug_in_standard_error"], rel=1e-9)
    assert interval.upper_bound == pytest.approx(ref.upper_bound, rel=1e-9)


def test_a_group_with_too_few_labels_is_still_unmeasured():
    y, p, g = _ici_frame()
    y[(g == "B") & (np.arange(y.size) >= 220)] = np.nan  # 20 labels left in B
    result = _quiet(integrated_calibration_index, y, p, g)
    assert math.isnan(result.group_ici["B"]) and math.isnan(result.group_ici_debiased["B"])
    assert math.isfinite(result.group_noise_floor["B"])
    assert result.uncovered_groups == ["B"]
    assert math.isnan(result.ici_disparity_debiased)
    assert result.has_significant_disparity is None
    assert result.n_missing_labels == 180

    full = _quiet(integrated_calibration_index, *_ici_frame())
    assert full.n_missing_labels == 0 and full.uncovered_groups == []
    assert all(math.isfinite(v) for v in full.group_ici.values())


# --------------------------------------------------------------------------
# Pins for three serialisers (SEMI-PROVEN in R-03)
# --------------------------------------------------------------------------


def test_ici_to_dict_carries_the_debiased_fields_and_their_third_state():
    y, p, g = _ici_frame()
    result = _quiet(integrated_calibration_index, y, p, g)
    d = result.to_dict()
    deb = d["group_ici_debiased"]
    assert set(deb) == {"A", "B"} and all(math.isfinite(v) for v in deb.values())
    assert deb == pytest.approx(result.group_ici_debiased, rel=1e-12)
    assert d["group_noise_floor"] == pytest.approx(result.group_noise_floor, rel=1e-12)
    # The gap is recomputed from the per-group values, not copied.
    assert d["ici_disparity_debiased"] == pytest.approx(
        max(deb.values()) - min(deb.values()), abs=1e-12
    )
    assert d["ici_disparity_debiased"] > 0.0

    y_b = y.copy()
    y_b[g == "B"] = np.nan  # B carries no label at all
    unmeasured_result = _quiet(integrated_calibration_index, y_b, p, g)
    unmeasured = unmeasured_result.to_dict()
    assert "ici_disparity_debiased" in unmeasured and "group_ici_debiased" in unmeasured
    # FU-06: the dict writes None for the unmeasured number, the object keeps NaN.
    assert unmeasured["ici_disparity_debiased"] is None
    assert unmeasured["group_ici_debiased"]["B"] is None
    assert math.isnan(unmeasured_result.ici_disparity_debiased)
    assert math.isnan(unmeasured_result.group_ici_debiased["B"])
    assert math.isfinite(unmeasured["group_ici_debiased"]["A"])
    assert unmeasured["has_significant_disparity"] is None


def test_threshold_impact_to_dict_keeps_a_nan_performance_metric():
    rng = np.random.default_rng(3)
    g = np.array(["A", "B"])[rng.integers(0, 2, 200)]
    p = rng.uniform(0.05, 0.9, 200)
    y = (rng.uniform(size=200) < p).astype(int)
    analyzer = ThresholdAnalyzer(y, p, g)

    healthy = _quiet(analyzer.analyze_threshold, 0.5).to_dict()
    pred = p >= 0.5
    precision = float(np.sum(pred & (y == 1)) / np.sum(pred))
    recall = float(np.sum(pred & (y == 1)) / np.sum(y == 1))
    assert healthy["performance_metrics"]["precision"] == pytest.approx(precision, abs=1e-12)
    assert healthy["performance_metrics"]["recall"] == pytest.approx(recall, abs=1e-12)
    mask_a = g == "A"
    prec_a = float(np.sum(pred[mask_a] & (y[mask_a] == 1)) / np.sum(pred[mask_a]))
    assert healthy["group_metrics"]["A"]["precision"] == pytest.approx(prec_a, abs=1e-12)

    # Nobody approved at 0.95: precision is 0/0, not 0.0.
    assert not np.any(p >= 0.95)
    empty_result = _quiet(analyzer.analyze_threshold, 0.95)
    empty = empty_result.to_dict()
    # FU-06: the dict writes None for 0/0, the object keeps NaN.
    assert empty["performance_metrics"]["precision"] is None
    assert all(empty["group_metrics"][k]["precision"] is None for k in ("A", "B"))
    assert math.isnan(empty_result.performance_metrics["precision"])
    assert all(math.isnan(empty_result.group_metrics[k]["precision"]) for k in ("A", "B"))
    assert empty["performance_metrics"]["recall"] == pytest.approx(0.0, abs=1e-12)


def test_training_metrics_to_dict_keeps_an_unassessed_fairness_average():
    torch = pytest.importorskip("torch")
    from vfairness.in_processing.loss_functions.fairness_losses import DemographicParityLoss

    def epoch(sensitive):
        torch.manual_seed(0)
        loss = DemographicParityLoss(0.5)
        for _ in range(3):
            yp, yt = torch.rand(40), (torch.rand(40) < 0.5).float()
            _quiet(loss, yp, yt, sensitive)
        return _quiet(loss.end_epoch)

    one_group = epoch(torch.zeros(40, dtype=torch.long))
    d = one_group.to_dict()
    # FU-06: the object keeps NaN, the dict writes None.
    assert math.isnan(one_group.avg_fairness_loss)
    assert d["avg_fairness_loss"] is None
    assert math.isfinite(d["avg_task_loss"])
    assert d["convergence_info"]["n_batches_fairness_assessed"] == 0
    assert d["convergence_info"]["n_batches_fairness_unassessable"] == 3

    torch.manual_seed(1)
    sensitive = torch.randint(0, 2, (40,))
    healthy = epoch(sensitive)
    hd = healthy.to_dict()
    assert math.isfinite(hd["avg_fairness_loss"]) and hd["avg_fairness_loss"] > 0.0
    assert hd["avg_fairness_loss"] == pytest.approx(healthy.avg_fairness_loss, rel=1e-12)
    assert hd["convergence_info"]["n_batches_fairness_assessed"] == 3
