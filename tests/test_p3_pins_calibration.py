"""Pins for eight calibration units that were graded SEMI-PROVEN.

The four chart wrappers exported at the top of ``vfairness``, the two chart
functions in ``post_processing.calibration.visualization`` they share with
them, and two ``CalibrationAnalyzer`` accessors.

The fixture is built so every expected number can be written down by hand:
every row scores 0.3, group a holds 90 positives in 300 rows (calibrated, ECE
0.0) and group b holds 210 in 300 (true rate 0.7, ECE 0.4). Pooled, the true
rate is 0.5, so the overall ECE is 0.2.

One unit was not honest when re-run on 2026-11-28 and was fixed:
``CalibrationAnalyzer.get_recommendation`` dropped the analyzer's own
``min_group_size`` and decided at the default of 30. On two 40-row groups and
a gate of 50 it returned "group_specific_isotonic", priority "high",
``disparity_assessed`` True, while ``analyze_disparity`` on the same object had
excluded both groups and answered NaN.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import vfairness  # noqa: E402
from vfairness.post_processing.calibration import visualization as calibration_plots  # noqa: E402
from vfairness.post_processing.calibration.analyzer import CalibrationAnalyzer  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _two_groups(n: int = 300):
    groups = np.array(["a"] * n + ["b"] * n)
    y_prob = np.full(2 * n, 0.3)
    y_true = np.r_[(np.arange(n) < 0.3 * n).astype(int), (np.arange(n) < 0.7 * n).astype(int)]
    return y_true, y_prob, groups


def _labels(axes):
    return [line.get_label() for line in axes.get_lines()]


def _texts(axes):
    return [t.get_text() for t in axes.texts]


# ---------------------------------------------------------------------------
# plot_calibration_comparison, module function and top-level wrapper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "plot",
    [calibration_plots.plot_calibration_comparison, vfairness.plot_calibration_comparison],
    ids=["visualization.plot_calibration_comparison", "vfairness.plot_calibration_comparison"],
)
def test_plot_calibration_comparison_labels_each_curve_with_its_measured_ece(plot):
    y_true, y_prob, _ = _two_groups()
    axes = _quiet(
        plot,
        {"scored": y_prob, "recalibrated": (y_prob, np.full(len(y_prob), 0.5))},
        y_true,
        title="Comparison under test",
    )
    # By hand: 0.3 against a pooled rate of 0.5 is 0.200; 0.5 against 0.5 is a
    # MEASURED zero and must print as one. The tuple's AFTER element is drawn.
    assert _labels(axes) == ["Perfect", "scored (ECE=0.200)", "recalibrated (ECE=0.000)"]
    assert axes.get_title() == "Comparison under test"


@pytest.mark.parametrize(
    "plot",
    [calibration_plots.plot_calibration_comparison, vfairness.plot_calibration_comparison],
    ids=["visualization.plot_calibration_comparison", "vfairness.plot_calibration_comparison"],
)
def test_plot_calibration_comparison_prints_nan_for_an_unmeasurable_ece(plot):
    """REFUSAL. plot_calibration_comparison on zero rows: the legend says
    ECE=nan, never ECE=0.000 (perfect calibration). Since G2-15 (2026-12-01)
    zero rows are below the library's 10-row floor and the legend says why."""
    axes = _quiet(plot, {"empty": np.array([])}, np.array([]))
    assert _labels(axes) == ["Perfect", "empty (ECE=nan, not measured: n=0 < 10)"]


# ---------------------------------------------------------------------------
# plot_group_calibration (top-level wrapper)
# ---------------------------------------------------------------------------


def test_plot_group_calibration_wrapper_labels_each_group_with_its_ece():
    y_true, y_prob, groups = _two_groups()
    axes = _quiet(vfairness.plot_group_calibration, y_true, y_prob, groups, title="By group")
    assert _labels(axes) == [
        "Perfect",
        "Overall (ECE=0.200)",
        "a (ECE=0.000, n=300)",
        "b (ECE=0.400, n=300)",
    ]
    assert axes.get_title() == "By group"
    assert _texts(axes) == []


def test_plot_group_calibration_wrapper_names_a_group_too_small_to_draw():
    """REFUSAL. vfairness.plot_group_calibration with a five-row group: no curve
    for it, and the chart names it as not measured rather than dropping it."""
    y_true, y_prob, _ = _two_groups()
    groups = np.array(["a"] * 595 + ["b"] * 5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        axes = vfairness.plot_group_calibration(y_true, y_prob, groups)
    assert not any(label.startswith("b ") for label in _labels(axes))
    assert "Not measured (n<10): b (n=5)" in _texts(axes)
    assert any("NOT MEASURED" in str(w.message) for w in caught)


# ---------------------------------------------------------------------------
# plot_calibration_disparity (top-level wrapper)
# ---------------------------------------------------------------------------


def _bars(axes):
    return [b.get_height() for b in axes.patches]


def test_plot_calibration_disparity_wrapper_draws_the_measured_bars():
    y_true, y_prob, groups = _two_groups()
    disparity = _quiet(CalibrationAnalyzer(y_true, y_prob, groups).analyze_disparity)
    figure = _quiet(vfairness.plot_calibration_disparity, disparity, title="Disparity under test")
    ece, mce, brier = figure.axes[:3]

    assert _bars(ece) == pytest.approx([0.0, 0.4], abs=1e-9)
    assert _bars(mce) == pytest.approx([0.0, 0.4], abs=1e-9)
    # By hand: 0.3 scored against 30 % positives is 0.3*0.49 + 0.7*0.09 = 0.21,
    # and against 70 % positives 0.7*0.49 + 0.3*0.09 = 0.37.
    assert _bars(brier) == pytest.approx([0.21, 0.37], abs=1e-9)
    assert figure._suptitle.get_text() == "Disparity under test"  # noqa: SLF001
    assert _texts(ece) == []


def test_plot_calibration_disparity_wrapper_marks_a_comparison_never_made():
    """REFUSAL. vfairness.plot_calibration_disparity of a one-group result: the
    figure says no disparity was measured instead of drawing a comparison."""
    y_true, y_prob, _ = _two_groups()
    disparity = _quiet(
        CalibrationAnalyzer(y_true, y_prob, np.array(["a"] * len(y_true))).analyze_disparity
    )
    assert math.isnan(disparity.ece_disparity), "anti-vacuity"
    figure = _quiet(vfairness.plot_calibration_disparity, disparity)
    assert any("Disparity not measured" in t for t in _texts(figure.axes[0]))


def test_plot_calibration_disparity_marks_each_bar_nobody_measured():
    """REFUSAL, held here on its own (G2-15 audit, 2026-12-01: removing the
    per-bar marks left this file green). A group that cleared the size gate and
    has no computable calibration error gets no bar on any panel, its
    fabricated MCE of 0.0 included, and each panel says "not measured" at its
    position; the measured group keeps its bars (the control half)."""
    from types import SimpleNamespace

    result = SimpleNamespace(
        group_ece={"A": 0.3006, "B": float("nan")},
        group_mce={"A": 0.4248, "B": 0.0},
        group_brier={"A": 0.0927, "B": float("nan")},
        excluded_groups=[],
    )
    figure = _quiet(vfairness.plot_calibration_disparity, result)
    for panel, measured in zip(figure.axes[:3], (0.3006, 0.4248, 0.0927)):
        heights = _bars(panel)
        assert heights[0] == pytest.approx(measured)
        assert math.isnan(heights[1]), "an unmeasured group was drawn a bar"
        assert _texts(panel).count("not measured") == 1, _texts(panel)


def test_plot_calibration_disparity_wrapper_names_an_excluded_group():
    y_true, y_prob, _ = _two_groups()
    groups = np.array(["a"] * 300 + ["b"] * 280 + ["c"] * 20)
    disparity = _quiet(CalibrationAnalyzer(y_true, y_prob, groups).analyze_disparity)
    figure = _quiet(vfairness.plot_calibration_disparity, disparity)
    assert "2 of 3 groups compared; c excluded" in figure._suptitle.get_text()  # noqa: SLF001
    assert "Not measured (below min_group_size): c" in _texts(figure.axes[0])


# ---------------------------------------------------------------------------
# plot_tradeoff_curve, module function and top-level wrapper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "plot",
    [calibration_plots.plot_tradeoff_curve, vfairness.plot_tradeoff_curve],
    ids=["visualization.plot_tradeoff_curve", "vfairness.plot_tradeoff_curve"],
)
def test_plot_tradeoff_curve_draws_every_measured_threshold(plot):
    y_true, y_prob, groups = _two_groups()
    tradeoff = _quiet(CalibrationAnalyzer(y_true, y_prob, groups).analyze_tradeoffs)
    axes = _quiet(plot, tradeoff, title="Trade-off under test")

    points = np.asarray(axes.collections[0].get_offsets())
    expected = np.array(
        [[m["ece"], m["fairness_violation"]] for m in tradeoff.metrics_at_thresholds.values()]
    )
    assert points == pytest.approx(expected)
    # Independently, at t=0.5 nobody is predicted positive, so the FPR gap is 0.
    assert tradeoff.current_point.fairness_violation == pytest.approx(0.0)
    assert tradeoff.current_point.calibration_error == pytest.approx(0.2)
    assert f"Trade-off Severity: {tradeoff.tradeoff_severity.upper()}" in _texts(axes)
    assert tradeoff.tradeoff_severity != "not assessed"
    assert axes.get_title() == "Trade-off under test"


@pytest.mark.parametrize(
    "plot",
    [calibration_plots.plot_tradeoff_curve, vfairness.plot_tradeoff_curve],
    ids=["visualization.plot_tradeoff_curve", "vfairness.plot_tradeoff_curve"],
)
def test_plot_tradeoff_curve_says_not_assessed_for_one_group(plot):
    """REFUSAL. plot_tradeoff_curve of a one-group analysis: the severity box
    reads NOT ASSESSED and the current point is not drawn at a position."""
    y_true, y_prob, _ = _two_groups()
    tradeoff = _quiet(
        CalibrationAnalyzer(y_true, y_prob, np.array(["a"] * len(y_true))).analyze_tradeoffs
    )
    axes = _quiet(plot, tradeoff)
    assert "Trade-off Severity: NOT ASSESSED" in _texts(axes)
    drawn = [np.ma.asarray(c.get_offsets()) for c in axes.collections]
    assert all(np.ma.count(points) == 0 for points in drawn), drawn


# ---------------------------------------------------------------------------
# CalibrationAnalyzer.get_calibration_curve
# ---------------------------------------------------------------------------


def test_get_calibration_curve_measures_the_group_it_is_asked_for():
    y_true, y_prob, groups = _two_groups()
    analyzer = CalibrationAnalyzer(y_true, y_prob, groups)

    overall = analyzer.get_calibration_curve()
    a_curve = analyzer.get_calibration_curve(group="a")
    b_curve = analyzer.get_calibration_curve(group="b")
    assert overall.overall_ece == pytest.approx(0.2)
    assert a_curve.overall_ece == pytest.approx(0.0, abs=1e-12)
    assert b_curve.overall_ece == pytest.approx(0.4)
    assert b_curve.prob_true.tolist() == pytest.approx([0.7])
    assert int(b_curve.bin_counts.sum()) == 300


def test_get_calibration_curve_refuses_a_group_it_does_not_hold():
    """REFUSAL. CalibrationAnalyzer.get_calibration_curve for a group name the
    data does not carry raises, rather than answering with the pooled curve."""
    y_true, y_prob, groups = _two_groups()
    with pytest.raises(KeyError, match="nope"):
        CalibrationAnalyzer(y_true, y_prob, groups).get_calibration_curve(group="nope")


def test_get_calibration_curve_of_a_small_group_carries_its_count():
    """A five-row group still gets its curve, and the five rows are in it: the
    sample size is on the result, so a reader can weigh it."""
    y_true, y_prob, _ = _two_groups()
    groups = np.array(["a"] * 595 + ["b"] * 5)
    curve = CalibrationAnalyzer(y_true, y_prob, groups).get_calibration_curve(group="b")
    assert int(curve.bin_counts.sum()) == 5
    # The last five rows of group b's block are all negatives: 0.3 against 0.0.
    assert curve.overall_ece == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# CalibrationAnalyzer.get_recommendation
# ---------------------------------------------------------------------------


def test_get_recommendation_rests_on_a_measured_disparity():
    y_true, y_prob, groups = _two_groups()
    recommendation = _quiet(
        CalibrationAnalyzer(y_true, y_prob, groups).get_recommendation, "lending"
    )
    assert recommendation.disparity_assessed is True
    assert recommendation.not_assessed_groups == []
    assert recommendation.strategy == "group_specific_isotonic"
    assert recommendation.priority == "high"


def test_get_recommendation_honours_the_analyzers_own_size_gate():
    """REFUSAL. CalibrationAnalyzer.get_recommendation on two 40-row groups with
    min_group_size=50: analyze_disparity excludes both, so the recommendation
    may not rest on a disparity between them."""
    y_true, y_prob, groups = _two_groups(n=40)
    analyzer = CalibrationAnalyzer(y_true, y_prob, groups, min_group_size=50)
    disparity = _quiet(analyzer.analyze_disparity)
    assert sorted(disparity.excluded_groups) == ["a", "b"] and math.isnan(disparity.ece_disparity)

    recommendation = _quiet(analyzer.get_recommendation, "lending")
    assert recommendation.disparity_assessed is False
    assert sorted(recommendation.not_assessed_groups) == ["a", "b"]
    assert recommendation.strategy != "group_specific_isotonic"
    assert "NOT ASSESSED" in recommendation.rationale


def test_get_recommendation_measures_what_a_lower_gate_admits():
    """OVER-CORRECTION CONTROL. Two 10-row groups and min_group_size=5: the
    analyzer measures the disparity, so the recommendation must not call it
    NOT ASSESSED (it did, at the default gate of 30)."""
    y_true, y_prob, groups = _two_groups(n=10)
    analyzer = CalibrationAnalyzer(y_true, y_prob, groups, min_group_size=5)
    assert math.isfinite(_quiet(analyzer.analyze_disparity).ece_disparity)

    recommendation = _quiet(analyzer.get_recommendation, "lending")
    assert recommendation.disparity_assessed is True
    assert recommendation.not_assessed_groups == []
    assert "NOT ASSESSED" not in recommendation.rationale


def test_get_recommendation_is_cached_per_context():
    y_true, y_prob, groups = _two_groups()
    analyzer = CalibrationAnalyzer(y_true, y_prob, groups)
    lending = _quiet(analyzer.get_recommendation, "lending")
    general = _quiet(analyzer.get_recommendation, "general")
    assert analyzer.get_recommendation("lending") is lending
    assert analyzer.get_recommendation("general") is general
