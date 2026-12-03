"""Fix wave R-01: what the re-audit of batch R-01 proved, pinned.

The second examiner of re-audit batch R-01 overturned six grades: two markdown
renderers whose could-not-check cell had no test that could fail
(``PolicyDecision.to_markdown_report``, ``FairnessReportCard.to_markdown``), and
four producers that graded what nobody could measure (the dashboard painting a
gap pass-green against a bound no gap can exceed, two calibration charts
grading non-binary labels, and a power chart accepting a target of 0 or NaN and
a power of 1.7). It also named out-of-batch defects in ``BiasMonitor``,
``classification_fairness_report``, ``DataBiasValidator``,
``FairnessTestSuite``, ``InteractiveConfig`` and
``compute_adverse_action_reasons``.

Every section has a healthy control proving that real data is still measured,
and expected numbers are recomputed here rather than copied from the output.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError, InvalidDataError

TEXT_NODE = re.compile(r"<text\b[^>]*>(.*?)</text>", re.S | re.I)
TAG = re.compile(r"<[^>]+>")


def visible(svg: str) -> str:
    out = []
    for raw in TEXT_NODE.findall(svg):
        stripped = TAG.sub("", raw).strip()
        if stripped:
            out.append(stripped)
    return " | ".join(out)


def desc(svg: str) -> str:
    match = re.search(r"<desc[^>]*>(.*?)</desc>", svg, re.S)
    return match.group(1) if match else ""


def _md_cells(line: str):
    return [c.strip() for c in line.strip().strip("|").split("|")]


# ---------------------------------------------------------------------------
# 1. PolicyDecision.to_markdown_report: the Value cell of an unmeasured item
# ---------------------------------------------------------------------------


def _policy_decision(attributes):
    from vfairness.operations.cicd.coverage import CoveragePolicy
    from vfairness.operations.cicd.gate import GateConfig, ModelFairnessGate

    rng = np.random.default_rng(7)
    n = 800
    sex = np.array(["f", "m"] * (n // 2))
    race = np.repeat(["x", "y"], n // 2)
    y_true = rng.integers(0, 2, n)
    # Group f is selected far more often than m: a real, findable gap.
    y_pred = np.where(sex == "f", rng.random(n) < 0.7, rng.random(n) < 0.4).astype(int)
    policy = CoveragePolicy(
        "p", "1", ("sex", "race"), {"demographic_parity_difference": 0.1}, (("sex", "race"),)
    )
    columns = {"sex": sex, "race": race}
    attrs = {k: columns[k] for k in attributes}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decision = ModelFairnessGate(config=GateConfig()).evaluate_against_policy(
            policy, y_true, y_pred, attrs
        )
    return decision, sex, y_pred


def _policy_rows(decision):
    md = decision.to_markdown_report()
    header = "| Required | Metric | Coverage | Measured | Value | Threshold used | Policy bound |"
    assert header in md
    rows = {}
    for item in decision.items:
        matches = [
            _md_cells(line)
            for line in md.splitlines()
            if line.startswith("| ")
            and _md_cells(line)[:2] == [item.label, item.metric]
            and line != header
        ]
        assert len(matches) == 1, (item.label, item.metric, md)
        rows[(item.label, item.metric)] = (item, matches[0][4])
    return rows


def test_an_item_nobody_measured_reads_not_measured_in_the_value_cell():
    """``race`` not supplied: its items carry value None, and the Value cell is
    the only place on the row a number could be invented. Printing 0.0000 there
    left every policy test file green before this pin (R-01 sabotage)."""
    decision, _, _ = _policy_decision(("sex",))
    rows = _policy_rows(decision)
    absent = [(k, cell) for k, (item, cell) in rows.items() if item.value is None]
    assert absent, "the fixture must leave at least one required item unmeasured"
    for key, cell in absent:
        assert cell == "not measured", (key, cell)
        assert not re.search(r"\d", cell), (key, cell)


def test_control_a_measured_item_prints_its_own_value():
    decision, sex, y_pred = _policy_decision(("sex", "race"))
    rows = _policy_rows(decision)
    item, cell = rows[("sex", "demographic_parity_difference")]
    expected = abs(y_pred[sex == "f"].mean() - y_pred[sex == "m"].mean())
    assert item.value is not None and math.isfinite(item.value)
    assert float(cell) == pytest.approx(expected, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. FairnessReportCard.to_markdown: a could-not-check row is neither FAIL nor Pass
# ---------------------------------------------------------------------------


def _simple_card_rows(y_true, y_pred, groups, **config):
    from vfairness.operations.cicd.gate import FairnessReportCard, GateConfig, ModelFairnessGate

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decision = ModelFairnessGate(config=GateConfig(**config)).evaluate(y_true, y_pred, groups)
    md = FairnessReportCard(decision).to_markdown()
    assert "| Metric | Value | Threshold | Result |" in md
    rows = {}
    for ev in decision.metric_evaluations:
        hits = [
            _md_cells(line) for line in md.splitlines() if line.startswith(f"| {ev.metric_name} |")
        ]
        assert len(hits) == 1, (ev.metric_name, md)
        rows[ev.metric_name] = hits[0][3]
    return rows


def test_a_single_group_card_reads_could_not_check_on_every_row():
    y = np.array([0, 1] * 100)
    rows = _simple_card_rows(y, y, np.array(["a"] * 200))
    assert rows
    for metric, result in rows.items():
        assert result == "**COULD NOT CHECK**", (metric, result)


def test_a_nan_threshold_row_reads_could_not_check_not_fail_or_pass():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    groups = np.array(["a", "b"] * 200)
    rows = _simple_card_rows(
        y, y, groups, thresholds={"demographic_parity_difference": float("nan")}
    )
    assert rows["demographic_parity_difference"] == "**COULD NOT CHECK**"


def test_control_the_card_still_says_pass_and_fail_for_measured_rows():
    # Equal positive rates in two groups of 1000, so the parity gap is exactly 0
    # and its interval sits well inside the 0.1 bound.
    groups = np.repeat(["a", "b"], 1000)
    y = np.tile([0, 1], 1000)
    fair = _simple_card_rows(y, y, groups)
    assert fair["demographic_parity_difference"] == "Pass"
    biased = np.where(groups == "a", 1, 0)
    unfair = _simple_card_rows(y, biased, groups)
    assert unfair["demographic_parity_difference"] == "**FAIL**"


# ---------------------------------------------------------------------------
# 3. FairnessDashboard: a bound no gap can exceed grades nothing
# ---------------------------------------------------------------------------

PASS_GREEN, WARN_AMBER, FAIL_RED, SLATE = "#059669", "#f59e0b", "#dc2626", "#94a3b8"


def _gap_store(metric="demographic_parity_difference", values=(0.9, 0.9), sizes=(200, 200)):
    from vfairness.operations.reporting.store import MetricsStore, MetricsStoreConfig

    rows = [
        {
            "timestamp": datetime.now() - timedelta(hours=i + 1),
            "metric": metric,
            "value": value,
            "group": group,
            "group_size": size,
            "alert": True,
            "alert_determined": True,
        }
        for i in range(3)
        for group, value, size in zip(("a", "b"), values, sizes)
    ]
    store = MetricsStore(config=MetricsStoreConfig(enable_privacy=False))
    store.ingest_dataframe(
        pd.DataFrame(rows),
        source="monitor",
        group_col="group",
        alert_col="alert",
        group_size_col="group_size",
        alert_determined_col="alert_determined",
    )
    return store


def _bar_colors(store, metric="demographic_parity_difference", **config):
    pytest.importorskip("plotly")
    from vfairness.operations.reporting.dashboard import DashboardConfig, FairnessDashboard

    fig = FairnessDashboard(store, config=DashboardConfig(**config)).create_disparity_comparison(
        metric
    )
    return list(fig.data[0].marker.color)


@pytest.mark.parametrize("bound", [1.0, 1.5, 10.0])
def test_a_gap_bound_no_gap_can_exceed_paints_no_verdict(bound):
    colors = _bar_colors(_gap_store(), gap_pass_bound=bound, gap_warn_bound=2 * bound)
    assert colors == [SLATE, SLATE], (bound, colors)


def test_the_page_says_why_the_bars_are_ungraded():
    pytest.importorskip("plotly")
    from vfairness.operations.reporting.dashboard import DashboardConfig, FairnessDashboard

    html = FairnessDashboard(
        _gap_store(), config=DashboardConfig(gap_pass_bound=10.0, gap_warn_bound=20.0)
    ).to_html(tier="operational", include_js=False)
    assert "Max gap 10.00: NOT GRADED, no value of this metric can breach it" in html
    assert PASS_GREEN not in html


def test_an_unusable_warn_bound_removes_the_amber_band_not_the_verdict():
    """pass 0.10 grades; a warn bound of 10 cannot be left, so a breach of the
    pass bound is a breach, never 'amber, within tolerance'."""
    colors = _bar_colors(_gap_store(values=(0.9, 0.15)), gap_pass_bound=0.1, gap_warn_bound=10.0)
    assert colors == [FAIL_RED, FAIL_RED], colors


def test_control_real_bounds_still_grade_gaps_and_ratios():
    assert _bar_colors(_gap_store(), gap_pass_bound=0.1, gap_warn_bound=0.2) == [
        FAIL_RED,
        FAIL_RED,
    ]
    assert _bar_colors(_gap_store(values=(0.05, 0.15)), gap_pass_bound=0.1, gap_warn_bound=0.2) == [
        PASS_GREEN,
        WARN_AMBER,
    ]
    ratio = _gap_store(metric="disparate_impact_ratio", values=(0.95, 0.5))
    assert _bar_colors(ratio, metric="disparate_impact_ratio") == [PASS_GREEN, FAIL_RED]


def test_the_standalone_page_relays_the_same_ungraded_figure():
    pytest.importorskip("plotly")
    from vfairness.operations.reporting.dashboard import DashboardConfig, FairnessDashboard
    from vfairness.operations.reporting.interactive import InteractiveDashboard

    store = _gap_store()
    for bound, expected in ((10.0, [SLATE, SLATE]), (0.1, [FAIL_RED, FAIL_RED])):
        dash = FairnessDashboard(
            store, config=DashboardConfig(gap_pass_bound=bound, gap_warn_bound=2 * bound)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            page = InteractiveDashboard(store, dashboard=dash).to_standalone_html(
                include_whatif=False
            )
        blob = re.search(r"var plotData = (\{.*?\});\n", page, re.S)
        assert blob, "the page no longer embeds plotData"
        fig = json.loads(json.loads(blob.group(1))["demographic_parity_difference"]["disparity"])
        assert list(fig["data"][0]["marker"]["color"]) == expected, bound


# ---------------------------------------------------------------------------
# 4 and 5. Calibration charts refuse what CalibrationAnalyzer refuses
# ---------------------------------------------------------------------------


def _calibration_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.random(n)
    y = (rng.random(n) < p).astype(int)
    return rng, y, p


def _bad_label_sets():
    rng, y, p = _calibration_data()
    return {
        "probabilities as labels": (p, p),
        "swapped arguments": (p, y.astype(float)),
        "labels 0/100": (y * 100, p),
        "three classes": (rng.integers(0, 3, len(y)), p),
        "text labels": (np.array(["yes", "no"] * (len(y) // 2)), p),
    }


@pytest.mark.parametrize("case", list(_bad_label_sets()))
@pytest.mark.parametrize("adapter", ["reliability_diagram_to_svg", "group_calibration_to_svg"])
def test_non_binary_labels_are_refused_as_the_analyzer_refuses_them(case, adapter):
    pytest.importorskip("jinja2")
    from vfairness import rendering
    from vfairness.post_processing.calibration.analyzer import CalibrationAnalyzer

    y_true, y_prob = _bad_label_sets()[case]
    groups = np.array(["A", "B"] * (len(y_true) // 2))
    args = (y_true, y_prob) if adapter == "reliability_diagram_to_svg" else (y_true, y_prob, groups)
    with pytest.raises(InvalidDataError, match="must contain only 0 and 1"):
        getattr(rendering, adapter)(*args)
    # The rule is the analyzer's, not a new one: it refuses the same arrays.
    if case != "swapped arguments" and case != "text labels":
        with pytest.raises((InvalidDataError, ValueError, TypeError)):
            CalibrationAnalyzer(y_true, y_prob, groups).evaluate_ece()


def _ece(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, edges[1:-1])
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            total += mask.sum() * abs(y[mask].mean() - p[mask].mean())
    return total / len(y)


@pytest.mark.parametrize("encoding", ["int", "float", "bool"])
def test_control_binary_labels_in_any_encoding_are_still_graded(encoding):
    pytest.importorskip("jinja2")
    from vfairness import rendering

    _, y, p = _calibration_data(seed=11)
    labels = {"int": y, "float": y.astype(float), "bool": y.astype(bool)}[encoding]
    text = desc(rendering.reliability_diagram_to_svg(labels, p))
    shown = float(re.search(r"ECE (\d+\.\d+)", text).group(1))
    assert shown == pytest.approx(_ece(y, p), abs=6e-4)
    groups = np.array(["A", "B"] * (len(y) // 2))
    group_text = desc(rendering.group_calibration_to_svg(labels, p, groups))
    assert "across 2 groups" in group_text


def test_control_a_missing_label_is_left_to_the_chart_not_refused():
    pytest.importorskip("jinja2")
    from vfairness import rendering

    _, y, p = _calibration_data(seed=12)
    labels = y.astype(float)
    labels[:5] = np.nan
    rendering.reliability_diagram_to_svg(labels, p)
    rendering.group_calibration_to_svg(labels, p, np.array(["A", "B"] * (len(y) // 2)))


# ---------------------------------------------------------------------------
# 6. power_analysis_to_svg: its own bounds, and powers that are probabilities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target", [0.0, 1.0, -0.1, 1.5, float("nan"), float("inf"), True, None, "0.8"]
)
def test_a_power_target_outside_the_open_unit_interval_is_refused(target):
    pytest.importorskip("jinja2")
    from vfairness import rendering

    with pytest.raises(ConfigurationError, match="power_target"):
        rendering.power_analysis_to_svg(
            [{"intersection": ("a",), "power": 0.9}], power_target=target
        )


@pytest.mark.parametrize("alpha", [0.0, 1.0, float("nan")])
def test_an_alpha_outside_the_open_unit_interval_is_refused(alpha):
    pytest.importorskip("jinja2")
    from vfairness import rendering

    with pytest.raises(ConfigurationError, match="alpha"):
        rendering.power_analysis_to_svg([{"intersection": ("a",), "power": 0.9}], alpha=alpha)


@pytest.mark.parametrize("bad_power", [1.7, -0.5])
def test_a_power_outside_zero_one_is_not_a_power(bad_power):
    pytest.importorskip("jinja2")
    from vfairness import rendering

    alone = desc(rendering.power_analysis_to_svg([{"intersection": ("a",), "power": bad_power}]))
    assert "COULD NOT CHECK" in alone, alone
    assert f"{bad_power * 100:.0f}%" not in alone
    mixed = desc(
        rendering.power_analysis_to_svg(
            [{"intersection": ("a",), "power": bad_power}, {"intersection": ("b",), "power": 0.9}]
        )
    )
    assert "0 of 1 intersections are underpowered" in mixed, mixed
    assert "avg power 90%" in mixed, mixed


def test_control_derived_verdicts_and_the_unit_interval_ends_are_measured():
    pytest.importorskip("jinja2")
    from vfairness import rendering

    rows = [{"intersection": ("a",), "power": 0.9}, {"intersection": ("b",), "power": 0.5}]
    text = desc(rendering.power_analysis_to_svg(rows, power_target=0.8))
    assert "1 of 2 intersections are underpowered" in text
    assert f"avg power {(0.9 + 0.5) / 2 * 100:.0f}%" in text
    ends = [{"intersection": ("a",), "power": 1.0}, {"intersection": ("b",), "power": 0.0}]
    text = desc(rendering.power_analysis_to_svg(ends, power_target=0.8))
    assert "1 of 2 intersections are underpowered" in text
    assert "avg power 50%" in text


# ---------------------------------------------------------------------------
# Out of batch: BiasMonitor with nothing to monitor
# ---------------------------------------------------------------------------


def _monitor_batch():
    groups = np.array(["a"] * 200 + ["b"] * 200)
    y_pred = np.array([1] * 150 + [0] * 50 + [1] * 50 + [0] * 150)
    return y_pred, groups


def test_a_monitor_with_nothing_to_monitor_refuses_to_log_a_batch():
    from vfairness.operations.cicd.monitor import BiasMonitor, MonitorConfig

    monitor = BiasMonitor(
        baseline_metrics={"demographic_parity_difference": 0.0},
        config=MonitorConfig(metrics_to_monitor=[]),
    )
    y_pred, groups = _monitor_batch()
    with pytest.raises(ConfigurationError, match="metrics_to_monitor is empty"):
        monitor.log_batch(y_pred, y_pred, groups, batch_id="nothing")
    summary = monitor.get_summary()
    assert summary["batch_count"] == 0 and summary["total_samples"] == 0
    # Building one stays allowed: its metric helpers are used on their own.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        metrics = monitor._compute_default_metrics(y_pred, y_pred, groups)
    assert metrics["demographic_parity_difference"] == pytest.approx(0.75 - 0.25)


def test_control_a_monitored_metric_still_reports_its_drift():
    from vfairness.operations.cicd.monitor import BiasMonitor

    y_pred, groups = _monitor_batch()
    monitor = BiasMonitor(
        baseline_metrics={"demographic_parity_difference": 0.0}, drift_threshold=0.1
    )
    result = monitor.log_batch(y_pred, y_pred, groups, batch_id="b1")
    assert result.drift_detected is True and result.could_not_check == []
    assert result.metrics["demographic_parity_difference"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Out of batch: classification_fairness_report and its renderers
# ---------------------------------------------------------------------------


def _report(threshold):
    from vfairness.evaluation.vfairness_metrics.report import classification_fairness_report

    y_true = np.array([1, 0] * 200)
    y_pred = np.array([1] * 150 + [0] * 50 + [1] * 50 + [0] * 150)
    attr = np.array(["a"] * 200 + ["b"] * 200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return classification_fairness_report(
            y_true, y_pred, attr, thresholds={"demographic_parity_difference": threshold}
        )


def _dp_status(report):
    a = report["assessment"]
    for key, status in (
        ("passed_metrics", "PASS"),
        ("failed_metrics", "FAIL"),
        ("not_assessable_metrics", "NOT_ASSESSABLE"),
    ):
        for entry in a.get(key, []):
            if entry["metric"] == "demographic_parity_difference":
                return status, entry
    raise AssertionError("demographic_parity_difference is in no verdict list")


@pytest.mark.parametrize("bound", [1.0, 1.5, 100.0])
def test_a_maximum_no_gap_can_exceed_is_not_assessable(bound):
    status, entry = _dp_status(_report(bound))
    assert status == "NOT_ASSESSABLE", (bound, entry)
    assert "cannot come out both ways" in entry["reason"]
    assert entry["threshold"] is None


def test_control_real_bounds_grade_the_measured_half_gap():
    # Group a selects 150 of 200, group b 50 of 200: a gap of exactly 0.5.
    status, entry = _dp_status(_report(0.6))
    assert status == "PASS" and entry["value"] == pytest.approx(0.75 - 0.25)
    assert _dp_status(_report(0.4))[0] == "FAIL"


def test_the_renderers_stop_repeating_the_pass():
    pytest.importorskip("jinja2")
    from vfairness import rendering

    def counts(report):
        m = re.search(r"(\d+) of (\d+) checked", desc(rendering.metrics_bar_chart_to_svg(report)))
        return int(m.group(1)), int(m.group(2))

    passed_real, checked_real = counts(_report(0.6))
    passed_vac, checked_vac = counts(_report(1.5))
    assert (passed_vac, checked_vac) == (passed_real - 1, checked_real - 1)

    def fair_unfair(report):
        text = desc(rendering.fairness_report_to_svg(report))
        m = re.search(r"(\d+) metric\(s\) fair, (\d+) unfair", text)
        return int(m.group(1)), int(m.group(2)), text

    fair_real, unfair_real, _ = fair_unfair(_report(0.6))
    fair_vac, unfair_vac, text = fair_unfair(_report(1.5))
    assert (fair_vac, unfair_vac) == (fair_real - 1, unfair_real)
    assert "1 metric(s) were never compared to a threshold" in text
    radar = rendering.radar_chart_to_svg(_report(1.5))
    assert "no value can breach" in visible(radar)
    assert "no value can breach" not in visible(rendering.radar_chart_to_svg(_report(0.6)))


# ---------------------------------------------------------------------------
# Out of batch: DataBiasValidator and an outcome ratio bound the data cannot reach
# ---------------------------------------------------------------------------


def _outcome_frame(per_group=300, rates=(0.6, 0.15)):
    rows = []
    for group, rate in zip(("f", "m"), rates):
        k = int(round(rate * per_group))
        rows += [(group, 1)] * k + [(group, 0)] * (per_group - k)
    df = pd.DataFrame(rows, columns=["sex", "y"])
    df["row_id"] = np.arange(len(df))  # no duplicate rows to muddy the issue list
    return df


def _validate(df, bound):
    from vfairness.operations.cicd.validator import DataBiasValidator

    validator = DataBiasValidator(
        protected_attributes=["sex"], disparity_thresholds={"max_outcome_ratio": bound}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return validator.validate(df, outcome_column="y")


@pytest.mark.parametrize("bound", [1e9, 300.0])
def test_a_ratio_bound_the_data_cannot_reach_is_reported_not_graded(bound):
    result = _validate(_outcome_frame(), bound)
    kinds = [i.issue_type for i in result.issues]
    assert "disparity_not_graded" in kinds and "outcome_disparity" not in kinds, kinds
    sex = result.metrics["outcome_disparity"]["sex"]
    assert sex["disparity_graded"] is False
    assert sex["outcome_ratio"] == pytest.approx(0.6 / 0.15)
    assert result.passed is False


def test_the_reachable_ratio_follows_the_group_sizes():
    """Three readable outcomes per group: no nonzero rate is below 1/3, so no
    ratio exceeds 3.0. A bound of 3.0 grades nothing; 2.0 still can."""
    df = _outcome_frame(per_group=3, rates=(1.0, 1 / 3))
    unreachable = _validate(df, 3.0)
    assert "disparity_not_graded" in [i.issue_type for i in unreachable.issues]
    graded = _validate(df, 2.0)
    kinds = [i.issue_type for i in graded.issues]
    assert "outcome_disparity" in kinds and "disparity_not_graded" not in kinds


@pytest.mark.parametrize("bound", [0.5, 0.0, -1.0])
def test_a_ratio_bound_below_one_is_refused(bound):
    with pytest.raises(ValueError, match="max_outcome_ratio"):
        _validate(_outcome_frame(), bound)


def test_control_real_ratio_bounds_still_grade():
    flagged = _validate(_outcome_frame(), 2.0)
    assert "outcome_disparity" in [i.issue_type for i in flagged.issues]
    equal = _validate(_outcome_frame(rates=(0.4, 0.4)), 1.0)
    kinds = [i.issue_type for i in equal.issues]
    assert "outcome_disparity" not in kinds and "disparity_not_graded" not in kinds
    assert equal.metrics["outcome_disparity"]["sex"]["outcome_ratio"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Out of batch: FairnessTestSuite and the gate's group-size floor
# ---------------------------------------------------------------------------


def _suite(**kw):
    from vfairness.operations.cicd.testing import FairnessTestSuite

    return FairnessTestSuite(
        ["g"],
        metrics=["demographic_parity_difference", "equalized_odds_difference"],
        thresholds={"demographic_parity_difference": 0.6, "equalized_odds_difference": 0.1},
        **kw,
    )


def _statuses(suite, y_true, y_pred, groups):
    results = suite.test_predictions(y_true, y_pred, groups, attr_name="g", raise_on_failure=False)
    return {r.metric_name: r for r in results}


def _one_row_group():
    y_true = np.array([1] * 200 + [0] * 199 + [1])
    return y_true, y_true.copy(), np.array(["a"] * 399 + ["b"])


def test_no_pass_from_a_group_of_one_row():
    y_true, y_pred, groups = _one_row_group()
    out = _statuses(_suite(), y_true, y_pred, groups)
    for metric in ("demographic_parity_difference", "equalized_odds_difference"):
        assert out[metric].status.value == "skipped", (metric, out[metric])
        assert "'b' n=1" in out[metric].message
    # The measured number is still reported, recomputed here.
    assert out["demographic_parity_difference"].actual_value == pytest.approx(1.0 - 200 / 399)


def test_no_pass_from_a_rate_resting_on_one_positive_label():
    """Both groups have 200 rows; b has ONE positive label. The true-positive
    leg of equalized odds rests on that one row and is refused; demographic
    parity is computed over the whole group and keeps its verdict."""
    groups = np.array(["a"] * 200 + ["b"] * 200)
    y_true = np.array([1] * 100 + [0] * 100 + [1] + [0] * 199)
    out = _statuses(_suite(), y_true, y_true.copy(), groups)
    assert out["equalized_odds_difference"].status.value == "skipped"
    assert "true-positive rate leg" in out["equalized_odds_difference"].message
    assert out["demographic_parity_difference"].status.value == "passed"
    assert out["demographic_parity_difference"].actual_value == pytest.approx(0.5 - 1 / 200)


def test_a_measured_breach_on_a_small_group_still_fails():
    groups = np.array(["a"] * 399 + ["b"])
    y_pred = np.array([0] * 399 + [1])
    out = _statuses(_suite(), y_pred, y_pred, groups)
    assert out["demographic_parity_difference"].status.value == "failed"


def test_control_large_groups_pass_and_the_floor_can_be_switched_off():
    groups = np.array(["a"] * 200 + ["b"] * 200)
    y_true = np.array(([1] * 100 + [0] * 100) * 2)
    out = _statuses(_suite(), y_true, y_true.copy(), groups)
    assert {m: r.status.value for m, r in out.items()} == {
        "demographic_parity_difference": "passed",
        "equalized_odds_difference": "passed",
    }
    y_true, y_pred, groups = _one_row_group()
    off = _statuses(_suite(min_group_size=1), y_true, y_pred, groups)
    assert off["equalized_odds_difference"].status.value == "passed"


def test_the_floor_also_holds_a_custom_metric_function():
    y_true, y_pred, groups = _one_row_group()
    suite = _suite(compute_metrics_fn=lambda yt, yp, g: {"demographic_parity_difference": 0.01})
    out = _statuses(suite, y_true, y_pred, groups)
    assert out["demographic_parity_difference"].status.value == "skipped"


def test_assert_fairness_refuses_the_one_row_group():
    from vfairness.operations.cicd.testing import FairnessAssertionError, assert_fairness

    y_true, y_pred, groups = _one_row_group()
    with pytest.raises(FairnessAssertionError):
        assert_fairness(y_true, y_pred, groups, threshold=0.6)
    assert_fairness(y_true, y_pred, groups, threshold=0.6, min_group_size=1)


@pytest.mark.parametrize("floor", [0, -1, 2.5, float("nan"), True, "30"])
def test_a_floor_that_is_no_floor_is_refused(floor):
    with pytest.raises(ConfigurationError, match="min_group_size"):
        _suite(min_group_size=floor)


# ---------------------------------------------------------------------------
# Out of batch: InteractiveConfig.min_group_display_size is applied
# ---------------------------------------------------------------------------

SMALL = "smallgroupzq"


def _display_store(sizes):
    from vfairness.operations.reporting.store import MetricsStore, MetricsStoreConfig

    rows = [
        {
            "timestamp": datetime.now() - timedelta(hours=1),
            "metric": "demographic_parity_difference",
            "value": value,
            "group": group,
            "group_size": size,
            "alert": False,
            "alert_determined": True,
        }
        for group, size, value in sizes
    ]
    store = MetricsStore(config=MetricsStoreConfig(enable_privacy=False))
    store.ingest_dataframe(
        pd.DataFrame(rows),
        source="monitor",
        group_col="group",
        alert_col="alert",
        group_size_col="group_size",
        alert_determined_col="alert_determined",
    )
    return store


def _page(store, floor):
    pytest.importorskip("plotly")
    from vfairness.operations.reporting.interactive import InteractiveConfig, InteractiveDashboard

    idash = InteractiveDashboard(store, config=InteractiveConfig(min_group_display_size=floor))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return idash, idash.to_standalone_html(include_whatif=True)


def test_a_group_below_the_display_floor_is_on_no_view():
    store = _display_store([("biggroup", 500, 0.05), (SMALL, 3, 0.4)])
    idash, page = _page(store, 10)
    assert SMALL not in page
    assert "1 group(s) with fewer than 10 members are not shown" in page
    assert idash._view_store.get_groups() == ["biggroup"]
    # The caller's store and dashboard are untouched.
    assert SMALL in store.get_groups()
    assert SMALL in set(idash.dashboard.store.get_metrics(apply_privacy=False)["group"])


def test_a_group_with_no_recorded_size_is_shown_and_disclosed():
    store = _display_store([("biggroup", 500, 0.05), (SMALL, 0, 0.4)])
    _, page = _page(store, 10)
    assert SMALL in page
    assert "1 group(s) have no recorded group size" in page


def test_control_a_floor_of_one_shows_every_group():
    store = _display_store([("biggroup", 500, 0.05), (SMALL, 3, 0.4)])
    idash, page = _page(store, 1)
    assert SMALL in page
    assert sorted(idash._view_store.get_groups()) == sorted(["biggroup", SMALL])
    assert "members are not shown" not in page


# ---------------------------------------------------------------------------
# Out of batch: compute_adverse_action_reasons, and AdverseActionReasons.complete
# ---------------------------------------------------------------------------


def _aar(shap, names=None, proxies=()):
    from vfairness.operations.reporting.compliance import compute_adverse_action_reasons

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compute_adverse_action_reasons(
            shap, list(shap) if names is None else names, list(proxies)
        )


def test_a_proxy_never_occupies_a_reason_code_slot():
    notice = _aar({"income": -0.3, "p1": -0.25, "p2": -0.2}, proxies=["p1", "p2"])
    assert [(e["code"], e["feature"]) for e in notice] == [("RC01", "income")]
    assert all(e["is_proxy_excluded"] is False for e in notice)
    assert [e["feature"] for e in notice.proxy_excluded] == ["p1", "p2"]
    assert notice.proxy_excluded[0]["contribution_score"] == pytest.approx(0.25)
    assert notice.complete is True
    out = json.loads(json.dumps(notice.to_dict(), allow_nan=False))
    assert [e["feature"] for e in out["proxy_excluded"]] == ["p1", "p2"]


def test_an_all_proxy_notice_is_incomplete():
    notice = _aar({"zip": -0.5, "name": -0.4}, proxies=["zip", "name"])
    assert list(notice) == []
    assert notice.complete is False
    assert "every adverse feature is an excluded proxy" in repr(notice)
    assert notice.to_dict()["complete"] is False


@pytest.mark.parametrize(
    "label, shap, names, reason",
    [
        ("nothing examined", {}, [], "no feature was examined"),
        ("unattributed", {"a": float("nan"), "b": -0.1}, ["a", "b"], "unattributed"),
        ("never ranked", {"a": -0.4, "b": -0.1}, ["b"], "never ranked"),
    ],
)
def test_every_clause_of_complete_reads_incomplete_with_its_reason(label, shap, names, reason):
    notice = _aar(shap, names=names)
    assert notice.complete is False, label
    assert reason in repr(notice), (label, repr(notice))


def test_control_nothing_adverse_is_a_complete_measurement():
    notice = _aar({"a": 0.2, "b": 0.1})
    assert list(notice) == [] and notice.proxy_excluded == []
    assert notice.complete is True
    full = _aar({"income": -0.3, "debt": -0.2, "x": 0.1})
    assert [e["feature"] for e in full] == ["income", "debt"]
    assert [e["contribution_score"] for e in full] == pytest.approx([0.3, 0.2])
