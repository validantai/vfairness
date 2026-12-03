"""Fix wave P2-03: renderers read what the library's producers actually write.

The second examiner of batch P2-03 overturned fifteen rendering grades with one
common cause: an adapter read field names no producer in the library writes, or
dropped the producer's own record of a group the size floor withheld, so a real
run rendered as could-not-check with a false reason, or as an all-clear over a
group nobody graded. Every fixture below is built by the library's own producer,
and where the producer has a JSON boundary the same result is rendered after a
json round trip too. Each section has a healthy control proving that real data
is still measured, and the expected numbers are recomputed here rather than
copied from the output.
"""

from __future__ import annotations

import json
import re
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("jinja2", reason="SVG rendering needs the [rendering] extra")

TEXT_NODE = re.compile(r"<text\b[^>]*>(.*?)</text>", re.S | re.I)
TAG = re.compile(r"<[^>]+>")


def visible(svg: str) -> str:
    """What a sighted reader reads: the <text> nodes, joined."""
    out = []
    for raw in TEXT_NODE.findall(svg):
        stripped = TAG.sub("", raw).strip()
        if stripped:
            out.append(stripped)
    return " | ".join(out)


def desc(svg: str) -> str:
    match = re.search(r"<desc>(.*?)</desc>", svg, re.S)
    assert match, "the rendered SVG carries no <desc>"
    return match.group(1)


def meta_severity(svg: str) -> str:
    match = re.search(r"<metadata[^>]*><!\[CDATA\[(.*?)\]\]></metadata>", svg, re.S)
    assert match, "the rendered SVG carries no <metadata> block"
    return json.loads(match.group(1))["severity"]


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ── bias_audit_to_svg, and the statistical module's record of a dropped group ──

from vfairness.preprocessing.bias_detection.detector import BiasDetector  # noqa: E402
from vfairness.preprocessing.bias_detection.statistical import (  # noqa: E402
    analyze_statistical_disparities,
)
from vfairness.rendering.adapters import bias_audit_to_svg  # noqa: E402


def _audit_frame(n_small: int, seed: int, rate_a: float = 0.5, rate_b: float = 0.5):
    """a and b of 200 rows at the given rates; c of n_small rows never favourable."""
    rng = np.random.default_rng(seed)
    y = np.concatenate(
        [
            (rng.uniform(size=200) < rate_a).astype(int),
            (rng.uniform(size=200) < rate_b).astype(int),
            np.zeros(n_small, dtype=int),
        ]
    )
    n = 400 + n_small
    return pd.DataFrame(
        {
            "g": ["a"] * 200 + ["b"] * 200 + ["c"] * n_small,
            "y": y,
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )


def _ledger_row(rows, subject, outcome):
    found = [r for r in rows if r["subject"] == subject and r["outcome"] == outcome]
    assert len(found) == 1, rows
    return found[0]


@pytest.mark.parametrize("n_small", [3, 8, 29])
@pytest.mark.parametrize("seed", [0, 7])
def test_the_statistical_ledger_records_the_group_the_floor_dropped(n_small, seed):
    rows: list = []
    quiet(
        analyze_statistical_disparities,
        _audit_frame(n_small, seed),
        ["g"],
        outcome_columns=["y"],
        feature_columns=[],
        include_quality_analysis=False,
        test_ledger=rows,
    )
    row = _ledger_row(rows, "g", "y")
    assert row["status"] == "clean"
    below = row["groups_below_minimum"]
    assert [b["group"] for b in below] == ["c"]
    assert below[0]["n"] == n_small
    assert "min_group_size=30" in below[0]["reason"]


def test_a_finding_over_the_remaining_groups_names_the_dropped_group_too():
    """A real gap between a and b is a finding; the dropped c travels with it,
    on the object and across its JSON boundary."""
    found = quiet(
        analyze_statistical_disparities,
        _audit_frame(8, 3, rate_a=0.8, rate_b=0.2),
        ["g"],
        outcome_columns=["y"],
        feature_columns=[],
        include_quality_analysis=False,
    )
    outcome = [r for r in found if r.feature == "y"]
    assert len(outcome) == 1
    assert [b["group"] for b in outcome[0].groups_below_minimum] == ["c"]
    doc = json.loads(json.dumps(outcome[0].to_dict(), default=str))
    assert doc["groups_below_minimum"][0]["n"] == 8


def test_control_a_fully_sized_comparison_records_an_empty_list():
    rows: list = []
    quiet(
        analyze_statistical_disparities,
        _audit_frame(0, 1),
        ["g"],
        outcome_columns=["y"],
        feature_columns=[],
        include_quality_analysis=False,
        test_ledger=rows,
    )
    assert _ledger_row(rows, "g", "y")["groups_below_minimum"] == []


@pytest.mark.parametrize("n_small", [8, 12])
@pytest.mark.parametrize("seed", [0, 5])
def test_the_audit_canvas_names_the_withheld_group_and_its_desc_does_too(n_small, seed):
    rep = quiet(BiasDetector(_audit_frame(n_small, seed), ["g"], outcome_column="y").full_audit)
    label = f"c (g, n={n_small})"
    svg = quiet(bias_audit_to_svg, rep)
    seen = visible(svg)

    # The detector's own all-clear is scoped and names the group.
    assert not any(
        r.startswith("No critical bias issues detected. Continue") for r in rep.recommendations
    )
    assert any(f"'c' of 'g' (n={n_small})" in r for r in rep.recommendations), rep.recommendations
    # The canvas: headline band and the representation row.
    assert f"not graded, below the group-size floor: {label}" in seen
    assert "below the group-size floor: not graded by any module" in seen
    # The accessible layer names it and is not the all-clear severity.
    assert f"Excluded: {label}." in desc(svg)
    assert meta_severity(svg) != "info"
    # The record also crosses the report's JSON boundary.
    doc = json.loads(rep.to_json())
    row = _ledger_row(doc["test_ledger"], "g", "y")
    assert row["groups_below_minimum"][0]["group"] == "c"


@pytest.mark.parametrize("seed", [0, 5])
def test_control_a_fully_sized_audit_renders_with_no_exclusion(seed):
    rep = quiet(BiasDetector(_audit_frame(0, seed), ["g"], outcome_column="y").full_audit)
    svg = quiet(bias_audit_to_svg, rep)
    assert "Excluded:" not in desc(svg)
    assert "group-size floor" not in visible(svg)
    assert "OVERALL RISK" in visible(svg)
    assert (
        "No critical bias issues detected. Continue monitoring and perform periodic audits."
        in (rep.recommendations)
        or rep.critical_issues
    )


def test_the_dict_form_of_an_audit_is_refused_by_name():
    """The canvas reads a report object; its dict is refused, not read as empty."""
    rep = quiet(BiasDetector(_audit_frame(8, 0), ["g"], outcome_column="y").full_audit)
    with pytest.raises(TypeError, match="needs a BiasAuditReport"):
        bias_audit_to_svg(json.loads(rep.to_json()))


# ── calibration_report_to_svg and calibration_disparity_to_svg ─────────────────

from vfairness.post_processing.calibration.analyzer import CalibrationAnalyzer  # noqa: E402
from vfairness.rendering.adapters import calibration_report_to_svg  # noqa: E402
from vfairness.rendering.adapters_calibration import (  # noqa: E402
    calibration_disparity_to_svg,
)


def _cal_group(rng, n, shift):
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < np.clip(p - shift, 0, 1)).astype(int)
    return y, p


def _cal_report(sizes_shifts, seed):
    rng = np.random.default_rng(seed)
    ys, ps, gs = [], [], []
    for name, n, shift in sizes_shifts:
        y, p = _cal_group(rng, n, shift)
        ys.append(y)
        ps.append(p)
        gs += [name] * n
    return quiet(
        CalibrationAnalyzer(np.concatenate(ys), np.concatenate(ps), np.array(gs)).full_analysis
    )


@pytest.mark.parametrize("seed", [0, 3, 11])
def test_a_withheld_group_leaves_the_disparity_verdict_ungraded_on_the_report_canvas(seed):
    rep = _cal_report([("a", 300, 0.0), ("b", 300, 0.0), ("c", 12, 0.5)], seed)
    assert rep.has_significant_disparity is None
    assert rep.disparity_analysis.excluded_groups == ["c"]
    svg = quiet(calibration_report_to_svg, rep)
    seen = visible(svg)
    assert "VERDICT NOT SUPPLIED" in seen
    assert "NO DISPARITY" not in seen
    assert "similarly well-calibrated" not in seen
    assert "not compared: c" in seen
    text = desc(svg)
    assert "no significance verdict was supplied" in text
    assert "Excluded: c." in text
    assert meta_severity(svg) != "info"


def test_control_a_measured_disparity_verdict_still_renders_both_ways():
    """True renders DISPARITY DETECTED, a measured False renders NO DISPARITY."""
    breach = _cal_report([("a", 300, 0.0), ("b", 300, 0.4)], 2)
    assert breach.has_significant_disparity is True
    seen = visible(quiet(calibration_report_to_svg, breach))
    assert "DISPARITY DETECTED" in seen and "VERDICT NOT SUPPLIED" not in seen

    clean = None
    for seed in range(20):
        candidate = _cal_report([("a", 2000, 0.0), ("b", 2000, 0.0)], seed)
        if candidate.has_significant_disparity is False:
            clean = candidate
            break
    assert clean is not None, "no seed gave a measured clean verdict"
    seen = visible(quiet(calibration_report_to_svg, clean))
    assert "NO DISPARITY" in seen and "VERDICT NOT SUPPLIED" not in seen


@pytest.mark.parametrize("seed", [0, 3])
def test_the_disparity_canvas_reads_the_producers_result_class(seed):
    """CalibrationDisparityResult carries group_ece. It used to be refused with
    "no group was supplied" while a SIGNIFICANT badge was drawn beside that."""
    rep = _cal_report([("a", 300, 0.0), ("b", 300, 0.4)], seed)
    result = rep.disparity_analysis
    assert result.has_significant_disparity is True
    svg = quiet(calibration_disparity_to_svg, result)
    seen = visible(svg)
    assert "no group was supplied" not in seen and "NOT ASSESSABLE" not in seen
    # The spread recomputed from the producer's per-group errors.
    eces = {str(k): float(v) for k, v in result.group_ece.items()}
    worst, best = max(eces, key=eces.get), min(eces, key=eces.get)
    assert f"{eces[worst] - eces[best]:.3f}" in seen
    assert f"worst {worst} vs best {best}" in desc(svg)
    assert "SIGNIFICANT DISPARITY" in seen


@pytest.mark.parametrize("seed", [0, 3])
def test_the_disparity_canvas_names_the_withheld_group_in_every_form(seed):
    rep = _cal_report([("a", 300, 0.0), ("b", 300, 0.0), ("c", 12, 0.5)], seed)
    forms = [rep, rep.to_dict(), json.loads(rep.to_json())]
    descs = set()
    for form in forms:
        svg = quiet(calibration_disparity_to_svg, form)
        seen = visible(svg)
        assert "Not compared, below the size floor: c." in seen
        assert f"{rep.overall_metrics['ece']:.3f}" in seen, "the overall ECE was measured"
        assert "Excluded: c." in desc(svg)
        descs.add(desc(svg))
    assert len(descs) == 1, descs


# ── cicd_pipeline_to_svg ───────────────────────────────────────────────────────

from vfairness.operations.cicd import (  # noqa: E402
    DataBiasValidator,
    FairnessTestSuite,
    ModelFairnessGate,
)
from vfairness.rendering.adapters import cicd_pipeline_to_svg  # noqa: E402


def _decisions(rate_m, rate_f, seed):
    rng = np.random.default_rng(seed)
    attr = np.array(["m"] * 300 + ["f"] * 300)
    pred = np.concatenate([rng.uniform(size=300) < rate_m, rng.uniform(size=300) < rate_f]).astype(
        int
    )
    return attr, pred


@pytest.mark.parametrize("seed", [0, 4])
def test_a_measured_blocked_gate_is_not_published_as_could_not_check(seed):
    attr, pred = _decisions(0.7, 0.3, seed)
    gate = quiet(
        ModelFairnessGate(thresholds={"demographic_parity_difference": 0.1}).evaluate,
        pred,
        pred,
        attr,
    )
    frame = pd.DataFrame({"g": attr, "y": pred, "x": np.arange(600) % 7})
    validation = quiet(DataBiasValidator(["g"]).validate, frame)
    svg = quiet(cicd_pipeline_to_svg, gate_decision=gate, validation_result=validation)
    text = desc(svg)
    assert "nothing on this chart was assessed" not in text
    assert text.startswith("CI/CD Fairness Gate: Pipeline failed")
    assert "1 stage(s) did not run (the fairness tests)" in text
    assert meta_severity(svg) == "critical"
    assert "BLOCKED" in visible(svg)


@pytest.mark.parametrize("seed", [0, 4])
def test_a_measured_test_value_is_printed_from_actual_value(seed):
    attr, pred = _decisions(0.55, 0.5, seed)
    suite = FairnessTestSuite(["g"], thresholds={"demographic_parity_difference": 0.2})
    results = quiet(suite.test_predictions, pred, pred, attr, "g", raise_on_failure=False)
    assert results and results[0].actual_value is not None
    expected = abs(pred[attr == "m"].mean() - pred[attr == "f"].mean())
    svg = quiet(cicd_pipeline_to_svg, test_results=results)
    seen = visible(svg)
    assert f"{expected:.3f}" in seen
    assert "| n/a |" not in seen


def test_control_an_approved_gate_alone_is_not_a_failed_pipeline():
    attr, pred = _decisions(0.5, 0.5, 1)
    gate = quiet(
        ModelFairnessGate(thresholds={"demographic_parity_difference": 0.2}).evaluate,
        pred,
        pred,
        attr,
    )
    svg = quiet(cicd_pipeline_to_svg, gate_decision=gate)
    text = desc(svg)
    assert "Pipeline passed every stage that ran" in text
    assert "validation not run" in text
    assert "2 stage(s) did not run" in text
    assert meta_severity(svg) == "medium"


def test_control_nothing_supplied_is_still_could_not_check():
    svg = cicd_pipeline_to_svg()
    assert "COULD NOT CHECK" in desc(svg)


# ── auto_discovery_to_svg ──────────────────────────────────────────────────────

from vfairness.evaluation.vfairness_metrics.discovery import (  # noqa: E402
    detect_protected_attributes,
    scan_fairness_violations,
)
from vfairness.rendering.adapters_discovery import auto_discovery_to_svg  # noqa: E402


def _scan(gender, pred, seed):
    rng = np.random.default_rng(seed)
    n = len(gender)
    frame = pd.DataFrame(
        {"gender": gender, "age": rng.integers(18, 80, n), "x": rng.normal(size=n)}
    )
    cands = quiet(detect_protected_attributes, frame)
    viol = quiet(scan_fairness_violations, frame, np.asarray(pred), protected_columns=["gender"])
    return cands, viol


@pytest.mark.parametrize("seed", [0, 9])
def test_the_producers_candidate_names_and_critical_grade_are_read(seed):
    rng = np.random.default_rng(seed)
    gender = np.array(["male"] * 300 + ["female"] * 300)
    pred = np.concatenate([rng.uniform(size=300) < 0.75, rng.uniform(size=300) < 0.2]).astype(int)
    cands, viol = _scan(gender, pred, seed)
    assert any(v.severity == "critical" for v in viol)
    names = {c.column for c in cands}
    for form in ((cands, viol), ([c.to_dict() for c in cands], [v.to_dict() for v in viol])):
        svg = quiet(auto_discovery_to_svg, *form)
        seen = visible(svg)
        for name in names:
            assert name in seen
        assert "attr_0" not in seen
        assert "CRITICAL" in seen and "NOT GRADED" not in seen
        assert "reported no severity" not in desc(svg)
        assert meta_severity(svg) == "high"


@pytest.mark.parametrize("n_small", [5, 8, 20])
def test_a_scan_that_dropped_a_never_selected_group_is_not_an_all_clear(n_small):
    rng = np.random.default_rng(n_small)
    gender = np.array(["male"] * 300 + ["female"] * 300 + ["nonbinary"] * n_small)
    pred = np.concatenate(
        [rng.uniform(size=300) < 0.5, rng.uniform(size=300) < 0.5, np.zeros(n_small)]
    ).astype(int)
    cands, viol = _scan(gender, pred, n_small)
    assert list(viol) == [] and viol.not_assessable and viol.zero_selection_alerts
    svg = quiet(auto_discovery_to_svg, cands, viol)
    text = desc(svg)
    assert "check(s) could not be assessed" in text
    assert f"nonbinary (n={n_small})" in text
    assert meta_severity(svg) != "info"
    seen = visible(svg)
    assert "not assessed" in seen and "NEVER SELECTED" in seen


def test_a_scan_that_could_not_compare_one_group_is_not_an_all_clear():
    rng = np.random.default_rng(2)
    cands, viol = _scan(np.array(["male"] * 400), (rng.uniform(size=400) < 0.5).astype(int), 2)
    assert list(viol) == [] and viol.not_assessable
    svg = quiet(auto_discovery_to_svg, cands, viol)
    assert "1 check(s) could not be assessed" in desc(svg)
    assert meta_severity(svg) == "medium"


def test_control_a_clean_scan_of_two_full_groups_is_still_clean():
    rng = np.random.default_rng(6)
    gender = np.array(["male"] * 1000 + ["female"] * 1000)
    pred = (rng.uniform(size=2000) < 0.5).astype(int)
    cands, viol = _scan(gender, pred, 6)
    assert list(viol) == [] and not viol.not_assessable and not viol.zero_selection_alerts
    svg = quiet(auto_discovery_to_svg, cands, viol)
    assert meta_severity(svg) == "info"
    assert "could not be assessed" not in desc(svg)


# ── alert_timeline_to_svg and monitoring_dashboard_to_svg ──────────────────────

from vfairness.operations.monitoring import (  # noqa: E402
    FairnessMonitor,
    FairnessMonitorConfig,
)
from vfairness.rendering.adapters_monitoring import (  # noqa: E402
    alert_timeline_to_svg,
    monitoring_dashboard_to_svg,
)


def _window(rate_male, rate_female, seed, extra=0):
    rng = np.random.default_rng(seed)
    gender = ["Male"] * 300 + ["Female"] * 300 + ["Other"] * extra
    pred = np.concatenate(
        [
            rng.uniform(size=300) < rate_male,
            rng.uniform(size=300) < rate_female,
            rng.uniform(size=extra) < 0.5,
        ]
    ).astype(int)
    frame = pd.DataFrame({"gender": gender, "prediction": pred})
    return quiet(FairnessMonitor(config=FairnessMonitorConfig()).update_and_check, frame)


def _forms(window):
    return [window, window.to_dict(), json.loads(json.dumps(window.to_dict(), default=str))]


@pytest.mark.parametrize("seed", [0, 8])
def test_the_serialised_alerting_window_renders_its_alerts(seed):
    window = _window(0.7, 0.3, seed)
    assert window.any_alert is True
    n_alerting = sum(1 for v in window.alerts.values() if v)
    dashboards, timelines = set(), set()
    for form in _forms(window):
        dash = quiet(monitoring_dashboard_to_svg, form)
        line = quiet(alert_timeline_to_svg, [form])
        assert "Nothing was monitored" not in visible(dash)
        assert f"{n_alerting} of {len(window.alerts)} fairness metrics alerting" in desc(dash)
        assert "1 of 1 recent monitoring windows raised alerts" in desc(line)
        assert meta_severity(dash) == "high" and meta_severity(line) == "high"
        dashboards.add(desc(dash))
        timelines.add(desc(line))
    assert len(dashboards) == 1 and len(timelines) == 1


def test_the_serialised_window_keeps_its_excluded_group():
    window = _window(0.5, 0.5, 3, extra=8)
    assert window.excluded_groups
    for form in _forms(window):
        assert "Other (n=8" in desc(quiet(monitoring_dashboard_to_svg, form))


@pytest.mark.parametrize("blank", [float("nan"), None])
def test_a_dashboard_whose_alerts_are_nan_compares_nothing(blank):
    """REFUSAL, held here on its own (G2-15 audit, 2026-12-01: reading a NaN
    alert as a comparison left this file green). The alerting window's alerts
    come back as NaN after a DataFrame or CSV round trip: no metric was
    compared, so the dashboard says COULD NOT CHECK, never "N of N alerting"."""
    window = _window(0.7, 0.3, 0)
    d = window.to_dict()
    d["alerts"] = {k: blank for k in d["alerts"]}
    d["any_alert"] = None
    svg = quiet(monitoring_dashboard_to_svg, d)
    text = desc(svg)
    assert "COULD NOT CHECK" in text
    assert "alerting" not in text.split("COULD NOT CHECK")[0]
    # Each metric row says NOT CHECKED, never the OK pill of a clean comparison.
    pills = [p for p in visible(svg).split(" | ") if p in ("OK", "ALERT", "NOT CHECKED")]
    assert pills == ["NOT CHECKED"] * len(d["alerts"]), pills
    # The control half: the same window with its real alerts still alerts.
    assert "fairness metrics alerting" in desc(quiet(monitoring_dashboard_to_svg, window.to_dict()))


def test_control_a_clean_serialised_window_stays_clean():
    window = _window(0.5, 0.5, 1)
    assert window.any_alert is False
    for form in _forms(window):
        text = desc(quiet(alert_timeline_to_svg, [form]))
        assert "0 of 1 recent monitoring windows raised alerts" in text


# ── threshold_optimization_to_svg ──────────────────────────────────────────────

from vfairness.post_processing.threshold_optimization import (  # noqa: E402
    GroupThresholdOptimizer,
)
from vfairness.rendering.adapters_post_processing import (  # noqa: E402
    threshold_optimization_to_svg,
)


def _optimised(constraint, seed):
    rng = np.random.default_rng(seed)
    n = 300
    groups = np.array(["m"] * n + ["f"] * n)
    y = rng.integers(0, 2, 2 * n)
    prob = np.clip(
        rng.uniform(size=2 * n) * 0.6 + 0.2 * y + np.r_[np.full(n, 0.1), np.full(n, -0.1)], 0, 1
    )
    opt = quiet(
        GroupThresholdOptimizer(constraint=constraint).fit,
        y_true=y,
        y_prob=prob,
        sensitive_attr=groups,
    )
    return opt.result_, y, prob, groups


@pytest.mark.parametrize("seed", [0, 6])
def test_the_optimisers_own_result_is_read(seed):
    result, _y, prob, groups = _optimised("demographic_parity", seed)
    # Recomputed from the thresholds the optimiser chose.
    rates = {g: float(np.mean(prob[groups == g] >= result.group_thresholds[g])) for g in ("m", "f")}
    remaining = abs(rates["m"] - rates["f"])
    for form in (result, result.to_dict(), json.loads(json.dumps(result.to_dict(), default=float))):
        svg = quiet(threshold_optimization_to_svg, form)
        seen = visible(svg)
        assert "2 groups evaluated" in seen
        assert "no constraint, tolerance or objective was supplied" not in seen
        assert "demographic_parity" in seen and "0.05" in seen and "balanced_accuracy" in seen
        for g in ("m", "f"):
            assert f"{100 * rates[g]:.1f}%" in seen
        assert f"remaining disparity {remaining:.3f}" in seen
        text = desc(svg)
        assert "could not be computed" not in text
        assert f"remaining disparity {remaining:.3f}, reduction not measured" in text
        assert meta_severity(svg) == "medium"


def test_a_non_parity_constraint_counts_its_groups_without_inventing_rates():
    result, *_ = _optimised("equalized_odds", 2)
    seen = visible(quiet(threshold_optimization_to_svg, result))
    assert "equalized_odds" in seen
    assert "2 groups evaluated" in seen
    assert "reported no rate and no size" not in seen


def test_control_an_empty_result_is_still_could_not_check():
    assert "COULD NOT CHECK" in desc(quiet(threshold_optimization_to_svg, {}))


# ── ranking_fairness_to_svg ────────────────────────────────────────────────────

from vfairness.evaluation.vfairness_metrics.ranking import (  # noqa: E402
    exposure_parity_difference,
    exposure_parity_ratio,
    get_ranking_group_metrics,
)
from vfairness.rendering.adapters_ranking import ranking_fairness_to_svg  # noqa: E402


def _ranking_rows(positions, groups):
    return [
        {
            "metric_name": "exposure_parity_difference",
            "value": quiet(exposure_parity_difference, positions, groups),
            "threshold": 0.1,
        },
        {
            "metric_name": "exposure_parity_ratio",
            "value": quiet(exposure_parity_ratio, positions, groups),
            "threshold": 0.8,
        },
    ]


@pytest.mark.parametrize("seed", [0, 5])
def test_the_producers_group_exposure_is_drawn(seed):
    rng = np.random.default_rng(seed)
    positions = rng.permutation(100)
    groups = np.array(["a"] * 50 + ["b"] * 50)
    metrics = quiet(get_ranking_group_metrics, positions, groups)
    # Log-discounted exposure recomputed per group: 1 / log2(2 + position).
    expected = {g: float(np.mean(1.0 / np.log2(2 + positions[groups == g]))) for g in ("a", "b")}
    for form in (metrics, json.loads(json.dumps(metrics, default=float))):
        svg = quiet(ranking_fairness_to_svg, _ranking_rows(positions, groups), form)
        seen = visible(svg)
        assert "no exposure reported" not in seen
        for g in ("a", "b"):
            assert f"{expected[g]:.3f}" in seen
        assert "across 2 groups" in desc(svg)


def test_one_group_ranking_metrics_are_not_assessed_not_failed():
    rng = np.random.default_rng(1)
    positions = rng.permutation(60)
    groups = np.array(["a"] * 60)
    rows = _ranking_rows(positions, groups)
    assert all(not np.isfinite(r["value"]) for r in rows)
    svg = quiet(ranking_fairness_to_svg, rows, quiet(get_ranking_group_metrics, positions, groups))
    assert ">NOT ASSESSED<" in svg
    assert ">FAIL<" not in svg and ">UNFAIR<" not in svg
    assert "failing:" not in desc(svg)
    assert meta_severity(svg) != "high"


# ── regression_fairness_to_svg ─────────────────────────────────────────────────

from vfairness.evaluation.vfairness_metrics import regression as reg  # noqa: E402
from vfairness.rendering.adapters_regression import regression_fairness_to_svg  # noqa: E402


@pytest.mark.parametrize("bias", [0.5, -0.8])
def test_the_producers_effect_size_dict_is_read(bias):
    rng = np.random.default_rng(int(abs(bias) * 10))
    groups = np.array(["a"] * 200 + ["b"] * 200)
    y = rng.normal(size=400)
    pred = y + rng.normal(0, 0.5, 400) + np.r_[np.zeros(200), np.full(200, bias)]
    effects = quiet(reg.compute_regression_effect_sizes, y, pred, groups)
    metrics = quiet(reg.get_group_metrics, y, pred, groups)
    disparities = {"mae_parity": quiet(reg.mae_parity_difference, y, pred, groups)}
    # Cohen's d of the predictions, a minus b over the pooled sd, recomputed.
    pa, pb = pred[:200], pred[200:]
    pooled = np.sqrt(((199 * pa.var(ddof=1)) + (199 * pb.var(ddof=1))) / 398)
    d_expected = (pa.mean() - pb.mean()) / pooled
    for form in (effects, list(effects.values()), json.loads(json.dumps(effects, default=float))):
        svg = quiet(regression_fairness_to_svg, metrics, disparities, form)
        seen = visible(svg)
        assert "no effect size reported" not in seen
        assert "reported no effect size" not in desc(svg)
        assert f"{d_expected:.2f}" in seen
    assert "a_vs_b" in visible(quiet(regression_fairness_to_svg, metrics, disparities, effects))


# ── reporting_dashboard_to_svg ─────────────────────────────────────────────────

from vfairness.operations.reporting.reports import ReportGenerator  # noqa: E402
from vfairness.operations.reporting.store import MetricsStore  # noqa: E402
from vfairness.rendering.adapters_reporting import reporting_dashboard_to_svg  # noqa: E402


@pytest.mark.parametrize("seed", [0, 2])
def test_an_unfitted_trend_and_an_unrecorded_alert_count_are_not_drawn_as_measured(seed):
    store = MetricsStore()
    store.ingest_window_metrics(_window(0.7, 0.3, seed))
    report = quiet(ReportGenerator(store).generate_operational_report)
    assert report.health_score.trend == "unknown"
    svg = quiet(reporting_dashboard_to_svg, report)
    seen = visible(svg)
    # Wording unified with the P2-02 fix of the same template arm.
    assert "Not measured" in seen
    assert "Stable" not in seen and "slope: +0.0000/day" not in seen
    assert "ACTIVE ALERTS | not reported" in seen
    text = desc(svg)
    assert "active alerts not reported" in text and "no active alert" not in text
    assert "0 breach(es) of 0" not in text


def test_control_a_fitted_trend_and_a_carried_alert_record_still_render():
    """The producer's own report, given the trend and alert record it can carry."""
    store = MetricsStore()
    store.ingest_window_metrics(_window(0.7, 0.3, 4))
    report = quiet(ReportGenerator(store).generate_operational_report)
    doc = report.to_dict()
    doc["health_score"] = {**doc["health_score"], "trend": "stable", "trend_slope": 0.0004}
    doc["alerts"] = [{"severity": "CRITICAL", "metric_name": "demographic_parity"}]
    seen = visible(quiet(reporting_dashboard_to_svg, doc))
    assert "Stable" in seen and "slope: +0.0004/day" in seen
    assert "ACTIVE ALERTS | 1" in seen


# ── robustness_testing_to_svg ──────────────────────────────────────────────────

from vfairness.evaluation.vfairness_metrics.robustness import (  # noqa: E402
    subgroup_robustness_audit,
)
from vfairness.rendering.adapters_robustness import robustness_testing_to_svg  # noqa: E402


@pytest.mark.parametrize("n_small", [4, 8, 29])
def test_the_subgroups_the_audit_dropped_are_named(n_small):
    rng = np.random.default_rng(n_small)
    groups = np.array(["a"] * 200 + ["b"] * 200 + ["c"] * n_small)
    pred = np.concatenate(
        [rng.uniform(size=200) < 0.5, rng.uniform(size=200) < 0.5, np.zeros(n_small)]
    ).astype(int)
    audit = quiet(subgroup_robustness_audit, pred, {"g": groups})
    assert audit.n_subgroups_too_small == 1
    for form in (audit, json.loads(json.dumps(audit.to_dict(), default=float))):
        svg = quiet(robustness_testing_to_svg, None, None, form)
        assert "1 too small or unmeasurable, not graded" in visible(svg)
        assert "1 subgroup(s) were too small or unmeasurable and were not analysed" in desc(svg)


def test_a_scored_run_names_the_dropped_subgroup_beside_its_verdict():
    """The examiner's shape: a permutation test and a sensitivity check give the
    run a score, and the subgroup audit withheld a never-favourable group."""
    from vfairness.evaluation.vfairness_metrics.robustness import (
        permutation_test_demographic_parity,
        sensitivity_analysis,
    )

    rng = np.random.default_rng(12)
    groups = np.array(["a"] * 200 + ["b"] * 200 + ["c"] * 8)
    pred = np.concatenate(
        [rng.uniform(size=200) < 0.5, rng.uniform(size=200) < 0.5, np.zeros(8)]
    ).astype(int)

    def gap(y, s):
        rates = [y[s == g].mean() for g in np.unique(s)]
        return float(max(rates) - min(rates))

    perm = quiet(
        permutation_test_demographic_parity, pred, groups, n_permutations=200, random_state=0
    )
    sens = quiet(sensitivity_analysis, pred, groups, gap, n_iterations=20, random_state=0)
    audit = quiet(subgroup_robustness_audit, pred, {"g": groups})
    svg = quiet(robustness_testing_to_svg, [perm], [sens], audit)
    text = desc(svg)
    assert "COULD NOT CHECK: no robustness score" not in text
    assert "0/2 subgroups flagged" in text
    assert "1 subgroup(s) were too small or unmeasurable and were not analysed" in text
    assert meta_severity(svg) != "info"


def test_control_a_fully_sized_audit_names_nothing_dropped():
    rng = np.random.default_rng(3)
    groups = np.array(["a"] * 200 + ["b"] * 200)
    pred = (rng.uniform(size=400) < 0.5).astype(int)
    audit = quiet(subgroup_robustness_audit, pred, {"g": groups})
    svg = quiet(robustness_testing_to_svg, None, None, audit)
    assert "too small or unmeasurable" not in visible(svg)
    assert "too small or unmeasurable" not in desc(svg)


# ── render_svg: the last door refuses numpy's bool ─────────────────────────────

from vfairness.rendering import engine  # noqa: E402


@pytest.mark.parametrize(
    "flag",
    [
        np.True_,
        np.False_,
        pd.DataFrame({"v": [True]})["v"].iloc[0],
        pd.Series([False]).iloc[0],
    ],
)
def test_a_numpy_bool_prints_as_no_number_on_every_numeric_filter(flag):
    filters = engine._get_jinja_env().filters
    assert filters["pct"](flag) == "N/A"
    assert filters["f3"](flag) == "N/A"
    assert filters["risk_label"](flag) == "N/A"
    assert filters["risk_color"](flag) == "#64748b"
    assert filters["bar_width"](flag) == 0


def test_control_a_real_number_still_prints_through_the_same_filters():
    filters = engine._get_jinja_env().filters
    value = np.float64(0.8)
    assert filters["pct"](value) == "80%"
    assert filters["f3"](value) == "0.800"
    assert filters["risk_label"](value) == "HIGH"
    assert filters["bar_width"](value) == pytest.approx(240.0)


# ── reliability_diagram_to_svg: the verdict follows the module's sample floor ──

from vfairness._not_assessed import MIN_ROWS_PER_GROUP_FOR_CALIBRATION  # noqa: E402
from vfairness.rendering.adapters_calibration import reliability_diagram_to_svg  # noqa: E402


@pytest.mark.parametrize(
    "labels,probs",
    [
        ([0, 1, 1], [0.2, 0.7, 0.9]),
        ([1], [0.05]),
        ([0, 0, 0, 0, 1, 1, 1, 1, 1], [0.9] * 4 + [0.1] * 5),
    ],
)
def test_below_the_floor_the_badge_withholds_its_verdict(labels, probs):
    assert len(labels) < MIN_ROWS_PER_GROUP_FOR_CALIBRATION
    svg = reliability_diagram_to_svg(np.array(labels), np.array(probs))
    seen = visible(svg)
    for word in ("Poorly Calibrated", "Well Calibrated", "Moderate"):
        assert word not in seen
    assert "Not Graded" in seen
    assert "ECE = " in seen, "the computed error is still printed"
    assert "no calibration verdict is graded" in desc(svg)
    assert meta_severity(svg) == "medium"


def test_control_at_the_floor_a_miscalibrated_model_is_graded():
    n = MIN_ROWS_PER_GROUP_FOR_CALIBRATION
    labels = np.array([0] * n)
    probs = np.full(n, 0.9)
    svg = reliability_diagram_to_svg(labels, probs)
    assert "Poorly Calibrated" in visible(svg)
    assert meta_severity(svg) == "high"
