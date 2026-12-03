"""Second examination of the units PR #208 changed (B1 re-check, 2026-11-30).

Two defects survived that pull request, each in the class it set out to close.

1. ``GateDecision.to_dict`` was made strict JSON for the metric rows and the
   metadata, and three fields still carried a non-finite setting as a bare float:
   ``small_sample_vacuous_minimum`` (NaN when ``min_group_size`` is NaN),
   ``evaluated_scope["min_group_size"]`` and every small-sample warning's
   ``minimum_recommended`` (infinity when the minimum is infinite). Measured
   before the fix, two groups of 100, ``min_group_size=nan``::

       json.dumps(decision.to_dict(), allow_nan=False)
       -> ValueError: Out of range float values are not JSON compliant: nan

   and with ``min_group_size=inf`` the same refusal from ``small_sample_warnings``
   and ``evaluated_scope``. The hierarchical decision refused through its level
   results and its ``hierarchical_config``. A finite ``np.float32`` handed to
   ``evaluate_from_metrics`` made it refuse with a TypeError from
   ``metadata["provided_metrics"]``.

2. ``classification_fairness_report`` and ``regression_fairness_report`` void the
   headline when the size floor withholds a group, because a score over the
   surviving groups is not a score for the attribute. A group that lost EVERY row
   to missing-data cleaning was never compared either, and the headline stood:
   A and B with 60 rows each plus 60 rows of D whose predictions were all missing
   returned ``fairness_score`` 0.6, with D named only in ``data_info``.

Every fixture is built by the library's own producers. Expected values are
recomputed by hand, not read off the output.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import warnings

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics._metric_direction import MetricInterval
from vfairness.evaluation.vfairness_metrics.analyzer import FairnessAnalyzer
from vfairness.evaluation.vfairness_metrics.report import (
    classification_fairness_report,
    print_report,
    regression_fairness_report,
)
from vfairness.evaluation.vfairness_metrics.visualization import _partial_score_line
from vfairness.operations.cicd.gate import (
    GateConfig,
    HierarchicalGateConfig,
    ModelFairnessGate,
)
from vfairness.rendering.adapters_fairness import report_assessability

DPD = "demographic_parity_difference"


def _strict(payload) -> str:
    return json.dumps(payload, allow_nan=False)


def _selection(spec, seed):
    rng = np.random.default_rng(seed)
    y_true, y_pred, groups = [], [], []
    for name, (k, n) in spec.items():
        pred = np.zeros(n, dtype=int)
        pred[:k] = 1
        rng.shuffle(pred)
        y_pred += list(pred)
        y_true += list(rng.integers(0, 2, n))
        groups += [name] * n
    return np.array(y_true), np.array(y_pred), np.array(groups)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ── 1. GateDecision.to_dict: settings that are not finite numbers ────────────


@pytest.mark.parametrize("seed", [0, 7])
@pytest.mark.parametrize("sizes", [(100, 100), (80, 140)])
def test_a_nan_minimum_serialises_as_strict_json_and_still_says_not_run(seed, sizes):
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: 0.1}, min_group_size=float("nan"))
    decision = _quiet(gate.evaluate, *_selection({"a": (50, sizes[0]), "b": (48, sizes[1])}, seed))
    d = decision.to_dict()
    _strict(d)
    assert decision.small_sample_check_ran is False
    # The JSON boundary writes the NaN as null (FU-06); null on this key also
    # means the bound was usable, so the companion status tells them apart.
    assert d["small_sample_vacuous_minimum"] is None
    assert d["small_sample_vacuous_minimum_status"] == "not_a_number"
    assert d["evaluated_scope"]["min_group_size"] is None
    # The object keeps the setting it was given.
    assert math.isnan(decision.small_sample_vacuous_minimum)
    assert math.isnan(decision.evaluated_scope.min_group_size)
    assert decision.approved is False


@pytest.mark.parametrize("seed", [1, 3])
def test_an_infinite_minimum_names_every_group_in_strict_json(seed):
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: 0.1}, min_group_size=float("inf"))
    decision = _quiet(gate.evaluate, *_selection({"a": (50, 100), "b": (40, 90)}, seed))
    d = decision.to_dict()
    _strict(d)
    assert decision.approved is False
    assert {w["group_name"] for w in d["small_sample_warnings"]} >= {"a", "b"}
    assert {w["minimum_recommended"] for w in d["small_sample_warnings"]} == {None}
    assert {w.minimum_recommended for w in decision.small_sample_warnings} == {math.inf}
    assert d["evaluated_scope"]["min_group_size"] is None
    assert decision.evaluated_scope.min_group_size == math.inf
    # An infinite minimum is not vacuous: it flags every group.
    assert d["small_sample_vacuous_minimum"] is None
    assert d["small_sample_vacuous_minimum_status"] == "usable"


@pytest.mark.parametrize("minimum", [float("nan"), float("inf")])
def test_the_hierarchical_decision_is_strict_json_too(minimum):
    rng = np.random.default_rng(5)
    n = 400
    attrs = {"s": rng.choice(["f", "m"], n), "r": rng.choice(["x", "y"], n)}
    y, p = rng.integers(0, 2, n), rng.integers(0, 2, n)
    gate = ModelFairnessGate(config=GateConfig(metrics=[DPD], thresholds={DPD: 0.1}))
    decision = _quiet(
        gate.evaluate_hierarchical,
        y,
        p,
        attrs,
        hierarchical_config=HierarchicalGateConfig(min_group_size=minimum),
    )
    d = decision.to_dict()
    _strict(d)
    # Null at the JSON boundary (FU-06), never a string in a numeric field.
    assert d["hierarchical_config"]["min_group_size"] is None


@pytest.mark.parametrize("value", [np.float32(0.02), np.float64(0.03), np.float16(0.01)])
def test_a_numpy_metric_handed_to_evaluate_from_metrics_serialises(value):
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: 0.1})
    interval = MetricInterval(0.0, 0.05, -0.01, 0.06, "caller")
    decision = gate.evaluate_from_metrics({DPD: value}, intervals={DPD: interval})
    d = json.loads(_strict(decision.to_dict()))
    assert d["metadata"]["provided_metrics"][DPD] == pytest.approx(float(value))
    assert d["metric_evaluations"][0]["verdict"] == "within"
    assert decision.approved is True


@pytest.mark.parametrize("minimum", [30, 2, 1])
def test_control_a_finite_minimum_is_written_as_the_number_it_is(minimum):
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: 0.1}, min_group_size=minimum)
    decision = _quiet(gate.evaluate, *_selection({"a": (50, 100), "b": (1, 1)}, 2))
    d = json.loads(_strict(decision.to_dict()))
    assert d["evaluated_scope"]["min_group_size"] == minimum
    if minimum <= 1:
        assert d["small_sample_vacuous_minimum"] == minimum
        assert d["small_sample_vacuous_minimum_status"] == "vacuous"
        assert d["small_sample_warnings"] == []
    else:
        assert d["small_sample_vacuous_minimum"] is None
        assert d["small_sample_vacuous_minimum_status"] == "usable"
        assert [
            (w["group_name"], w["minimum_recommended"]) for w in d["small_sample_warnings"]
        ] == [("b", minimum)]


def test_control_a_could_not_check_metadata_value_is_still_null():
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: 0.1})
    decision = gate.evaluate_from_metrics({DPD: float("nan")}, model_metadata={"x": np.nan})
    d = json.loads(_strict(decision.to_dict()))
    assert d["metadata"]["model_metadata"]["x"] is None
    assert d["metric_evaluations"][0]["value"] is None
    assert decision.approved is False


@pytest.mark.parametrize("seed", [0, 9])
def test_a_nan_threshold_is_refused_and_the_decision_is_still_strict_json(seed):
    """The scope's per-level thresholds echoed a NaN threshold as the bare float."""
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: float("nan")})
    decision = _quiet(gate.evaluate, *_selection({"a": (50, 100), "b": (40, 100)}, seed))
    d = json.loads(_strict(decision.to_dict()))
    assert decision.approved is False
    assert d["metric_evaluations"][0]["verdict"] == "could_not_check"
    assert d["metric_evaluations"][0]["threshold"] is None
    assert d["evaluated_scope"]["levels"][0]["thresholds"][DPD] is None
    assert math.isnan(decision.evaluated_scope.levels[0].thresholds[DPD])


@pytest.mark.parametrize("seed", [0, 2])
def test_a_policy_decision_over_a_nan_gate_threshold_is_strict_json(seed):
    """CoverageItem.to_dict writes the unusable threshold the gate applied as
    None (the item's state says why), and the configuration names it."""
    from vfairness.operations.cicd.coverage import CoveragePolicy, CoverageState

    rng = np.random.default_rng(seed)
    n = 400
    sex = rng.choice(["f", "m"], n)
    y, p = rng.integers(0, 2, n), rng.integers(0, 2, n)
    gate = ModelFairnessGate(config=GateConfig(metrics=[DPD], thresholds={DPD: float("nan")}))
    policy = CoveragePolicy(
        policy_id="p",
        version="1",
        required_attributes=["sex"],
        required_intersections=[],
        required_metrics={DPD: 0.1},
        min_group_size=30,
    )
    decision = _quiet(gate.evaluate_against_policy, policy, y, p, {"sex": sex})
    d = json.loads(_strict(decision.to_dict()))
    assert decision.permitted is False
    (item,) = decision.items
    assert item.state is not CoverageState.ASSESSED
    assert math.isnan(item.threshold_used)
    assert d["items"][0]["threshold_used"] is None
    assert d["configuration"]["gate"]["thresholds"][DPD] is None
    # Control: the value beside it was measured and stays a number.
    assert d["items"][0]["value"] == pytest.approx(item.value)


def test_the_configuration_fingerprint_tells_a_nan_setting_from_a_switched_off_one():
    """to_dict writes both as null, so the fingerprint reads the raw form (FU-06):
    a NaN margin is refused as could-not-check, None switches the bound off."""
    from vfairness.operations.cicd.coverage import _effective_configuration, _fingerprint

    def fp(margin):
        cfg = GateConfig(metrics=[DPD], thresholds={DPD: 0.1}, allow_degradation_margin=margin)
        return _fingerprint(_effective_configuration(cfg, HierarchicalGateConfig(), None))

    assert (
        GateConfig(allow_degradation_margin=float("nan")).to_dict()["allow_degradation_margin"]
        is None
    )
    assert fp(float("nan")) != fp(None)
    assert fp(float("nan")) != fp(0.0)
    assert fp(0.05) == fp(0.05)


# ── 2. A group that lost every row voids the headline ────────────────────────

_N = 60
_TRUE = np.array([1, 0] * (_N // 2))
_B_PRED = _TRUE.copy()
_B_PRED[np.flatnonzero(_TRUE == 1)[:5]] = 0  # five of B's 30 positives denied
# Over A and B, recomputed by hand: selection 30/60 vs 25/60 (DP 0.083 pass, DI
# 0.833 pass), TPR 1 vs 25/30 (equal opportunity 0.167 fail, equalized odds 0.167
# fail), precision 1 vs 1 (predictive parity 0 pass): 3 of 5.
_EXPECTED_PARTIAL = 3 / 5


def _with_dropped(n_dropped=_N, name="D"):
    y_true = np.concatenate([_TRUE, _TRUE, np.array([1, 0] * (n_dropped // 2))]).astype(float)
    y_pred = np.concatenate([_TRUE, _B_PRED, np.full(n_dropped, np.nan)]).astype(float)
    groups = np.array(["A"] * _N + ["B"] * _N + [name] * n_dropped)
    return y_true, y_pred, groups


@pytest.mark.parametrize("n_dropped", [40, 60, 90])
def test_classification_headline_is_void_when_a_group_lost_every_row(n_dropped):
    report = _quiet(
        classification_fairness_report, *_with_dropped(n_dropped), missing_strategy="exclude"
    )
    a = report["assessment"]
    assert report["data_info"]["groups_dropped"] == ["D"]
    assert a["fairness_score"] is None
    assert a["fairness_score_partial"] == pytest.approx(_EXPECTED_PARTIAL)
    assert len(a["passed_metrics"]) == 3 and len(a["failed_metrics"]) == 2
    assert "lost every row to missing-data cleaning and were never compared: ['D']" in a["summary"]
    _strict(report["assessment"])


@pytest.mark.parametrize("seed", [0, 4])
def test_regression_headline_is_void_when_a_group_lost_every_row(seed):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=150)
    pred = y + rng.normal(scale=0.1, size=150)
    groups = np.array(["a"] * 50 + ["b"] * 50 + ["c"] * 50)
    pred[groups == "c"] = np.nan
    report = _quiet(regression_fairness_report, y, pred, groups, missing_strategy="exclude")
    a = report["assessment"]
    n_graded = len(a["passed_metrics"]) + len(a["failed_metrics"])
    assert n_graded > 0
    assert a["fairness_score"] is None
    assert a["fairness_score_partial"] == pytest.approx(len(a["passed_metrics"]) / n_graded)


def test_the_analyzer_voids_it_on_the_true_account_and_says_why():
    """FairnessAnalyzer hands the builder arrays it already cleaned, so the
    builder never sees D; the overlay that publishes D as dropped applies the
    rule, and the explanations name the cause, not "no metric could be computed"."""
    report = _quiet(
        FairnessAnalyzer(*_with_dropped(), missing_strategy="exclude").get_report,
        include_explanations=True,
    )
    a = report["assessment"]
    assert report["data_info"]["groups_dropped"] == ["D"]
    assert a["fairness_score"] is None
    assert a["fairness_score_partial"] == pytest.approx(_EXPECTED_PARTIAL)
    summary = report["explanations"]["summary"]
    assert "1 group(s) left with no rows by missing-data cleaning were never compared" in summary
    assert "could not check" not in summary.lower()


def test_every_reader_names_the_dropped_group_and_its_cause():
    report = _quiet(FairnessAnalyzer(*_with_dropped(), missing_strategy="exclude").get_report)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_report(report, show_explanations=False)
    printed = buf.getvalue()
    assert (
        "Fairness Score: N/A (not certified; 1 group(s) left with no rows by missing-data "
        "cleaning were never compared: D (0 rows left))"
    ) in printed
    assert "Measured groups only: 60.0%" in printed
    assert _partial_score_line(report) == (
        "NOT CERTIFIED: D (0 rows left) left with no rows by missing-data cleaning, "
        "never compared; measured groups only: 60%"
    )
    assert report_assessability(report).get("assessable") is not False


def test_the_dashboard_canvas_does_not_blame_the_size_floor():
    pytest.importorskip("jinja2", reason="SVG rendering needs the [rendering] extra")
    from vfairness import rendering

    report = _quiet(FairnessAnalyzer(*_with_dropped(), missing_strategy="exclude").get_report)
    svg = _quiet(rendering.fairness_report_to_svg, report)
    text = svg if isinstance(svg, str) else str(svg)
    assert "1 group(s) left with no rows by missing-data cleaning were never compared" in text
    # "0 ... withheld by the group-size floor" is the provenance clause, and true.
    assert "1 group(s) withheld by the group-size floor" not in text
    assert "NOT CERTIFIED" in text


def test_control_a_fully_predicted_third_group_keeps_the_headline():
    y_true, y_pred, groups = _with_dropped()
    y_pred[groups == "D"] = np.array([1, 0] * (_N // 2), dtype=float)  # D as A
    report = _quiet(
        classification_fairness_report, y_true, y_pred, groups, missing_strategy="exclude"
    )
    a = report["assessment"]
    assert report["data_info"]["groups_dropped"] == []
    assert a["fairness_score"] is not None
    assert a["fairness_score"] == pytest.approx(a["fairness_score_partial"])
    assert not math.isnan(a["fairness_score"])
    assert "lost every row" not in a["summary"]


def test_control_a_few_missing_rows_in_a_group_keep_the_headline():
    y_true, y_pred, groups = _with_dropped()
    y_pred[groups == "D"] = np.array([1, 0] * (_N // 2), dtype=float)
    y_pred[np.flatnonzero(groups == "D")[:5]] = np.nan  # D keeps 55 rows
    report = _quiet(
        classification_fairness_report, y_true, y_pred, groups, missing_strategy="exclude"
    )
    assert report["data_info"]["groups_dropped"] == []
    assert report["assessment"]["fairness_score"] is not None


# ── 3. The suite coverage measurement counts what a TEST ran ─────────────────


def _suite_coverage_module():
    import pathlib
    import sys

    scripts = pathlib.Path(__file__).resolve().parent.parent / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import suite_coverage

    return suite_coverage


def _measure(tmp_path, monkeypatch, executed_lines, import_lines):
    import inspect
    import pathlib

    import vfairness._triage as triage

    sc = _suite_coverage_module()
    src = pathlib.Path(inspect.getsourcefile(triage.is_measured)).resolve()
    cov = tmp_path / "cov.json"
    cov.write_text(json.dumps({"files": {str(src): {"executed_lines": executed_lines}}}))
    monkeypatch.setattr(sc, "_import_time_lines", lambda: {src: set(import_lines)})
    monkeypatch.setattr(sc, "_import_time_split", lambda untouched: {"measured": False})
    return sc.measure(cov)


def test_a_header_or_class_body_run_by_import_is_not_execution(tmp_path, monkeypatch):
    """Measured 2026-11-30: a coverage run that starts before the import records
    every def header, and the whole-span test then reported 1,781 of 1,781 units
    executed. A header alone, or a line the import ran, is not a test running it."""
    import inspect

    import vfairness._triage as triage

    lines, start = inspect.getsourcelines(triage.is_measured)
    rec = _measure(tmp_path, monkeypatch, [start], [start])
    assert "vfairness._triage.is_measured" in rec["untouched"]
    # The header line executed, but not by a test: the import ran it.
    rec = _measure(tmp_path, monkeypatch, [start], [])
    assert "vfairness._triage.is_measured" in rec["untouched"]
    # A body line the import also ran is not counted either.
    body_line = start + len(lines) - 1
    rec = _measure(tmp_path, monkeypatch, [start, body_line], [start, body_line])
    assert "vfairness._triage.is_measured" in rec["untouched"]


def test_control_a_body_line_a_test_ran_is_execution(tmp_path, monkeypatch):
    import inspect

    import vfairness._triage as triage

    lines, start = inspect.getsourcelines(triage.is_measured)
    body_line = start + len(lines) - 1
    rec = _measure(tmp_path, monkeypatch, [start, body_line], [start])
    assert "vfairness._triage.is_measured" in rec["executed"]
    assert rec["n_executed"] >= 1
