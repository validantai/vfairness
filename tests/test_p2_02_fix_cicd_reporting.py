"""P2-02 fix wave: what the second examiner proved in the CI/CD validator and reporting.

Each defect below was reproduced by running it on the integration branch before
the fix, and each test here went red with the fix put back:

1. ``DataValidationResult.to_dict`` put bare NaN into the JSON boundary on a
   zero-row or all-missing-outcome run.
2. ``build_assurance_scope`` swallowed ``unassessed=3`` into 0 and read
   ``has_truth='false'`` or NaN as "labels were available".
3. ``compute_signed_test_log`` sealed a reported pass over a NaN value, wrote
   NaN bare into the document, and sealed ``overall_pass`` True over rows that
   were all unassessed.
4. ``FairnessDashboard.create_technical_view`` captioned a coefficient over 12
   overlapping rows as over 60, and left an all-unmeasured panel blank.
5. ``ReportGenerator.generate_alert_report`` titled a NaN severity "nan".
6. ``ReportGenerator.generate_threshold_breach_report`` never compared the value
   to the threshold and reported a breach for passing values.
7. ``MetricsStore.compute_health_score`` reported slope 0.0 for an unknown
   trend, printed as "+0.0000/day" (and the SVG drew the unknown trend as
   "Stable").

Out of batch, same bar: a NaN validator threshold passed every check, NaN or
infinite privacy parameters published unchecked privacy levels, ISO 'Z' string
timestamps crashed every reader, and a bool SHAP value counted as examined.
The SEMI-PROVEN validator units get the pins they lacked: the JUnit skipped
count for a partial run, the CRITICAL issue as a failure element, and the
CRITICAL half of ``errors`` and ``has_critical``.

Every defect has a healthy control beside it: a unit that refuses everything
passes every refusal test and measures nothing.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from vfairness.operations.cicd.validator import (
    VALIDATION_CHECKS,
    DataBiasValidator,
    DataValidationConfig,
    DataValidationResult,
    ValidationIssue,
    ValidationSeverity,
)
from vfairness.operations.reporting.compliance import (
    build_assurance_scope,
    build_assurance_verdict,
    compute_adverse_action_reasons,
    compute_signed_test_log,
)
from vfairness.operations.reporting.reports import OutputFormat, ReportGenerator, ReportTier
from vfairness.operations.reporting.store import MetricsStore, MetricsStoreConfig

NOW = datetime.now()


def _strict(obj) -> str:
    return json.dumps(obj, allow_nan=False)


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


# ===== 1. DataValidationResult.to_dict: strict JSON, key present, null


def _frame(n: int = 400, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = rng.choice(["a", "b"], n)
    y = (rng.random(n) < np.where(g == "a", 0.55, 0.40)).astype(int)
    return pd.DataFrame({"g": g, "x": rng.normal(size=n), "y": y})


def test_a_zero_row_run_serialises_as_strict_json_with_null_rates():
    """BEFORE: json.dumps(allow_nan=False) raised on
    metrics.missing_patterns.overall_missing_rate.{g,x,y} and
    metrics.label_quality.missing_label_rate."""
    res = _quiet(lambda: DataBiasValidator(["g"]).validate(_frame().iloc[:0], "y"))
    d = res.to_dict()
    _strict(d)  # raises on a bare NaN
    rates = d["metrics"]["missing_patterns"]["overall_missing_rate"]
    assert set(rates) == {"g", "x", "y"}, rates
    assert all(v is None for v in rates.values()), rates
    assert "missing_label_rate" in d["metrics"]["label_quality"]
    assert d["metrics"]["label_quality"]["missing_label_rate"] is None
    # The object keeps the NaN the checks read; only the boundary changes.
    assert math.isnan(res.metrics["label_quality"]["missing_label_rate"])


def test_an_all_missing_outcome_serialises_its_undefined_rates_as_null():
    df = _frame()
    df["y"] = np.nan
    d = _quiet(lambda: DataBiasValidator(["g"]).validate(df, "y")).to_dict()
    _strict(d)
    rates = d["metrics"]["outcome_disparity"]["g"]["outcome_rates"]
    assert set(rates) == {"a", "b"} and all(v is None for v in rates.values()), rates


def test_control_measured_rates_travel_unchanged():
    """Recomputed from the frame, not copied from the result."""
    df = _frame(seed=11)
    df.loc[df.index[:37], "y"] = np.nan
    d = _quiet(lambda: DataBiasValidator(["g"]).validate(df, "y")).to_dict()
    _strict(d)
    assert d["metrics"]["label_quality"]["missing_label_rate"] == pytest.approx(37 / len(df))
    expected = df.groupby("g")["y"].mean()
    rates = d["metrics"]["outcome_disparity"]["g"]["outcome_rates"]
    for grp in ("a", "b"):
        assert rates[grp] == pytest.approx(float(expected[grp]))
    assert d["metrics"]["missing_patterns"]["overall_missing_rate"]["x"] == pytest.approx(0.0)


# ===== OUT OF BATCH: a validator threshold no measurement can be compared to

_RATIO_FRAME = pd.DataFrame(
    {
        "g": ["a"] * 300 + ["b"] * 300,
        "y": [1] * 180 + [0] * 120 + [1] * 45 + [0] * 255,  # rates 0.60 and 0.15
        "id": range(600),
    }
)


@pytest.mark.parametrize(
    "field_name",
    [
        "max_outcome_ratio",
        "min_group_fraction",
        "min_samples_per_group",
        "missing_value_threshold",
        "min_total_samples",
        "max_duplicate_fraction",
    ],
)
def test_a_nan_threshold_is_refused_not_passed(field_name):
    """BEFORE: max_outcome_ratio=nan gave passed=True with 0 issues beside a
    measured ratio of 4.0; a NaN min_group_fraction dropped its warning."""
    cfg = DataValidationConfig(**{field_name: float("nan")})
    with pytest.raises(ValueError, match=field_name):
        DataBiasValidator(["g"], config=cfg).validate(_RATIO_FRAME, "y")


@pytest.mark.parametrize("bad", [float("inf"), None, "2.0", True])
def test_an_unbreachable_or_non_numeric_ratio_bound_is_refused(bad):
    cfg = DataValidationConfig(max_outcome_ratio=bad)
    with pytest.raises(ValueError, match="max_outcome_ratio"):
        DataBiasValidator(["g"], config=cfg).validate(_RATIO_FRAME, "y")


def test_control_a_finite_ratio_bound_still_grades_both_ways():
    """Ratio 0.60 / 0.15 = 4.0, recomputed here. A bound of 4.5 passes it and a
    bound of 3.0 fails it; an infinite bound on a DIFFERENT field is a caller's
    knowing choice and still runs."""
    rates = _RATIO_FRAME.groupby("g")["y"].mean()
    ratio = float(rates.max() / rates.min())
    assert ratio == pytest.approx(4.0)
    loose = DataBiasValidator(["g"], config=DataValidationConfig(max_outcome_ratio=4.5))
    res = _quiet(lambda: loose.validate(_RATIO_FRAME, "y"))
    assert res.passed is True
    assert res.metrics["outcome_disparity"]["g"]["outcome_ratio"] == pytest.approx(ratio)
    tight = DataBiasValidator(["g"], config=DataValidationConfig(max_outcome_ratio=3.0))
    res = _quiet(lambda: tight.validate(_RATIO_FRAME, "y"))
    assert res.passed is False
    assert ("outcome_disparity", "error") in [(i.issue_type, i.severity.value) for i in res.issues]
    inf_other = DataValidationConfig(missing_value_threshold=float("inf"))
    assert _quiet(lambda: DataBiasValidator(["g"], config=inf_other).validate(_RATIO_FRAME, "y"))


# ===== SEMI-PROVEN -> pinned: to_junit_xml and the CRITICAL partition


def _result(issues, checks_run, passed=True):
    return DataValidationResult(
        passed=passed, issues=issues, metrics={}, summary="", checks_run=checks_run
    )


def _suite(xml: str) -> ET.Element:
    return ET.fromstring(xml)


@pytest.mark.parametrize(
    "checks_run, skipped",
    [
        (["representation"], "1"),
        (list(VALIDATION_CHECKS[:4]), "1"),
        (None, "1"),
        (list(VALIDATION_CHECKS), "0"),
        ([], "0"),
    ],
    ids=["partial-1", "partial-4", "unrecorded", "complete", "none"],
)
def test_the_skipped_count_matches_the_coverage_element(checks_run, skipped):
    """A partial run's coverage testcase is a <skipped> child, and the suite's
    skipped= attribute has to count it: skipped="0" beside a <skipped> element
    is the green CI summary the coverage fix exists to stop."""
    suite = _suite(_result([], checks_run).to_junit_xml())
    assert suite.get("skipped") == skipped
    coverage = [t for t in suite.findall("testcase") if t.get("name") == "validation_coverage"]
    assert len(coverage) == 1
    assert (coverage[0].find("skipped") is not None) == (skipped == "1")


@pytest.mark.parametrize(
    "severity, is_failure",
    [
        (ValidationSeverity.CRITICAL, True),
        (ValidationSeverity.ERROR, True),
        (ValidationSeverity.WARNING, False),
        (ValidationSeverity.INFO, False),
    ],
)
def test_a_critical_issue_is_a_failure_element_not_a_passing_testcase(severity, is_failure):
    issue = ValidationIssue("missing_protected_attributes", severity, "attrs missing")
    suite = _suite(_result([issue], list(VALIDATION_CHECKS)).to_junit_xml())
    case = [t for t in suite.findall("testcase") if t.get("name") == issue.issue_type]
    assert len(case) == 1
    assert (case[0].find("failure") is not None) is is_failure
    assert suite.get("failures") == ("1" if is_failure else "0")


def test_critical_counts_as_an_error_and_as_critical():
    crit = ValidationIssue("zero_outcome_rate", ValidationSeverity.CRITICAL, "zero")
    err = ValidationIssue("outcome_disparity", ValidationSeverity.ERROR, "ratio")
    warn = ValidationIssue("underrepresented_groups", ValidationSeverity.WARNING, "small")
    res = _result([crit, err, warn], list(VALIDATION_CHECKS), passed=False)
    assert res.errors == [crit, err]
    assert res.warnings == [warn]
    assert res.has_critical is True
    calm = _result([err, warn], list(VALIDATION_CHECKS), passed=False)
    assert calm.has_critical is False
    assert calm.errors == [err]


def test_a_real_missing_attribute_run_is_critical_end_to_end():
    res = DataBiasValidator(["nope"]).validate(_frame(), "y")
    assert res.has_critical is True
    assert [i.issue_type for i in res.errors] == ["missing_protected_attributes"]
    assert repr(res).startswith("DataValidationResult(COULD NOT CHECK")


@pytest.mark.parametrize(
    "checks_run, passed, coverage, status",
    [
        (list(VALIDATION_CHECKS), True, "complete", "PASSED"),
        (list(VALIDATION_CHECKS), False, "complete", "FAILED"),
        (["representation"], True, "partial", "PASSED"),
        ([], False, "none", "COULD NOT CHECK"),
        (None, True, "unrecorded", "PASSED"),
    ],
)
def test_coverage_and_repr_status(checks_run, passed, coverage, status):
    res = _result([], checks_run, passed=passed)
    assert res.execution_coverage() == coverage
    assert repr(res).startswith(f"DataValidationResult({status},")


# ===== 2. build_assurance_scope


def _codes(scope):
    return [lim["code"] for lim in scope["inherentLimitations"]]


def _limitation(scope, code):
    return next(lim["statement"] for lim in scope["inherentLimitations"] if lim["code"] == code)


@pytest.mark.parametrize("unassessed", [3, 3.0, np.int64(3), [1, 2, 3], ("a", "b", "c")])
def test_an_unassessed_count_is_counted_not_swallowed(unassessed):
    """BEFORE: unassessed=3 raised TypeError inside len(list(...)), which the
    function turned into 0, and the limitation disappeared."""
    scope = build_assurance_scope(unassessed=unassessed)
    assert "unassessed_findings" in _codes(scope)
    assert _limitation(scope, "unassessed_findings").startswith("3 item(s)")


def test_a_generator_is_counted():
    scope = build_assurance_scope(unassessed=(i for i in range(2)))
    assert _limitation(scope, "unassessed_findings").startswith("2 item(s)")


@pytest.mark.parametrize("unassessed", ["abc", float("nan"), -1, 2.5, True, object()])
def test_an_uncountable_declaration_still_adds_the_limitation(unassessed):
    """'abc' used to count 3 by its characters; NaN, a bool or an object fell to
    0. None of them is "nothing was left unassessed"."""
    scope = build_assurance_scope(unassessed=unassessed)
    assert "unassessed_findings" in _codes(scope)
    text = _limitation(scope, "unassessed_findings")
    assert "could not be read" in text and "item(s)" not in text, text


@pytest.mark.parametrize("unassessed", [None, 0, [], False, ""])
def test_control_nothing_unassessed_adds_no_limitation(unassessed):
    assert "unassessed_findings" not in _codes(build_assurance_scope(unassessed=unassessed))


@pytest.mark.parametrize("has_truth", ["false", "true", float("nan"), "yes", 2])
def test_a_non_boolean_has_truth_keeps_no_ground_truth(has_truth):
    """BEFORE: `if not has_truth` read 'false' and NaN as truthy, and the
    no_ground_truth limitation disappeared."""
    scope = build_assurance_scope(has_truth=has_truth)
    assert "no_ground_truth" in _codes(scope)
    assert "not a boolean" in _limitation(scope, "no_ground_truth")


@pytest.mark.parametrize("has_truth", [True, np.True_, 1])
def test_control_real_labels_drop_the_limitation(has_truth):
    assert "no_ground_truth" not in _codes(build_assurance_scope(has_truth=has_truth))


@pytest.mark.parametrize("has_truth", [False, None, 0])
def test_control_no_labels_keeps_it_without_the_type_note(has_truth):
    scope = build_assurance_scope(has_truth=has_truth)
    assert "no_ground_truth" in _codes(scope)
    assert "not a boolean" not in _limitation(scope, "no_ground_truth")


def test_the_verdict_and_its_scope_agree_on_ground_truth():
    """The caller: build_assurance_verdict wrote hasGroundTruth=bool('false'),
    True, beside a scope saying no labels were available."""
    for raw, expected in (("false", False), (True, True), (False, False)):
        verdict = _quiet(lambda: build_assurance_verdict(has_truth=raw))
        assert verdict["auditTrail"]["hasGroundTruth"] is expected
        assert ("no_ground_truth" in _codes(verdict["assuranceScope"])) is (not expected)


# ===== 3. compute_signed_test_log


def _log(metrics, overall=None, **kw):
    results = {"metrics": metrics, **kw}
    if overall is not None:
        results["overall_pass"] = overall
    return compute_signed_test_log(results, "abc123", "0.1.0")


def _reseal(log) -> str:
    """The verification rule the docstring states, applied independently."""
    payload = json.dumps(
        {
            "test_timestamp": log["test_timestamp"],
            "test_timestamp_source": log["test_timestamp_source"],
            "log_built_at": log["log_built_at"],
            "data_hash": log["data_hash"],
            "lib_version": log["library_version"],
            "metrics_snapshot": log["metrics_snapshot"],
            "summary": log["test_results_summary"],
            "intervention_history": log["intervention_history"],
            "reproducibility_info": log["reproducibility_info"],
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


DPD = "demographic_parity_difference"


@pytest.mark.parametrize(
    "value, threshold, unread",
    [
        (float("nan"), 0.1, ["value"]),
        (float("inf"), 0.1, ["value"]),
        (0.05, float("nan"), ["threshold"]),
        (np.float64("nan"), float("-inf"), ["value", "threshold"]),
    ],
)
def test_a_reported_pass_over_a_non_finite_number_is_not_sealed_as_passed(value, threshold, unread):
    """BEFORE: passed True with no verdict_basis, summary passed 1 /
    not_assessed 0, sealed into content_hash, and NaN written bare."""
    log = _log([{"name": DPD, "value": value, "threshold": threshold, "passed": True}])
    row = log["metrics_snapshot"][0]
    assert row["passed"] is None
    assert row["verdict_basis"] == "unassessed"
    assert "reported as passed" in row["verdict_note"]
    assert sorted(row["not_finite"]) == sorted(unread)
    for k in unread:
        assert row[k] is None
    summary = log["test_results_summary"]
    assert (summary["passed"], summary["not_assessed"]) == (0, 1)
    _strict(log)
    assert _reseal(log) == log["content_hash"]


def test_control_reported_verdicts_over_measured_values_are_kept():
    log = _log(
        [
            {"name": DPD, "value": 0.04, "threshold": 0.1, "passed": True},
            {"name": DPD, "value": 0.40, "threshold": 0.1, "passed": False},
            {"name": DPD, "value": float("nan"), "threshold": 0.1, "passed": False},
        ]
    )
    rows = log["metrics_snapshot"]
    assert [r["passed"] for r in rows] == [True, False, False]
    assert "verdict_basis" not in rows[0] and "verdict_basis" not in rows[1]
    assert rows[0]["value"] == pytest.approx(0.04)
    # A reported FAIL over a NaN fails closed; the number is still made strict.
    assert rows[2]["value"] is None and rows[2]["not_finite"] == {"value": "nan"}
    summary = log["test_results_summary"]
    assert (summary["passed"], summary["failed"], summary["not_assessed"]) == (1, 2, 0)
    _strict(log)


@pytest.mark.parametrize(
    "metrics, note",
    [
        ([{"name": "m1"}, {"name": "m2"}], "not one of the 2"),
        ([], "not one of the 0"),
        (
            [
                {"name": DPD, "value": 0.04, "threshold": 0.1, "passed": True},
                {"name": DPD, "value": 0.40, "threshold": 0.1, "passed": False},
            ],
            "1 of 2 metric(s) in this log failed",
        ),
    ],
    ids=["all-unassessed", "no-rows", "one-failed"],
)
def test_a_reported_overall_pass_the_rows_cannot_support_is_not_sealed(metrics, note):
    """BEFORE: overall_pass True sealed beside not_assessed 2 of 2, and beside
    failed 1."""
    summary = _log(metrics, overall=True)["test_results_summary"]
    assert summary["overall_pass"] is None
    assert summary["overall_pass_reported"] is True
    assert note in summary["overall_pass_note"], summary["overall_pass_note"]


def test_control_a_supported_overall_verdict_is_kept():
    passing = [{"name": DPD, "value": 0.04, "threshold": 0.1, "passed": True}]
    summary = _log(passing, overall=True)["test_results_summary"]
    assert summary["overall_pass"] is True and "overall_pass_reported" not in summary
    # A partly assessed run with no failure keeps the pipeline's pass.
    partial = passing + [{"name": "custom"}]
    assert _log(partial, overall=True)["test_results_summary"]["overall_pass"] is True
    failing = [{"name": DPD, "value": 0.4, "threshold": 0.1, "passed": False}]
    summary = _log(failing, overall=False)["test_results_summary"]
    assert summary["overall_pass"] is False and "overall_pass_reported" not in summary
    assert _log(passing)["test_results_summary"]["overall_pass"] is None


# ===== OUT OF BATCH: compute_adverse_action_reasons with a bool SHAP value


@pytest.mark.parametrize("flag", [True, False, np.True_])
def test_a_bool_shap_value_is_unattributed_not_examined(flag):
    """BEFORE: {'income': True, 'credit': -0.2} gave complete True and
    unattributed [] (float(True) == 1.0 read as a measured non-adverse value)."""
    reasons = _quiet(
        lambda: compute_adverse_action_reasons(
            {"income": flag, "credit": -0.2}, ["income", "credit"], []
        )
    )
    assert reasons.unattributed_features == ["income"]
    assert reasons.complete is False
    assert [r["feature"] for r in reasons] == ["credit"]


def test_a_string_shap_value_is_unattributed_rather_than_a_crash():
    reasons = _quiet(
        lambda: compute_adverse_action_reasons({"a": "-0.3", "b": -0.1}, ["a", "b"], [])
    )
    assert reasons.unattributed_features == ["a"] and reasons.complete is False


def test_control_numpy_and_python_numbers_are_ranked():
    shap = {"a": np.float32(-0.4), "b": -0.3, "c": np.int64(-1), "d": 0.2}
    reasons = compute_adverse_action_reasons(shap, list(shap), [])
    assert [r["feature"] for r in reasons] == ["c", "a", "b"]
    assert reasons.complete is True and reasons.unattributed_features == []
    assert reasons[1]["contribution_score"] == pytest.approx(0.4)  # recorded as a magnitude


# ===== 4. FairnessDashboard.create_technical_view


def _tech_store(series, *, privacy=False, size=500):
    """``series`` maps a metric name to the hourly offsets it is observed at."""
    store = MetricsStore(MetricsStoreConfig(enable_privacy=privacy))
    rows = []
    for name, offsets in series.items():
        for k, h in enumerate(offsets):
            rows.append(
                {
                    "timestamp": NOW - timedelta(hours=h + 1),
                    "metric": name,
                    "value": 0.1 + 0.003 * k + (0.001 * h if name != "dp" else 0.0),
                    "n": size,
                }
            )
    _quiet(lambda: store.ingest_dataframe(pd.DataFrame(rows), group_size_col="n"))
    return store


def _corr_notes(store):
    pytest.importorskip("plotly")
    from vfairness.operations.reporting.dashboard import FairnessDashboard

    fig = _quiet(lambda: FairnessDashboard(store).create_technical_view())
    notes = [a.text for a in fig.layout.annotations if "Correlation" in (a.text or "")]
    heat = [t for t in fig.data if t.type == "heatmap"]
    return [n for n in notes if n != "Metric Correlation"], heat


def test_the_caption_states_the_pairs_overlap_not_the_frames_rows():
    """BEFORE: 'Metric Correlation over 60 observation(s).' for a pair observed
    together at 12 of 60 timestamps."""
    store = _tech_store({"dp": range(60), "eo": range(12)})
    pivot = store.get_metrics().pivot_table(
        index="timestamp", columns="metric_name", values="value"
    )
    overlap = int(pivot.dropna().shape[0])
    assert (overlap, pivot.shape[0]) == (12, 60)
    notes, heat = _corr_notes(store)
    assert notes == [f"Metric Correlation over {overlap} observation(s)."], notes
    assert len(heat) == 1


def test_pairs_with_different_overlaps_state_the_range():
    notes, heat = _corr_notes(_tech_store({"dp": range(60), "eo": range(12), "spd": range(30)}))
    assert len(heat) == 1
    assert notes == ["Metric Correlation over 12 to 30 overlapping observation(s) per metric pair."]


def test_control_full_overlap_keeps_its_row_count():
    notes, heat = _corr_notes(_tech_store({"dp": range(25), "eo": range(25)}))
    assert notes == ["Metric Correlation over 25 observation(s)."] and len(heat) == 1


def test_every_pair_below_the_floor_is_not_painted():
    """Twenty timestamps, but the two metrics share only 5 of them."""
    notes, heat = _corr_notes(_tech_store({"dp": range(10), "eo": range(5, 15)}))
    assert heat == []
    assert len(notes) == 1 and notes[0].startswith("Metric Correlation: NOT COMPUTED. None of")


def test_an_all_unmeasured_window_says_why_the_panel_is_blank():
    """BEFORE: no heatmap and no note, the same picture as a one-metric store."""
    store = MetricsStore(MetricsStoreConfig(enable_privacy=False))
    rows = [
        {"timestamp": NOW - timedelta(hours=h + 1), "metric": m, "value": float("nan")}
        for h in range(30)
        for m in ("dp", "eo")
    ]
    _quiet(lambda: store.ingest_dataframe(pd.DataFrame(rows)))
    notes, heat = _corr_notes(store)
    assert heat == []
    assert len(notes) == 1 and "NOT COMPUTED. 0 of the 2 metric(s)" in notes[0], notes
    assert "privacy" not in notes[0]


def test_a_privacy_suppressed_window_says_the_values_were_withheld():
    notes, heat = _corr_notes(_tech_store({"dp": range(30), "eo": range(30)}, privacy=True, size=5))
    assert heat == []
    assert len(notes) == 1 and "60 of 60 record(s) withheld by the privacy layer" in notes[0]


# ===== 5. generate_alert_report severity


def _alert_title(severity):
    alert = {"severity": severity, "metric_name": "dp", "message": "m"}
    return _quiet(
        lambda: ReportGenerator(MetricsStore()).generate_alert_report(
            alert, output_format=OutputFormat.MARKDOWN
        )
    )


def test_a_dataframe_row_with_no_severity_is_unscored():
    row = pd.DataFrame(
        [
            {"severity": "HIGH", "metric_name": "a", "message": "m"},
            {"severity": None, "metric_name": "b", "message": "m"},
        ]
    ).to_dict("records")[1]
    assert isinstance(row["severity"], float) and math.isnan(row["severity"])
    rep = _quiet(
        lambda: ReportGenerator(MetricsStore()).generate_alert_report(
            row, output_format=OutputFormat.MARKDOWN
        )
    )
    assert rep.title == "Alert Report: UNSCORED (not determined)"
    assert "Severity: UNSCORED (not determined)" in rep.sections[0]["content"]
    assert "Alert Report: nan" not in rep.content


@pytest.mark.parametrize("severity", [np.nan, pd.NA, pd.NaT, "nan", "NaT", "<NA>", " None "])
def test_every_null_severity_is_unscored(severity):
    """BEFORE: 'Alert Report: nan', 'Alert Report: <NA>', 'Alert Report: NaT'."""
    assert _alert_title(severity).title == "Alert Report: UNSCORED (not determined)"


@pytest.mark.parametrize("severity", ["HIGH", "CRITICAL", "low", 3])
def test_control_a_recorded_severity_prints_as_recorded(severity):
    assert _alert_title(severity).title == f"Alert Report: {severity}"


# ===== 6. generate_threshold_breach_report


def _breach(metric, value, threshold):
    gen = ReportGenerator(MetricsStore())
    md = _quiet(
        lambda: gen.generate_threshold_breach_report(
            metric, value, threshold, OutputFormat.MARKDOWN
        )
    )
    js = _quiet(
        lambda: gen.generate_threshold_breach_report(metric, value, threshold, OutputFormat.JSON)
    )
    return md, json.loads(js.content)


@pytest.mark.parametrize(
    "metric, value, threshold",
    [
        ("disparate_impact_ratio", 0.9, 0.8),
        ("disparate_impact_ratio", 0.8, 0.8),
        ("demographic_parity_difference", 0.05, 0.10),
        ("demographic_parity_difference", -0.05, 0.10),
    ],
)
def test_a_passing_value_is_not_reported_as_a_breach(metric, value, threshold):
    """BEFORE: ('disparate_impact_ratio', 0.9, 0.8) published "12.5% beyond
    threshold", "has breached its 0.80 threshold" and comparison_made true."""
    md, payload = _breach(metric, value, threshold)
    content = md.sections[0]["content"]
    assert "beyond threshold" not in content, content
    assert "no breach was measured" in content
    assert not [r for r in md.recommendations if "has breached" in r], md.recommendations
    assert md.title == "Threshold Check Report: no breach measured"
    assert payload["breach_pct"] is None
    assert payload["comparison_made"] is True and payload["breach"] is False


@pytest.mark.parametrize(
    "metric, value, threshold",
    [("mystery_metric", 0.3, 0.1), ("disparate_impact_ratio", 0.5, 0.0)],
    ids=["unknown-direction", "unbreachable-minimum"],
)
def test_no_comparison_no_breach_claim(metric, value, threshold):
    md, payload = _breach(metric, value, threshold)
    assert "COULD NOT CHECK" in md.sections[0]["content"]
    assert not [r for r in md.recommendations if "has breached" in r]
    assert md.title == "Threshold Check Report: COULD NOT CHECK"
    assert payload["comparison_made"] is False and payload["breach"] is None
    assert payload["breach_pct"] is None


@pytest.mark.parametrize(
    "metric, value, threshold",
    [
        ("disparate_impact_ratio", 0.6, 0.8),
        ("demographic_parity_difference", 0.45, 0.10),
        ("demographic_parity_difference", -0.45, 0.10),
        ("equalized_odds_difference", 0.12, 0.05),
    ],
)
def test_control_a_measured_breach_states_its_magnitude(metric, value, threshold):
    """The magnitude recomputed in the metric's own direction: a shortfall
    below a minimum, an excess of the absolute gap over a maximum."""
    if metric == "disparate_impact_ratio":
        expected = (threshold - value) / threshold * 100
    else:
        expected = (abs(value) - threshold) / threshold * 100
    md, payload = _breach(metric, value, threshold)
    assert f"{expected:.1f}% beyond threshold" in md.sections[0]["content"]
    assert [r for r in md.recommendations if f"has breached its {threshold:.2f}" in r]
    assert md.title == "Threshold Breach Report"
    assert payload["breach_pct"] == pytest.approx(expected)
    assert payload["comparison_made"] is True and payload["breach"] is True


# ===== 7. compute_health_score: an unknown trend has no slope


def _clean_store(previous_breaching: bool = False):
    store = MetricsStore(MetricsStoreConfig(enable_privacy=False))
    rows = [
        {
            "timestamp": NOW - timedelta(hours=h + 1),
            "metric": "demographic_parity_difference",
            "value": 0.05,
            "alert": False,
        }
        for h in range(4)
    ]
    if previous_breaching:
        rows += [
            {
                "timestamp": NOW - timedelta(days=8, hours=h),
                "metric": "demographic_parity_difference",
                "value": 0.30,
                "alert": True,
            }
            for h in range(4)
        ]
    _quiet(lambda: store.ingest_dataframe(pd.DataFrame(rows), alert_col="alert"))
    return store


def test_a_first_window_has_no_slope():
    """BEFORE: trend 'unknown' with trend_slope 0.0, printed as
    'slope: +0.0000/day' in the operational report, 'slope=+0.000000/day' in
    the technical one and on the SVG."""
    store = _clean_store()
    hs = _quiet(store.compute_health_score)
    assert hs.trend == "unknown" and hs.trend_slope is None
    assert hs.to_dict()["trend_slope"] is None
    _strict(hs.to_dict()["trend_slope"])
    gen = ReportGenerator(store)
    op = _quiet(lambda: gen.generate(ReportTier.OPERATIONAL, output_format=OutputFormat.MARKDOWN))
    tech = _quiet(lambda: gen.generate(ReportTier.TECHNICAL, output_format=OutputFormat.MARKDOWN))
    assert "The trend is unknown (slope: not measured)." in op.content
    assert "(slope=not measured)" in tech.content
    for text in (op.content, tech.content):
        assert "+0.0000" not in text, text


def test_a_withheld_score_has_no_slope():
    hs = _quiet(MetricsStore().compute_health_score)
    assert hs.score is None and hs.trend == "unknown" and hs.trend_slope is None


def test_the_svg_does_not_draw_an_unknown_trend_as_stable():
    from vfairness.rendering.adapters_reporting import reporting_dashboard_to_svg

    store = _clean_store()
    rep = _quiet(
        lambda: ReportGenerator(store).generate(
            ReportTier.OPERATIONAL, output_format=OutputFormat.MARKDOWN
        )
    )
    svg = _quiet(lambda: reporting_dashboard_to_svg(rep))
    trend_block = svg[svg.index(">TREND<") : svg.index("EVENT TRIGGER")]
    assert ">Not measured<" in trend_block and ">Stable<" not in trend_block
    # No slope was measured, so the slope line is left out (the adapter's rule).
    assert "slope:" not in trend_block and "+0.0000" not in trend_block


def test_control_a_reported_stable_trend_is_still_drawn_stable():
    from vfairness.rendering.adapters_reporting import reporting_dashboard_to_svg

    report = {
        "health_score": {
            "score": 91,
            "status": "green",
            "trend": "stable",
            "trend_slope": 0.0008,
            "components": {"metric_compliance": 91},
        },
        "metrics": [{"name": DPD, "value": 0.01, "threshold": 0.10}],
        "tier": "OPERATIONAL",
        "sections": [],
        "alerts": [],
        "recommendations": [],
    }
    svg = _quiet(lambda: reporting_dashboard_to_svg(report))
    trend_block = svg[svg.index(">TREND<") : svg.index("EVENT TRIGGER")]
    assert ">Stable<" in trend_block and "slope: +0.0008/day" in trend_block


def test_control_a_measured_trend_keeps_its_slope_everywhere():
    """Previous window: the one metric breached (compliance 0); current window:
    clean (compliance 100). Over the default 7-day window that is (100 - 0) / 7
    per day, recomputed here."""
    store = _clean_store(previous_breaching=True)
    hs = _quiet(store.compute_health_score)
    expected = round((100.0 - 0.0) / 7.0, 4)
    assert hs.trend == "improving"
    assert hs.trend_slope == pytest.approx(expected)
    op = _quiet(
        lambda: ReportGenerator(store).generate_operational_report(
            output_format=OutputFormat.MARKDOWN, time_window=timedelta(days=7)
        )
    )
    assert f"(slope: {expected:+.4f}/day)" in op.content
    from vfairness.rendering.adapters_reporting import reporting_dashboard_to_svg

    svg = _quiet(lambda: reporting_dashboard_to_svg(op))
    assert f"slope: {expected:+.4f}/day" in svg and ">Improving<" in svg


# ===== OUT OF BATCH: privacy parameters no release can be checked against


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k_anonymity_threshold": float("nan")},
        {"k_anonymity_threshold": -1},
        {"k_anonymity_threshold": True},
        {"k_anonymity_threshold": "10"},
        {"noisy_threshold": float("nan")},
        {"dp_epsilon": float("inf")},
        {"dp_epsilon": 0.0},
        {"dp_epsilon": -1.0},
        {"dp_epsilon": float("nan")},
        {"dp_epsilon": None},
    ],
)
def test_an_unusable_privacy_parameter_is_refused_at_construction(kwargs):
    """BEFORE: k=nan published a group of 5 as 'exact', dp_epsilon=inf labelled
    an unnoised value 'noisy', dp_epsilon=0 raised ZeroDivisionError."""
    (name,) = kwargs
    with pytest.raises(ValueError, match=name):
        MetricsStore(MetricsStoreConfig(**kwargs))


def _sized_store(config=None):
    store = MetricsStore(config)
    rows = [
        {"timestamp": NOW - timedelta(hours=1), "metric": "m", "value": 0.30, "g": g, "n": n}
        for g, n in (("small", 5), ("mid", 30), ("big", 60))
    ]
    _quiet(lambda: store.ingest_dataframe(pd.DataFrame(rows), group_col="g", group_size_col="n"))
    return store


@pytest.mark.parametrize(
    "name, bad",
    [("k_anonymity_threshold", float("nan")), ("dp_epsilon", float("inf")), ("dp_epsilon", 0.0)],
)
def test_an_unusable_parameter_set_after_construction_is_refused_at_use(name, bad):
    store = _sized_store()
    setattr(store.config, name, bad)
    with pytest.raises(ValueError, match=name):
        _quiet(store.get_metrics)


def test_control_valid_parameters_release_by_group_size():
    m = _quiet(_sized_store().get_metrics).set_index("group")
    assert m.loc["small", "privacy_level"] == "suppressed" and math.isnan(m.loc["small", "value"])
    assert m.loc["mid", "privacy_level"] == "noisy"
    assert m.loc["big", "privacy_level"] == "exact"
    assert m.loc["big", "value"] == pytest.approx(0.30)
    # An infinite noisy band is a stricter policy a caller may choose.
    strict = _quiet(_sized_store(MetricsStoreConfig(noisy_threshold=float("inf"))).get_metrics)
    assert strict.set_index("group").loc["big", "privacy_level"] == "noisy"
    assert _quiet(_sized_store(MetricsStoreConfig(dp_epsilon=2.5)).get_metrics) is not None


# ===== OUT OF BATCH: ISO 'Z' string timestamps


def _iso_store():
    store = MetricsStore(MetricsStoreConfig(enable_privacy=False))
    now = datetime.now(timezone.utc)
    rows = [
        {
            "timestamp": (now - timedelta(hours=h + 1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "metric": "demographic_parity_difference",
            "value": 0.05,
            "alert": False,
        }
        for h in range(4)
    ]
    _quiet(lambda: store.ingest_dataframe(pd.DataFrame(rows), alert_col="alert"))
    return store


def test_an_iso_z_string_store_is_readable_by_every_reader():
    """BEFORE: window_now returned a naive now (getattr(str, 'tzinfo') is None),
    and compute_health_score, to_html and to_standalone_html raised TypeError
    'Invalid comparison between dtype=datetime64[us, UTC] and Timestamp'."""
    store = _iso_store()
    assert isinstance(store._records[0].timestamp, str)
    assert store.window_now().utcoffset() == timedelta(0)
    hs = _quiet(store.compute_health_score)
    assert hs.score == pytest.approx(100.0) and hs.n_metrics == 4
    pytest.importorskip("plotly")
    from vfairness.operations.reporting.dashboard import FairnessDashboard
    from vfairness.operations.reporting.interactive import InteractiveDashboard

    assert "<html" in _quiet(lambda: FairnessDashboard(store).to_html(tier="operational")).lower()
    assert "<html" in _quiet(lambda: InteractiveDashboard(store).to_standalone_html()).lower()


def test_control_a_naive_store_keeps_a_naive_now():
    store = _clean_store()
    assert store.window_now().tzinfo is None
    assert _quiet(store.compute_health_score).score == pytest.approx(100.0)
