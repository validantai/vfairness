"""Pins for eight operations units that were graded SEMI-PROVEN.

Pulse trace ingestion (``maybe_flatten_spans``) and seven reporting surfaces:
two dashboard views, the interactive server and its standalone file, the report
writer, and the two bulk ingestion routes of ``MetricsStore``. Each was judged
honest before, without a pin that had been sabotaged for that unit alone.

One was not honest when re-run on 2026-11-28 and was fixed:
``FairnessDashboard.create_subgroup_sunburst`` drew NaN wedges (every subgroup
mean withheld by the privacy gate) and a lone root disc (a store holding only
the overall reading) without a word on the figure. The earlier "renders for a
metric it does hold" test passed on exactly that: its store records no group
size, so every value it drew was withheld.
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from vfairness import MetricsStore
from vfairness.operations.pulse.traces import MalformedTraceExportWarning, maybe_flatten_spans

pytest.importorskip("plotly")

from vfairness.operations.reporting import interactive as interactive_module  # noqa: E402
from vfairness.operations.reporting.dashboard import FairnessDashboard  # noqa: E402
from vfairness.operations.reporting.interactive import InteractiveDashboard  # noqa: E402
from vfairness.operations.reporting.reports import ReportGenerator  # noqa: E402


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _store(rows, *, sized: bool = True) -> MetricsStore:
    """A store fed the ordinary tidy way; ``sized`` adds the group-size column
    the privacy gate needs before it releases a value."""
    frame = pd.DataFrame(rows)
    if sized:
        frame["n"] = 500
    store = MetricsStore()
    _quiet(
        store.ingest_dataframe,
        frame,
        group_col="group",
        alert_col="alert",
        group_size_col="n" if sized else None,
    )
    return store


NOW = datetime.now()
SUBGROUP_ROWS = [
    {
        "timestamp": NOW - timedelta(hours=1),
        "metric": "demographic_parity",
        "value": 0.30,
        "group": "gender_female",
        "alert": True,
    },
    {
        "timestamp": NOW - timedelta(hours=2),
        "metric": "demographic_parity",
        "value": 0.20,
        "group": "gender_female",
        "alert": True,
    },
    {
        "timestamp": NOW - timedelta(hours=3),
        "metric": "demographic_parity",
        "value": 0.10,
        "group": "gender_male",
        "alert": False,
    },
    {
        "timestamp": NOW - timedelta(hours=4),
        "metric": "demographic_parity",
        "value": 0.05,
        "group": "race_x",
        "alert": False,
    },
    {
        "timestamp": NOW - timedelta(hours=5),
        "metric": "demographic_parity",
        "value": 0.15,
        "group": "overall",
        "alert": False,
    },
]


# ---------------------------------------------------------------------------
# maybe_flatten_spans
# ---------------------------------------------------------------------------


def _span_export():
    """Four traces holding 1, 2, 3 and 4 tool spans, alternating groups A and B."""
    records = []
    for trace in range(4):
        for k in range(trace + 1):
            records.append(
                {
                    "trace_id": f"t{trace}",
                    "span_id": f"s{trace}-{k}",
                    "name": "tool.call",
                    "attributes": {
                        "tool.name": ["search", "calc"][k % 2],
                        "user.group": ["A", "B"][trace % 2],
                        "status": "ok",
                    },
                    "start_time": 1000 + 10 * trace + k,
                }
            )
    return records


def test_maybe_flatten_spans_measures_each_episode_of_an_intact_export():
    records = _span_export()
    diagnostics: dict = {}
    flat = maybe_flatten_spans(
        pd.DataFrame({"span": [json.dumps(r) for r in records]}), diagnostics
    )

    assert flat is not None
    by_trace = flat.set_index("trace_id")
    # Independently, from the records themselves.
    for trace in {r["trace_id"] for r in records}:
        spans = [r for r in records if r["trace_id"] == trace]
        assert by_trace.loc[trace, "steps"] == pytest.approx(len(spans))
        assert by_trace.loc[trace, "tool_calls"] == pytest.approx(len(spans))
        assert by_trace.loc[trace, "group"] == spans[0]["attributes"]["user.group"]
        assert by_trace.loc[trace, "timestamp"] == pytest.approx(
            min(r["start_time"] for r in spans)
        )
    assert diagnostics == {"malformedJsonCells": 0, "cellsScanned": len(records)}


def test_maybe_flatten_spans_discloses_a_truncated_export_it_cannot_read():
    """REFUSAL. maybe_flatten_spans on an export whose cells were cut short:
    None (pass-through), a MalformedTraceExportWarning, and a note that says the
    frame was NOT read as traces, never the silent None of a non-trace frame."""
    records = _span_export()
    cells = [json.dumps(r) if i % 3 else json.dumps(r)[:40] for i, r in enumerate(records)]
    diagnostics: dict = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flat = maybe_flatten_spans(pd.DataFrame({"span": cells}), diagnostics)

    n_bad = sum(1 for i in range(len(records)) if i % 3 == 0)
    assert flat is None
    assert diagnostics["malformedJsonCells"] == n_bad
    assert diagnostics["cellsScanned"] == len(records)
    assert "could NOT be read as a trace export" in diagnostics["note"]
    assert [w for w in caught if issubclass(w.category, MalformedTraceExportWarning)]


def test_maybe_flatten_spans_says_which_rows_a_partial_export_lost():
    """A single truncated cell still flattens, and the note says rows are missing
    rather than claiming the frame was not read."""
    records = _span_export()
    cells = [json.dumps(r) for r in records]
    cells[0] = cells[0][:40]
    diagnostics: dict = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flat = maybe_flatten_spans(pd.DataFrame({"span": cells}), diagnostics)

    assert flat is not None
    assert float(flat["steps"].sum()) == pytest.approx(len(records) - 1)
    assert diagnostics["malformedJsonCells"] == 1
    assert "still flattened" in diagnostics["note"]
    assert [w for w in caught if issubclass(w.category, MalformedTraceExportWarning)]


# ---------------------------------------------------------------------------
# FairnessDashboard.create_subgroup_sunburst
# ---------------------------------------------------------------------------


def test_create_subgroup_sunburst_draws_the_measured_subgroup_means():
    figure = _quiet(
        FairnessDashboard(_store(SUBGROUP_ROWS)).create_subgroup_sunburst, "demographic_parity"
    )
    trace = figure.data[0]
    drawn = dict(zip(trace.labels, trace.values))

    # Independently: the mean per subgroup, overall excluded, nested by prefix.
    assert drawn["gender_female"] == pytest.approx((0.30 + 0.20) / 2)
    assert drawn["gender_male"] == pytest.approx(0.10)
    assert drawn["race_x"] == pytest.approx(0.05)
    assert "overall" not in drawn
    parents = dict(zip(trace.labels, trace.parents))
    assert parents["gender_female"] == parents["gender_male"] == "gender"
    assert parents["race_x"] == "race"
    assert not figure.layout.annotations, figure.layout.annotations


def test_create_subgroup_sunburst_names_wedges_that_carry_no_value():
    """REFUSAL. create_subgroup_sunburst over a store with no group size, so the
    privacy gate withholds every subgroup mean. The wedges are NaN, and the
    figure must say so rather than present a drill-down nobody measured."""
    figure = _quiet(
        FairnessDashboard(_store(SUBGROUP_ROWS, sized=False)).create_subgroup_sunburst,
        "demographic_parity",
    )
    values = [v for label, v in zip(figure.data[0].labels, figure.data[0].values) if "_" in label]
    assert values and all(math.isnan(v) for v in values), "anti-vacuity: values were released"
    notes = " ".join(a.text for a in figure.layout.annotations)
    assert "3 of 3 subgroup(s) carry no released value" in notes, notes
    assert "not a measurement of zero" in notes


def test_create_subgroup_sunburst_says_there_is_no_subgroup_to_drill_into():
    """REFUSAL. Only the overall reading: no wedge to draw, and the reason is on
    the figure rather than a lone root disc under a drill-down title."""
    rows = [dict(SUBGROUP_ROWS[-1])]
    figure = _quiet(FairnessDashboard(_store(rows)).create_subgroup_sunburst, "demographic_parity")
    assert list(figure.data[0].labels) == ["Fairness"]
    notes = " ".join(a.text for a in figure.layout.annotations)
    assert "No subgroup record" in notes, notes


# ---------------------------------------------------------------------------
# FairnessDashboard.get_explanation
# ---------------------------------------------------------------------------


def _determined_rows(alert: bool, n: int = 6):
    return [
        {
            "timestamp": NOW - timedelta(hours=i),
            "metric": "demographic_parity",
            "value": 0.30 if alert else 0.02,
            "group": ["female", "male"][i % 2],
            "alert": alert,
        }
        for i in range(n)
    ]


def test_get_explanation_states_the_score_the_records_earn():
    """Every determined record compliant is 100/100 and every one breached is
    0/100 when compliance is the only component with evidence."""
    clean = _quiet(FairnessDashboard(_store(_determined_rows(False))).get_explanation)
    breached = _quiet(FairnessDashboard(_store(_determined_rows(True))).get_explanation)

    assert "health score is 100/100" in clean, clean
    assert "health score is 0/100" in breached, breached
    assert "covers metric compliance only" in clean


def test_get_explanation_refuses_a_score_for_an_empty_store():
    """REFUSAL. get_explanation with no records: no number, and a sentence that
    says the score certifies nothing."""
    explanation = _quiet(FairnessDashboard(MetricsStore()).get_explanation)
    assert "could not be computed" in explanation
    assert "certifies nothing" in explanation
    assert "/100" not in explanation


# ---------------------------------------------------------------------------
# InteractiveDashboard.run
# ---------------------------------------------------------------------------


class _Recorder:
    def __init__(self):
        self.calls: list = []

    def run(self, **kwargs):
        self.calls.append(kwargs)


def test_run_builds_the_app_once_and_forwards_every_argument(monkeypatch):
    store = _store(SUBGROUP_ROWS)
    dashboard = InteractiveDashboard(store, dashboard=FairnessDashboard(store))
    recorder = _Recorder()
    built: list = []

    def _build():
        built.append(1)
        return recorder

    monkeypatch.setattr(dashboard, "create_dash_app", _build)
    dashboard.run(port=8123, host="0.0.0.0", use_reloader=False)
    dashboard.run(port=8124)

    assert built == [1], "run built the app twice, or never"
    assert recorder.calls == [
        {
            "host": "0.0.0.0",
            "port": 8123,
            "debug": dashboard.config.dash_debug,
            "use_reloader": False,
        },
        {"host": "127.0.0.1", "port": 8124, "debug": dashboard.config.dash_debug},
    ]


def test_run_refuses_to_start_without_dash(monkeypatch):
    """REFUSAL. InteractiveDashboard.run with Dash unavailable raises the
    install hint, rather than returning as though a server had started."""
    store = _store(SUBGROUP_ROWS)
    dashboard = InteractiveDashboard(store, dashboard=FairnessDashboard(store))
    monkeypatch.setattr(interactive_module, "_DASH_AVAILABLE", False)
    with pytest.raises(ImportError, match="Dash is required"):
        dashboard.run(port=8125)


# ---------------------------------------------------------------------------
# InteractiveDashboard.save_html
# ---------------------------------------------------------------------------


def test_save_html_writes_the_measured_score_into_the_file(tmp_path):
    store = _store(_determined_rows(False))
    dashboard = InteractiveDashboard(store, dashboard=FairnessDashboard(store))
    with_panel = tmp_path / "with.html"
    without_panel = tmp_path / "without.html"

    assert _quiet(dashboard.save_html, str(with_panel)) == str(with_panel)
    _quiet(dashboard.save_html, str(without_panel), include_whatif=False)

    body = with_panel.read_text(encoding="utf-8")
    assert '<span class="health-badge">100/100</span>' in body
    assert body == _quiet(dashboard.to_standalone_html, include_whatif=True)
    assert without_panel.read_text(encoding="utf-8") == _quiet(
        dashboard.to_standalone_html, include_whatif=False
    )
    assert body != without_panel.read_text(encoding="utf-8"), "include_whatif was not forwarded"


def test_save_html_writes_not_assessed_for_an_empty_store(tmp_path):
    """REFUSAL. save_html over no records: the file carries the not-assessed
    badge and the sentence saying nothing is certified, not a score."""
    dashboard = InteractiveDashboard(MetricsStore(), dashboard=FairnessDashboard(MetricsStore()))
    destination = tmp_path / "empty.html"
    _quiet(dashboard.save_html, str(destination))
    body = destination.read_text(encoding="utf-8")
    assert '<span class="health-badge">not assessed</span>' in body
    assert "certifies nothing" in body


# ---------------------------------------------------------------------------
# GeneratedReport.save
# ---------------------------------------------------------------------------


def test_generated_report_save_writes_the_report_with_its_measured_score(tmp_path):
    store = _store(_determined_rows(True))
    report = _quiet(ReportGenerator(store, dashboard=FairnessDashboard(store)).generate)
    assert report.health_score.score == pytest.approx(0.0)

    destination = tmp_path / "report.html"
    report.save(str(destination))
    written = destination.read_text(encoding="utf-8")
    assert written == report.content
    assert "0/100" in written


def test_generated_report_save_carries_the_refusal_into_the_file(tmp_path):
    """REFUSAL. GeneratedReport.save of a report over no records: the file says
    the score could not be computed, as the report object does."""
    report = _quiet(
        ReportGenerator(MetricsStore(), dashboard=FairnessDashboard(MetricsStore())).generate
    )
    destination = tmp_path / "report.html"
    report.save(str(destination))
    written = destination.read_text(encoding="utf-8")
    assert written == report.content
    assert "could not be computed" in written
    assert "/100" not in written.split("could not be computed")[0][-200:]


# ---------------------------------------------------------------------------
# MetricsStore.ingest_from_detector and ingest_from_prioritizer
# ---------------------------------------------------------------------------


def test_ingest_from_detector_carries_a_refusal_and_a_measurement_through():
    """REFUSAL beside a measurement. MetricsStore.ingest_from_detector over a
    detector history holding one refused series (too short, NaN score, verdict
    None) and one real step change: both arrive as they are, in order."""
    from vfairness.operations.monitoring.drift import FairnessDriftDetector

    rng = np.random.default_rng(7)
    detector = FairnessDriftDetector()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refused = detector.detect_drift_multiscale(
            pd.Series([0.1, 0.2]), metric="demographic_parity"
        )
        measured = detector.detect_drift_multiscale(
            pd.Series(np.r_[rng.normal(0.10, 0.01, 60), rng.normal(0.50, 0.01, 60)]),
            metric="demographic_parity",
        )
    assert refused.drift_detected is None and measured.drift_detected is True

    store = MetricsStore()
    assert _quiet(store.ingest_from_detector, detector) == 2
    first, second = store._records  # noqa: SLF001
    assert first.alert is None and math.isnan(first.value)
    assert second.alert is True
    assert second.value == pytest.approx(measured.overall_drift_score)
    history = store.get_drift_history()
    assert history["drift_detected"].iloc[0] is None
    assert bool(history["drift_detected"].iloc[1]) is True


def test_ingest_from_prioritizer_keeps_an_unscored_alert_unscored():
    """REFUSAL beside a measurement. MetricsStore.ingest_from_prioritizer with
    one scored alert and one the prioritizer never scored: the unscored one is
    stored as NaN and UNSCORED, never as priority 0.0 / severity LOW."""

    class _Prioritizer:
        def get_alert_log(self):
            return [
                {
                    "timestamp": NOW,
                    "severity": "HIGH",
                    "priority_score": 7.5,
                    "metric_name": "demographic_parity",
                },
                {"timestamp": NOW, "metric_name": "equal_opportunity", "message": "not scored"},
            ]

    store = MetricsStore()
    assert _quiet(store.ingest_from_prioritizer, _Prioritizer()) == 2
    assert len(_quiet(store.get_alerts)) == 2
    mirrors = store._records  # noqa: SLF001
    severities = sorted(r.metadata.get("severity") for r in mirrors)
    assert severities == ["HIGH", "UNSCORED"], severities
    values = _quiet(store.get_metrics, apply_privacy=False)["value"].tolist()
    assert sorted(v for v in values if not math.isnan(v)) == pytest.approx([7.5])
    assert sum(1 for v in values if math.isnan(v)) == 1, values
