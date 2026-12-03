"""The fairness bar chart draws the caller's verdict, never a second grade.

The badge graded each metric's point value against the library's default
threshold. A caller that decides by another rule (an assessment's metric plan
grades the interval against its own bound, and calls a metric inconclusive
when a group is below its minimum size) then showed two answers for one
number: on the COMPAS sample every bar read FAIL beside five inconclusive
verdicts in the report it sat in (Report Builder review, 31 Oct 2026).

With ``verdicts`` the badge shows the caller's decision and the dashed line
the caller's bound; a metric the verdicts leave out is not graded. Without
``verdicts`` the chart grades as before and its subtitle says it graded the
single value.

Words are read from the rendered SVG, the artifact that leaves the building;
geometry from the data the adapter hands its template.
"""

from __future__ import annotations

import json
import re

import pytest

pytest.importorskip("jinja2", reason="the SVG renderer needs jinja2")

from vfairness.rendering import adapters_fairness  # noqa: E402


def _report(metrics):
    """A report two groups can compare, with the given metric values."""
    return {
        "metrics": metrics,
        "group_stats": {
            "a": {"positive_rate": 0.5, "size": 100},
            "b": {"positive_rate": 0.3, "size": 80},
        },
        "data_info": {"valid_groups": ["a", "b"], "invalid_groups": []},
    }


def _badges(svg: str) -> list:
    """The STATUS column, one badge per row (the tiles above use other sizes)."""
    return re.findall(
        r'text-anchor="middle" font-size="9" font-weight="600" fill="[^"]+">([✓✗·?] [A-Z ]+)<', svg
    )


def _explanation(svg: str) -> dict:
    m = re.search(r'vfairness-explanation"><!\[CDATA\[(.*?)\]\]>', svg, re.S)
    assert m, "the rendered SVG carries no explanation metadata"
    return json.loads(m.group(1))


@pytest.fixture
def captured(monkeypatch):
    """The data dict each adapter call hands its template, in call order."""
    calls = []
    original = adapters_fairness.render_svg

    def _capture(name, data):
        calls.append(data)
        return original(name, data)

    monkeypatch.setattr(adapters_fairness, "render_svg", _capture)
    return calls


COMPAS_LIKE = {"demographic_parity_difference": 0.455, "equal_opportunity_difference": 0.606}


# 1. The badge is the caller's verdict


def test_inconclusive_verdicts_replace_the_point_grade():
    report = _report(COMPAS_LIKE)
    # Control: without verdicts both values are far past the default threshold.
    assert _badges(adapters_fairness.metrics_bar_chart_to_svg(report)) == ["✗ FAIL", "✗ FAIL"]

    verdicts = {
        "demographic_parity_difference": {
            "status": "inconclusive",
            "reason": "Native American (n = 11)",
            "bound": 0.1,
        },
        "equal_opportunity_difference": "inconclusive",
    }
    svg = adapters_fairness.metrics_bar_chart_to_svg(report, verdicts=verdicts)
    assert _badges(svg) == ["? INCONCLUSIVE", "? INCONCLUSIVE"]
    assert "FAIL" not in "".join(_badges(svg))
    # No fraction to show: the PASSED and FAIR RATE tiles are left out, not zeroed.
    assert ">PASSED<" not in svg and ">FAIR RATE<" not in svg
    assert ">INCONCLUSIVE<" in svg and ">2 metric(s)<" in svg
    assert "NOT ASSESSABLE" not in svg
    meta = _explanation(svg)
    assert meta["finding"] == "No fairness metric was decided: 2 inconclusive."
    assert meta["severity"] == "medium"
    assert "verdict supplied" in meta["howToRead"]
    # Wide enough for the word, on every row.
    assert svg.count('width="94" height="22"') == 2


def test_mixed_verdicts_count_only_decided_metrics(captured):
    report = _report({**COMPAS_LIKE, "predictive_parity_difference": 0.02})
    verdicts = {
        "demographic_parity_difference": "fail",
        "equal_opportunity_difference": "inconclusive",
        "predictive_parity_difference": "pass",
    }
    svg = adapters_fairness.metrics_bar_chart_to_svg(report, verdicts=verdicts)
    assert _badges(svg) == ["✗ FAIL", "? INCONCLUSIVE", "✓ FAIR"]
    data = captured[-1]
    assert (data["n_passed"], data["n_total"], data["n_inconclusive"], data["n_unknown"]) == (
        1,
        2,
        1,
        0,
    )
    assert ">1 / 2<" in svg
    meta = _explanation(svg)
    assert meta["finding"] == "1 of 2 decided fairness metric(s) passed; 1 inconclusive."
    assert meta["severity"] == "medium"


def test_a_failing_verdict_is_shown_although_the_point_value_would_pass():
    report = _report({"demographic_parity_difference": 0.08})
    assert _badges(adapters_fairness.metrics_bar_chart_to_svg(report)) == ["✓ FAIR"]
    svg = adapters_fairness.metrics_bar_chart_to_svg(
        report, verdicts={"demographic_parity_difference": {"status": "fail", "bound": 0.05}}
    )
    assert _badges(svg) == ["✗ FAIL"]


def test_the_dashed_line_marks_the_callers_bound(captured):
    report = _report({"demographic_parity_difference": 0.3})
    adapters_fairness.metrics_bar_chart_to_svg(report)
    default_x = captured[-1]["bars"][0]["threshold_x"]
    adapters_fairness.metrics_bar_chart_to_svg(
        report, verdicts={"demographic_parity_difference": {"status": "fail", "bound": 0.2}}
    )
    bound_x = captured[-1]["bars"][0]["threshold_x"]
    # Same row scale, so the line sits twice as far along for a bound twice as large.
    assert default_x is not None and bound_x is not None
    assert abs(bound_x - 2 * default_x) <= 1


# 2. Nothing is graded that the caller did not decide


def test_a_metric_without_a_verdict_is_not_graded(captured):
    report = _report(COMPAS_LIKE)
    svg = adapters_fairness.metrics_bar_chart_to_svg(
        report, verdicts={"demographic_parity_difference": "inconclusive"}
    )
    assert _badges(svg) == ["? INCONCLUSIVE", "· NO DATA"]
    bar = captured[-1]["bars"][1]
    assert bar["state"] == adapters_fairness.COULD_NOT_CHECK
    assert "no verdict from the caller" in bar["reason"]
    assert bar["threshold_x"] is None


@pytest.mark.parametrize("status", ["not_run", "maybe", None, ""])
def test_an_unknown_status_grades_nothing(captured, status):
    report = _report({"demographic_parity_difference": 0.455})
    svg = adapters_fairness.metrics_bar_chart_to_svg(
        report, verdicts={"demographic_parity_difference": {"status": status}}
    )
    assert _badges(svg) == ["· NO DATA"]
    assert captured[-1]["bars"][0]["state"] == adapters_fairness.COULD_NOT_CHECK


def test_an_empty_verdicts_dict_grades_nothing():
    svg = adapters_fairness.metrics_bar_chart_to_svg(_report(COMPAS_LIKE), verdicts={})
    assert _badges(svg) == ["· NO DATA", "· NO DATA"]
    assert "NOT ASSESSABLE" in svg


# 3. Without verdicts the chart grades as before, and says how


def test_without_verdicts_the_subtitle_names_the_single_value(captured):
    svg = adapters_fairness.metrics_bar_chart_to_svg(_report(COMPAS_LIKE))
    assert "Badges grade the single value against the dashed threshold, not its interval." in svg
    meta = _explanation(svg)
    assert (
        meta["howToRead"]
        == "Bars that stay under the dashed threshold pass; bars that exceed it fail."
    )
    assert meta["finding"] == "0 of 2 checked fairness metric(s) passed."
    data = captured[-1]
    assert data["n_inconclusive"] == 0 and data["verdicts_supplied"] is False
    # The status badge keeps its width when nothing is inconclusive.
    assert 'width="80" height="22"' in svg and 'width="94" height="22"' not in svg
