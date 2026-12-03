"""Shared scales and computed intervals on three charts.

1. The fairness bar chart scaled its bars to a 450 wide track while its template
   drew a 360 wide one, so a difference above 0.25 or a ratio above 0.8 ran past
   the track into the STATUS column. Every bar of one kind is now drawn on ONE
   scale that the adapter and the template share, the scale is printed under
   each row, and ``scale_from`` lets charts drawn side by side share it.
2. The same chart draws a metric's interval as a whisker when the report
   carries a COMPUTED one, and says "no interval computed" otherwise. Nothing
   here estimates an interval.
3. The group comparison draws each selection rate with its 95% Wilson interval
   from the group's row count, and no interval for a rate whose denominator is
   not the group size.
4. Intersectional heatmaps coloured each grid by its own largest rate, so the
   same colour meant different rates on two heatmaps of one report.
   ``scale_from`` gives them one colour scale, and the legend prints its ends.

Geometry is read from the data the adapter hands the template; words are read
from the rendered SVG, the artifact that leaves the building.
"""

from __future__ import annotations

import re

import pytest

pytest.importorskip("jinja2", reason="the SVG renderer needs jinja2")

from vfairness.rendering import adapters_fairness  # noqa: E402
from vfairness.rendering import adapters_feature_engineering as afe  # noqa: E402
from vfairness.rendering.engine import render_svg  # noqa: E402

TRACK = adapters_fairness._BAR_TRACK_W


def _report(metrics, ci=None, **extra):
    """A report two groups can compare, with the given metric values."""
    report = {
        "metrics": metrics,
        "group_stats": {
            "a": {"positive_rate": 0.5, "size": 100},
            "b": {"positive_rate": 0.3, "size": 80},
        },
        "data_info": {"valid_groups": ["a", "b"], "invalid_groups": []},
    }
    if ci is not None:
        report["metrics_with_ci"] = ci
    report.update(extra)
    return report


def _ci(low, high, level=0.95):
    return {"lower_bound": low, "upper_bound": high, "confidence_level": level}


@pytest.fixture
def captured(monkeypatch):
    """The data dict each adapter call hands its template, in call order."""
    calls = []
    for module in (adapters_fairness, afe):
        original = module.render_svg

        def _capture(name, data, _original=original):
            calls.append(data)
            return _original(name, data)

        monkeypatch.setattr(module, "render_svg", _capture)
    return calls


# 1. One scale per kind, shared with the template


def test_no_bar_or_threshold_runs_past_the_track(captured):
    report = _report({"demographic_parity_difference": 0.45, "demographic_parity_ratio": 0.95})
    svg = adapters_fairness.metrics_bar_chart_to_svg(report)
    data = captured[-1]
    assert data["bar_area_w"] == TRACK
    for bar in data["bars"]:
        assert bar["bar_w"] <= TRACK
        assert bar["threshold_x"] is None or bar["threshold_x"] <= TRACK
        # The value label ends before the STATUS column (track + 10).
        assert bar["label_x"] + 40 <= TRACK + 10, bar
    # The template draws the track the adapter scaled to.
    assert f'width="{TRACK}" height="22"' in svg


def test_rows_of_one_kind_compare_by_length(captured):
    report = _report(
        {
            "demographic_parity_difference": 0.1,
            "equal_opportunity_difference": 0.2,
            "demographic_parity_ratio": 0.9,
        }
    )
    svg = adapters_fairness.metrics_bar_chart_to_svg(report)
    bars = {b["label"]: b for b in captured[-1]["bars"]}
    small = bars[adapters_fairness._METRIC_LABELS["demographic_parity_difference"]]
    large = bars[adapters_fairness._METRIC_LABELS["equal_opportunity_difference"]]
    assert abs(large["bar_w"] - 2 * small["bar_w"]) <= 1
    assert small["scale_text"] == large["scale_text"] == "scale 0 to 0.25"
    ratio = bars[adapters_fairness._METRIC_LABELS["demographic_parity_ratio"]]
    assert ratio["scale_text"] == "scale 0 to 1.25"
    assert ">scale 0 to 0.25<" in svg and ">scale 0 to 1.25<" in svg


def test_the_value_label_moves_past_a_threshold_tick_that_would_cross_it(captured):
    # 0.70 against a 0.80 floor on a 0 to 1 scale: the tick sits where the
    # label would start, and it struck through "0.70" in the gallery.
    adapters_fairness.metrics_bar_chart_to_svg(
        _report({"disparate_impact": 0.70}, thresholds_used={"disparate_impact": 0.8})
    )
    bar = captured[-1]["bars"][0]
    assert bar["threshold_x"] == int(0.8 / 1.0 * TRACK)
    assert bar["label_x"] == bar["threshold_x"] + 6
    assert bar["label_x"] + 40 <= TRACK + 10


def test_scale_from_puts_two_charts_on_one_scale(captured):
    narrow = _report({"demographic_parity_difference": 0.1})
    wide = _report({"demographic_parity_difference": 0.6})
    adapters_fairness.metrics_bar_chart_to_svg(narrow)
    alone = captured[-1]["bars"][0]
    adapters_fairness.metrics_bar_chart_to_svg(narrow, scale_from=[narrow, wide])
    shared_narrow = captured[-1]["bars"][0]
    adapters_fairness.metrics_bar_chart_to_svg(wide, scale_from=[narrow, wide])
    shared_wide = captured[-1]["bars"][0]
    assert alone["scale_text"] == "scale 0 to 0.25"
    assert shared_narrow["scale_text"] == shared_wide["scale_text"] == "scale 0 to 0.75"
    assert shared_narrow["bar_w"] < alone["bar_w"]
    assert abs(shared_wide["bar_w"] - 6 * shared_narrow["bar_w"]) <= 6


def test_a_scale_is_never_smaller_than_its_own_chart_needs(captured):
    big = _report({"demographic_parity_difference": 0.6})
    small = _report({"demographic_parity_difference": 0.05})
    adapters_fairness.metrics_bar_chart_to_svg(big, scale_from=[small])
    bar = captured[-1]["bars"][0]
    assert bar["scale_text"] == "scale 0 to 0.75"
    assert bar["bar_w"] < TRACK


# 2. Computed intervals only


def test_a_computed_interval_is_drawn_and_named(captured):
    report = _report(
        {"demographic_parity_difference": 0.2},
        ci={"demographic_parity_difference": _ci(0.15, 0.26)},
    )
    svg = adapters_fairness.metrics_bar_chart_to_svg(report)
    bar = captured[-1]["bars"][0]
    scale_end = 0.5  # 0.26 x 1.15 needs more than 0.25
    assert bar["ci_low_x"] == int(0.15 / scale_end * TRACK)
    assert bar["ci_high_x"] == int(0.26 / scale_end * TRACK)
    assert bar["label_x"] == bar["ci_high_x"] + 8
    assert ">95% interval 0.150 to 0.260<" in svg
    assert ">Computed interval<" in svg


def test_no_interval_is_invented(captured):
    # No interval at all, and an interval with a missing bound.
    for ci in (None, {"demographic_parity_difference": {"lower_bound": 0.1}}):
        svg = adapters_fairness.metrics_bar_chart_to_svg(
            _report({"demographic_parity_difference": 0.2}, ci=ci)
        )
        bar = captured[-1]["bars"][0]
        assert bar["ci_low_x"] is None and bar["ci_high_x"] is None
        assert ">no interval computed<" in svg
        assert "Computed interval" not in svg
        assert "% interval" not in svg


def test_an_unlabelled_level_is_not_called_95(captured):
    svg = adapters_fairness.metrics_bar_chart_to_svg(
        _report(
            {"demographic_parity_difference": 0.2},
            confidence_intervals={"demographic_parity_difference": {"lower": 0.1, "upper": 0.3}},
        )
    )
    assert ">interval 0.100 to 0.300<" in svg
    assert "95%" not in svg


def test_a_signed_difference_is_drawn_at_its_size(captured):
    adapters_fairness.metrics_bar_chart_to_svg(
        _report(
            {"demographic_parity_difference": -0.12},
            ci={"demographic_parity_difference": _ci(-0.15, -0.09)},
        )
    )
    bar = captured[-1]["bars"][0]
    assert bar["ci_low_x"] == int(0.09 / 0.25 * TRACK)
    assert bar["ci_high_x"] == int(0.15 / 0.25 * TRACK)
    assert bar["bar_w"] == int(0.12 / 0.25 * TRACK)


def test_no_interval_on_a_row_that_could_not_be_checked(captured):
    report = _report(
        {"demographic_parity_difference": 0.2},
        ci={"demographic_parity_difference": _ci(0.15, 0.26)},
    )
    report["data_info"] = {"valid_groups": ["a"], "invalid_groups": ["b"]}
    report["assessment"] = {"assessable": False}
    svg = adapters_fairness.metrics_bar_chart_to_svg(report)
    bar = captured[-1]["bars"][0]
    assert bar["state"] == adapters_fairness.COULD_NOT_CHECK
    assert bar["ci_low_x"] is None and bar["interval_text"] is None
    assert "Computed interval" not in svg


def test_the_template_still_renders_data_without_the_new_fields():
    """A caller that renders the template with its own data, as the generic
    render endpoint does, gets the old 360 track and no whisker."""
    svg = render_svg(
        "metrics_bar_chart",
        {
            "title": "t",
            "subtitle": "s",
            "bars": [
                {
                    "label": "Demo. Parity",
                    "bar_w": 100,
                    "display_value": "0.100",
                    "threshold_x": 50,
                    "color": "#dc2626",
                    "status": "FAIL",
                    "status_bg": "#fee2e2",
                    "status_color": "#dc2626",
                    "status_icon": "x",
                }
            ],
            "n_passed": 0,
            "n_total": 1,
            "n_unknown": 0,
        },
    )
    assert 'width="360" height="22"' in svg
    assert "Computed interval" not in svg and "scale 0 to" not in svg


# 3. Wilson intervals on selection rates


def test_wilson_interval_matches_the_formula():
    low, high = adapters_fairness._wilson_interval(0.5, 100)
    assert low == pytest.approx(0.4038, abs=1e-4)
    assert high == pytest.approx(0.5962, abs=1e-4)
    low, high = adapters_fairness._wilson_interval(0.0, 20)
    assert low == 0.0 and high == pytest.approx(0.1611, abs=1e-4)


def test_selection_rates_carry_their_wilson_interval(captured):
    svg = adapters_fairness.group_comparison_to_svg(_report({}), metric="positive_rate")
    bars = {b["group"]: b for b in captured[-1]["bars"]}
    expected = adapters_fairness._wilson_interval(0.5, 100)
    assert (bars["a"]["ci_low"], bars["a"]["ci_high"]) == expected
    assert "95% Wilson interval" in svg


@pytest.mark.parametrize(
    "stats, metric, task",
    [
        ({"tpr": 0.7, "size": 100}, "tpr", "classification"),
        ({"positive_rate": 0.5}, "positive_rate", "classification"),
        ({"positive_rate": 0.5, "size": 0}, "positive_rate", "classification"),
        ({"mean_prediction": 0.5, "size": 100}, "positive_rate", "regression"),
    ],
    ids=["rate-over-positives", "no-count", "empty-group", "regression"],
)
def test_no_wilson_interval_without_its_denominator(captured, stats, metric, task):
    report = _report({})
    report["group_stats"] = {"a": dict(stats), "b": dict(stats)}
    report["task_type"] = task
    svg = adapters_fairness.group_comparison_to_svg(report, metric=metric)
    assert all(b["ci_low"] is None and b["ci_high"] is None for b in captured[-1]["bars"])
    assert "Wilson" not in svg


# 4. One colour scale across intersectional heatmaps


def _grid(values):
    return {
        "matrix": {"F": {"x": values[0], "y": values[1]}, "M": {"x": values[2], "y": values[3]}},
        "x_attr": "region",
        "y_attr": "sex",
        "counts": {"F": {"x": 40, "y": 50}, "M": {"x": 60, "y": 30}},
    }


def test_heatmaps_share_one_colour_scale(captured):
    low = _grid([0.2, 0.3, 0.25, 0.1])
    high = _grid([0.6, 0.1, 0.2, 0.15])
    alone_svg = afe.intersectional_analysis_to_svg(low, "sex x region")
    alone = captured[-1]
    shared_svg = afe.intersectional_analysis_to_svg(low, "sex x region", scale_from=[low, high])
    shared = captured[-1]
    assert alone["color_max"] == 0.3 and alone["n_scale_shared"] == 0
    assert shared["color_max"] == 0.6 and shared["n_scale_shared"] == 1
    # The same 0.25 cell: top of its own scale, the low half of the shared one.
    cell_alone = alone["rows"][1]["cells"][0]
    cell_shared = shared["rows"][1]["cells"][0]
    assert cell_alone["bg"] == afe._intersect_cell_style(0.25, 0.3)[0]
    assert cell_shared["bg"] == afe._intersect_cell_style(0.25, 0.6)[0]
    assert cell_alone["bg"] != cell_shared["bg"]
    assert ">High 0.30<" in alone_svg and "Scale shared" not in alone_svg
    assert ">High 0.60<" in shared_svg
    assert "Scale shared with 1 other heatmap:" in shared_svg


def test_a_heatmap_scale_is_never_smaller_than_its_own_cells(captured):
    afe.intersectional_analysis_to_svg(
        _grid([0.9, 0.1, 0.2, 0.3]), "f", scale_from=[_grid([0.1, 0.1, 0.1, 0.2])]
    )
    assert captured[-1]["color_max"] == 0.9


def test_a_heatmap_without_a_measured_cell_prints_no_scale(captured):
    empty = {"matrix": {"F": {"x": None}}, "x_attr": "a", "y_attr": "b"}
    svg = afe.intersectional_analysis_to_svg(empty, "f", scale_from=[_grid([0.2, 0.3, 0.25, 0.1])])
    assert captured[-1]["color_max"] is None
    assert not re.search(r">High [0-9]", svg)
    assert "Scale shared" not in svg
