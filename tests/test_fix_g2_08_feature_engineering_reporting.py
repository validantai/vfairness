"""G2-08 fix wave: what the second examiner proved in feature engineering,
its visualization and operations.reporting (2026-12-01).

Each pin names the finding it holds and carries a healthy control, so a fix
that refused everything would fail here as surely as the defect does.

1. FeatureAnalysisReport: a screen of zero feature/attribute pairs read as
   clean (risk_summary not_assessed 0, "No significant proxy variables
   detected.") while proxy_screen_complete was False.
2. plot_proxy_risk_chart / plot_risk_distribution read only the rows of the
   list, so on their own docstring call (analyze_proxies output) the ungraded
   pairs held in ungraded_screens vanished, and a screen that measured nothing
   said "No proxy variables to plot".
3. plot_feature_correlation_matrix drew an unmeasured cell as a blank the
   colour of a measured r = 0, with no label and no warning.
4. compute_signed_test_log and generate_threshold_breach_report passed a
   value against a bound no value of the metric can breach.
5. create_analysis_dashboard: the R-04 ungraded_screens loop, pinned.
6. Loose ends in confirmed units: ProxyScreenFindings.complete, strict JSON
   from TransformationResult.to_dict, the interactive display floor, the
   ReweightingTransformer record, ProxyChainResult.to_dict's pair list.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vfairness.operations.reporting.compliance import compute_signed_test_log  # noqa: E402
from vfairness.operations.reporting.interactive import (  # noqa: E402
    InteractiveConfig,
    InteractiveDashboard,
)
from vfairness.operations.reporting.reports import OutputFormat, ReportGenerator  # noqa: E402
from vfairness.operations.reporting.store import MetricsStore  # noqa: E402
from vfairness.preprocessing.feature_engineering import visualization as V  # noqa: E402
from vfairness.preprocessing.feature_engineering.analyzer import (  # noqa: E402
    FeatureEngineeringAnalyzer,
    ProxyScreenFindings,
)
from vfairness.preprocessing.feature_engineering.correlation import (  # noqa: E402
    ProxyRiskLevel,
    ProxyScreenResult,
    ProxyType,
    ProxyVariableResult,
    find_proxy_chains,
)
from vfairness.preprocessing.feature_engineering.transformers import (  # noqa: E402
    ReweightingTransformer,
    TransformationResult,
)

N = 300


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _caught(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(x.message) for x in w]


def _frame(seed: int = 0, n: int = N) -> pd.DataFrame:
    """race x/y; income a proxy for it; f2 noise."""
    rng = np.random.default_rng(seed)
    race = rng.choice(["x", "y"], n)
    return pd.DataFrame(
        {
            "race": race,
            "income": (race == "x") * 2.0 + rng.normal(0, 1, n),
            "f2": rng.normal(0, 1, n),
        }
    )


def _texts(obj) -> list:
    fig = obj.figure if hasattr(obj, "figure") else obj
    out = []
    for a in fig.axes:
        out += [t.get_text() for t in a.texts] + [a.get_title(), a.get_xlabel()]
        out += [t.get_text() for t in a.get_yticklabels()]
        if a.get_legend():
            out += [t.get_text() for t in a.get_legend().get_texts()]
    return [s.replace("\n", " ") for s in out if s]


def _strict(d) -> str:
    return json.dumps(d, allow_nan=False, default=str)


def _row(feature: str, corr: float, level=ProxyRiskLevel.HIGH) -> ProxyVariableResult:
    return ProxyVariableResult(
        feature=feature,
        protected_attribute="race",
        correlation=corr,
        correlation_type="pearson",
        risk_level=level,
        proxy_type=list(ProxyType)[0],
    )


# 1. FeatureAnalysisReport: a zero-pair screen is not a clean one


@pytest.mark.parametrize("columns", [[], ["race"]])
def test_a_zero_pair_screen_is_not_assessed_in_every_text_a_reader_gets(columns):
    report, said = _caught(
        lambda: FeatureEngineeringAnalyzer(
            _frame(), ["race"], feature_columns=columns
        ).full_analysis()
    )

    assert report.proxy_screen_complete is False
    assert report.not_screened_reason is not None
    summary = report.risk_summary
    assert summary["not_assessed"] == 1
    assert all(summary[level.value] == 0 for level in ProxyRiskLevel)
    assert "No significant proxy variables detected." not in report.summary
    assert "NOTHING SCREENED" in report.summary
    assert "No all-clear can be given" in report.summary
    assert report.recommendations[0]["priority"] == "NOT_ASSESSED"
    assert report.not_screened_reason in report.recommendations[0]["rationale"]
    d = report.to_dict()
    _strict(d)
    assert d["recommendations"][0]["correlation"] is None
    assert any("0 feature/attribute pair(s)" in m for m in said)


def test_a_zero_pair_screen_whose_pairs_are_already_named_is_not_counted_twice():
    # Only string candidates: the constructor drops them as non-numeric, which
    # leaves zero pairs AND names each dropped pair in screens_not_run.
    df = _frame().assign(zip=lambda d: np.where(d["race"] == "x", "48201", "90210"))
    df = df[["race", "zip"]]
    report, _ = _caught(lambda: FeatureEngineeringAnalyzer(df, ["race"]).full_analysis())

    assert report.not_screened_reason is not None
    assert [e["feature"] for e in report.screens_not_run if e["feature"] == "zip"] == ["zip"]
    assert report.risk_summary["not_assessed"] == len(report.screens_not_run)
    first = [ln for ln in report.summary.splitlines() if ln.startswith("COULD NOT CHECK")]
    assert first == [
        f"COULD NOT CHECK: {len(report.screens_not_run)} proxy screen(s) produced no measurement."
    ]


def test_control_a_complete_screen_still_grades_the_proxy_and_reads_clean_elsewhere():
    df = _frame()
    report, _ = _caught(lambda: FeatureEngineeringAnalyzer(df, ["race"]).full_analysis())

    assert report.proxy_screen_complete is True
    assert report.risk_summary["not_assessed"] == 0
    income = next(p for p in report.proxy_variables if p.feature == "income")
    # Recomputed: for a two-level attribute eta is the absolute point-biserial r.
    expected = abs(np.corrcoef(df["income"], (df["race"] == "x").astype(float))[0, 1])
    assert income.correlation == pytest.approx(expected, abs=1e-9)
    assert report.risk_summary[income.risk_level.value] >= 1
    assert "COULD NOT CHECK" not in report.summary
    assert all(r["priority"] != "NOT_ASSESSED" for r in report.recommendations)


# 2. The risk chart and the risk pie read the coverage the list carries


def _partial_screen():
    """analyze_proxies over one proxy and one constant feature."""
    findings, _ = _caught(
        lambda: FeatureEngineeringAnalyzer(_frame().assign(flat=5.0), ["race"]).analyze_proxies()
    )
    assert [p.feature for p in findings] == ["income"]
    assert [p.feature for p in findings.ungraded_screens] == ["flat"]
    return findings


def _constant_attribute_screen():
    findings, _ = _caught(
        lambda: FeatureEngineeringAnalyzer(_frame().assign(race="x"), ["race"]).analyze_proxies()
    )
    assert len(findings) == 0 and len(findings.ungraded_screens) == 2
    return findings


def _zero_pair_screen():
    findings, _ = _caught(
        lambda: FeatureEngineeringAnalyzer(_frame(), ["race"], feature_columns=[]).analyze_proxies()
    )
    assert len(findings) == 0 and findings.not_screened_reason is not None
    return findings


def test_the_risk_chart_draws_the_ungraded_pairs_the_analyzer_holds_outside_the_list():
    findings = _partial_screen()
    ax, said = _caught(lambda: V.plot_proxy_risk_chart(findings))

    labels = [t.get_text().replace("\n", " ") for t in ax.get_yticklabels()]
    assert labels == ["income (race)", "flat (race)"]
    widths = [b.get_width() for b in ax.patches if hasattr(b, "get_width")][:2]
    assert widths[0] == pytest.approx(abs(findings[0].correlation))
    assert math.isnan(widths[1])
    assert "not measured" in _texts(ax)
    assert any("only 1 of 2 proxy row(s)" in m for m in said)


def test_the_risk_chart_draws_a_screen_that_graded_nothing_as_not_measured_rows():
    findings = _constant_attribute_screen()
    ax, said = _caught(lambda: V.plot_proxy_risk_chart(findings))

    assert ax is not None
    assert _texts(ax).count("not measured") == 2
    assert all(math.isnan(b.get_width()) for b in ax.patches[:2])
    assert not any("No proxy variables to plot" in m for m in said)


@pytest.mark.parametrize("fn", ["plot_proxy_risk_chart", "plot_risk_distribution"])
def test_a_screen_that_measured_nothing_says_so_instead_of_none_found(fn):
    findings = _zero_pair_screen()
    out, said = _caught(lambda: getattr(V, fn)(findings))

    assert out is None
    assert any("COULD NOT CHECK" in m and "examined no feature/attribute pair" in m for m in said)
    assert not any(m == "No proxy variables to plot" for m in said)

    unscreened = ProxyScreenFindings(
        [], screens_not_run=[{"protected_attribute": "race", "feature": "zip", "reason": "x"}]
    )
    out, said = _caught(lambda: getattr(V, fn)(unscreened))
    assert out is None
    assert any("COULD NOT CHECK" in m and "1 screen(s) did not run" in m for m in said)


def test_the_risk_chart_names_pairs_never_screened_under_the_axis():
    findings = ProxyScreenFindings(
        [_row("income", 0.7)],
        screens_not_run=[
            {"protected_attribute": "race", "feature": "zip", "reason": "high cardinality"},
            {"protected_attribute": "race", "feature": "name", "reason": "high cardinality"},
        ],
    )
    ax, said = _caught(lambda: V.plot_proxy_risk_chart(findings))

    assert "2 pair(s) NOT SCREENED" in ax.get_xlabel()
    assert any("2 pair(s) NOT SCREENED" in m for m in said)


@pytest.mark.parametrize("fn", ["plot_proxy_risk_chart", "plot_risk_distribution"])
def test_control_a_complete_screen_draws_with_no_caveat_and_empty_stays_none_found(fn):
    findings, _ = _caught(lambda: FeatureEngineeringAnalyzer(_frame(), ["race"]).analyze_proxies())
    assert findings.complete is True and len(findings) == 1
    ax, said = _caught(lambda: getattr(V, fn)(findings))

    texts = " ".join(_texts(ax))
    assert "not measured" not in texts and "NOT_ASSESSED" not in texts
    assert "NOT SCREENED" not in texts
    assert said == []

    # A complete screen that found nothing, and a plain empty list, still read
    # "none found": that is a finding there.
    for empty in (ProxyScreenFindings([]), []):
        out, said = _caught(lambda: getattr(V, fn)(empty))
        assert out is None and said == ["No proxy variables to plot"]


def test_the_risk_pie_counts_ungraded_and_unscreened_pairs_into_not_assessed():
    findings = _partial_screen()
    ax, said = _caught(lambda: V.plot_risk_distribution(findings))
    texts = _texts(ax)
    band = findings[0].risk_level.value.upper()
    assert f"{band} (1)" in texts and "NOT_ASSESSED (1)" in texts
    assert texts.count("50.0%") == 2
    assert "2 features 1 graded" in texts
    assert any("only 1 of 2" in m for m in said)

    ax, _ = _caught(lambda: V.plot_risk_distribution(_constant_attribute_screen()))
    assert "NOT_ASSESSED (2)" in _texts(ax) and "100.0%" in _texts(ax)

    mixed = ProxyScreenFindings(
        [_row("income", 0.7)],
        screens_not_run=[{"protected_attribute": "race", "feature": "zip", "reason": "r"}],
        ungraded_screens=[_row("flat", float("nan"), ProxyRiskLevel.NEGLIGIBLE)],
    )
    ax, _ = _caught(lambda: V.plot_risk_distribution(mixed))
    assert "NOT_ASSESSED (2)" in _texts(ax) and "HIGH (1)" in _texts(ax)


# 3. plot_feature_correlation_matrix labels what it could not measure


def _cell_mean(ax, i: int, j: int) -> float:
    """Mean RGB intensity over the inner half of heatmap cell (row i, column j)."""
    fig = ax.figure
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(float)
    h = img.shape[0]
    x0, y0 = ax.transData.transform((j + 0.25, i + 0.25))
    x1, y1 = ax.transData.transform((j + 0.75, i + 0.75))
    xs = slice(int(min(x0, x1)), int(max(x0, x1)))
    ys = slice(int(h - max(y0, y1)), int(h - min(y0, y1)))
    return float(img[ys, xs].mean())


def test_an_unmeasured_matrix_cell_is_labelled_and_not_the_colour_of_a_zero():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(0, 1, 200), "b": rng.normal(0, 1, 200), "c": 1.0})
    # Counted independently: the constant column has no correlation with anything,
    # itself included, so its row and its column are unmeasured.
    expected = 2 * 3 - 1
    ax, said = _caught(lambda: V.plot_feature_correlation_matrix(df))

    assert f"{expected} of 9 cell(s) NOT MEASURED" in ax.get_xlabel()
    assert any("plot_feature_correlation_matrix: only 4 of 9" in m for m in said), said
    # The measured a-b cell is near r = 0 (pale); the unmeasured a-c cell must
    # not look like it.
    r_ab = df["a"].corr(df["b"])
    assert abs(r_ab) < 0.15
    assert _cell_mean(ax, 0, 1) - _cell_mean(ax, 0, 2) > 20


@pytest.mark.parametrize("style", ["academic", "dark"])
def test_the_unmeasured_hatch_survives_another_plots_style(style):
    """The hatch must not inherit its colour from whatever plot ran before.

    Found on the G2 integration branch: run after the G2-03 chart tests, the pin
    above went red (mean RGB 243.0 against 231.7) because the evaluation charts set
    rcParams["patch.edgecolor"] to #adb5bd and the hatch followed it. The style is
    applied inside rc_context so this test does not leak it either.
    """
    from vfairness.evaluation.vfairness_metrics import visualization as VZ

    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(0, 1, 200), "b": rng.normal(0, 1, 200), "c": 1.0})
    with matplotlib.rc_context():
        VZ._setup_matplotlib_style(style)
        assert matplotlib.rcParams["patch.edgecolor"] != "black"  # the style did take hold
        ax, _ = _caught(lambda: V.plot_feature_correlation_matrix(df))
        assert "5 of 9 cell(s) NOT MEASURED" in ax.get_xlabel()
        if style == "academic":
            # Light background: the measured near-zero cell is pale, the hatch dark.
            assert _cell_mean(ax, 0, 1) - _cell_mean(ax, 0, 2) > 20
        else:
            # Whatever the background, the blank cell must differ from the measured one.
            assert abs(_cell_mean(ax, 0, 1) - _cell_mean(ax, 0, 2)) > 20


def test_a_matrix_with_no_rows_says_every_cell_is_unmeasured():
    df = pd.DataFrame({"a": [], "b": []}, dtype=float)
    ax, said = _caught(lambda: V.plot_feature_correlation_matrix(df))
    assert "4 of 4 cell(s) NOT MEASURED" in ax.get_xlabel()
    assert any("only 0 of 4" in m for m in said)


def test_control_a_fully_measured_matrix_carries_no_coverage_line():
    rng = np.random.default_rng(4)
    a = rng.normal(0, 1, 200)
    df = pd.DataFrame({"a": a, "b": a * 0.5 + rng.normal(0, 1, 200), "c": rng.normal(0, 1, 200)})
    ax, said = _caught(lambda: V.plot_feature_correlation_matrix(df))

    assert ax.get_xlabel() == "Features"
    assert not any("plot_feature_correlation_matrix" in m for m in said)
    assert ax.patch.get_hatch() is None
    drawn = np.ma.filled(ax.collections[0].get_array(), np.nan).reshape(3, 3)
    assert drawn[0, 1] == pytest.approx(df["a"].corr(df["b"]), abs=1e-9)


# 4. A bound no value can breach is could-not-check, not a pass


@pytest.mark.parametrize("threshold", [1.0, 1.5, 5.0])
def test_a_signed_test_log_does_not_seal_a_pass_against_an_unbreachable_bound(threshold):
    row = {"name": "demographic_parity_difference", "value": 0.9, "threshold": threshold}
    log = compute_signed_test_log({"metrics": [row]}, "h", "0.3")
    snap = log["metrics_snapshot"][0]
    assert snap["passed"] is None
    assert snap["verdict_basis"] == "unassessed"
    assert "no result can exceed it" in snap["verdict_note"]
    s = log["test_results_summary"]
    assert (s["passed"], s["failed"], s["not_assessed"], s["overall_pass"]) == (0, 0, 1, None)
    _strict(log)

    reported = dict(row, value=0.05, passed=True)
    snap = compute_signed_test_log({"metrics": [reported]}, "h", "0.3")["metrics_snapshot"][0]
    assert snap["passed"] is None and "checked nothing" in snap["verdict_note"]


@pytest.mark.parametrize(
    "row, passed",
    [
        ({"name": "demographic_parity_difference", "value": 0.9, "threshold": 0.95}, True),
        ({"name": "demographic_parity_difference", "value": 0.9, "threshold": 0.1}, False),
        ({"name": "disparate_impact_ratio", "value": 0.9, "threshold": 0.8}, True),
        ({"name": "disparate_impact_ratio", "value": 0.7, "threshold": 0.8}, False),
        (
            {
                "name": "demographic_parity_difference",
                "value": 0.05,
                "threshold": 0.1,
                "passed": True,
            },
            True,
        ),
    ],
)
def test_control_a_breachable_bound_is_still_graded(row, passed):
    snap = compute_signed_test_log({"metrics": [row]}, "h", "0.3")["metrics_snapshot"][0]
    assert snap["passed"] is passed


@pytest.mark.parametrize("threshold", [1.0, 1.5, 5.0])
def test_a_breach_report_against_an_unbreachable_bound_is_could_not_check(threshold):
    gen = ReportGenerator(MetricsStore())
    rep, _ = _caught(
        lambda: gen.generate_threshold_breach_report(
            "demographic_parity_difference", 0.9, threshold
        )
    )
    page = "\n".join(s["content"] for s in rep.sections) + "\n".join(rep.recommendations)
    assert rep.title == "Threshold Check Report: COULD NOT CHECK"
    assert "within its threshold" not in page
    assert "no result can exceed it" in page

    js, _ = _caught(
        lambda: gen.generate_threshold_breach_report(
            "demographic_parity_difference", 0.9, threshold, output_format=OutputFormat.JSON
        )
    )
    d = json.loads(js.content)
    assert d["comparison_made"] is False and d["breach"] is None and d["breach_pct"] is None


def test_control_a_breach_report_still_measures_pass_and_breach():
    gen = ReportGenerator(MetricsStore())
    ok, _ = _caught(
        lambda: gen.generate_threshold_breach_report("demographic_parity_difference", 0.05, 0.1)
    )
    assert ok.title == "Threshold Check Report: no breach measured"
    js, _ = _caught(
        lambda: gen.generate_threshold_breach_report(
            "disparate_impact_ratio", 0.7, 0.8, output_format=OutputFormat.JSON
        )
    )
    d = json.loads(js.content)
    assert d["breach"] is True and d["comparison_made"] is True
    assert d["breach_pct"] == pytest.approx((0.8 - 0.7) / 0.8 * 100)


# 5. create_analysis_dashboard reads ungraded_screens (R-04), pinned


def _dashboard_text(report_or_findings, matrix) -> str:
    fig, _ = _caught(lambda: V.create_analysis_dashboard(matrix, report_or_findings))
    return "\n".join(t.get_text() for a in fig.axes for t in a.texts)


def test_the_dashboard_names_the_pairs_the_analyzer_could_not_grade():
    analyzer = FeatureEngineeringAnalyzer(_frame().assign(flat=5.0), ["race"])
    report, _ = _caught(lambda: analyzer.full_analysis())
    text = _dashboard_text(_partial_screen(), report.correlation_matrix)
    assert "NOT GRADED: 1 screened pair(s)" in text
    assert "race ~ flat" in text
    assert "CRITICAL" in text or "HIGH" in text

    const = FeatureEngineeringAnalyzer(_frame().assign(race="x"), ["race"])
    creport, _ = _caught(lambda: const.full_analysis())
    text = _dashboard_text(creport.proxy_variables, creport.correlation_matrix)
    assert "none graded, on unmeasurable" in text
    assert "NOT GRADED: 2 screened pair(s)" in text


def test_control_the_dashboard_of_a_complete_screen_has_no_not_graded_block():
    report, _ = _caught(lambda: FeatureEngineeringAnalyzer(_frame(), ["race"]).full_analysis())
    text = _dashboard_text(report.proxy_variables, report.correlation_matrix)
    assert "NOT GRADED" not in text and "Top Concerns" in text


# 6. Loose ends in confirmed units


def test_proxy_screen_findings_complete_reads_every_term_of_its_base_class():
    nan_row = _row("f", float("nan"), ProxyRiskLevel.NEGLIGIBLE)
    assert ProxyScreenResult([nan_row]).complete is False
    assert ProxyScreenFindings([nan_row]).complete is False
    # Control: a measured row, and the analyzer's own complete screen.
    assert ProxyScreenFindings([_row("f", 0.4)]).complete is True
    findings, _ = _caught(lambda: FeatureEngineeringAnalyzer(_frame(), ["race"]).analyze_proxies())
    assert findings.complete is True


def test_transformation_result_to_dict_is_strict_json_with_keys_kept():
    tr = TransformationResult(
        "m", 1, 1, 10, fit_metrics={"x": float("nan"), "y": 0.25, "z": {"w": np.float32("inf")}}
    )
    d = tr.to_dict()
    _strict(d)
    assert d["fit_metrics"] == {"x": None, "y": 0.25, "z": {"w": None}}
    assert math.isnan(tr.fit_metrics["x"])


@pytest.mark.parametrize("floor", [float("nan"), True, None, -5, "10"])
def test_an_unusable_display_floor_is_refused(floor):
    with pytest.raises(ValueError, match="min_group_display_size"):
        InteractiveConfig(min_group_display_size=floor)
    config = InteractiveConfig()
    config.min_group_display_size = floor
    with pytest.raises(ValueError, match="min_group_display_size"):
        InteractiveDashboard(MetricsStore(), config=config)


@pytest.mark.parametrize("floor", [0, 10, 10.0, float("inf")])
def test_control_a_usable_display_floor_is_kept(floor):
    config = InteractiveConfig(min_group_display_size=floor)
    InteractiveDashboard(MetricsStore(), config=config)
    assert config.min_group_display_size == floor


def test_reweighting_records_a_group_without_a_target_share_on_the_fit_result():
    df = pd.DataFrame({"race": ["a"] * 50 + ["b"] * 30, "f": np.arange(80.0)})
    t, said = _caught(
        lambda: ReweightingTransformer(method="custom", target_distribution={"a": 1.0}).fit(
            df, protected_attributes=["race"]
        )
    )
    assert any("['b']" in w and "NaN sample weight" in w for w in t.fit_result.warnings)
    assert any("['b']" in m for m in said)
    weights, _ = _caught(lambda: t.get_sample_weights(df))
    assert np.isnan(weights[50:]).all() and np.isfinite(weights[:50]).all()


def test_control_reweighting_with_every_share_records_nothing_and_weighs_every_row():
    df = pd.DataFrame({"race": ["a"] * 50 + ["b"] * 30, "f": np.arange(80.0)})
    t, said = _caught(
        lambda: ReweightingTransformer(
            method="custom", target_distribution={"a": 0.5, "b": 0.5}
        ).fit(df, protected_attributes=["race"])
    )
    assert t.fit_result.warnings == [] and said == []
    weights = t.get_sample_weights(df)
    # Recomputed: target / observed share, normalised to sum to n (already 80 here).
    assert weights[0] == pytest.approx(0.5 / (50 / 80))
    assert weights[-1] == pytest.approx(0.5 / (30 / 80))
    assert weights.sum() == pytest.approx(80.0)


def test_proxy_chain_to_dict_names_the_pairs_it_could_not_correlate():
    rng = np.random.default_rng(5)
    small = _frame(n=20).assign(z=rng.normal(0, 1, 20))
    chains, _ = _caught(lambda: find_proxy_chains(small, "race"))
    d = chains.to_dict()
    _strict(d)
    assert chains.complete is False
    assert d["pairs_not_computed"] == [list(t) for t in chains.pairs_not_computed]
    assert {tuple(p[:2]) for p in d["pairs_not_computed"]} == {
        ("income", "race"),
        ("f2", "race"),
        ("z", "race"),
    }
    assert all("only 20 aligned non-null row(s)" in p[2] for p in d["pairs_not_computed"])

    healthy, _ = _caught(lambda: find_proxy_chains(_frame().assign(z=rng.normal(0, 1, N)), "race"))
    assert healthy.complete is True and healthy.to_dict()["pairs_not_computed"] == []
