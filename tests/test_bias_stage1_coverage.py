"""Bias detection stage 1, coverage: missingness, unknown groups, ranking, benchmarks.

Gap IDs from the research page's improvement options:

* G-17: the missing-rate screen tests every group at once (it tested only the
  highest against the lowest), reports each group's rate with a Wilson
  interval, tests the protected attribute's own missingness by outcome, and
  names intersection cells that hold no row at all.
* G-09: rows with no group are counted (``n_unknown``), and
  ``missing_demographic_bounds`` brackets each impact ratio by allocating them
  in the least and the most favourable way.
* G-50: findings are ranked by shortfall (favourable decisions short of the
  reference rate), not by p-value; ``priority_summary()`` never averages.
* G-43 (the fix half): no automatic US Census default by substring match,
  benchmark keys resolved whole-token, one tolerance, no grading when too few
  rows map onto the benchmark, and no silent skip of "_" or integer labels in
  intersections.

Each pin was run against the stage 1 statistics branch (PR A1) before this
change and failed there; the controls passed on both.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.evaluation.vfairness_metrics._statistics import newcombe_difference_ci
from vfairness.preprocessing.bias_detection import BiasDetector
from vfairness.preprocessing.bias_detection import representation as R
from vfairness.preprocessing.bias_detection import statistical as S


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


# ---------------------------------------------------------------------------
# G-17
# ---------------------------------------------------------------------------


def _missing_frame():
    """Three groups of 100; 'income' missing 10, 12 and 30 times."""
    g = ["a"] * 100 + ["b"] * 100 + ["c"] * 100
    income = [np.nan] * 10 + [1.0] * 90 + [np.nan] * 12 + [1.0] * 88 + [np.nan] * 30 + [1.0] * 70
    return pd.DataFrame({"g": g, "income": income})


def test_missingness_is_tested_over_every_group_with_wilson_intervals():
    df = _missing_frame()
    res = _quiet(lambda: S.analyze_statistical_disparities(df, ["g"], [], []))
    r = [x for x in res if x.feature == "income_missing_rate"][0]
    table = np.array([[10, 90], [12, 88], [30, 70]])
    expected_p = stats.chi2_contingency(table, correction=False)[1]
    assert "over all 3 groups" in r.test_name
    assert r.pvalue == pytest.approx(expected_p, rel=1e-9)
    for g, k in (("a", 10), ("b", 12), ("c", 30)):
        lo, hi = r.group_statistics[g]["missing_rate_ci"]
        assert lo < k / 100 < hi
    assert r.disadvantaged_group == "c" and r.privileged_group == "a"


def test_the_protected_attributes_own_missingness_is_tested_by_outcome():
    """Gender is unrecorded for a third of the rejected and none of the approved:
    those rows leave every comparison. Before, nothing looked at them."""
    approved = [1] * 200 + [0] * 200
    gender = (["m", "f"] * 100) + ([None] * 70 + ["m", "f"] * 65)
    df = pd.DataFrame({"gender": gender, "approved": approved})
    res = _quiet(lambda: S.analyze_statistical_disparities(df, ["gender"], ["approved"], []))
    hit = [x for x in res if x.feature == "gender_missing_by_approved"]
    assert len(hit) == 1
    assert hit[0].n_unknown == 70
    assert hit[0].group_statistics["0"]["missing_rate"] == pytest.approx(70 / 200, abs=1e-12)


def test_intersection_cells_with_no_row_are_named():
    df = pd.DataFrame(
        {
            "race": ["x"] * 50 + ["y"] * 50 + ["x"] * 50,
            "sex": ["f"] * 50 + ["m"] * 50 + ["m"] * 50,
        }
    )
    res = _quiet(
        lambda: R.detect_representation_bias(
            df, ["race", "sex"], benchmarks={"race": {"x": 0.5, "y": 0.5}}
        )
    )
    cells = [c for r in res for c in r.empty_intersection_cells]
    assert [c["cell"] for c in cells] == [{"race": "y", "sex": "f"}]
    assert cells[0]["count"] == 0
    assert cells[0]["expected_count"] == pytest.approx(150 * (50 / 150) * (50 / 150))


# ---------------------------------------------------------------------------
# G-09
# ---------------------------------------------------------------------------


def test_rows_without_a_group_are_counted():
    df = pd.DataFrame(
        {
            "g": ["a"] * 100 + ["b"] * 100 + [None] * 15 + ["None"] * 5,
            "y": [1] * 60 + [0] * 40 + [1] * 30 + [0] * 70 + [1] * 20,
        }
    )
    rep = _quiet(lambda: R.detect_representation_bias(df, ["g"]))[0]
    assert rep.n_unknown == 20
    r = [
        x
        for x in _quiet(lambda: S.analyze_statistical_disparities(df, ["g"], ["y"], []))
        if x.feature == "y" and x.protected_attribute == "g"
    ][0]
    assert r.n_unknown == 20


def test_missing_demographic_bounds_bracket_the_impact_ratio():
    """a: 60/100, b: 45/100, unknown: 15 selected, 5 rejected.

    Worst case for b: its rejections grow by the 5 unknown rejections (45/105)
    while a gains the 15 unknown selections (75/115); best case: the reverse
    (60/115 against 60/105). The split is uneven on purpose, so swapping the two
    allocations changes the answer.
    """
    df = pd.DataFrame(
        {
            "g": ["a"] * 100 + ["b"] * 100 + [None] * 20,
            "y": [1] * 60 + [0] * 40 + [1] * 45 + [0] * 55 + [1] * 15 + [0] * 5,
        }
    )
    out = S.missing_demographic_bounds(df, "y", "g", favourable=1)
    b = out["groups"]["b"]
    assert out["reference_group"] == "a" and out["n_unknown"] == 20
    assert out["n_unknown_favourable"] == 15
    assert b["impact_ratio_observed"] == pytest.approx(0.75, abs=1e-12)
    worst, best = b["impact_ratio_bounds"]
    assert worst == pytest.approx((45 / 105) / (75 / 115), abs=1e-12)
    assert best == pytest.approx((60 / 115) / (60 / 105), abs=1e-12)
    assert b["selection_rate_bounds"] == pytest.approx((45 / 105, 60 / 115), abs=1e-12)
    assert b["four_fifths_reading_changes"] is True
    assert out["four_fifths_reading_changes"] is True


def test_missing_demographic_bounds_refuse_an_undeterminable_direction():
    df = pd.DataFrame({"g": ["a", "b"] * 50 + [None] * 4, "y": ["p", "q"] * 52})
    out = S.missing_demographic_bounds(df, "y", "g")
    assert out["available"] is False


# ---------------------------------------------------------------------------
# G-50
# ---------------------------------------------------------------------------


def _two_outcomes():
    n_big, n_small = 5000, 300
    big = pd.DataFrame(
        {
            "g": ["a"] * n_big + ["b"] * n_big,
            "y_large_n": [1] * 2500 + [0] * 2500 + [1] * 2350 + [0] * 2650,
        }
    )
    small = pd.DataFrame(
        {
            "g": ["a"] * n_small + ["b"] * n_small,
            "y_small_n": [1] * 180 + [0] * 120 + [1] * 90 + [0] * 210,
        }
    )
    return big, small


def test_findings_are_ranked_by_shortfall_not_by_p_value():
    """150 decisions short at p about 0.003 outranks 90 short at p about 1e-13."""
    big, small = _two_outcomes()
    df = pd.concat([big, small], ignore_index=True)
    res = _quiet(
        lambda: S.analyze_statistical_disparities(
            df, ["g"], ["y_large_n", "y_small_n"], [], include_quality_analysis=False
        )
    )
    outcome = [r for r in res if r.protected_attribute == "g"]
    assert [r.feature for r in outcome] == ["y_large_n", "y_small_n"]
    assert outcome[0].pvalue > outcome[1].pvalue
    top = outcome[0]
    assert top.shortfall == pytest.approx((0.5 - 0.47) * 5000, abs=1e-9)
    nc = newcombe_difference_ci(2350, 5000, 2500, 5000)
    assert top.shortfall_ci[0] == pytest.approx(-nc.upper_bound * 5000, rel=1e-12)
    assert top.shortfall_ci[1] == pytest.approx(-nc.lower_bound * 5000, rel=1e-12)
    assert top.affected_share == pytest.approx(0.5 * 0.03, abs=1e-12)
    assert "shortfall" in top.ranking_rationale


def test_priority_summary_never_averages():
    """Two attributes, each with a counted shortfall: the summary adds them,
    never averages them, and leaves out the intersection, which re-counts the
    same people."""
    rng = np.random.default_rng(11)
    n = 4000
    g = rng.choice(["a", "b"], n)
    h = rng.choice(["x", "y"], n)
    p = 0.5 - 0.15 * (g == "b") - 0.10 * (h == "y")
    df = pd.DataFrame({"g": g, "h": h, "y": (rng.random(n) < p).astype(int)})
    report = _quiet(
        lambda: BiasDetector(
            df,
            ["g", "h"],
            outcome_column="y",
            benchmarks={"g": {"a": 0.5, "b": 0.5}, "h": {"x": 0.5, "y": 0.5}},
        ).full_audit()
    )
    single = [
        d.shortfall
        for d in report.disparity_findings
        if d.feature == "y" and d.protected_attribute in ("g", "h")
    ]
    assert len(single) == 2
    assert any(d.protected_attribute.startswith("Intersection") for d in report.disparity_findings)
    ps = report.priority_summary()
    assert ps["counts"]["disparities"] == len(report.disparity_findings)
    assert ps["aggregate_shortfall"] == pytest.approx(sum(single), rel=1e-12)
    assert ps["n_findings_with_shortfall"] == 2
    assert ps["worst_finding"]["shortfall"] == pytest.approx(max(single), rel=1e-12)
    assert ps["coverage"]["execution"] == "complete"
    assert report.to_dict()["priority_summary"]["aggregate_shortfall"] == pytest.approx(
        sum(single), rel=1e-12
    )


def test_critical_issues_are_ordered_by_shortfall_across_modules():
    rng = np.random.default_rng(2)
    n = 2000
    g = np.array(["a", "b"] * (n // 2))
    df = pd.DataFrame(
        {
            "g": g,
            "small_gap": (rng.random(n) < np.where(g == "a", 0.9, 0.1)).astype(int),
        }
    )
    det = BiasDetector(df, ["g"], outcome_column="small_gap")
    report = _quiet(det.full_audit)
    shortfalls = [c["shortfall"] for c in report.critical_issues if c.get("shortfall") is not None]
    assert shortfalls == sorted(shortfalls, reverse=True) and shortfalls


# ---------------------------------------------------------------------------
# G-43, the fix half
# ---------------------------------------------------------------------------


def test_no_us_census_default_is_applied_unless_asked_for():
    df = pd.DataFrame({"race": ["white"] * 90 + ["black"] * 10})
    plain = _quiet(lambda: R.detect_representation_bias(df, ["race"]))[0]
    assert plain.benchmark_source is None
    assert plain.severity is R.RepresentationSeverity.INSUFFICIENT_DATA
    asked = _quiet(lambda: R.detect_representation_bias(df, ["race"], use_default_benchmarks=True))[
        0
    ]
    assert asked.benchmark_source == "default_us_census"
    det = BiasDetector(df, ["race"], config={"use_default_benchmarks": True})
    assert _quiet(det.detect_representation_bias)[0].benchmark_source == "default_us_census"


def test_the_default_table_is_matched_whole_token_not_by_substring():
    """'race' sits inside 'grace_period'; the substring match handed that
    column the US race distribution."""
    series = pd.Series(["white"] * 50 + ["black"] * 50)
    assert _quiet(lambda: R._get_default_benchmark("grace_period", series)) is None
    assert _quiet(lambda: R._get_default_benchmark("applicant_race", series)) is not None


def test_a_benchmark_key_resolves_onto_the_column_whole_token():
    df = pd.DataFrame({"applicant_gender": ["male"] * 60 + ["female"] * 40})
    r = _quiet(
        lambda: R.detect_representation_bias(
            df, ["applicant_gender"], benchmarks={"gender": {"male": 0.5, "female": 0.5}}
        )
    )[0]
    assert r.benchmark_source == "provided"
    assert r.representation_ratios.get("female") == pytest.approx(0.8, abs=1e-12)


def test_one_tolerance_renormalises_a_near_one_benchmark_and_the_test_runs():
    """Shares summing to 0.995 were neither renormalised (tolerance 0.01) nor
    testable (tolerance 1e-6): the chi-squared came back None."""
    df = pd.DataFrame({"gender": ["male"] * 60 + ["female"] * 40})
    r = _quiet(
        lambda: R.detect_representation_bias(
            df, ["gender"], benchmarks={"gender": {"male": 0.5, "female": 0.495}}
        )
    )[0]
    assert r.chi_squared_pvalue is not None
    assert r.representation_ratios.get("female") == pytest.approx(0.4 / (0.495 / 0.995), rel=1e-9)


def test_too_few_mapped_rows_are_not_graded_and_the_labels_are_named():
    df = pd.DataFrame({"gender": ["Male"] * 60 + ["Female"] * 30 + ["Non-binary"] * 10})
    r = _quiet(
        lambda: R.detect_representation_bias(
            df, ["gender"], benchmarks={"gender": {"male": 0.5, "female": 0.5}}
        )
    )[0]
    assert r.severity is R.RepresentationSeverity.INSUFFICIENT_DATA
    assert r.underrepresented_groups == []
    assert r.groups_not_in_benchmark == ["Non-binary"]
    assert r.benchmark_coverage == pytest.approx(0.9, abs=1e-12)
    assert "Non-binary" in r.not_graded_reason
    control = _quiet(
        lambda: R.detect_representation_bias(
            df,
            ["gender"],
            benchmarks={"gender": {"male": 0.5, "female": 0.5}},
            min_benchmark_coverage=0.85,
        )
    )[0]
    assert control.severity is R.RepresentationSeverity.HIGH


def test_intersections_with_underscores_and_integer_codes_are_not_skipped():
    """'native_american_1' split into three parts and was skipped; an integer
    sex code never matched its marginal. Both are reported now."""
    df = pd.DataFrame(
        {
            "race": ["native_american"] * 100 + ["white"] * 100,
            "sex": [1] * 10 + [2] * 90 + [1] * 90 + [2] * 10,
        }
    )
    findings = _quiet(
        lambda: R._analyze_intersectional(
            df, ["race", "sex"], min_group_size=5, underrepresentation_threshold=0.8
        )
    )
    names = {f["intersection"] for f in findings}
    assert "native_american_1" in names
    hit = [f for f in findings if f["intersection"] == "native_american_1"][0]
    assert hit["cell"] == {"race": "native_american", "sex": 1}
    assert hit["ratio"] == pytest.approx((10 / 200) / (0.5 * 0.5), abs=1e-12)


def test_priority_summary_of_an_audit_without_a_shortfall_adds_nothing():
    """No disparity finding: the aggregate is None (nothing to add), not 0.0."""
    df = pd.DataFrame({"g": ["a", "b"] * 100, "y": [1, 0, 0, 1] * 50})
    report = _quiet(lambda: BiasDetector(df, ["g"], outcome_column="y").full_audit())
    ps = report.priority_summary()
    assert report.disparity_findings == []
    assert ps["aggregate_shortfall"] is None
    assert ps["n_findings_with_shortfall"] == 0
    assert ps["worst_finding"] is None
    from vfairness.preprocessing.bias_detection.detector import BiasAuditReport

    bare = BiasAuditReport(
        timestamp="t",
        dataset_info={},
        protected_attributes=[],
        historical_findings=[],
        representation_findings=[],
        disparity_findings=[],
        proxy_findings=[],
        overall_risk_score=0.0,
        critical_issues=[],
        recommendations=[],
    )
    assert bare.priority_summary()["ledger"] is None
    assert bare.priority_summary()["coverage"]["execution"] == "unrecorded"
