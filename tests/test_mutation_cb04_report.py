"""Mutation-testing kills for the classification report (CB-04, 2026-11-30).

Each test here was written against a mutant of
``evaluation/vfairness_metrics/report.py`` that the existing suite let survive.
The record of the run is ``docs/audits/mutation-report.json``.

The p-values the report corrects for multiplicity are recomputed here from the
counts with the pooled two-proportion z statistic, written out independently,
on groups whose sizes do not run in the same order as their rates.
"""

import math
import warnings

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics._grouping import GroupManager
from vfairness.evaluation.vfairness_metrics.report import (
    _headline_score,
    _metric_proportion_p_values,
    _missing_data_clause,
    _provenance,
    _threshold_entry,
    _within,
    _without_posterior,
    classification_fairness_report,
)


def _z_p(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    pool = (x1 + x2) / (n1 + n2)
    z = abs(p1 - p2) / math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    return math.erfc(z / math.sqrt(2.0))


def _build(groups):
    """groups: {label: (tp, fn, fp, tn)} -> y_true, y_pred, attr."""
    yt, yp, a = [], [], []
    for label, (tp, fn, fp, tn) in groups.items():
        yt += [1] * tp + [1] * fn + [0] * fp + [0] * tn
        yp += [1] * tp + [0] * fn + [1] * fp + [0] * tn
        a += [label] * (tp + fn + fp + tn)
    return np.array(yt), np.array(yp), np.array(a)


def _extreme(rates):
    """(hi, lo) by RATE, each (successes, n)."""
    hi = max(rates, key=lambda r: r[0] / r[1])
    lo = min(rates, key=lambda r: r[0] / r[1])
    return hi, lo


# === the per-hypothesis p-values =============================================


def test_each_distinct_hypothesis_gets_its_own_recomputed_p_value():
    # Sizes run opposite to the selection rates, so picking the extreme pair by
    # size instead of by rate gives a different pair.
    groups = {"a": (40, 10, 20, 130), "b": (30, 30, 5, 35), "c": (6, 14, 2, 18)}
    yt, yp, attr = _build(groups)
    gm = GroupManager(attr, min_group_size=10)
    names, p_values, shared = _metric_proportion_p_values(yt, yp, gm)

    sel = [(tp + fp, tp + fn + fp + tn) for tp, fn, fp, tn in groups.values()]
    tpr = [(tp, tp + fn) for tp, fn, fp, tn in groups.values()]
    fpr = [(fp, fp + tn) for tp, fn, fp, tn in groups.values()]
    ppv = [(tp, tp + fp) for tp, fn, fp, tn in groups.values()]
    expected = {}
    expected["demographic_parity_difference"] = _z_p(*_extreme(sel)[0], *_extreme(sel)[1])
    expected["equal_opportunity_difference"] = _z_p(*_extreme(tpr)[0], *_extreme(tpr)[1])
    expected["predictive_parity_difference"] = _z_p(*_extreme(ppv)[0], *_extreme(ppv)[1])
    gap = lambda rs: max(x / n for x, n in rs) - min(x / n for x, n in rs)  # noqa: E731
    assert gap(tpr) != gap(fpr)
    eo_from = "tpr" if gap(tpr) >= gap(fpr) else "fpr"
    if eo_from == "fpr":
        expected["equalized_odds_difference"] = _z_p(*_extreme(fpr)[0], *_extreme(fpr)[1])

    assert names[: len(expected)] == [n for n in names if n in expected]
    assert set(names) == set(expected)
    for name, p in zip(names, p_values):
        assert p == pytest.approx(expected[name], rel=1e-9), name
    assert shared["demographic_parity_difference"] == ["demographic_parity_ratio"]
    if eo_from == "tpr":
        assert shared["equal_opportunity_difference"] == ["equalized_odds_difference"]


def test_equalized_odds_follows_the_larger_gap_and_takes_the_tpr_side_on_a_tie():
    # TPR gap 0.4, FPR gap 0.6: equalized odds tests the FPR comparison.
    groups = {"a": (8, 2, 7, 3), "b": (4, 6, 1, 9)}
    names, p_values, shared = _metric_proportion_p_values(
        *_build(groups)[:2], GroupManager(_build(groups)[2], 5)
    )
    assert "equalized_odds_difference" in names
    assert p_values[names.index("equalized_odds_difference")] == pytest.approx(
        _z_p(7, 10, 1, 10), rel=1e-9
    )
    # A tie (both gaps 0.4) resolves to the TPR comparison, which then is the
    # same hypothesis as equal opportunity and enters the family once.
    groups = {"a": (8, 2, 5, 5), "b": (4, 6, 1, 9)}
    yt, yp, attr = _build(groups)
    names, p_values, shared = _metric_proportion_p_values(yt, yp, GroupManager(attr, 5))
    assert "equalized_odds_difference" not in names
    assert shared["equal_opportunity_difference"] == ["equalized_odds_difference"]


def test_a_comparison_that_cannot_run_does_not_drop_the_ones_after_it():
    # Only group a has positive labels, so no TPR comparison exists (two groups
    # with at least two labelled positives are needed). The PPV and FPR
    # comparisons can still run and must still be in the family.
    groups = {"a": (6, 4, 3, 7), "b": (0, 0, 9, 11), "c": (0, 0, 2, 18)}
    yt, yp, attr = _build(groups)
    # b and c have predicted positives that are all false: PPV 0 against a's 6/9.
    names, p_values, shared = _metric_proportion_p_values(yt, yp, GroupManager(attr, 5))
    assert "equal_opportunity_difference" not in names
    assert "predictive_parity_difference" in names
    assert "equalized_odds_difference" in names
    assert p_values[names.index("equalized_odds_difference")] == pytest.approx(
        _z_p(9, 20, 2, 20), rel=1e-9
    )


def test_equalized_odds_falls_back_to_the_tpr_side_when_no_fpr_comparison_exists():
    # Each group has a single labelled negative, so no false-positive-rate
    # comparison exists; equalized odds is then the TPR comparison (3/5 against
    # 1/5), the same hypothesis as equal opportunity, and is folded into it.
    groups = {"a": (3, 2, 0, 1), "b": (1, 4, 1, 0)}
    yt, yp, attr = _build(groups)
    names, p_values, shared = _metric_proportion_p_values(yt, yp, GroupManager(attr, 5))
    assert "equal_opportunity_difference" in names
    assert shared.get("equal_opportunity_difference") == ["equalized_odds_difference"]


def test_a_conditional_rate_on_exactly_two_rows_is_tested():
    # Group b has exactly two labelled positives: the TPR comparison needs at
    # least two rows per group, so two is enough.
    groups = {"a": (9, 1, 5, 15), "b": (0, 2, 5, 13)}
    yt, yp, attr = _build(groups)
    names, p_values, _ = _metric_proportion_p_values(yt, yp, GroupManager(attr, 5))
    assert "equal_opportunity_difference" in names
    assert p_values[names.index("equal_opportunity_difference")] == pytest.approx(
        _z_p(9, 10, 0, 2), rel=1e-9
    )


def test_no_valid_group_gives_an_empty_family_without_a_warning():
    yt, yp, attr = _build({"a": (2, 1, 1, 2), "b": (1, 2, 2, 1)})
    gm = GroupManager(attr, min_group_size=30)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _metric_proportion_p_values(yt, yp, gm) == ([], [], {})


# === small helpers whose answer the report publishes ========================


def test_provenance_with_no_interval_is_unknown():
    assert _provenance() == ("unknown", [])


@pytest.mark.parametrize(
    "asked,expected", [("bayesian", "bootstrap"), ("auto", "auto"), ("bootstrap", "bootstrap")]
)
def test_a_metric_without_a_posterior_is_asked_for_the_bootstrap_only_when_bayesian_was_asked(
    asked, expected
):
    assert _without_posterior(asked) == expected


def test_within_forgives_representation_noise_below_one_part_in_1e12_and_no_more():
    assert _within(0.1 + 4e-13, 0.1) is True
    assert _within(0.1 + 2e-12, 0.1) is False
    assert _within(0.8 - 0.7, 0.1) is True


@pytest.mark.parametrize(
    "passed,total,expected", [(1, 1, 1.0), (0, 1, 0.0), (2, 3, 2 / 3), (0, 0, None)]
)
def test_headline_score_is_the_assessed_fraction_and_none_without_any(passed, total, expected):
    score, partial = _headline_score(passed, total, [])
    assert score == (pytest.approx(expected) if expected is not None else None)
    assert partial == score
    withheld = _headline_score(passed, total, [{"group": "x"}])
    assert withheld[0] is None and withheld[1] == score


def test_an_excluded_group_carries_its_tier_and_the_tier_note():
    from vfairness.evaluation.vfairness_metrics.report import _insufficient_evidence_groups

    attr = np.array(["big"] * 50 + ["mid"] * 15 + ["tiny"] * 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        records = {r["group"]: r for r in _insufficient_evidence_groups(GroupManager(attr, 30))}
    assert set(records) == {"mid", "tiny"}
    assert records["mid"]["tier"] == "underpowered" and records["mid"]["n"] == 15
    assert records["mid"]["reason"].endswith(
        "Underpowered (n<30): the rate is noisy; treat as indicative only."
    )
    assert records["tiny"]["tier"] == "invalid"
    assert "Too few people (n<10)" in records["tiny"]["reason"]


# === the shape of every threshold entry =====================================


def test_every_not_assessable_entry_carries_the_same_five_keys():
    entries = {
        "no-threshold": _threshold_entry("demographic_parity_difference", 0.02, None),
        "nan-value": _threshold_entry("demographic_parity_difference", float("nan"), 0.1),
        "nan-threshold": _threshold_entry("demographic_parity_difference", 0.02, float("nan")),
        "unknown-direction": _threshold_entry("shiny_new_metric_2027", 0.02, 0.1),
        "zero-minimum": _threshold_entry("disparate_impact_ratio", 0.5, 0.0),
    }
    for label, e in entries.items():
        assert set(e) == {"metric", "value", "threshold", "status", "reason"}, label
        assert e["status"] == "NOT_ASSESSABLE" and e["threshold"] is None, label
        assert e["metric"] in (
            "demographic_parity_difference",
            "shiny_new_metric_2027",
            "disparate_impact_ratio",
        )
    assert entries["no-threshold"]["value"] == 0.02
    assert math.isnan(entries["nan-value"]["value"])
    assert entries["unknown-direction"]["value"] == 0.02 and entries["zero-minimum"]["value"] == 0.5
    nan_reason = "metric is undefined (NaN) for this data; excluded from the verdict"
    assert entries["nan-value"]["reason"] == nan_reason
    assert entries["nan-threshold"]["reason"] == nan_reason
    assert "no threshold is configured" in entries["no-threshold"]["reason"]


# === the provenance clause ===================================================


def test_missing_data_clause_names_an_unrecorded_strategy_and_skips_what_it_cannot_count():
    clause = _missing_data_clause({})
    assert clause.endswith("missing_strategy=unknown)")
    info = {
        "final_size": 90,
        "original_size": 100,
        "n_excluded": 10,
        "missing_strategy": "exclude",
        # "ghost" is not in group_sizes and "odd" has no integer count: neither
        # can be counted, and neither may break the clause.
        "invalid_groups": ["x", "ghost", "odd"],
        "group_sizes": {"x": 7, "odd": 4.0, "y": 83},
    }
    clause = _missing_data_clause(info)
    assert "7 in 3 group(s) withheld by the group-size floor" in clause
    assert clause.endswith("missing_strategy='exclude')")


# === the report's own defaults ===============================================


def _report_data(n=200, seed=3):
    rng = np.random.default_rng(seed)
    attr = np.array(["a"] * n + ["b"] * n)
    y_true = rng.integers(0, 2, 2 * n)
    y_prob = np.clip(0.5 * y_true + rng.uniform(0.0, 0.5, 2 * n), 0.0, 1.0)
    y_pred = (y_prob > 0.5).astype(int)
    return y_true, y_pred, attr, y_prob


_PROBABILITY_DEFAULTS = {
    "calibration_difference": 0.05,
    "multicalibration": 0.03,
    "integrated_calibration_index": 0.03,
    "auroc_parity": 0.05,
}


def _quiet_report(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return classification_fairness_report(*args, **kwargs)


def test_the_report_runs_no_group_analysis_unless_asked_and_grades_the_probability_metrics():
    y_true, y_pred, attr, y_prob = _report_data()
    report = _quiet_report(y_true, y_pred, attr, y_prob)
    assert "group_analysis" not in report
    assert report["data_info"]["is_intersectional"] is False
    graded = report["assessment"]["passed_metrics"] + report["assessment"]["failed_metrics"]
    by_name = {e["metric"]: e for e in graded}
    for name, bound in _PROBABILITY_DEFAULTS.items():
        assert name in report["metrics"], name
        assert report["thresholds_used"][name] == pytest.approx(bound), name
        entry = by_name[name]
        assert entry["threshold"] == pytest.approx(bound), name
        # Every one of the four is a violation magnitude: within at or below.
        expected = "PASS" if abs(report["metrics"][name]) <= bound + 1e-12 else "FAIL"
        assert entry["status"] == expected, name


def test_a_report_on_one_valid_group_marks_every_metric_not_assessable_with_its_value():
    y_true, y_pred, attr, _ = _report_data(n=40)
    attr = np.array(["a"] * 40 + ["b"] * 40)
    report = _quiet_report(y_true, y_pred, attr, min_group_size=41)
    entries = report["assessment"]["not_assessable_metrics"]
    assert entries and not report["assessment"]["passed_metrics"]
    for e in entries:
        assert set(e) == {"metric", "value", "threshold", "status", "reason"}
        assert e["threshold"] is None and e["status"] == "NOT_ASSESSABLE"
        assert "0 valid group(s) after filtering" in e["reason"]
        assert e["value"] is report["metrics"][e["metric"]] or (
            isinstance(e["value"], float) and math.isnan(e["value"])
        )


def test_an_undefined_metric_is_not_assessable_with_its_nan_value():
    # No positive labels anywhere: the true-positive rate is undefined in every
    # group, so equal opportunity cannot be computed.
    y_true = np.zeros(80, dtype=int)
    y_pred = np.array([1, 0, 0, 1] * 20)
    attr = np.array(["a"] * 40 + ["b"] * 40)
    report = _quiet_report(y_true, y_pred, attr)
    entry = next(
        e
        for e in report["assessment"]["not_assessable_metrics"]
        if e["metric"] == "equal_opportunity_difference"
    )
    assert set(entry) == {"metric", "value", "threshold", "status", "reason"}
    assert math.isnan(entry["value"]) and entry["threshold"] is None
    assert entry["status"] == "NOT_ASSESSABLE"
    assert entry["reason"] == "metric is undefined (NaN) for this data; excluded from the verdict"


# Bounds that cannot be applied (a minimum of 0 on the ratio, a negative maximum
# on a gap), which the shared comparator refuses, so each such metric is
# not assessable while the data stay healthy.
_REFUSE_ALL_BUT_DPD = {
    "demographic_parity_ratio": 0.0,
    "equalized_odds_difference": -1.0,
    "equal_opportunity_difference": -1.0,
    "predictive_parity_difference": -1.0,
}


def test_the_summary_counts_a_single_assessed_metric_and_says_when_none_was():
    y_true, y_pred, attr, _ = _report_data()
    one = _quiet_report(y_true, y_pred, attr, thresholds=_REFUSE_ALL_BUT_DPD)
    graded = one["assessment"]["passed_metrics"] + one["assessment"]["failed_metrics"]
    assert [e["metric"] for e in graded] == ["demographic_parity_difference"]
    assert one["assessment"]["summary"].startswith(
        ("1/1 metrics within thresholds", "0/1 metrics within thresholds")
    )
    none = _quiet_report(
        y_true,
        y_pred,
        attr,
        thresholds={**_REFUSE_ALL_BUT_DPD, "demographic_parity_difference": -1.0},
    )
    # "graded", not "computed": every metric here has a value and was refused
    # for its threshold (G2 consolidation, 2026-12-01).
    assert none["assessment"]["summary"].startswith(
        "NOT ASSESSABLE: no metric could be graded on this data"
    )
    assert none["assessment"]["fairness_score"] is None


def _ci_report(y_true, y_pred, attr, **kw):
    return _quiet_report(
        y_true, y_pred, attr, include_ci=True, n_bootstrap=120, random_state=0, **kw
    )


@pytest.mark.parametrize(
    "method,expected", [("bayesian", ["equalized_odds_difference"]), ("auto", [])]
)
def test_the_statistical_validation_block_names_what_ran(method, expected):
    y_true, y_pred, attr, _ = _report_data(n=60)
    report = _ci_report(y_true, y_pred, attr, ci_method=method)
    sv = report["statistical_validation"]
    assert sv["bayesian_not_available_for"] == expected
    assert sv["n_bootstrap"] == 120
    assert sv["small_sample_threshold"] > 0


def test_the_multiple_testing_block_appears_only_when_a_correction_is_asked_for():
    y_true, y_pred, attr, _ = _report_data(n=60)
    asked = _ci_report(y_true, y_pred, attr, multiple_testing_correction="fdr")
    block = asked["multiple_testing_correction"]
    assert block["method"] == "benjamini_hochberg"
    assert "two_proportion_z_test" in block["p_value_method"]
    assert "multiple_testing_correction" not in _ci_report(
        y_true, y_pred, attr, multiple_testing_correction="none"
    )


def test_the_multiple_testing_block_needs_two_distinct_hypotheses():
    # Exactly one testable hypothesis: only group b holds two labelled
    # positives and only group a two labelled negatives, and nothing is
    # predicted positive, so only the selection-rate comparison runs.
    y_true = np.array([0] * 9 + [1] + [1] * 9 + [0])
    attr = np.array(["a"] * 10 + ["b"] * 10)
    one = _ci_report(
        y_true, np.zeros(20, dtype=int), attr, min_group_size=5, multiple_testing_correction="fdr"
    )
    assert "multiple_testing_correction" not in one
    # Exactly two: no positive labels at all, so the false-positive rate is the
    # selection rate and equalized odds tests it beside the selection gap; group
    # b predicts one positive only, so no precision comparison exists.
    y_pred = np.array([1, 0] * 5 + [0] * 9 + [1])
    two = _ci_report(
        np.zeros(20, dtype=int), y_pred, attr, min_group_size=5, multiple_testing_correction="fdr"
    )
    assert len(two["multiple_testing_correction"]["tested_metrics"]) == 2


def test_the_group_analysis_block_reports_the_extreme_groups():
    y_true, y_pred, attr, _ = _report_data(n=60)
    report = _quiet_report(y_true, y_pred, attr, include_group_analysis=True)
    ga = report["group_analysis"]
    assert set(ga) == {
        "privileged_group",
        "disadvantaged_group",
        "all_groups",
        "overall_rate",
        "max_disparity",
        "disparity_severity",
    }
    rates = {g: float(np.mean(y_pred[attr == g])) for g in ("a", "b")}
    assert ga["overall_rate"] == pytest.approx(float(np.mean(y_pred)))
    assert ga["max_disparity"] == pytest.approx(abs(rates["a"] - rates["b"]))
    assert len(ga["all_groups"]) == 2
    top = max(rates, key=rates.get)
    assert str(ga["privileged_group"]["group"]) == top
    assert str(ga["disadvantaged_group"]["group"]) != top
