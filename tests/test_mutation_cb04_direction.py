"""Mutation-testing kills for the metric-direction module (CB-04, 2026-11-30).

Each test here was written against a mutant of
``evaluation/vfairness_metrics/_metric_direction.py`` that the existing suite let
survive. The record of the run (tool, version, every killed and surviving
mutant, and the equivalent ones with their reasons) is
``docs/audits/mutation-metric-direction.json``.

The expectations are written from what each metric MEANS, not read back from
the module's tables: a name that is a violation magnitude is lower-is-better
because a smaller gap is fairer, whichever table happens to hold it. A table
entry deleted by a mutant leaves its name with no shape signal, so it falls to
UNKNOWN and the pin below goes red.
"""

import pytest

from vfairness.evaluation.vfairness_metrics._metric_direction import (
    BoundRole,
    MetricDirection,
    MetricInterval,
    ThresholdOutcome,
    check_interval_threshold,
    check_threshold,
    metric_direction,
    metric_value_range,
    relax_threshold,
    vacuous_bound_reason,
)

HIGHER = MetricDirection.HIGHER_IS_BETTER
LOWER = MetricDirection.LOWER_IS_BETTER
UNKNOWN = MetricDirection.UNKNOWN


# Names whose direction comes from their meaning and that carry no token or
# suffix a shape rule could read. Each is a gap or a divergence: best at zero.
_BARE_LOWER_IS_BETTER = [
    "calibration",
    "multicalibration",
    "integrated_calibration_index",
    "auroc_parity",
    "net_benefit_parity",
    "brier_score",
    "demographic_parity",
    "statistical_parity",
    "equalized_odds",
    "equal_opportunity",
    "predictive_parity",
    "false_positive_parity",
    "fpr_parity",
    "tpr_parity",
    "attention_weighted_rank_fairness",
    "ndkl",
    "representation_ndkl",
    "normalized_discounted_kl_divergence",
    "exposure_parity",
    "ndcg_parity",
]


@pytest.mark.parametrize("name", _BARE_LOWER_IS_BETTER)
def test_every_bare_gap_name_is_lower_is_better(name):
    assert metric_direction(name) is LOWER, name
    # The direction is what the gate grades with: a large gap fails, a small one
    # passes. Read through check_threshold so a lost direction shows as a verdict.
    assert check_threshold(name, 0.5, 0.1)[0] is ThresholdOutcome.FAIL
    assert check_threshold(name, 0.01, 0.1)[0] is ThresholdOutcome.PASS


# Every name below is a rate, a probability, a max - min gap of rates, or a
# min/max rate ratio, so its values cannot leave [0, 1].
_UNIT_INTERVAL = [
    "demographic_parity_difference",
    "demographic_parity",
    "statistical_parity_difference",
    "statistical_parity",
    "equal_opportunity_difference",
    "equal_opportunity",
    "equalized_odds_difference",
    "equalized_odds",
    "predictive_parity_difference",
    "predictive_parity",
    "false_positive_rate_difference",
    "false_negative_rate_difference",
    "true_positive_rate_difference",
    "fpr_parity_difference",
    "fnr_parity_difference",
    "accuracy_parity_difference",
    "negative_predictive_value_difference",
    "false_positive_parity",
    "fpr_parity",
    "tpr_parity",
    "predictive_equality_difference",
    "predictive_equality",
    "true_negative_rate_difference",
    "selection_rate_difference",
    "accuracy_difference",
    "error_rate_difference",
    "disparate_impact_difference",
    "auroc_parity",
    "worst_group_accuracy",
    "disparate_impact_ratio",
    "disparate_impact",
    "demographic_parity_ratio",
    "exposure_parity_ratio",
    "adverse_impact_ratio",
]


@pytest.mark.parametrize("name", _UNIT_INTERVAL)
def test_every_rate_shaped_metric_declares_the_unit_interval(name):
    low, high = metric_value_range(name)
    assert low == pytest.approx(0.0) and high == pytest.approx(1.0)
    # The range is what makes a too-loose bound refusable: a maximum or a
    # minimum outside [0, 1] can never be breached.
    direction = metric_direction(name)
    if direction is LOWER:
        assert vacuous_bound_reason(name, 1.5, BoundRole.THRESHOLD) is not None
        assert vacuous_bound_reason(name, 0.5, BoundRole.THRESHOLD) is None
    elif direction is HIGHER:
        assert vacuous_bound_reason(name, -0.1, BoundRole.THRESHOLD) is not None
        assert vacuous_bound_reason(name, 0.5, BoundRole.THRESHOLD) is None


@pytest.mark.parametrize(
    "name", ["net_benefit_parity", "ndkl", "brier_score", "calibration", "mean_absolute_error"]
)
def test_unbounded_metrics_declare_no_range(name):
    # A divergence, a net benefit, a scoring rule over classes, a signed
    # calibration statistic: none is confined to [0, 1], so no range is claimed.
    assert metric_value_range(name) is None
    assert vacuous_bound_reason(name, 60.0, BoundRole.THRESHOLD) is None


# === _normalize collapses repeated separators ================================


@pytest.mark.parametrize(
    "name,expected",
    [
        ("worst__group_accuracy", HIGHER),
        ("_worst_group_accuracy_", HIGHER),
        ("demographic__parity", LOWER),
        ("Brier__Score", LOWER),
    ],
)
def test_repeated_and_edge_underscores_normalise_onto_the_metric_name(name, expected):
    # Underscores are folded to spaces and re-joined, so a doubled or a leading
    # or trailing separator still names the metric exactly.
    assert metric_direction(name) is expected


# === check_threshold: the bound itself counts as within ======================


def test_a_ratio_exactly_at_its_minimum_passes_with_an_empty_message():
    assert check_threshold("disparate_impact_ratio", 0.8, 0.8) == (ThresholdOutcome.PASS, "")
    outcome, message = check_threshold("disparate_impact_ratio", 0.7999, 0.8)
    assert outcome is ThresholdOutcome.FAIL and message


def test_a_gap_inside_its_maximum_passes_with_an_empty_message():
    assert check_threshold("demographic_parity_difference", -0.05, 0.1) == (
        ThresholdOutcome.PASS,
        "",
    )
    assert check_threshold("demographic_parity_difference", 0.1, 0.1) == (ThresholdOutcome.PASS, "")


# === the interval reader's own checks ========================================

_TOL = 1e-9  # the module's tolerance for "ordered" and "inside", rounding noise


def _iv(lo90, hi90, lo95, hi95):
    return MetricInterval(lower_90=lo90, upper_90=hi90, lower_95=lo95, upper_95=hi95, method="m")


def test_a_nan_bound_is_named_as_nan():
    problem = _iv(float("nan"), 0.04, 0.0, 0.06).to_dict()["problem"]
    assert problem is not None and "NaN" in problem


@pytest.mark.parametrize(
    "interval",
    [
        # the 90% interval reaches below the 95% one, its top stays inside
        pytest.param((0.00, 0.05, 0.01, 0.07), id="low-side-only"),
        # the 90% interval reaches above the 95% one, its bottom stays inside
        pytest.param((0.02, 0.08, 0.01, 0.07), id="high-side-only"),
    ],
)
def test_a_90_interval_outside_the_95_on_one_side_is_refused(interval):
    problem = _iv(*interval).to_dict()["problem"]
    assert problem == "the 90% interval is not inside the 95% interval"


def test_the_ordering_tolerance_is_inclusive_and_no_wider():
    # Out of order by exactly the tolerance: rounding, still readable.
    assert _iv(0.3 + _TOL, 0.3, 0.1, 0.5).to_dict()["problem"] is None
    assert _iv(0.2, 0.3, 0.3 + _TOL, 0.3).to_dict()["problem"] is not None
    assert _iv(0.3, 0.3, 0.3 + _TOL, 0.3).to_dict()["problem"] is None
    # 90% outside the 95% by exactly the tolerance on either side: still inside.
    assert _iv(0.1 - _TOL, 0.3, 0.1, 0.5).to_dict()["problem"] is None
    assert _iv(0.2, 0.5 + _TOL, 0.1, 0.5).to_dict()["problem"] is None
    # Twice the tolerance is a real disagreement on every one of those checks.
    assert _iv(0.3 + 2 * _TOL, 0.3, 0.1, 0.5).to_dict()["problem"] is not None
    assert _iv(0.3, 0.3, 0.3 + 2 * _TOL, 0.3).to_dict()["problem"] is not None
    assert _iv(0.1 - 2 * _TOL, 0.3, 0.1, 0.5).to_dict()["problem"] is not None
    assert _iv(0.2, 0.5 + 2 * _TOL, 0.1, 0.5).to_dict()["problem"] is not None


def test_a_value_on_the_edge_of_its_own_90_interval_is_read():
    # The value may sit on either end of its 90% interval, within the tolerance.
    dpd = "demographic_parity_difference"
    iv = _iv(0.02, 0.04, 0.01, 0.06)
    for value in (0.02 - _TOL, 0.04 + _TOL):
        outcome, _ = check_interval_threshold(dpd, value, 0.05, iv)
        assert outcome is ThresholdOutcome.PASS, value
    for value in (0.02 - 3 * _TOL, 0.04 + 3 * _TOL):
        outcome, message = check_interval_threshold(dpd, value, 0.05, iv)
        assert (
            outcome is ThresholdOutcome.INCONCLUSIVE and "outside its own 90% interval" in message
        )


def test_the_inconclusive_sentence_shows_both_intervals_and_the_method():
    iv = MetricInterval(
        lower_90=0.03, upper_90=0.07, lower_95=0.02, upper_95=0.08, method="newcombe_hybrid_score"
    )
    outcome, message = check_interval_threshold("demographic_parity_difference", 0.05, 0.06, iv)
    assert outcome is ThresholdOutcome.INCONCLUSIVE
    assert "[0.0300, 0.0700]" in message and "[0.0200, 0.0800]" in message
    assert message.endswith("95% interval [0.0200, 0.0800] (newcombe_hybrid_score)")


def test_a_ratio_whose_95_interval_tops_out_exactly_at_the_minimum_is_inconclusive():
    # The bound itself counts as within, so a 95% interval reaching exactly up
    # to the minimum does not lie wholly below it.
    iv = _iv(0.70, 0.78, 0.68, 0.80)
    outcome, _ = check_interval_threshold("disparate_impact_ratio", 0.75, 0.80, iv)
    assert outcome is ThresholdOutcome.INCONCLUSIVE
    outcome, _ = check_interval_threshold(
        "disparate_impact_ratio", 0.75, 0.80, _iv(0.70, 0.78, 0.68, 0.79)
    )
    assert outcome is ThresholdOutcome.FAIL


# === relax_threshold for a multiplier below one ==============================


@pytest.mark.parametrize("multiplier", [0.5, 0.9, 1.0, 2.0])
def test_relax_applies_any_positive_multiplier_in_the_metric_direction(multiplier):
    assert relax_threshold("demographic_parity_difference", 0.1, multiplier) == pytest.approx(
        0.1 * multiplier
    )
    assert relax_threshold("disparate_impact_ratio", 0.8, multiplier) == pytest.approx(
        0.8 / multiplier
    )
    assert relax_threshold("shiny_new_metric_2027", 0.3, multiplier) == 0.3
