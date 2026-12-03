"""The gate's verdict is read off an interval: within, beyond or INCONCLUSIVE (2026-11-16).

Until this date ModelFairnessGate compared point estimates and answered APPROVED
or not. A point estimate inside the tolerance whose interval reaches far beyond it
was APPROVED, and the GitHub check said "success". The rule now (two one-sided
tests, Schuirmann 1987): WITHIN when the 90% interval lies wholly inside the
tolerance, BEYOND when the 95% interval lies wholly outside, INCONCLUSIVE
otherwise. Inconclusive is never approved and never a successful check, and it is
recorded apart from could-not-check.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from vfairness import ModelFairnessGate
from vfairness.evaluation.vfairness_metrics._metric_direction import (
    MetricInterval,
    ThresholdOutcome,
    check_interval_threshold,
)
from vfairness.operations.cicd.coverage import MeasuredOutcome, _outcome
from vfairness.operations.cicd.gate import (
    _ROW_FAIL,
    _ROW_INCONCLUSIVE,
    _ROW_PASS,
    _ROW_REFUSED,
    _ROW_UNMEASURED,
    VERDICT_BEYOND,
    VERDICT_COULD_NOT_CHECK,
    VERDICT_INCONCLUSIVE,
    VERDICT_WITHIN,
    GateConfig,
    GateStatus,
    _metric_row_state,
)

DPD = "demographic_parity_difference"
DIR = "disparate_impact_ratio"


def _selection(counts):
    """All rows positive-labelled, so the selection-rate gap is also the TPR gap."""
    groups, preds = [], []
    for label, (selected, n) in counts.items():
        groups += [label] * n
        preds += [1] * selected + [0] * (n - selected)
    yp = np.array(preds, dtype=int)
    return np.ones_like(yp), yp, np.array(groups)


def _gate(metric=DPD, threshold=0.05, **kw):
    return ModelFairnessGate(metrics=[metric], thresholds={metric: threshold}, **kw)


# --- The compendium's golden case --------------------------------------------


def test_the_compendium_worked_example_is_inconclusive_not_approved():
    # Chapter 108: 425 of 500 against 312 of 380 qualified applicants, tolerance
    # 0.05. Difference 0.029, 95% interval to about 0.079: "could not verify".
    gate = _gate(threshold=0.05)
    yt, yp, a = _selection({"a": (425, 500), "b": (312, 380)})
    decision = gate.evaluate(yt, yp, a)
    ev = decision.metric_evaluations[0]
    assert abs(ev.value - 0.0289) < 1e-3
    assert ev.verdict == VERDICT_INCONCLUSIVE
    assert 0.075 < ev.interval.upper_95 < 0.085
    assert ev.interval.upper_90 > 0.05
    assert ev.interval.lower_95 == 0.0
    assert decision.approved is False
    assert decision.status is GateStatus.BLOCKED
    assert "inconclusive" in decision.summary
    check = gate.create_github_check(decision)
    assert check["conclusion"] == "failure"
    assert "inconclusive" in check["output"]["title"]
    assert _metric_row_state(ev) == _ROW_INCONCLUSIVE
    assert "Inconclusive" in decision.to_markdown_report()
    # The point-estimate rule this replaces would have passed it.
    assert ev.value <= 0.05


def test_about_five_point_six_times_the_data_verifies_the_same_gap():
    # The chapter's own remedy: with the same rates and about 5.6 times the data,
    # the upper bound falls below the tolerance (the 90% bound reads it).
    gate = _gate(threshold=0.05)
    yt, yp, a = _selection({"a": (425 * 6, 500 * 6), "b": (312 * 6, 380 * 6)})
    ev = gate.evaluate(yt, yp, a).metric_evaluations[0]
    assert ev.verdict == VERDICT_WITHIN


# --- Each state, reached through evaluate() -----------------------------------


def test_a_large_sample_inside_the_tolerance_is_approved_and_successful():
    gate = _gate(threshold=0.05)
    yt, yp, a = _selection({"a": (4000, 10000), "b": (3950, 10000)})
    decision = gate.evaluate(yt, yp, a)
    ev = decision.metric_evaluations[0]
    assert ev.verdict == VERDICT_WITHIN and ev.passed is True
    assert decision.status is GateStatus.APPROVED
    assert gate.create_github_check(decision)["conclusion"] == "success"
    assert _metric_row_state(ev) == _ROW_PASS


def test_a_clear_breach_is_beyond_and_blocks():
    gate = _gate(threshold=0.05)
    yt, yp, a = _selection({"a": (300, 500), "b": (150, 500)})
    decision = gate.evaluate(yt, yp, a)
    ev = decision.metric_evaluations[0]
    assert ev.verdict == VERDICT_BEYOND
    assert ev.interval.lower_95 > 0.05
    assert decision.status is GateStatus.BLOCKED
    assert _metric_row_state(ev) == _ROW_FAIL
    assert gate.create_github_check(decision)["output"]["title"] == "Model Fairness Evaluation"


def test_a_point_beyond_whose_interval_straddles_is_inconclusive_not_fail():
    gate = _gate(threshold=0.10)
    yt, yp, a = _selection({"a": (56, 100), "b": (44, 100)})
    ev = gate.evaluate(yt, yp, a).metric_evaluations[0]
    assert ev.value > 0.10
    assert ev.verdict == VERDICT_INCONCLUSIVE
    assert _metric_row_state(ev) == _ROW_INCONCLUSIVE


def test_a_non_blocking_inconclusive_metric_is_conditional_and_neutral_never_success():
    gate = ModelFairnessGate(
        metrics=[DPD, DIR],
        thresholds={DPD: 0.05, DIR: 0.8},
        blocking_metrics=[DIR],
    )
    yt, yp, a = _selection({"a": (425, 500), "b": (312, 380)})
    decision = gate.evaluate(yt, yp, a)
    by_name = {e.metric_name: e for e in decision.metric_evaluations}
    assert by_name[DPD].verdict == VERDICT_INCONCLUSIVE
    assert by_name[DIR].verdict == VERDICT_WITHIN
    assert decision.status is GateStatus.CONDITIONAL
    assert gate.create_github_check(decision)["conclusion"] == "neutral"


def test_the_ratio_is_graded_on_its_own_interval():
    gate = _gate(metric=DIR, threshold=0.8)
    within = gate.evaluate(*_selection({"a": (5000, 10000), "b": (4900, 10000)}))
    beyond = gate.evaluate(*_selection({"a": (500, 1000), "b": (250, 1000)}))
    unsure = gate.evaluate(*_selection({"a": (50, 100), "b": (40, 100)}))
    assert within.metric_evaluations[0].verdict == VERDICT_WITHIN
    assert beyond.metric_evaluations[0].verdict == VERDICT_BEYOND
    assert beyond.metric_evaluations[0].interval.upper_95 < 0.8
    assert unsure.metric_evaluations[0].verdict == VERDICT_INCONCLUSIVE
    assert "katz" in within.metric_evaluations[0].interval.method


def test_three_groups_compare_every_pair_with_bonferroni_for_beyond():
    gate = _gate(threshold=0.05)
    yt, yp, a = _selection({"a": (4000, 10000), "b": (3980, 10000), "c": (4010, 10000)})
    ev = gate.evaluate(yt, yp, a).metric_evaluations[0]
    assert ev.verdict == VERDICT_WITHIN
    assert "3 pairwise comparisons" in ev.interval.note


def test_every_default_metric_gets_an_interval():
    rng = np.random.default_rng(0)
    n = 30000
    a = rng.choice(["x", "y"], n)
    yt = rng.binomial(1, 0.5, n)
    yp = rng.binomial(1, 0.4, n)
    metrics = [
        DPD,
        DIR,
        "equalized_odds_difference",
        "false_positive_rate_difference",
        "predictive_parity_difference",
    ]
    thresholds = {m: 0.05 for m in metrics}
    thresholds[DIR] = 0.8
    decision = ModelFairnessGate(metrics=metrics, thresholds=thresholds).evaluate(yt, yp, a)
    for ev in decision.metric_evaluations:
        assert ev.interval is not None, ev.metric_name
        assert ev.verdict == VERDICT_WITHIN, (ev.metric_name, ev.interval)
    assert decision.approved is True


# --- Minimum group size: no verdict below it, as before -----------------------


def test_below_the_minimum_group_size_an_inconclusive_verdict_becomes_no_verdict():
    gate = _gate(threshold=0.10, min_group_size=200)
    yt, yp, a = _selection({"a": (50, 100), "b": (52, 100)})
    decision = gate.evaluate(yt, yp, a)
    ev = decision.metric_evaluations[0]
    assert ev.verdict == VERDICT_COULD_NOT_CHECK
    assert _metric_row_state(ev) == _ROW_REFUSED
    assert len(decision.blocking_reasons) == 1
    assert "minimum group size" in decision.blocking_reasons[0]


def test_below_the_minimum_group_size_a_measured_breach_stays_a_breach():
    gate = _gate(threshold=0.10, min_group_size=200)
    ev = gate.evaluate(*_selection({"a": (70, 100), "b": (30, 100)})).metric_evaluations[0]
    assert ev.verdict == VERDICT_BEYOND
    assert _metric_row_state(ev) == _ROW_FAIL


def test_the_default_minimum_is_still_thirty():
    assert GateConfig().min_group_size == 30


# --- evaluate_from_metrics and caller-supplied intervals -----------------------


def test_a_bare_number_inside_its_bound_is_not_approved():
    decision = _gate(threshold=0.05).evaluate_from_metrics({DPD: 0.01})
    ev = decision.metric_evaluations[0]
    assert ev.verdict == VERDICT_INCONCLUSIVE
    assert decision.approved is False
    assert "point estimate alone is not evidence" in decision.blocking_reasons[0]


def test_a_bare_number_outside_its_bound_still_fails():
    ev = _gate(threshold=0.05).evaluate_from_metrics({DPD: 0.2}).metric_evaluations[0]
    assert ev.verdict == VERDICT_BEYOND
    assert _metric_row_state(ev) == _ROW_FAIL


def test_supplied_intervals_decide_the_verdict():
    gate = _gate(threshold=0.05)
    inside = MetricInterval(0.0, 0.03, 0.0, 0.035, method="caller bootstrap")
    across = MetricInterval(0.0, 0.07, 0.0, 0.08, method="caller bootstrap")
    beyond = MetricInterval(0.08, 0.12, 0.07, 0.13, method="caller bootstrap")
    assert gate.evaluate_from_metrics({DPD: 0.01}, intervals={DPD: inside}).approved is True
    assert (
        gate.evaluate_from_metrics({DPD: 0.02}, intervals={DPD: across})
        .metric_evaluations[0]
        .verdict
        == VERDICT_INCONCLUSIVE
    )
    assert (
        gate.evaluate_from_metrics({DPD: 0.1}, intervals={DPD: beyond})
        .metric_evaluations[0]
        .verdict
        == VERDICT_BEYOND
    )


def test_a_custom_metrics_fn_gets_the_interval_only_for_the_statistic_it_was_computed_for():
    yt, yp, a = _selection({"a": (4000, 10000), "b": (3950, 10000)})
    same = _gate(threshold=0.05)
    same.compute_metrics_fn = same._compute_default_metrics
    assert same.evaluate(yt, yp, a).metric_evaluations[0].verdict == VERDICT_WITHIN

    other = _gate(threshold=0.05)
    other.compute_metrics_fn = lambda *_: {DPD: 0.004}
    ev = other.evaluate(yt, yp, a).metric_evaluations[0]
    assert ev.interval is None
    assert ev.verdict == VERDICT_INCONCLUSIVE

    supplied = _gate(threshold=0.05)
    supplied.compute_metrics_fn = lambda *_: {DPD: 0.004}
    ok = MetricInterval(0.0, 0.02, 0.0, 0.025, method="caller")
    assert supplied.evaluate(yt, yp, a, intervals={DPD: ok}).approved is True


def test_to_dict_carries_the_verdict_and_the_interval():
    yt, yp, a = _selection({"a": (425, 500), "b": (312, 380)})
    row = _gate().evaluate(yt, yp, a).to_dict()["metric_evaluations"][0]
    assert row["verdict"] == "inconclusive"
    assert set(row["interval"]) == {
        "lower_90",
        "upper_90",
        "lower_95",
        "upper_95",
        "method",
        "note",
        "problem",
    }
    assert row["interval"]["problem"] is None


# --- The comparator itself -------------------------------------------------------


@pytest.mark.parametrize(
    "interval,expected",
    [
        (MetricInterval(-0.02, 0.04, -0.03, 0.05, "m"), ThresholdOutcome.PASS),
        (
            MetricInterval(-0.02, 0.05, -0.03, 0.06, "m"),
            ThresholdOutcome.PASS,
        ),  # bound counts as within
        (
            MetricInterval(-0.06, 0.01, -0.07, 0.02, "m"),
            ThresholdOutcome.INCONCLUSIVE,
        ),  # signed, below
        (MetricInterval(-0.12, -0.07, -0.13, -0.06, "m"), ThresholdOutcome.FAIL),  # signed breach
        (
            MetricInterval(0.055, 0.065, 0.05, 0.07, "m"),
            ThresholdOutcome.INCONCLUSIVE,
        ),  # 95% touches the bound
    ],
)
def test_lower_is_better_reads_magnitudes(interval, expected):
    value = (interval.lower_95 + interval.upper_95) / 2
    outcome, message = check_interval_threshold(DPD, value, 0.05, interval)
    assert outcome is expected
    assert (message == "") is (expected is ThresholdOutcome.PASS)


@pytest.mark.parametrize(
    "interval,expected",
    [
        (MetricInterval(0.82, 0.95, 0.80, 0.97, "m"), ThresholdOutcome.PASS),
        (MetricInterval(0.75, 0.95, 0.70, 0.97, "m"), ThresholdOutcome.INCONCLUSIVE),
        (MetricInterval(0.55, 0.75, 0.50, 0.79, "m"), ThresholdOutcome.FAIL),
    ],
)
def test_higher_is_better_reads_the_floor(interval, expected):
    value = (interval.lower_90 + interval.upper_90) / 2
    assert check_interval_threshold(DIR, value, 0.8, interval)[0] is expected


@pytest.mark.parametrize(
    "bad",
    [
        MetricInterval(0.0, float("nan"), 0.0, 0.03, "m"),
        MetricInterval(0.03, 0.01, 0.0, 0.04, "m"),  # reversed
        MetricInterval(0.0, 0.04, 0.01, 0.03, "m"),  # 90% wider than 95%
        MetricInterval(0.2, 0.3, 0.2, 0.3, "m"),  # value outside its own interval
        (0.0, 0.01, 0.0, 0.02),  # not a MetricInterval
    ],
)
def test_an_unreadable_interval_is_never_a_pass(bad):
    outcome, message = check_interval_threshold(DPD, 0.01, 0.05, bad)
    assert outcome is ThresholdOutcome.INCONCLUSIVE
    assert "could not be verified" in message


def test_the_point_comparators_could_not_check_guards_still_win():
    ok = MetricInterval(0.0, 0.01, 0.0, 0.02, "m")
    for value, threshold, name in (
        (float("nan"), 0.05, DPD),
        (float("inf"), 0.8, DIR),
        (0.01, float("nan"), DPD),
        (0.01, 0.05, "calibration_slope"),  # unknown direction
        (0.9, 0.0, DIR),  # a minimum nothing can fall below
    ):
        assert (
            check_interval_threshold(name, value, threshold, ok)[0]
            is ThresholdOutcome.COULD_NOT_CHECK
        )


# --- First examination of the interval units (2026-11-28, beta criterion B1) ------
#
# MetricInterval, MetricInterval.to_dict and check_interval_threshold were added on
# 2026-11-16 and carried no grade. Run on healthy and degenerate input, two defects
# were found and are pinned below: a point estimate BEYOND the tolerance read PASS
# when the value lay outside its own 90% interval (only the 95% one was checked),
# and to_dict wrote a NaN or infinite bound as it was, so the gate decision of a
# caller-supplied unusable interval could not be written as strict JSON.


# One name per direction rule: a gap by token, a gap by exact table name, the
# disparate-impact gap that only its token keeps out of the ratio family, two
# spellings of the ratio, and a higher-is-better floor that is not a ratio.
_LOWER = ("demographic_parity_difference", "equalized_odds", "disparate_impact_difference")
_HIGHER = ("disparate_impact_ratio", "Disparate Impact", "worst_group_accuracy")


def _reference_verdict(higher, lo90, hi90, lo95, hi95, t):
    """The two one-sided tests rule, written out here and NOT read from the module."""
    if higher:
        if lo90 >= t:
            return ThresholdOutcome.PASS
        if hi95 < t:
            return ThresholdOutcome.FAIL
        return ThresholdOutcome.INCONCLUSIVE
    widest_90 = max(abs(lo90), abs(hi90))
    nearest_95 = 0.0 if lo95 <= 0.0 <= hi95 else min(abs(lo95), abs(hi95))
    if widest_90 <= t:
        return ThresholdOutcome.PASS
    if nearest_95 > t:
        return ThresholdOutcome.FAIL
    return ThresholdOutcome.INCONCLUSIVE


def _random_intervals(rng, centre_lo, centre_hi, n):
    """Nested 90%/95% intervals with the value inside the 90% one."""
    out = []
    for _ in range(n):
        centre = rng.uniform(centre_lo, centre_hi)
        h90 = rng.uniform(0.001, 0.08)
        h95 = h90 * rng.uniform(1.05, 1.6)
        iv = MetricInterval(centre - h90, centre + h90, centre - h95, centre + h95, "m")
        out.append((rng.uniform(iv.lower_90, iv.upper_90), iv))
    return out


@pytest.mark.parametrize("name", _LOWER + _HIGHER)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_healthy_intervals_get_the_verdict_the_rule_gives_recomputed(name, seed):
    higher = name in _HIGHER
    rng = np.random.default_rng(seed)
    thresholds = (0.8, 0.9) if higher else (0.0, 0.05, 0.10, 0.20)
    lo, hi = (0.6, 1.0) if higher else (-0.3, 0.3)
    seen = set()
    for t in thresholds:
        for value, iv in _random_intervals(rng, lo, hi, 40):
            expected = _reference_verdict(
                higher, iv.lower_90, iv.upper_90, iv.lower_95, iv.upper_95, t
            )
            outcome, message = check_interval_threshold(name, value, t, iv)
            assert outcome is expected, (name, value, t, iv)
            assert (message == "") is (expected is ThresholdOutcome.PASS)
            seen.add(expected)
    # The fixture reached every state, so a comparator stuck on one would fail.
    assert seen == {ThresholdOutcome.PASS, ThresholdOutcome.FAIL, ThresholdOutcome.INCONCLUSIVE}


@pytest.mark.parametrize(
    "name,t,inside",
    [
        ("demographic_parity_difference", 0.05, MetricInterval(-0.02, 0.05, -0.03, 0.06, "m")),
        ("disparate_impact_ratio", 0.8, MetricInterval(0.80, 0.95, 0.78, 0.97, "m")),
    ],
)
def test_the_bound_itself_is_within_and_a_straddling_95_is_inconclusive(name, t, inside):
    value = (inside.lower_90 + inside.upper_90) / 2
    assert check_interval_threshold(name, value, t, inside)[0] is ThresholdOutcome.PASS
    # Widen the 90% interval just past the bound: the 95% one straddles it.
    nudged = dataclasses.replace(
        inside,
        **(
            {"lower_90": t - 0.001, "lower_95": t - 0.03}
            if name == "disparate_impact_ratio"
            else {"upper_90": t + 0.001, "upper_95": t + 0.03}
        ),
    )
    outcome, message = check_interval_threshold(name, value, t, nudged)
    assert outcome is ThresholdOutcome.INCONCLUSIVE
    assert "could not be verified" in message


@pytest.mark.parametrize(
    "name,value,t,interval",
    [
        # A point BEYOND the tolerance whose 90% interval lies wholly within it.
        ("demographic_parity_difference", 0.06, 0.05, MetricInterval(0.0, 0.04, 0.0, 0.07, "m")),
        ("disparate_impact_difference", -0.15, 0.10, MetricInterval(-0.09, 0.0, -0.2, 0.0, "m")),
        ("disparate_impact_ratio", 0.78, 0.8, MetricInterval(0.81, 0.90, 0.75, 0.95, "m")),
        ("worst_group_accuracy", 0.70, 0.75, MetricInterval(0.76, 0.85, 0.65, 0.90, "m")),
    ],
)
def test_a_point_beyond_the_bound_is_never_passed_by_a_90_interval_that_excludes_it(
    name, value, t, interval
):
    # Before 2026-11-28 each of these returned (PASS, ""), and the gate APPROVED a
    # metric whose own measured value breaches its threshold.
    outcome, message = check_interval_threshold(name, value, t, interval)
    assert outcome is ThresholdOutcome.FAIL
    assert "outside its own 90% interval" in message
    gate = _gate(metric=name, threshold=t)
    decision = gate.evaluate_from_metrics({name: value}, intervals={name: interval})
    assert decision.approved is False
    assert decision.metric_evaluations[0].verdict == VERDICT_BEYOND
    assert gate.create_github_check(decision)["conclusion"] == "failure"
    assert _outcome(name, value, t, interval) is MeasuredOutcome.FAIL


def test_a_point_inside_the_bound_but_outside_its_90_interval_is_inconclusive():
    iv = MetricInterval(0.0, 0.02, 0.0, 0.045, "m")
    outcome, message = check_interval_threshold(DPD, 0.04, 0.05, iv)
    assert outcome is ThresholdOutcome.INCONCLUSIVE
    assert "outside its own 90% interval" in message


_NAN, _INF = float("nan"), float("inf")


def _unusable_intervals():
    healthy = (0.0, 0.03, 0.0, 0.035)
    fields = ("lower_90", "upper_90", "lower_95", "upper_95")
    out = []
    for i, field in enumerate(fields):
        for bad in (_NAN, _INF, -_INF, None, True):
            bounds = list(healthy)
            bounds[i] = bad
            out.append(pytest.param(MetricInterval(*bounds, "m"), id=f"{field}={bad!r}"))
    out += [
        pytest.param(MetricInterval(-_INF, _INF, -_INF, _INF, "m"), id="all-infinite"),
        pytest.param(MetricInterval(0.03, 0.0, 0.0, 0.035, "m"), id="90-reversed"),
        pytest.param(MetricInterval(0.0, 0.03, 0.035, 0.0, "m"), id="95-reversed"),
        pytest.param(MetricInterval(0.0, 0.04, 0.005, 0.035, "m"), id="90-outside-95"),
    ]
    return out


@pytest.mark.parametrize("interval", _unusable_intervals())
@pytest.mark.parametrize("name", ["demographic_parity_difference", "disparate_impact_ratio"])
def test_an_unusable_interval_is_never_a_pass_in_either_direction(interval, name):
    higher = name == "disparate_impact_ratio"
    t = 0.8 if higher else 0.05
    shift = 0.85 if higher else 0.0
    iv = MetricInterval(
        *(
            b + shift if isinstance(b, float) and math.isfinite(b) else b
            for b in (interval.lower_90, interval.upper_90, interval.lower_95, interval.upper_95)
        ),
        "m",
    )
    inside = 0.9 if higher else 0.01
    beyond = 0.6 if higher else 0.2
    outcome, message = check_interval_threshold(name, inside, t, iv)
    assert outcome is ThresholdOutcome.INCONCLUSIVE
    assert "could not be verified" in message
    # A point estimate beyond the bound with no usable interval stays a breach.
    outcome, message = check_interval_threshold(name, beyond, t, iv)
    assert outcome is ThresholdOutcome.FAIL
    assert "point estimate only" in message


@pytest.mark.parametrize("value", [_NAN, _INF, -_INF, None, "0.01", True])
@pytest.mark.parametrize("interval", [None, MetricInterval(0.0, 0.03, 0.0, 0.035, "m")])
def test_an_unmeasured_value_is_could_not_check_with_or_without_an_interval(value, interval):
    outcome, message = check_interval_threshold(DPD, value, 0.05, interval)
    assert outcome is ThresholdOutcome.COULD_NOT_CHECK
    assert message
    assert _outcome(DPD, value, 0.05, interval) is MeasuredOutcome.NOT_MEASURED


def test_no_interval_is_never_a_pass_in_either_direction():
    for name, inside, beyond, t in ((DPD, 0.01, 0.2, 0.05), (DIR, 0.95, 0.5, 0.8)):
        assert check_interval_threshold(name, inside, t, None)[0] is ThresholdOutcome.INCONCLUSIVE
        assert check_interval_threshold(name, beyond, t, None)[0] is ThresholdOutcome.FAIL


def test_metric_interval_is_frozen_and_compares_by_value():
    a = MetricInterval(0.0, 0.03, 0.0, 0.035, "m", note="n")
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.lower_90 = 1.0
    assert a == MetricInterval(0.0, 0.03, 0.0, 0.035, "m", note="n")
    assert a.note == "n" and MetricInterval(0.0, 0.0, 0.0, 0.0, "m").note == ""


def test_to_dict_of_a_healthy_interval_carries_the_bounds_exactly():
    rng = np.random.default_rng(7)
    for _ in range(20):
        lo95, lo90 = sorted(rng.uniform(-0.5, 0.5, 2))
        hi90, hi95 = sorted(rng.uniform(0.5, 1.5, 2))
        iv = MetricInterval(lo90, hi90, lo95, hi95, "newcombe_hybrid_score", note="k=1")
        d = json.loads(json.dumps(iv.to_dict(), allow_nan=False))
        assert d["lower_90"] == pytest.approx(lo90, abs=1e-15)
        assert d["upper_90"] == pytest.approx(hi90, abs=1e-15)
        assert d["lower_95"] == pytest.approx(lo95, abs=1e-15)
        assert d["upper_95"] == pytest.approx(hi95, abs=1e-15)
        assert (d["method"], d["note"], d["problem"]) == ("newcombe_hybrid_score", "k=1", None)


@pytest.mark.parametrize("interval", _unusable_intervals())
def test_to_dict_of_an_unusable_interval_is_strict_json_and_says_why(interval):
    d = interval.to_dict()
    # allow_nan=False is the proof: it refuses NaN and infinity anywhere.
    json.dumps(d, allow_nan=False)
    assert d["problem"], interval
    for field in ("lower_90", "upper_90", "lower_95", "upper_95"):
        raw = getattr(interval, field)
        if isinstance(raw, float) and math.isfinite(raw):
            assert d[field] == pytest.approx(raw)
        else:
            # Not a measurement: None, never a number standing in for one.
            assert d[field] is None, (field, raw)


def test_a_gate_decision_with_an_unusable_supplied_interval_is_strict_json():
    bad = MetricInterval(0.0, _NAN, 0.0, _INF, "caller bootstrap")
    decision = _gate(threshold=0.05).evaluate_from_metrics({DPD: 0.01}, intervals={DPD: bad})
    row = json.loads(json.dumps(decision.to_dict(), allow_nan=False))["metric_evaluations"][0]
    assert row["verdict"] == "inconclusive"
    assert row["interval"]["upper_90"] is None and row["interval"]["upper_95"] is None
    assert "not a measurement" in row["interval"]["problem"]


# --- The decision dict at the JSON boundary, and whether the interval was read ----
#
# 2026-11-28, the two gate findings of the B1 examination. A could-not-check
# evaluation wrote "value": NaN (and the decision's metadata carried the same NaN),
# so json.dumps(decision.to_dict(), allow_nan=False) refused the decision the gate
# exists to publish. And MetricEvaluation.interval kept a caller interval the
# verdict was never read from, with nothing on the record to say so.

PPD = "predictive_parity_difference"


def _strict(d):
    """The decision as a strict JSON reader gets it."""
    return json.loads(json.dumps(d, allow_nan=False))


@pytest.mark.parametrize("bad", [_NAN, _INF, -_INF])
def test_a_could_not_check_value_is_null_in_strict_json_and_still_blocks(bad):
    gate = _gate(threshold=0.05)
    decision = gate.evaluate_from_metrics({DPD: bad}, model_metadata={"name": "m", "auc": _NAN})
    d = _strict(decision.to_dict())
    row = d["metric_evaluations"][0]
    assert "value" in row and row["value"] is None
    assert row["verdict"] == "could_not_check" and row["passed"] is False
    assert d["approved"] is False and d["status"] == "blocked"
    assert d["metadata"]["provided_metrics"][DPD] is None
    # Only floats change: the caller's other metadata is passed through.
    assert d["metadata"]["model_metadata"] == {"name": "m", "auc": None}
    # The object keeps the NaN, so every in-process reader is unchanged.
    assert math.isnan(decision.metric_evaluations[0].value) or math.isinf(
        decision.metric_evaluations[0].value
    )
    assert gate.create_github_check(decision)["conclusion"] == "failure"
    assert _metric_row_state(decision.metric_evaluations[0]) == _ROW_UNMEASURED


def test_a_measured_value_is_still_written_exactly():
    # Control: 4000 of 10000 against 3950 of 10000 is a gap of 0.005.
    yt, yp, a = _selection({"a": (4000, 10000), "b": (3950, 10000)})
    decision = _gate(threshold=0.05).evaluate(yt, yp, a)
    row = _strict(decision.to_dict())["metric_evaluations"][0]
    assert row["value"] == pytest.approx(4000 / 10000 - 3950 / 10000, abs=1e-12)
    assert row["threshold"] == pytest.approx(0.05)
    assert row["verdict"] == "within"


def test_a_nan_baseline_and_a_single_group_are_strict_json():
    gate = _gate(threshold=0.05)
    d = _strict(gate.evaluate_from_metrics({DPD: 0.01}, baseline_metrics={DPD: _NAN}).to_dict())
    assert d["metric_evaluations"][0]["baseline_value"] is None
    assert d["approved"] is False
    yt, yp, a = _selection({"only": (50, 100)})
    d = _strict(gate.evaluate(yt, yp, a).to_dict())
    assert d["approved"] is False
    assert d["metric_evaluations"][0]["value"] is None


def _unmeasurable_frames():
    rng = np.random.default_rng(0)
    a = rng.choice(["x", "y"], 400)
    b = rng.choice(["p", "q"], 400)
    # No positive prediction anywhere: precision is undefined in every group.
    return rng.binomial(1, 0.5, 400), np.zeros(400, dtype=int), {"a": a, "b": b}


def test_a_hierarchical_and_a_policy_decision_with_nothing_measurable_are_strict_json():
    from vfairness.operations.cicd.coverage import CoveragePolicy
    from vfairness.operations.cicd.gate import HierarchicalGateConfig

    yt, yp, attrs = _unmeasurable_frames()
    gate = ModelFairnessGate(metrics=[PPD], thresholds={PPD: 0.1})
    h = _strict(gate.evaluate_hierarchical(yt, yp, attrs).to_dict())
    assert h["approved"] is False
    for level in h["level_results"].values():
        assert level["metric_evaluations"][0]["value"] is None
    policy = CoveragePolicy(
        policy_id="p",
        version="1",
        required_attributes=["a", "b"],
        required_intersections=[("a", "b")],
        required_metrics={PPD: 0.1},
        min_group_size=30,
    )
    decision = gate.evaluate_against_policy(
        policy,
        yt,
        yp,
        attrs,
        hierarchical_config=HierarchicalGateConfig(default_intersection_threshold_multiplier=1.0),
    )
    d = _strict(decision.to_dict())
    assert d["permitted"] is False
    assert [i["value"] for i in d["items"]] == [None, None, None]
    assert {i["outcome"] for i in d["items"]} == {"not_measured"}
    assert gate.create_github_check(decision)["conclusion"] == "failure"


def test_an_interval_the_verdict_was_read_from_says_so():
    yt, yp, a = _selection({"a": (4000, 10000), "b": (3950, 10000)})
    ev = _gate(threshold=0.05).evaluate(yt, yp, a).metric_evaluations[0]
    assert ev.verdict == VERDICT_WITHIN
    assert ev.interval_read is True and ev.interval_problem is None
    row = _strict(ev.to_dict())
    assert row["interval_read"] is True and row["interval_problem"] is None


@pytest.mark.parametrize(
    "value,interval,expected_verdict,why",
    [
        (0.01, MetricInterval(0.03, 0.0, 0.0, 0.04, "caller"), "inconclusive", "lower bound above"),
        (0.01, MetricInterval(0.0, _NAN, 0.0, 0.04, "caller"), "inconclusive", "not a measurement"),
        (0.06, MetricInterval(0.0, 0.04, 0.0, 0.07, "caller"), "beyond", "outside its own 90%"),
        (0.2, MetricInterval(0.0, 0.03, 0.0, 0.04, "caller"), "beyond", "outside its own 90%"),
        (
            _NAN,
            MetricInterval(0.0, 0.03, 0.0, 0.04, "caller"),
            "could_not_check",
            "could not be measured",
        ),
    ],
)
def test_a_caller_interval_the_verdict_was_not_read_from_is_kept_and_says_why(
    value, interval, expected_verdict, why
):
    decision = _gate(threshold=0.05).evaluate_from_metrics({DPD: value}, intervals={DPD: interval})
    ev = decision.metric_evaluations[0]
    assert ev.verdict == expected_verdict
    assert ev.interval is interval  # the caller's interval is not dropped
    assert ev.interval_read is False
    assert why in ev.interval_problem
    row = _strict(decision.to_dict())["metric_evaluations"][0]
    assert row["interval_read"] is False and why in row["interval_problem"]
    assert row["interval"]["method"] == "caller"


def test_no_interval_is_not_read_and_needs_no_reason():
    ev = _gate(threshold=0.05).evaluate_from_metrics({DPD: 0.01}).metric_evaluations[0]
    assert ev.interval is None and ev.interval_read is False and ev.interval_problem is None


def test_a_later_rule_that_withdraws_the_verdict_unmarks_the_interval():
    # A bound nothing can breach: the interval was read (PASS), then the verdict
    # was withdrawn as could-not-check, so it is no longer read off the interval.
    ok = MetricInterval(0.0, 0.03, 0.0, 0.035, "caller")
    ev = _gate(threshold=1.2).evaluate_from_metrics({DPD: 0.01}, intervals={DPD: ok})
    ev = ev.metric_evaluations[0]
    assert ev.verdict == VERDICT_COULD_NOT_CHECK
    assert ev.interval is ok and ev.interval_read is False
    assert ev.interval_problem == ev.message
    # The same on evaluate(), where the gate computed the interval itself.
    yt, yp, a = _selection({"a": (4000, 10000), "b": (3950, 10000)})
    ev = _gate(threshold=1.2).evaluate(yt, yp, a).metric_evaluations[0]
    assert ev.verdict == VERDICT_COULD_NOT_CHECK and ev.interval is not None
    assert ev.interval_read is False and ev.interval_problem == ev.message
    # A group below the minimum size withdraws an inconclusive verdict the same way.
    gate = _gate(threshold=0.10, min_group_size=200)
    ev = gate.evaluate(*_selection({"a": (50, 100), "b": (52, 100)})).metric_evaluations[0]
    assert ev.verdict == VERDICT_COULD_NOT_CHECK and ev.interval is not None
    assert ev.interval_read is False and "minimum group size" in ev.interval_problem
    # Control: a breach read off the interval below the minimum stays read.
    ev = gate.evaluate(*_selection({"a": (70, 100), "b": (30, 100)})).metric_evaluations[0]
    assert ev.verdict == VERDICT_BEYOND
    assert ev.interval_read is True and ev.interval_problem is None


@pytest.mark.parametrize("entry", ["evaluate", "evaluate_from_metrics"])
@pytest.mark.parametrize("case", ["absent", "nan", "no_threshold"])
def test_every_early_refusal_keeps_the_caller_interval_unread(entry, case):
    ok = MetricInterval(0.0, 0.03, 0.0, 0.035, "caller")
    thresholds = {} if case == "no_threshold" else {DPD: 0.05}
    gate = ModelFairnessGate(metrics=[DPD], thresholds=thresholds)
    metrics = {} if case == "absent" else {DPD: _NAN if case == "nan" else 0.01}
    if entry == "evaluate":
        gate.compute_metrics_fn = lambda *_: dict(metrics)
        decision = gate.evaluate(*_selection({"a": (40, 100), "b": (41, 100)}), intervals={DPD: ok})
    else:
        decision = gate.evaluate_from_metrics(metrics, intervals={DPD: ok})
    ev = decision.metric_evaluations[0]
    assert ev.verdict == VERDICT_COULD_NOT_CHECK and decision.approved is False
    assert ev.interval is ok and ev.interval_read is False
    assert ev.interval_problem == ev.message
    _strict(decision.to_dict())
