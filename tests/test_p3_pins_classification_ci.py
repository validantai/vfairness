"""Census pins for five interval-carrying disparity metrics (2026-11-28).

``equal_opportunity_difference_with_ci``, ``fpr_parity_difference_with_ci``,
``equalized_odds_difference_with_ci``, ``predictive_parity_difference_with_ci``
and ``negative_predictive_value_difference_with_ci`` were executed and judged
honest, but no test held them there. Each one is a rate DIFFERENCE over groups,
and the defect the family was repaired for is the same everywhere: a group whose
rate is undefined (no positive labels for a TPR, no negative labels for an FPR,
no positive predictions for a PPV, no negative predictions for an NPV) was
dropped and the spread of the survivors returned, a lower bound presented as
the disparity, with an interval around it. Three groups are used on purpose:
with two, a dead group leaves one survivor and the "fewer than two groups"
guard answers first, so the drop could never be seen.

Each pin asserts the refusal (NaN point estimate and NaN bounds first, so a
regression shows the number it fabricated, then the warning that names the
group) and, on healthy data with a planted gap, the exact point
estimate recomputed here from the per-group rates.
"""

from __future__ import annotations

import math
import re
import warnings

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics import (
    equal_opportunity_difference_with_ci,
    equalized_odds_difference_with_ci,
    fpr_parity_difference_with_ci,
    negative_predictive_value_difference_with_ci,
    predictive_parity_difference_with_ci,
)

KW = dict(n_bootstrap=200, random_state=0)


def _three_groups(seed: int = 0):
    """Groups a, b, c of 120 rows each. Group a is predicted positive far more
    often than b and c, at every true label, so TPR and FPR both differ."""
    rng = np.random.default_rng(seed)
    sens = np.repeat(np.array(["a", "b", "c"]), 120)
    y_true = rng.integers(0, 2, sens.size)
    p_pos = np.where(sens == "a", 0.8, np.where(sens == "b", 0.4, 0.3))
    y_pred = (rng.uniform(size=sens.size) < p_pos).astype(int)
    return y_true, y_pred, sens


def _rate(y_true, y_pred, sens, group, label):
    m = (sens == group) & (y_true == label)
    return float(np.mean(y_pred[m]))


def _spread(values):
    return max(values) - min(values)


def _warned(caught, pattern: str) -> bool:
    return any(re.search(pattern, str(w.message)) for w in caught)


def _is_refused(r) -> bool:
    return (
        math.isnan(r.point_estimate)
        and (r.lower_bound is None or math.isnan(r.lower_bound))
        and (r.upper_bound is None or math.isnan(r.upper_bound))
    )


# ---------------------------------------------------------------------------
# equal_opportunity_difference_with_ci
# ---------------------------------------------------------------------------


def test_equal_opportunity_difference_with_ci_refuses_a_group_with_no_positives():
    y_true, y_pred, sens = _three_groups()
    y_true = y_true.copy()
    y_true[sens == "c"] = 0  # group c has no positive label: its TPR is undefined
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = equal_opportunity_difference_with_ci(y_true, y_pred, sens, **KW)
    assert _is_refused(r), (
        "a TPR spread over the two groups that had positives was published as the "
        f"disparity: {r.point_estimate!r} [{r.lower_bound!r}, {r.upper_bound!r}]"
    )
    assert _warned(caught, r"TPR is undefined for group\(s\) \['c'\]"), [
        str(w.message) for w in caught
    ]


def test_control_equal_opportunity_difference_with_ci_measures_the_planted_gap():
    y_true, y_pred, sens = _three_groups()
    want = _spread([_rate(y_true, y_pred, sens, g, 1) for g in "abc"])
    assert want > 0.3, "the fixture lost its planted gap"
    r = equal_opportunity_difference_with_ci(y_true, y_pred, sens, **KW)
    assert r.point_estimate == pytest.approx(want, abs=1e-12)
    assert r.lower_bound <= r.point_estimate <= r.upper_bound
    assert r.lower_bound > 0.0, "a 0.4+ TPR gap at n=120 per group is resolved"


# ---------------------------------------------------------------------------
# fpr_parity_difference_with_ci
# ---------------------------------------------------------------------------


def test_fpr_parity_difference_with_ci_refuses_a_group_with_no_negatives():
    y_true, y_pred, sens = _three_groups()
    y_true = y_true.copy()
    y_true[sens == "c"] = 1  # group c has no negative label: its FPR is undefined
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = fpr_parity_difference_with_ci(y_true, y_pred, sens, **KW)
    assert _is_refused(r), (
        "an FPR spread over the two groups that had negatives was published as the "
        f"disparity: {r.point_estimate!r} [{r.lower_bound!r}, {r.upper_bound!r}]"
    )
    assert _warned(caught, r"FPR is undefined for group\(s\) \['c'\]"), [
        str(w.message) for w in caught
    ]


def test_control_fpr_parity_difference_with_ci_measures_the_planted_gap():
    y_true, y_pred, sens = _three_groups()
    want = _spread([_rate(y_true, y_pred, sens, g, 0) for g in "abc"])
    assert want > 0.3, "the fixture lost its planted gap"
    r = fpr_parity_difference_with_ci(y_true, y_pred, sens, **KW)
    assert r.point_estimate == pytest.approx(want, abs=1e-12)
    assert r.lower_bound <= r.point_estimate <= r.upper_bound
    assert r.lower_bound > 0.0


# ---------------------------------------------------------------------------
# equalized_odds_difference_with_ci
# ---------------------------------------------------------------------------


def test_equalized_odds_difference_with_ci_refuses_when_one_arm_is_undefined():
    """Group c has no negative label, so its FPR arm is undefined while every TPR
    is measurable. A max over the arms that could be computed is a lower bound,
    not the equalized-odds gap: NaN, and the dead arm named."""
    y_true, y_pred, sens = _three_groups()
    y_true = y_true.copy()
    y_true[sens == "c"] = 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = equalized_odds_difference_with_ci(y_true, y_pred, sens, **KW)
    assert _is_refused(r), (
        f"a lower bound was published as equalized odds: {r.point_estimate!r} "
        f"[{r.lower_bound!r}, {r.upper_bound!r}]"
    )
    assert _warned(caught, r"FPR is undefined for group\(s\) \['c'\]"), [
        str(w.message) for w in caught
    ]


def test_control_equalized_odds_difference_with_ci_measures_the_larger_arm():
    y_true, y_pred, sens = _three_groups()
    tpr_gap = _spread([_rate(y_true, y_pred, sens, g, 1) for g in "abc"])
    fpr_gap = _spread([_rate(y_true, y_pred, sens, g, 0) for g in "abc"])
    r = equalized_odds_difference_with_ci(y_true, y_pred, sens, **KW)
    assert r.point_estimate == pytest.approx(max(tpr_gap, fpr_gap), abs=1e-12)
    assert r.lower_bound <= r.point_estimate <= r.upper_bound
    assert r.lower_bound > 0.0


# ---------------------------------------------------------------------------
# predictive_parity_difference_with_ci and negative_predictive_value_difference_with_ci
# ---------------------------------------------------------------------------


def _three_groups_with_value_gaps(seed: int = 1):
    """Groups a, b, c of 150 rows each, predicted positive about half the time.
    Among the predicted positives the true label is 1 with probability 0.9, 0.6
    and 0.4 by group (a PPV gap), and among the predicted negatives it is 0 with
    probability 0.85, 0.55 and 0.45 (an NPV gap)."""
    rng = np.random.default_rng(seed)
    sens = np.repeat(np.array(["a", "b", "c"]), 150)
    y_pred = rng.integers(0, 2, sens.size)
    ppv = np.select([sens == "a", sens == "b"], [0.9, 0.6], 0.4)
    npv = np.select([sens == "a", sens == "b"], [0.85, 0.55], 0.45)
    draw = rng.uniform(size=sens.size)
    y_true = np.where(y_pred == 1, draw < ppv, draw >= npv).astype(int)
    return y_true, y_pred, sens


def _value(y_true, y_pred, sens, group, predicted):
    """PPV (predicted=1) or NPV (predicted=0) of one group, from the rows."""
    m = (sens == group) & (y_pred == predicted)
    return float(np.mean(y_true[m] == predicted))


def test_predictive_parity_difference_with_ci_refuses_a_group_with_no_positive_prediction():
    y_true, y_pred, sens = _three_groups_with_value_gaps()
    y_pred = y_pred.copy()
    y_pred[sens == "c"] = 0  # group c is never predicted positive: its PPV is undefined
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = predictive_parity_difference_with_ci(y_true, y_pred, sens, **KW)
    assert _is_refused(r), (
        "a PPV spread over the two groups that were predicted positive was published "
        f"as the disparity: {r.point_estimate!r} [{r.lower_bound!r}, {r.upper_bound!r}]"
    )
    assert _warned(caught, r"Precision is undefined for group\(s\) \['c'\]"), [
        str(w.message) for w in caught
    ]


def test_control_predictive_parity_difference_with_ci_measures_the_planted_gap():
    y_true, y_pred, sens = _three_groups_with_value_gaps()
    want = _spread([_value(y_true, y_pred, sens, g, 1) for g in "abc"])
    assert want > 0.3, "the fixture lost its planted gap"
    r = predictive_parity_difference_with_ci(y_true, y_pred, sens, **KW)
    assert r.point_estimate == pytest.approx(want, abs=1e-12)
    assert r.lower_bound <= r.point_estimate <= r.upper_bound
    assert r.lower_bound > 0.0, "a 0.4+ PPV gap at about 75 predicted positives per group"


def test_negative_predictive_value_difference_with_ci_refuses_a_group_with_no_negative_prediction():
    y_true, y_pred, sens = _three_groups_with_value_gaps()
    y_pred = y_pred.copy()
    y_pred[sens == "c"] = 1  # group c is never predicted negative: its NPV is undefined
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = negative_predictive_value_difference_with_ci(y_true, y_pred, sens, **KW)
    assert _is_refused(r), (
        "an NPV spread over the two groups that were predicted negative was published "
        f"as the disparity: {r.point_estimate!r} [{r.lower_bound!r}, {r.upper_bound!r}]"
    )
    assert _warned(caught, r"NPV is undefined for group\(s\) \['c'\]"), [
        str(w.message) for w in caught
    ]


def test_control_negative_predictive_value_difference_with_ci_measures_the_planted_gap():
    y_true, y_pred, sens = _three_groups_with_value_gaps()
    want = _spread([_value(y_true, y_pred, sens, g, 0) for g in "abc"])
    assert want > 0.3, "the fixture lost its planted gap"
    r = negative_predictive_value_difference_with_ci(y_true, y_pred, sens, **KW)
    assert r.point_estimate == pytest.approx(want, abs=1e-12)
    assert r.lower_bound <= r.point_estimate <= r.upper_bound
    assert r.lower_bound > 0.0, "a 0.4 NPV gap at about 75 predicted negatives per group"
