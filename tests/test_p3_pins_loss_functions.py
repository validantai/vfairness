"""A pin for DemographicParityLoss that holds its fairness refusal, not its plumbing.

The census pin for this capability (tests/test_audit_wave5_inproc.py) holds the
warmup schedule and the import refusal without torch. Neither fails if the loss
starts calling a batch with ONE group perfect parity: with a single group the
group rate IS the overall rate, so the mean absolute deviation is a structural
0.0 for every possible input, and a penalty of 0.0 marked as assessed reads as
"this batch is fair". The test below holds the refusal on that batch and the
exact penalty on a healthy one, recomputed here from the definition.
"""

from __future__ import annotations

import math
import warnings

import pytest

torch = pytest.importorskip("torch")

from vfairness.in_processing.loss_functions.fairness_losses import (  # noqa: E402
    DemographicParityLoss,
)

Y_PRED = torch.tensor([0.9, 0.8, 0.2, 0.1])
Y_TRUE = torch.tensor([1.0, 1.0, 0.0, 0.0])


def _components(sensitive):
    loss_fn = DemographicParityLoss(lambda_fairness=0.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, components = loss_fn(Y_PRED, Y_TRUE, sensitive, return_components=True)
    return components, [str(w.message) for w in caught]


def test_demographic_parity_loss_refuses_a_single_group_batch():
    """REFUSAL PIN. One group: nothing to compare, so the penalty is NOT MEASURED,
    never a measured 0.0."""
    components, messages = _components(torch.tensor([0.0, 0.0, 0.0, 0.0]))

    assert math.isnan(components.fairness_loss), components.fairness_loss
    assert components.batch_metrics["fairness_penalty_assessed"] is False
    assert components.batch_metrics["fairness_unassessable_reason"] == "single_group"
    assert components.batch_metrics["fairness_groups_compared"] == 0
    # The task loss is untouched by the refusal: only the fairness half is unmeasured.
    assert components.total_loss == pytest.approx(components.task_loss)
    assert any("NOT MEASURED" in m for m in messages), messages


def test_demographic_parity_loss_control_measures_the_real_penalty():
    """CONTROL. Two groups: rates 0.85 and 0.15 around an overall 0.5, so the mean
    absolute deviation is (0.35 + 0.35) / 2 = 0.35, computed here independently."""
    components, messages = _components(torch.tensor([0.0, 0.0, 1.0, 1.0]))

    rate_a = (0.9 + 0.8) / 2
    rate_b = (0.2 + 0.1) / 2
    overall = (0.9 + 0.8 + 0.2 + 0.1) / 4
    expected = (abs(rate_a - overall) + abs(rate_b - overall)) / 2

    assert components.fairness_loss == pytest.approx(expected, rel=1e-5)
    assert components.batch_metrics["fairness_penalty_assessed"] is True
    assert components.batch_metrics["fairness_unassessable_reason"] is None
    assert components.batch_metrics["fairness_groups_compared"] == 2
    assert components.total_loss == pytest.approx(components.task_loss + 0.5 * expected, rel=1e-5)
    assert messages == [], messages
