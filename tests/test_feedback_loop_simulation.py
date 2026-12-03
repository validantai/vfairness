"""feedback_loop_simulation: the urn model of Ensign et al. (2018).

Healthy input: two groups with different true rates and equal starting shares.
Learning only from what it looked at, the process runs away from the fair share
(it amplifies); with the paper's reweighting it converges to the fair share (it
does not amplify). Degenerate input: equal rates give no systematic direction,
which is not reported as amplification; invalid inputs are refused.
"""

from __future__ import annotations

import pytest

from vfairness.operations.feedback_loop import feedback_loop_simulation

RATES = {"A": 0.6, "B": 0.3}


def test_learning_only_from_what_it_saw_runs_away_from_the_fair_share():
    r = feedback_loop_simulation(
        RATES, n_per_round=100, rounds=60, n_simulations=200, random_state=1
    )
    assert r.fair_share["A"] == pytest.approx(0.6 / 0.9)
    assert r.initial_gap == pytest.approx(0.6 / 0.9 - 0.5)
    # The share of the higher-rate group overshoots its fair share by far.
    assert r.share_mean[-1]["A"] > r.fair_share["A"] + 0.2
    assert r.amplification_interval[0] > r.tolerance
    assert r.verdict == "amplifies"
    assert len(r.share_mean) == 61 and len(r.share_interval) == 61


def test_the_reweighted_update_converges_to_the_fair_share_and_does_not_amplify():
    r = feedback_loop_simulation(
        RATES, update="reweighted", n_per_round=100, rounds=60, n_simulations=200, random_state=1
    )
    assert r.share_mean[-1]["A"] == pytest.approx(r.fair_share["A"], abs=0.03)
    assert r.amplification_interval[1] < r.tolerance
    assert r.verdict == "does_not_amplify"


def test_equal_rates_are_not_reported_as_amplification():
    r = feedback_loop_simulation(
        {"A": 0.4, "B": 0.4}, n_per_round=100, rounds=40, n_simulations=200, random_state=2
    )
    assert r.verdict != "amplifies"
    assert abs(r.share_mean[-1]["A"] - 0.5) < 0.05


def test_the_intervals_bracket_the_means():
    r = feedback_loop_simulation(RATES, rounds=10, n_simulations=100)
    for mean, interval in zip(r.share_mean, r.share_interval):
        for g in r.groups:
            assert interval[g][0] <= mean[g] <= interval[g][1]
    d = r.to_dict()
    assert d["amplification_interval"] == [r.amplification_interval[0], r.amplification_interval[1]]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(true_rates={"A": 0.5}), "two groups"),
        (dict(true_rates={"A": 0.5, "B": 0.0}), r"in \(0, 1\]"),
        (dict(true_rates={"A": 0.5, "B": 1.2}), r"in \(0, 1\]"),
        (dict(initial_share={"A": 0.7, "B": 0.4}), "sum to 1"),
        (dict(initial_share={"A": 1.0}), "exactly the groups"),
        (dict(rounds=0), "at least 1 round"),
        (dict(update="magic"), "update must be"),
    ],
)
def test_refusals(kwargs, match):
    args = dict(true_rates=RATES)
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        feedback_loop_simulation(**args)


def test_reproducible_with_a_seed():
    # 40 runs: the fewest a 95% interval over the runs takes (R-06, 2026-11-30).
    a = feedback_loop_simulation(RATES, rounds=5, n_simulations=40, random_state=4).to_dict()
    b = feedback_loop_simulation(RATES, rounds=5, n_simulations=40, random_state=4).to_dict()
    assert a == b
