"""Pulse reports no bootstrap interval from fewer than 1,000 replications (2026-11-16).

The regression-parity interval of a continuous-score Pulse run was built from 300
bootstrap replications while every other Pulse interval used ``_BOOTSTRAP``
(1,000), the floor the methodology sets for a reported interval. The call is
observed through the library function it reaches, so the pin cannot pass by
reading a constant that the call site does not use.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vfairness.evaluation.vfairness_metrics import regression
from vfairness.operations.pulse import orchestrator
from vfairness.operations.pulse.orchestrator import run_pulse


def _continuous_df(n_per: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    return pd.DataFrame(
        {
            "gender": ["male"] * n_per + ["female"] * n_per,
            "score": np.concatenate(
                [
                    np.clip(rng.normal(0.65, 0.10, n_per), 0.0, 1.0),
                    np.clip(rng.normal(0.45, 0.10, n_per), 0.0, 1.0),
                ]
            ),
            "experience_years": rng.integers(0, 30, 2 * n_per),
        }
    )


def test_the_regression_parity_interval_uses_at_least_1000_replications(monkeypatch):
    seen = []
    real = regression.mean_prediction_difference_with_ci

    def spy(*args, **kwargs):
        seen.append(kwargs.get("n_bootstrap"))
        return real(*args, **kwargs)

    monkeypatch.setattr(regression, "mean_prediction_difference_with_ci", spy)
    result = run_pulse(_continuous_df(), {"protected_attributes": ["gender"]})

    assert seen, "the continuous path did not reach the regression parity interval"
    assert all(n is not None and n >= 1000 for n in seen), seen
    assert seen == [orchestrator._BOOTSTRAP] * len(seen)
    assert orchestrator._BOOTSTRAP >= 1000
    assert result is not None
