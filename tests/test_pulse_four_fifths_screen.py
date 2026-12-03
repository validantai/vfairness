"""G-46 follow-up: Pulse's per-variable four-fifths ratio is the library's
adverse-impact screen ratio, so Pulse and the scan report one number.

Before this change Pulse computed worst / best over its own pool: groups of
at least min_group rows, else the interpretable groups below it; it ignored a
declared reference group; and it read 0.0 ("total exclusion") when no group
had a favourable outcome.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.operations.pulse.orchestrator import _per_variable
from vfairness.preprocessing.bias_detection import adverse_impact_screen


def _decisions(spec, seed=0):
    """spec: {group: (n, favourable share)} -> (groups, decisions)."""
    rng = np.random.default_rng(seed)
    g, y = [], []
    for name, (n, p) in spec.items():
        g += [name] * n
        y += list((rng.random(n) < p).astype(int))
    return np.array(g, dtype=object), np.array(y, dtype=float)


def _row(spec, **kw):
    g, y = _decisions(spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _per_variable(pd.DataFrame({"a": g}), "a", y, None, **kw), g, y


def _screen(g, y, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = adverse_impact_screen(
            pd.DataFrame({"a": g, "d": y}), ["a"], "d", favourable=1.0, n_min=30, **kw
        )
    return res["per_attribute"][0]


def test_the_ratio_is_the_screens():
    spec = {"A": (400, 0.6), "B": (300, 0.42), "C": (200, 0.5)}
    row, g, y = _row(spec)
    screen = _screen(g, y)
    assert row["fourFifthsRatio"] == pytest.approx(screen["ratio"], abs=1e-12)
    basis = row["fourFifthsBasis"]
    assert basis["source"] == "adverse_impact_screen"
    assert basis["comparatorGroup"] == screen["comparator_group"] == "A"
    assert basis["lowestGroup"] == screen["lowest_group"] == "B"
    assert row["effectSizeH"] == pytest.approx(abs(screen["cohens_h"]), abs=1e-12)


def test_a_declared_reference_group_is_the_comparator():
    spec = {"A": (400, 0.6), "B": (300, 0.42), "C": (200, 0.5)}
    row, g, y = _row(spec, reference_override="C")
    screen = _screen(g, y, reference_groups={"a": "C"})
    assert row["fourFifthsBasis"]["comparatorGroup"] == "C"
    assert row["fourFifthsRatio"] == pytest.approx(screen["ratio"], abs=1e-12)


def test_groups_below_the_minimum_give_no_ratio_not_one_from_small_groups():
    # Two groups of 20: Pulse used to fall back to them and read a ratio.
    row, _g, _y = _row({"A": (20, 0.6), "B": (20, 0.2)}, min_group=30)
    assert row["fourFifthsRatio"] is None
    assert "at least 30 rows" in row["fourFifthsNotComputedReason"]
    assert row["fourFifthsBasis"] is None


def test_no_favourable_outcome_anywhere_is_not_total_exclusion():
    row, _g, _y = _row({"A": (100, 0.0), "B": (100, 0.0)})
    assert row["fourFifthsRatio"] is None
    # The screen reads no ratio (one decision value only), and says why.
    assert "distinct value" in row["fourFifthsNotComputedReason"]
    assert row["tone"] != "critical"
