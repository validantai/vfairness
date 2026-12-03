"""G-20 (text fix) and G-31 / G-58 (scope line) in Pulse's tabular result.

Pulse's adjusted disparity weights each within-stratum rate difference by the
stratum's size and keeps the smallest over the other protected attributes. It
was named ``stratification_mantel_haenszel_min_pooled``, which it is not, and
its 5-point materiality bar was called ``significant``, which a report then
printed as "statistically significant". Nothing in it is a test, and it has no
interval. The row now carries ``material`` (``significant`` stays one release
as an alias with the same value), the method ``stratum_size_weighted_min_gap``
and a note saying what the number is.

The binary result's scope also said "binary decisions only in this release"
while Pulse routes continuous and rank outputs to their own battery.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.operations.pulse.orchestrator import run_pulse


def _run(df, inputs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_pulse(df, inputs).get("data") or {}


def _frame(seed: int, *, explained: bool, n: int = 1600) -> pd.DataFrame:
    """Gender A selected more often than gender B.

    ``explained=False``: the gap is the same in both regions, so it survives
    stratification on region. ``explained=True``: region alone sets the rate
    and gender A sits mostly in the favoured region, so the gap vanishes
    within each region.
    """
    rng = np.random.default_rng(seed)
    half = n // 2
    gender = np.array(["A"] * half + ["B"] * half, dtype=object)
    if explained:
        north_share = np.where(gender == "A", 0.85, 0.15)
        region = np.where(rng.random(n) < north_share, "north", "south")
        p = np.where(region == "north", 0.7, 0.2)
    else:
        region = np.where(rng.random(n) < 0.5, "north", "south")
        p = np.where(gender == "A", 0.65, 0.3)
    pred = rng.binomial(1, p)
    return pd.DataFrame(
        {"gender": gender, "region": region, "prediction": pred, "feature": rng.normal(size=n)}
    )


def _adjusted_row(data, attr):
    rows = [r for r in data.get("adjustedDisparity") or [] if r.get("attribute") == attr]
    assert rows, f"no adjustedDisparity row for {attr}: {data.get('adjustedDisparity')}"
    return rows[0]


@pytest.mark.parametrize("seed", [3, 11])
def test_a_gap_that_survives_stratification_is_material_not_significant(seed):
    data = _run(_frame(seed, explained=False), {"protected_attributes": ["gender", "region"]})
    row = _adjusted_row(data, "gender")
    assert row["adjustedGap"] >= 0.05
    assert row["material"] is True
    # The deprecated alias keeps its old value for one release.
    assert row["significant"] is row["material"]
    assert row["method"] == "stratum_size_weighted_min_gap"
    assert "mantel" not in row["method"].lower()
    note = row["methodNote"].lower()
    assert "size-weighted within-stratum gap" in note
    assert "no test and no interval" in note


@pytest.mark.parametrize("seed", [5, 17])
def test_a_gap_explained_by_another_attribute_is_not_material(seed):
    data = _run(_frame(seed, explained=True), {"protected_attributes": ["gender", "region"]})
    row = _adjusted_row(data, "gender")
    assert row["marginalGap"] >= 0.2
    assert row["adjustedGap"] < 0.05
    assert row["material"] is False
    assert row["significant"] is False
    assert row["strongestMediator"] == "region"
    # The confound entry names the same size-weighted gap, not Mantel-Haenszel.
    pv = next(r for r in data["perVariable"] if r.get("attribute") == "gender")
    methods = {c["method"] for c in pv.get("confoundedBy") or []}
    assert methods == {"stratum_size_weighted_gap"}


def test_the_binary_scope_no_longer_says_binary_decisions_only():
    data = _run(_frame(3, explained=False), {"protected_attributes": ["gender", "region"]})
    not_covered = " ".join((data.get("scope") or {}).get("notCovered") or [])
    assert "binary decisions only" not in not_covered
    assert "continuous and rank outputs" in not_covered
    assert "Multiclass and survival" in not_covered
