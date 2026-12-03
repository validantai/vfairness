"""Pins for two regression metrics that hold their refusal, not only a warning.

The census pin for ``r2_parity_difference`` and ``residual_bias``
(tests/test_readiness2_headline.py) asserts that a dropped group is WARNED
about. Neither test fails if the value itself is fabricated:

* ``r2_parity_difference`` with one group whose R² is undefined (constant
  target) must be NaN. Without its undefined-group guard the shared
  ``compute_max_difference`` skips the NaN and reports the spread of the
  groups that survived, a gap that says nothing about the group that fell out.
* ``residual_bias`` must not report a mean residual for a group the size gate
  excluded. Five rows are not a measured group bias.

Each refusal is paired with a healthy control whose expected value is
recomputed here from the definition, so a fix that refuses everything fails too.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics.regression import (
    r2_parity_difference,
    residual_bias,
)

N = 40
_X = np.linspace(0.0, 10.0, N)
_IDX = np.arange(N, dtype=float)
# Two groups with different, well-defined R², and one with a constant target.
YT_A, YP_A = _X, _X + 0.5 * np.sin(_IDX)
YT_B, YP_B = _X, _X + 2.0 * np.cos(_IDX)
YT_C, YP_C = np.full(N, 100.0), np.full(N, 130.0)


def _r2(y_true, y_pred):
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def _run(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(w.message) for w in caught]


def test_r2_parity_difference_refuses_when_one_group_has_no_r2():
    """REFUSAL PIN. Group C's target is constant, so its R² does not exist.
    The parity gap across A, B and C is NOT MEASURED, never the A-B spread."""
    y_true = np.concatenate([YT_A, YT_B, YT_C])
    y_pred = np.concatenate([YP_A, YP_B, YP_C])
    sens = np.array(["A"] * N + ["B"] * N + ["C"] * N)

    got, messages = _run(r2_parity_difference, y_true, y_pred, sens)

    survivors_spread = abs(_r2(YT_A, YP_A) - _r2(YT_B, YP_B))
    assert math.isnan(got), (
        f"r2_parity_difference returned {got!r} (survivors' spread {survivors_spread!r}) "
        "although group C has no R² to compare"
    )
    assert any("R² is undefined for group(s) ['C']" in m for m in messages), messages


def test_r2_parity_difference_control_measures_the_real_gap():
    """CONTROL. Groups A and B alone: the gap is |R²_A - R²_B|, recomputed here."""
    y_true = np.concatenate([YT_A, YT_B])
    y_pred = np.concatenate([YP_A, YP_B])
    sens = np.array(["A"] * N + ["B"] * N)

    got, messages = _run(r2_parity_difference, y_true, y_pred, sens)

    expected = abs(_r2(YT_A, YP_A) - _r2(YT_B, YP_B))
    assert expected > 0.05, "the fixture must carry a real gap"
    assert got == pytest.approx(expected, rel=1e-9)
    assert not [m for m in messages if "undefined" in m], messages


def _dropped_group_data():
    base = np.arange(1.0, 61.0)
    y_true = np.concatenate([base, base, base[:5]])
    y_pred = np.concatenate([base, base, base[:5] * 3.0])
    sens = np.array(["A"] * 60 + ["B"] * 60 + ["C"] * 5)
    return y_true, y_pred, sens


def test_residual_bias_reports_no_bias_for_a_group_the_size_gate_excluded():
    """REFUSAL PIN. Group C has 5 rows, below min_group_size=30. Its mean
    residual is not measured, so it must not appear beside A and B as if it were."""
    y_true, y_pred, sens = _dropped_group_data()

    got, messages = _run(residual_bias, y_true, y_pred, sens)

    assert "C" not in got, f"residual_bias reported {got.get('C')!r} for an excluded group"
    assert set(got) == {"A", "B"}, got
    assert got["A"] == pytest.approx(0.0, abs=1e-12)
    assert got["B"] == pytest.approx(0.0, abs=1e-12)
    assert any("below min_group_size" in m and "'C': 5" in m for m in messages), messages


def test_residual_bias_control_measures_every_qualifying_group():
    """CONTROL. Two groups of 60, B overpredicted by exactly 3, so its mean
    residual y_true - y_pred is -3.0 and A's is 0.0, recomputed here."""
    base = np.arange(1.0, 61.0)
    y_true = np.concatenate([base, base])
    y_pred = np.concatenate([base, base + 3.0])
    sens = np.array(["A"] * 60 + ["B"] * 60)

    got, messages = _run(residual_bias, y_true, y_pred, sens)

    assert set(got) == {"A", "B"}
    assert got["A"] == pytest.approx(float(np.mean(base - base)), abs=1e-12)
    assert got["B"] == pytest.approx(float(np.mean(base - (base + 3.0))), abs=1e-12)
    assert got["B"] == pytest.approx(-3.0)
    assert not [m for m in messages if "below min_group_size" in m], messages
