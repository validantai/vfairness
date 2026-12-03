"""G-19: every outcome disparity read beside its conditional reading on the
user's legitimate factors, and the two definitions of conditional demographic
disparity offered under their own names.

Before this change the bias detector had no way to take a legitimate factor:
a gap fully explained by a qualification was reported as a marginal gap and
nothing else, and the library's conditional demographic disparity computed
one statistic under the name of another (see docs/DIVERGENCES.md).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics import classification as C
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import BiasDetector


def _legit(n: int, residual: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = np.where(np.arange(n) % 2 == 0, "A", "B").astype(object)
    high = rng.random(n) < np.where(g == "A", 0.7, 0.3)
    p = np.where(high, 0.7, 0.3) - np.where(g == "B", residual, 0.0)
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"group": g, "qualification": np.where(high, "H", "L"), "approved": y})


def _finding(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = BiasDetector(
            df, ["group"], label_column="approved", feature_columns=[], **kw
        ).analyze_disparities()
    return next(r for r in res if r.feature == "approved")


def test_an_explained_gap_is_read_beside_the_margin_not_in_its_place():
    f = _finding(_legit(5000, 0.0, 1), legitimate_factors=["qualification"])
    assert f.disparity_magnitude == pytest.approx(0.16, abs=0.05)
    (c,) = f.conditional_readings
    assert c["factor"] == "qualification"
    assert c["status"] == "not_shown_beyond_factor"
    assert c["conditional_disparity"]["definition"] == "max_within_stratum_rate_gap"
    assert c["conditional_disparity"]["ci"][0] <= 0.0 + 1e-9
    assert c["conditional_disparity_signed"]["definition"] == "wachter_composition"
    assert c["conditional_disparity_signed"]["focal_group"] == "B"
    assert abs(c["conditional_adverse_impact"]["value"]) < 0.05
    assert "After conditioning on qualification" in c["reading"]
    assert f.to_dict()["conditional_readings"][0]["status"] == "not_shown_beyond_factor"


def test_a_gap_that_remains_within_the_factor_is_reported_as_remaining():
    f = _finding(_legit(6000, 0.12, 2), legitimate_factors=["qualification"])
    (c,) = f.conditional_readings
    assert c["status"] == "remains"
    lo, hi = c["conditional_disparity"]["ci"]
    assert lo > 0 and lo <= 0.12 <= hi + 0.02
    assert c["conditional_disparity_signed"]["value"] > 0.05


def test_without_declared_factors_nothing_conditional_is_invented():
    f = _finding(_legit(2000, 0.0, 3))
    assert f.conditional_readings is None


def test_several_factors_are_read_one_by_one_and_together():
    df = _legit(4000, 0.0, 4)
    df["years"] = np.random.default_rng(5).normal(5, 2, len(df))
    f = _finding(df, legitimate_factors=["qualification", "years"])
    names = [c["factor"] for c in f.conditional_readings]
    assert names == ["qualification", "years", "qualification + years"]
    years = f.conditional_readings[1]
    assert "quintiles" in years["strata_basis"]


def test_a_factor_must_be_a_column_and_not_a_protected_attribute():
    df = _legit(200, 0.0, 6)
    with pytest.raises(ConfigurationError):
        BiasDetector(df, ["group"], label_column="approved", legitimate_factors=["nope"])
    with pytest.raises(ConfigurationError):
        BiasDetector(df, ["group"], label_column="approved", legitimate_factors=["group"])


def test_the_wachter_definition_is_signed_and_composition_based():
    # One stratum, 100 rows: A 40 accepted / 10 rejected, B 10 accepted / 40
    # rejected. P(B | rejected) = 0.8, P(B | accepted) = 0.2, so DD = 0.6.
    a = np.array(["A"] * 50 + ["B"] * 50)
    y = np.array([1] * 40 + [0] * 10 + [1] * 10 + [0] * 40)
    s = np.zeros(100, dtype=int)
    v = C.conditional_demographic_disparity(
        y, a, s, definition="wachter_composition", focal_group="B"
    )
    assert v == pytest.approx(0.6, abs=1e-9)
    v_a = C.conditional_demographic_disparity(
        y, a, s, definition="wachter_composition", focal_group="A"
    )
    assert v_a == pytest.approx(-0.6, abs=1e-9)
    # The default is still the unsigned rate gap: 0.8 - 0.2.
    assert C.conditional_demographic_disparity(y, a, s) == pytest.approx(0.6, abs=1e-9)
    with pytest.raises(ValueError):
        C.conditional_demographic_disparity(y, a, s, definition="wachter_composition")
    with pytest.raises(ValueError):
        C.conditional_demographic_disparity(y, a, s, definition="other")


def test_the_wachter_strata_are_pooled_by_their_size():
    # Stratum 1, 100 rows: A 45 accepted / 5 rejected, B 5 / 45, so DD = 0.8.
    # Stratum 2, 1000 rows: both groups at exactly 0.5, so DD = 0.
    a1 = np.array(["A"] * 50 + ["B"] * 50)
    y1 = np.array([1] * 45 + [0] * 5 + [1] * 5 + [0] * 45)
    a2 = np.array(["A"] * 500 + ["B"] * 500)
    y2 = np.array(([1] * 250 + [0] * 250) * 2)
    a = np.concatenate([a1, a2])
    y = np.concatenate([y1, y2])
    s = np.array([1] * 100 + [2] * 1000)
    v = C.conditional_demographic_disparity(
        y, a, s, definition="wachter_composition", focal_group="B"
    )
    assert v == pytest.approx(100 * 0.8 / 1100, abs=1e-9)


def test_the_two_definitions_differ_where_the_paper_says_they_do():
    # Two strata, each 90% A and 10% B. Rates A/B 0.9/0.7 in the first and
    # 0.5/0.3 in the second: the rate gap is 0.2 in both, while the composition
    # statistic is about 0.17 in the first and 0.07 in the second (0.12 pooled).
    rng = np.random.default_rng(7)
    a = np.array((["A"] * 1800 + ["B"] * 200) * 2)
    s = np.array([1] * 2000 + [2] * 2000)
    p = np.where(s == 1, np.where(a == "A", 0.9, 0.7), np.where(a == "A", 0.5, 0.3))
    y = (rng.random(len(a)) < p).astype(int)
    gap = C.conditional_demographic_disparity(y, a, s)
    signed = C.conditional_demographic_disparity(
        y, a, s, definition="wachter_composition", focal_group="B"
    )
    assert gap == pytest.approx(0.2, abs=0.06)
    assert signed == pytest.approx(0.12, abs=0.04)


def test_the_interval_follows_the_definition():
    a = np.array(["A"] * 300 + ["B"] * 300)
    rng = np.random.default_rng(8)
    s = rng.integers(0, 2, 600)
    y = (rng.random(600) < np.where(a == "A", 0.6, 0.4)).astype(int)
    res = C.conditional_demographic_disparity_with_ci(
        y,
        a,
        s,
        n_bootstrap=199,
        random_state=0,
        definition="wachter_composition",
        focal_group="B",
    )
    assert res.lower_bound < res.point_estimate < res.upper_bound
    assert res.lower_bound > 0


class _Captured(BaseException):
    pass


def test_pulse_passes_declared_legitimate_factors(monkeypatch):
    from vfairness.operations.pulse import orchestrator as o
    from vfairness.preprocessing.bias_detection import detector as detector_module

    seen = {}

    class Spy(BiasDetector):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            raise _Captured()

    monkeypatch.setattr(detector_module, "BiasDetector", Spy)
    rng = np.random.default_rng(9)
    n = 400
    df = pd.DataFrame(
        {
            "gender": rng.choice(["m", "f"], n),
            "prediction": rng.integers(0, 2, n),
            "grade": rng.choice(["x", "y"], n),
        }
    )
    with pytest.raises(_Captured):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            o.run_pulse(
                df,
                {
                    "source_kind": "predictive",
                    "protected_attributes": ["gender"],
                    "legitimateFactors": ["grade", "missing_column", "gender"],
                },
            )
    assert seen["legitimate_factors"] == ["grade"]
