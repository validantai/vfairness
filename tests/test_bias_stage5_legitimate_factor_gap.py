"""G-22: the governed legitimate-factor regression for a continuous outcome.

Reference parity of the group coefficient, its standard error and its
p-value with statsmodels OLS; the rating against the limit and the target as
the FOGE Logib Module 1 guideline (2026.2) states it; the refusals; the EU raw
gap with both readings of the 5% boundary.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics.regression import (
    LEGITIMATE_FACTOR_GAP_STATEMENT,
    LegitimateFactor,
    LegitimateFactorSet,
    legitimate_factor_gap,
)

FS = LegitimateFactorSet(
    "pay, company-wide",
    "2026.1",
    (
        LegitimateFactor("education", "education level", "categorical"),
        LegitimateFactor("service", "years of service"),
        LegitimateFactor("experience", "potential experience", squared=True),
        LegitimateFactor("level", "level of requirements", "categorical"),
    ),
)


def _pay(n=2000, effect=0.0, seed=0, noise=0.15):
    rng = np.random.default_rng(seed)
    g = np.where(np.arange(n) % 20 < 9, "F", "M")
    f = g == "F"
    edu = rng.integers(1, 9, n)
    svc = rng.integers(0, 30, n)
    exp_ = svc + rng.integers(0, 15, n)
    lvl = np.clip(rng.integers(1, 5, n) - (f & (rng.random(n) < 0.3)), 1, 4)
    log_pay = (
        8
        + 0.05 * (9 - edu)
        + 0.01 * svc
        + 0.015 * exp_
        - 0.0002 * exp_**2
        + 0.08 * lvl
        + effect * f
        + rng.normal(0, noise, n)
    )
    df = pd.DataFrame(
        {"education": edu, "service": svc, "experience": exp_, "level": lvl, "cat": lvl > 2}
    )
    return np.exp(log_pay), g, df


def test_the_coefficient_matches_statsmodels_ols():
    sm = pytest.importorskip("statsmodels.api")
    y, g, df = _pay(800, effect=-0.04, seed=1)
    res = legitimate_factor_gap(y, g, FS, data=df, focal="F")
    X = pd.get_dummies(df[["education", "level"]].astype(str), drop_first=True, dtype=float).assign(
        service=df["service"], experience=df["experience"], exp2=df["experience"] ** 2
    )
    X["F"] = (g == "F").astype(float)
    fit = sm.OLS(np.log(y), sm.add_constant(X)).fit()
    c = res["coefficient"]
    assert c["value"] == pytest.approx(fit.params["F"], abs=1e-10)
    assert c["se"] == pytest.approx(fit.bse["F"], rel=1e-8)
    assert c["pvalue"] == pytest.approx(fit.pvalues["F"], rel=1e-6)
    assert c["df"] == int(fit.df_resid)
    assert res["r_squared"] == pytest.approx(fit.rsquared, abs=1e-10)


def test_a_seven_percent_gap_is_red_and_says_which_way():
    y, g, df = _pay(4000, effect=-0.07, seed=2)
    res = legitimate_factor_gap(y, g, FS, data=df, focal="F")
    assert (res["status"], res["mark"]) == ("limit_exceeded", "red")
    assert res["direction"] == "focal_lower"
    lo, hi = res["coefficient"]["ci"]
    assert lo <= -0.07 <= hi


def test_a_three_percent_gap_is_amber_not_red():
    y, g, df = _pay(8000, effect=-0.035, seed=3)
    res = legitimate_factor_gap(y, g, FS, data=df, focal="F")
    assert (res["status"], res["mark"]) == ("target_exceeded", "amber")


def test_the_limit_applies_in_both_directions():
    y, g, df = _pay(4000, effect=0.07, seed=4)
    res = legitimate_factor_gap(y, g, FS, data=df, focal="F")
    assert res["status"] == "limit_exceeded"
    assert res["direction"] == "focal_higher"


def test_a_large_gap_that_is_not_significant_is_not_flagged():
    y, g, df = _pay(120, effect=-0.06, seed=5, noise=0.6)
    res = legitimate_factor_gap(y, g, FS, data=df, focal="F")
    assert res["significant"] is False
    assert res["status"] == "not_flagged" and res["mark"] == "none"


def test_pay_that_follows_the_factors_has_a_raw_gap_and_no_flag():
    y, g, df = _pay(4000, effect=0.0, seed=6)
    res = legitimate_factor_gap(y, g, FS, data=df, focal="F", category="cat")
    assert res["status"] == "not_flagged"
    assert res["eu_raw_gap"]["overall"]["gap"] > 0.01
    assert set(res["eu_raw_gap"]["by_category"]) == {"False", "True"}
    assert "could not be confirmed" in res["eu_raw_gap"]["wording_note"]


def test_the_two_readings_of_the_eu_boundary_differ_at_exactly_five_percent():
    y = np.array([95.0] * 60 + [100.0] * 60)
    g = np.array(["F"] * 60 + ["M"] * 60)
    df = pd.DataFrame({"service": np.tile(np.arange(30), 4)})
    fs = LegitimateFactorSet("t", "1", (LegitimateFactor("service", "years of service"),))
    raw = legitimate_factor_gap(y, g, fs, data=df, focal="F")["eu_raw_gap"]["overall"]
    assert raw["gap"] == pytest.approx(0.05)
    assert raw["at_least_5_percent"] is True and raw["more_than_5_percent"] is False


def test_the_exact_reading_is_given_and_can_be_rated():
    y, g, df = _pay(4000, effect=-0.05, seed=7)
    lp = legitimate_factor_gap(y, g, FS, data=df, focal="F")
    ex = legitimate_factor_gap(y, g, FS, data=df, focal="F", effect_scale="exact")
    b = lp["coefficient"]["value"]
    assert lp["effect"]["exact"]["value"] == pytest.approx(np.expm1(b))
    assert ex["effect"]["rated_on"] == "exact"


def test_every_result_echoes_the_set_and_never_claims_compliance():
    y, g, df = _pay(400, seed=8)
    res = legitimate_factor_gap(y, g, FS, data=df, focal="F")
    assert res["factor_set"]["version"] == "2026.1"
    assert res["factor_set"]["factors"][0]["basis"] == "education level"
    assert res["statement"] == LEGITIMATE_FACTOR_GAP_STATEMENT
    assert "not ruled out" in res["reading"]
    assert "compliant" not in str(res).lower()


def test_fewer_than_fifty_valid_records_are_refused():
    y, g, df = _pay(49, seed=9)
    res = legitimate_factor_gap(y, g, FS, data=df, focal="F")
    assert res["status"] == "could_not_check" and res["available"] is False
    assert "49 valid records" in res["reason"]


def test_an_absent_group_and_non_positive_pay_are_handled():
    y, g, df = _pay(200, seed=10)
    absent = legitimate_factor_gap(y, np.array(["M"] * 200), FS, data=df, focal="F")
    assert absent["status"] == "could_not_check"
    y2 = y.copy()
    y2[:5] = 0.0
    res = legitimate_factor_gap(y2, g, FS, data=df, focal="F")
    assert res["n_invalid"] == 5


def test_collinear_factors_are_refused():
    y, g, df = _pay(200, seed=11)
    df = df.assign(service_copy=df["service"])
    fs = LegitimateFactorSet(
        "t",
        "1",
        (LegitimateFactor("service", "a"), LegitimateFactor("service_copy", "b")),
    )
    res = legitimate_factor_gap(y, g, fs, data=df, focal="F")
    assert res["status"] == "could_not_check" and "collinear" in res["reason"]


def test_the_factor_set_is_governed():
    with pytest.raises(ValueError):
        LegitimateFactor("service", "  ")
    with pytest.raises(ValueError):
        LegitimateFactor("service", "x", kind="ordinal")
    with pytest.raises(ValueError):
        LegitimateFactorSet("t", "1", ())
    with pytest.raises(ValueError):
        LegitimateFactorSet("t", "", (LegitimateFactor("a", "b"),))
    with pytest.raises(ValueError):
        LegitimateFactorSet("t", "1", (LegitimateFactor("a", "b"), LegitimateFactor("a", "c")))
    y, g, df = _pay(100, seed=12)
    with pytest.raises(TypeError):
        legitimate_factor_gap(y, g, ["service"], data=df, focal="F")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        legitimate_factor_gap(y, g, FS, data=df, focal="F", target=0.06)


def test_pulse_reads_the_gap_at_equal_factors_only_with_a_written_basis():
    from vfairness.operations.pulse.orchestrator import _legitimate_factor_gap_block

    y, g, df = _pay(2000, effect=-0.07, seed=13)
    work = df.assign(gender=g)
    inputs = {"legitimate_factors": ["education", "service"]}
    none = _legitimate_factor_gap_block(work, y, ["gender"], inputs, "pay", 30)
    assert none["available"] is False and "basis" in none["reason"]
    inputs["legitimateFactorBasis"] = {"education": "education", "service": "service"}
    out = _legitimate_factor_gap_block(work, y, ["gender"], inputs, "pay", 30)
    row = out["perAttribute"][0]
    assert out["available"] is True and out["logOutcome"] is True
    assert (row["focalGroup"], row["comparisonGroup"]) == ("F", "M")
    assert row["mark"] == "red"
    assert out["factorSet"]["version"] == "unversioned"
