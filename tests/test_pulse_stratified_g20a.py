"""G-20a: Pulse's adjusted disparity names a reversal and carries the stratified reading.

The fixture ``pulse_simpson_lending.csv`` plants Simpson's pattern in a lending
decision: pooled, women are approved at 45.5% against 60% for men, while
within both age bands women are approved more often (35.3% against 30% at
18-34, 76% against 70% at 35+). Women apply mostly in the younger band, where
everyone is approved less often.

On this data Pulse said "139% explained, residual not material, 14.5 pp to
5.7 pp": the sign change was hidden behind an unsigned number, and the 5-point
materiality bar read the signed gap, so a 5.7-point gap the other way was "not
material". It also showed none of the library's stratified analysis
(Mantel-Haenszel difference and ratio with intervals, CMH and Breslow-Day
tests, the reversal flag, the shortfall), which the plan for G-20 puts in
Pulse's adjusted disparity panel.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics.stratified import stratified_disparity
from vfairness.operations.pulse.orchestrator import run_pulse

FIXTURE = Path(__file__).parent / "fixtures" / "pulse_simpson_lending.csv"

pytest.importorskip("statsmodels")


def _run(df: pd.DataFrame, attrs) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_pulse(df, {"protected_attributes": list(attrs)}).get("data") or {}


@pytest.fixture(scope="module")
def planted() -> pd.DataFrame:
    return pd.read_csv(FIXTURE)


@pytest.fixture(scope="module")
def pulse(planted) -> dict:
    return _run(planted[["gender", "age", "race", "decision"]], ["gender", "age", "race"])


def _row(data: dict, attr: str) -> dict:
    rows = [r for r in data.get("adjustedDisparity") or [] if r.get("attribute") == attr]
    assert rows, f"no adjustedDisparity row for {attr}"
    return rows[0]


def test_the_fixture_holds_the_planted_pattern(planted):
    rate = planted.groupby("gender")["decision"].mean()
    assert rate["female"] == pytest.approx(0.455)
    assert rate["male"] == pytest.approx(0.60)
    within = planted.groupby(["age", "gender"])["decision"].mean().unstack()
    assert (within["female"] > within["male"]).all()


def test_the_reversal_is_named_with_signed_gaps(pulse):
    row = _row(pulse, "gender")
    assert row["focalGroup"] == "female"
    assert row["referenceGroup"] == "male"
    assert row["strongestMediator"] == "age"
    # Focal minus reference: behind in the pool, ahead within age.
    assert row["pooledDifference"] == pytest.approx(-0.145, abs=1e-9)
    assert row["adjustedDifference"] == pytest.approx(0.17 / 3, abs=1e-9)
    assert row["signReversed"] is True
    # The old unsigned fields keep their meaning for stored readers.
    assert row["marginalGap"] == pytest.approx(0.145, abs=1e-9)
    assert row["adjustedGap"] == pytest.approx(-0.17 / 3, abs=1e-9)


def test_a_reversed_gap_of_more_than_5_points_is_material(pulse):
    row = _row(pulse, "gender")
    # 5.7 points the other way clears the 5-point bar, as the note says.
    assert row["material"] is True
    assert row["significant"] is True
    assert row["tone"] == "warn"
    assert "either way" in row["methodNote"]


def test_the_strongest_mediator_is_the_gap_closest_to_zero(pulse):
    row = _row(pulse, "gender")
    per = row["perMediator"]
    assert set(per) == {"age", "race"}
    assert abs(per["age"]) < abs(per["race"])
    assert row["strongestMediator"] == min(per, key=lambda k: abs(per[k]))


def test_the_confound_entry_says_the_gap_turns_round(pulse):
    pv = next(r for r in pulse["perVariable"] if r.get("attribute") == "gender")
    age = next(c for c in pv.get("confoundedBy") or [] if c["attribute"] == "age")
    assert age["signReversed"] is True


def test_the_stratified_reading_is_the_library_reading_with_pooled_beside_it(pulse, planted):
    row = _row(pulse, "gender")
    by = {r["stratifier"]: r for r in row["stratified"]}
    assert set(by) == {"age", "race"}
    age = by["age"]
    direct = stratified_disparity(
        planted["decision"], planted["gender"], planted["age"], focal="female", reference="male"
    )
    assert age["status"] == direct["status"] == "not_shown"
    # Pooled and stratified always together.
    assert age["pooled"]["difference"]["value"] == pytest.approx(-0.145, abs=1e-9)
    lo, hi = age["pooled"]["difference"]["ci"]
    assert hi < 0
    mh = age["stratified"]["risk_difference"]
    assert mh["value"] == pytest.approx(direct["stratified"]["risk_difference"]["value"])
    assert mh["ci"][0] < 0 < mh["ci"][1]
    assert age["stratified"]["risk_ratio"]["value"] > 1
    assert age["stratified"]["odds_ratio"]["value"] > 1
    assert age["tests"]["cmh"]["pvalue"] == pytest.approx(direct["tests"]["cmh"]["pvalue"])
    assert age["tests"]["homogeneity"]["pvalue"] is not None
    # Corrected across the two stratifiers read for gender.
    assert age["tests"]["cmh"]["family_size"] == 2
    assert age["shortfall"]["pooled"]["value"] == pytest.approx(29.0, abs=1e-6)
    assert age["shortfall"]["stratified"]["value"] == pytest.approx(-11.0, abs=1e-6)


def test_the_reversal_summary_names_simpsons_pattern_without_overclaiming(pulse):
    rv = _row(pulse, "gender")["reversal"]
    # The estimates point opposite ways; the reversed gap itself is not shown
    # (CMH p about 0.29), so the tested flag stays down.
    assert rv["estimatesReverse"] is True
    assert rv["flag"] is False
    assert rv["stratifier"] == "age"
    assert "Simpson" in rv["reading"]
    age_row = _row(pulse, "age")
    assert age_row["signReversed"] is False
    assert age_row["reversal"]["estimatesReverse"] is False


def test_with_ten_times_the_data_the_reversal_is_shown(planted):
    big = pd.concat([planted] * 10, ignore_index=True)
    res = stratified_disparity(
        big["decision"], big["gender"], big["age"], focal="female", reference="male"
    )
    assert res["reversal"]["flag"] is True
    assert res["reversal"]["kind"] == "sign_reversal"
    assert res["reversal"]["estimates_reverse"] is True


def test_no_reversal_reads_as_none(planted):
    # Within age, 18-34 against 35+ is behind in both genders and in the pool.
    res = stratified_disparity(
        planted["decision"], planted["age"], planted["gender"], focal="18-34", reference="35+"
    )
    assert res["reversal"]["estimates_reverse"] is False
    assert "Simpson" not in res["reading"]


def _masked_frame(seed: int, n: int = 4000) -> pd.DataFrame:
    """No pooled gap on group, but group B is 10 points behind in each band.

    B sits half in the favoured band, A only 32%, so the pooled rates are 0.45
    and 0.46 while B trails by 10 points within each band.
    """
    rng = np.random.default_rng(seed)
    half = n // 2
    group = np.array(["A"] * half + ["B"] * half, dtype=object)
    hi_share = np.where(group == "A", 0.32, 0.5)
    band = np.where(rng.random(n) < hi_share, "high", "low")
    p = np.where(band == "high", 0.8, 0.3) - np.where(group == "B", 0.1, 0.0)
    return pd.DataFrame({"group": group, "band": band, "prediction": rng.binomial(1, p)})


def test_a_gap_that_pooling_hides_enters_the_record(seed=7):
    data = _run(_masked_frame(seed), ["group", "band"])
    row = _row(data, "group")
    assert row["method"] == "mantel_haenszel_risk_difference"
    assert row["reversal"]["flag"] is True
    assert row["reversal"]["kind"] == "masked_by_pooling"
    assert row["strongestMediator"] == "band"
    assert row["focalGroup"] == "B"
    assert row["adjustedDifference"] < -0.05
    assert row["material"] is True
