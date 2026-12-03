"""G-46: one adverse-impact screen for Pulse and the scan, read under a
jurisdictional rule pack.

Before this change the screen existed twice (the scan handler's own Katz
interval rule, and Pulse's framework and tone functions), and Pulse read an
EMPTY jurisdiction as the United States, so a run that declared nothing was
graded under the EEOC four-fifths rule as US employment law.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest


def _ai():
    from vfairness.preprocessing.bias_detection import adverse_impact

    return adverse_impact


def _frame(n_per_group: int, rate_a: float, rate_b: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = np.array(["A"] * n_per_group + ["B"] * n_per_group, dtype=object)
    y = (rng.random(2 * n_per_group) < np.where(g == "A", rate_a, rate_b)).astype(int)
    return pd.DataFrame({"g": g, "y": y})


def _row(out):
    return out["per_attribute"][0]


# --------------------------------------------------------------- resolution


@pytest.mark.parametrize(
    "jurisdiction,domain,pack",
    [
        (None, "hiring", "unspecified"),
        ("", "employment", "unspecified"),
        ("US", "hiring", "us_employment"),
        ("United States", "recruitment", "us_employment"),
        ("US", "lending", "unspecified"),
        ("NYC", "employment", "nyc_ll144"),
        ("CH", None, "ch"),
        ("Switzerland", "lending", "ch"),
        ("DE", "hiring", "eu_uk"),
        ("UK", None, "eu_uk"),
        (["US", "DE"], "hiring", "unspecified"),
        ("Mars", None, "unspecified"),
    ],
)
def test_a_jurisdiction_resolves_to_its_rule_pack(jurisdiction, domain, pack):
    assert _ai().resolve_rule_pack(jurisdiction, domain)["pack"] == pack


def test_an_empty_jurisdiction_is_not_read_as_us_employment_in_pulse():
    from vfairness.operations.pulse import orchestrator as o

    fw = o._legal_screen_framework("hiring", "")
    assert fw["pack"] == "unspecified"
    assert fw["mode"] == "ratio_is_heuristic"
    assert "EEOC" not in fw["framework"]
    us = o._legal_screen_framework("hiring", "US")
    assert us["pack"] == "us_employment" and us["mode"] == "ratio_drives_severity"
    assert "1607.4(D)" in us["framework"]
    ch = o._legal_screen_framework("", "CH")
    assert ch["pack"] == "ch" and "Switzerland" in ch["framework"]
    block = o.build_legal_framework_block("hiring", "")
    assert block["pack"] == "unspecified" and block["packBasis"]


def test_pulse_tone_is_the_library_rule():
    from vfairness.operations.pulse import orchestrator as o

    tone = _ai().adverse_impact_tone
    us = o._legal_screen_framework("hiring", "US")
    generic = o._legal_screen_framework("hiring", "")
    cases = [
        (0.70, False, 0.35, 0.5, None),
        (0.45, True, 0.2, 0.45, 0.6),
        (0.75, False, 0.3, 0.4, 0.1),
        (0.0, False, 0.0, 0.5, None),
        (0.95, True, 0.45, 0.47, 0.05),
    ]
    for ratio, sig, worst, best, h in cases:
        for fw in (us, generic):
            assert o._disparity_tone(ratio, sig, worst, best, fw, h) == tone(
                ratio, sig, worst, best, fw, h
            )
    assert tone(0.70, False, 0.35, 0.5, us) == "warn"
    assert tone(0.70, False, 0.35, 0.5, generic) == "pass"


def test_pulse_target_ratio_reads_the_shared_clamp():
    from vfairness.operations.pulse import regulatory as r

    assert r.clamp_target_ratio(None) == pytest.approx(0.8)
    assert r.clamp_target_ratio(True) == pytest.approx(0.8)
    assert r.clamp_target_ratio("0.9") == pytest.approx(0.9)
    assert r.clamp_target_ratio(3) == pytest.approx(1.0)
    assert r.clamp_target_ratio(0.1) == pytest.approx(0.5)


# ------------------------------------------------------------------- packs


def test_us_employment_needs_significance_below_the_mark():
    screen = _ai().adverse_impact_screen
    small = _row(screen(_frame(40, 0.5, 0.35, 1), ["g"], "y", rule_pack="us_employment"))
    assert small["ratio"] < 0.8
    assert small["significant_after_correction"] is False
    assert small["status"] == "inconclusive"
    assert "small numbers" in small["status_reason"]
    big = _row(screen(_frame(2000, 0.5, 0.3, 2), ["g"], "y", rule_pack="us_employment"))
    assert big["status"] == "fail"
    sd = big["standard_deviations"]
    assert sd["gates"] is False and sd["value"] < -3


def test_us_employment_puts_a_significant_practical_gap_above_the_mark_up_for_review():
    out = _ai().adverse_impact_screen(
        _frame(5000, 0.9, 0.75, 3), ["g"], "y", rule_pack="us_employment"
    )
    r = _row(out)
    assert r["ratio"] >= 0.8
    assert r["status"] == "review"


@pytest.mark.parametrize("pack", ["nyc_ll144", "ch", "eu_uk"])
def test_packs_without_a_pass_mark_publish_the_ratio(pack):
    out = _ai().adverse_impact_screen(
        _frame(2000, 0.5, 0.2, 4), ["g"], "y", rule_pack=pack, target_ratio=0.9
    )
    r = _row(out)
    assert r["status"] == "reported"
    assert r["threshold"] is None
    assert r["meets_user_target"] is False
    assert set(r["impact_ratios"]) == {"A", "B"}
    assert r["impact_ratios"]["A"] == pytest.approx(1.0)
    assert out["pack"]["citations"]


def test_switzerland_routes_pay_gaps_to_the_equal_pay_method():
    out = _ai().adverse_impact_screen(_frame(200, 0.5, 0.5, 5), ["g"], "y", jurisdiction="CH")
    assert out["pack"]["name"] == "ch"
    assert "Logib" in out["pack"]["pay_gaps"]


def test_unspecified_is_a_heuristic_and_a_user_target_replaces_its_mark():
    screen = _ai().adverse_impact_screen
    out = screen(_frame(5000, 0.5, 0.44, 6), ["g"], "y")
    assert out["pack"]["name"] == "unspecified"
    assert "heuristic" in out["pack"]["reading"]
    assert _row(out)["status"] == "pass"
    strict = screen(_frame(5000, 0.5, 0.44, 6), ["g"], "y", target_ratio=0.95)
    assert strict["pass_mark"] == pytest.approx(0.95)
    assert strict["pass_mark_basis"] == "user target"
    assert _row(strict)["status"] == "fail"


def test_a_declared_reference_group_is_the_comparator():
    df = _frame(1000, 0.5, 0.3, 7)
    df.loc[df.index[:300], "g"] = "C"
    out = _ai().adverse_impact_screen(df, ["g"], "y", reference_groups={"g": "A"})
    r = _row(out)
    assert r["comparator_group"] == "A"
    assert r["comparator_basis"] == "declared reference group"
    assert r["lowest_group"] == "B"


def test_a_declared_adverse_outcome_is_read_the_right_way_round():
    df = _frame(2000, 0.5, 0.3, 8).rename(columns={"y": "default"})
    out = _ai().adverse_impact_screen(df, ["g"], "default", favourable=0)
    r = _row(out)
    assert out["direction_basis"] == "declared"
    assert r["lowest_group"] == "A"


def test_what_the_screen_cannot_read_is_said():
    screen = _ai().adverse_impact_screen
    df = _frame(20, 0.5, 0.5, 9)
    assert _row(screen(df, ["g"], "y"))["status"] == "could_not_check"
    assert screen(df, ["g"], "nope")["ran"] is False
    df["three"] = np.arange(len(df)) % 3
    assert screen(df, ["g"], "three")["ran"] is False
    with pytest.raises(ValueError):
        screen(df, ["g"], "y", rule_pack="atlantis")


def test_pulse_publishes_the_library_screen():
    from vfairness.operations.pulse import orchestrator as o

    rng = np.random.default_rng(10)
    n = 600
    g = rng.choice(["m", "f"], n)
    df = pd.DataFrame(
        {
            "gender": g,
            "prediction": (rng.random(n) < np.where(g == "f", 0.3, 0.5)).astype(int),
            "income": rng.normal(0, 1, n),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = o.run_pulse(
            df,
            {
                "source_kind": "predictive",
                "protected_attributes": ["gender"],
                "domain": "hiring",
                "jurisdiction": "US",
            },
        )
    block = res["data"]["adverseImpactScreen"]
    assert block["pack"]["name"] == "us_employment"
    assert block["per_attribute"][0]["protected_attribute"] == "gender"
    assert res["data"]["legalFramework"]["pack"] == "us_employment"
