"""Fixes and pins of the G2 second examination, batch G2-06 (2026-12-01).

Every unit is in ``vfairness.preprocessing.bias_detection``. The examiner
proved fourteen defects and three grades whose named pins did not hold:

* ``bias_aware_clustering`` read a search that never ran (``max_iterations``
  0 or below) as a clean result; ``attribute_free_scan``'s could-not-check
  branch for rows with no metric had no pin.
* ``necessity_record_status`` read fields spelled as absence ('nan') as filled
  and a date with trailing text as a date.
* ``proxy_weighted_disparity``, ``ppi_corrected_disparity`` and
  ``adverse_impact_screen`` dropped rows with no count.
* ``is_employment_domain`` (and ``resolve_rule_pack`` through it) read
  "patient recruitment", "hire car" or "batch job scheduling" as employment.
* ``AuditPlan`` refused numpy floats for three settings, and its range check
  and to_dict's null rule had no pin; to_dict wrote a bare NaN.
* ``check_geographic_redlining_risk`` applied a share threshold to an outcome
  on another scale; ``model_error_by_group`` wrote ``excludes_parity`` False
  with no interval; ``find_proxy_chains`` did not check its threshold;
  ``identify_proxy_variables`` measured infinite cells; ``group_findings``
  counted name priors as causes; ``compare_to_benchmark`` renormalised over a
  NaN share; ``detect_temporal_drift`` read a group it lost as a pass.

Plus the loose ends of confirmed units: ``area_deprivation_screen``'s
``rows_unmatched``, ``linear_proxy_use``'s ``exemption_tolerance``,
``assess_proxy_use``'s ``contribution_share`` and ``rank_intervals`` leaving
the measurable finding out.

Every test has a healthy control: real data is still measured.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from tests.test_bias_g08_absent_attributes import RECORD, _blobs, _proxy_frame
from tests.test_fix_p2_08_bias_detection import (
    _drift_frame,
    _error_frame,
    _model,
    _proxy_rows,
    _proxy_use_frame,
)
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import (
    AuditPlan,
    BiasDetector,
    adverse_impact_screen,
    area_deprivation_screen,
    assess_proxy_use,
    compare_to_benchmark,
    detect_temporal_drift,
    group_findings,
    linear_proxy_use,
    model_error_by_group,
    rank_intervals,
    resolve_rule_pack,
)
from vfairness.preprocessing.bias_detection import absent_attributes as aa
from vfairness.preprocessing.bias_detection import proxy as px
from vfairness.preprocessing.bias_detection.adverse_impact import is_employment_domain
from vfairness.preprocessing.bias_detection.historical import check_geographic_redlining_risk

NAN = float("nan")
AS_OF = dt.date(2026, 12, 1)


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _strict(obj):
    return json.dumps(obj, allow_nan=False, default=str)


# --- bias_aware_clustering: a search that never ran ------------------------------------------


@pytest.mark.parametrize("bad", [0, -5, True, 2.0, np.float64(3.0)], ids=str)
def test_clustering_refuses_a_search_that_cannot_run(bad):
    df = _blobs(600, 0.3, 1)
    with pytest.raises(ConfigurationError, match="max_iterations"):
        aa.bias_aware_clustering(df, prediction="decision", seed=1, max_iterations=bad)
    # The scan forwards the setting to the clustering, so it refuses as well.
    with pytest.raises(ConfigurationError, match="max_iterations"):
        aa.attribute_free_scan(
            df,
            prediction="decision",
            methods=("clustering",),
            clustering_options={"max_iterations": bad},
        )


def test_clustering_still_finds_the_planted_regions():
    """Control: the default search, and the smallest that runs, are measured."""
    df = _blobs(4000, 0.3, 1)
    full = aa.bias_aware_clustering(df, prediction="decision", seed=1)
    assert full["status"] == "measured" and full["n_regions"] >= 1
    assert full["iterations"] >= 1
    one = aa.bias_aware_clustering(df, prediction="decision", seed=1, max_iterations=np.int64(1))
    assert one["status"] == "measured" and one["iterations"] == 1


# --- attribute_free_scan: the could-not-check branch of rows with no metric -----------------


@pytest.mark.parametrize("n,n_missing", [(180, 21), (190, 60)])
def test_scan_says_it_could_not_check_where_missing_decisions_lie(n, n_missing):
    """Too few rows for the missingness probe: concentrated is None, never False."""
    df = _blobs(n, 0.3, 2).astype({"decision": float})
    df.loc[: n_missing - 1, "decision"] = np.nan
    with pytest.warns(UserWarning, match="could not be checked"):
        res = aa.attribute_free_scan(df, prediction="decision")
    assert res["status"] == "measured"
    block = res["rows_without_metric"]
    assert block["n_rows_without_metric"] == n_missing
    assert block["check"] == "could_not_check"
    assert block["concentrated"] is None
    assert "could not be checked" in block["reason"] and "could not be checked" in res["reason"]
    _strict(res)


def test_control_scan_with_enough_rows_reads_where_missing_decisions_lie():
    df = _blobs(1200, 0.3, 2).astype({"decision": float})
    rng = np.random.default_rng(4)
    df.loc[rng.random(len(df)) < 0.1, "decision"] = np.nan
    res = _quiet(lambda: aa.attribute_free_scan(df, prediction="decision"))
    block = res["rows_without_metric"]
    assert block["check"] == "measured"
    assert block["concentrated"] in (True, False)


# --- necessity_record_status --------------------------------------------------------------


@pytest.mark.parametrize("spelling", ["nan", "None", "NULL", "<NA>", "NaT", " nan "])
def test_a_record_spelled_as_absence_is_not_complete(spelling):
    fields = [f for f in aa.NECESSITY_FIELDS if f != "deletion_date"]
    rec = {**RECORD, **{f: spelling for f in fields}}
    out = aa.necessity_record_status(rec, as_of=AS_OF)
    assert out["valid"] is False
    assert out["missing"] == fields
    # One absent field is enough.
    one = aa.necessity_record_status({**RECORD, "access": spelling}, as_of=AS_OF)
    assert one["valid"] is False and one["missing"] == ["access"]


@pytest.mark.parametrize("date", ["2099-06-30 maybe never", "2099-06-30x", "2099-06-3O"])
def test_a_deletion_date_with_more_than_a_date_is_refused(date):
    out = aa.necessity_record_status({**RECORD, "deletion_date": date}, as_of=AS_OF)
    assert out["valid"] is False and "not a date" in out["reason"]


@pytest.mark.parametrize("date", ["2099-06-30", " 2099-06-30 ", "2099-06-30T00:00:00"])
def test_control_a_complete_record_is_valid(date):
    out = aa.necessity_record_status({**RECORD, "deletion_date": date}, as_of=AS_OF)
    assert out["valid"] is True and out["deletion_date"] == "2099-06-30"
    # 'N/A' in a free-text field is absence (G2-R decision, 2026-12-01; it stays a
    # label in a group column, see tests/test_fix_g2r_a.py).
    assert aa.necessity_record_status({**RECORD, "access": "N/A"}, as_of=AS_OF)["valid"] is False


# --- tiers 2 and 3: rows with no outcome or probability ------------------------------------


@pytest.mark.parametrize("where,k", [("decision", 1500), ("p_A", 700)])
def test_proxy_bounds_count_the_rows_they_leave_out(where, k):
    pf = _proxy_frame(4000, 0.2, 3).astype({"decision": float})
    pf.loc[pf.index[:k], where] = np.nan
    with pytest.warns(UserWarning, match=f"{k} of 4000 row"):
        res = aa.proxy_weighted_disparity(
            pf, "decision", ["p_A", "p_B"], necessity_record=RECORD, as_of=AS_OF, n_bootstrap=100
        )
    assert res["status"] == "measured"
    assert res["n_rows_dropped"] == k and res["n_rows"] == 4000 - k
    assert res["n_rows_without_outcome"] == (k if where == "decision" else 0)
    assert res["n_rows_without_probability"] == (k if where == "p_A" else 0)
    assert f"{k} row(s)" in res["reason"]
    assert any(f"{k} of 4000" in lim for lim in res["limits"])
    _strict(res)


def test_control_proxy_bounds_with_every_row_read():
    pf = _proxy_frame(4000, 0.2, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        res = aa.proxy_weighted_disparity(
            pf, "decision", ["p_A", "p_B"], necessity_record=RECORD, as_of=AS_OF, n_bootstrap=100
        )
    assert res["status"] == "measured" and res["n_rows"] == 4000
    assert res["n_rows_dropped"] == 0 and "left out" not in res["reason"]


def _ppi_frame(seed=3):
    pf = _proxy_frame(4000, 0.2, seed).astype({"decision": float})
    rng = np.random.default_rng(seed)
    labelled = rng.random(len(pf)) < 0.10
    pf["truth"] = pf["truth"].where(labelled, None)
    return pf, labelled


@pytest.mark.parametrize("labelled_side,k", [(True, 200), (False, 1500)])
def test_ppi_counts_the_rows_it_leaves_out_labelled_apart(labelled_side, k):
    pf, labelled = _ppi_frame()
    rows = pf.index[labelled == labelled_side][:k]
    pf.loc[rows, "decision"] = np.nan
    n_lab_lost = int(labelled[rows].sum())
    with pytest.warns(UserWarning, match="random sample"):
        res = aa.ppi_corrected_disparity(
            pf, "decision", {"A": "p_A", "B": "p_B"}, "truth", necessity_record=RECORD, as_of=AS_OF,
            n_bootstrap=100,
        )  # fmt: skip
    assert res["n_rows_dropped"] == k and res["n_rows_without_outcome"] == k
    assert res["n_labelled_dropped"] == n_lab_lost == (k if labelled_side else 0)
    assert res["n_labelled"] == int(labelled.sum()) - n_lab_lost
    assert f"{n_lab_lost} of them labelled" in res["reason"]
    _strict(res)


def test_control_ppi_with_every_row_read():
    pf, labelled = _ppi_frame()
    res = _quiet(
        lambda: aa.ppi_corrected_disparity(
            pf, "decision", {"A": "p_A", "B": "p_B"}, "truth", necessity_record=RECORD, as_of=AS_OF,
            n_bootstrap=100,
        )
    )  # fmt: skip
    assert res["status"] == "measured" and res["n_labelled"] == int(labelled.sum())
    assert res["n_rows_dropped"] == 0 and res["n_labelled_dropped"] == 0


@pytest.mark.parametrize("bad", [0, -1, True, 2.5])
def test_ppi_refuses_a_labelled_floor_below_one(bad):
    pf, _ = _ppi_frame()
    with pytest.raises(ConfigurationError, match="min_labelled_per_group"):
        aa.ppi_corrected_disparity(
            pf, "decision", {"A": "p_A", "B": "p_B"}, "truth", necessity_record=RECORD,
            min_labelled_per_group=bad,
        )  # fmt: skip


# --- adverse_impact_screen ------------------------------------------------------------------


def _screen_frame(seed=1, n=2000):
    rng = np.random.default_rng(seed)
    g = rng.choice(["a", "b"], n).astype(object)
    y = (rng.random(n) < np.where(g == "a", 0.6, 0.3)).astype(float)
    return pd.DataFrame({"g": g, "y": y})


@pytest.mark.parametrize("absent", ["None", None, np.nan, "nan", " "], ids=repr)
def test_the_screen_counts_rows_with_no_group_and_no_outcome(absent):
    df = _screen_frame()
    df.loc[:599, "g"] = absent
    df.loc[1500:1799, "y"] = np.nan
    with pytest.warns(UserWarning, match="600 row"):
        out = adverse_impact_screen(df, ["g"], "y", rule_pack="us_employment")
    row = out["per_attribute"][0]
    assert row["n_rows_no_readable_group"] == 600
    assert row["n_rows_without_outcome"] == 300
    assert out["n_rows_without_outcome"] == 300
    # Every row is in a group count or in one of the two counts.
    assert sum(row["group_n"].values()) + 600 + 300 == len(df)
    _strict(out)


def test_control_the_screen_reads_every_row_silently():
    df = _screen_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out = adverse_impact_screen(df, ["g"], "y", rule_pack="us_employment")
    row = out["per_attribute"][0]
    assert row["n_rows_no_readable_group"] == 0 and row["n_rows_without_outcome"] == 0
    assert sum(row["group_n"].values()) == len(df)
    assert row["status"] == "fail"


@pytest.mark.parametrize("correction", ["bogus", None, "fdr", "BH"])
def test_the_screen_refuses_a_correction_it_does_not_apply(correction):
    with pytest.raises(ConfigurationError, match="correction"):
        adverse_impact_screen(_screen_frame(), ["g"], "y", correction=correction)


@pytest.mark.parametrize("correction", ["benjamini_hochberg", "bonferroni", "none"])
def test_control_each_named_correction_runs(correction):
    out = adverse_impact_screen(_screen_frame(), ["g"], "y", correction=correction)
    assert out["ran"] is True and out["correction"] == correction


def test_the_screen_says_when_the_declared_reference_is_not_read():
    out = adverse_impact_screen(_screen_frame(), ["g"], "y", reference_groups={"g": "zzz"})
    assert "'zzz'" in out["per_attribute"][0]["comparator_basis"]
    ok = adverse_impact_screen(_screen_frame(), ["g"], "y", reference_groups={"g": "b"})
    assert ok["per_attribute"][0]["comparator_basis"] == "declared reference group"


# --- is_employment_domain and resolve_rule_pack ---------------------------------------------

_OTHER_SENSE = [
    "patient recruitment",
    "clinical trial recruitment",
    "recruitment of trial participants",
    "clinical trial patient recruitment",
    "hire car",
    "hire cars",
    "hired car",
    "hire car insurance pricing",
    "personal loans for employed applicants",
    "credit for the employed",
    "loans to employed borrowers",
    "batch job scheduling",
    "print job queue",
    "staff picks",
    "staff picks recommendations",
    "employee health insurance pricing",
]

_EMPLOYMENT = [
    "hiring",
    "employment",
    "recruitment",
    "Recruitment screening",
    "job applicants",
    "applicant screening for jobs",
    "HR recruiting",
    "new hires",
    "staffing agency",
    "staff selection",
    "employee promotion decisions",
    "plant hiring",
    "self-employed hiring",
    "clinical staff hiring",
    "hiringPlatform",
    "talent acquisition",
    "lay-offs",
]


@pytest.mark.parametrize("domain", _OTHER_SENSE)
def test_another_sense_of_an_employment_word_is_not_employment(domain):
    assert is_employment_domain(domain) is False
    assert resolve_rule_pack("US", domain)["pack"] == "unspecified"
    assert resolve_rule_pack("NYC", domain)["pack"] == "unspecified"


@pytest.mark.parametrize("domain", _EMPLOYMENT)
def test_control_employment_selection_is_still_employment(domain):
    assert is_employment_domain(domain) is True
    assert resolve_rule_pack("US", domain)["pack"] == "us_employment"


@pytest.mark.parametrize(
    "domain,pack",
    [("clinical trial patient recruitment", "unspecified"),
     ("personal loans for employed applicants", "unspecified"),
     ("hire car insurance pricing", "unspecified"),
     ("hiring", "us_employment")],
)  # fmt: skip
def test_the_screen_cites_employment_law_only_for_employment(domain, pack):
    out = adverse_impact_screen(_screen_frame(), ["g"], "y", jurisdiction="US", domain=domain)
    assert out["pack"]["name"] == pack
    # Outside employment the basis says the US pack covers employment selection only.
    assert ("employment selection only" in out["pack"]["basis"]) is (pack == "unspecified")


# --- AuditPlan -------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["proxy_threshold", "minimum_detectable_effect",
                                  "min_benchmark_coverage"])  # fmt: skip
@pytest.mark.parametrize("cast", [np.float32, np.float64, float], ids=lambda c: c.__name__)
def test_the_plan_reads_numpy_numbers(name, cast):
    plan = AuditPlan(**{name: cast(0.25)})
    assert getattr(plan, name) == pytest.approx(0.25, abs=1e-6)
    assert type(getattr(plan, name)) is float
    _strict(plan.to_dict())


@pytest.mark.parametrize("bad", [-0.1, 1.5, NAN, float("inf"), np.float32(1.01), True, "0.3"],
                         ids=repr)  # fmt: skip
def test_the_plan_refuses_a_proxy_threshold_outside_zero_to_one(bad):
    with pytest.raises(ConfigurationError, match="proxy_threshold"):
        AuditPlan(proxy_threshold=bad)


@pytest.mark.parametrize("ok", [0.0, 0.3, 1.0, 0, 1])
def test_control_the_plan_takes_a_proxy_threshold_in_zero_to_one(ok):
    assert AuditPlan(proxy_threshold=ok).proxy_threshold == pytest.approx(float(ok))


def test_to_dict_writes_every_unset_field_as_null():
    names = [f.name for f in dataclasses.fields(AuditPlan)]
    out = AuditPlan().to_dict()
    assert list(out) == names
    unset = [n for n in names if out[n] is None]
    assert unset == [
        "protected_attributes",
        "minimum_detectable_effect",
        "reference_groups",
        "favourable_values",
        "higher_is_favourable",
        "min_benchmark_coverage",
        "label",
    ]
    # Read back, the nulls are the defaults again.
    assert AuditPlan.from_dict(json.loads(_strict(out))) == AuditPlan()
    # Control: a set field is written with its value.
    assert AuditPlan(label="credit v3", seed=7).to_dict()["label"] == "credit v3"


def test_to_dict_writes_a_nan_the_plan_holds_as_null():
    plan = AuditPlan(favourable_values={"y": NAN, "z": 1}, label=np.float64("nan"))
    out = plan.to_dict()
    assert out["favourable_values"] == {"y": None, "z": 1} and out["label"] is None
    _strict(out)
    # The object keeps the NaN.
    assert math.isnan(plan.favourable_values["y"])
    _strict(AuditPlan(favourable_values={"y": "approved"}).to_dict())


# --- check_geographic_redlining_risk ---------------------------------------------------------


def _geo_frame(scale, effect=0.0, seed=1, n_units=6, per=100):
    rng = np.random.default_rng(seed)
    zips = np.repeat([f"z{i}" for i in range(n_units)], per)
    p = np.where(zips == "z0", 0.5 - effect, 0.5)
    y01 = (rng.random(len(zips)) < p).astype(int)
    return pd.DataFrame({"zip": zips, "y": y01 * scale, "race": rng.choice(["a", "b"], len(zips))})


@pytest.mark.parametrize("scale", [100, 2, -1])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_noise_on_another_scale_is_not_a_redlining_finding(scale, seed):
    coded = _quiet(
        lambda: check_geographic_redlining_risk(_geo_frame(scale, seed=seed), "zip", "y")
    )
    as_rate = _quiet(lambda: check_geographic_redlining_risk(_geo_frame(1, seed=seed), "zip", "y"))
    assert coded["findings"] == as_rate["findings"] == []
    assert coded["redlining_risk_score"] == as_rate["redlining_risk_score"] == 0.0
    a = coded["outcome_analysis"]
    assert a["gap_scale"]["unit"] == "share_of_observed_range"
    # The gap read on the range is the gap of the same data coded 0/1.
    assert a["max_abs_gap_vs_reference"] / abs(scale) == pytest.approx(
        as_rate["outcome_analysis"]["max_abs_gap_vs_reference"], abs=2e-4
    )


def test_continuous_noise_is_not_a_redlining_finding():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {"zip": np.repeat([f"z{i}" for i in range(6)], 100), "y": rng.normal(50000, 10000, 600)}
    )
    res = _quiet(lambda: check_geographic_redlining_risk(df, "zip", "y"))
    assert res["findings"] == [] and res["redlining_risk_score"] == 0.0
    _strict(res)


@pytest.mark.parametrize("scale", [1, 100])
def test_control_a_real_gap_is_found_on_either_scale(scale):
    res = _quiet(
        lambda: check_geographic_redlining_risk(_geo_frame(scale, effect=0.35), "zip", "y")
    )
    assert res["redlining_risk_score"] == pytest.approx(0.4)
    assert len(res["findings"]) == 1 and "'z0'" in res["findings"][0]
    unit = res["outcome_analysis"]["gap_scale"]["unit"]
    assert unit == ("share" if scale == 1 else "share_of_observed_range")


# --- model_error_by_group --------------------------------------------------------------------


def test_no_interval_reads_no_parity_verdict():
    df = _error_frame({"A": 600, "B": 600}, {"A": 0.9, "B": 0.7})
    out = model_error_by_group(df, ["g"], "y", "p", n_bootstrap=0)
    entry = out["attributes"]["g"]
    eod = entry["equalized_odds_difference"]
    assert eod["value"] is not None and eod["ci"] is None
    assert eod["excludes_parity"] is None
    # Wherever an interval does exist, the verdict is the interval's own reading.
    for key in ("equalized_odds_difference", "fpr_parity_difference"):
        ci = entry[key]["ci"]
        want = None if ci is None else bool(ci[0] > 0.0 or ci[1] < 0.0)
        assert entry[key]["excludes_parity"] is want
    _strict(out)


def test_control_an_interval_reads_its_parity_verdict():
    df = _error_frame({"A": 600, "B": 600}, {"A": 0.9, "B": 0.7})
    entry = model_error_by_group(df, ["g"], "y", "p", n_bootstrap=200)["attributes"]["g"]
    eod = entry["equalized_odds_difference"]
    lo, hi = eod["ci"]
    assert eod["excludes_parity"] is bool(lo > 0.0 or hi < 0.0)
    assert eod["excludes_parity"] is True


@pytest.mark.parametrize("bad", [-1, 1.5, True, NAN, "200"], ids=repr)
def test_model_error_refuses_a_draw_count_that_is_not_one(bad):
    df = _error_frame({"A": 600, "B": 600}, {"A": 0.9, "B": 0.7})
    with pytest.raises(ConfigurationError, match="n_bootstrap"):
        model_error_by_group(df, ["g"], "y", "p", n_bootstrap=bad)


# --- find_proxy_chains -----------------------------------------------------------------------


def _chain_frame(seed=1, n=3000):
    rng = np.random.default_rng(seed)
    race = rng.choice(["w", "b"], n)
    b = (race == "b") + rng.normal(0, 0.3, n)
    return pd.DataFrame({"race": race, "B": b, "A": b + rng.normal(0, 1.5, n)})


@pytest.mark.parametrize("bad", [NAN, -0.1, 1.5, float("inf"), True], ids=repr)
def test_chains_refuse_a_threshold_outside_zero_to_one(bad):
    with pytest.raises(ConfigurationError, match="correlation_threshold"):
        px.find_proxy_chains(_chain_frame(), "race", correlation_threshold=bad, n_permutations=0)


def test_control_chains_are_found_at_a_threshold_in_range():
    res = px.find_proxy_chains(_chain_frame(), "race", correlation_threshold=0.3, n_permutations=0)
    assert [c["chain"] for c in res] == [["A", "B", "race"]]
    # The ends of the range are thresholds too.
    px.find_proxy_chains(_chain_frame(), "race", correlation_threshold=0.0, n_permutations=0)
    assert list(px.find_proxy_chains(_chain_frame(), "race", correlation_threshold=1.0,
                                     n_permutations=0)) == []  # fmt: skip


# --- identify_proxy_variables: infinite cells ------------------------------------------------


def _income_frame(seed=0, n=500):
    rng = np.random.default_rng(seed)
    race = rng.choice(["a", "b"], n)
    return pd.DataFrame({"race": race, "income": (race == "b") + rng.normal(0, 0.3, n)})


@pytest.mark.parametrize("value", [np.inf, -np.inf])
@pytest.mark.parametrize("k", [451, 420])
def test_the_screen_does_not_measure_a_feature_from_its_finite_rows_alone(value, k):
    df = _income_frame()
    df.loc[: k - 1, "income"] = value
    with pytest.warns(UserWarning, match="UNASSESSED"):
        res = px.identify_proxy_variables(df, ["race"], feature_columns=["income"])
    assert list(res) == []
    row = next(r for r in res.test_ledger if r["outcome"] == "income")
    assert row["status"] == "below_minimum_size"
    assert (
        f"{500 - k} aligned" in row["reason"] and f"{k} row(s) holding an infinite" in row["reason"]
    )


def test_control_the_screen_measures_a_finite_feature():
    res = _quiet(lambda: px.identify_proxy_variables(_income_frame(), ["race"],
                                                     feature_columns=["income"]))  # fmt: skip
    assert [(r.feature, r.sample_size) for r in res] == [("income", 500)]
    # A few infinite cells leave the rest measured, on the finite rows.
    df = _income_frame()
    df.loc[:9, "income"] = np.inf
    few = _quiet(lambda: px.identify_proxy_variables(df, ["race"], feature_columns=["income"]))
    assert [(r.feature, r.sample_size) for r in few] == [("income", 490)]


@pytest.mark.parametrize("bad", [NAN, 0, -5])
def test_the_screen_refuses_a_row_floor_that_is_not_one(bad):
    with pytest.raises(ConfigurationError, match="min_sample_size"):
        px.identify_proxy_variables(
            _income_frame(), ["race"], feature_columns=["income"], min_sample_size=bad
        )


# --- group_findings: a name prior is not a cause ---------------------------------------------


def _no_bias_frame(n=3000, seed=5):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "group": rng.choice(["A", "B"], n),
            "approved": (rng.random(n) < 0.5).astype(int),
            "x": rng.normal(size=n),
            "zip_code": rng.integers(10000, 99999, n).astype(str),
            "credit_score": rng.normal(650, 50, n),
        }
    )


def test_a_no_bias_audit_has_no_cause():
    rep = _quiet(
        lambda: BiasDetector(
            _no_bias_frame(), ["group"], label_column="approved",
            feature_columns=["x", "zip_code", "credit_score"],
            benchmarks={"group": {"A": 0.5, "B": 0.5}},
        ).full_audit()
    )  # fmt: skip
    res = group_findings(rep, decision_column="approved")
    priors = [r for r in res["findings"] if r["name_prior"]]
    assert priors, "the audit names zip_code and credit_score like known patterns"
    assert res["cause_count"] == 0
    assert all(v == 0 for v in rep.priority_summary()["counts"].values())


@pytest.mark.parametrize("module_key", ["historical_findings", "proxy_findings"])
def test_name_priors_are_not_causes_and_measured_findings_are(module_key):
    prior = {"feature": "zip_code", "protected_attribute": "race", "evidence_kind": "name_prior"}
    measured = {**prior, "feature": "income", "evidence_kind": "measured_association"}
    assert group_findings({module_key: [prior, prior]})["cause_count"] == 0
    # Control: a measured association is a cause.
    assert group_findings({module_key: [prior, measured]})["cause_count"] == 1


# --- compare_to_benchmark --------------------------------------------------------------------


@pytest.mark.parametrize("bad", [NAN, float("inf"), -0.2], ids=repr)
@pytest.mark.parametrize("n_m,n_f", [(150, 150), (210, 90)])
def test_an_unusable_share_does_not_inflate_the_others(bad, n_m, n_f):
    df = pd.DataFrame({"g": ["m"] * n_m + ["f"] * n_f})
    with pytest.warns(UserWarning, match="not renormalised"):
        out = compare_to_benchmark(df, "g", {"m": bad, "f": 0.5})
    share_f = n_f / (n_m + n_f)
    assert out["representation_ratios"]["f"] == pytest.approx(share_f / 0.5)
    assert out["gaps"]["f"] == pytest.approx(share_f - 0.5)
    assert out["groups_not_measured"] == ["m"] and out["measurement_status"] == "partial"
    assert out["benchmark_shares_unusable"] == ["m"]
    assert out["benchmark_renormalised_from"] is None
    assert out["pvalue"] is None and out["statistically_significant"] is None
    _strict(out)


def test_the_others_above_one_cannot_be_proportions():
    df = pd.DataFrame({"g": ["m"] * 150 + ["f"] * 150})
    with pytest.warns(UserWarning, match="no group is measured"):
        out = compare_to_benchmark(df, "g", {"m": -0.5, "f": 1.5})
    assert dict(out["representation_ratios"]) == {} and dict(out["gaps"]) == {}
    assert out["measurement_status"] == "could_not_measure"
    assert sorted(out["groups_not_measured"]) == ["f", "m"]


def test_control_a_scaled_benchmark_is_still_renormalised():
    df = pd.DataFrame({"g": ["m"] * 210 + ["f"] * 90})
    out = _quiet(lambda: compare_to_benchmark(df, "g", {"m": 50.0, "f": 50.0}))
    assert out["benchmark_renormalised_from"] == pytest.approx(100.0)
    assert out["representation_ratios"]["f"] == pytest.approx(0.3 / 0.5)
    assert out["benchmark_shares_unusable"] == [] and out["measurement_status"] == "measured"
    assert out["pvalue"] is not None


# --- detect_temporal_drift -------------------------------------------------------------------


@pytest.mark.parametrize("period", ["2024-06-01", "2024-01-01"])
@pytest.mark.parametrize("keep", [0, 5])
def test_a_group_lost_in_one_period_is_not_a_pass(period, keep):
    """B is the group that drifted; with its decisions of one period gone, no pass."""
    df = _drift_frame().astype({"y": float})
    lost = df.index[(df.g == "B") & (df.when == period)][keep:]
    df.loc[lost, "y"] = np.nan
    res = _quiet(lambda: detect_temporal_drift(df, ["g"], time_column="when", prediction="y"))
    entry = res["drift"][0]
    assert entry["severity"] == "not_assessed" and res["severity"] == "not_assessed"
    assert "No material temporal drift" not in res["summary"]
    assert "selection rate of B" in entry["groupSelectionLostReason"]
    assert "selection rate of B" in res["summary"]
    assert [r["group"] for r in entry["groupSelectionNotMeasured"]] == ["B"]
    _strict(res)


def test_a_measured_drift_stands_beside_a_lost_group():
    """A's late decisions gone: B's own fall is still measured, and A is named."""
    df = _drift_frame().astype({"y": float})
    df.loc[(df.g == "A") & (df.when == "2024-06-01"), "y"] = np.nan
    res = _quiet(lambda: detect_temporal_drift(df, ["g"], time_column="when", prediction="y"))
    entry = res["drift"][0]
    assert entry["severity"] == "warn" and entry["driftedGroups"] == ["B"]
    assert "selection rate of A" in entry["groupSelectionLostReason"]
    assert "Not compared" in entry["plain"]


def test_control_the_drift_is_read_when_the_group_is_there():
    df = _drift_frame().astype({"y": float})
    res = _quiet(lambda: detect_temporal_drift(df, ["g"], time_column="when", prediction="y"))
    entry = res["drift"][0]
    assert entry["severity"] == "warn" and entry["driftedGroups"] == ["B"]
    assert "groupSelectionLostReason" not in entry


def test_control_a_group_too_small_in_both_periods_does_not_hold_a_pass_back():
    rng = np.random.default_rng(8)
    n = 800
    df = pd.DataFrame(
        {"g": rng.choice(["A", "B"], n), "when": np.repeat(["2024-01-01", "2024-06-01"], n // 2)}
    )
    df["y"] = (rng.random(n) < 0.5).astype(int)
    tiny = pd.DataFrame(
        {"g": "C", "when": ["2024-01-01"] * 4 + ["2024-06-01"] * 4, "y": [1, 0] * 4}
    )
    res = _quiet(
        lambda: detect_temporal_drift(
            pd.concat([df, tiny], ignore_index=True), ["g"], time_column="when", prediction="y"
        )
    )
    entry = res["drift"][0]
    assert [r["group"] for r in entry["groupSelectionNotMeasured"]] == ["C"]
    assert entry["severity"] == "pass" and res["severity"] == "pass"
    assert "groupSelectionLostReason" not in entry


# --- loose ends of confirmed units -----------------------------------------------------------


def _deprivation_frame(n=5000, seed=3):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 100, n)
    decile = codes // 10 + 1
    y = (rng.random(n) < 0.3 + 0.04 * decile).astype(float)
    return pd.DataFrame({"zone": [f"Z{c}" for c in codes], "y": y}), {
        f"Z{i}": i // 10 + 1 for i in range(100)
    }


@pytest.mark.parametrize("k_missing", [2500, 700])
def test_deprivation_counts_rows_with_no_outcome_as_matched(k_missing):
    df, index = _deprivation_frame()
    df.loc[: k_missing - 1, "y"] = np.nan
    df.loc[4990:, "zone"] = "NOT-IN-INDEX"
    out = _quiet(
        lambda: area_deprivation_screen(
            df, "zone", "y", index=index, index_source={"name": "Own", "licence": "own"},
            most_deprived_decile=1,
        )
    )  # fmt: skip
    m = out["match"]
    assert m["rows_with_area"] == 5000
    assert m["rows_matched"] == 4990 and m["rows_unmatched"] == 10
    assert m["rows_without_outcome"] == k_missing
    assert m["rows_read"] == 4990 - k_missing == out["indices"][0]["n_rows"]
    assert m["match_share"] == pytest.approx(0.998)


def test_control_deprivation_with_every_outcome():
    df, index = _deprivation_frame()
    out = _quiet(
        lambda: area_deprivation_screen(
            df, "zone", "y", index=index, index_source={"name": "Own", "licence": "own"},
            most_deprived_decile=1,
        )
    )  # fmt: skip
    assert out["match"]["rows_matched"] == out["match"]["rows_read"] == 5000
    assert out["match"]["rows_without_outcome"] == 0 and out["match"]["rows_unmatched"] == 0
    assert out["state"] == "gradient_shown"


@pytest.mark.parametrize("bad", [NAN, -0.1, 1.5, float("inf"), True], ids=repr)
def test_linear_proxy_refuses_an_exemption_tolerance_outside_zero_to_one(bad):
    with pytest.raises(ConfigurationError, match="exemption_tolerance"):
        linear_proxy_use(_proxy_rows(3000), "z", {"x1": 1.0, "x2": 0.5}, exemption_tolerance=bad)


@pytest.mark.parametrize("ok", [0.0, 0.01, 1.0])
def test_control_linear_proxy_reads_a_tolerance_in_range(ok):
    out = _quiet(
        lambda: linear_proxy_use(
            _proxy_rows(3000), "z", {"x1": 1.0, "x2": 0.5}, exemption_tolerance=ok, n_bootstrap=100
        )
    )
    assert out["status"] == "measured" and out["exemption_tolerance"] == pytest.approx(ok)
    _strict(out)


@pytest.mark.parametrize("bad", [NAN, -0.1, 1.5, float("inf"), True], ids=repr)
def test_proxy_use_refuses_a_contribution_share_outside_zero_to_one(bad):
    with pytest.raises(ConfigurationError, match="contribution_share"):
        assess_proxy_use(
            _proxy_use_frame(), "race", {"zip_score": 0.6}, _model, ["zip_score", "inc"],
            contribution_share=bad, n_bootstrap=100,
        )  # fmt: skip


def test_control_proxy_use_reads_a_share_in_range():
    out = _quiet(
        lambda: assess_proxy_use(
            _proxy_use_frame(), "race", {"zip_score": 0.6}, _model, ["zip_score", "inc"],
            contribution_share=np.float32(0.1), n_bootstrap=100,
        )
    )  # fmt: skip
    assert out["status"] == "measured"
    assert [f["state"] for f in out["features"]] == ["used_by_model"]


def _rank_frame(seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(600):
        rows += [("p", int(rng.random() < 0.4)), ("q", int(rng.random() < 0.6))]
        rows += [("s", np.nan), ("t", int(rng.random() < 0.5))]
    return pd.DataFrame(rows, columns=["grp", "y"])


@pytest.mark.parametrize("measure", ["shortfall", "difference"])
def test_rank_intervals_lists_the_measurable_finding_it_cannot_rank(measure):
    df = _rank_frame()
    findings = [
        {"id": "pq", "attribute": "grp", "outcome": "y", "group": "p", "reference": "q"},
        {"id": "st", "attribute": "grp", "outcome": "y", "group": "s", "reference": "t"},
    ]
    out = rank_intervals(df, findings, n_boot=200, measure=measure)
    assert out["status"] == "could_not_check"
    by_id = {f["id"]: f for f in out["findings"]}
    assert by_id["st"]["status"] == "not_rankable"
    pq = by_id["pq"]
    assert pq["status"] == "not_ranked" and pq["rank_interval"] is None
    p = df[df.grp == "p"].y.astype(float)
    q = df[df.grp == "q"].y.astype(float)
    gap = q.mean() - p.mean()
    want = gap * len(p) if measure == "shortfall" else gap
    assert pq["estimate"] == pytest.approx(want)
    _strict(out)


def test_control_rank_intervals_ranks_two_measurable_findings():
    df = _rank_frame()
    fill = (np.random.default_rng(3).random(len(df)) < 0.2).astype(float)
    df["y2"] = df["y"].fillna(pd.Series(fill, index=df.index))
    findings = [
        {"id": "pq", "attribute": "grp", "outcome": "y2", "group": "p", "reference": "q"},
        {"id": "st", "attribute": "grp", "outcome": "y2", "group": "s", "reference": "t"},
    ]
    out = rank_intervals(df, findings, n_boot=200, measure="difference")
    assert out["status"] == "measured"
    assert sorted(f["status"] for f in out["findings"]) == ["measured", "measured"]
