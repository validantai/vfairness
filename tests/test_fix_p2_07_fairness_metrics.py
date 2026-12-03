"""P2-07 fix wave: the findings the second examiner proved on stratification,
weighting, interval charts, absent attributes, the adverse-impact screen, the
audit plan, the deprivation screen and the audit report.

One block per audited unit. Every block holds a healthy control beside the
defect, so a guard that refused everything would fail too.
"""

from __future__ import annotations

import copy
import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.evaluation.vfairness_metrics import stratified as ST
from vfairness.evaluation.vfairness_metrics import weighting as WT
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import absent_attributes as AA
from vfairness.preprocessing.bias_detection import adverse_impact as AI
from vfairness.preprocessing.bias_detection import deprivation as DEP
from vfairness.preprocessing.bias_detection.audit_plan import AuditPlan
from vfairness.preprocessing.bias_detection.detector import BiasDetector

# ---------------------------------------------------------------------------
# Shared frames
# ---------------------------------------------------------------------------


def _simpson(n: int = 10000, seed: int = 1) -> pd.DataFrame:
    """Group B is favoured within every department and short of A pooled."""
    rng = np.random.default_rng(seed)
    base = np.array([0.7, 0.5, 0.3, 0.15])
    k = rng.integers(0, 4, n)
    b = rng.random(n) < np.array([0.1, 0.2, 0.8, 0.9])[k]
    y = (rng.random(n) < base[k] + np.where(b, 0.06, 0.0)).astype(int)
    return pd.DataFrame(
        {
            "selected": y,
            "group": np.where(b, "B", "A"),
            "department": k,
            "noise": rng.normal(size=n),
        }
    )


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# stratified.correct_across: status and reading follow the corrected p-value
# ---------------------------------------------------------------------------


def test_a_paradox_withdrawn_by_the_correction_is_not_still_asserted():
    df = _simpson()
    real = ST.stratified_disparity(
        df["selected"], df["group"], df["department"], focal="B", reference="A"
    )
    # Control: the real reversal, read alone, is a Simpson's paradox and stays one.
    alone = ST.correct_across([copy.deepcopy(real)], correction="none")[0]
    assert alone["status"] == "found" and alone["reversal"]["kind"] == "sign_reversal"
    assert "Simpson's paradox" in alone["reading"]
    # Three readings at CMH p 0.04: Bonferroni makes each 0.12, so no paradox stands.
    fake = [copy.deepcopy(real) for _ in range(3)]
    for f in fake:
        f["tests"]["cmh"]["pvalue"] = 0.04
    read = ST.correct_across(fake, correction="bonferroni")
    for r in read:
        assert r["tests"]["cmh"]["adjusted_pvalue"] == pytest.approx(0.12)
        assert r["reversal"]["flag"] is False
        assert r["status"] == "not_shown"
        assert r["status_uncorrected"] == "found"
        assert "Simpson's paradox" not in r["reading"]
        assert "after the bonferroni correction" in r["reading"]


def test_correct_across_refuses_a_nan_alpha():
    df = _simpson()
    real = ST.stratified_disparity(
        df["selected"], df["group"], df["department"], focal="B", reference="A"
    )
    with pytest.raises(ConfigurationError):
        ST.correct_across([real], alpha=float("nan"))


# ---------------------------------------------------------------------------
# stratified.stratified_disparity: alpha, confidence and the decision column
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kw", [{"alpha": float("nan")}, {"alpha": 0.0}, {"alpha": -1},
                                {"confidence": float("nan")}, {"confidence": 1.5}])  # fmt: skip
def test_stratified_disparity_refuses_an_unusable_level(kw):
    df = _simpson()
    with pytest.raises(ConfigurationError):
        ST.stratified_disparity(
            df["selected"], df["group"], df["department"], focal="B", reference="A", **kw
        )


def test_a_text_decision_is_read_by_value_and_a_score_is_refused():
    df = _simpson()
    numeric = ST.stratified_disparity(
        df["selected"], df["group"], df["department"], focal="B", reference="A"
    )
    text = ST.stratified_disparity(
        df["selected"].astype(str), df["group"], df["department"], focal="B", reference="A"
    )
    # Control and fix together: "1"/"0" is the same decision as 1/0.
    assert numeric["status"] == text["status"] == "found"
    assert text["tests"]["cmh"]["pvalue"] == pytest.approx(numeric["tests"]["cmh"]["pvalue"])
    assert text["pooled"]["rate_focal"] == pytest.approx(df.loc[df.group == "B", "selected"].mean())
    rng = np.random.default_rng(0)
    score = np.clip(df["selected"] * 0.5 + rng.random(len(df)) * 0.5, 0, 1)
    refused = ST.stratified_disparity(
        score, df["group"], df["department"], focal="B", reference="A"
    )
    assert refused["status"] == "could_not_check" and "two-valued" in refused["reason"]
    three = df["selected"].copy()
    three.iloc[:50] = 2
    refused3 = ST.stratified_disparity(
        three, df["group"], df["department"], focal="B", reference="A"
    )
    assert refused3["status"] == "could_not_check" and "3 distinct values" in refused3["reason"]


def test_a_could_not_check_reading_always_says_why():
    df = _simpson()
    none = ST.stratified_disparity(
        np.zeros(len(df), dtype=int), df["group"], df["department"], focal="B", reference="A"
    )
    assert none["status"] == "could_not_check"
    assert none["reason"] and "no row of either group was selected" in none["reason"]


# ---------------------------------------------------------------------------
# stratified.stratum_labels and the screen
# ---------------------------------------------------------------------------


def test_tied_values_do_not_collapse_into_one_stratum_under_a_five_bin_basis():
    zero_inflated = pd.Series(np.r_[np.zeros(95), np.arange(1, 12)])
    labels, basis = ST.stratum_labels(zero_inflated)
    assert labels.nunique() == 2
    assert basis.startswith("cut into 2 quantile bins") and "5 asked for" in basis
    # The zeros are one stratum and the positive values the other.
    assert labels[:95].nunique() == 1 and labels[95:].nunique() == 1
    # Control: a column without ties keeps the five bins and the basis it had.
    healthy, how = ST.stratum_labels(pd.Series(np.r_[np.arange(100.0), np.nan]))
    assert healthy.nunique() == 5 and healthy.isna().sum() == 1
    assert how == "cut into 5 quantile bins"


def test_an_infinite_value_is_placed_not_raised():
    v = pd.Series(np.r_[np.arange(20.0), np.inf])
    labels, basis = ST.stratum_labels(v)
    assert labels.nunique() == 5 and labels.notna().all()
    assert labels.iloc[-1] == labels.iloc[-2]  # inf sits in the top bin
    assert "1 infinite value" in basis


def test_the_screen_survives_an_infinite_candidate_and_keeps_the_real_reversal():
    df = _simpson(seed=7)
    df["with_inf"] = np.r_[np.arange(len(df) - 1, dtype=float), np.inf]
    res = _quiet(
        ST.stratified_disparity_screen,
        df,
        "selected",
        "group",
        ["department", "with_inf"],
        focal="B",
        reference="A",
    )
    assert res["reversals"] == ["department"]
    assert res["family_size"] == 2
    with pytest.raises(ConfigurationError):
        ST.stratified_disparity_screen(
            df, "selected", "group", ["department"], focal="B", reference="A", alpha=float("nan")
        )


# ---------------------------------------------------------------------------
# visualization.plot_confidence_intervals: no pass band from a bound nobody set
# ---------------------------------------------------------------------------


def _ci_figure(report):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vfairness.evaluation.vfairness_metrics import visualization as V

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax = V.plot_confidence_intervals(report)
    regions = [p for p in ax.patches if p.get_gid() == V.ACCEPTABLE_REGION_GID]
    lines = [ln for ln in ax.lines if len(ln.get_xdata()) == 2 and ln.get_linewidth() == 3]
    colours = [matplotlib.colors.to_hex(ln.get_color()) for ln in lines]
    plt.close("all")
    return V.PALETTES["academic"], regions, colours, [str(w.message) for w in caught]


def test_an_unset_threshold_draws_no_pass_band_and_no_pass_colour():
    entry = {"point_estimate": 0.30, "lower_bound": 0.20, "upper_bound": 0.40}
    pal, regions, colours, msgs = _ci_figure({"metrics_with_ci": {"disparate_impact_ratio": entry}})
    assert regions == []
    assert colours == [pal["neutral"]]
    assert any("no usable threshold" in m for m in msgs)
    # Control: the same interval under the four-fifths minimum fails, with its region.
    pal, regions, colours, _ = _ci_figure(
        {
            "metrics_with_ci": {"disparate_impact_ratio": entry},
            "thresholds_used": {"disparate_impact_ratio": 0.8},
        }
    )
    assert len(regions) == 1 and regions[0].get_x() == pytest.approx(0.8)
    assert colours == [pal["danger"]]


def test_a_difference_without_a_threshold_is_not_green_and_with_one_it_is():
    entry = {"point_estimate": 0.05, "lower_bound": -0.02, "upper_bound": 0.09}
    pal, regions, colours, _ = _ci_figure(
        {"metrics_with_ci": {"demographic_parity_difference": entry}}
    )
    assert regions == [] and colours == [pal["neutral"]]
    pal, regions, colours, _ = _ci_figure(
        {
            "metrics_with_ci": {"demographic_parity_difference": entry},
            "thresholds_used": {"demographic_parity_difference": 0.1},
        }
    )
    assert len(regions) == 1 and colours == [pal["success"]]


def test_an_inverted_interval_is_neutral_and_named():
    pal, _regions, colours, msgs = _ci_figure(
        {
            "metrics_with_ci": {
                "demographic_parity_difference": {
                    "point_estimate": 0.05,
                    "lower_bound": 0.09,
                    "upper_bound": 0.0,
                }
            },
            "thresholds_used": {"demographic_parity_difference": 0.1},
        }
    )
    assert colours == [pal["neutral"]]
    assert any("lower bound above the upper bound" in m for m in msgs)


# ---------------------------------------------------------------------------
# weighting: kish_effective_n, design_group_rates, design_difference,
# design_wald_test
# ---------------------------------------------------------------------------


def test_kish_refuses_weights_it_cannot_read():
    assert WT.kish_effective_n([1, 1, 2, 4]) == pytest.approx(64 / 22)
    assert WT.kish_effective_n([0.5] * 8) == pytest.approx(8.0)
    assert WT.kish_effective_n([]) == 0.0
    for bad in ([1, np.inf, 1], [np.nan, np.nan], [1, -1], [2, -1]):
        with pytest.raises(ConfigurationError):
            WT.kish_effective_n(bad)


def _two_groups(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < 0.5, "A", "B")
    y = (rng.random(n) < np.where(g == "A", 0.6, 0.4)).astype(float)
    return y, g


def test_one_cluster_gives_no_variance_no_interval_and_no_bare_nan():
    y, g = _two_groups()
    est = WT.design_group_rates(y, g, clusters=np.zeros(len(y)))
    for grp in ("A", "B"):
        assert est["groups"][grp]["se"] is None and est["groups"][grp]["interval"] is None
        assert est["groups"][grp]["rate"] == pytest.approx(y[g == grp].mean())
    assert est["covariance"] == [[None, None], [None, None]]
    assert "one cluster" in est["variance_reason"]
    json.dumps(est, allow_nan=False)
    d = WT.design_difference(est, "B", "A")
    assert d["value"] == pytest.approx(y[g == "B"].mean() - y[g == "A"].mean())
    assert d["se"] is None and d["ci"] is None and d["pvalue"] is None and d["reason"]
    # Control: rows as their own clusters give the linearised variance by hand.
    est0 = WT.design_group_rates(y, g)
    n = len(y)
    var = sum(
        n / (n - 1) * y[g == k].mean() * (1 - y[g == k].mean()) / (g == k).sum() for k in "AB"
    )
    d0 = WT.design_difference(est0, "B", "A")
    assert d0["se"] == pytest.approx(math.sqrt(var))
    assert d0["pvalue"] == pytest.approx(2 * stats.norm.sf(abs(d0["value"]) / math.sqrt(var)))
    assert (
        est0["groups"]["A"]["interval"][0] < y[g == "A"].mean() < est0["groups"]["A"]["interval"][1]
    )


def test_a_zero_variance_difference_is_not_significant_by_default():
    est = WT.design_group_rates(np.r_[np.ones(100), np.zeros(100)], np.r_[["A"] * 100, ["B"] * 100])
    d = WT.design_difference(est, "B", "A")
    assert d["value"] == pytest.approx(-1.0)
    assert d["pvalue"] is None and d["ci"] is None and "zero" in d["reason"]
    two = WT.design_difference(WT.design_group_rates([1.0, 0.0], ["A", "B"]), "B", "A")
    assert two["pvalue"] is None


@pytest.mark.parametrize("clusters", [None, np.arange(200) % 20])
def test_the_largest_disparity_is_not_read_as_no_difference(clusters):
    y = np.r_[np.ones(100), np.zeros(100)]
    g = np.r_[["A"] * 100, ["B"] * 100]
    t = WT.design_wald_test(WT.design_group_rates(y, g, clusters=clusters), "A")
    assert t["pvalue"] is None and t["test"] == "singular covariance" and t["reason"]


def test_a_healthy_wald_test_still_measures():
    y, g = _two_groups()
    est = WT.design_group_rates(y, g)
    t = WT.design_wald_test(est, "A")
    d = WT.design_difference(est, "B", "A")
    w = (d["value"] / d["se"]) ** 2
    assert t["statistic"] == pytest.approx(w)
    assert t["pvalue"] == pytest.approx(stats.chi2.sf(w, 1))


def test_a_weighted_audit_of_a_maximal_gap_is_not_ledgered_clean():
    from vfairness.preprocessing.bias_detection.statistical import (
        analyze_statistical_disparities,
    )

    w = np.random.default_rng(1).uniform(0.5, 2.0, 120)
    df = pd.DataFrame({"grp": ["A"] * 60 + ["B"] * 60, "approved": [1] * 60 + [0] * 60, "w": w})
    ledger: list = []
    res = _quiet(
        analyze_statistical_disparities,
        df,
        ["grp"],
        ["approved"],
        weight_column="w",
        test_ledger=ledger,
    )
    rows = [r for r in ledger if r.get("outcome") == "approved"]
    assert rows and all(r["status"] != "clean" for r in rows)
    assert rows[0]["status"] == "not_testable" and "could not be tested" in rows[0]["reason"]
    assert res == []
    # Control: a weighted frame with spread in both groups is still a finding.
    rng = np.random.default_rng(2)
    yy = np.r_[(rng.random(300) < 0.7), (rng.random(300) < 0.4)].astype(int)
    healthy = pd.DataFrame(
        {"grp": ["A"] * 300 + ["B"] * 300, "approved": yy, "w": rng.uniform(0.5, 2.0, 600)}
    )
    ledger2: list = []
    res2 = _quiet(
        analyze_statistical_disparities,
        healthy,
        ["grp"],
        ["approved"],
        weight_column="w",
        test_ledger=ledger2,
    )
    assert len(res2) == 1 and res2[0].test_name.startswith("Wald chi-squared")
    assert [r["status"] for r in ledger2 if r.get("outcome") == "approved"] == ["finding"]


# ---------------------------------------------------------------------------
# weighting.rake and poststratified_disparity: every share read or refused
# ---------------------------------------------------------------------------


def _age_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < 0.5, "A", "B")
    age = np.where(rng.random(n) < 0.8, "young", "old")
    y = (rng.random(n) < np.where(age == "old", 0.9, np.where(g == "A", 0.6, 0.4))).astype(int)
    return pd.DataFrame({"y": y, "g": g, "age": age})


def test_numpy_shares_are_shares_and_unreadable_ones_are_refused():
    df = _age_frame()
    plain = WT.rake(df, {"age": {"young": 0.3, "old": 0.7}})
    assert plain["status"] == "raked" and plain["rows_used"] == len(df)
    for shares in (
        {"young": np.float32(0.3), "old": 0.7},
        {"young": np.int64(3), "old": np.int64(7)},
    ):
        r = WT.rake(df, {"age": shares})
        assert r["status"] == "raked" and r["rows_used"] == len(df)
        assert r["unmatched_values"] == {"age": []}
        young = r["weights"][df["age"].to_numpy() == "young"].sum() / r["weights"].sum()
        assert young == pytest.approx(0.3, abs=1e-6)
    for bad in (np.nan, "0.3", -0.1, True, np.inf):
        with pytest.raises(ConfigurationError):
            WT.rake(df, {"age": {"young": bad, "old": 0.7}})


def test_a_numeric_margin_matches_a_float_column():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"c": np.where(rng.random(200) < 0.5, 1.0, 2.0)})
    r = WT.rake(df, {"c": {1: 0.5, 2: 0.5}})
    assert r["status"] == "raked" and r["rows_used"] == 200
    assert r["weights"][df["c"].to_numpy() == 1.0].sum() / r["weights"].sum() == pytest.approx(0.5)


def test_poststratified_reads_a_float32_share_and_refuses_one_outcome():
    df = _age_frame()
    a = _quiet(WT.poststratified_disparity, df, "y", "g", {"age": {"young": 0.3, "old": 0.7}},
               n_bootstrap=100)  # fmt: skip
    b = _quiet(WT.poststratified_disparity, df, "y", "g",
               {"age": {"young": np.float32(0.3), "old": 0.7}}, n_bootstrap=100)  # fmt: skip
    assert a["status"] == b["status"] == "measured"
    assert b["raking"]["rows_left_out"] == 0
    assert b["population"]["comparisons"][0]["difference"] == pytest.approx(
        a["population"]["comparisons"][0]["difference"], abs=1e-6
    )
    one = _quiet(WT.poststratified_disparity, df.assign(y=1), "y", "g",
                 {"age": {"young": 0.3, "old": 0.7}}, n_bootstrap=100)  # fmt: skip
    assert one["status"] == "could_not_check" and "one value" in one["reason"]


# ---------------------------------------------------------------------------
# absent_attributes: n_bootstrap has the library's floor
# ---------------------------------------------------------------------------

RECORD = {
    "purpose": "Detect indirect discrimination in loan decisions",
    "why_other_data_insufficient": "Synthetic data cannot show how real applicants were treated",
    "pseudonymisation": "Keyed hash of the applicant number",
    "access": "The analysis engine only",
    "retention": "Until the audit report is signed off",
    "deletion_date": "2099-06-30",
}


def _proxy_frame(n: int, gap: float, seed: int, beta: float = 0.3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    share_b = rng.beta(beta, beta, 40)
    area = rng.integers(0, 40, n)
    p_b = share_b[area]
    is_b = rng.random(n) < p_b
    y = (rng.random(n) < np.where(is_b, 0.6 - gap, 0.6)).astype(int)
    return pd.DataFrame(
        {
            "area": area.astype(str),
            "p_A": 1 - p_b,
            "p_B": p_b,
            "decision": y,
            "truth": np.where(is_b, "B", "A").astype(object),
        }
    )


@pytest.mark.parametrize("n_bootstrap", [5, 0, -1, 99, True, 100.0])
def test_ppi_refuses_too_few_draws(n_bootstrap):
    df = _proxy_frame(1000, 0.2, 10)
    with pytest.raises(ConfigurationError, match="n_bootstrap"):
        AA.ppi_corrected_disparity(df, "decision", {"A": "p_A", "B": "p_B"}, "truth",
                                   necessity_record=RECORD, n_bootstrap=n_bootstrap)  # fmt: skip


def test_ppi_at_the_floor_still_measures():
    df = _proxy_frame(4000, 0.2, 10)
    df["truth"] = df["truth"].where(np.random.default_rng(10).random(4000) < 0.2, None)
    res = _quiet(AA.ppi_corrected_disparity, df, "decision", {"A": "p_A", "B": "p_B"}, "truth",
                 necessity_record=RECORD, reference_group="A", n_bootstrap=AA.MIN_BOOTSTRAP)  # fmt: skip
    assert res["status"] == "measured" and res["n_bootstrap"] == 100
    c = res["comparisons"][0]
    assert c["interval"][0] < c["estimate"] < c["interval"][1]


@pytest.mark.parametrize("n_bootstrap", [0, -5, 50, np.int64(10)])
def test_proxy_bounds_refuse_too_few_draws(n_bootstrap):
    df = _proxy_frame(2000, 0.3, 0, beta=0.1)
    with pytest.raises(ConfigurationError, match="n_bootstrap"):
        AA.proxy_weighted_disparity(df, "decision", ["p_A", "p_B"], necessity_record=RECORD,
                                    n_bootstrap=n_bootstrap)  # fmt: skip


def test_proxy_bounds_with_draws_are_widened_by_sampling_error():
    df = _proxy_frame(8000, 0.3, 0, beta=0.1)
    res = _quiet(AA.proxy_weighted_disparity, df, "decision", ["p_A", "p_B"],
                 necessity_record=RECORD, reference_group="p_A", n_bootstrap=200)  # fmt: skip
    c = res["comparisons"][0]
    assert res["status"] == "measured"
    assert c["interval"][0] < c["bounds"][0] and c["interval"][1] > c["bounds"][1]


# ---------------------------------------------------------------------------
# adverse_impact: alpha, the tone of a NaN ratio, the employment test
# ---------------------------------------------------------------------------


def _ai_frame(r_a: float, r_b: float, n: int = 6000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < 0.5, "a", "b")
    y = (rng.random(n) < np.where(g == "a", r_a, r_b)).astype(int)
    return pd.DataFrame({"g": g, "y": y})


@pytest.mark.parametrize("alpha", [float("nan"), 0.0, -1, 1.0, True, "0.05"])
def test_the_screen_refuses_an_unusable_alpha(alpha):
    with pytest.raises(ConfigurationError):
        AI.adverse_impact_screen(_ai_frame(0.9, 0.75), ["g"], "y", rule_pack="us_employment",
                                 alpha=alpha)  # fmt: skip


def test_the_screen_still_grades_review_and_fail():
    review = AI.adverse_impact_screen(_ai_frame(0.9, 0.75), ["g"], "y", rule_pack="us_employment")
    assert review["per_attribute"][0]["status"] == "review"
    fail = AI.adverse_impact_screen(_ai_frame(0.8, 0.4), ["g"], "y", rule_pack="us_employment")
    row = fail["per_attribute"][0]
    assert row["status"] == "fail" and row["ratio"] == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize("pack_name", [None, "us_employment", "eu_uk", "unspecified"])
def test_a_nan_ratio_is_read_from_the_rates_never_as_pass(pack_name):
    pack = None if pack_name is None else AI._load_rule_pack(pack_name)
    expected = AI.adverse_impact_tone(0.5, True, 0.3, 0.6, pack)
    assert expected == "warn"
    assert AI.adverse_impact_tone(float("nan"), True, 0.3, 0.6, pack) == expected
    assert AI.adverse_impact_tone(float("nan"), True, float("nan"), float("nan"), pack) == (
        "could_not_check"
    )
    # Control: healthy rates and ratio still pass.
    assert AI.adverse_impact_tone(0.95, False, 0.57, 0.6, pack) == "pass"


@pytest.mark.parametrize(
    "domain",
    ["credit determination", "third-party lending", "insurance pricing (shirt sizes)",
     "marketing promotions", "consumer credit", "housing"],
)  # fmt: skip
def test_non_employment_domains_do_not_get_the_employment_pack(domain):
    assert AI.resolve_rule_pack("US", domain)["pack"] == "unspecified"
    assert AI.is_employment_domain(domain) is False


@pytest.mark.parametrize(
    "domain",
    ["employment", "hiring", "Recruitment screening", "job applicants", "staffing",
     "lay-offs", "workforce reductions"],
)  # fmt: skip
def test_employment_domains_still_get_it(domain):
    assert AI.resolve_rule_pack("US", domain)["pack"] == "us_employment"


def test_the_pulse_label_reads_the_same_employment_test():
    from vfairness.operations.pulse import orchestrator as o

    assert (
        "(employment)" not in o._legal_screen_framework("credit determination", "EU")["framework"]
    )
    assert "(employment)" in o._legal_screen_framework("hiring", "EU")["framework"]


# ---------------------------------------------------------------------------
# audit_plan.AuditPlan: switches are booleans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["intersections", "include_quality_analysis",
                                   "use_default_benchmarks"])  # fmt: skip
@pytest.mark.parametrize("value", ["false", "no", None, 0, 1])
def test_a_switch_that_is_not_a_boolean_is_refused(field, value):
    with pytest.raises(ConfigurationError, match=field):
        AuditPlan(**{field: value})


def test_numpy_booleans_and_floats_are_accepted():
    plan = AuditPlan(
        use_default_benchmarks=np.bool_(False), intersections=np.bool_(True), alpha=np.float32(0.05)
    )
    assert plan.use_default_benchmarks is False and plan.intersections is True
    assert plan.alpha == pytest.approx(0.05)
    json.dumps(plan.to_dict())


def test_the_detector_reads_the_benchmark_switch_as_set():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"race": rng.choice(["White", "Black", "Asian"], 400, p=[0.5, 0.3, 0.2])})
    off = _quiet(lambda: BiasDetector(df, ["race"], config=AuditPlan(
        protected_attributes=("race",), use_default_benchmarks=False, modules=("representation",)
    )).full_audit().to_dict())  # fmt: skip
    on = _quiet(lambda: BiasDetector(df, ["race"], config=AuditPlan(
        protected_attributes=("race",), use_default_benchmarks=True, modules=("representation",)
    )).full_audit().to_dict())  # fmt: skip
    sources = lambda rep: rep["metadata"]["run_manifest"]["benchmark_sources"]  # noqa: E731
    assert sources(off)["race"] == "not graded"
    assert sources(on)["race"] == "default_us_census"
    with pytest.raises(ConfigurationError, match="use_default_benchmarks"):
        BiasDetector(df, ["race"], config={"use_default_benchmarks": "false"})


# ---------------------------------------------------------------------------
# deprivation.area_deprivation_screen
# ---------------------------------------------------------------------------


def _deprivation_frame(seed: int = 0):
    rng = np.random.default_rng(seed)
    areas = [f"A{i:03d}" for i in range(100)]
    deciles = {a: 1 + i % 10 for i, a in enumerate(areas)}
    area = rng.choice(areas, 3000)
    d = np.array([deciles[a] for a in area])
    y = (rng.random(3000) < 0.3 + 0.04 * d).astype(int)
    df = pd.DataFrame({"area": area, "y": y})
    return df, deciles


_SOURCE = {"name": "Test index", "licence": "own"}


def test_probability_scores_with_a_declared_value_are_refused():
    df, idx = _deprivation_frame()
    binary = DEP.area_deprivation_screen(df, "area", "y", index=idx, index_source=_SOURCE,
                                         most_deprived_decile=1)  # fmt: skip
    assert binary["state"] == "gradient_shown"
    declared = DEP.area_deprivation_screen(df, "area", "y", index=idx, index_source=_SOURCE,
                                           most_deprived_decile=1, favourable_value=1)  # fmt: skip
    assert declared["state"] == "gradient_shown"
    assert declared["indices"][0]["trend"]["pvalue"] == pytest.approx(
        binary["indices"][0]["trend"]["pvalue"]
    )
    rng = np.random.default_rng(1)
    probs = df.assign(y=np.clip(df["y"] * 0.5 + rng.random(len(df)) * 0.5, 0, 1))
    probs.loc[probs.index[:5], "y"] = 1.0
    refused = DEP.area_deprivation_screen(probs, "area", "y", index=idx, index_source=_SOURCE,
                                          most_deprived_decile=1, favourable_value=1)  # fmt: skip
    assert refused["status"] == "could_not_check" and "two-valued" in refused["reason"]
    text = DEP.area_deprivation_screen(df.assign(y=df["y"].astype(str)), "area", "y", index=idx,
                                       index_source=_SOURCE, most_deprived_decile=1)  # fmt: skip
    assert text["state"] == "gradient_shown"


@pytest.mark.parametrize("bad", [7.95, True, float("nan"), "7.5"])
def test_a_fractional_decile_is_refused(bad):
    df, idx = _deprivation_frame()
    idx = dict(idx, A007=bad)
    with pytest.raises(ValueError, match="whole number"):
        DEP.area_deprivation_screen(df, "area", "y", index=idx, index_source=_SOURCE,
                                    most_deprived_decile=1)  # fmt: skip


def test_whole_number_deciles_in_any_spelling_are_read():
    df, idx = _deprivation_frame()
    spelled = {k: (float(v) if i % 3 == 0 else str(v) if i % 3 == 1 else v)
               for i, (k, v) in enumerate(idx.items())}  # fmt: skip
    a = DEP.area_deprivation_screen(df, "area", "y", index=idx, index_source=_SOURCE,
                                    most_deprived_decile=1)  # fmt: skip
    b = DEP.area_deprivation_screen(df, "area", "y", index=spelled, index_source=_SOURCE,
                                    most_deprived_decile=1)  # fmt: skip
    assert a["indices"][0]["trend"]["pvalue"] == pytest.approx(b["indices"][0]["trend"]["pvalue"])


# ---------------------------------------------------------------------------
# detector.BiasAuditReport: summary() and priority_summary count findings
# ---------------------------------------------------------------------------


def _credit_frame(n: int = 400, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    race = rng.choice(["White", "Black", "Asian"], n, p=[0.5, 0.3, 0.2])
    return pd.DataFrame(
        {
            "race": race,
            "credit_score": rng.normal(650, 50, n),
            "approved": (rng.random(n) < np.where(race == "White", 0.6, 0.45)).astype(int),
        }
    )


def test_an_unassessed_representation_record_is_not_an_issue():
    rep = _quiet(
        lambda: BiasDetector(_credit_frame(), ["race"], outcome_column="approved").full_audit()
    )
    assert rep.execution_coverage() == "complete"
    assert [r.severity.value for r in rep.representation_findings] == ["insufficient_data"]
    ps = rep.priority_summary()
    assert ps["counts"]["representation"] == 0
    assert ps["not_findings"]["representation_insufficient_data"] == 1
    lines = rep.summary().splitlines()
    assert "Representation Bias Issues: 0 (plus 1 not assessed)" in lines
    assert rep.to_dict()["priority_summary"]["counts"]["representation"] == 0
    # Control: with a benchmark the module grades, and the graded record counts.
    graded = _quiet(lambda: BiasDetector(
        _credit_frame(), ["race"], outcome_column="approved",
        benchmarks={"race": {"White": 0.6, "Black": 0.13, "Asian": 0.27}},
    ).full_audit())  # fmt: skip
    sev = [r.severity.value for r in graded.representation_findings]
    assert sev and sev[0] not in ("insufficient_data", "adequate")
    assert graded.priority_summary()["counts"]["representation"] == 1
    assert graded.priority_summary()["counts"]["disparities"] == len(graded.disparity_findings) >= 1


def test_name_matches_on_two_rows_are_not_historical_findings():
    two = pd.DataFrame(
        {"race": ["White", "Black"], "zipcode": ["10001", "10002"], "approved": [1, 0]}
    )
    rep = _quiet(lambda: BiasDetector(two, ["race"], outcome_column="approved").full_audit())
    kinds = [h.evidence_kind for h in rep.historical_findings]
    assert kinds and all(k == "name_prior" for k in kinds)
    ps = rep.priority_summary()
    assert ps["counts"]["historical"] == 0
    assert ps["not_findings"]["historical_name_prior"] == len(kinds)
    assert ps["counts"]["representation"] == 0
    line = next(x for x in rep.summary().splitlines() if x.startswith("Historical Pattern Issues"))
    assert line.startswith("Historical Pattern Issues: 0 (plus")
