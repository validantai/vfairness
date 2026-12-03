"""G-31: output types routed in the audit, and threshold-free score metrics."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import wasserstein_distance

from vfairness.evaluation.vfairness_metrics import output_metrics as O
from vfairness.evaluation.vfairness_metrics.output_metrics import (
    detect_output_type,
    distribution_distance,
    multiclass_selection_rates,
    scoring_rate,
    survival_disparity,
    xauc_difference,
)
from vfairness.preprocessing.bias_detection import BiasDetector


def _scores(n: int, offset: float, seed: int):
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < 0.5, "A", "B")
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * z))).astype(int)
    s = 1 / (1 + np.exp(-(2 * z + np.where(g == "B", -offset, offset))))
    return y, s, g


# ---------------------------------------------------------------- xAUC


def _brute_xauc(pos: np.ndarray, neg: np.ndarray) -> float:
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def test_xauc_matches_a_brute_force_pair_count_with_ties():
    rng = np.random.default_rng(1)
    n = 160
    g = np.repeat(["A", "B"], n // 2)
    y = rng.integers(0, 2, n)
    s = rng.integers(0, 6, n).astype(float)  # many ties
    res = xauc_difference(y, s, g, reference="A")
    c = res["comparisons"][0]
    b_pos, a_neg = s[(g == "B") & (y == 1)], s[(g == "A") & (y == 0)]
    a_pos, b_neg = s[(g == "A") & (y == 1)], s[(g == "B") & (y == 0)]
    assert c["xauc_group_over_reference"] == pytest.approx(_brute_xauc(b_pos, a_neg), abs=1e-12)
    assert c["xauc_reference_over_group"] == pytest.approx(_brute_xauc(a_pos, b_neg), abs=1e-12)
    assert c["xauc_difference"] == pytest.approx(
        _brute_xauc(a_pos, b_neg) - _brute_xauc(b_pos, a_neg), abs=1e-12
    )


def test_delong_variance_matches_the_structural_components_by_hand():
    rng = np.random.default_rng(16)
    pos = np.round(rng.normal(0.5, 1, 40), 1)
    neg = np.round(rng.normal(0, 1, 30), 1)
    psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    v10, v01 = psi.mean(axis=1), psi.mean(axis=0)
    expected = v10.var(ddof=1) / len(pos) + v01.var(ddof=1) / len(neg)
    auc, var = O._auc_delong(pos, neg)
    assert auc == pytest.approx(psi.mean(), abs=1e-12)
    assert var == pytest.approx(expected, rel=1e-12)
    # The difference's interval is the normal one on the summed variances.
    y, s, g = _scores(3000, 0.3, 17)
    c = xauc_difference(y, s, g, reference="A")["comparisons"][0]
    a_pos, b_neg = s[(g == "A") & (y == 1)], s[(g == "B") & (y == 0)]
    b_pos, a_neg = s[(g == "B") & (y == 1)], s[(g == "A") & (y == 0)]
    se = np.sqrt(O._auc_delong(a_pos, b_neg)[1] + O._auc_delong(b_pos, a_neg)[1])
    assert c["se"] == pytest.approx(se, rel=1e-12)
    assert c["ci"][1] - c["ci"][0] == pytest.approx(2 * 1.959964 * se, rel=1e-5)


def test_xauc_finds_a_score_offset_and_names_the_group_ranked_lower():
    y, s, g = _scores(4000, 0.6, 2)
    res = xauc_difference(y, s, g, reference="A")
    c = res["comparisons"][0]
    assert res["status"] == "measured"
    assert c["group"] == "B" and c["state"] == "disadvantaged"
    assert c["xauc_difference"] > 0.1
    assert c["ci"][0] > 0
    # Reading the score as a risk (lower is favourable) turns the finding round.
    flipped = xauc_difference(y, -s, g, reference="A", higher_is_favourable=False)
    assert flipped["comparisons"][0]["xauc_difference"] == pytest.approx(c["xauc_difference"])


def test_xauc_stays_quiet_without_an_offset():
    y, s, g = _scores(4000, 0.0, 3)
    c = xauc_difference(y, s, g, reference="A")["comparisons"][0]
    assert c["state"] == "no_difference_shown"
    assert c["ci"][0] < 0 < c["ci"][1]


def test_xauc_refuses_one_label_class_and_small_groups():
    y, s, g = _scores(400, 0.0, 4)
    assert xauc_difference(np.ones(400), s, g)["status"] == "could_not_check"
    res = xauc_difference(y, s, g, min_per_class=500)
    assert res["status"] == "could_not_check"
    assert len(res["groups_below_minimum"]) == 2
    bad_ref = xauc_difference(y, s, g, reference="Z")
    assert "declared reference group 'Z'" in bad_ref["reason"]
    with pytest.raises(ValueError):
        xauc_difference(y[:10], s, g)
    with pytest.raises(ValueError):
        xauc_difference(y, s, g, correction="holm-ish")
    with pytest.raises(ValueError):
        xauc_difference(y, s, g, min_per_class=1)
    # One unfavourable case on a side: no variance, so no interval and no test.
    _auc, var = O._auc_delong(np.array([0.2, 0.4, 0.9]), np.array([0.3]))
    assert np.isnan(var)


# ---------------------------------------------------------- scoring rate


def test_scoring_rate_is_the_share_above_the_sample_median():
    s = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
    g = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    res = scoring_rate(s, g, n_bootstrap=50)
    assert res["sample_median"] == pytest.approx(4.5)
    assert res["groups"]["A"]["scoring_rate"] == pytest.approx(0.0)
    assert res["groups"]["B"]["scoring_rate"] == pytest.approx(1.0)
    assert res["groups"]["A"]["impact_ratio"] == pytest.approx(0.0)
    assert res["highest_group"] == "B"
    # A risk score: lower is favourable, so A is now above the median.
    low = scoring_rate(s, g, higher_is_favourable=False, n_bootstrap=50)
    assert low["groups"]["A"]["scoring_rate"] == pytest.approx(1.0)
    assert low["sample_median"] == pytest.approx(4.5)
    # A score AT the median is not above it (the rule says "above").
    tied = scoring_rate(np.array([0, 0, 1, 1, 1, 1, 2, 2], dtype=float), g, n_bootstrap=50)
    assert tied["sample_median"] == pytest.approx(1.0)
    assert tied["groups"]["A"]["scoring_rate"] == pytest.approx(0.0)
    assert tied["groups"]["B"]["scoring_rate"] == pytest.approx(0.5)


def test_scoring_rate_intervals_and_small_categories():
    y, s, g = _scores(5000, 0.4, 5)
    g = g.astype(object)
    g[:60] = "C"  # about 1.2% of the sample
    res = scoring_rate(s, g)
    assert res["groups"]["C"]["below_2_percent"] is True
    b = res["groups"]["B"]
    lo, hi = b["scoring_rate_ci"]
    assert lo < b["scoring_rate"] < hi
    lo, hi = b["impact_ratio_ci"]
    assert lo <= b["impact_ratio"] <= hi
    assert b["impact_ratio"] < 1.0
    assert scoring_rate(s, np.repeat("A", len(s)))["status"] == "could_not_check"


# ------------------------------------------------------ Wasserstein-1


def test_wasserstein_matches_scipy_and_sees_a_spread_the_mean_hides():
    rng = np.random.default_rng(6)
    a = rng.normal(0, 1, 800)
    b = rng.normal(0, 2, 800)  # same mean, wider
    v = np.concatenate([a, b])
    g = np.repeat(["A", "B"], 800)
    res = distribution_distance(v, g, reference="A", n_permutations=200, n_bootstrap=100)
    c = res["comparisons"][0]
    assert c["wasserstein_1"] == pytest.approx(wasserstein_distance(b, a), abs=1e-12)
    assert abs(c["mean_difference"]) < 0.2
    assert c["state"] == "distributions_differ"
    assert c["pvalue"] < 0.01
    same = distribution_distance(
        rng.normal(size=1600), g, reference="A", n_permutations=200, n_bootstrap=50
    )
    assert same["comparisons"][0]["state"] == "no_difference_shown"


# ---------------------------------------------------------- multiclass


def test_multiclass_rates_are_one_vs_rest_and_corrected_as_a_family():
    g = np.repeat(["A", "B", "C"], 100)
    p = np.array(["x"] * 50 + ["y"] * 50 + ["x"] * 20 + ["y"] * 80 + ["x"] * 50 + ["z"] * 50)
    res = multiclass_selection_rates(p, g, reference="A", correction="bonferroni")
    assert res["classes"] == ["x", "y", "z"]
    assert res["rates"]["B"] == {"x": 0.2, "y": 0.8, "z": 0.0}
    assert res["family_size"] == 6  # three classes times two compared groups
    row = next(r for r in res["comparisons"] if r["class"] == "x" and r["group"] == "B")
    assert row["difference"] == pytest.approx(-0.3)
    assert row["adjusted_pvalue"] == pytest.approx(min(1.0, row["pvalue"] * 6))
    assert row["state"] == "lower"
    assert res["omnibus"]["pvalue"] < 0.001
    assert multiclass_selection_rates(np.repeat("x", 300), g)["status"] == "could_not_check"


# ------------------------------------------------------------ survival


def _survival(n: int, seed: int, scale_b: float = 10.0):
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < 0.5, "A", "B")
    T = rng.exponential(np.where(g == "B", scale_b, 10.0))
    C = rng.exponential(15.0, n)
    return np.minimum(T, C), (T <= C).astype(int), g, T


def test_kaplan_meier_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.duration.survfunc")
    t, e, g, _T = _survival(600, 7)
    m = g == "A"
    km = O._kaplan_meier(t[m], e[m])
    ref = sm.SurvfuncRight(t[m], e[m])
    np.testing.assert_allclose(km["times"], ref.surv_times, rtol=0, atol=1e-12)
    np.testing.assert_allclose(km["survival"], ref.surv_prob, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.sqrt(km["variance"][:-1]), ref.surv_prob_se[:-1], rtol=1e-9, atol=1e-12
    )


def test_logrank_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.duration.survfunc")
    t, e, g, _T = _survival(800, 8, scale_b=7.0)
    ours = O._logrank(t, e, g, ["A", "B"])
    stat, p = sm.survdiff(t, e, g)
    assert ours["statistic"] == pytest.approx(stat, rel=1e-9)
    assert ours["pvalue"] == pytest.approx(p, rel=1e-6)


def test_harrell_c_matches_a_brute_force_count():
    rng = np.random.default_rng(9)
    n = 300
    t = rng.exponential(5.0, n)
    e = rng.integers(0, 2, n)
    risk = np.round(rng.normal(size=n), 1)  # ties in risk
    h = 4.0
    num = den = 0.0
    for i in range(n):
        if e[i] != 1 or t[i] > h:
            continue
        for j in range(n):
            if t[j] > t[i]:
                den += 1
                num += 1.0 if risk[i] > risk[j] else (0.5 if risk[i] == risk[j] else 0.0)
    c, pairs = O._harrell(t, e, risk, h)
    assert pairs == den
    assert c == pytest.approx(num / den, abs=1e-12)


def test_survival_difference_at_the_horizon_and_concordance():
    t, e, g, T = _survival(3000, 10, scale_b=5.0)
    res = survival_disparity(t, e, g, horizon=5.0, risk=-T, reference="A", n_bootstrap=50)
    assert res["status"] == "measured"
    assert res["horizon"] == 5.0
    assert "independent of the event" in res["censoring"]
    c = res["comparisons"][0]
    # Exponential survival at 5: exp(-0.5) for A, exp(-1) for B.
    assert c["survival_difference"]["value"] == pytest.approx(np.exp(-1) - np.exp(-0.5), abs=0.05)
    assert c["state"] == "lower"
    assert res["logrank"]["pvalue"] < 1e-6
    assert res["concordance"]["status"] == "measured"
    # A perfect risk score orders every comparable pair.
    assert res["concordance"]["groups"]["A"]["c_index"] == pytest.approx(1.0)


def test_survival_is_quiet_without_a_gap_and_says_when_follow_up_is_short():
    t, e, g, _T = _survival(3000, 11)
    res = survival_disparity(t, e, g, horizon=5.0, reference="A")
    assert res["comparisons"][0]["state"] == "no_difference_shown"
    assert res["concordance"]["status"] == "not_run"
    late = survival_disparity(t, e, g, horizon=1e6, reference="A")
    assert late["comparisons"][0]["survival_difference"] is None
    assert late["comparisons"][0]["state"] == "could_not_check"
    with pytest.raises(ValueError):
        survival_disparity(t, e, g, horizon=0)
    assert survival_disparity(-t, e, g, horizon=5.0)["status"] == "could_not_check"


# --------------------------------------------------------------- router


def _pulse_rules_before_g31(values: pd.Series, name: str) -> str:
    """The value rules of Pulse's _detect_output_type as they stood before G-31."""
    s = pd.to_numeric(values, errors="coerce")
    vals = s.dropna()
    if len(vals) == 0 or s.notna().mean() < 0.5:
        return "binary"
    u = pd.unique(vals)
    if len(u) and set(u) <= {0, 1}:
        return "binary"
    is_int = bool(np.all(np.mod(vals.to_numpy(dtype=float), 1) == 0))
    if is_int and any(k in name.lower() for k in ("rank", "position", "ranking")):
        return "rank"
    if is_int and len(u) > 2:
        lo, hi = int(vals.min()), int(vals.max())
        if len(u) == hi - lo + 1 and lo in (0, 1) and (hi - lo + 1) == len(vals):
            return "rank"
    if vals.nunique() > 10:
        return "continuous"
    return "binary"


def _columns():
    rng = np.random.default_rng(12)
    yield "pred", pd.Series(rng.integers(0, 2, 50))
    yield "pred", pd.Series(rng.choice(["yes", "no"], 50))
    yield "pred", pd.Series(rng.choice(["a", "b", "c"], 50))
    yield "pred", pd.Series(rng.integers(1, 5, 50))
    yield "pred", pd.Series(rng.random(50))
    yield "pred", pd.Series(rng.permutation(50))
    yield "pred", pd.Series(rng.permutation(50) + 1)
    yield "position", pd.Series(rng.integers(1, 4, 50))
    yield "pred", pd.Series(np.round(rng.random(50), 1))
    yield "pred", pd.Series([1.0, 2.0] * 25)
    yield "pred", pd.Series([None] * 30 + list(range(20)))


def test_pulse_routes_every_column_as_it_did_before_the_router_moved():
    from vfairness.operations.pulse.orchestrator import _detect_output_type

    for name, col in _columns():
        df = pd.DataFrame({name: col})
        assert _detect_output_type(df, name, {}) == _pulse_rules_before_g31(col, name), (
            name,
            col.head(3).tolist(),
        )
    df = pd.DataFrame({"pred": np.arange(50)})
    assert _detect_output_type(df, "pred", {"output_type": "continuous"}) == "continuous"


def test_the_router_names_several_classes_where_pulse_coerced():
    assert detect_output_type(pd.Series(["a", "b", "c"] * 5))["output_type"] == "multiclass"
    assert detect_output_type(pd.Series([1, 2, 3, 4] * 5))["output_type"] == "multiclass"
    assert detect_output_type(pd.Series(["y", "n"] * 5))["output_type"] == "binary"


@pytest.mark.parametrize(
    "problem_type, expected",
    [
        ("regression", "continuous"),
        ("Ranking", "rank"),
        ("recommendation", "rank"),
        ("binary_classification", "binary"),
        ("multi-class classification", "multiclass"),
        ("probability", "score"),
        ("time to event", "survival"),
    ],
)
def test_a_declared_problem_type_decides(problem_type, expected):
    out = detect_output_type(pd.Series([0, 1] * 10), problem_type=problem_type)
    assert out["output_type"] == expected
    assert out["basis"] == "declared"


def test_classification_lets_the_values_decide_and_unknown_types_are_not_tested():
    rng = np.random.default_rng(13)
    assert detect_output_type(rng.random(40), problem_type="classification")["output_type"] == (
        "score"
    )
    assert (
        detect_output_type(np.array(["a", "b", "c"] * 9), problem_type="classification")[
            "output_type"
        ]
        == "multiclass"
    )
    out = detect_output_type(rng.random(40), problem_type="clustering")
    assert out["output_type"] is None and out["supported"] is False
    assert "nothing was tested" in out["reason"]


# ------------------------------------------------------------ full_audit


def _audit_frame(n: int = 3000, seed: int = 14) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < 0.5, "A", "B")
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * z))).astype(int)
    p = 1 / (1 + np.exp(-(2 * z + np.where(g == "B", -0.6, 0.6))))
    T = rng.exponential(np.where(g == "B", 5.0, 10.0))
    C = rng.exponential(15.0, n)
    return pd.DataFrame(
        {
            "gender": g,
            "z": z,
            "label": y,
            "pred": (p >= 0.5).astype(int),
            "score": p,
            "amount": 100 * p + rng.normal(0, 1, n),
            "truth": 100 * y + rng.normal(0, 1, n),
            "rank": np.argsort(np.argsort(-p)) + 1,
            "cls": np.where(p > 0.66, "approve", np.where(p > 0.33, "refer", "decline")),
            "time": np.minimum(T, C),
            "event": (T <= C).astype(int),
        }
    )


def _audit(df, problem_type, **kw):
    extra = {k: kw.pop(k) for k in ("time_column", "event_column", "horizon") if k in kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BiasDetector(df, ["gender"], **kw).full_audit(problem_type=problem_type, **extra)


def test_without_a_problem_type_nothing_is_routed_and_the_screen_is_unchanged():
    df = _audit_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = BiasDetector(df, ["gender"], prediction_column="pred").full_audit()
    routed = _audit(df, "classification", prediction_column="pred")
    assert plain.output_readings["status"] == "not_run"
    assert "no problem_type" in plain.output_readings["reason"]
    assert [d.to_dict() for d in plain.disparity_findings] == [
        d.to_dict() for d in routed.disparity_findings
    ]
    assert plain.test_ledger == routed.test_ledger
    assert "output_readings" in plain.to_dict()


def test_a_regression_output_gets_distribution_and_error_parity():
    r = _audit(
        _audit_frame(), "regression", label_column="truth", prediction_column="amount"
    ).output_readings
    assert r["status"] == "measured" and r["output_type"] == "continuous"
    per = r["attributes"]["gender"]
    assert per["distribution_distance"]["comparisons"][0]["state"] == "distributions_differ"
    assert per["mean_prediction_difference"]["value"] > 0
    assert per["mae_parity_difference"]["status"] == "measured"


def test_a_ranking_a_multiclass_output_and_a_score_are_routed():
    df = _audit_frame()
    rank = _audit(df, "ranking", prediction_column="rank").output_readings
    assert rank["attributes"]["gender"]["ranking_exposure"]["exposure_parity_difference"] > 0
    multi = _audit(df, "classification", prediction_column="cls").output_readings
    assert multi["output_type"] == "multiclass"
    assert multi["attributes"]["gender"]["multiclass_selection_rates"]["family_size"] == 3
    score = _audit(
        df, "classification", label_column="label", prediction_column="pred", score_column="score"
    ).output_readings
    assert score["readings"] == ["xauc_difference", "scoring_rate"]
    x = score["attributes"]["gender"]["xauc_difference"]
    assert x["comparisons"][0]["state"] == "disadvantaged"
    assert x["favourable_value"] == 1
    assert x["direction_basis"]


def test_survival_needs_its_columns_and_a_horizon():
    df = _audit_frame()
    missing = _audit(df, "survival", prediction_column="pred").output_readings
    assert missing["status"] == "could_not_check"
    assert "time_column" in missing["reason"] and "horizon" in missing["reason"]
    r = _audit(
        df,
        "survival",
        prediction_column="pred",
        time_column="time",
        event_column="event",
        horizon=5.0,
    ).output_readings
    s = r["attributes"]["gender"]["survival"]
    assert s["status"] == "measured" and s["horizon"] == 5.0


def test_an_unsupported_problem_type_is_not_tested():
    r = _audit(_audit_frame(600), "clustering", prediction_column="pred").output_readings
    assert r["status"] == "not_tested"
    assert "clustering" in r["reason"]


# ----------------------------------------------------------------- Pulse


def test_pulse_adds_xauc_to_a_continuous_output_with_a_binary_label():
    from vfairness.operations.pulse.orchestrator import run_pulse

    y, s, g = _scores(2500, 0.6, 15)
    df = pd.DataFrame({"gender": g, "prediction": 1000 * s, "label": y})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_pulse(df, {"protected_attributes": ["gender"]})
    row = out["data"]["perVariable"][0]
    assert row["outputType"] == "continuous"
    sr = row["scoreRanking"]
    assert sr["available"] is True
    assert sr["worstGroup"] == "B"
    assert sr["groups"][0]["state"] in ("disadvantaged", "advantaged")
