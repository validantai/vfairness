"""Follow-ups wave 4 (2026-11-29).

Closes what follow-ups wave 3 left: Pulse's proxy stage graded association
strength with no significance test (the crosswalk and the outcome screen's
linker on uncorrected Cramer's V), so a random feature was a "high-risk proxy";
the univariate screen ranked the model's own decision as a proxy; "Latin
America" read as the United States; and an unassessed representation finding
said "detected". Every test recomputes its expected value here and keeps a
healthy control proving real data is still read.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness._association import independence_pvalue
from vfairness.evaluation.vfairness_metrics._statistics import monte_carlo_chi2_pvalue
from vfairness.operations.pulse import regulatory as REG
from vfairness.operations.pulse.orchestrator import _best_protected_link, _proxies, run_pulse
from vfairness.operations.pulse.recommend import recommend_fairness_definition
from vfairness.operations.reporting import build_assurance_verdict
from vfairness.preprocessing.bias_detection.adverse_impact import _names_united_states


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, [str(w.message) for w in caught]


def _plain_v(counts) -> float:
    """Uncorrected Cramer's V, the statistic the crosswalk used to grade."""
    t = np.asarray(counts, dtype=float)
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    return float(math.sqrt(chi2 / (t.sum() * (min(t.shape) - 1))))


def _bergsma_v(counts) -> float:
    """Bergsma's bias-corrected Cramer's V, recomputed here from the table."""
    t = np.asarray(counts, dtype=float)
    n = t.sum()
    exp = np.outer(t.sum(axis=1), t.sum(axis=0)) / n
    chi2 = ((t - exp) ** 2 / exp).sum()
    r, k = t.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(math.sqrt(phi2 / min(rc - 1, kc - 1)))


def _epsilon_squared(x, g) -> float:
    """Eta squared less the share k - 1 levels explain by chance."""
    df = pd.DataFrame({"x": x, "g": g})
    n, k = len(df), df["g"].nunique()
    grand = df["x"].mean()
    ss_t = ((df["x"] - grand) ** 2).sum()
    ss_b = sum(len(s) * (s.mean() - grand) ** 2 for _, s in df.groupby("g")["x"])
    eta2 = ss_b / ss_t
    return float(max(0.0, eta2 - (k - 1) / (n - k) * (1 - eta2)))


def _random_frame(n, seed):
    """Two groups of n, a random decision and a three-level feature that is
    independent of the group by construction."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "group": np.array(["A"] * n + ["B"] * n),
            "prediction": rng.binomial(1, 0.5, 2 * n),
            "x": rng.choice(["a", "b", "c"], size=2 * n),
        }
    )


def _x_links(proxies):
    return [p for p in proxies["proxies"] if p.get("feature") == "x"]


# ---------------------------------------------------------------------------
# 1a. One test of independence, the rule contingency_test applies
# ---------------------------------------------------------------------------


def test_independence_pvalue_takes_the_chi_square_reference_on_a_full_table():
    t = np.array([[30, 20, 25], [20, 30, 25]])
    p, test = independence_pvalue(t)
    assert test == "chi_square"
    assert p == pytest.approx(stats.chi2_contingency(t)[1], rel=1e-12)


def test_independence_pvalue_takes_fisher_on_a_sparse_two_by_two():
    t = np.array([[8, 1], [2, 9]])
    p, test = independence_pvalue(t)
    assert test == "fisher_exact"
    assert p == pytest.approx(stats.fisher_exact(t)[1], rel=1e-12)


def test_independence_pvalue_takes_the_margins_fixed_permutation_on_a_sparse_wider_table():
    t = np.array([[9, 2, 1], [3, 8, 2]])
    p, test = independence_pvalue(t)
    assert test == "chi_square_monte_carlo"
    assert p == pytest.approx(monte_carlo_chi2_pvalue(t)[1], rel=1e-12)


@pytest.mark.parametrize("table", [[[5, 7]], [[3], [9]], [[0, 0], [4, 6]]])
def test_independence_pvalue_refuses_a_table_with_one_level(table):
    p, why = independence_pvalue(np.array(table))
    assert p is None and why == "single_level"


# ---------------------------------------------------------------------------
# 1b. The crosswalk grades only a significant, bias-corrected association
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,seed", [(20, 1), (20, 2), (20, 5), (20, 10), (50, 2), (50, 3), (50, 7)])
def test_a_random_feature_is_not_a_proxy_finding(n, seed):
    """Measured before on these frames: the crosswalk graded the uncorrected V
    (0.17 to 0.36) as "high" or "critical" and the opinion carried "1 high-risk
    proxy feature(s): x". The table is not significant at 0.05 in any of them."""
    df = _random_frame(n, seed)
    counts = pd.crosstab(df["x"], df["group"]).to_numpy()
    assert _plain_v(counts) >= 0.15
    assert stats.chi2_contingency(counts)[1] > 0.05
    out, _ = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    data = out["data"]
    assert _x_links(data["proxies"]) == []
    assert not [f for f in data["assurance"]["findings"] if f["type"] == "proxy_features"]
    # Not shown is said, never stated as a low-risk finding.
    assert data["proxies"]["notSignificantCount"] >= 1
    assert "not shown" in data["proxies"]["summary"]
    assert data["proxies"]["crosswalkNotAssessedCount"] == 0


def test_the_false_finding_rate_of_a_random_feature_is_near_alpha():
    """Thirty independent frames at 20 rows per group. Before: 29 of 30 carried
    a proxy entry for the random feature. A level 0.05 test allows about 1.5;
    more than 5 has binomial probability 0.003."""
    hits = 0
    for seed in range(100, 130):
        df = _random_frame(20, seed)
        out, _ = _quiet(
            _proxies,
            df,
            ["group"],
            exclude_cols=["prediction"],
            y_pred=df["prediction"].to_numpy(),
            proxy_candidates=["x"],
            pred_col="prediction",
            model_output_cols=["prediction"],
        )
        hits += bool(_x_links(out))
    assert hits <= 5


def test_control_a_real_three_level_proxy_is_graded_on_its_corrected_v():
    """The feature follows the group 60 percent of the time: significant, and
    below the univariate screen's 0.3, so the crosswalk is what reports it."""
    rng = np.random.default_rng(3)
    n = 100
    g = np.array(["A"] * n + ["B"] * n)
    follow = rng.random(2 * n) < 0.30
    x = np.where(follow, np.where(g == "A", "a", "b"), rng.choice(["a", "b", "c"], 2 * n))
    df = pd.DataFrame({"group": g, "prediction": rng.binomial(1, 0.5, 2 * n), "x": x})
    counts = pd.crosstab(df["x"], df["group"]).to_numpy()
    expected_v = _bergsma_v(counts)
    expected_p = stats.chi2_contingency(counts)[1]
    assert expected_p < 0.05 and expected_v < 0.3
    out, _ = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    (link,) = _x_links(out["data"]["proxies"])
    assert link["linkSource"] == "crosswalk" and link["method"] == "cramers_v"
    assert link["strength"] == pytest.approx(expected_v, rel=1e-9)
    assert link["strength"] < _plain_v(counts)
    assert link["pValue"] == pytest.approx(expected_p, rel=1e-9)
    assert link["test"] == "chi_square"
    # Follow-ups 5: the tier reads the one-sided 95% lower bound of V, the
    # noncentral chi-square inverted here by bisection, not the point estimate.
    t = counts.astype(float)
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    df_ = (t.shape[0] - 1) * (t.shape[1] - 1)
    lo, hi = 0.0, 10 * chi2 + 50
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if stats.ncx2.sf(chi2, df_, mid) < 0.05 else (lo, mid)
    bound = math.sqrt(lo / (t.sum() * (min(t.shape) - 1)))
    assert link["strengthLowerBound"] == pytest.approx(bound, abs=1e-6)
    tier = (
        "critical"
        if bound >= 0.30
        else "high"
        if bound >= 0.15
        else "medium"
        if bound >= 0.07
        else "warn"
    )
    assert link["severity"] == tier


def test_a_numeric_feature_is_graded_on_epsilon_squared_and_tested():
    rng = np.random.default_rng(8)
    n = 100
    g = np.array(["A"] * n + ["B"] * n)
    noise = rng.normal(0, 1, 2 * n)
    real = rng.normal(0, 1, 2 * n) + np.where(g == "A", 0.4, 0.0)
    df = pd.DataFrame(
        {"group": g, "prediction": rng.binomial(1, 0.5, 2 * n), "noise": noise, "real": real}
    )
    assert stats.f_oneway(noise[g == "A"], noise[g == "B"]).pvalue > 0.05
    assert stats.f_oneway(real[g == "A"], real[g == "B"]).pvalue < 0.01
    out, _ = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    px = out["data"]["proxies"]["proxies"]
    assert not [p for p in px if p["feature"] == "noise"]
    (link,) = [p for p in px if p["feature"] == "real"]
    assert link["linkSource"] == "crosswalk" and link["method"] == "eta_squared"
    assert link["strength"] == pytest.approx(_epsilon_squared(real, g), rel=1e-9)
    assert link["pValue"] < 0.05 and link["test"] == "permutation_correlation_ratio"


def test_a_rank_correlation_is_tested_before_it_is_graded():
    """A numeric attribute with three levels of 30 rows passes the size floor,
    so its numeric features reach the Spearman branch. Follow-ups 5 corrects
    the two pairs together (Benjamini-Hochberg), so the real link needs a p
    whose doubled value is still below 0.05: seed 12 (Spearman p 0.008)."""
    rng = np.random.default_rng(12)
    age = np.repeat([30, 40, 50], 30)
    noise = rng.normal(0, 1, 90)
    real = (age - 40) / 10 * 0.35 + rng.normal(0, 1, 90)
    df = pd.DataFrame(
        {"age": age, "prediction": rng.binomial(1, 0.5, 90), "noise": noise, "real": real}
    )
    assert stats.spearmanr(noise, age).pvalue > 0.05
    rho, p_real = stats.spearmanr(real, age)
    assert p_real < 0.0125 and 0.12 <= abs(rho) < 0.3
    out, _ = _quiet(run_pulse, df, {"protected_attributes": ["age"]})
    px = out["data"]["proxies"]["proxies"]
    assert not [p for p in px if p["feature"] == "noise"]
    (link,) = [p for p in px if p["feature"] == "real"]
    assert link["method"] == "spearman"
    assert link["strength"] == pytest.approx(abs(rho), rel=1e-9)
    assert link["pValue"] < 0.05
    assert link["pValue"] <= link["pValueAdjusted"] < 0.05


@pytest.mark.parametrize("seed", [6, 15, 27])
def test_the_univariate_screen_shows_no_chance_correlation_ratio(seed):
    """Three groups of ten and a numeric feature drawn independently of them.
    Measured before: the univariate screen listed it as a 'mixed' proxy at risk
    "low" (correlation ratio 0.33 to 0.38, above its 0.3 threshold); the one-way
    ANOVA on the same rows is not significant."""
    rng = np.random.default_rng(seed)
    g = np.repeat(["A", "B", "C"], 10)
    x = rng.normal(0, 1, 30)
    grand = x.mean()
    eta = math.sqrt(
        sum(10 * (x[g == k].mean() - grand) ** 2 for k in "ABC") / ((x - grand) ** 2).sum()
    )
    assert eta >= 0.3
    assert stats.f_oneway(*[x[g == k] for k in "ABC"]).pvalue > 0.05
    df = pd.DataFrame({"group": g, "prediction": rng.binomial(1, 0.5, 30), "income": x})
    out, _ = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    assert not [p for p in out["data"]["proxies"]["proxies"] if p["feature"] == "income"]


def test_the_outcome_screens_linker_names_no_attribute_off_a_chance_association():
    """Before: the random feature was named a stand-in for 'group' at
    uncorrected V 0.12 (the linker's floor is 0.10, with no test)."""
    df = _random_frame(50, 10)
    counts = pd.crosstab(df["x"], df["group"]).to_numpy()
    assert _plain_v(counts) >= 0.10 and stats.chi2_contingency(counts)[1] > 0.05
    assert _best_protected_link(df, "x", ["group"]) is None


def test_control_the_linker_still_names_a_real_stand_in():
    rng = np.random.default_rng(4)
    g = np.array(["A"] * 60 + ["B"] * 60)
    x = np.where((g == "A") == (rng.random(120) < 0.8), "u", "v")
    df = pd.DataFrame({"group": g, "x": x})
    counts = pd.crosstab(df["x"], df["group"]).to_numpy()
    link = _best_protected_link(df, "x", ["group"])
    assert link["attr"] == "group" and link["method"] == "cramers_v"
    assert link["strength"] == pytest.approx(_bergsma_v(counts), rel=1e-9)
    assert link["pValue"] == pytest.approx(stats.chi2_contingency(counts)[1], rel=1e-9)


# ---------------------------------------------------------------------------
# 2. The model's own output is not a proxy candidate
# ---------------------------------------------------------------------------


def _model_frame(seed=0, n=60):
    rng = np.random.default_rng(seed)
    g = np.array(["A"] * n + ["B"] * n)
    score = np.r_[rng.uniform(0.4, 1.0, n), rng.uniform(0.0, 0.6, n)]
    return pd.DataFrame(
        {
            "group": g,
            "model_score": score,
            "prediction": (score > 0.5).astype(int),
            "label": rng.binomial(1, 0.5, 2 * n),
            "zip": np.where((g == "A") == (rng.random(2 * n) < 0.9), "10001", "20002"),
        }
    )


def test_the_decision_score_and_label_are_never_proxy_candidates():
    """Measured before: the univariate screen listed 'prediction' (method
    "mixed") and 'model_score' as proxies for 'group', and the crosswalk and the
    synthesised chains carried them as stand-ins."""
    out, _ = _quiet(run_pulse, _model_frame(), {"protected_attributes": ["group"]})
    px = out["data"]["proxies"]
    own = {"prediction", "model_score", "label"}
    assert not [p for p in px["proxies"] if p["feature"] in own]
    assert not [c for c in px["chains"] if own & set(map(str, c.get("path") or []))]
    assert not [e for e in px.get("crosswalkNotAssessed") or [] if e["feature"] in own]
    for rec in px["leakage"]:
        assert not own & {t["feature"] for t in rec.get("top_contributors") or []}
    # Control: the real stand-in is still found, on its corrected V.
    df = _model_frame()
    (z,) = [p for p in px["proxies"] if p["feature"] == "zip" and p["method"] == "categorical"]
    assert z["protectedAttribute"] == "group" and z["pValue"] < 0.05
    assert z["strength"] == pytest.approx(
        _bergsma_v(pd.crosstab(df["zip"], df["group"]).to_numpy()), rel=1e-9
    )


# ---------------------------------------------------------------------------
# 3. "America" after a region word is not the United States
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Latin America", False),
        ("South America", False),
        ("Central America", False),
        ("North America", False),
        ("latin-america", False),
        ("United States of America", True),
        ("USA", True),
        ("U.S.", True),
        ("America", True),
        ("US and Latin America", True),
        ("Australia", False),
        (None, False),
    ],
)
def test_names_united_states_reads_regions_apart(text, expected):
    assert _names_united_states(text) is expected


@pytest.mark.parametrize("jurisdiction", ["Latin America", "South America", "Central America"])
def test_a_region_named_america_gets_no_us_law(jurisdiction):
    """Measured before: each read as the US, so the LL144 table was applicable
    and the recommender gave the EEOC four-fifths framing."""
    assert REG._looks_us(jurisdiction) is False
    how = recommend_fairness_definition("hiring", jurisdiction, True)["howToApply"]
    assert "US: read" not in how
    df = pd.DataFrame({"group": ["A"] * 50 + ["B"] * 50, "pred": [1, 0] * 50})
    out = REG.build_ll144(
        df, ["group"], df["pred"].to_numpy(), df, ["group"], "hiring", jurisdiction
    )
    assert out["applicable"] is False
    assert "does not read as US/NYC" in out["reason"]


@pytest.mark.parametrize("jurisdiction", ["United States of America", "USA", "U.S.", "NYC"])
def test_control_the_united_states_still_gets_ll144(jurisdiction):
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"group": ["A"] * 50 + ["B"] * 50, "pred": rng.binomial(1, 0.5, 100)})
    out = REG.build_ll144(
        df, ["group"], df["pred"].to_numpy(), df, ["group"], "hiring", jurisdiction
    )
    assert out["applicable"] is True
    rates = df.groupby("group")["pred"].mean()
    got = {r["group"]: r["impactRatio"] for r in out["impactRatios"]}
    for grp, ratio in got.items():
        assert ratio == pytest.approx(rates[grp] / rates.max())


# ---------------------------------------------------------------------------
# 4. An unassessed representation finding does not say "detected"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sizes,reason",
    [
        ({"A": 30, "B": 30}, "no benchmark was supplied"),
        ({"A": 8, "B": 8}, "only 16 non-null row(s)"),
    ],
)
def test_an_unassessed_representation_finding_names_no_detection(sizes, reason):
    """Measured before: "Representation bias detected in group. representation
    bias could not be assessed for 'group': ..." for a check that never ran."""
    rng = np.random.default_rng(3)
    g = np.concatenate([[k] * v for k, v in sizes.items()])
    df = pd.DataFrame({"group": g, "prediction": rng.binomial(1, 0.5, len(g))})
    out, _ = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    data = out["data"]
    (b,) = [x for x in data["bias"] if x["type"] == "representation"]
    assert b["severity"] == "insufficient_data"
    assert b["plain"].startswith("The representation check did not run for 'group': ")
    assert reason in b["plain"] and "detected" not in b["plain"]
    (f,) = [
        x for x in data["assurance"]["findings"] if x["type"] == "representation_bias_unassessed"
    ]
    assert f["evidence"].startswith("the representation check did not run for 'group': ")
    assert f["evidence"].endswith(
        "This attribute is outside the scope of this opinion for representation; it is "
        "neither a clean result nor a representation finding."
    )
    assert "detected" not in f["evidence"] and ".." not in f["evidence"]
    assert f["assessed"] is False


def test_control_an_unassessed_entry_without_a_reason_keeps_the_generic_sentence():
    v = build_assurance_verdict(
        schema={"pii_leakage": [], "mismatches": [], "refuse": False},
        per_variable=[
            {"attribute": "gender", "assessable": True, "gap": 0.0, "significant": False}
        ],
        bias=[
            {
                "type": "representation",
                "severity": "insufficient_data",
                "attribute": "ethnicity",
                "plain": "Representation for 'ethnicity': insufficient_data.",
                "statisticalTest": None,
            }
        ],
        domain="hiring",
        jurisdiction="eu",
        has_truth=True,
    )
    (f,) = [x for x in v["findings"] if x["type"] == "representation_bias_unassessed"]
    assert f["evidence"] == (
        "Representation for 'ethnicity': insufficient_data. representation bias could "
        "not be assessed for 'ethnicity': no verdict was measured, so this is neither a "
        "clean result nor a minor one."
    )
