"""Follow-ups wave 5 (2026-11-29).

Closes what follow-ups wave 4 left in Pulse's proxy stage: every (feature,
attribute) pair was held to 0.05 on its own, so a run over many pairs showed
chance links; severity tiers graded the point estimate, so any significant
chance association at 50 rows per group read "high"; the Navigator's
``identify_proxy_features`` still graded strength alone on an uncorrected
correlation ratio; the synthesised chain sentence asserted an outcome gap
nobody checked; the model's score was picked by a name suffix (a feature on
the recruitment data); and an unbanded numeric attribute was refused with a
small-groups reason. Every test recomputes its expected value here and keeps a
healthy control proving real data is still read.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness import _association as A
from vfairness.evaluation.vfairness_metrics import classify_column_roles, identify_proxy_features
from vfairness.operations.pulse.orchestrator import (
    _PROXY_UNBANDED_NUMERIC,
    _best_protected_link,
    _chain_outcome_gap,
    _model_score_column,
    _proxies,
    _proxy_family,
    _proxy_tier,
    run_pulse,
)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _bh(pvals) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values, written out here."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * m / rank)
        adj[i] = min(running, 1.0)
    return adj


def _bergsma_v(counts) -> float:
    t = np.asarray(counts, dtype=float)
    n = t.sum()
    exp = np.outer(t.sum(axis=1), t.sum(axis=0)) / n
    chi2 = ((t - exp) ** 2 / exp).sum()
    r, k = t.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(math.sqrt(phi2 / min(rc - 1, kc - 1)))


def _bisect(f, lo, hi, iters=200):
    """Root of an increasing ``f`` on [lo, hi] by bisection."""
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _v_lower(counts, conf=0.95) -> float:
    """One-sided lower bound of the population V: noncentral chi-square inverted
    by bisection."""
    t = np.asarray(counts, dtype=float)
    n = t.sum()
    exp = np.outer(t.sum(axis=1), t.sum(axis=0)) / n
    chi2 = ((t - exp) ** 2 / exp).sum()
    df = (t.shape[0] - 1) * (t.shape[1] - 1)
    if stats.chi2.sf(chi2, df) >= 1 - conf:
        return 0.0
    lam = _bisect(lambda x: stats.ncx2.sf(chi2, df, x) - (1 - conf), 0.0, 10 * chi2 + 50)
    return math.sqrt(lam / (n * (min(t.shape) - 1)))


def _eta2_lower(eta2, k, n, conf=0.95) -> float:
    d1, d2 = k - 1, n - k
    f = (eta2 / d1) / ((1 - eta2) / d2)
    if stats.f.sf(f, d1, d2) >= 1 - conf:
        return 0.0
    lam = _bisect(lambda x: stats.ncf.sf(f, d1, d2, x) - (1 - conf), 0.0, 50 * f * d1 + 100)
    return lam / (lam + n)


def _tier(bound) -> str:
    return (
        "critical"
        if bound >= 0.30
        else "high"
        if bound >= 0.15
        else "medium"
        if bound >= 0.07
        else "warn"
    )


ATTRS = ["a1", "a2", "a3"]


def _attrs(rng, n):
    return {a: rng.permutation(np.array(["A"] * n + ["B"] * n)) for a in ATTRS}


# ---------------------------------------------------------------------------
# 1. One correction over every pair the run tests
# ---------------------------------------------------------------------------


def test_the_family_is_every_pair_tested_once_and_corrected_together():
    """Ten three-level features and three attributes: 30 pairs, each tested by
    chi-square on its full table, adjusted by Benjamini-Hochberg together. The
    expected p-values and their adjustment are recomputed here."""
    rng = np.random.default_rng(11)
    n = 60
    d = _attrs(rng, n)
    for i in range(10):
        d[f"c{i}"] = rng.choice(["x", "y", "z"], size=2 * n)
    df = pd.DataFrame(d)
    feats = [f"c{i}" for i in range(10)]
    fam = _quiet(_proxy_family, df, feats, ATTRS)
    assert len(fam) == 30
    keys = [(f, a) for f in feats for a in ATTRS]
    raw = [stats.chi2_contingency(pd.crosstab(df[f], df[a]).to_numpy())[1] for f, a in keys]
    for (f, a), p, adj in zip(keys, raw, _bh(raw)):
        assert fam[(f, a)]["test"] == "chi_square"
        assert fam[(f, a)]["pValue"] == pytest.approx(p, rel=1e-9)
        assert fam[(f, a)]["pValueAdjusted"] == pytest.approx(adj, rel=1e-9)


def test_a_chance_link_significant_on_its_own_is_not_shown():
    """Ten random features against one two-group attribute (seed found by
    search): one table has chi-square p 0.013, below 0.05 on its own, but its
    Benjamini-Hochberg p over the ten pairs is 0.13. Follow-ups 4 showed it."""
    rng = np.random.default_rng(4)
    g = np.array(["A"] * 50 + ["B"] * 50)
    feats = {f"c{i}": rng.choice(["x", "y", "z"], 100) for i in range(10)}
    df = pd.DataFrame({"group": g, "prediction": rng.binomial(1, 0.5, 100), **feats})
    raw = [stats.chi2_contingency(pd.crosstab(df[k], g).to_numpy())[1] for k in feats]
    assert min(raw) < 0.05 and _bh(raw).min() >= 0.05
    out = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    px = out["data"]["proxies"]
    assert not [p for p in px["proxies"] if p.get("protectedAttribute") == "group"]
    assert px["pairsTested"] == 10 and px["notSignificantCount"] == 10
    assert px["correction"] == "benjamini_hochberg"
    assert "Benjamini-Hochberg over the 10 pairs tested" in px["summary"]
    assert "not shown" in px["summary"]


def test_control_a_real_proxy_among_noise_is_shown_with_both_p_values():
    rng = np.random.default_rng(4)
    g = np.array(["A"] * 50 + ["B"] * 50)
    feats = {f"c{i}": rng.choice(["x", "y", "z"], 100) for i in range(10)}
    feats["zip"] = np.where((g == "A") == (rng.random(100) < 0.85), "u", "v")
    df = pd.DataFrame({"group": g, "prediction": rng.binomial(1, 0.5, 100), **feats})
    raw = {k: stats.chi2_contingency(pd.crosstab(df[k], g).to_numpy())[1] for k in feats}
    adj = dict(zip(raw, _bh(list(raw.values()))))
    out = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    (z,) = [p for p in out["data"]["proxies"]["proxies"] if p["feature"] == "zip"]
    assert z["pValue"] == pytest.approx(raw["zip"], rel=1e-9)
    assert z["pValueAdjusted"] == pytest.approx(adj["zip"], rel=1e-9)
    assert z["pValueAdjusted"] < 0.05
    # A univariate entry is graded by the run's tier rule on the pair's own
    # bound: identify_proxy_features' risk words (high from 0.7) said "medium".
    counts = pd.crosstab(df["zip"], g).to_numpy()
    bound = _v_lower(counts)
    assert z["method"] == "categorical"
    assert z["severityBasis"]["method"] == "cramers_v"
    assert z["severityBasis"]["strength"] == pytest.approx(_bergsma_v(counts), rel=1e-9)
    assert z["severityBasis"]["strengthLowerBound"] == pytest.approx(bound, abs=1e-6)
    assert 0.30 <= bound < 0.7 and z["severity"] == "critical"


def test_the_run_level_false_finding_rate_on_pure_noise_is_near_alpha():
    """Thirty runs of ten random features against three attributes, 50 rows per
    group. Measured before (each pair at 0.05 on its own): 77 to 79 percent of
    such runs showed at least one proxy link. A run-level rate of 0.05 allows
    about 1.5 of 30; more than 5 has binomial probability 0.003."""
    hits = 0
    for seed in range(30):
        rng = np.random.default_rng(500 + seed)
        n = 50
        d = _attrs(rng, n)
        for i in range(10):
            d[f"c{i}"] = rng.choice(["x", "y", "z"], size=2 * n)
        out = _quiet(_proxies, pd.DataFrame(d), ATTRS)
        hits += bool([p for p in out["proxies"] if p.get("protectedAttribute") in ATTRS])
    assert hits <= 5


def test_a_univariate_entry_is_held_to_the_runs_correction_not_its_own():
    """A binary feature following a1 two times in three, 50 rows per group, beside
    nine random features and two more attributes (seed found by search): Yates p
    0.0027, so identify_proxy_features returns it (its own correction is over the
    columns screened against a1 alone), but the Benjamini-Hochberg p over the
    run's 30 pairs is 0.080. It is not shown, by the univariate screen or the
    crosswalk."""
    rng = np.random.default_rng(12)
    n = 50
    d = _attrs(rng, n)
    for i in range(1, 10):
        d[f"c{i}"] = rng.choice(["x", "y", "z"], 2 * n)
    d["c0"] = np.where((d["a1"] == "A") == (rng.random(2 * n) < 0.66), "u", "v")
    df = pd.DataFrame(d)
    feats = [f"c{i}" for i in range(10)]
    keys = [(f, a) for f in feats for a in ATTRS]
    raw = [stats.chi2_contingency(pd.crosstab(df[f], df[a]).to_numpy())[1] for f, a in keys]
    adj = dict(zip(keys, _bh(raw)))
    assert raw[keys.index(("c0", "a1"))] < 0.005 and adj[("c0", "a1")] >= 0.05
    uni = _quiet(identify_proxy_features, df, "a1")
    assert [r["column"] for r in uni] == ["c0"]
    out = _quiet(_proxies, df, ATTRS)
    assert not [
        p for p in out["proxies"] if (p["feature"], p["protectedAttribute"]) == ("c0", "a1")
    ]
    assert out["pairsTested"] == 30 and out["notSignificantCount"] == 30


def test_permutation_draws_are_sized_so_a_corrected_p_can_pass():
    """Eleven numeric features against three attributes: 33 permutation tests.
    At 199 draws a p-value is never below 1/200, so the smallest adjusted p is
    33/200 = 0.165 and no numeric proxy can ever be shown. The draws are raised
    to ceil(2 * 33 / 0.05) = 1320, so a proxy no permutation reaches has p
    1/1321 and adjusted p 33/1321."""
    rng = np.random.default_rng(9)
    n = 50
    d = _attrs(rng, n)
    for i in range(10):
        d[f"z{i}"] = rng.normal(0, 1, 2 * n)
    d["proxy"] = rng.normal(0, 1, 2 * n) + np.where(d["a1"] == "A", 3.0, 0.0)
    df = pd.DataFrame(d)
    fam = _quiet(_proxy_family, df, [f"z{i}" for i in range(10)] + ["proxy"], ATTRS)
    draws = math.ceil(2 * 33 / 0.05)
    link = fam[("proxy", "a1")]
    assert link["test"] == "permutation_correlation_ratio"
    assert link["pValue"] == pytest.approx(1 / (draws + 1), rel=1e-12)
    assert link["pValueAdjusted"] == pytest.approx(33 / (draws + 1), rel=1e-12)
    out = _quiet(_proxies, df, ATTRS)
    assert [p for p in out["proxies"] if (p["feature"], p["protectedAttribute"]) == ("proxy", "a1")]


def test_a_resampled_p_at_its_floor_over_a_wide_family_is_could_not_check():
    """170 numeric features against three attributes: 510 permutation tests.
    The draws are capped at 9999, so a proxy no permutation reaches has p
    1/10000 and adjusted p 510/10000 = 0.051: its test cannot tell it from a
    real association at the corrected level. That is could-not-check, never
    "not significant"."""
    rng = np.random.default_rng(13)
    n = 50
    d = _attrs(rng, n)
    for i in range(169):
        d[f"z{i}"] = rng.normal(0, 1, 2 * n)
    d["proxy"] = rng.normal(0, 1, 2 * n) + np.where(d["a1"] == "A", 3.0, 0.0)
    df = pd.DataFrame(d)
    feats = [f"z{i}" for i in range(169)] + ["proxy"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fam = _proxy_family(df, feats, ATTRS)
    assert any("510 tests in one family" in str(w.message) for w in caught)
    link = fam[("proxy", "a1")]
    assert link["pValue"] == pytest.approx(1 / 10000, rel=1e-12)
    assert link["pValueAdjusted"] == pytest.approx(510 / 10000, rel=1e-12)
    assert link["resolutionLimited"] is True
    assert "could not check" in link["reason"]
    # Control: a null pair of the same family is an ordinary non-significant one.
    assert fam[("z0", "a1")]["resolutionLimited"] is False


def test_the_linker_reads_the_family_and_corrects_on_its_own_without_one():
    rng = np.random.default_rng(21)
    n = 80
    d = _attrs(rng, n)
    d["x"] = np.where(
        (d["a2"] == "A") == (rng.random(2 * n) < 0.8), "u", rng.choice(["v", "w"], 2 * n)
    )
    df = pd.DataFrame(d)
    raw = [stats.chi2_contingency(pd.crosstab(df["x"], df[a]).to_numpy())[1] for a in ATTRS]
    adj = _bh(raw)
    link = _quiet(_best_protected_link, df, "x", ATTRS)
    assert link["attr"] == "a2"
    assert link["pValue"] == pytest.approx(raw[1], rel=1e-9)
    assert link["pValueAdjusted"] == pytest.approx(adj[1], rel=1e-9)
    # Given the run's family, the linker reports that family's adjusted p.
    fam = _quiet(_proxy_family, df, ["x"], ATTRS)
    fam[("x", "a2")]["pValueAdjusted"] = 0.0123
    assert _best_protected_link(df, "x", ATTRS, family=fam)["pValueAdjusted"] == 0.0123
    # The gate is the adjusted p: a raw p below 0.05 whose run-level adjustment
    # is not names no attribute.
    fam[("x", "a2")]["pValueAdjusted"] = 0.2
    assert fam[("x", "a2")]["pValue"] < 0.05
    assert _best_protected_link(df, "x", ATTRS, family=fam) is None


# ---------------------------------------------------------------------------
# 2. A tier claims only what the sample supports
# ---------------------------------------------------------------------------


def test_bound_helpers_match_their_definitions():
    t = np.array([[40, 22], [18, 36]])
    assert A.cramers_v_lower_bound(t) == pytest.approx(_v_lower(t), abs=1e-6)
    assert A.cramers_v_lower_bound(np.array([[25, 25], [25, 25]])) == 0.0
    assert A.eta_squared_lower_bound(0.12, 3, 90) == pytest.approx(
        _eta2_lower(0.12, 3, 90), abs=1e-6
    )
    z = math.atanh(0.4) - stats.norm.ppf(0.95) * math.sqrt(1.06 / 47)
    assert A.correlation_lower_bound(-0.4, 50, spearman=True) == pytest.approx(
        math.tanh(z), rel=1e-12
    )
    assert A.correlation_lower_bound(0.05, 50) == 0.0
    assert A.correlation_lower_bound(0.5, 3) is None
    assert _proxy_tier(None) == "warn"


def test_a_significant_weak_association_at_50_rows_per_group_is_not_high():
    """A binary feature following the group 62 percent of the time, 50 rows per
    group: corrected V 0.22, Yates p 0.027. On the point estimate the tier was
    "high" (V >= 0.15) and the opinion carried a proxy finding; the one-sided
    95% lower bound is 0.076, so "medium", and no finding."""
    rng = np.random.default_rng(4)
    g = np.array(["A"] * 50 + ["B"] * 50)
    x = np.where((g == "A") == (rng.random(100) < 0.62), "u", "v")
    df = pd.DataFrame({"group": g, "prediction": rng.binomial(1, 0.5, 100), "x": x})
    counts = pd.crosstab(df["x"], df["group"]).to_numpy()
    v, bound = _bergsma_v(counts), _v_lower(counts)
    assert 0.15 <= v < 0.30 and stats.chi2_contingency(counts)[1] < 0.05
    assert _tier(bound) == "medium" and _tier(v) == "high"
    out = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    px = out["data"]["proxies"]
    (link,) = [p for p in px["proxies"] if p["feature"] == "x"]
    assert link["linkSource"] == "crosswalk"
    assert link["strength"] == pytest.approx(v, rel=1e-9)
    assert link["strengthLowerBound"] == pytest.approx(bound, abs=1e-6)
    assert link["severity"] == _tier(bound)
    assert "lower confidence bound" in px["severityRule"]
    assert not [f for f in out["data"]["assurance"]["findings"] if f["type"] == "proxy_features"]


def test_control_a_real_proxy_on_a_large_sample_keeps_its_tier():
    rng = np.random.default_rng(1)
    g = np.array(["A"] * 300 + ["B"] * 300)
    x = np.where((g == "A") == (rng.random(600) < 0.62), "u", "v")
    df = pd.DataFrame({"group": g, "prediction": rng.binomial(1, 0.5, 600), "x": x})
    counts = pd.crosstab(df["x"], df["group"]).to_numpy()
    bound = _v_lower(counts)
    assert _tier(bound) == "high"
    out = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    (link,) = [p for p in out["data"]["proxies"]["proxies"] if p["feature"] == "x"]
    assert link["strengthLowerBound"] == pytest.approx(bound, abs=1e-6)
    assert link["severity"] == "high"


# ---------------------------------------------------------------------------
# 3. identify_proxy_features: the same rule as Pulse
# ---------------------------------------------------------------------------


def test_identify_proxy_features_corrects_tests_and_bounds_a_categorical_scan():
    """Eight random three-level columns and one real proxy against a two-group
    attribute. Every column is tested (chi-square), the p-values corrected
    together; the strength is Bergsma's V and the risk level reads its bound."""
    rng = np.random.default_rng(2)
    g = np.array(["A"] * 30 + ["B"] * 30)
    feats = {f"c{i}": rng.choice(["x", "y", "z"], 60) for i in range(8)}
    feats["proxy"] = np.where((g == "A") == (rng.random(60) < 0.95), "u", "v")
    df = pd.DataFrame({"group": g, **feats})
    raw = {k: stats.chi2_contingency(pd.crosstab(df[k], g).to_numpy())[1] for k in feats}
    adj = dict(zip(raw, _bh(list(raw.values()))))
    res = _quiet(identify_proxy_features, df, "group")
    by_col = {r["column"]: r for r in res}
    # c7: corrected V 0.34 and chi-square p 0.012 on its own, adjusted 0.098: a
    # "low" risk proxy before, now not returned and named as not significant.
    c7 = _bergsma_v(pd.crosstab(df["c7"], g).to_numpy())
    assert c7 >= 0.3 and raw["c7"] < 0.05 and adj["c7"] >= 0.05
    assert "c7" not in by_col
    assert res.not_significant["c7"] == pytest.approx(adj["c7"], rel=1e-9)
    assert res.n_tested == 9
    # Control: the real proxy, with its exact statistic, test and level.
    p = by_col["proxy"]
    counts = pd.crosstab(df["proxy"], g).to_numpy()
    assert p["abs_correlation"] == pytest.approx(_bergsma_v(counts), rel=1e-9)
    assert p["p_value"] == pytest.approx(raw["proxy"], rel=1e-9)
    assert p["p_value_adjusted"] == pytest.approx(adj["proxy"], rel=1e-9)
    assert p["test"] == "chi_square"
    bound = _v_lower(counts)
    assert p["strength_lower_bound"] == pytest.approx(bound, abs=1e-6)
    assert p["risk_level"] == ("high" if bound >= 0.7 else "medium" if bound >= 0.5 else "low")
    assert set(p) >= {"column", "correlation", "abs_correlation", "correlation_type", "risk_level"}


@pytest.mark.parametrize("seed", [6, 15, 27])
def test_identify_proxy_features_shows_no_chance_correlation_ratio(seed):
    """Three groups of ten and a numeric column drawn independently (the
    follow-ups 4 frames): its uncorrected eta is at least 0.3, so it was a
    "low" risk proxy here and in the Navigator."""
    rng = np.random.default_rng(seed)
    g = np.repeat(["A", "B", "C"], 10)
    x = rng.normal(0, 1, 30)
    grand = x.mean()
    eta2 = sum(10 * (x[g == k].mean() - grand) ** 2 for k in "ABC") / ((x - grand) ** 2).sum()
    assert math.sqrt(eta2) >= 0.3
    res = _quiet(identify_proxy_features, pd.DataFrame({"group": g, "income": x}), "group")
    assert [r for r in res if r["column"] == "income"] == []


def test_control_identify_proxy_features_grades_a_numeric_proxy_on_corrected_eta():
    rng = np.random.default_rng(5)
    g = np.repeat(["A", "B", "C"], 30)
    x = rng.normal(0, 1, 90) + np.select([g == "A", g == "B"], [1.5, 0.75], 0.0)
    res = _quiet(identify_proxy_features, pd.DataFrame({"group": g, "income": x}), "group")
    (r,) = res
    grand = x.mean()
    eta2 = sum(30 * (x[g == k].mean() - grand) ** 2 for k in "ABC") / ((x - grand) ** 2).sum()
    eps2 = eta2 - 2 / 87 * (1 - eta2)
    assert r["abs_correlation"] == pytest.approx(math.sqrt(eps2), rel=1e-9)
    assert r["abs_correlation"] < math.sqrt(eta2)
    bound = math.sqrt(_eta2_lower(eta2, 3, 90))
    assert r["strength_lower_bound"] == pytest.approx(bound, abs=1e-6)
    assert r["risk_level"] == ("high" if bound >= 0.7 else "medium" if bound >= 0.5 else "low")
    assert r["p_value_adjusted"] < 0.05 and r["test"] == "permutation_correlation_ratio"


# ---------------------------------------------------------------------------
# 4. A chain states an outcome gap only when one was shown
# ---------------------------------------------------------------------------


def _chain_frame(gap: bool, seed=3, n=150):
    rng = np.random.default_rng(seed)
    g = np.array(["A"] * n + ["B"] * n)
    rate = np.where(g == "A", 0.7, 0.2) if gap else np.full(2 * n, 0.5)
    return pd.DataFrame(
        {
            "group": g,
            "prediction": (rng.random(2 * n) < rate).astype(int),
            "zip": np.where((g == "A") == (rng.random(2 * n) < 0.9), "10001", "20002"),
        }
    )


def test_a_chain_says_no_gap_was_shown_when_the_attribute_has_none():
    """Measured before: "'zip' is a proxy for 'group' (strength 0.80); 'group'
    has an adverse-impact outcome gap", beside a perVariable row reading pass."""
    out = _quiet(run_pulse, _chain_frame(gap=False), {"protected_attributes": ["group"]})
    data = out["data"]
    (row,) = [r for r in data["perVariable"] if r["attribute"] == "group"]
    assert row["assessable"] and not row["significant"] and row["tone"] == "pass"
    (ch,) = [c for c in data["proxies"]["chains"] if c.get("method") == "synthesised_from_proxy"]
    assert ch["outcomeGap"] == "not_shown"
    assert "has a significant adverse outcome gap" not in ch["detail"]
    assert "adverse-impact outcome gap" not in ch["detail"]
    assert ch["detail"].endswith(
        f"The outcome reading for 'group' in this run (gap {row['gap']:.2f}) shows no "
        "adverse gap, so this is a route the trait could take to the decision, not one "
        "shown to carry a gap."
    )


def test_control_a_chain_states_a_gap_that_was_measured_and_shown():
    df = _chain_frame(gap=True)
    rates = df.groupby("group")["prediction"].mean()
    out = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    data = out["data"]
    (row,) = [r for r in data["perVariable"] if r["attribute"] == "group"]
    assert row["significant"] is True and row["tone"] in ("warn", "critical")
    assert row["gap"] == pytest.approx(abs(rates["A"] - rates["B"]), abs=1e-9)
    (ch,) = [c for c in data["proxies"]["chains"] if c.get("method") == "synthesised_from_proxy"]
    assert ch["outcomeGap"] == "shown"
    assert (
        f"'group' has a significant adverse outcome gap in this run (gap {row['gap']:.2f})"
        in (ch["detail"])
    )
    assert "Removing 'zip' alone will not de-bias the decision" in ch["detail"]


def test_a_chain_over_an_unconfirmed_gap_says_it_is_not_confirmed():
    """A warn tone the correction did not confirm (the recruitment data's race
    row) is a measured gap, not a shown one."""
    row = {"assessable": True, "significant": False, "tone": "warn", "gap": 0.0812}
    state, text = _chain_outcome_gap("last_name", "race", row, True)
    assert state == "unconfirmed"
    assert text == (
        "An outcome gap was measured for 'race' in this run (gap 0.08) but is not "
        "statistically confirmed, so this is a route the trait could take to the decision, "
        "not one shown to carry a gap."
    )
    row["significant"] = True
    assert _chain_outcome_gap("last_name", "race", row, True)[0] == "shown"


def test_a_chain_over_an_unassessed_attribute_says_so():
    state, text = _chain_outcome_gap(
        "zip", "group", {"assessable": False, "reason": "Only one group was observed."}, True
    )
    assert state == "not_assessed"
    assert text == (
        "The outcome gap for 'group' was not assessed (Only one group was observed), so "
        "whether the trait reaches the decision through this chain is not known."
    )
    assert _chain_outcome_gap("zip", "group", None, True)[0] == "not_read"


# ---------------------------------------------------------------------------
# 5. The model's score is declared or unambiguous, never guessed
# ---------------------------------------------------------------------------


def test_the_recruitment_score_is_the_models_not_a_feature():
    """Measured before: every score stage read 'skill_match_score' (the first
    column ending in "_score"): on these 400 rows the Pareto sweep's baseline
    gap for gender read 0.044 on it and 0.152 on the model's own score."""
    df = pd.read_csv(
        "docs/site/test-objects/data/predictive/recruitment_fairness_dataset.csv", nrows=400
    )
    df = df.drop(columns=["true_qualification_score", "_bias_flags"])
    schema = _quiet(
        classify_column_roles,
        df,
        declared_protected=["gender"],
        declared_prediction="invite_decision",
        declared_target=None,
    )
    got = _model_score_column(df, schema["model_output"], None, "invite_decision", None)
    assert got["column"] == "model_score" and got["source"] == "model_output_role"
    assert got["reason"] is None


def test_several_or_no_score_candidates_are_refused_by_name():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "score": rng.random(50),
            "probability": rng.random(50),
            "skill_match_score": rng.random(50),
            "decision": rng.binomial(1, 0.5, 50),
        }
    )
    two = _model_score_column(df, [], None, "decision", None)
    assert two["column"] is None and two["candidates"] == ["probability", "score"]
    assert two["reason"].startswith(
        'Several columns could be the model\'s score ("probability", "score")'
    )
    none = _model_score_column(df[["skill_match_score", "decision"]], [], None, "decision", None)
    assert none["column"] is None
    assert (
        '"skill_match_score" is named like a score but not read as the model\'s output'
        in (none["reason"])
    )
    # Declared wins; a declared column that is absent is refused, never replaced.
    assert _model_score_column(df, [], "skill_match_score", "decision", None)["column"] == (
        "skill_match_score"
    )
    gone = _model_score_column(df, [], "model_prob", "decision", None)
    assert gone["column"] is None and '"model_prob" is not a column' in gone["reason"]
    # Control: one exact name is unambiguous.
    one = _model_score_column(df[["probability", "decision"]], [], None, "decision", None)
    assert one["column"] == "probability" and one["source"] == "name"


def test_pulse_states_why_no_score_was_read():
    rng = np.random.default_rng(1)
    n = 200
    g = np.array(["A"] * n + ["B"] * n)
    df = pd.DataFrame(
        {
            "group": g,
            "prediction": rng.binomial(1, 0.5, 2 * n),
            "label": rng.binomial(1, 0.5, 2 * n),
            "credit_score": rng.normal(600, 50, 2 * n),
        }
    )
    data = _quiet(run_pulse, df, {"protected_attributes": ["group"]})["data"]
    sc = data["dataPreparation"]["scoreColumn"]
    assert sc["column"] is None and '"credit_score" is named like a score' in sc["reason"]
    assert data["calibration"]["available"] is False
    assert sc["reason"] in data["calibration"]["reason"]
    # Control: the same frame with the score declared reads it.
    data = _quiet(
        run_pulse, df, {"protected_attributes": ["group"], "score_column": "credit_score"}
    )["data"]
    assert data["dataPreparation"]["scoreColumn"]["column"] == "credit_score"
    assert data["dataPreparation"]["scoreColumn"]["source"] == "declared"


# ---------------------------------------------------------------------------
# 6. A raw numeric attribute: banded by run_pulse, named when it is not
# ---------------------------------------------------------------------------


def test_an_unbanded_numeric_attribute_is_named_as_such():
    rng = np.random.default_rng(0)
    age = rng.integers(20, 63, 300)
    df = pd.DataFrame({"age": age, "x": np.where(age > 40, "u", "v")})
    out = _quiet(_proxies, df, ["age"])
    (na,) = out["attributesNotAssessed"]
    k = len(np.unique(age))
    assert na["reason"] == _PROXY_UNBANDED_NUMERIC.format(k=k)
    assert "was not banded" in na["reason"] and len(na["groupSizes"]) == k


def test_control_run_pulse_bands_a_raw_age_and_screens_it():
    rng = np.random.default_rng(0)
    age = rng.integers(20, 63, 300)
    df = pd.DataFrame(
        {"age": age, "prediction": rng.binomial(1, 0.5, 300), "x": np.where(age > 40, "u", "v")}
    )
    data = _quiet(run_pulse, df, {"protected_attributes": ["age"]})["data"]
    assert data["proxies"]["attributesNotAssessed"] == []
    assert [p for p in data["proxies"]["proxies"] if p["feature"] == "x"]
    assert any("age bands" in b["detail"] for b in data["dataPreparation"]["binning"])
