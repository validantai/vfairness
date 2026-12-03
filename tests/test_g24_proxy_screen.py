"""G-24, with the proxy parts of G-03, G-05 and G-55: the proxy screen on one
type-aware estimator with a tested null.

Each test here fails on the code before this change (each says how), and passes
after it. The research page that motivates them is
https://docs.validant.ai/digital-trust/bias-detection-state-of-the-art.html#improvement-options
"""

from __future__ import annotations

import math
import warnings
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from vfairness import _association as A
from vfairness.evaluation.vfairness_metrics import discovery as D
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import proxy as P
from vfairness.preprocessing.bias_detection.detector import BiasDetector


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _scrambled_codes_frame(n: int = 800, seed: int = 0) -> pd.DataFrame:
    """Race and ZIP both integer-coded, the ZIP a deterministic function of race
    whose code ORDER is scrambled, so Pearson on the codes is near zero while the
    association is perfect."""
    rng = np.random.default_rng(seed)
    race = rng.choice([1, 2, 3, 4], n)
    zip_code = pd.Series(race).map({1: 20, 2: 40, 3: 10, 4: 30}).to_numpy()
    return pd.DataFrame({"race": race, "zip": zip_code, "noise": rng.normal(size=n)})


# --- the nominal override -----------------------------------------------------


def test_integer_codes_declared_nominal_are_measured_as_categories():
    """Before: no ``nominal_columns`` (TypeError), and the codes were read as
    numbers, so Pearson on a scrambled code order missed a perfect proxy."""
    df = _scrambled_codes_frame()
    assert abs(np.corrcoef(df["race"], df["zip"])[0, 1]) < 0.1, "precondition"

    found = _quiet(P.identify_proxy_variables, df, ["race"], nominal_columns=["race", "zip"])
    by_feature = {r.feature: r for r in found}
    assert "zip" in by_feature
    assert by_feature["zip"].correlation_type == "Cramér's V"
    assert by_feature["zip"].correlation > 0.95
    assert by_feature["zip"].risk_level is P.ProxyRiskLevel.CRITICAL
    assert by_feature["zip"].evidence["type_basis"]["feature"] == "declared nominal"


def test_without_the_declaration_the_same_codes_read_as_numbers():
    """The control that shows why the override exists: undeclared, the dtype
    rule applies and the scrambled codes carry no linear association. The
    column is still NAMED like a race proxy, so it comes back as a name prior,
    never as a measured finding."""
    df = _scrambled_codes_frame()
    found = _quiet(P.identify_proxy_variables, df, ["race"])
    (row,) = [r for r in found if r.feature == "zip"]
    assert row.evidence_kind == P.NAME_PRIOR
    assert row.risk_level is P.ProxyRiskLevel.LOW
    assert row.correlation_type == "|Pearson r|"


def test_association_strength_takes_the_override():
    df = _scrambled_codes_frame()
    as_numbers = _quiet(D.association_strength, df["zip"], df["race"])
    as_categories = _quiet(
        D.association_strength, df["zip"], df["race"], a_nominal=True, b_nominal=True
    )
    assert as_numbers < 0.1
    assert as_categories > 0.95


# --- a name only marks a pair for review ---------------------------------------


def _moderate_zip_frame(n: int = 1500, seed: int = 1) -> pd.DataFrame:
    """A ZIP column moderately associated with race (Cramér's V about 0.4)."""
    rng = np.random.default_rng(seed)
    race = rng.choice(["W", "B"], n)
    zip_code = np.where(
        rng.random(n) < 0.4, np.where(race == "W", "Z1", "Z2"), rng.choice(["Z1", "Z2"], n)
    )
    return pd.DataFrame({"race": race, "zip_code": zip_code})


def test_a_name_match_no_longer_promotes_a_medium_association_to_critical():
    """Before: 'zip_code' is a high-risk name for race, so a measured 0.3 to 0.5
    association was promoted to CRITICAL with 'Removing this feature is strongly
    recommended'."""
    found = _quiet(P.identify_proxy_variables, _moderate_zip_frame(), ["race"])
    (zip_row,) = [r for r in found if r.feature == "zip_code"]
    assert 0.3 <= zip_row.correlation < 0.5, "precondition: a medium association"
    assert zip_row.risk_level is P.ProxyRiskLevel.MEDIUM
    assert zip_row.evidence_kind == "measured_association"
    assert zip_row.evidence["name_match"] == "high"
    assert not any("strongly recommended" in text for text in zip_row.recommendations)


def test_a_name_without_an_association_is_a_low_review_entry():
    """Before: a 'surname' column unrelated to race was dropped by the p-value
    gate (or, by chance, graded on its name). It is now a name prior."""
    rng = np.random.default_rng(2)
    n = 600
    df = pd.DataFrame(
        {"race": rng.choice(["W", "B", "A"], n), "surname": rng.choice(list("abcdefgh"), n)}
    )
    found = _quiet(P.identify_proxy_variables, df, ["race"])
    (row,) = [r for r in found if r.feature == "surname"]
    assert row.evidence_kind == P.NAME_PRIOR
    assert row.risk_level is P.ProxyRiskLevel.LOW
    assert row.recommendations[0].startswith("REVIEW:")
    assert "not a finding" in row.recommendations[0]


@pytest.mark.parametrize(
    "feature, attr",
    [("unzipped_size", "race"), ("username", "race"), ("zipper_length", "income")],
)
def test_names_match_on_whole_tokens_only(feature, attr):
    """Before: substring matching, so 'zip' matched 'unzipped_size' and 'name'
    matched 'username' (both returned 'high')."""
    assert P._check_known_patterns(feature, attr) is None


def test_the_most_specific_keyword_decides_the_tier():
    """'job_title' is a medium-risk keyword for gender; the high-risk 'title'
    token it contains used to win because high-risk keywords were tried first."""
    assert P._check_known_patterns("job_title", "gender") == "medium"
    assert P._check_known_patterns("title", "gender") == "high"


def test_the_removal_recommendation_needs_a_measured_critical_association():
    recs = P._generate_proxy_recommendations("zip", "race", P.ProxyRiskLevel.CRITICAL, 0.8)
    assert "strongly recommended" in recs[0]
    assert P._determine_risk_level(0.31, "zip", "race", True) is P.ProxyRiskLevel.MEDIUM


# --- the permutation test and the family correction ----------------------------


def test_every_pair_carries_a_permutation_p_and_one_family_correction():
    """Before: an ANOVA / chi-square / Pearson p per pair depending on the
    branch, never corrected, and no adjusted_pvalue, correction_method or
    family_size on the result."""
    rng = np.random.default_rng(3)
    n = 500
    race = rng.choice(["W", "B"], n)
    df = pd.DataFrame(
        {
            "race": race,
            "income": np.where(race == "W", 1.0, 0.0) + rng.normal(0, 0.6, n),
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.choice(list("xyz"), n),
        }
    )
    found = _quiet(P.identify_proxy_variables, df, ["race"])
    (income,) = [r for r in found if r.feature == "income"]
    tested = [row for row in found.test_ledger if row.get("pvalue") is not None]
    assert len(tested) == 4
    assert income.family_size == 4
    assert income.correction_method == "benjamini_hochberg"
    assert income.pvalue == pytest.approx(1 / 200)
    assert income.adjusted_pvalue >= income.pvalue
    assert all(row["family"] == P.PROXY_FAMILY for row in found.test_ledger)


def test_an_unknown_correction_is_refused():
    with pytest.raises(ConfigurationError):
        P.identify_proxy_variables(_moderate_zip_frame(), ["race"], correction="holm-ish")


def test_the_permutation_null_holds_its_level_under_independence():
    """Under independence the p-values must not reject more than about alpha.
    A statistic computed one way and permuted another would drift here."""
    rng = np.random.default_rng(4)
    rejections = 0
    trials = 120
    for i in range(trials):
        a = pd.Series(rng.choice(list("abcd"), 150))
        b = pd.Series(rng.choice(list("xyz"), 150))
        p, _n = A.permutation_pvalue(a, b, n_permutations=99, random_state=i)
        rejections += int(p is not None and p <= 0.05)
    assert rejections / trials <= 0.12


@pytest.mark.parametrize("kind", ["nominal", "mixed", "numeric"])
def test_the_permuted_statistic_is_the_reported_statistic(kind):
    rng = np.random.default_rng(5)
    n = 300
    g = pd.Series(rng.choice(list("abc"), n))
    x = pd.Series(g.map({"a": 0.0, "b": 1.0, "c": 2.0}) + rng.normal(0, 1, n))
    y = pd.Series(x * 0.5 + rng.normal(0, 1, n))
    a, b = {"nominal": (g, pd.Series(rng.choice(list("pq"), n))), "mixed": (x, g)}.get(kind, (x, y))
    reported = _quiet(D.association_strength, a, b)
    av, bv, an, bn = A.aligned_pair(a, b)
    observed, _draw = A._statistic(av, bv, an, bn)
    assert observed == pytest.approx(reported, abs=1e-9)


def test_one_cramers_v_for_the_whole_library_on_a_two_by_two_table():
    """G-05. The proxy screen used scipy's Yates-corrected chi-square under the
    Bergsma correction on a 2x2 table, so its V differed from
    association_strength's on the same data."""
    rng = np.random.default_rng(6)
    n = 400
    a = rng.choice(["m", "f"], n)
    b = np.where(rng.random(n) < 0.3, a, rng.choice(["m", "f"], n))
    df = pd.DataFrame({"gender": a, "flag": b})
    table = pd.crosstab(df["flag"], df["gender"]).to_numpy()
    expected, why = A.bergsma_cramers_v(table)
    assert why == ""
    out = _quiet(P.compute_proxy_correlations, df, "flag", "gender")
    assert out["all_correlations"]["cramers_v"] == pytest.approx(expected, abs=1e-12)
    assert _quiet(D._cramers_v, df["flag"], df["gender"]) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "table, reason",
    [
        (np.zeros((0, 0)), A.EMPTY_TABLE),
        (np.array([[5, 7, 9]]), A.SINGLE_LEVEL),
        (np.eye(6), A.CORRECTION_CONSUMED_TABLE),
    ],
)
def test_the_shared_helper_refuses_with_a_reason(table, reason):
    v, why = A.bergsma_cramers_v(table)
    assert math.isnan(v)
    assert why == reason


# --- the ledger: nothing leaves without a trace ---------------------------------


def test_a_pair_that_raises_is_recorded_as_failed():
    """Before: ``except Exception: return None`` dropped the pair with no trace,
    so a feature the screen could not measure read like a clean one."""
    df = _moderate_zip_frame()
    df["other"] = np.random.default_rng(7).normal(size=len(df))
    real = P._measure_pair

    def flaky(frame, feature, attr, **kwargs):
        if feature == "other":
            raise RuntimeError("boom")
        return real(frame, feature, attr, **kwargs)

    with mock.patch.object(P, "_measure_pair", side_effect=flaky):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            found = P.identify_proxy_variables(df, ["race"])
    (row,) = [r for r in found.test_ledger if r["outcome"] == "other"]
    assert row["status"] == "failed"
    assert "RuntimeError" in row["reason"]
    assert row in found.not_assessed
    assert any("raised while being measured" in str(w.message) for w in caught)


def test_the_ledger_has_one_row_per_pair_with_the_contract_keys():
    rng = np.random.default_rng(8)
    n = 300
    df = pd.DataFrame(
        {
            "race": rng.choice(["W", "B"], n),
            "id_like": [f"id{i}" for i in range(n)],
            "sparse": [1.0] * 50 + [np.nan] * (n - 50),
            "x": rng.normal(size=n),
        }
    )
    found = _quiet(P.identify_proxy_variables, df, ["race", "missing_attr"])
    statuses = {(r["subject"], r["outcome"]): r["status"] for r in found.test_ledger}
    # G-10: a high-cardinality column is screened by out-of-fold target
    # encoding, where a value seen once carries nothing; a column of unique
    # values therefore cannot be tested at all (G2-R, 2026-12-01), and skip
    # gives the not-testable row too.
    assert statuses[("race", "id_like")] == "not_testable"
    skipped = _quiet(P.identify_proxy_variables, df, ["race"], high_cardinality="skip")
    assert {r["outcome"]: r["status"] for r in skipped.test_ledger}["id_like"] == "not_testable"
    assert statuses[("race", "sparse")] == "below_minimum_size"
    assert statuses[("race", "x")] == "clean"
    assert statuses[("missing_attr", "*")] == "not_testable"
    keys = {
        "subject",
        "outcome",
        "test",
        "n_per_group",
        "status",
        "reason",
        "family",
        "family_size",
    }
    assert all(keys <= set(row) for row in found.test_ledger)


def _one_proxy_frame(n: int = 300, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    race = rng.choice(["A", "B"], n)
    income = np.where(race == "A", 1.0, 5.0) + rng.normal(0, 0.1, n)
    return pd.DataFrame({"race": race, "income": income, "noise": rng.normal(size=n)})


def test_an_undefined_association_is_not_testable_not_screened_clean():
    """A protected attribute holding ONE value has no association with anything:
    the estimator returns NaN. identify_proxy_variables must record every such
    pair as not_testable (could-not-check) and screen none of them, never let
    the NaN into the measured family where it reads as a clean pair."""
    frame = _one_proxy_frame().assign(race="A")
    found = _quiet(P.identify_proxy_variables, frame, ["race"], include_known_patterns=False)

    assert list(found) == []
    rows = {r["outcome"]: r for r in found.test_ledger if r["subject"] == "race"}
    assert set(rows) == {"income", "noise"}
    assert {r["status"] for r in rows.values()} == {"not_testable"}
    assert {r["outcome"] for r in found.not_assessed} == {"income", "noise"}
    assert all(r["status"] != "clean" for r in found.test_ledger)


def test_control_the_same_frame_with_two_groups_measures_the_proxy():
    """OVER-CORRECTION CONTROL: with both groups present the pair is measured,
    and the association equals the correlation ratio computed here."""
    frame = _one_proxy_frame()
    found = _quiet(P.identify_proxy_variables, frame, ["race"], include_known_patterns=False)

    x = frame["income"].to_numpy()
    g = frame["race"].to_numpy()
    between = sum((g == k).sum() * (x[g == k].mean() - x.mean()) ** 2 for k in np.unique(g))
    eta = float(np.sqrt(between / ((x - x.mean()) ** 2).sum()))

    (proxy,) = list(found)
    assert proxy.feature == "income"
    assert proxy.correlation == pytest.approx(eta, abs=1e-9)
    assert proxy.risk_level is P.ProxyRiskLevel.CRITICAL
    assert found.not_assessed == []


def test_mutual_information_is_deprecated_and_not_published():
    with pytest.warns(DeprecationWarning, match="include_mutual_information"):
        found = P.identify_proxy_variables(
            _moderate_zip_frame(), ["race"], include_mutual_information=True
        )
    assert all(r.mutual_information is None for r in found)
    assert all("correlation_measures" not in r.evidence for r in found)


def test_one_label_per_row_never_reads_as_a_perfect_proxy():
    """The one-row-per-level partition makes eta exactly 1.0 by arithmetic. It
    is refused (association_strength) and, whatever happens, never CRITICAL."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"race": [f"r{i}" for i in range(120)], "age": rng.normal(45, 12, 120)})
    found = _quiet(P.identify_proxy_variables, df, ["race"])
    assert all(r.risk_level is not P.ProxyRiskLevel.CRITICAL for r in found)


# --- BiasDetector passes the outcome column -------------------------------------


def test_the_detector_keeps_its_outcome_out_of_the_proxy_screen():
    """Before: identify_proxies did not pass outcome_column, so a target named
    anything but the generic hints was screened as its own proxy: an 85 / 15
    approval split came back as 'approved' CRITICAL proxy of gender."""
    rng = np.random.default_rng(7)
    n = 500
    g = rng.choice(["m", "f"], n)
    approved = np.where(g == "m", rng.random(n) < 0.85, rng.random(n) < 0.15).astype(int)
    frame = pd.DataFrame({"gender": g, "score": rng.normal(0, 1, n), "approved": approved})
    detector = BiasDetector(frame, protected_attributes=["gender"], outcome_column="approved")
    found = _quiet(detector.identify_proxies)
    assert "approved" not in {r.feature for r in found}
    assert "approved" not in {row["outcome"] for row in found.test_ledger}


# --- multivariate leakage ------------------------------------------------------


def _leak_frame(n: int = 400, seed: int = 9) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    race = rng.choice(["a", "b", "c"], n, p=[0.5, 0.3, 0.2])
    proxy = np.where(rng.random(n) < 0.8, race, rng.choice(["a", "b", "c"], n))
    return pd.DataFrame(
        {
            "race": race,
            "zip": proxy,
            "noise1": rng.normal(size=n),
            "noise2": rng.normal(size=n),
        }
    )


def test_leakage_reports_a_permutation_p_an_interval_and_the_fold_spread():
    """Before: the AUC was compared with a constant 0.5 and carried no p-value,
    interval or fold AUCs."""
    (res,) = _quiet(P.multivariate_proxy_leakage, _leak_frame(), ["race"], cv=3)
    assert res.auc is not None and res.auc > 0.75
    assert res.auc_pvalue == pytest.approx(1 / 1000)
    assert res.n_permutations == 999
    lo, hi = res.auc_ci
    assert lo <= res.auc <= hi
    assert len(res.fold_aucs) == 3
    assert res.systemic_leakage is True
    assert "convention" in res.severity_basis


def test_leakage_on_noise_is_not_systemic():
    rng = np.random.default_rng(10)
    n = 400
    df = pd.DataFrame(
        {
            "race": rng.choice(["a", "b"], n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    (res,) = _quiet(P.multivariate_proxy_leakage, df, ["race"], cv=3)
    assert res.auc_pvalue is not None and res.auc_pvalue > 0.05
    assert res.systemic_leakage is False


def test_the_per_class_auc_is_named_for_what_it_is():
    """``worst_group_auc`` held the HIGHEST per-class AUC. The honest name is
    ``max_class_auc``; the old key stays for one release with the same value."""
    (res,) = _quiet(P.multivariate_proxy_leakage, _leak_frame(n=600), ["race"], cv=3)
    d = res.to_dict()
    assert d["max_class_auc"] is not None
    assert d["worst_group_auc"] == d["max_class_auc"]
    assert d["max_class_auc"] >= d["macro_auc"] - 1e-12


def test_rare_classes_are_recorded_not_dropped_in_silence():
    """Before: classes below the per-class floor were filtered out of the test
    and nothing on the result said so (G-55)."""
    df = _leak_frame()
    df.loc[df.index[:4], "race"] = "rare"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        (res,) = P.multivariate_proxy_leakage(df, ["race"], cv=3)
    assert [c["class"] for c in res.classes_not_assessed] == ["rare"]
    assert res.classes_not_assessed[0]["n"] == 4
    assert any("NOT in the leakage test" in str(w.message) for w in caught)


def test_column_roles_exclude_the_target_and_contributors_come_from_the_model():
    """A target column that copies the attribute is excluded by its role, and
    contributors are ranked by the AUC lost when a feature is shuffled."""
    df = _leak_frame()
    df["decision"] = df["race"]
    (res,) = _quiet(
        P.multivariate_proxy_leakage, df, ["race"], cv=3, column_roles={"decision": "target"}
    )
    names = [c["feature"] for c in res.top_contributors]
    assert "decision" not in names
    assert names[0] == "zip"


def test_the_exact_refit_null_runs_on_request():
    (res,) = _quiet(
        P.multivariate_proxy_leakage,
        _leak_frame(n=200),
        ["race"],
        cv=2,
        permutation_null="refit",
        n_permutations=9,
        n_bootstrap=0,
    )
    assert res.n_permutations == 9
    assert res.auc_pvalue == pytest.approx(1 / 10)
    assert "refitted" in res.null_method
    assert res.auc_ci is None


def test_an_unknown_null_is_refused():
    with pytest.raises(ConfigurationError):
        P.multivariate_proxy_leakage(_leak_frame(), ["race"], permutation_null="bootstrap")
