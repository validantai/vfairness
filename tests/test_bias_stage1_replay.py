"""Bias detection stage 1 follow-ups: a replayable audit under a declared plan
(G-56) and the corrections found while building stage 1.

Each test below failed on the code before this change; the name of the item
it pins is in its section heading.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.evaluation.vfairness_metrics import _statistics as ST
from vfairness.preprocessing.bias_detection import proxy as P
from vfairness.preprocessing.bias_detection import statistical as S
from vfairness.preprocessing.bias_detection.detector import BiasDetector


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _selection_frame(seed: int = 3, n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = rng.choice(["a", "b"], n)
    return pd.DataFrame(
        {
            "gender": g,
            "approved": (rng.random(n) < np.where(g == "a", 0.6, 0.4)).astype(int),
            "income": rng.normal(0, 1, n) + (g == "a"),
            "zip": rng.choice(list("xyz"), n),
        }
    )


# ---------------------------------------------------------------------------
# G-56: the audit plan and the run manifest
# ---------------------------------------------------------------------------


def _replay(df: pd.DataFrame, manifest: dict):
    """Rebuild and rerun an audit from nothing but its manifest."""
    from vfairness.preprocessing.bias_detection.audit_plan import AuditPlan

    call = manifest["call"]
    det = BiasDetector(
        df,
        call["protected_attributes"],
        outcome_column=call["outcome_column"],
        feature_columns=call["feature_columns"],
        benchmarks=call["benchmarks"],
        config=AuditPlan.from_dict(manifest["plan"]),
    )
    include = call["include"]
    return _quiet(
        lambda: det.full_audit(
            include_historical=include["historical"],
            include_representation=include["representation"],
            include_disparities=include["disparities"],
            include_proxies=include["proxies"],
            include_intersectional=include["intersectional"],
            custom_patterns=call["custom_patterns"],
        )
    )


def test_an_audit_replayed_from_its_manifest_gives_the_same_digest():
    from vfairness.preprocessing.bias_detection.audit_plan import AuditPlan

    df = _selection_frame()
    plan = AuditPlan(alpha=0.05, min_group_size=25, seed=7, label="credit plan v1")
    first = _quiet(
        lambda: BiasDetector(df, ["gender"], outcome_column="approved", config=plan).full_audit()
    )
    manifest = first.metadata["run_manifest"]
    again = _replay(df.copy(), manifest)
    m2 = again.metadata["run_manifest"]
    assert m2["content_sha256"] == manifest["content_sha256"]
    assert m2["input_sha256"] == manifest["input_sha256"]
    assert m2["plan_fingerprint"] == manifest["plan_fingerprint"] == plan.fingerprint()
    # The clock is on the report and outside the digest; it is UTC.
    assert first.timestamp.endswith("+00:00")
    assert manifest["timestamp_utc"] == first.timestamp
    # One changed value is a different input and a different result.
    changed = df.copy()
    changed.loc[0, "approved"] = 1 - changed.loc[0, "approved"]
    other = _replay(changed, manifest)
    assert other.metadata["run_manifest"]["input_sha256"] != manifest["input_sha256"]
    assert other.metadata["run_manifest"]["content_sha256"] != manifest["content_sha256"]


def test_the_manifest_names_versions_seed_thresholds_and_benchmark_sources():
    from vfairness import __version__
    from vfairness._methodology import DETECTION_METHOD_VERSION, METHODOLOGY_VERSION

    df = _selection_frame()
    rep = _quiet(
        lambda: BiasDetector(
            df,
            ["gender", "zip"],
            outcome_column="approved",
            benchmarks={"gender": {"a": 0.5, "b": 0.5}},
            config={"alpha": 0.01, "min_group_size": 40, "proxy_threshold": 0.4},
        ).full_audit()
    )
    m = rep.metadata["run_manifest"]
    assert m["library_version"] == __version__
    assert m["methodology_version"] == METHODOLOGY_VERSION
    assert m["detection_method_version"] == DETECTION_METHOD_VERSION
    assert m["seed"] == 0 and m["plan_declared"] is False
    assert m["thresholds"]["disparities"]["alpha"] == pytest.approx(0.01)
    assert m["thresholds"]["disparities"]["min_group_size"] == 40
    assert m["thresholds"]["proxies"]["correlation_threshold"] == pytest.approx(0.4)
    assert m["thresholds"]["proxies"]["alpha"] == pytest.approx(0.01)
    assert m["benchmark_sources"] == {"gender": "provided", "zip": "not graded"}
    # An undeclared run still carries the plan its settings amount to.
    assert m["plan"]["alpha"] == pytest.approx(0.01) and m["plan"]["min_group_size"] == 40


def test_every_plan_value_is_forwarded_to_the_modules(monkeypatch):
    from vfairness.preprocessing.bias_detection import detector as D
    from vfairness.preprocessing.bias_detection.audit_plan import AuditPlan

    seen: dict = {}
    real_disp, real_proxy = D.analyze_statistical_disparities, D.identify_proxy_variables

    def spy_disp(*a, **k):
        seen["disparities"] = k
        return real_disp(*a, **k)

    def spy_proxy(*a, **k):
        seen["proxies"] = k
        return real_proxy(*a, **k)

    monkeypatch.setattr(D, "analyze_statistical_disparities", spy_disp)
    monkeypatch.setattr(D, "identify_proxy_variables", spy_proxy)
    plan = AuditPlan(
        alpha=0.02,
        correction="bonferroni",
        min_group_size=35,
        proxy_threshold=0.45,
        include_quality_analysis=False,
        intersections=False,
        seed=11,
        modules=("disparities", "proxies"),
        favourable_values={"approved": 1},
    )
    rep = _quiet(
        lambda: BiasDetector(
            _selection_frame(), ["gender"], outcome_column="approved", config=plan
        ).full_audit()
    )
    d, p = seen["disparities"], seen["proxies"]
    assert d["significance_level"] == pytest.approx(0.02)
    assert d["min_group_size"] == 35
    assert d["correction_method"] == "bonferroni"
    assert d["include_quality_analysis"] is False
    assert d["include_intersectional"] is False
    assert d["random_state"] == 11
    assert d["favourable_values"] == {"approved": 1}
    assert p["significance_level"] == pytest.approx(0.02)
    assert p["correction"] == "bonferroni"
    assert p["correlation_threshold"] == pytest.approx(0.45)
    assert p["random_state"] == 11
    assert rep.modules_run == ["disparities", "proxies"]


def test_a_plan_refuses_a_run_over_other_attributes_or_a_second_declaration():
    from vfairness.exceptions import ConfigurationError
    from vfairness.preprocessing.bias_detection.audit_plan import AuditPlan

    df = _selection_frame()
    with pytest.raises(ConfigurationError, match="must cover what was planned"):
        BiasDetector(df, ["zip"], config=AuditPlan(protected_attributes=("gender",)))
    with pytest.raises(ConfigurationError, match="declare it in one place"):
        BiasDetector(
            df,
            ["gender"],
            config=AuditPlan(favourable_values={"approved": 1}),
            favourable_values={"approved": 0},
        )
    with pytest.raises(ConfigurationError, match="unknown key"):
        AuditPlan.from_dict({"alpha": 0.05, "not_a_choice": 1})
    for bad in ({"alpha": 0.0}, {"min_group_size": 1}, {"modules": ("nope",)}, {"power": 1.0}):
        with pytest.raises(ConfigurationError):
            AuditPlan(**bad)


def test_the_fingerprint_moves_with_every_field_and_round_trips():
    from dataclasses import fields, replace

    from vfairness.preprocessing.bias_detection.audit_plan import AuditPlan

    base = AuditPlan()
    changes = {
        "protected_attributes": ("gender",),
        "modules": ("historical",),
        "intersections": False,
        "include_quality_analysis": False,
        "alpha": 0.01,
        "correction": "bonferroni",
        "correction_scope": "audit",
        "min_group_size": 31,
        "proxy_threshold": 0.31,
        "minimum_detectable_effect": 0.05,
        "power": 0.9,
        "reference_groups": {"gender": "a"},
        "favourable_values": {"y": 1},
        "higher_is_favourable": {"score": True},
        "use_default_benchmarks": True,
        "min_benchmark_coverage": 0.5,
        "seed": 1,
        "label": "v2",
    }
    assert set(changes) == {f.name for f in fields(AuditPlan)}, "a field is not varied"
    prints = {base.fingerprint()}
    for name, value in changes.items():
        moved = replace(base, **{name: value})
        prints.add(moved.fingerprint())
        assert AuditPlan.from_dict(moved.to_dict()) == moved
    assert len(prints) == len(changes) + 1


def test_plan_modules_match_the_detector_modules():
    from vfairness.preprocessing.bias_detection.audit_plan import PLAN_MODULES
    from vfairness.preprocessing.bias_detection.detector import AUDIT_MODULES

    assert PLAN_MODULES == AUDIT_MODULES


def test_each_binary_comparison_reports_its_minimum_detectable_effect():
    from vfairness.preprocessing.bias_detection.audit_plan import AuditPlan

    df = _selection_frame()
    for planned, expect_meets in ((0.2, True), (0.05, False)):
        rep = _quiet(
            lambda planned=planned: BiasDetector(
                df,
                ["gender"],
                outcome_column="approved",
                config=AuditPlan(alpha=0.05, power=0.8, minimum_detectable_effect=planned),
            ).full_audit()
        )
        row = next(
            r for r in rep.test_ledger if r["kind"] == "outcome" and r["outcome"] == "approved"
        )
        n1, n2 = sorted(int((df["gender"] == g).sum()) for g in ("a", "b"))
        p = float(df["approved"].mean())
        z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
        expected = z * math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
        assert row["minimum_detectable_effect"] == pytest.approx(expected, rel=1e-6)
        assert row["meets_planned_mde"] is expect_meets
        cont = next(r for r in rep.test_ledger if r["outcome"] == "income")
        assert cont["minimum_detectable_effect"] is None
        assert "not binary" in cont["minimum_detectable_effect_basis"]


# ---------------------------------------------------------------------------
# (a) proportion_z_test: an exact tail, and the detector uses it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", [1e-2, 1e-5, 1e-9, 1e-20, 1e-60, 1e-150, 1e-250])
def test_proportion_z_test_matches_scipy_far_into_the_tail(target):
    n = 4000
    p_pool = 0.4
    z = stats.norm.isf(target / 2)
    diff = z * math.sqrt(p_pool * (1 - p_pool) * (2 / n))
    p1, p2 = p_pool + diff / 2, p_pool - diff / 2
    assert 0 < p2 < p1 < 1
    got = ST.proportion_z_test(p1, n, p2, n)
    expected = 2 * stats.norm.sf(z)
    # abs=0: pytest's default absolute tolerance of 1e-12 would accept any
    # p-value below it, which is the very range being checked.
    assert got == pytest.approx(expected, rel=1e-9, abs=0)


def test_the_disparity_test_reads_its_p_value_from_the_shared_helper(monkeypatch):
    calls = []
    real = S._proportion_z_test

    def spy(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(S, "_proportion_z_test", spy)
    rng = np.random.default_rng(4)
    df = pd.DataFrame(
        {
            "g": ["a"] * 300 + ["b"] * 300,
            "y": np.r_[rng.binomial(1, 0.6, 300), rng.binomial(1, 0.3, 300)],
        }
    )
    out = S.run_disparity_tests(df, "y", "g")
    assert out["test_name"] == "Two-proportion z-test"
    assert len(calls) == 1
    pa, pb = df.loc[df.g == "a", "y"].mean(), df.loc[df.g == "b", "y"].mean()
    pooled = df["y"].mean()
    z = abs(pa - pb) / math.sqrt(pooled * (1 - pooled) * (2 / 300))
    assert out["pvalue"] == pytest.approx(2 * stats.norm.sf(z), rel=1e-9, abs=0)


# ---------------------------------------------------------------------------
# (b) an interval for the composition PSI
# ---------------------------------------------------------------------------


def _drift_frame(n: int, late_share: float, seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    half = n // 2
    early = rng.choice(["m", "f"], half, p=[0.5, 0.5])
    late = rng.choice(["m", "f"], n - half, p=[1 - late_share, late_share])
    return pd.DataFrame(
        {
            "application_date": pd.date_range("2024-01-01", periods=n, freq="h"),
            "gender": np.r_[early, late],
        }
    )


def test_the_composition_psi_carries_a_stratified_bootstrap_interval():
    small = _quiet(lambda: S.detect_temporal_drift(_drift_frame(400, 0.75), ["gender"]))
    large = _quiet(lambda: S.detect_temporal_drift(_drift_frame(4000, 0.75), ["gender"]))
    widths = []
    for out in (small, large):
        entry = out["drift"][0]
        lo, hi = entry["compositionPSIInterval"]
        assert 0.0 <= lo <= entry["compositionPSI"] <= hi
        assert "stratified bootstrap" in entry["compositionPSIIntervalMethod"]
        widths.append(hi - lo)
    assert widths[1] < widths[0], "ten times the rows must narrow the interval"
    # With no drift the basic interval reaches 0, where the truth is.
    stable = _quiet(lambda: S.detect_temporal_drift(_drift_frame(2000, 0.5), ["gender"]))
    assert stable["drift"][0]["compositionPSIInterval"][0] == pytest.approx(0.0, abs=1e-4)


# ---------------------------------------------------------------------------
# (c) Pulse counts unknown rows with the library's rule, and LL144 is bounded
# ---------------------------------------------------------------------------


def _ll144_frame() -> tuple:
    rng = np.random.default_rng(9)
    gender = np.array(["m"] * 120 + ["f"] * 120 + ["None"] * 15 + [None] * 15, dtype=object)
    y = np.r_[rng.binomial(1, 0.6, 120), rng.binomial(1, 0.45, 120), rng.binomial(1, 0.5, 30)]
    df = pd.DataFrame({"gender": gender, "y": y})
    return df, y.astype(float)


def test_ll144_counts_unknown_rows_by_the_detector_rule_and_bounds_the_ratios():
    from vfairness.operations.pulse.regulatory import build_ll144

    df, y_pred = _ll144_frame()
    out = _quiet(
        lambda: build_ll144(df, ["gender"], y_pred, df, ["gender"], "hiring", "New York City")
    )
    lib = _quiet(
        lambda: S.missing_demographic_bounds(
            df.assign(decision=y_pred), "decision", "gender", favourable=1
        )
    )
    assert out["unknownDemographics"] == lib["n_unknown"] == 30
    groups = {r["group"]: r for r in out["impactRatios"]}
    assert set(groups) == {"m", "f"}, "an absence spelling must not be a group"
    focal = lib["groups"]["f"]
    assert groups["f"]["impactRatioBounds"] == pytest.approx(list(focal["impact_ratio_bounds"]))
    assert groups["f"]["selectionRateBounds"] == pytest.approx(list(focal["selection_rate_bounds"]))
    lo, hi = groups["f"]["impactRatioBounds"]
    assert lo <= groups["f"]["impactRatio"] <= hi
    summary = out["unknownDemographicsBounds"]["gender"]
    assert summary["available"] is True and summary["nUnknown"] == 30
    assert summary["fourFifthsReadingChanges"] == lib["four_fifths_reading_changes"]


def test_pulse_excludes_and_counts_an_absence_spelling_as_the_detector_does():
    from vfairness.operations.pulse.orchestrator import run_pulse

    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {
            "group": np.array(
                ["A"] * 300 + ["B"] * 300 + ["None"] * 40 + ["null"] * 20, dtype=object
            ),
            "prediction": np.r_[
                rng.binomial(1, 0.6, 300), rng.binomial(1, 0.3, 300), rng.binomial(1, 0.5, 60)
            ],
            "feature": rng.normal(size=660),
        }
    )
    data = _quiet(lambda: run_pulse(df, {"protected_attributes": ["group"]}).get("data") or {})
    prep = data.get("dataPreparation") or {}
    expected = int(S._unknown_group_mask(df["group"]).sum())
    assert expected == 60
    assert prep["rowsExcludedNoProtectedValueByAttribute"] == {"group": expected}
    labels = sorted(g["label"] for g in (data.get("perVariable") or [{}])[0].get("groups", []))
    assert labels == ["A", "B"]


# ---------------------------------------------------------------------------
# (d) the CI/CD validator tests missingness with the detector's screen
# ---------------------------------------------------------------------------


def _missingness_frame() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 90
    group = np.array(["a"] * 30 + ["b"] * 30 + ["c"] * 30)
    # real: missing for 15 of a, 2 of b, 1 of c (tested over all groups).
    real = rng.normal(size=n)
    real[np.r_[0:15, 30:32, 60:61]] = np.nan
    # noise: 5, 3, 1 missing, a 0.13 range with an all-groups p of about 0.23.
    noise = rng.normal(size=n)
    noise[np.r_[0:5, 30:33, 60:61]] = np.nan
    return pd.DataFrame({"group": group, "real": real, "noise": noise, "y": rng.integers(0, 2, n)})


def test_the_validator_flags_what_the_detector_finds_and_not_an_untested_range():
    from vfairness.operations.cicd.validator import DataBiasValidator, DataValidationConfig

    df = _missingness_frame()
    table = np.array([[5, 25], [3, 27], [1, 29]])
    assert stats.chi2_contingency(table, correction=False)[1] > 0.2, "fixture changed"
    validator = DataBiasValidator(
        protected_attributes=["group"],
        config=DataValidationConfig(
            check_representation=False,
            check_outcome_disparity=False,
            check_label_quality=False,
            check_data_hygiene=False,
        ),
    )
    res = _quiet(lambda: validator.validate(df))
    flagged = {i.details["column"] for i in res.issues if i.issue_type == "biased_missing_pattern"}
    detector = _quiet(
        lambda: S.analyze_statistical_disparities(
            df, ["group"], [], [], include_intersectional=False
        )
    )
    found = {
        r.feature[: -len("_missing_rate")] for r in detector if r.feature.endswith("_missing_rate")
    }
    assert flagged == found == {"real"}
    tests = res.metrics["missing_patterns"]["group_missing_rate_tests"]
    assert tests["noise"]["adjusted_pvalue"] > 0.05
    assert tests["noise"]["range"] > 0.1, "the old rule flagged this on the range alone"
    assert set(tests["real"]["missing_rate_ci"]) == {"a", "b", "c"}


# ---------------------------------------------------------------------------
# (e) find_proxy_chains tests each link and counts every chain
# ---------------------------------------------------------------------------


def _chain_frame(n_noise: int = 30, n: int = 40, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    race = rng.choice(["W", "B", "A"], n)
    latent = rng.normal(0, 1, n)
    income = 1.2 * np.where(race == "W", 1.0, np.where(race == "B", -1.0, 0.0)) + latent
    data = {"race": race, "income": income, "credit": latent + rng.normal(0, 0.2, n)}
    for i in range(n_noise):
        data[f"noise{i}"] = rng.normal(0, 1, n)
    return pd.DataFrame(data)


def test_a_chain_link_must_pass_its_permutation_test_not_only_the_threshold():
    df = _chain_frame()
    untested = _quiet(lambda: P.find_proxy_chains(df, "race", n_permutations=0))
    assert any(c["chain"][0].startswith("noise") for c in untested), (
        "the fixture must hold noise links above the threshold"
    )
    result = _quiet(lambda: P.find_proxy_chains(df, "race"))
    assert [c["chain"] for c in result] == [["credit", "income", "race"]]
    chain = result[0]
    assert all(p is not None and p < 0.05 for p in chain["link_adjusted_pvalues"])
    assert result.link_family_sizes["direct"] == 32


def test_the_chain_scan_counts_every_chain_beside_the_top_twenty():
    rng = np.random.default_rng(8)
    n = 300
    race = rng.choice(["W", "B"], n)
    income = 2.0 * (race == "W") + rng.normal(0, 1, n)
    data = {"race": race, "income": income}
    for i in range(25):
        # Each copy tracks income, not race beyond it, so each is a chain link.
        data[f"copy{i}"] = income + rng.normal(0, 0.3, n) - 2.0 * (race == "W")
    df = pd.DataFrame(data)
    result = _quiet(lambda: P.find_proxy_chains(df, "race"))
    assert len(result) == P.MAX_CHAINS_RETURNED == 20
    assert result.n_chains_found == 25
    assert result.truncated is True


def test_the_proxy_screen_can_reach_its_gate_in_a_wide_family():
    """199 draws give p >= 1/200; over 31 pairs the adjusted p of a single real
    proxy could not fall below 0.155, so an eta of 0.78 was reported clean."""
    rng = np.random.default_rng(5)
    n = 500
    race = rng.choice(["W", "B", "A"], n)
    data = {
        "race": race,
        "income": 1.5 * np.where(race == "W", 1.0, np.where(race == "B", -1.0, 0.0))
        + rng.normal(0, 1, n),
    }
    for i in range(30):
        data[f"noise{i}"] = rng.normal(0, 1, n)
    found = _quiet(lambda: P.identify_proxy_variables(pd.DataFrame(data), ["race"]))
    assert [f.feature for f in found] == ["income"]
    assert found[0].adjusted_pvalue < 0.05
    assert found[0].evidence["n_permutations"] >= math.ceil(2 * 31 / 0.05)


# ---------------------------------------------------------------------------
# (f) audit-wide correction counts every proxy pair the screen examined
# ---------------------------------------------------------------------------


def test_audit_wide_correction_counts_every_examined_proxy_pair():
    df = _selection_frame()
    det = BiasDetector(df, ["gender"], outcome_column="approved")
    module = _quiet(lambda: det.full_audit())
    proxy_rows = [r for r in module.test_ledger if r["kind"] == "proxy"]
    clean = [r for r in proxy_rows if r["status"] == "clean" and r["pvalue"] is not None]
    assert clean, "a clean, tested proxy pair must be in the ledger"
    audit = _quiet(lambda: det.full_audit(correction_scope="audit"))
    tested = [r for r in audit.test_ledger if r["pvalue"] is not None]
    proxies_tested = [r for r in tested if r["kind"] == "proxy"]
    assert len(proxies_tested) == len([r for r in proxy_rows if r["pvalue"] is not None]), (
        "every examined proxy pair enters the family, not only the findings"
    )
    assert all(r["family"] == "audit" and r["family_size"] == len(tested) for r in tested)
    for pr in audit.proxy_findings:
        row = next(
            r
            for r in proxies_tested
            if (r["subject"], r["outcome"])
            == (
                pr.protected_attribute,
                pr.feature,
            )
        )
        assert pr.adjusted_pvalue == pytest.approx(row["adjusted_pvalue"])
        assert pr.family_size == len(tested)


def test_a_name_prior_is_not_a_finding_in_the_test_ledger():
    """Decoy columns named like proxies, with no association: the screen
    returns them as name priors for review, and the ledger used to count each
    as a finding (with adjusted p and family None) while the finding list held
    no measured finding at all."""
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame(
        {
            "race": rng.choice(["W", "B", "A"], n),
            "approved": rng.integers(0, 2, n),
            "zip_code": rng.choice([f"Z{i}" for i in range(8)], n),
            "surname": rng.choice([f"S{i}" for i in range(9)], n),
            "neighborhood": rng.choice([f"N{i}" for i in range(6)], n),
        }
    )
    rep = _quiet(lambda: BiasDetector(df, ["race"], outcome_column="approved").full_audit())
    assert rep.proxy_findings, "the fixture must produce name priors"
    assert all(p.evidence_kind == P.NAME_PRIOR for p in rep.proxy_findings)
    rows = {r["outcome"]: r for r in rep.test_ledger if r["kind"] == "proxy"}
    assert [r for r in rows.values() if r["status"] == "finding"] == []
    assert rep.to_dict()["test_ledger_counts"]["finding"] == 0
    for pr in rep.proxy_findings:
        row = rows[pr.feature]
        assert row["adjusted_pvalue"] == pytest.approx(pr.adjusted_pvalue)
        assert row["family_size"] == pr.family_size
