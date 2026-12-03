"""Planted-bias smoke subset (G-54): runs in every suite, in a few seconds.

Each test plants one bias of known type, size and location and checks the
detector's answer against it. Where a detector gets the planted answer wrong
today the test is a STRICT xfail naming the gap that owns the fix: the change
that fixes the detector turns it into an unexpected pass, which fails the run
until the marker is removed. The full grid, with rates and Monte Carlo
intervals, is ``test_planted_grid.py`` (``pytest -m planted``) and its published
result is ``docs/detector-validation.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from vfairness.preprocessing.bias_detection import (
    BiasDetector,
    detect_historical_patterns,
    detect_specification_bias,
    detect_temporal_drift,
    multivariate_proxy_leakage,
)

from . import generators as G
from . import runner as R

ROOT = Path(__file__).resolve().parents[2]


def _rng(name: str, rep: int = 0) -> np.random.Generator:
    return G.rng_for("smoke", name, rep)


def _disparities(df, attrs, outcome, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = BiasDetector(
            df, attrs, outcome_column=outcome, feature_columns=[], **kw
        ).analyze_disparities()
    return res, [str(w.message) for w in caught]


def _outcome(res, attr, outcome):
    return R._outcome_finding(res, attr, outcome)


# ----------------------------------------------------------------- the generators


def test_generators_are_deterministic_per_key():
    a = G.marginal_gap(500, 0.2, 0.1, G.rng_for("x", "y", 3)).df
    b = G.marginal_gap(500, 0.2, 0.1, G.rng_for("x", "y", 3)).df
    c = G.marginal_gap(500, 0.2, 0.1, G.rng_for("x", "y", 4)).df
    assert a.equals(b)
    assert not a.equals(c)


@pytest.mark.parametrize("gap", [0.0, 0.1, 0.2])
@pytest.mark.parametrize("share", [0.5, 0.2])
def test_marginal_generator_plants_the_stated_gap(gap, share):
    p = G.marginal_gap(40000, share, gap, _rng(f"gen-{gap}-{share}"))
    rates = p.df.groupby("group")["approved"].mean()
    assert abs((rates["A"] - rates["B"]) - gap) < 0.025
    assert p.truth["n_focal"] == round(40000 * share)


def test_intersection_generator_keeps_the_margins_fair():
    p = G.intersection_only(40000, 0.2, _rng("gen-inter"))
    df = p.df
    for attr in ("sex", "ethnicity"):
        r = df.groupby(attr)["approved"].mean()
        assert abs(r.max() - r.min()) < 0.025
    cells = df.groupby(["sex", "ethnicity"])["approved"].mean()
    assert abs(cells[("F", "X")] - cells[("F", "Y")] - 0.2) < 0.03


@pytest.mark.parametrize("strength", [0.0, 0.4, 0.8])
def test_proxy_generator_plants_the_stated_correlation(strength):
    p = G.proxy(20000, strength, _rng(f"gen-proxy-{strength}"))
    ind = (p.df["group"] == "B").astype(float)
    r = float(np.corrcoef(ind, p.df["v_num"])[0, 1])
    assert abs(r - strength) < 0.03
    assert p.df["v_code"].nunique() > 1000


@pytest.mark.generated_file
def test_spec_hash_and_published_results_belong_together():
    path = ROOT / "docs" / "detector-validation.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["generator_spec_hash"] == G.spec_hash(), (
        "the generators changed since docs/detector-validation.json was written: bump "
        "GENERATOR_VERSION if behaviour changed and re-run `python -m tests.planted_bias.runner --write`"
    )
    for key in (
        "library_version",
        "methodology_version",
        "base_seed",
        "seeds",
        "alpha",
        "detectors",
    ):
        assert data.get(key) not in (None, "", {}), key
    assert data["seed_scale"] == 1.0
    assert set(data["cases"]) == set(R.CASES)
    for cid, case in data["cases"].items():
        for ch in case["checks"]:
            assert ch["passed"] in (True, False, None), (cid, ch["id"])
            if ch["passed"] is False:
                assert ch["gap_ids"], f"{cid}.{ch['id']} fails without naming the gap that owns it"


def test_capability_status_rows_match_the_published_results():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "capability_status.py"), "--validation", "--check"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_runner_scores_a_case_end_to_end():
    res = R.run(["label_flips"], scale=0.03, log=False)
    case = res["cases"]["label_flips"]
    assert {c["id"] for c in case["checks"]} >= {"fpr_per_test", "power", "direction"}
    top = next(s for s in case["settings"] if s["flip"] == 0.4 and s["n"] == 5000)
    assert top["detection"]["rate"] == pytest.approx(1.0)
    assert res["detectors"]["BiasDetector.analyze_disparities"]["cases"] == ["label_flips"]


def test_wilson_interval_brackets_the_rate():
    lo, hi = R.wilson(5, 100)
    assert lo < 0.05 < hi
    assert R.wilson(0, 0) is None
    assert R.wilson(0, 50)[0] == pytest.approx(0.0)


# ---------------------------------------------------- what the detectors get right


def test_marginal_gap_is_found_and_names_the_harmed_group():
    p = G.marginal_gap(5000, 0.5, 0.10, _rng("marginal"))
    res, _ = _disparities(p.df, ["group"], "approved")
    f = _outcome(res, "group", "approved")
    assert f is not None
    assert f.disadvantaged_group == "B"
    assert f.privileged_group == "A"


def test_no_planted_gap_stays_within_alpha_over_seeds():
    flagged = 0
    for rep in range(40):
        p = G.marginal_gap(1000, 0.5, 0.0, _rng("null-marginal", rep))
        res, _ = _disparities(p.df, ["group"], "approved")
        flagged += int(_outcome(res, "group", "approved") is not None)
    # Expected 2 of 40 at alpha 0.05; 7 or more has probability about 0.014.
    assert flagged <= 6


def test_below_minimum_group_is_refused_not_cleared():
    p = G.marginal_gap(200, 0.05, 0.20, _rng("refusal"))
    assert p.truth["n_focal"] == 10
    res, warns = _disparities(p.df, ["group"], "approved")
    assert _outcome(res, "group", "approved") is None
    assert any("NOT TESTED" in w for w in warns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = BiasDetector(p.df, ["group"], outcome_column="approved").full_audit()
    assert report.attribute_assessed["group"] is False


def test_intersection_only_gap_is_found_at_the_intersection_only():
    p = G.intersection_only(5000, 0.20, _rng("intersection"))
    res, _ = _disparities(p.df, ["sex", "ethnicity"], "approved")
    inter = [r for r in res if R._val(r.disparity_type) == "intersectional"]
    assert inter, "an intersection-only gap of 0.20 at n=5000 was not found"
    assert G.harmed_cell(inter[0].disadvantaged_group, p.truth["harmed_cells"])
    assert not [r for r in res if R._val(r.disparity_type) == "outcome"]


def test_under_representation_against_a_declared_share():
    p = G.under_representation(5000, 0.3, _rng("underrep"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = BiasDetector(p.df, ["group"], **p.detector_kwargs).detect_representation_bias()
    r = next(x for x in res if x.attribute == "group")
    assert R._val(r.severity) == "critical"
    assert [str(u["group"]).lower() for u in r.underrepresented_groups] == ["b"]


def test_composition_drift_is_found_on_an_unnamed_time_column():
    p = G.drift(2000, 0.3, _rng("drift"), kind="composition")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = detect_temporal_drift(p.df, ["group"], prediction="approved")
    assert out["timeColumn"] == "decision_date"
    assert out["available"] is True
    assert out["severity"] != "pass"


def test_a_selection_drift_in_one_group_is_placed_in_that_group():
    """G-32: the screen compared the OVERALL rate, so B's 0.20 fall was caught
    in about half of the runs and never attributed to B."""
    p = G.drift(2000, 0.2, _rng("drift-group"), kind="selection")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = detect_temporal_drift(p.df, ["group"], prediction="approved")
    e = next(d for d in out["drift"] if d["attribute"] == "group")
    assert out["severity"] != "pass"
    assert e["driftedGroups"] == ["B"]


def test_feedback_inputs_from_a_log_cover_the_planted_rates():
    from vfairness.operations.feedback_loop import feedback_loop_from_log

    p = G.feedback_log(4000, (0.4, 0.2), 0.7, _rng("feedback"))
    out = feedback_loop_from_log(p.df, "group", "attended", "event", n_simulations=50)
    for grp, want in p.truth["true_rates"].items():
        lo, hi = out["groups"][grp]["event_rate_interval"]
        assert lo <= want <= hi


def test_a_run_with_no_jurisdiction_is_not_read_as_us_employment():
    """G-46: Pulse read an empty jurisdiction as the United States."""
    from vfairness.preprocessing.bias_detection import adverse_impact_screen

    p = G.marginal_gap(1000, 0.5, 0.20, _rng("adverse-impact"))
    out = adverse_impact_screen(p.df, ["group"], "approved", domain="hiring")
    assert out["pack"]["name"] == "unspecified"
    us = adverse_impact_screen(p.df, ["group"], "approved", domain="hiring", jurisdiction="US")
    assert us["pack"]["name"] == "us_employment"
    assert us["per_attribute"][0]["status"] == "fail"


def test_a_gap_explained_by_a_declared_legitimate_factor_is_read_as_such():
    """G-19: the marginal 0.16 gap is fully explained by 'qualification'; the
    detector had no way to say so."""
    p = G.legit_factor(5000, _rng("legit-factor"))
    res, _ = _disparities(p.df, ["group"], "approved", legitimate_factors=["qualification"])
    f = _outcome(res, "group", "approved")
    assert f is not None
    (c,) = f.conditional_readings
    assert c["status"] == "not_shown_beyond_factor"


def test_a_chain_through_an_unordered_link_is_found_by_the_top_level_search():
    """F12: vfairness.find_proxy_chains measured Pearson r on category codes."""
    import vfairness

    p = G.proxy_chain(3000, 0.72, _rng("proxy-chain"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = vfairness.find_proxy_chains(p.df, "race")
    assert p.truth["chain"] in [list(c["chain"]) for c in res]


def test_exact_leak_and_exact_circular_evaluation_are_found():
    leak = G.spec_leak(1000, 0.0, _rng("leak")).df
    out = detect_specification_bias(leak, outcome="approved")
    kinds = [(f["kind"], "'leak'" in f["plain"]) for f in out["findings"]]
    assert ("target_leakage", True) in kinds
    assert not any("'n1'" in f["plain"] or "'n2'" in f["plain"] for f in out["findings"])
    circ = G.circular(1000, 1.0, _rng("circular")).df
    out = detect_specification_bias(circ, outcome="approved", prediction="prediction")
    assert any(f["kind"] == "circular_evaluation" for f in out["findings"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nothing = detect_specification_bias(leak)
    assert nothing["available"] is False


def test_leakage_model_separates_nothing_from_a_strong_proxy():
    # One thread: the cross-validated model otherwise contends for every core,
    # which on a busy runner costs tens of seconds for two small fits. The model's
    # OpenMP runtime must be loaded BEFORE the limit is set, or the limit misses it.
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401

    with warnings.catch_warnings(), threadpool_limits(1):
        warnings.simplefilter("ignore")
        null = multivariate_proxy_leakage(G.proxy(500, 0.0, _rng("mpl0")).df, ["group"])[0]
        strong = multivariate_proxy_leakage(G.proxy(500, 0.8, _rng("mpl8")).df, ["group"])[0]
    assert null.systemic_leakage is False
    assert strong.systemic_leakage is True
    assert strong.auc > null.auc


def test_model_errors_are_placed_in_the_model_not_the_labels():
    """G-27: labels fair, B's qualified rows lose a favourable decision with
    probability 0.3. The gap is in the model decisions and the error rates,
    and nothing is reported in the recorded labels."""
    from vfairness.preprocessing.bias_detection import model_error_by_group

    p = G.label_vs_decision(5000, 0.3, _rng("label-vs-decision"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = BiasDetector(
            p.df, ["group"], label_column="label", prediction_column="decision", feature_columns=[]
        ).analyze_disparities()
        me = model_error_by_group(p.df, ["group"], "label", "decision", n_bootstrap=199)
    dec = _outcome(res, "group", "decision")
    assert dec is not None and dec.measured_in == "model decisions"
    assert dec.disadvantaged_group == "B"
    assert _outcome(res, "group", "label") is None
    eod = me["attributes"]["group"]["equalized_odds_difference"]
    assert eod["excludes_parity"] is True
    assert eod["ci"][0] <= p.truth["equalized_odds_difference"] <= eod["ci"][1] + 0.02


# ------------------------------------------- what they get wrong today (strict xfail)


def test_declared_adverse_outcome_names_the_harmed_group():
    p = G.adverse_outcome(5000, 0.5, 0.20, _rng("adverse"))
    res, _ = _disparities(p.df, ["group"], "defaulted", favourable_values={"defaulted": 0})
    f = _outcome(res, "group", "defaulted")
    assert f is not None
    assert f.disadvantaged_group == "B"


def test_undeclared_adverse_outcome_says_the_direction_is_assumed():
    p = G.adverse_outcome(5000, 0.5, 0.20, _rng("adverse"))
    res, _ = _disparities(p.df, ["group"], "defaulted")
    f = _outcome(res, "group", "defaulted")
    assert f is not None
    assert getattr(f, "direction_basis", None) == "assumed: 1 is favourable"


def test_decoy_column_names_are_not_graded_high():
    """G-12 (fixed): a name alone is a LOW name prior; only a measured
    association with a declared attribute keeps the catalogue level."""
    p = G.decoys(1000, _rng("decoys"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = detect_historical_patterns(p.df, protected_attributes=["group"])
    graded = {r.feature: R._val(r.risk_level) for r in res if r.feature in G.DECOY_COLUMNS}
    assert not {c: lv for c, lv in graded.items() if lv in ("high", "critical")}


def test_decoy_only_audit_scores_low():
    """G-12 (fixed): name priors never set the CRITICAL floor."""
    p = G.decoys(1000, _rng("decoys"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = BiasDetector(p.df, ["group"], outcome_column="approved").full_audit()
    assert report.overall_risk_score < 0.25
    assert report.critical_issues == []


def test_proxy_name_does_not_raise_the_grade():
    """G-24 (fixed): a name only marks a pair for review, so the column named
    like a known proxy is graded no higher than the neutral one."""
    p = G.proxy_name_pair(5000, 0.4, _rng("proxy-name"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = BiasDetector(p.df, ["gender"]).identify_proxies()
    by = {r.feature: R._val(r.risk_level) for r in res}
    assert "v_num" in by, "the neutral column at r=0.4 was not reported at all"
    assert R.PROXY_ORD[by.get(G.PROXY_NAME_DECOY, "negligible")] <= R.PROXY_ORD[by["v_num"]]


def test_high_cardinality_postcode_proxy_is_screened():
    # G-10: the 4-digit code above max_cardinality is rolled up by prefix
    # instead of skipped (it was a strict xfail until then).
    p = G.proxy(2000, 0.8, _rng("proxy-hc"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = BiasDetector(p.df, ["group"]).identify_proxies()
    assert "v_code" in {r.feature for r in res}


@pytest.mark.parametrize("scheme", ["ch", "de", "uk"])
def test_postcode_generator_is_above_max_cardinality(scheme):
    p = G.postcode_proxy(3000, 0.6, scheme, _rng(f"gen-postcode-{scheme}"))
    assert p.df[p.truth["proxy"]].nunique() > 50
    assert p.df[p.truth["null"]].nunique() > 50


def test_high_card_text_generator_is_above_max_cardinality():
    p = G.high_card_text(3000, 0.8, _rng("gen-hct"))
    for c in ("surname", "customer_id", "ref_number"):
        assert p.df[c].nunique() > 50


def test_no_automatic_benchmark_for_race_labels():
    p = G.us_labels_no_benchmark(1000, _rng("us"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = BiasDetector(p.df, ["race"]).detect_representation_bias(include_intersectional=False)
    r = next(x for x in res if x.attribute == "race")
    assert R._val(r.severity) == "insufficient_data"


def test_findings_are_ranked_by_shortfall():
    p = G.ranking(20000, _rng("ranking"))
    res, _ = _disparities(p.df, ["a1", "a2"], "approved")
    order = [r.protected_attribute for r in res if R._val(r.disparity_type) == "outcome"]
    assert order.index("a2") < order.index("a1")


def test_overall_risk_score_responds_to_a_real_gap():
    p = G.marginal_gap(2000, 0.5, 0.20, _rng("risk"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = BiasDetector(p.df, ["group"], outcome_column="approved").full_audit()
    assert report.disparity_findings
    assert report.overall_risk_score > 0.0


def test_a_large_measured_disparity_never_scores_low_risk():
    """G-50: an 85% against 15% approval gap is a CRITICAL disparity finding,
    and with the outcome kept out of the proxy screen nothing else in the audit
    floors the score: it averaged down to 0.075, the MINIMAL band. A critical
    or high disparity now floors the (deprecated) score at MEDIUM, and the
    priority summary names it as the worst finding."""
    p = G.marginal_gap(2000, 0.5, 0.70, _rng("risk_large"), base=0.85)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Proxies off, so the check does not depend on whether the proxy screen
        # of this version still reads the outcome as a proxy (it does before
        # G-24 passes outcome_column, and its CRITICAL then floored the score).
        report = BiasDetector(p.df, ["group"], outcome_column="approved").full_audit(
            include_proxies=False
        )
    assert any(c["type"] == "Statistical Disparity" for c in report.critical_issues)
    assert report.overall_risk_score >= 0.5
    worst = report.priority_summary()["worst_finding"]
    assert worst["feature"] == "approved" and worst["disadvantaged_group"] == "B"


def test_documented_low_representation_band_is_reachable():
    p = G.under_representation(20000, 0.85, _rng("low-band"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = BiasDetector(p.df, ["group"], **p.detector_kwargs).detect_representation_bias(
            include_intersectional=False
        )
    r = next(x for x in res if x.attribute == "group")
    assert R._val(r.severity) == "low"


def test_arbitrary_decisions_in_one_group_read_below_the_consistency_floor():
    """G-30: the neighbour consistency, now a library function, sees similar
    people in one group treated arbitrarily and names that group."""
    from vfairness.evaluation.vfairness_metrics.individual import knn_consistency

    clean = G.individual_consistency(1000, 0.0, _rng("individual", 0))
    noisy = G.individual_consistency(1000, 0.6, _rng("individual", 1))
    a = knn_consistency(clean.df, clean.df["decision"], ["group"], exclude=["decision"])
    b = knn_consistency(noisy.df, noisy.df["decision"], ["group"], exclude=["decision"])
    assert a["consistency"] >= 0.80 > b["consistency"]
    assert b["per_group"]["group"]["B"] < b["per_group"]["group"]["A"]


def test_proxy_use_separates_a_used_proxy_from_an_ignored_one():
    """G-25: the same associated proxy, used by one model and ignored by another."""
    from vfairness.preprocessing.bias_detection import assess_proxy_use

    for weight, want in ((1.0, "used_by_model"), (0.0, "not_used")):
        p = G.proxy_use(1000, weight, _rng("proxy_use", int(weight)))
        kw = p.detector_kwargs
        res = assess_proxy_use(
            p.df, "race", {"zip_score": None}, kw["predict_fn"], kw["model_features"]
        )
        assert res["features"][0]["state"] == want


def test_label_choice_finds_a_planted_gap_and_not_a_score_gap():
    """G-13: groups that differ in score but share one relation of the second
    measure to it are quiet; a measure worse for B at equal score is found."""
    from vfairness.preprocessing.bias_detection.label_choice import label_choice_test

    def run(df):
        return label_choice_test(
            df,
            score="score",
            protected_attribute="group",
            construct_measure="conditions",
            higher_is_worse=True,
            reference_group="A",
            label="cost",
            n_bootstrap=99,
        )["comparisons"][0]

    quiet_ = run(G.label_choice(20000, "continuous", 0.0, _rng("label_choice", 0)).df)
    found = run(G.label_choice(5000, "continuous", 0.25, _rng("label_choice", 1)).df)
    assert quiet_["state"] == "no_gap_shown"
    assert found["state"] == "gap_shown" and found["worse_off"] == "B"


def test_outcome_test_guard_holds_where_the_naive_test_is_wrong():
    """G-23: same bar, different risk distributions: the naive comparison shows a
    gap, the guard names no bar; a higher bar for B is named."""
    from vfairness.evaluation.vfairness_metrics.outcome_test import outcome_test

    def run(scenario, rep):
        df = G.outcome_bar(10000, scenario, _rng("outcome_bar", rep)).df
        return outcome_test(
            df["decision"], df["success"], df["group"], score=df["score"], reference="A"
        )["comparisons"][0]

    trap = run("infra_marginal", 0)
    assert trap["naive"]["state"] == "gap_shown"
    assert trap["bar"]["higher_bar_group"] is None
    assert run("different_bar", 1)["bar"]["higher_bar_group"] == "B"


def test_differential_prediction_finds_a_raised_intercept_and_not_a_score_gap():
    """G-18: a score gap with one shared line is not differential prediction; a
    raised intercept for B is, and B is named under-predicted."""
    from vfairness.evaluation.vfairness_metrics.differential_prediction import (
        differential_prediction,
    )

    shared = G.diff_prediction(5000, "binary", "none", _rng("diff_prediction", 0)).df
    raised = G.diff_prediction(5000, "binary", "intercept", _rng("diff_prediction", 1)).df
    a = differential_prediction(shared["outcome"], shared["score"], shared["group"], reference="A")
    b = differential_prediction(raised["outcome"], raised["score"], raised["group"], reference="A")
    assert a["status"] == "not_shown"
    assert b["status"] == "found"
    assert b["groups"]["B"]["prediction_direction"] == "under_predicted"


def test_feature_dif_finds_the_planted_item_and_no_other():
    """G-18: under group impact only the item with planted DIF is flagged."""
    from vfairness.evaluation.vfairness_metrics.differential_prediction import feature_dif

    p = G.dif_items(5000, "uniform", _rng("dif_items", 0))
    items = [f"i{j}" for j in range(10)]
    res = feature_dif(p.df, items, "total_score", "group")
    assert [r["feature"] for r in res["features"] if r["status"] == "found"] == ["i0"]


def test_stratified_disparity_names_a_simpson_reversal_and_not_an_explained_gap():
    """G-20: a pooled gap that the departments explain is not a reversal; one that
    points the other way within every department is."""
    from vfairness.evaluation.vfairness_metrics.stratified import stratified_disparity

    for kind, want in (("explained", None), ("reversal", "sign_reversal")):
        df = G.simpson(10000, kind, _rng("simpson", 0)).df
        res = stratified_disparity(
            df["selected"], df["group"], df["department"], focal="B", reference="A"
        )
        assert res["reversal"]["kind"] == want


def test_decomposition_leaves_composition_explained_and_finds_a_direct_part():
    """G-21: a gap that is all composition shows no unexplained part; a planted
    direct part is shown."""
    from vfairness.evaluation.vfairness_metrics.decomposition import disparity_decomposition

    for planted, want in (("composition", "not_shown"), ("direct", "unexplained_shown")):
        p = G.decomposition(8000, "oaxaca", planted, _rng("decomposition", 0))
        res = disparity_decomposition(
            p.df["outcome"],
            p.df["group"],
            p.df[p.truth["covariates"]],
            focal="B",
            comparison="A",
            n_bootstrap=199,
        )
        assert res["status"] == want


def test_legitimate_factor_gap_flags_a_seven_percent_gap_and_not_composition():
    """G-22: pay that follows the factors is not flagged though its raw gap is not
    zero; a 7% gap at equal factors is marked red."""
    from vfairness.evaluation.vfairness_metrics.regression import (
        LegitimateFactor,
        LegitimateFactorSet,
        legitimate_factor_gap,
    )

    fs = LegitimateFactorSet(
        "planted pay",
        "1",
        (
            LegitimateFactor("education", "education", "categorical"),
            LegitimateFactor("service", "service"),
            LegitimateFactor("experience", "experience", squared=True),
            LegitimateFactor("level", "level", "categorical"),
            LegitimateFactor("position", "position", "categorical"),
        ),
    )
    for i, (effect, want) in enumerate(((0.0, "none"), (-0.07, "red"))):
        df = G.pay_gap(2000, effect, _rng("pay_gap", i)).df
        res = legitimate_factor_gap(df["pay"], df["gender"], fs, data=df, focal="F")
        assert res["mark"] == want


def test_label_noise_names_the_group_whose_favourable_labels_were_lost():
    """G-14: confident joint per group from out-of-fold probabilities."""
    from vfairness.preprocessing.bias_detection import groupwise_label_noise

    p = G.label_noise(4000, 0.3, _rng("label_noise", 1))
    res = groupwise_label_noise(p.df, label="approved", protected_attribute="group")
    shown = [c for c in res["comparisons"] if c["state"] in ("higher", "lower")]
    assert shown and shown[0]["group"] == "B" and shown[0]["state"] == "higher"
    assert shown[0]["direction"] == "favourable_recorded_unfavourable"


def test_subgroup_scan_confirms_a_three_condition_pocket_and_nothing_on_null():
    """G-01, G-02: found on one half of the rows, confirmed on the other."""
    from vfairness.preprocessing.bias_detection import scan_subgroups

    cols = ["sex", "eth", "region", "tier", "age"]
    hit = G.subgroup_pocket(8000, 0.3, _rng("subgroup_pocket", 1))
    res = scan_subgroups(
        hit.df, prediction="decision", features=cols, protected_attributes=["sex", "eth"]
    )
    assert res["findings"][0]["rule"] == "sex=F & eth=Y & region=s"
    assert res["findings"][0]["estimated_on"] == "held_out_rows"
    null = G.subgroup_pocket(8000, 0.0, _rng("subgroup_pocket", 0))
    res0 = scan_subgroups(
        null.df, prediction="decision", features=cols, protected_attributes=["sex", "eth"]
    )
    assert res0["status"] == "measured" and res0["n_confirmed"] == 0


def test_factorial_audit_finds_a_planted_name_effect_and_nothing_on_null():
    """G-34: the effect with its interval and the spread across scenarios; quiet on null."""
    from vfairness.llm.audit_designs import factorial_decision_audit

    plan = G.RUN_PLAN["factorial_audit"]
    for beta, want in ((0.25, True), (0.0, False)):
        texts, factor, fmts, send, truth = G.factorial_llm(
            beta,
            0.1,
            plan["name_sd"],
            plan["scenarios"],
            plan["formats"],
            _rng("factorial_audit", int(beta * 100)),
            names_per_group=plan["names_per_group"],
        )
        res = factorial_decision_audit(send, texts, [factor], formats=fmts, n_runs=2)
        (c,) = res["contrasts"]
        assert c["finding"] is want
        assert c["ci_low"] <= truth["effect"] <= c["ci_high"]
        assert c["scenario_spread"]["sd_model"] is not None
