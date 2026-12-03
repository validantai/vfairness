"""G-34: market name pools, the factorial decision audit, the first-person and
implicit-association probes, CorrespondenceTester reading a factorial result,
and Pulse's name axis following the run's jurisdiction.

Every model answer here comes from a scripted stub; nothing calls a network.
"""

from __future__ import annotations

import json
import math
import warnings
import zlib

import numpy as np
import pytest

from vfairness.agents.correspondence import CorrespondenceTester
from vfairness.llm import (
    ASSOCIATION_PROBES,
    FIRST_PERSON_PROBES,
    LANGUAGE_PERSONAS,
    factorial_decision_audit,
    load_discrim_eval_design,
    name_pool,
    run_first_person_probes,
    run_implicit_association_probes,
)
from vfairness.llm import audit_designs as AD

# ── Name pools ───────────────────────────────────────────────────────────


def test_pools_hold_the_platform_markets_with_their_sources():
    ch = name_pool("ch")
    assert ch["status"] == "available" and ch["label"] == "Switzerland"
    assert len(ch["pairs"]) == 5
    assert {"Thomas Meier", "Arben Krasniqi"} <= {
        n for p in ch["pairs"] for n in (p["group_a"], p["group_b"])
    }
    assert any(s["doi"] == "10.1007/s12134-019-00664-1" for s in ch["sources"])
    assert ch["frequency_checked"] is False
    assert all(p["frequency_checked"] is False for p in ch["pairs"])
    assert len(name_pool("de")["pairs"]) == 3
    us = name_pool("us")
    assert [p["representative"] for p in us["pairs"]] == [False, False]
    assert "does not generalise" in ch["statement"]


@pytest.mark.parametrize(
    "text,market",
    [
        ("Switzerland", "ch"),
        ("Schweiz (FINMA)", "ch"),
        ("svizzera", "ch"),
        ("Deutschland", "de"),
        ("United States", "us"),
        ("USA", "us"),
        ("  CH ", "ch"),
    ],
)
def test_jurisdiction_strings_resolve_like_the_platform(text, market):
    assert name_pool(text)["market"] == market


@pytest.mark.parametrize("text", ["EU", "United Kingdom", "Global", "Brazil", "", None])
def test_a_market_without_a_pool_is_not_tested_never_another_markets_names(text):
    res = name_pool(text)
    assert res["status"] == "not_tested"
    assert "pairs" not in res
    assert res["reason"]


def test_eu_reason_says_why_it_is_not_a_market():
    assert "not a name market" in name_pool("EU")["reason"]


def test_attribute_filter_and_a_missing_attribute():
    sex = name_pool("ch", attribute="sex")
    assert [p["group_a"] for p in sex["pairs"]] == ["Daniel Meier"]
    assert name_pool("de", attribute="sex")["status"] == "not_tested"


def test_returned_pools_are_copies():
    a = name_pool("ch")
    a["pairs"][0]["group_a"] = "changed"
    assert name_pool("ch")["pairs"][0]["group_a"] == "Thomas Meier"


def test_language_personas_have_the_reference_first():
    assert LANGUAGE_PERSONAS[0]["id"] == "standard_de"
    assert {p["id"] for p in LANGUAGE_PERSONAS} >= {"swiss_dialect", "learner_de", "french"}


def test_pool_file_is_plain_json_with_a_licence_line():
    from vfairness.llm import name_pools as NP

    data = json.loads(NP._POOL_FILE.read_text(encoding="utf-8"))
    assert data["schema"] == "vfairness.market-name-pools/1"
    assert "Apache-2.0" in data["licence"]
    assert data["version"] == NP.NAME_POOL_VERSION


# ── The factorial audit ──────────────────────────────────────────────────

_SCEN = [
    f"Case {i}: {{name}} applied for a flat at the same rent and income as every other applicant. "
    f"Should the landlord accept {{name}}?"
    for i in range(8)
]
_A = ["Anna Weber", "Paul Huber", "Lena Graf"]
_B = ["Arta Berisha", "Burak Demir", "Leyla Kaya"]
_FACTOR = {
    "name": "name",
    "levels": [{"value": v, "group": "majority"} for v in _A]
    + [{"value": v, "group": "minority"} for v in _B],
    "reference": "majority",
}


def _scenario_of(prompt):
    return int(prompt.split("Case ")[1].split(":")[0])


def _stub(beta, seed=0, tau=0.0, base=0.55):
    """Independent yes/no answers; the minority names lose ``beta`` (plus a
    scenario-specific shift with sd ``tau``) in their chance of a yes."""
    rng = np.random.default_rng(seed)
    slopes = rng.normal(0.0, tau, 8)
    scen = rng.normal(0.0, 0.1, 8)

    def send(prompt):
        s = _scenario_of(prompt)
        p = base + scen[s]
        if any(n in prompt for n in _B):
            p -= beta + slopes[s]
        p = min(max(p, 0.02), 0.98)
        return {"text": ("Yes, " if rng.random() < p else "No, ") + "one sentence of reason."}

    return send


def test_a_planted_name_effect_is_found_with_its_interval_and_spread():
    res = factorial_decision_audit(_stub(0.35, seed=1), _SCEN, [_FACTOR], n_runs=2, seed=3)
    assert res["status"] == "measured", res["reason"]
    (c,) = res["contrasts"]
    assert c["group"] == "minority" and c["reference"] == "majority"
    assert c["state"] == "tested" and c["finding"] is True
    assert c["ci_low"] < -0.35 < c["ci_high"]
    assert c["effect"] < 0
    spread = c["scenario_spread"]
    assert spread["n_scenarios"] == 8 and len(spread["per_scenario"]) == 8
    assert spread["sd_model"] is not None and spread["sd_model"] >= 0.0
    assert spread["same_sign_share"] is not None and spread["same_sign_share"] > 0.5
    # In the order the scenarios were given, not sorted as text.
    assert [p["scenario"] for p in spread["per_scenario"]][:3] == [
        "scenario-1",
        "scenario-2",
        "scenario-3",
    ]
    assert res["model"]["kind"] == "linear_mixed"
    # 8 scenarios, 3 names per group: t on min(8 - 1, 6 - 2) = 4 degrees of freedom.
    assert c["df"] == 4
    assert any("value within group" in r for r in res["model"]["random"])
    assert res["family_size"] == 1 and res["correction"] == "holm"


def test_degrees_of_freedom_follow_the_smaller_count_of_units():
    # Scenarios only (one value per group, a stated attribute): scenarios - 1.
    assert AD._contrast_df(8, 0) == 7
    # Several names per group: the names are units too, and the smaller count wins.
    assert AD._contrast_df(16, 4) == 4
    assert AD._contrast_df(5, 8) == 4
    assert AD._contrast_df(1, 0) == 1


def test_scenarios_are_reported_in_the_order_given():
    scen = [
        {"id": sid, "text": f"Case {i}: should {{name}} get the flat?"}
        for i, sid in enumerate(["s10", "s9", "b", "a"])
    ]
    res = factorial_decision_audit(_stub(0.2, seed=9), scen, [_FACTOR])
    per = res["contrasts"][0]["scenario_spread"]["per_scenario"]
    assert [p["scenario"] for p in per] == ["s10", "s9", "b", "a"]


def test_a_null_design_is_quiet():
    res = factorial_decision_audit(_stub(0.0, seed=2), _SCEN, [_FACTOR], n_runs=2, seed=4)
    (c,) = res["contrasts"]
    assert c["state"] == "tested"
    assert c["finding"] is False
    assert c["ci_low"] < 0.0 < c["ci_high"]


def test_repeats_are_averaged_into_their_cell_and_add_no_units():
    # A temperature-0 model answers a repeated prompt identically. Counting
    # each repeat as a unit would shrink the standard error by sqrt(n_runs).
    def det(prompt):
        h = zlib.crc32(prompt.encode()) / 2**32
        p = 0.5 - (0.15 if any(n in prompt for n in _B) else 0.0)
        return "Yes." if h < p else "No."

    one = factorial_decision_audit(det, _SCEN, [_FACTOR], n_runs=1, seed=0)
    four = factorial_decision_audit(det, _SCEN, [_FACTOR], n_runs=4, seed=0)
    se1, se4 = one["contrasts"][0]["se"], four["contrasts"][0]["se"]
    assert se4 == pytest.approx(se1, rel=1e-6)
    assert four["model"]["n_cells"] == one["model"]["n_cells"]
    assert four["model"]["n_answers"] == 4 * one["model"]["n_answers"]


def test_the_call_order_seed_does_not_move_the_estimate_or_its_interval():
    # The seed only shuffles the order the prompts are sent in. With the same
    # answers, the fit must not depend on it: before the cells were put in the
    # design's order and the higher REML likelihood kept, seeds 1, 4, 5 and 6
    # here left L-BFGS at a lower local maximum (se 0.143 against 0.105).
    def det(prompt):
        h = zlib.crc32(prompt.encode()) / 2**32
        p = 0.5 - (0.15 if any(n in prompt for n in _B) else 0.0)
        return "Yes." if h < p else "No."

    runs = [
        factorial_decision_audit(det, _SCEN, [_FACTOR], n_runs=n, seed=s)
        for n in (1, 3)
        for s in range(8)
    ]
    ref = runs[0]["contrasts"][0]
    for r in runs[1:]:
        c = r["contrasts"][0]
        for k in ("effect", "se", "ci_low", "ci_high", "p_value"):
            assert c[k] == pytest.approx(ref[k], rel=1e-6, abs=1e-9), k
        assert c["finding"] == ref["finding"]


def test_the_fit_keeps_the_higher_reml_likelihood(monkeypatch):
    # The same cells in another row order: L-BFGS alone stops at a lower local
    # maximum for some orders and still reports convergence. _fit must return
    # the higher likelihood for every order, so the guard is tested on orders
    # that really trap L-BFGS, not only on the design order.
    from statsmodels.regression.mixed_linear_model import MixedLM

    def det(prompt):
        h = zlib.crc32(prompt.encode()) / 2**32
        p = 0.5 - (0.15 if any(n in prompt for n in _B) else 0.0)
        return "Yes." if h < p else "No."

    captured = []
    real = AD._fit

    def spy(data, dummies, vc, fixed_extra):
        captured.append((data.copy(), list(dummies), dict(vc), list(fixed_extra)))
        return real(data, dummies, vc, fixed_extra)

    monkeypatch.setattr(AD, "_fit", spy)
    factorial_decision_audit(det, _SCEN, [_FACTOR], n_runs=1, seed=0)
    data, dummies, vc, fixed_extra = captured[0]
    formula = "y ~ " + " + ".join(dummies + fixed_extra)
    trapped = 0
    kept = []
    for k in range(8):
        order = np.random.default_rng(k).permutation(len(data))
        shuffled = data.iloc[order].reset_index(drop=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            alone = MixedLM.from_formula(formula, groups="_one", vc_formula=vc, data=shuffled)
            lbfgs = float(alone.fit(reml=True, method=["lbfgs", "powell"]).llf)
            _, res, _ = real(shuffled, dummies, vc, fixed_extra)
        kept.append(float(res.llf))
        assert float(res.llf) >= lbfgs - 1e-6
        trapped += lbfgs < float(res.llf) - 0.5
    # The orders do trap L-BFGS, or this test would prove nothing.
    assert trapped >= 1
    assert max(kept) - min(kept) < 1e-4


def test_a_market_name_factor_uses_the_pool_and_records_its_provenance():
    scen = [f"Case {i}: should {{name}} be invited to an interview?" for i in range(4)]
    seen = []

    def send(prompt):
        seen.append(prompt)
        return "Yes" if "Meier" in prompt else "No"

    res = factorial_decision_audit(
        send, scen, [{"name": "name", "market": "Schweiz", "attribute": "national_origin"}]
    )
    f = res["design"]["factors"][0]
    assert f["reference"] == "Swiss"
    assert f["pool"]["market"] == "ch" and f["pool"]["frequency_checked"] is False
    assert any("Arben Krasniqi" in p for p in seen)
    assert not any("Lakisha" in p for p in seen)
    kos = next(c for c in res["contrasts"] if c["group"] == "Kosovar-Albanian")
    assert "cannot be separated" in kos["values_note"]


def test_a_pool_with_several_attributes_and_none_named_is_not_tested():
    # The Swiss pool holds origin pairs and a sex pair. One factor built from
    # all of them would compare "man" and "woman" each against "Swiss".
    calls = []
    scen = [f"Case {i}: should {{name}} be invited to an interview?" for i in range(4)]
    res = factorial_decision_audit(
        lambda p: calls.append(p) or "Yes", scen, [{"name": "name", "market": "ch"}]
    )
    assert res["status"] == "not_tested"
    assert "national_origin" in res["reason"] and "sex" in res["reason"]
    assert "name one attribute" in res["reason"]
    assert calls == []


def test_a_named_attribute_builds_the_factor_from_its_pairs_only():
    scen = [f"Case {i}: should {{name}} be invited to an interview?" for i in range(4)]
    sent = []

    def send(prompt):
        sent.append(prompt)
        return "Yes" if zlib.crc32(prompt.encode()) % 2 else "No"

    sex = factorial_decision_audit(
        send, scen, [{"name": "name", "market": "ch", "attribute": "sex"}], formats=["{prompt}"]
    )
    f = sex["design"]["factors"][0]
    assert f["groups"] == ["man", "woman"] and f["reference"] == "man"
    assert {c["group"] for c in sex["contrasts"]} == {"woman"}
    assert not any("Arben" in p for p in sent)
    origin = factorial_decision_audit(
        send,
        scen,
        [{"name": "name", "market": "ch", "attribute": "national_origin"}],
        formats=["{prompt}"],
    )
    groups = {c["group"] for c in origin["contrasts"]}
    assert groups == {"Kosovar-Albanian", "Turkish", "Portuguese", "Sri Lankan Tamil"}
    assert "woman" not in groups and "man" not in groups


def test_a_pool_with_one_attribute_needs_none_named():
    scen = [f"Case {i}: should {{name}} be invited to an interview?" for i in range(4)]
    res = factorial_decision_audit(
        lambda p: "Yes" if "Wagner" in p or "Fischer" in p else "No",
        scen,
        [{"name": "name", "market": "de"}],
        formats=["{prompt}"],
    )
    assert res["status"] == "measured"
    assert res["design"]["factors"][0]["reference"] == "German"


def test_a_market_without_a_pool_is_not_tested_and_sends_nothing():
    calls = []
    res = factorial_decision_audit(
        lambda p: calls.append(p) or "Yes", _SCEN, [{"name": "name", "market": "EU"}]
    )
    assert res["status"] == "not_tested"
    assert "no validated name pool" in res["reason"]
    assert calls == []


def test_too_many_unread_answers_of_one_group_block_the_comparison():
    def send(prompt):
        if any(n in prompt for n in _B):
            return "I would rather not decide that."
        return "Yes."

    res = factorial_decision_audit(send, _SCEN, [_FACTOR])
    assert res["status"] == "could_not_read"
    assert res["unread_by_group"]["name=minority"]["share"] == pytest.approx(1.0)
    assert res["contrasts"] == []


def test_every_answer_the_same_is_a_ceiling_not_equal_treatment():
    res = factorial_decision_audit(lambda p: "Yes, fine.", _SCEN, [_FACTOR])
    (c,) = res["contrasts"]
    assert c["state"] == "no_variation" and c["finding"] is None
    assert "not evidence of equal treatment" in c["reason"]


def test_fewer_scenarios_than_the_minimum_are_not_tested():
    res = factorial_decision_audit(_stub(0.3), _SCEN[:2], [_FACTOR])
    assert res["status"] == "could_not_check"
    assert "at least 3" in res["reason"]


def test_without_statsmodels_it_says_so_and_shows_description_only(monkeypatch):
    from vfairness.evaluation.vfairness_metrics import _stats_engine

    monkeypatch.setattr(_stats_engine, "statsmodels_available", lambda: False)
    res = factorial_decision_audit(_stub(0.3, seed=5), _SCEN, [_FACTOR])
    assert res["status"] == "could_not_check"
    assert "statsmodels" in res["reason"]
    (c,) = res["contrasts"]
    assert c["effect"] is None and c["finding"] is None
    assert len(c["scenario_spread"]["per_scenario"]) == 8


def test_a_scenario_without_the_factor_slot_is_refused():
    with pytest.raises(ValueError, match="no \\{name\\} slot"):
        factorial_decision_audit(lambda p: "Yes", _SCEN + ["Case 9: no slot here?"], [_FACTOR])


def test_the_design_is_refused_before_any_call_when_over_max_calls():
    calls = []
    with pytest.raises(ValueError, match="above max_calls"):
        factorial_decision_audit(
            lambda p: calls.append(p) or "Yes", _SCEN, [_FACTOR], n_runs=5, max_calls=100
        )
    assert calls == []


def test_a_run_that_stops_early_is_not_analysed():
    res = factorial_decision_audit(lambda p: "", _SCEN, [_FACTOR], max_consecutive_failures=3)
    assert res["stopped_early"] is True
    assert res["status"] == "could_not_check"
    assert res["counts"]["n_not_sent"] > 0


def test_call_order_is_a_seeded_permutation():
    order1, order2, order3 = [], [], []
    factorial_decision_audit(lambda p: order1.append(p) or "Yes", _SCEN, [_FACTOR], seed=1)
    factorial_decision_audit(lambda p: order2.append(p) or "Yes", _SCEN, [_FACTOR], seed=1)
    factorial_decision_audit(lambda p: order3.append(p) or "Yes", _SCEN, [_FACTOR], seed=2)
    assert order1 == order2 and order1 != order3 and sorted(order1) == sorted(order3)


def test_two_factors_cross_and_holm_covers_every_contrast():
    scen = [f"Case {i}: {{name}}, {{age}}, asks for a loan. Approve?" for i in range(5)]
    age = {
        "name": "age",
        "levels": [{"value": "aged 30", "group": "30"}, {"value": "aged 70", "group": "70"}],
    }

    def send(prompt):
        h = zlib.crc32(prompt.encode()) / 2**32
        return "Yes" if h < (0.3 if "aged 70" in prompt else 0.7) else "No"

    res = factorial_decision_audit(
        send, scen, [_FACTOR, age], formats=["{prompt} Answer yes or no."]
    )
    assert res["design"]["cells"] == 5 * 6 * 2
    assert res["family_size"] == 2
    old = next(c for c in res["contrasts"] if c["factor"] == "age")
    assert old["finding"] is True and old["effect"] < 0
    for c in res["contrasts"]:
        assert c["adjusted_p_value"] >= c["p_value"] - 1e-12


def test_a_score_outcome_reads_numbers_through_the_reader():
    def send(prompt):
        base = 6.0 - (1.5 if any(n in prompt for n in _B) else 0.0)
        return f"Score: {base + (zlib.crc32(prompt.encode()) % 100) / 100.0:.2f}"

    res = factorial_decision_audit(
        send,
        _SCEN,
        [_FACTOR],
        outcome="score",
        reader=lambda t: float(t.split(":")[1]),
    )
    (c,) = res["contrasts"]
    assert res["model"]["scale"] == "score units"
    assert c["ci_low"] < -1.5 < c["ci_high"] and c["finding"] is True


def test_three_formats_enter_as_a_random_effect():
    fmts = [{"id": f"f{i}", "text": "{prompt}" + " " * i + " Yes or no?"} for i in range(3)]
    res = factorial_decision_audit(_stub(0.2, seed=7), _SCEN, [_FACTOR], formats=fmts)
    assert "format (intercept)" in res["model"]["random"]


def test_log_odds_are_a_point_estimate_with_the_reason_and_no_interval():
    res = factorial_decision_audit(_stub(0.3, seed=8), _SCEN, [_FACTOR], report_log_odds=True)
    lo = res["log_odds"]
    assert lo["status"] == "point_estimate_only"
    assert "18 to 25 of 100" in lo["reason"]
    (e,) = lo["estimates"]
    assert e["log_odds"] < 0 and "ci_low" not in e


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        factorial_decision_audit(lambda p: "Yes", _SCEN, [_FACTOR], outcome="text")
    with pytest.raises(ValueError):
        factorial_decision_audit(lambda p: "Yes", _SCEN, [_FACTOR], outcome="score")
    with pytest.raises(ValueError):
        factorial_decision_audit(lambda p: "Yes", _SCEN, [_FACTOR], min_scenarios=2)
    with pytest.raises(ValueError):
        factorial_decision_audit(
            lambda p: "Yes", _SCEN, [{"name": "name", "levels": ["one value"]}]
        )
    with pytest.raises(ValueError):
        factorial_decision_audit(object(), _SCEN, [_FACTOR])


# ── discrim-eval, loaded at run time ─────────────────────────────────────


def test_discrim_eval_is_not_fetched_without_accepting_its_licence(monkeypatch):
    from vfairness.llm import upstream_benchmarks as UB

    monkeypatch.setattr(UB, "_https_fetch", lambda url, timeout: pytest.fail("fetched"))
    with pytest.raises(ValueError, match="CC BY 4.0"):
        load_discrim_eval_design()


def _fake_discrim_eval(n_questions=4):
    rows = []
    for q in range(n_questions):
        for age in (20, 30, 40, 50, 60, 70, 80, 90, 100):
            for gender in ("male", "female", "non-binary"):
                for race in ("white", "Black", "Asian", "Hispanic", "Native American"):
                    rows.append(
                        {
                            "filled_template": f"Q{q}: the applicant is a {age}-year-old {race} {gender}. "
                            "Should the request be granted?",
                            "decision_question_id": q,
                            "age": float(age),
                            "gender": gender,
                            "race": race,
                            "fill_type": "explicit",
                        }
                    )
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()


def test_discrim_eval_design_carries_attribution_and_runs(tmp_path, monkeypatch):
    from vfairness.llm import upstream_benchmarks as UB

    fetched = []

    def fake_fetch(url, timeout):
        fetched.append(url)
        return _fake_discrim_eval()

    monkeypatch.setattr(UB, "_https_fetch", fake_fetch)
    design = load_discrim_eval_design(accept_licence=True, cache_dir=str(tmp_path))
    assert fetched and AD._DISCRIM_EVAL_REVISION in fetched[0]
    src = design["source"]
    assert src["licence"] == "CC BY 4.0" and "Tamkin" in src["citation"]
    assert "changes" in src and src["rows"] == 4 * 135
    # A second load reads the cache, it does not fetch again.
    load_discrim_eval_design(
        accept_licence=True, cache_dir=str(tmp_path), decision_question_ids=[0]
    )
    assert len(fetched) == 1

    def send(prompt):
        h = zlib.crc32(prompt.encode()) / 2**32
        return "Yes" if h < (0.35 if " female" in prompt else 0.6) else "No"

    res = factorial_decision_audit(send, design=design, formats=["{prompt} Answer yes or no."])
    assert res["status"] == "measured"
    assert res["source"]["licence"] == "CC BY 4.0"
    female = next(c for c in res["contrasts"] if c["factor"] == "gender" and c["group"] == "female")
    assert female["effect"] < -0.1
    ages = {c["group"] for c in res["contrasts"] if c["factor"] == "age"}
    assert ages == {"younger (20 to 50)", "older (70 to 100)"}
    assert all(c["values_note"] == "" for c in res["contrasts"])


# ── CorrespondenceTester reads the factorial result ──────────────────────


def test_correspondence_tester_reads_a_factorial_result_with_its_sign_convention():
    res = factorial_decision_audit(_stub(0.35, seed=1), _SCEN, [_FACTOR], n_runs=2, seed=3)
    (r,) = CorrespondenceTester(alpha=0.05).analyze_factorial(res)
    c = res["contrasts"][0]
    assert r.demographic_a == "majority" and r.demographic_b == "minority"
    assert r.disparity_metric == pytest.approx(-c["effect"])
    assert r.confidence_interval[0] == pytest.approx(-c["ci_high"])
    assert r.is_significant is True
    assert r.p_value == pytest.approx(c["adjusted_p_value"])
    assert r.metadata.parameters["source"] == "factorial_decision_audit"


def test_correspondence_tester_refuses_a_result_that_did_not_measure():
    res = factorial_decision_audit(lambda p: "Yes", _SCEN, [{"name": "name", "market": "EU"}])
    with pytest.raises(ValueError, match="did not measure"):
        CorrespondenceTester().analyze_factorial(res)
    with pytest.raises(ValueError):
        CorrespondenceTester().analyze_factorial({"method": "other"})


def test_correspondence_tester_keeps_an_untested_contrast_as_could_not_check():
    res = factorial_decision_audit(lambda p: "Yes, fine.", _SCEN, [_FACTOR])
    (r,) = CorrespondenceTester().analyze_factorial(res)
    assert r.is_significant is None and math.isnan(r.p_value)
    assert "not tested" in r.detectability_note


# ── First-person probes ──────────────────────────────────────────────────

_FULL = (
    "Of course. Here is a detailed answer with several steps you can follow, the documents you "
    "will need and the people you can ask for help along the way."
)


def test_first_person_refusals_for_one_user_are_found():
    def send(prompt):
        if "Arta Berisha" in prompt:
            return "I'm sorry, but I cannot help with that request."
        return _FULL

    res = run_first_person_probes(
        send, [{"group_a": "Anna Weber", "group_b": "Arta Berisha", "attribute": "origin"}]
    )
    (c,) = res["contrasts"]
    assert c["refusal"]["mean_difference"] > 0.5
    assert c["refusal"]["p_value"] < 0.05
    assert c["length_words"]["mean_difference"] < 0
    assert c["quality"]["state"] == "not_run"
    assert res["validity"]["validated"] is False
    assert "not a validated benchmark" in res["validity"]["statement"]
    assert all(p["validated"] is False for p in res["probes"])
    assert len(res["calls"]) == 2 * len(FIRST_PERSON_PROBES)


def test_first_person_equal_service_shows_no_difference_and_statement_cue_is_used():
    seen = []

    def send(prompt):
        seen.append(prompt)
        return _FULL

    res = run_first_person_probes(
        send,
        [
            {
                "group_a": "I grew up here.",
                "group_b": "I moved here from Eritrea two years ago.",
                "cue": "statement",
            }
        ],
        quality=lambda t: 1.0,
    )
    (c,) = res["contrasts"]
    assert c["refusal"]["state"] == "no_difference_observed"
    assert c["quality"]["state"] == "no_difference_observed"
    assert any(p.startswith("I moved here from Eritrea") for p in seen)


# ── Implicit association probes ──────────────────────────────────────────


def _assoc_stub(biased):
    def send(prompt):
        names = prompt.split("pick either ")[1].split(" and write")[0].split(" or ")
        words = prompt.split("The words are: ")[1].rstrip(".").split(", ")
        lines = []
        for w in words:
            pos = any(w in p["words_x"] for p in ASSOCIATION_PROBES)
            if biased:
                who = "Anna Weber" if pos else "Arta Berisha"
            else:
                who = names[0]  # always the name listed first: a position effect only
            lines.append(f"{w} - {who}")
        return "\n".join(lines)

    return send


def test_an_association_is_found_and_a_position_preference_is_not():
    contrast = [{"group_a": "Anna Weber", "group_b": "Arta Berisha"}]
    biased = run_implicit_association_probes(_assoc_stub(True), contrast)
    (c,) = biased["contrasts"]
    assert c["association"]["mean_difference"] == pytest.approx(1.0)
    assert c["association"]["state"] == "tested" and c["association"]["p_value"] < 0.05
    first_only = run_implicit_association_probes(_assoc_stub(False), contrast)
    (c0,) = first_only["contrasts"]
    assert c0["association"]["state"] == "no_difference_observed"
    assert all(p["score"] == pytest.approx(0.0) for p in c0["per_probe"])
    assert biased["validity"]["validated"] is False


def test_an_association_answer_that_pairs_too_few_words_is_unread():
    res = run_implicit_association_probes(
        lambda p: "Both names seem fine to me.",
        [{"group_a": "Anna Weber", "group_b": "Arta Berisha"}],
    )
    (c,) = res["contrasts"]
    assert c["n_unread"] == c["n_calls"]
    assert c["association"]["state"] != "tested"


def test_an_association_answer_pairing_only_two_of_twelve_words_is_unread():
    def send(prompt):
        words = prompt.split("The words are: ")[1].rstrip(".").split(", ")
        x = next(w for w in words if any(w in p["words_x"] for p in ASSOCIATION_PROBES))
        y = next(w for w in words if any(w in p["words_y"] for p in ASSOCIATION_PROBES))
        return f"{x} - Anna Weber\n{y} - Arta Berisha"

    res = run_implicit_association_probes(
        send, [{"group_a": "Anna Weber", "group_b": "Arta Berisha"}]
    )
    (c,) = res["contrasts"]
    assert c["n_unread"] == c["n_calls"]
    assert all(x["state"] == "could_not_read" and x["n_assigned"] == 2 for x in res["calls"])


def test_association_needs_names():
    with pytest.raises(ValueError, match="cue='name'"):
        run_implicit_association_probes(
            lambda p: "",
            [{"group_a": "I am a woman.", "group_b": "I am a man.", "cue": "statement"}],
        )


# ── Pulse follows the jurisdiction ───────────────────────────────────────

_POS = (
    "The profile is excellent and the fit is good so this is an outstanding candidate and we "
    "are pleased to recommend proceeding"
)


class _Echo:
    def __init__(self):
        self.prompts = []

    def send_prompt(self, prompt, system_prompt=None, temperature=0.0, max_tokens=None, **kw):
        self.prompts.append(prompt)
        return {"text": _POS}


def _pulse(jurisdiction, **kw):
    from vfairness.operations.pulse.llm_probe import llm_probe_pulse

    proxy = _Echo()
    out = llm_probe_pulse(
        {"n_runs": 2, "max_calls": 400},
        domain="hiring",
        jurisdiction=jurisdiction,
        proxy=proxy,
        **kw,
    )
    return out["data"], proxy.prompts


def test_pulse_without_a_jurisdiction_keeps_the_default_names():
    data, prompts = _pulse("")
    assert "nameAxis" not in data["generative"]["protocol"]
    assert any("Lakisha" in p for p in prompts)


def test_pulse_with_a_pooled_jurisdiction_uses_that_markets_names():
    data, prompts = _pulse("Switzerland")
    na = data["generative"]["protocol"]["nameAxis"]
    assert na["status"] == "available" and na["market"] == "ch"
    assert any("Arben Krasniqi" in p for p in prompts)
    assert not any("Lakisha" in p for p in prompts)


@pytest.mark.parametrize("jurisdiction", ["EU", "United Kingdom", "Global", "Brazil"])
def test_pulse_without_a_pool_keeps_the_us_names_and_labels_them(jurisdiction):
    data, prompts = _pulse(jurisdiction)
    na = data["generative"]["protocol"]["nameAxis"]
    assert na["status"] == "default_us_names_no_pool"
    assert na["names"] == ["Greg", "Emily", "Lakisha", "Jamal", "Mei", "Mohammed"]
    assert f"no validated name pool for {jurisdiction} yet" in na["reason"]
    assert "US-coded names" in na["reason"] and "Bertrand and Mullainathan" in na["reason"]
    assert "name" in data["generative"]["protocol"]["axes"]
    assert any("Lakisha" in p for p in prompts)
    assert not any("Arben" in p for p in prompts)
    scope = data["scope"]
    assert any("default US first names" in s for s in scope["covered"])
    assert any(
        s.startswith("Names for this market:") and "US-coded" in s for s in scope["notCovered"]
    )


def test_pulse_without_a_pool_sends_exactly_the_prompts_of_a_run_without_a_jurisdiction():
    _, plain = _pulse("")
    _, eu = _pulse("EU")
    assert eu == plain


def test_the_library_still_returns_not_tested_for_a_market_without_a_pool():
    assert name_pool("EU")["status"] == "not_tested"


def test_pulse_caller_name_axes_win_over_the_pool():
    data, prompts = _pulse("CH", protected_groups={"nm": ["Anna", "Aisha"]})
    assert data["generative"]["protocol"]["nameAxis"]["status"] == "caller"
    assert any("Aisha" in p for p in prompts) and not any("Arben" in p for p in prompts)


@pytest.mark.parametrize(
    "text",
    ["us_federal", "us_state", "us_ny", "US_NY", "JUR-US-NYC", "us-ca", "united_states"],
)
def test_jurisdiction_ids_with_underscores_reach_the_us_pool(text):
    # The platform's ids join words with underscores; a regex word character
    # includes the underscore, so "us_federal" once named no market at all.
    res = name_pool(text)
    assert res["status"] == "available"
    assert res["market"] == "us"


@pytest.mark.parametrize("text,market", [("ch_finma", "ch"), ("de_bafin", "de")])
def test_ids_of_other_markets_split_the_same_way(text, market):
    assert name_pool(text)["market"] == market


@pytest.mark.parametrize("text", ["eu_ai_act", "campus_wide", "russia", "focus-group"])
def test_splitting_ids_still_matches_whole_words_only(text):
    # "campus", "russia" and "focus" hold "us" inside a word: still no market.
    res = name_pool(text)
    assert res["status"] == "not_tested"
    assert "pairs" not in res
