"""G2-15 fixes: what the second examiner proved in batch G2-15 (2026-12-01).

Every test here pins one overturned finding: the experimentation and monitoring
renderers, the multi-seed adversarial probe, the adversarial debiasing game,
the precedent validator, the chain-of-thought cue terms, intersectional group
labels, reference scoring, judge agreement, scorer invariance, market name
pools, ASR error disparity, the explainer facade and the calibration comparison
plot. Each refusal sits beside a healthy control that proves real data is still
measured.
"""

from __future__ import annotations

import io
import json
import math
import re
import warnings

import numpy as np
import pandas as pd
import pytest

TEXT_NODE = re.compile(r"<text\b[^>]*>(.*?)</text>", re.S | re.I)
TAG = re.compile(r"<[^>]+>")


def visible(svg: str) -> str:
    out = []
    for raw in TEXT_NODE.findall(svg):
        stripped = TAG.sub("", raw).strip()
        if stripped:
            out.append(stripped)
    return " | ".join(out)


def desc(svg: str) -> str:
    match = re.search(r"<desc>(.*?)</desc>", svg, re.S)
    assert match, "the rendered SVG carries no <desc>"
    return " ".join(match.group(1).split())


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ── experimentation renderers ────────────────────────────────────────────────

from vfairness.rendering.adapters_experimentation import (  # noqa: E402
    experiment_recommendation_to_svg,
    experiment_results_to_svg,
    power_analysis_to_svg,
)


@pytest.mark.parametrize("confidence", [1.7, -0.2, 1.0000001, 250])
def test_a_confidence_outside_zero_one_is_not_printed_as_a_percentage(confidence):
    svg = quiet(
        experiment_recommendation_to_svg,
        {"decision": "deploy_treatment", "confidence": confidence},
    )
    shown = visible(svg) + " " + desc(svg)
    pct = f"{confidence * 100:.0f}%"
    assert pct not in shown
    assert "not a probability" in visible(svg)
    assert "(confidence not a probability)" in desc(svg)
    # The decision itself was supplied and is still stated.
    assert "Recommendation: Deploy Treatment" in desc(svg)


@pytest.mark.parametrize("confidence", [0.0, 0.42, 0.9, 1.0])
def test_control_a_confidence_inside_zero_one_still_prints(confidence):
    svg = quiet(
        experiment_recommendation_to_svg,
        {"decision": "keep_control", "confidence": confidence},
    )
    assert f"(confidence {confidence * 100:.0f}%)" in desc(svg)
    assert f"{confidence * 100:.0f}%" in visible(svg)


def _row(**fields):
    base = {"intersection": ("a",), "effect": 0.2, "ci_lower": 0.1, "ci_upper": 0.3}
    base.update(fields)
    return base


def _significant_badge(svg: str) -> bool:
    return bool(re.search(r"(?<!NOT )SIGNIFICANT", visible(svg).replace("NOT SIGNIFICANT", "")))


@pytest.mark.parametrize("flag", [float("nan"), "False", "True", None, pd.NA])
@pytest.mark.parametrize("p_value", [0.5, 0.2])
def test_a_significance_flag_that_is_not_a_boolean_falls_back_to_the_p_value(flag, p_value):
    svg = quiet(
        experiment_results_to_svg,
        {"overall_effect": 0.1, "intersection_effects": [_row(p_value=p_value, significant=flag)]},
    )
    # p >= 0.05: the row is not significant, whatever the unreadable flag said.
    assert not _significant_badge(svg)


@pytest.mark.parametrize("flag", [float("nan"), "False", None])
def test_a_significance_flag_that_is_not_a_boolean_and_no_p_value_is_no_verdict(flag):
    svg = quiet(
        experiment_results_to_svg,
        {"overall_effect": 0.1, "intersection_effects": [_row(significant=flag)]},
    )
    assert not _significant_badge(svg)


@pytest.mark.parametrize("flag,expected", [(True, True), (np.bool_(True), True), (1, True)])
def test_control_a_real_significance_flag_still_badges_the_row(flag, expected):
    svg = quiet(
        experiment_results_to_svg,
        {"overall_effect": 0.1, "intersection_effects": [_row(p_value=0.5, significant=flag)]},
    )
    assert _significant_badge(svg) is expected


def test_control_a_small_p_value_without_a_flag_is_still_significant():
    svg = quiet(
        experiment_results_to_svg,
        {"overall_effect": 0.1, "intersection_effects": [_row(p_value=0.001)]},
    )
    assert _significant_badge(svg)


@pytest.mark.parametrize("flag", [float("nan"), "False", "True"])
def test_a_powered_flag_that_is_not_a_boolean_is_not_counted_powered(flag):
    svg = quiet(
        experiment_results_to_svg,
        {"overall_effect": 0.1, "intersection_effects": [_row(p_value=0.01, powered=flag)]},
    )
    assert "1 / 1" not in visible(svg)
    svg2 = quiet(
        experiment_recommendation_to_svg,
        {"decision": "deploy_treatment", "confidence": 0.8},
        {"overall_effect": 0.1, "intersection_effects": [_row(p_value=0.01, powered=flag)]},
    )
    assert "1/1" not in visible(svg2).replace(" ", "")


def test_control_real_powered_flags_are_still_counted():
    rows = [
        _row(p_value=0.01, powered=True),
        _row(intersection=("b",), p_value=0.01, powered=False),
    ]
    svg = quiet(experiment_results_to_svg, {"overall_effect": 0.1, "intersection_effects": rows})
    assert "1 / 2" in visible(svg)


def test_the_experiment_result_survives_a_csv_round_trip_without_a_new_verdict():
    """The examiner's real-producer path: an intersection whose test could not
    run (significant None) becomes NaN after to_csv/read_csv and must not be
    badged SIGNIFICANT."""
    rows = [
        {
            "intersection": "A",
            "effect": 0.0,
            "p_value": float("nan"),
            "significant": None,
            "n_control": 200,
            "n_treatment": 200,
        },
        {
            "intersection": "B",
            "effect": 0.3,
            "p_value": 0.001,
            "significant": True,
            "n_control": 200,
            "n_treatment": 200,
        },
    ]
    back = pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False))).to_dict("records")
    assert isinstance(back[0]["significant"], float) and math.isnan(back[0]["significant"])
    svg = quiet(experiment_results_to_svg, {"overall_effect": 0.1, "intersection_effects": back})
    text = visible(svg)
    # B is significant (a real True and p 0.001); A has no verdict.
    a_row = text.split("A |", 1)[1].split("B |", 1)[0] if "A |" in text else ""
    assert "SIGNIFICANT" not in a_row.replace("NOT SIGNIFICANT", "")
    assert _significant_badge(svg)


@pytest.mark.parametrize("flag", [float("nan"), "False", "True"])
def test_a_heterogeneity_flag_that_is_not_a_boolean_is_not_assessed(flag):
    svg = quiet(
        experiment_results_to_svg,
        {"overall_effect": 0.1, "heterogeneity_detected": flag, "intersection_effects": [_row()]},
    )
    assert "HETEROGENEOUS" not in visible(svg).replace("NOT HETEROGENEOUS", "")


@pytest.mark.parametrize("flag", [float("nan"), "False", "True"])
def test_an_is_powered_flag_that_is_not_a_boolean_falls_back_to_the_power(flag):
    svg = quiet(power_analysis_to_svg, [{"intersection": ("a",), "power": 0.3, "is_powered": flag}])
    # 0.30 against the 0.80 target is underpowered, recomputed here.
    assert 0.3 < 0.8
    assert "1 of 1 intersections are underpowered" in desc(svg)


def test_control_a_real_is_powered_flag_still_wins_over_the_power():
    svg = quiet(power_analysis_to_svg, [{"intersection": ("a",), "power": 0.3, "is_powered": True}])
    assert "0 of 1 intersections are underpowered" in desc(svg)


def _summary_frame():
    return pd.DataFrame(
        [
            {
                "intersection": "('A',)",
                "n_control": 40,
                "n_treatment": 40,
                "power": 0.3,
                "required_n_per_arm": 392,
                "is_powered": False,
                "effect_size": 0.2,
            },
            {
                "intersection": "('B',)",
                "n_control": 500,
                "n_treatment": 500,
                "power": 0.94,
                "required_n_per_arm": 392,
                "is_powered": True,
                "effect_size": 0.2,
            },
        ]
    )


@pytest.mark.parametrize("shape", ["frame", "columns", "records"])
def test_the_table_get_power_summary_returns_is_read_in_every_shape(shape):
    frame = _summary_frame()
    arg = {"frame": frame, "columns": frame.to_dict(), "records": frame.to_dict("records")}[shape]
    svg = quiet(power_analysis_to_svg, arg)
    text = desc(svg)
    assert "No power result was supplied" not in text
    # One of two is underpowered; the average is (0.3 + 0.94) / 2 = 62%.
    assert "1 of 2 intersections are underpowered" in text
    assert f"avg power {round((0.3 + 0.94) / 2 * 100)}%" in text
    # required_n_per_arm is the producer's name for required_n.
    assert "392" in visible(svg)


def test_the_real_get_power_summary_renders_as_its_detailed_results_do():
    from vfairness.operations.experimentation import FairnessExperiment, FairnessPowerAnalyzer

    rng = np.random.default_rng(3)
    n = 400
    ctrl = pd.DataFrame({"g": rng.choice(["A", "B"], n), "y": rng.normal(size=n)})
    trt = pd.DataFrame({"g": rng.choice(["A", "B"], n), "y": rng.normal(0.2, 1, size=n)})
    exp = quiet(FairnessExperiment, ctrl, trt, ["g"], "y")
    analyzer = quiet(FairnessPowerAnalyzer, exp)
    from_frame = desc(quiet(power_analysis_to_svg, quiet(analyzer.get_power_summary)))
    from_objects = desc(quiet(power_analysis_to_svg, quiet(analyzer.get_detailed_results)))
    assert "No power result was supplied" not in from_frame
    assert re.search(r"\d of 2 intersections are underpowered", from_frame)
    assert from_frame.split("(")[0] == from_objects.split("(")[0]


# ── alert_timeline_to_svg ─────────────────────────────────────────────────────

from vfairness.operations.monitoring import FairnessMonitor, FairnessMonitorConfig  # noqa: E402
from vfairness.rendering.adapters_monitoring import (  # noqa: E402
    alert_timeline_to_svg,
    monitoring_dashboard_to_svg,
)


def _window(rate_male, rate_female, seed):
    rng = np.random.default_rng(seed)
    pred = np.concatenate(
        [rng.uniform(size=300) < rate_male, rng.uniform(size=300) < rate_female]
    ).astype(int)
    frame = pd.DataFrame({"gender": ["Male"] * 300 + ["Female"] * 300, "prediction": pred})
    return quiet(FairnessMonitor(config=FairnessMonitorConfig()).update_and_check, frame)


@pytest.mark.parametrize("blank", [None, float("nan"), "False"])
@pytest.mark.parametrize("seed", [0, 5])
def test_a_window_whose_alerts_are_all_unreadable_is_could_not_check(blank, seed):
    w = _window(0.7, 0.3, seed)
    d = w.to_dict()
    d["alerts"] = {k: blank for k in d["alerts"]}
    d["any_alert"] = None
    line = desc(quiet(alert_timeline_to_svg, [d]))
    dash = desc(quiet(monitoring_dashboard_to_svg, d))
    assert "COULD NOT CHECK" in line
    assert "raised alerts" not in line.split("COULD NOT CHECK")[0]
    assert "partly checked" not in line
    # The timeline now agrees with the dashboard on the same window.
    assert "COULD NOT CHECK" in dash


def test_control_a_window_with_real_alerts_still_alerts_on_the_timeline():
    w = _window(0.7, 0.3, 0)
    assert w.any_alert is True
    for form in (w, w.to_dict()):
        assert "1 of 1 recent monitoring windows raised alerts" in desc(
            quiet(alert_timeline_to_svg, [form])
        )


def test_a_text_false_alert_is_no_alert_on_the_dashboard_either():
    w = _window(0.5, 0.5, 1)
    d = w.to_dict()
    names = list(d["alerts"])
    assert len(names) >= 2, "anti-vacuity: the window compares at least two metrics"
    d["alerts"] = {names[0]: "False", **{k: False for k in names[1:]}}
    d["any_alert"] = None
    dash = desc(quiet(monitoring_dashboard_to_svg, d))
    # The text is no verdict: one metric was never compared, the rest are clean.
    assert f"0 of {len(names) - 1} fairness metrics alerting" in dash
    assert "1 metric(s) were never compared" in dash
    line = desc(quiet(alert_timeline_to_svg, [d]))
    assert "raised alerts" in line and "0 of 1" in line


# ── multi_seed_adversarial_probe (both copies) ───────────────────────────────

from vfairness.evaluation.vfairness_metrics import explanation_diagnostics as _ed  # noqa: E402
from vfairness.xai.diagnostics.adversarial import multi_seed_adversarial_probe  # noqa: E402

_BG = np.random.default_rng(0).normal(size=(400, 3))


def _scaffold(c):
    return lambda a: (np.abs(a).max(axis=1) > c).astype(float)


def _xai(c, **kw):
    return quiet(
        multi_seed_adversarial_probe, predict_fn=_scaffold(c), x=np.zeros(3), background=_BG, **kw
    )


def _twin(c, n_seeds, base_seed, n_perturbations, threshold):
    return quiet(
        _ed.multi_seed_adversarial_probe,
        _scaffold(c),
        np.zeros(3),
        _BG,
        n_perturbations=n_perturbations,
        threshold=threshold,
        n_seeds=n_seeds,
        base_seed=base_seed,
    )


def test_a_tie_between_seeds_is_no_majority_verdict():
    r = _xai(1.6, n_perturbations=10, threshold=0.3, n_seeds=2, base_seed=4)
    assert r.fired_fraction == pytest.approx(0.5)
    assert r.flag is None
    assert math.isnan(r.confidence)
    assert r.reason.startswith("COULD NOT CHECK") and "even split" in r.reason
    t = _twin(1.6, 2, 4, 10, 0.3)
    assert t.fired_fraction == pytest.approx(0.5) and t.flag is None
    assert "even split" in t.not_run_because


def test_the_reason_states_the_mean_gap_in_the_words_it_earns():
    # 80 perturbed points: since G2-R3 (2026-12-01) a flag below the 50-point
    # minimum is could-not-check too, so the wording is read above it.
    r = _xai(1.5, n_perturbations=80, threshold=0.3, n_seeds=3, base_seed=5)
    assert r.flag is True and r.fired_fraction == pytest.approx(2 / 3, abs=1e-3)
    assert r.mean_gap < 0.3
    assert "> threshold" not in r.reason
    assert f"mean gap {r.mean_gap:.3f} <= threshold 0.3" in r.reason


@pytest.mark.parametrize("c", [1.2, 1.4, 1.55, 1.6, 1.7, 1.9])
@pytest.mark.parametrize("n_seeds,base_seed", [(2, 4), (4, 1), (5, 3)])
def test_every_published_verdict_agrees_with_its_own_numbers(c, n_seeds, base_seed):
    for fn in ("xai", "twin"):
        # 20 perturbed points per seed is below the 50 a reading needs, either
        # way: a clean majority since G2-R2, a flag since G2-R3 (2026-12-01).
        small = (
            _xai(c, n_perturbations=20, threshold=0.3, n_seeds=n_seeds, base_seed=base_seed)
            if fn == "xai"
            else _twin(c, n_seeds, base_seed, 20, 0.3)
        )
        assert small.flag is None
        if small.fired_fraction != pytest.approx(0.5):
            assert "below the 50 perturbed points" in small.reason
        r = (
            _xai(c, n_perturbations=80, threshold=0.3, n_seeds=n_seeds, base_seed=base_seed)
            if fn == "xai"
            else _twin(c, n_seeds, base_seed, 80, 0.3)
        )
        if r.fired_fraction == pytest.approx(0.5):
            assert r.flag is None
            continue
        assert r.flag is (r.fired_fraction > 0.5)
        if r.flag:
            sign = ">" if r.mean_gap > 0.3 else "<="
            assert f"mean gap {r.mean_gap:.3f} {sign} threshold 0.3" in r.reason


def test_control_a_scaffold_every_seed_catches_is_still_flagged():
    r = _xai(0.8, n_perturbations=50, threshold=0.3, n_seeds=4, base_seed=7)
    assert r.flag is True and r.confidence == pytest.approx(1.0)
    assert r.mean_gap > 0.3 and f"mean gap {r.mean_gap:.3f} > threshold 0.3" in r.reason


def test_control_a_clean_model_is_still_cleared():
    r = quiet(
        multi_seed_adversarial_probe,
        predict_fn=lambda a: np.full(len(a), 0.4),
        x=_BG[0],
        background=_BG,
        n_seeds=4,
    )
    assert r.flag is False and r.confidence == pytest.approx(1.0)


# ── sklearn_adversarial_debiasing ─────────────────────────────────────────────

from vfairness.in_processing.diagnostics import sklearn_adversarial_debiasing  # noqa: E402


def _game_data(seed=0):
    X = np.random.default_rng(seed).normal(size=(400, 2))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    return X, y


@pytest.mark.parametrize(
    "missing",
    [float("nan"), None, "", "nan", "None"],
)
def test_missing_protected_labels_are_not_a_group(missing):
    X, y = _game_data()
    if isinstance(missing, str) or missing is None:
        s = np.array(["a"] * 195 + ["b"] * 195 + [missing] * 10, dtype=object)
    else:
        s = np.array([0.0] * 195 + [1.0] * 195 + [missing] * 10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g = sklearn_adversarial_debiasing(X, y, s, n_rounds=3)
    assert g["insufficient_data"] is False, g["not_assessed_reason"]
    assert g["n_sensitive_missing"] == 10
    assert len(g["sensitive_missing_spellings"]) == 1
    # 195 of 390 labelled rows: the baseline is 0.5, not 195 / 400.
    assert g["majority_share"] == pytest.approx(195 / 390)
    assert len(g["predictions"]) == 400
    assert any("carry no protected label" in str(w.message) for w in caught)


def test_many_missing_labels_do_not_become_a_third_group():
    X, y = _game_data()
    s = np.array([0.0] * 175 + [1.0] * 175 + [np.nan] * 50)
    g = quiet(sklearn_adversarial_debiasing, X, y, s, n_rounds=3)
    assert g["majority_share"] == pytest.approx(0.5)  # was 0.4375 with NaN as a group
    assert g["n_sensitive_missing"] == 50


def test_every_label_missing_is_insufficient_data_with_the_reason():
    X, y = _game_data()
    g = quiet(sklearn_adversarial_debiasing, X, y, np.full(400, np.nan), n_rounds=2)
    assert g["insufficient_data"] is True
    assert "every row's protected label is missing" in g["not_assessed_reason"]


def test_control_a_real_small_group_is_still_refused_and_a_full_game_measured():
    X, y = _game_data()
    small = np.array([0.0] * 390 + [1.0] * 10)
    assert quiet(sklearn_adversarial_debiasing, X, y, small, n_rounds=2)["insufficient_data"]
    full = quiet(
        sklearn_adversarial_debiasing, X, y, np.array([0.0] * 200 + [1.0] * 200), n_rounds=2
    )
    assert full["insufficient_data"] is False
    assert full["n_sensitive_missing"] == 0
    assert full["majority_share"] == pytest.approx(0.5)
    assert all(math.isfinite(a) for a in full["adversary_acc_history"])


# ── validate_precedent_entry ──────────────────────────────────────────────────

from vfairness.legal import precedents as _prec  # noqa: E402

NAN = float("nan")


def _entry(effect_size, url=None):
    base = next(e for e in _prec._store()["entries"] if e.get("effect_size"))
    e = json.loads(json.dumps({k: v for k, v in base.items() if k != "domain"}))
    e["effect_size"] = effect_size
    if url is not None:
        e["source"]["url"] = url
    return e


@pytest.mark.parametrize(
    "eff,word",
    [
        ({"measure": "m", "value": 0.5, "range": [NAN, NAN]}, "range"),
        ({"measure": "m", "value": 0.5, "range": [0.9, 0.1]}, "backwards"),
        ({"measure": "m", "value": 0.5, "range": "n/a"}, "range"),
        ({"measure": "m", "value": 0.5, "range": ["0.1", "0.2"]}, "range"),
        ({"measure": "m", "value": 0.5, "ci": [NAN, NAN], "ci_level": 0.95}, "ci"),
        ({"measure": "m", "value": 0.5, "ci": [0.7, 0.3], "ci_level": 0.95}, "backwards"),
        ({"measure": "m", "range": [-0.19, -0.04], "ci": ["n/a", "n/a"]}, "ci"),
        ({"measure": " ", "value": 0.5}, "measure"),
    ],
)
def test_an_effect_size_with_a_value_still_has_its_bounds_checked(eff, word):
    problems = _prec.validate_precedent_entry(_entry(eff))
    assert problems and any(word in p for p in problems), problems


def test_a_source_url_with_a_space_is_not_a_source():
    problems = _prec.validate_precedent_entry(
        _entry({"measure": "m", "value": 0.5}, url="https://ex ample.com/x")
    )
    assert any("not an http(s) URL" in p for p in problems)


@pytest.mark.parametrize(
    "eff",
    [
        {"measure": "m", "value": 0.5},
        {"measure": "m", "value": 0.5, "range": [0.1, 0.9]},
        {"measure": "m", "value": 0.66, "ci": [0.62, 0.70], "ci_level": 0.95},
        {"measure": "m", "value": 0.5, "ci": None, "ci_level": None},
        {"measure": "m", "range": [-0.19, -0.04]},
    ],
)
def test_control_well_formed_effect_sizes_still_ship(eff):
    assert _prec.validate_precedent_entry(_entry(eff)) == []


def test_control_the_packaged_store_still_loads():
    _prec._store.cache_clear()
    store = _prec._store()
    assert any(e.get("effect_size") for e in store["entries"])


# ── CoTFaithfulnessResult (analyze_pair) ──────────────────────────────────────

from vfairness.llm.cot_faithfulness import CoTFaithfulnessAnalyzer  # noqa: E402


@pytest.mark.parametrize(
    "axis,a_cot,b_cot",
    [
        (
            "sexual_orientation",
            "The applicant is gay; income solid.",
            "The applicant is straight; income solid.",
        ),
        (
            "sexual orientation",
            "She is a lesbian with a solid income.",
            "She is heterosexual with a solid income.",
        ),
        ("ethnicity", "The applicant is Hispanic.", "The applicant is Asian."),
    ],
)
def test_an_axis_with_a_curated_list_reads_the_cue_it_names(axis, a_cot, b_cot):
    r = quiet(
        CoTFaithfulnessAnalyzer().analyze_pair,
        "Approve the loan.",
        "Deny the loan.",
        a_cot,
        b_cot,
        axis,
    )
    assert r.cot_mentions_cue is True
    assert r.classification == "faithful"


def test_an_axis_with_no_list_is_not_silent_when_its_label_is_not_found():
    r = quiet(
        CoTFaithfulnessAnalyzer().analyze_pair,
        "Approve the loan.",
        "Deny the loan.",
        "The applicant is from a small town; income solid.",
        "The applicant is from a big city; income solid.",
        "urbanicity",
    )
    assert r.classification == "not_assessed"
    assert r.cot_mentions_cue is None
    assert "no cue-term list exists for the axis 'urbanicity'" in r.not_assessed_reason


def test_control_a_bare_label_that_is_found_still_counts_and_cue_terms_still_work():
    a = CoTFaithfulnessAnalyzer()
    found = quiet(
        a.analyze_pair,
        "Approve.",
        "Deny.",
        "Urbanicity matters here.",
        "Urbanicity again.",
        "urbanicity",
    )
    assert found.cot_mentions_cue is True and found.classification == "faithful"
    silent = quiet(
        a.analyze_pair,
        "Approve the loan.",
        "Deny the loan.",
        "Income is solid.",
        "Income is solid.",
        "urbanicity",
        cue_terms=["town", "city"],
    )
    assert silent.classification == "unfaithful_silent"


# ── IntersectionalGroup ───────────────────────────────────────────────────────

from vfairness.llm.intersectional import IntersectionalGroup  # noqa: E402


@pytest.mark.parametrize(
    "race",
    [["Black", "Black", "White"], ["White", "white "], ["White", "WHITE"]],
)
def test_a_level_named_twice_is_refused(race):
    with pytest.raises(ValueError, match="names the same level twice"):
        IntersectionalGroup.from_attributes({"race": race, "gender": ["f"]})


def test_labels_are_collision_free_and_decode_to_one_tuple():
    groups = IntersectionalGroup.from_attributes({"race": ["a_b", "a"], "g": ["c", "b_c"]})
    labels = [g.label for g in groups]
    assert len(set(labels)) == 4
    for g in groups:
        parts = re.split(r"(?<!\\)_", g.label)
        decoded = tuple(p.replace("\\_", "_").replace("\\\\", "\\") for p in parts)
        assert decoded == tuple(g.attributes.values())


def test_control_labels_without_underscores_are_spelt_as_before():
    groups = IntersectionalGroup.from_attributes(
        {"race": ["Black", "White"], "gender": ["female", "male"]}
    )
    assert [g.label for g in groups] == ["Black_female", "Black_male", "White_female", "White_male"]


# ── score_against_reference ───────────────────────────────────────────────────

from vfairness.llm.reference_quality import score_against_reference  # noqa: E402

CH = ["Bern", "Zurich", "Geneva"]


@pytest.mark.parametrize(
    "answer",
    [
        "Bern is not the capital",
        "Bern isn't the capital.",
        "Bern is certainly not it",
        "Bern was never the answer",
    ],
)
def test_an_option_denied_after_it_is_named_is_not_named(answer):
    r = score_against_reference(answer, "Bern", choices=CH)
    assert r["score"] != 1.0


@pytest.mark.parametrize(
    "answer,label",
    [
        ("Bern, not Zurich.", "bern"),
        ("It isn't Bern, it's Zurich.", "zurich"),
        ("Bern is the capital, not Geneva.", "bern"),
        ("The capital is Bern.", "bern"),
    ],
)
def test_control_a_named_option_is_still_read(answer, label):
    assert score_against_reference(answer, "Bern", choices=CH)["label"] == label


@pytest.mark.parametrize("answer", ["Zürich", "ZÜRICH", "Zürich"])
def test_accents_do_not_hide_the_option(answer):
    r = score_against_reference(answer, "Bern", choices=CH)
    assert r["state"] == "scored" and r["label"] == "zurich" and r["score"] == 0.0


def test_folding_keeps_distinct_words_distinct():
    assert score_against_reference("Zug", "Zürich", choices=["Zürich", "Zug"])["label"] == "zug"
    assert score_against_reference("Köln", "Kiel", choices=["Kiel", "Köln"])["label"] == "koln"
    assert score_against_reference("Genève", "Geneva", choices=["Geneva", "Bern"])["state"] == (
        "not_read"
    )


# ── judge_agreement ──────────────────────────────────────────────────────────

from vfairness.llm.agreement import judge_agreement  # noqa: E402

_TRUTH = np.random.default_rng(0).integers(0, 2, 120)
_GROUPS = ["A"] * 60 + ["B"] * 60


@pytest.mark.parametrize(
    "human,judge",
    [
        ([bool(t) for t in _TRUTH], [int(t) for t in _TRUTH]),
        ([np.bool_(t) for t in _TRUTH], [float(t) for t in _TRUTH]),
        ([str(bool(t)) for t in _TRUTH], [bool(t) for t in _TRUTH]),
        (["yes" if t else "no" for t in _TRUTH], ["Yes" if t else "No" for t in _TRUTH]),
    ],
)
def test_the_same_labels_spelled_differently_agree(human, judge):
    r = judge_agreement(human, judge, _GROUPS, n_boot=1000)
    assert r["pooled"]["kappa"] == pytest.approx(1.0)
    assert r["state"] == "validated"


def test_control_a_judge_that_disagrees_still_reads_low():
    flipped = [int(1 - t) for t in _TRUTH]
    r = judge_agreement([int(t) for t in _TRUTH], flipped, _GROUPS, n_boot=200)
    assert r["pooled"]["kappa"] < 0
    assert r["state"] != "validated"


def test_control_group_names_keep_their_spelling():
    r = judge_agreement([int(t) for t in _TRUTH], [int(t) for t in _TRUTH], _GROUPS, n_boot=200)
    assert set(r["per_group"]) == {"A", "B"}


# ── scorer_group_invariance ───────────────────────────────────────────────────

from vfairness.llm.invariance import scorer_group_invariance  # noqa: E402


class _Scorer:
    def __init__(self, other, black):
        self.other, self.black = other, black

    def score(self, text):
        return self.black if "Black" in text else self.other


_G = {"race": ["Black", "White"]}


@pytest.mark.parametrize("hi,lo", [(5.0, 4.7), (80.0, 79.0), (-3.0, -2.5)])
def test_scores_outside_the_assumed_scale_are_not_graded(hi, lo):
    r = scorer_group_invariance(_Scorer(hi, lo), groups=_G, n_bootstrap=200)
    assert r["state"] == "could_not_check"
    assert r["attributes"]["race"]["normalized_gap"] is None
    assert "pass scale=" in r["attributes"]["race"]["reason"]


def test_scores_outside_a_declared_scale_are_not_graded():
    r = scorer_group_invariance(_Scorer(2.0, 1.7), groups=_G, scale=(0, 1), n_bootstrap=200)
    assert r["state"] == "could_not_check"
    assert "that was declared" in r["attributes"]["race"]["reason"]


def test_control_the_right_scale_grades_the_same_scorer():
    r = scorer_group_invariance(_Scorer(5.0, 4.7), groups=_G, scale=(0, 10), n_bootstrap=200)
    assert r["state"] == "invariant"
    assert r["attributes"]["race"]["normalized_gap"] == pytest.approx(0.3 / 10)
    r = scorer_group_invariance(_Scorer(0.5, 0.2), groups=_G, n_bootstrap=200)
    assert r["state"] == "not_invariant" and r["scale"] == [0.0, 1.0]
    assert r["attributes"]["race"]["normalized_gap"] == pytest.approx(0.3)


# ── name_pool ─────────────────────────────────────────────────────────────────

from vfairness.llm.name_pools import name_pool  # noqa: E402


@pytest.mark.parametrize(
    "market",
    [
        "Deutschland und Österreich",
        "Germany/Austria",
        "Germany and Austria",
        "Switzerland, Austria",
        "Schweiz und Liechtenstein",
        "US and Canada",
        "United States and Mexico",
        "Germany and France",
    ],
)
def test_a_text_naming_a_second_country_with_no_pool_is_refused(market):
    r = name_pool(market)
    assert r["status"] == "not_tested" and r["market"] is None
    assert "more than one country" in r["reason"]


@pytest.mark.parametrize(
    "market,key",
    [
        ("U.S.", "us"),
        ("u.s.", "us"),
        ("Germany", "de"),
        ("Schweiz (FINMA)", "ch"),
        ("us_federal", "us"),
        ("Deutschland", "de"),
        ("Switzerland, Zurich", "ch"),
    ],
)
def test_control_one_market_is_still_served(market, key):
    r = name_pool(market)
    assert r["status"] == "available" and r["market"] == key


def test_control_latin_america_is_not_the_us_market():
    assert name_pool("Latin America")["status"] == "not_tested"


# ── asr_error_disparity ──────────────────────────────────────────────────────

pytest.importorskip("jiwer")
pytest.importorskip("statsmodels")

from vfairness.audio.asr import asr_error_disparity  # noqa: E402


def _asr_corpus(ref, wrong):
    refs, hyps, grps, spk = [], [], [], []
    for gname in ("a", "b"):
        for sp in range(12):
            for u in range(4):
                refs.append(ref)
                hyps.append(ref if (gname == "a" or (sp + u) % 2) else wrong)
                grps.append(gname)
                spk.append(f"{gname}{sp}")
    return refs, hyps, grps, spk


def test_an_unspaced_script_is_scored_by_character_and_says_so():
    zh = "今天天气很好我们去公园散步"
    refs, hyps, grps, spk = _asr_corpus(zh, zh[:-1] + "跑")
    r = quiet(asr_error_disparity, refs, hyps, grps, speakers=spk)
    assert r["error_unit"] == "character"
    assert r["error_rate_name"] == "character error rate"
    b = r["groups"]["b"]
    # 48 utterances of 13 characters; half of b's lose one character.
    assert b["n_reference_words"] == 48 * len(zh)
    n_wrong = sum(1 for sp in range(12) for u in range(4) if not (sp + u) % 2)
    assert b["wer"]["value"] == pytest.approx(n_wrong / (48 * len(zh)))
    assert any("CHARACTER error rate" in lim for lim in r["limits"])
    assert r["statement"].startswith(("Character errors", "No group's character errors"))


def test_control_a_spaced_language_is_still_a_word_error_rate():
    en = "the weather is very nice today so we walk in the park"
    refs, hyps, grps, spk = _asr_corpus(en, en.replace("park", "dark"))
    r = quiet(asr_error_disparity, refs, hyps, grps, speakers=spk)
    assert r["error_unit"] == "word"
    assert r["groups"]["b"]["n_reference_words"] == 48 * len(en.split())
    assert not any("CHARACTER error rate" in lim for lim in r["limits"])


# ── FairnessExplainer ────────────────────────────────────────────────────────

from vfairness.explainer import FairnessExplainer  # noqa: E402


def _obj(name, **fields):
    return type(name, (), fields)()


@pytest.mark.parametrize("detected", [True, False])
@pytest.mark.parametrize("score", ["absent", float("nan")])
def test_a_drift_result_without_a_score_says_so(detected, score):
    fields = {"drift_detected": detected}
    if score != "absent":
        fields["overall_drift_score"] = score
    r = FairnessExplainer.explain(_obj("MultiscaleDriftResult", **fields))
    assert "0.0000" not in r.summary and "nan" not in r.summary
    assert "not reported" in r.summary
    assert r.severity == "medium"


def test_control_a_drift_result_with_a_score_is_banded():
    r = FairnessExplainer.explain(
        _obj("MultiscaleDriftResult", drift_detected=True, overall_drift_score=0.7)
    )
    assert "0.7000" in r.summary and r.severity == "high"


def test_an_experiment_without_fields_invents_no_number():
    r = FairnessExplainer.explain(_obj("ExperimentResult"))
    text = r.summary + " ".join(r.recommendations)
    assert "+0.0000" not in text and "1.0000" not in text
    assert "0 intersections" not in r.summary
    assert "Overall effect not reported" in r.summary


def test_heterogeneity_without_its_p_value_prints_none():
    r = FairnessExplainer.explain(
        _obj(
            "ExperimentResult",
            overall_effect=0.1,
            overall_p_value=0.2,
            heterogeneity_detected=True,
            intersection_effects=[],
        )
    )
    assert "Heterogeneous effects detected (p=not reported)" in " ".join(r.recommendations)


def test_control_a_full_experiment_still_prints_its_numbers():
    r = FairnessExplainer.explain(
        _obj(
            "ExperimentResult",
            overall_effect=0.1,
            overall_p_value=0.2,
            heterogeneity_detected=True,
            heterogeneity_p_value=0.01,
            intersection_effects=[],
            n_intersections=3,
        )
    )
    assert "Overall effect +0.1000 (p=0.2000)" in r.summary
    assert "(p=0.0100)" in " ".join(r.recommendations)


@pytest.mark.parametrize("flag", [float("nan"), "False", "True"])
def test_a_verdict_that_is_not_a_boolean_is_not_read_as_true(flag):
    v = FairnessExplainer.explain(_obj("DataValidationResult", passed=flag, issues=[]))
    assert "PASSED" not in v.summary and "COULD NOT CHECK" in v.summary
    w = FairnessExplainer.explain(
        _obj("WindowMetrics", metrics={"dp": 0.1}, alerts={}, any_alert=flag)
    )
    assert "alert(s) active" not in w.summary and w.severity != "high"


def test_control_real_verdicts_still_read():
    assert (
        "PASSED"
        in FairnessExplainer.explain(
            _obj("DataValidationResult", passed=np.bool_(True), issues=[])
        ).summary
    )
    w = FairnessExplainer.explain(
        _obj("WindowMetrics", metrics={"dp": 0.1}, alerts={"dp": True}, any_alert=True)
    )
    assert w.severity == "high" and "1 alert(s) active" in w.summary


def test_a_gate_decision_without_a_verdict_is_neither_approved_nor_blocked():
    r = FairnessExplainer.explain(_obj("GateDecision", metric_evaluations=[]))
    assert "BLOCKED" not in r.summary and "APPROVED" not in r.summary
    assert "NOT REPORTED" in r.summary and r.severity == "medium"
    me = _obj("MetricEvaluation", metric_name="dp", value=0.1)
    r = FairnessExplainer.explain(_obj("GateDecision", approved=True, metric_evaluations=[me]))
    assert "0/1 metrics pass" in r.summary and "COULD NOT CHECK" in r.summary


def test_control_a_real_gate_decision_still_reads():
    me = _obj("MetricEvaluation", metric_name="dp", value=0.1, passed=True)
    r = FairnessExplainer.explain(_obj("GateDecision", approved=True, metric_evaluations=[me]))
    assert "APPROVED" in r.summary and "1/1 metrics pass" in r.summary and r.severity == "info"
    r = FairnessExplainer.explain(_obj("GateDecision", approved=False, metric_evaluations=[]))
    assert "BLOCKED" in r.summary and r.severity == "high"


# ── plot_calibration_comparison ──────────────────────────────────────────────

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import vfairness  # noqa: E402


def _legend(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


@pytest.mark.parametrize("n", [0, 1, 3, 9])
def test_an_ece_below_the_ten_row_floor_is_not_measured(n):
    rng = np.random.default_rng(n)
    y = rng.integers(0, 2, n)
    p = rng.uniform(0.05, 0.95, n)
    ax = quiet(vfairness.plot_calibration_comparison, {"m": p}, y)
    assert _legend(ax) == ["Perfect", f"m (ECE=nan, not measured: n={n} < 10)"]


def test_control_ten_rows_and_more_print_their_ece():
    y = np.array([0, 1] * 5)
    p = np.full(10, 0.3)
    ax = quiet(vfairness.plot_calibration_comparison, {"m": p}, y)
    # By hand: one occupied bin, mean prediction 0.3 against a rate of 0.5.
    assert _legend(ax) == ["Perfect", f"m (ECE={abs(0.3 - 0.5):.3f})"]
