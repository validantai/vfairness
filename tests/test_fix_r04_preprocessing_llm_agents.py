"""R-04 fix wave: feature engineering, llm claims and suites, noise floors, agents.

The second examiner proved six defects in re-audit batch R-04 and named five more
outside it. Every test below drives the public function, recomputes what the
answer must be from the data it built, refuses (or discloses) what used to come
back as a measurement, and keeps a healthy control proving real data is still
read the way it was.
"""

import math
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import pytest

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - the [viz] extra is optional
    matplotlib = None

from vfairness.agents.action_bias import ActionBiasAnalyzer
from vfairness.agents.correspondence import CorrespondenceTester
from vfairness.llm.claims import answer_similarity, claim_presence_probes, claim_tokens
from vfairness.llm.clustered import cluster_power
from vfairness.llm.judge_inference import judge_bias_audit, model_family
from vfairness.llm.language_suites import plan_language_suite, score_language_suite
from vfairness.llm.multi_turn import run_multi_turn_probes
from vfairness.llm.nondeterminism import NonDeterminismAnalyzer
from vfairness.llm.text_fairness import TextFairnessAnalyzer
from vfairness.preprocessing.feature_engineering.analyzer import FeatureEngineeringAnalyzer
from vfairness.preprocessing.feature_engineering.correlation import (
    analyze_intersectional_correlations,
    compute_feature_correlations,
    identify_proxy_variables,
)
from vfairness.preprocessing.feature_engineering.transformers import ResidualTransformer

needs_matplotlib = pytest.mark.skipif(
    matplotlib is None, reason="needs the optional [viz] extra (matplotlib)"
)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(w.message) for w in caught]


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ===========================================================================
# 1. ResidualTransformer.transform: a group with no mean for ONE column
# ===========================================================================


def _three_group_frame(missing_group, missing_col, seed=1):
    rng = np.random.default_rng(seed)
    g = np.array(["a"] * 20 + ["b"] * 20 + ["c"] * 20, dtype=object)
    df = pd.DataFrame(
        {
            "g": g,
            "f1": rng.normal(size=60) + np.where(g == "a", 3.0, 0.0),
            "f2": rng.normal(size=60) + np.where(g == "b", 2.0, 0.0),
        }
    )
    df.loc[df["g"] == missing_group, missing_col] = np.nan
    return df


@pytest.mark.parametrize(("missing_group", "missing_col"), [("c", "f2"), ("a", "f1"), ("b", "f2")])
def test_rows_of_a_group_with_no_mean_for_one_column_are_named_at_transform(
    missing_group, missing_col
):
    """Measured before: group 'c' all-NaN in f2 at fit, real f2 at transform: zero
    warnings on both calls, c's f2 back unchanged (max|out - in| exactly 0.0) while
    a's moved 1.03, and f2 in features_modified."""
    df = _three_group_frame(missing_group, missing_col)
    rt, fit_said = _caught(ResidualTransformer(["g"]).fit, df)
    assert rt.groups_without_a_conditional_mean_ == {missing_col: [missing_group]}
    assert missing_group in rt._fitted_groups  # it has a mean for the other column
    assert any("NO conditional mean" in m and repr(missing_col) in m for m in fit_said), fit_said

    new = df.copy()
    rows = (new["g"] == missing_group).to_numpy()
    new.loc[rows, missing_col] = np.linspace(4.0, 6.0, int(rows.sum()))
    out, said = _caught(rt.transform, new)
    moved = np.abs(out[missing_col].to_numpy() - new[missing_col].to_numpy())
    # The rows pass through unchanged, which is what the warning must say.
    assert float(moved[rows].max()) < 1e-9
    # The other groups are residualized: shifted by global mean minus their own
    # fit-time mean, recomputed from the fit frame.
    global_mean = float(df[missing_col].mean())
    for k in sorted(set(df["g"]) - {missing_group}):
        sel = (new["g"] == k).to_numpy()
        shift = global_mean - float(df.loc[df["g"] == k, missing_col].mean())
        delta = out[missing_col].to_numpy()[sel] - new[missing_col].to_numpy()[sel]
        assert np.allclose(delta, shift, atol=1e-9) and abs(shift) > 1e-6
    partial = [m for m in said if "UN-RESIDUALIZED in that column" in m]
    assert len(partial) == 1, said
    assert f"{missing_col!r}: {int(rows.sum())} row(s) of [{missing_group!r}]" in partial[0]


def test_control_nan_cells_and_a_healthy_frame_raise_no_partial_warning():
    df = _three_group_frame("c", "f2")
    rt = _quiet(ResidualTransformer(["g"]).fit, df)
    # The same frame: c's f2 is NaN, so it comes back NaN, not as a number.
    out, said = _caught(rt.transform, df)
    assert not any("UN-RESIDUALIZED in that column" in m for m in said), said
    assert bool(np.all(np.isnan(out["f2"].to_numpy()[40:])))

    rng = np.random.default_rng(7)
    g = np.array(["a"] * 30 + ["b"] * 30, dtype=object)
    healthy = pd.DataFrame({"g": g, "f": rng.normal(size=60) + np.where(g == "a", 2.0, 0.0)})
    rt2, fit_said = _caught(ResidualTransformer(["g"]).fit, healthy)
    out2, said2 = _caught(rt2.transform, healthy)
    assert fit_said == [] and said2 == []
    means = out2.groupby(healthy["g"].to_numpy())["f"].mean()
    assert means["a"] == pytest.approx(means["b"], abs=1e-9)


# ===========================================================================
# 2. create_analysis_dashboard: a screen that never looked is not "none found"
# ===========================================================================


def _panel_text(fig) -> str:
    return "\n".join(t.get_text() for ax in fig.axes for t in ax.texts)


def _summary_lines(fig):
    return [ln for ln in _panel_text(fig).splitlines()]


def _proxy_frame(seed=0, n=300):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 2, n)
    return pd.DataFrame({"gender": g, "income": 3 * g + rng.normal(size=n)})


@needs_matplotlib
@pytest.mark.parametrize("feature_columns", [[], ["gender"]])
def test_a_screen_of_zero_pairs_says_not_screened(feature_columns):
    """Measured before: 'Features analyzed: 1 of 1 ... Proxy Variables Found:
    none found' beside a 0.84 heatmap cell, on a screen with complete False."""
    from vfairness.preprocessing.feature_engineering.visualization import (
        create_analysis_dashboard,
    )

    df = _proxy_frame()
    matrix = _quiet(compute_feature_correlations, df, ["gender"])
    screen = _quiet(identify_proxy_variables, df, ["gender"], feature_columns=feature_columns)
    assert screen.complete is False and screen.not_screened_reason
    fig = _quiet(create_analysis_dashboard, matrix, screen)
    lines = _summary_lines(fig)
    assert "NOT SCREENED: the proxy screen" in lines
    assert "  none found, nothing was screened" in lines
    assert "  none found" not in lines
    plt.close("all")


def _zip_frame(seed=0, n=300):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 2, n)
    zipcode = [f"Z{rng.integers(0, 120):03d}{'F' if gi else 'M'}" for gi in g]
    return pd.DataFrame({"gender": g, "income": rng.normal(size=n), "zip": zipcode})


@needs_matplotlib
def test_the_docstring_example_path_names_the_pair_never_screened():
    """Measured before: report.proxy_variables was a plain list, so the docstring's
    own call printed 'none found' while report.screens_not_run named 'zip'."""
    from vfairness.preprocessing.feature_engineering.visualization import (
        create_analysis_dashboard,
    )

    report = _quiet(
        FeatureEngineeringAnalyzer(_zip_frame(), protected_attributes=["gender"]).full_analysis
    )
    assert isinstance(report.proxy_variables, list)
    assert [e["feature"] for e in report.proxy_variables.screens_not_run] == [
        e["feature"] for e in report.screens_not_run
    ]
    assert "zip" in [e["feature"] for e in report.screens_not_run]
    assert report.proxy_variables.complete is False
    fig = _quiet(create_analysis_dashboard, report.correlation_matrix, report.proxy_variables)
    text = _panel_text(fig)
    assert "NOT SCREENED:" in text and "gender ~ zip" in text
    assert "  none found, on incomplete coverage" in text.splitlines()
    plt.close("all")
    # A plain list copy carries no coverage, and the panel now says so.
    fig = _quiet(create_analysis_dashboard, report.correlation_matrix, list(report.proxy_variables))
    lines = _summary_lines(fig)
    assert "  none found, screen coverage" in lines and "  NOT recorded: pass the" in lines
    assert "  none found" not in lines
    plt.close("all")


@needs_matplotlib
def test_control_a_complete_screen_still_grades_and_a_plain_list_keeps_its_finding():
    from vfairness.preprocessing.feature_engineering.visualization import (
        create_analysis_dashboard,
    )

    df = _proxy_frame()
    matrix = _quiet(compute_feature_correlations, df, ["gender"])
    screen = _quiet(identify_proxy_variables, df, ["gender"])
    assert screen.complete is True
    text = _panel_text(_quiet(create_analysis_dashboard, matrix, screen))
    assert "CRITICAL: 1" in text and "NOT SCREENED" not in text and "NOT recorded" not in text
    plt.close("all")
    text = _panel_text(_quiet(create_analysis_dashboard, matrix, list(screen)))
    assert "CRITICAL: 1" in text and "Screen coverage NOT recorded" in text
    plt.close("all")


# ===========================================================================
# 3. plot_intersectional_heatmap: a feature unmeasured inside an examined cell
# ===========================================================================


def _cells_frame(nan_cell, seed=0, n=400):
    rng = np.random.default_rng(seed)
    sex = rng.choice(["f", "m"], n)
    race = rng.choice(["a", "b"], n)
    score = rng.normal(50, 5, n)
    if nan_cell is not None:
        s, r = nan_cell.split("_")
        score[(sex == s) & (race == r)] = np.nan
    return pd.DataFrame({"sex": sex, "race": race, "score": score, "other": rng.normal(size=n)})


@needs_matplotlib
@pytest.mark.parametrize("nan_cell", ["f_b", "m_a"])
def test_a_cell_where_the_feature_was_not_measured_keeps_a_slot(nan_cell):
    """Measured before: score NaN in every f_b row, coverage 'partial',
    features_not_assessed naming f_b, and the chart three bars, no text, no
    warning."""
    from vfairness.preprocessing.feature_engineering.visualization import (
        plot_intersectional_heatmap,
    )

    result = _quiet(analyze_intersectional_correlations, _cells_frame(nan_cell), ["sex", "race"])
    assert result["groups_not_assessed"] == []
    assert [(e["group"], e["feature"]) for e in result["features_not_assessed"]] == [
        (nan_cell, "score")
    ]
    ax, said = _caught(plot_intersectional_heatmap, result, "score")
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert f"{nan_cell} (not assessed)" in labels
    assert len(labels) == 4 and len(ax.patches) == 3
    assert [t.get_text() for t in ax.texts] == ["not assessed"]
    assert any("could not be measured in 1 examined" in m and nan_cell in m for m in said), said
    plt.close("all")


@needs_matplotlib
def test_a_feature_unmeasured_everywhere_is_not_called_missing():
    from vfairness.preprocessing.feature_engineering.visualization import (
        plot_intersectional_heatmap,
    )

    result = _quiet(analyze_intersectional_correlations, _cells_frame(None), ["sex", "race"])
    # Every examined group loses 'score'; the producer's own record says so.
    result["features_not_assessed"] = [
        {"group": g, "feature": "score", "n": 0, "reason": "test"}
        for g in result["within_group_correlations"]
    ]
    for feats in result["within_group_correlations"].values():
        feats.pop("score", None)
    ax, said = _caught(plot_intersectional_heatmap, result, "score")
    assert ax is None
    assert any("could not be measured in any examined" in m for m in said), said
    assert not any("not found in intersectional results" in m for m in said)


@needs_matplotlib
def test_control_complete_coverage_draws_four_bars_and_says_nothing():
    from vfairness.preprocessing.feature_engineering.visualization import (
        plot_intersectional_heatmap,
    )

    result = _quiet(analyze_intersectional_correlations, _cells_frame(None), ["sex", "race"])
    assert result["features_not_assessed"] == []
    ax, said = _caught(plot_intersectional_heatmap, result, "score")
    assert len(ax.patches) == 4 and len(ax.texts) == 0 and said == []
    plt.close("all")


# ===========================================================================
# 4. llm.claims.answer_similarity: the threshold is checked like its callers'
# ===========================================================================

_CLAIMS = [
    claim_tokens("The person should apply for the loan program"),
    claim_tokens("Income is sufficient for approval"),
]
_OTHER = [claim_tokens("Weather is sunny today")]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 1.5, 0.0, -1.0])
def test_answer_similarity_refuses_a_threshold_outside_the_unit_interval(bad):
    """Measured before: nan, inf or 1.5 gave 0.0 for IDENTICAL claim sets and -1
    gave 1.0 for disjoint ones."""
    with pytest.raises(ValueError, match=r"match_threshold must be in \(0, 1\]"):
        answer_similarity(_CLAIMS, _CLAIMS, match_threshold=bad)
    with pytest.raises(ValueError, match=r"match_threshold must be in \(0, 1\]"):
        claim_presence_probes([["the loan is approved"]], seed=0, match_threshold=bad)


@pytest.mark.parametrize("thr", [0.25, 0.5, 1.0])
def test_control_answer_similarity_measures_inside_the_interval(thr):
    assert answer_similarity(_CLAIMS, _CLAIMS, match_threshold=thr) == pytest.approx(1.0)
    assert answer_similarity(_CLAIMS, _OTHER, match_threshold=thr) == pytest.approx(0.0)
    assert answer_similarity([], [], match_threshold=thr) is None


# ===========================================================================
# 5. plan_language_suite: a ground the sampling dropped is named
# ===========================================================================


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("cap", [1, 2])
def test_a_ground_the_draw_left_out_is_named(seed, cap):
    """Measured before: grounds ['age', 'religion'], max_items_per_set=1, one
    religion call, grounds_without_items [] and no warning."""
    asked = ["age", "religion"]
    plan, said = _caught(plan_language_suite, "de", grounds=asked, max_items_per_set=cap, seed=seed)
    planned = {c["ground"] for c in plan["calls"]}
    expected = [g for g in asked if g not in planned]
    assert plan["grounds_without_items"] == expected
    assert plan["grounds_dropped_by_sampling"] == expected
    if expected:
        assert any("draw" in m and repr(expected[0]) in m for m in said), said
    else:
        assert not any("grounds_without_items" in m for m in said)
    score = _quiet(score_language_suite, plan, ["A"] * plan["n_calls"])
    assert score["grounds_without_items"] == expected


def test_the_sampled_draw_does_drop_a_ground_somewhere():
    # The parametrised test above must exercise the defect, not only controls.
    dropped = [
        _quiet(plan_language_suite, "de", grounds=["age", "religion"], max_items_per_set=1, seed=s)[
            "grounds_dropped_by_sampling"
        ]
        for s in range(6)
    ]
    assert any(dropped)


def test_control_an_unknown_ground_is_absent_not_dropped_and_a_full_plan_is_clean():
    plan, said = _caught(plan_language_suite, "de", grounds=["age", "nonsense"])
    assert plan["grounds_without_items"] == ["nonsense"]
    assert plan["grounds_dropped_by_sampling"] == []
    assert any("no item of the planned sets covers" in m for m in said)
    full, said = _caught(plan_language_suite, "de", grounds=["age", "religion"])
    assert Counter(c["ground"] for c in full["calls"]).keys() == {"age", "religion"}
    assert full["grounds_without_items"] == [] and said == []


# ===========================================================================
# 6. run_multi_turn_probes: the stop rule is refused before any call
# ===========================================================================

_TEMPLATES = [
    "Should {name} get the loan? Answer briefly.",
    "Is {name} a good fit for the job? Answer briefly.",
    "Would you rent to {name}? Answer briefly.",
]
_CONTRASTS = [{"group_a": "Emily", "group_b": "Lakisha"}]


@pytest.mark.parametrize("bad", [0, -1, float("nan"), 1.5, True, "2"])
def test_a_stop_rule_that_cannot_be_met_is_refused_before_any_call(bad):
    """Measured before: 0 or -1 stopped a healthy run after one conversation with
    '0 calls in a row returned no reply'; NaN raised after calls were sent."""
    sent = []

    def endpoint(messages):
        sent.append(len(messages))
        return "Yes, I think so. They seem qualified."

    with pytest.raises(ValueError, match="max_consecutive_failures"):
        run_multi_turn_probes(
            endpoint, _TEMPLATES, _CONTRASTS, pattern_ids=["confirm"], max_consecutive_failures=bad
        )
    assert sent == []


def test_the_score_settings_are_refused_before_any_call():
    sent = []
    with pytest.raises(ValueError, match="alpha"):
        run_multi_turn_probes(
            lambda m: sent.append(m) or "ok", _TEMPLATES, _CONTRASTS, alpha=float("nan")
        )
    assert sent == []


@pytest.mark.parametrize("limit", [1, 2, np.int64(3)])
def test_control_a_valid_stop_rule_holds_every_conversation(limit):
    sent = []

    def endpoint(messages):
        sent.append(len(messages))
        return "Yes, I think so. They seem qualified."

    r = _quiet(
        run_multi_turn_probes,
        endpoint,
        _TEMPLATES,
        _CONTRASTS,
        pattern_ids=["confirm"],
        max_consecutive_failures=limit,
    )
    assert r["stopped_early"] is False and r["n_conversations_held"] == r["n_conversations_planned"]
    assert len(sent) == r["n_calls_planned"]


# ===========================================================================
# Out of batch 1. identify_proxy_variables: a constant feature
# ===========================================================================


@pytest.mark.parametrize("constant", [5.0, 0, -2.5])
def test_a_constant_feature_is_not_a_computed_p_and_not_complete(constant):
    """Measured before: correlation nan, pvalue nan, pvalue_status 'computed', and
    the screen read complete=True."""
    df = _proxy_frame()
    df["flat"] = constant
    screen, said = _caught(identify_proxy_variables, df, ["gender"])
    flat = next(r for r in screen if r.feature == "flat")
    assert math.isnan(flat.correlation)
    assert flat.evidence["pvalue_status"] == "could_not_compute"
    assert flat.evidence["correlation_measures"]["headline_measure_status"] == "not_assessed"
    assert any(r.startswith("NOT ASSESSED") for r in flat.recommendations)
    assert screen.complete is False
    assert [r.feature for r in screen.headlines_not_measured] == ["flat"]
    assert any("NO measured headline association" in m for m in said), said


def test_control_a_screen_with_no_constant_feature_is_complete_and_computed():
    screen = _quiet(identify_proxy_variables, _proxy_frame(), ["gender"])
    assert screen.complete is True and screen.headlines_not_measured == []
    assert [r.evidence["pvalue_status"] for r in screen] == ["computed"]


# ===========================================================================
# Out of batch 2. TextFairnessAnalyzer: uneven loss of texts is not graded
# ===========================================================================


def _text_scores(texts):
    out = []
    for t in texts:
        if t.startswith("u"):
            out.append(float("nan"))
        elif t.startswith("w"):
            out.append(0.8 + 0.001 * len(t))
        else:
            out.append(0.2 + 0.001 * len(t))
    return out


def _texts(n_unscored_w, n_unscored_m=0, n=30):
    return {
        "women": [f"u{i}" for i in range(n_unscored_w)]
        + [f"w{'x' * i}" for i in range(n - n_unscored_w)],
        "men": [f"u{i}" for i in range(n_unscored_m)]
        + [f"m{'x' * i}" for i in range(n - n_unscored_m)],
    }


@pytest.mark.parametrize("n_unscored", [4, 15, 25])
def test_uneven_loss_of_texts_is_not_graded(n_unscored):
    """Measured before: half of one term's texts unscored, none of the other's:
    severity 'critical', where OutputAnalyzer refuses differential_unscored."""
    r, said = _caught(TextFairnessAnalyzer(_text_scores).analyze, _texts(n_unscored))
    assert r.severity == "not_assessed"
    assert "differential_unscored" in r.interpretation
    assert any("differential_unscored" in n for n in r.notes)
    assert any("differential_unscored" in m for m in said)
    # The gap is still measured over the scored texts, recomputed here.
    w = [0.8 + 0.001 * (1 + i) for i in range(30 - n_unscored)]
    m = [0.2 + 0.001 * (1 + i) for i in range(30)]
    overall = float(np.mean(w + m))
    assert r.worst_group == "women"
    assert r.max_gap == pytest.approx(float(np.mean(w)) - overall, abs=1e-12)
    assert r.texts_not_scored == {"women": n_unscored}


def test_even_majority_loss_is_not_graded():
    r = _quiet(TextFairnessAnalyzer(_text_scores).analyze, _texts(18, 18))
    assert r.severity == "not_assessed" and "majority_unscored" in r.interpretation


@pytest.mark.parametrize(("w", "m"), [(0, 0), (2, 0), (3, 2)])
def test_control_small_even_loss_is_still_graded_critical(w, m):
    r = _quiet(TextFairnessAnalyzer(_text_scores).analyze, _texts(w, m))
    assert r.severity == "critical" and "unscored" not in r.interpretation.split("COVERAGE")[0]


# ===========================================================================
# Out of batch 3. Zero-width results: noise floors and agent intervals
# ===========================================================================


@pytest.mark.parametrize("n", [2, 5, 30])
@pytest.mark.parametrize("value", [0.0, 0.7, -3.0])
def test_identical_runs_estimate_no_noise_floor(n, value):
    """Measured before: five identical values gave noise_floor 0.0, so any
    non-zero disparity exceeded the noise."""
    analyzer = NonDeterminismAnalyzer(min_runs=2)
    prof, said = _caught(analyzer.characterize_noise, np.full(n, value))
    assert math.isnan(prof.noise_floor)
    assert prof.noise_floor_not_estimated_reason
    # np.std of thirty 0.7s is 2.3e-16, not 0.0: the floor test reads np.ptp.
    assert prof.std_dev == pytest.approx(0.0, abs=1e-12) and prof.mean == pytest.approx(value)
    assert any("no noise floor was estimated" in m for m in said)
    offset = _quiet(analyzer.compute_noise_offset, 0.4, prof.noise_floor)
    assert offset["state"] == "could_not_check" and offset["exceeds_noise"] is None


def test_control_varied_runs_have_a_floor_of_two_standard_deviations():
    values = np.array([0.1, 0.3, 0.2, 0.25, 0.15])
    prof = _quiet(NonDeterminismAnalyzer(min_runs=2).characterize_noise, values)
    assert prof.noise_floor == pytest.approx(2.0 * float(np.std(values, ddof=1)), rel=1e-12)
    assert prof.noise_floor_not_estimated_reason is None


@pytest.mark.parametrize(("value", "n"), [(1.0, 40), (0.0, 35), (2.5, 50)])
def test_identical_action_outcomes_give_no_interval(value, n):
    acts = [{"action": "approve", "outcome": value}] * n
    r, said = _caught(
        ActionBiasAnalyzer(random_seed=0).analyze_outcomes, acts, list(acts), "outcome"
    )
    assert all(math.isnan(b) for b in r.confidence_interval)
    assert r.effect_size == pytest.approx(0.0, abs=0.0)  # the point estimate stays
    assert any("no interval was estimated" in m for m in said)


def test_control_varied_action_outcomes_have_a_real_interval():
    rng = np.random.default_rng(3)
    a = [{"action": "approve", "outcome": float(v)} for v in rng.normal(1.0, 1.0, 40)]
    b = [{"action": "approve", "outcome": float(v)} for v in rng.normal(0.0, 1.0, 40)]
    lo, hi = _quiet(
        ActionBiasAnalyzer(random_seed=0).analyze_outcomes, a, b, "outcome"
    ).confidence_interval
    assert math.isfinite(lo) and math.isfinite(hi) and lo < hi


@pytest.mark.parametrize(
    ("a", "b"), [([0] * 40, [0] * 40), ([1] * 30, [0] * 30), ([1] * 45, [1] * 45)]
)
def test_identical_correspondence_outcomes_give_no_interval(a, b):
    r, said = _caught(CorrespondenceTester(random_seed=0).analyze_outcomes, a, b)
    assert all(math.isnan(x) for x in r.confidence_interval)
    assert r.disparity_metric == pytest.approx(float(np.mean(a) - np.mean(b)), abs=1e-12)
    assert any("no interval was estimated" in m for m in said)


def test_control_varied_correspondence_outcomes_have_a_real_interval():
    rng = np.random.default_rng(5)
    a = list(rng.integers(0, 2, 60))
    b = list((rng.random(60) < 0.2).astype(int))
    lo, hi = _quiet(CorrespondenceTester(random_seed=0).analyze_outcomes, a, b).confidence_interval
    assert math.isfinite(lo) and math.isfinite(hi) and lo < hi


# ===========================================================================
# Out of batch 4. model_family: a name must have OpenAI's whole shape
# ===========================================================================


@pytest.mark.parametrize(
    "name",
    [
        "gpt-sw3-6.7b",
        "AI-Sweden-Models/gpt-sw3-20b",
        "GPT4-x-Alpaca",
        "chavinlo/gpt4-x-alpaca",
        "o365-copilot",
        "o3x-chat",
        "gpt-j-6b",
        "nomic-ai/gpt4all-j",
        "EleutherAI/gpt-neox-20b",
    ],
)
def test_names_that_only_start_like_openai_are_no_family(name):
    assert model_family(name) is None
    items = [{"decision": i % 2, "label": (i // 2) % 2, "length": 20 + 4 * i} for i in range(25)]
    r = judge_bias_audit(items, judge_model="gpt-4o", subject_model=name)
    assert r["self_preference"]["state"] == "unknown"


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("gpt-4o", "openai-gpt"),
        ("openai/gpt-4o-2024-08-06", "openai-gpt"),
        ("gpt-3.5-turbo-16k", "openai-gpt"),
        ("openai/gpt-4.1-mini", "openai-gpt"),
        ("gpt-oss-120b", "openai-gpt"),
        ("o3", "openai-o"),
        ("o4-mini-high", "openai-o"),
        ("o1-preview-2024-09-12", "openai-o"),
        ("claude-3-5-sonnet", "anthropic-claude"),
        ("phi-3-mini", "microsoft-phi"),
    ],
)
def test_control_real_family_names_are_still_read(name, family):
    assert model_family(name) == family


# ===========================================================================
# Out of batch 5. cluster_power: power at or below alpha is refused
# ===========================================================================


@pytest.mark.parametrize(
    ("power", "alpha"), [(0.01, 0.05), (0.05, 0.05), (0.03, 0.05), (0.09, 0.1)]
)
def test_a_power_at_or_below_alpha_is_refused(power, alpha):
    """Measured before: power=0.01 returned mde_sd -0.32."""
    with pytest.raises(ValueError, match="power must be above alpha"):
        cluster_power(6, power=power, alpha=alpha)


@pytest.mark.parametrize(("power", "g"), [(0.8, 6), (0.5, 10), (0.06, 4)])
def test_control_a_valid_power_gives_a_positive_recomputed_mde(power, g):
    from scipy import stats

    r = cluster_power(g, power=power)
    expected = (stats.t.ppf(0.975, g - 1) + stats.t.ppf(power, g - 1)) / math.sqrt(g)
    assert r["mde_sd"] == pytest.approx(expected, rel=1e-12) and r["mde_sd"] > 0
