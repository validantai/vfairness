"""P2-06 fix wave: the fairness-metric findings the second examiner proved.

Two cross-cutting patterns, each fixed once as a shared helper and pinned over
every function that uses it:

* a significance level (and the similar settings: confidence, tolerance,
  min_improvement, data_multiple) that is NaN or out of range is refused by
  ``_statistics.validate_parameter`` / ``validate_alpha``, never turned into a
  clean verdict by ``p < nan`` being False;
* labels, classes and declared values are read one way
  (``_validation.read_as_numbers`` / ``read_binary`` / ``matches_value``):
  numeric strings and booleans are numbers, a float class matches an int class
  by value, and a column that is not 0/1 where 0/1 decisions are required is
  refused with the reason.

Then one block per audited unit, each with a healthy control, and holding pins
for the result containers whose serialisation no test held.
"""

from __future__ import annotations

import importlib
import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics import _statistics as S
from vfairness.evaluation.vfairness_metrics import individual as IND
from vfairness.evaluation.vfairness_metrics import intersectional as INTER
from vfairness.evaluation.vfairness_metrics import multiplicity as MULT
from vfairness.evaluation.vfairness_metrics import output_metrics as OM
from vfairness.evaluation.vfairness_metrics import ranking as RANK
from vfairness.evaluation.vfairness_metrics import recourse as REC
from vfairness.evaluation.vfairness_metrics import regression as REG
from vfairness.evaluation.vfairness_metrics import robustness as ROB
from vfairness.evaluation.vfairness_metrics import root_cause as RC
from vfairness.evaluation.vfairness_metrics import small_groups as SG
from vfairness.evaluation.vfairness_metrics import stratified as STR
from vfairness.evaluation.vfairness_metrics._validation import (
    matches_value,
    read_as_numbers,
    read_binary,
)
from vfairness.exceptions import ConfigurationError

# The package re-exports these two functions under their module's name, so the
# modules are taken from the import system rather than as package attributes.
DP = importlib.import_module("vfairness.evaluation.vfairness_metrics.differential_prediction")
OT = importlib.import_module("vfairness.evaluation.vfairness_metrics.outcome_test")

NAN = float("nan")

pytestmark = pytest.mark.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Shared data
# ---------------------------------------------------------------------------


def _score_frame(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    g = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
    score = rng.normal(0, 1, n) + np.where(g == "A", 0.6, 0.0)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-score))).astype(int)
    return y, score, g


def _outcome_frame(m, bar_b, seed=3):
    rng = np.random.default_rng(seed)
    g = np.array(["A"] * m + ["B"] * m)
    risk = np.concatenate([rng.beta(2, 2, m), rng.beta(2, 3, m)])
    d = (risk + rng.normal(0, 0.05, len(g)) > np.where(g == "A", 0.5, bar_b)).astype(int)
    o = (rng.uniform(size=len(g)) < risk).astype(float)
    o[d == 0] = np.nan
    return d, o, g, risk


def _pay_frame(n=1000, seed=2):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({"exp": rng.uniform(0, 30, n), "level": rng.choice(["j", "m", "s"], n)})
    grp = rng.choice(["f", "m"], n)
    pay = np.exp(
        10
        + 0.02 * data["exp"]
        + data["level"].map({"j": 0, "m": 0.2, "s": 0.4})
        - 0.07 * (grp == "f")
        + rng.normal(0, 0.1, n)
    )
    fs = REG.LegitimateFactorSet(
        "pay",
        "1",
        (
            REG.LegitimateFactor("exp", "seniority", squared=True),
            REG.LegitimateFactor("level", "job level"),
        ),
    )
    return pay.to_numpy(), grp, data, fs


def _never_selected_frame(n=4000, seed=5):
    rng = np.random.default_rng(seed)
    grp = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
    sc = np.where(grp == "B", rng.uniform(0.05, 0.45, n), rng.uniform(0.3, 1.0, n))
    lab = (rng.uniform(size=n) < np.where(grp == "B", 0.5, 0.6)).astype(int)
    return pd.DataFrame({"y": lab, "g": grp, "s": sc})


def _small_inputs():
    """Small, valid inputs for every alpha-taking function (built once)."""
    rng = np.random.default_rng(11)
    n = 240
    g = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
    y = rng.integers(0, 2, n)
    pred = rng.integers(0, 2, n)
    score = rng.uniform(0, 1, n)
    strata = rng.choice(["s1", "s2"], n)
    feat = rng.integers(0, 3, n)
    df = pd.DataFrame(
        {
            "y": y,
            "g": g,
            "s": score,
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "f1": feat,
            "f2": rng.integers(0, 3, n),
            "strat": strata,
            "pred": pred,
        }
    )
    df["total"] = df["f1"] + df["f2"]
    return {"n": n, "g": g, "y": y, "pred": pred, "score": score, "strata": strata, "df": df}


_SMALL = _small_inputs()


def _alpha_cases():
    """Every public function in evaluation/vfairness_metrics that takes ``alpha``.

    ``minimum_detectable_effect`` and ``power_warning`` are pinned apart: their
    contract for a level that is not a probability is a NaN floor and a COULD NOT
    BE ASSESSED text (pinned since B4), not an exception.
    """
    d = _SMALL
    df, g, y, pred, score = d["df"], d["g"], d["y"], d["pred"], d["score"]
    pay, grp, data, fs = _pay_frame(200)
    surv_t = np.random.default_rng(4).exponential(10, d["n"])
    surv_e = (np.random.default_rng(5).uniform(size=d["n"]) < 0.7).astype(int)

    def predict(frame):
        return (frame["x1"].to_numpy() > 0).astype(float)

    return {
        "bonferroni_correction": lambda a: S.bonferroni_correction(np.array([0.01, 0.5]), alpha=a),
        "benjamini_hochberg_correction": lambda a: S.benjamini_hochberg_correction(
            np.array([0.01, 0.5]), alpha=a
        ),
        "benjamini_yekutieli_correction": lambda a: S.benjamini_yekutieli_correction(
            np.array([0.01, 0.5]), alpha=a
        ),
        "apply_multiple_testing_correction": lambda a: S.apply_multiple_testing_correction(
            np.array([0.01, 0.5]), method="none", alpha=a
        ),
        "sequential_fairness_test": lambda a: S.sequential_fairness_test(
            y[g == "A"], y[g == "B"], alpha=a
        ),
        "detectability": lambda a: S.detectability(0.001, 1, alpha=a),
        "differential_prediction": lambda a: DP.differential_prediction(y, score, g, alpha=a),
        "feature_dif": lambda a: DP.feature_dif(df, ["f1", "f2"], "total", "g", alpha=a),
        "situation_testing": lambda a: IND.situation_testing(
            df[["x1", "x2", "g"]], pred, "g", feature_columns=["x1", "x2"], alpha=a, n_resamples=20
        ),
        "fliptest_quantile": lambda a: IND.fliptest_quantile(
            df[["x1", "x2", "g"]],
            "g",
            predict,
            model_features=["x1", "x2"],
            alpha=a,
            n_permutations=20,
        ),
        "generate_structured_findings": lambda a: INTER.generate_structured_findings(
            {"all_groups": []}, alpha=a
        ),
        "alternative_model_probe": lambda a: MULT.alternative_model_probe(
            df,
            label="y",
            protected_attribute="g",
            scores="s",
            n_bootstrap=20,
            n_thresholds=5,
            alpha=a,
        ),
        "outcome_test": lambda a: OT.outcome_test(pred, y.astype(float), g, score=score, alpha=a),
        "xauc_difference": lambda a: OM.xauc_difference(y, score, g, alpha=a),
        "distribution_distance": lambda a: OM.distribution_distance(
            score, g, n_permutations=20, n_bootstrap=20, alpha=a
        ),
        "multiclass_selection_rates": lambda a: OM.multiclass_selection_rates(
            d["df"]["f1"], g, alpha=a
        ),
        "survival_disparity": lambda a: OM.survival_disparity(
            surv_t, surv_e, g, horizon=5.0, n_bootstrap=10, alpha=a
        ),
        # The default correction routes alpha through benjamini_hochberg_correction,
        # which checks it too; under Bonferroni the function's own check is the
        # only one, so each output reading is pinned both ways.
        "xauc_difference[bonferroni]": lambda a: OM.xauc_difference(
            y, score, g, alpha=a, correction="bonferroni"
        ),
        "distribution_distance[bonferroni]": lambda a: OM.distribution_distance(
            score, g, n_permutations=20, n_bootstrap=20, alpha=a, correction="bonferroni"
        ),
        "multiclass_selection_rates[bonferroni]": lambda a: OM.multiclass_selection_rates(
            d["df"]["f1"], g, alpha=a, correction="bonferroni"
        ),
        "survival_disparity[bonferroni]": lambda a: OM.survival_disparity(
            surv_t, surv_e, g, horizon=5.0, n_bootstrap=10, alpha=a, correction="bonferroni"
        ),
        "legitimate_factor_gap": lambda a: REG.legitimate_factor_gap(
            pay, grp, fs, data=data, focal="f", alpha=a
        ),
        "comprehensive_fairness_test": lambda a: ROB.comprehensive_fairness_test(
            y, pred, g, n_permutations=50, alpha=a, random_state=0
        ),
        "stratified_disparity": lambda a: STR.stratified_disparity(
            pred, g, d["strata"], focal="B", reference="A", alpha=a
        ),
        "correct_across": lambda a: STR.correct_across([], alpha=a),
        "stratified_disparity_screen": lambda a: STR.stratified_disparity_screen(
            df, "pred", "g", ["strat"], focal="B", reference="A", alpha=a
        ),
    }


_CASES = _alpha_cases()


@pytest.mark.parametrize("bad", [NAN, float("inf"), 0.0, 1.0, -0.05, True, "0.05"])
@pytest.mark.parametrize("name", sorted(_CASES))
def test_every_alpha_taking_function_refuses_a_level_that_is_not_a_probability(name, bad):
    with pytest.raises(ConfigurationError, match="alpha"):
        _CASES[name](bad)


@pytest.mark.parametrize("name", sorted(_CASES))
def test_control_a_legal_alpha_still_runs(name):
    # Healthy control: the same small inputs at alpha=0.05 raise nothing.
    _CASES[name](0.05)


def test_the_two_floor_helpers_keep_their_could_not_assess_contract_for_a_nan_level():
    # Pinned since B4: a NaN floor and a COULD NOT BE ASSESSED text, never a value.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert math.isnan(S.minimum_detectable_effect(100, 1000, alpha=NAN))
        text = S.power_warning(50, 1000, alpha=NAN)
    assert text is not None and "COULD NOT BE ASSESSED" in text
    # Control: a legal level measures.
    assert S.minimum_detectable_effect(100, 1000, alpha=0.05) == pytest.approx(
        (1.959963984540054 + 0.8416212335729143) * math.sqrt(0.25 * (1 / 100 + 1 / 1000))
    )


def _similar_cases():
    pay, grp, data, fs = _pay_frame(200)
    df = _never_selected_frame(800)
    y, score, g = _score_frame(400)
    rd = pd.DataFrame({"x1": score, "g": g, "y": y})
    return [
        (
            "tolerance",
            lambda v: MULT.alternative_model_probe(
                df, label="y", protected_attribute="g", scores="s", tolerance=v
            ),
            [NAN, -0.01, 1.0],
        ),
        (
            "min_improvement",
            lambda v: MULT.alternative_model_probe(
                df, label="y", protected_attribute="g", scores="s", min_improvement=v
            ),
            [NAN, -0.01, float("inf")],
        ),
        (
            "confidence_level",
            lambda v: MULT.alternative_model_probe(
                df, label="y", protected_attribute="g", scores="s", confidence_level=v
            ),
            [NAN],
        ),
        (
            "data_multiple",
            lambda v: RC.disparity_root_cause(
                rd, label="y", protected_attribute="g", data_multiple=v
            ),
            [NAN, 0.5, float("inf")],
        ),
        (
            "learning_curve_exponent",
            lambda v: RC.disparity_root_cause(
                rd, label="y", protected_attribute="g", learning_curve_exponent=v
            ),
            [NAN, 0.0],
        ),
        (
            "confidence",
            lambda v: REG.legitimate_factor_gap(pay, grp, fs, data=data, focal="f", confidence=v),
            [NAN, 1.0],
        ),
        ("confidence", lambda v: DP.differential_prediction(y, score, g, confidence=v), [NAN]),
        (
            "confidence",
            lambda v: STR.stratified_disparity(
                y, g, np.where(score > 0, "a", "b"), focal="B", reference="A", confidence=v
            ),
            [NAN],
        ),
        ("confidence_level", lambda v: OM.xauc_difference(y, score, g, confidence_level=v), [NAN]),
        ("confidence_level", lambda v: OM.scoring_rate(score, g, confidence_level=v), [NAN]),
        (
            "confidence_level",
            lambda v: OM.distribution_distance(score, g, confidence_level=v),
            [NAN],
        ),
        (
            "confidence_level",
            lambda v: OM.multiclass_selection_rates(y, g, confidence_level=v),
            [NAN],
        ),
        (
            "confidence_level",
            lambda v: OM.survival_disparity(
                np.abs(score) + 0.1, y, g, horizon=1.0, confidence_level=v
            ),
            [NAN],
        ),
    ]


@pytest.mark.parametrize("case", range(len(_similar_cases())))
def test_the_similar_settings_are_refused_by_name(case):
    name, fn, bads = _similar_cases()[case]
    for bad in bads:
        with pytest.raises(ConfigurationError, match=name):
            fn(bad)


def test_the_shared_parameter_check_names_the_function_and_the_range():
    with pytest.raises(
        ConfigurationError, match=r"xauc_difference: alpha must be a finite number in \(0, 1\)"
    ):
        S.validate_alpha(NAN, fn="xauc_difference")
    with pytest.raises(ConfigurationError, match=r"tolerance must be a finite number in \[0, 1\)"):
        S.validate_parameter(1.0, "tolerance", low_inclusive=True)
    # Controls: the bounds that are allowed are allowed.
    assert S.validate_parameter(0.0, "tolerance", low_inclusive=True) == 0.0
    assert S.validate_parameter(7.5, "data_multiple", low=1.0, high=None, low_inclusive=True) == 7.5
    assert S.validate_alpha(np.float32(0.05)) == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# The shared label reading
# ---------------------------------------------------------------------------


def test_one_reading_for_labels_classes_and_declared_values():
    got = read_as_numbers(["1", "0", " 1.0 ", "yes", None, NAN, True, False, 2])
    expected = [1.0, 0.0, 1.0, NAN, NAN, NAN, 1.0, 0.0, 2.0]
    assert np.allclose(got, expected, equal_nan=True)
    nums, problem = read_binary(["1", "0", None], "y_true")
    assert problem is None and np.allclose(nums, [1.0, 0.0, NAN], equal_nan=True)
    _, problem = read_binary([0.2, 0.7, 1, 0], "y_pred")
    assert "2 of 4" in problem and "thresholded" in problem
    _, problem = read_binary(["yes", "no"], "y_true")
    assert "'yes'" in problem
    assert matches_value(np.array([0.0, 1.0, NAN, 2.0]), 1).tolist() == [False, True, False, False]
    assert matches_value(["approved", "denied"], 1).tolist() == [False, False]
    assert matches_value(["A", "B", None], "A").tolist() == [True, False, False]
    assert matches_value([True, False], 1).tolist() == [True, False]


# ---------------------------------------------------------------------------
# detect_output_type
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [[], [NAN] * 20, [None] * 20, [5] * 20, [0] * 20, ["a"] * 20, pd.Series([1.0] * 5 + [NAN] * 5)],
    ids=[
        "empty",
        "all-nan",
        "all-none",
        "constant-5",
        "constant-0",
        "one-text-level",
        "one-value-and-nan",
    ],
)
def test_nothing_or_one_value_is_not_detected_as_a_binary_decision(values):
    for problem_type in (None, "classification"):
        r = OM.detect_output_type(values, problem_type=problem_type)
        assert r["output_type"] is None, (values, problem_type, r)
        assert r["supported"] is False
        assert r["reason"]


def test_control_detect_output_type_still_routes_real_columns():
    rng = np.random.default_rng(0)
    assert OM.detect_output_type([0, 1] * 10)["output_type"] == "binary"
    assert OM.detect_output_type(["yes", "no"] * 10)["output_type"] == "binary"
    assert OM.detect_output_type(list(rng.uniform(0, 1, 50)))["output_type"] == "continuous"
    assert OM.detect_output_type(["a", "b", "c"] * 5)["output_type"] == "multiclass"
    # A declared type still decides, whatever the values.
    assert OM.detect_output_type([5] * 20, problem_type="binary")["output_type"] == "binary"


# ---------------------------------------------------------------------------
# xauc_difference
# ---------------------------------------------------------------------------


def test_xauc_reads_text_and_boolean_labels_as_the_numbers_they_spell():
    y, score, g = _score_frame()
    base = OM.xauc_difference(y, score, g)
    assert base["status"] == "measured"
    for spelled in (y.astype(str), y.astype(bool), y.astype(float), pd.Series(y).astype(object)):
        r = OM.xauc_difference(spelled, score, g)
        assert r["status"] == "measured", r.get("reason")
        assert r["comparisons"][0]["xauc_difference"] == pytest.approx(
            base["comparisons"][0]["xauc_difference"]
        )
        assert r["comparisons"][0]["state"] == base["comparisons"][0]["state"]


def test_xauc_names_a_favourable_label_that_does_not_occur():
    y, score, g = _score_frame()
    words = np.where(y == 1, "approved", "denied")
    r = OM.xauc_difference(words, score, g)
    assert r["status"] == "could_not_check"
    assert "favourable label 1 does not occur" in r["reason"]
    # Control: naming it measures the same gap as the 0/1 column.
    named = OM.xauc_difference(words, score, g, favourable_label="approved")
    assert named["comparisons"][0]["xauc_difference"] == pytest.approx(
        OM.xauc_difference(y, score, g)["comparisons"][0]["xauc_difference"]
    )


def test_xauc_finds_a_declared_reference_in_a_float_group_column():
    y, score, g = _score_frame()
    g_num = np.where(g == "A", 1.0, 0.0)
    g_num[:3] = np.nan
    r = OM.xauc_difference(y, score, g_num, reference=1)
    assert r["status"] == "measured", r.get("reason")
    assert r["reference_group"] == "1.0"


# ---------------------------------------------------------------------------
# scoring_rate
# ---------------------------------------------------------------------------


def test_scoring_rate_refuses_when_no_row_is_above_the_median():
    rng = np.random.default_rng(1)
    n = 2000
    g = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
    capped = np.where(
        g == "A",
        np.where(rng.uniform(size=n) < 0.8, 1.0, 0.3),
        np.where(rng.uniform(size=n) < 0.3, 1.0, 0.3),
    )
    for scores in (capped, np.ones(n)):
        r = OM.scoring_rate(scores, g)
        assert r["status"] == "could_not_check"
        assert "no row is scored above the sample median" in r["reason"]
        assert "highest_group" not in r and "lowest_impact_ratio_group" not in r


def test_control_scoring_rate_still_measures_against_an_independent_count():
    y, score, g = _score_frame()
    r = OM.scoring_rate(score, g, n_bootstrap=50)
    med = np.median(score)
    rate = {k: float(np.mean(score[g == k] > med)) for k in ("A", "B")}
    assert r["status"] == "measured"
    assert r["highest_group"] == max(rate, key=rate.get)
    for k in rate:
        assert r["groups"][k]["scoring_rate"] == pytest.approx(rate[k])
    assert r["lowest_impact_ratio"] == pytest.approx(min(rate.values()) / max(rate.values()))


# ---------------------------------------------------------------------------
# multiclass_selection_rates
# ---------------------------------------------------------------------------


def test_float_classes_match_declared_int_classes_by_value():
    rng = np.random.default_rng(1)
    n = 2000
    g = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
    cls = np.where(
        g == "A",
        rng.choice([0, 1, 2], n, p=[0.2, 0.3, 0.5]),
        rng.choice([0, 1, 2], n, p=[0.5, 0.3, 0.2]),
    )
    clsf = cls.astype(float)
    clsf[:5] = np.nan
    r = OM.multiclass_selection_rates(clsf, g, classes=[0, 1, 2])
    assert r["status"] == "measured"
    keep = ~np.isnan(clsf)
    for grp in ("A", "B"):
        for c in (0, 1, 2):
            expected = float(np.mean(cls[keep & (g == grp)] == c))
            assert r["rates"][grp][str(c)] == pytest.approx(expected)
    assert any(c["state"] != "no_difference_shown" for c in r["comparisons"])
    # Text classes "0"/"1"/"2" and undeclared float classes read the same.
    t = OM.multiclass_selection_rates(np.where(keep, cls.astype(str), None), g, classes=[0, 1, 2])
    u = OM.multiclass_selection_rates(clsf, g)
    assert u["classes"] == ["0", "1", "2"]
    for other in (t, u):
        for grp in ("A", "B"):
            assert other["rates"][grp] == pytest.approx(r["rates"][grp])


def test_declared_classes_that_match_no_prediction_are_refused():
    g = np.array(["A"] * 100 + ["B"] * 100)
    r = OM.multiclass_selection_rates(
        np.array(["x", "y", "z"] * 66 + ["x", "y"]), g, classes=[0, 1, 2]
    )
    assert r["status"] == "could_not_check"
    assert "no prediction is one of the declared classes" in r["reason"]


# ---------------------------------------------------------------------------
# survival_disparity
# ---------------------------------------------------------------------------


def _survival(last_b):
    rng = np.random.default_rng(1)
    nA = nB = 300
    grp = np.array(["A"] * nA + ["B"] * nB)
    tA = np.round(rng.exponential(30, nA)).clip(1, 40)
    eA = (rng.uniform(size=nA) < 0.7).astype(int)
    tB = rng.integers(1, last_b + 1, nB).astype(float)
    tB[0] = float(last_b)
    return np.concatenate([tA, tB]), np.concatenate([eA, np.ones(nB, dtype=int)]), grp, tA, eA


def _km(t, e, h):
    s = 1.0
    for u in np.unique(t[(e == 1) & (t <= h)]):
        at_risk = np.sum(t >= u)
        s *= 1.0 - np.sum((t == u) & (e == 1)) / at_risk
    return s


@pytest.mark.parametrize("last_b", [6, 12])
def test_a_group_whose_survival_reached_zero_is_measured_at_zero_and_not_tested(last_b):
    t, e, grp, tA, eA = _survival(last_b)
    r = OM.survival_disparity(t, e, grp, horizon=12.0)
    assert r["groups"]["B"]["survival_at_horizon"]["value"] == 0.0
    assert r["groups"]["A"]["survival_at_horizon"]["value"] == pytest.approx(_km(tA, eA, 12.0))
    comp = r["comparisons"][0]
    assert comp["state"] == "not_testable", comp
    assert comp["survival_difference"]["value"] == pytest.approx(_km(tA, eA, 12.0))
    assert comp["state"] != "no_difference_shown"


def test_control_a_censored_group_short_of_the_horizon_is_still_refused():
    t, e, grp, tA, eA = _survival(6)
    e = e.copy()
    e[grp == "B"] = 0
    e[np.flatnonzero(grp == "B")[:20]] = 1
    t = t.copy()
    t[np.flatnonzero(grp == "B")[-1]] = 6.0  # last row censored at 6
    r = OM.survival_disparity(t, e, grp, horizon=12.0)
    assert r["groups"]["B"]["survival_at_horizon"]["value"] is None
    assert "before the horizon" in r["groups"]["B"]["survival_at_horizon"]["reason"]


# ---------------------------------------------------------------------------
# outcome_test
# ---------------------------------------------------------------------------


def test_a_comparison_at_equal_score_that_did_not_run_is_named_not_claimed():
    d, o, g, s = _outcome_frame(400, 0.5)
    keep = np.random.default_rng(3).choice(np.flatnonzero(d == 1), 90, replace=False)
    o2 = np.full(len(o), np.nan)
    o2[keep] = o[keep]
    r = OT.outcome_test(d, o2, g, score=s)
    c = r["comparisons"][0]
    assert c["success_at_equal_score"]["state"] == "could_not_check"
    assert c["selection_at_equal_score"]["state"] == "no_gap_shown"
    assert c["bar"]["not_compared_at_equal_score"] == ["success_at_equal_score"]
    assert "Neither" not in c["bar"]["plain"]
    assert "success of the selected could not be compared" in c["bar"]["plain"]
    assert "could not be run" in r["statement"]


def test_control_outcome_test_still_names_a_planted_higher_bar():
    d, o, g, s = _outcome_frame(10000, 0.6)
    r = OT.outcome_test(d, o, g, score=s)
    c = r["comparisons"][0]
    assert c["bar"]["reading"] == "different_bar_shown"
    assert c["bar"]["higher_bar_group"] == "B"
    assert c["bar"]["not_compared_at_equal_score"] == []


# ---------------------------------------------------------------------------
# intersection_cell_counts
# ---------------------------------------------------------------------------


def _cells_frame():
    rng = np.random.default_rng(3)
    n = 600
    return pd.DataFrame(
        {
            "y": rng.integers(0, 2, n),
            "sex": rng.choice(["f", "m"], n),
            "race": rng.choice(["x", "y", "z"], n),
        }
    )


def _events(r):
    return {c["cell"]: (c["events"], c["n"]) for c in r["cells"]}


def test_a_declared_favourable_value_that_never_occurs_is_refused():
    df = _cells_frame()
    words = df.assign(y=df["y"].map({1: "approved", 0: "denied"}))
    r = SG.intersection_cell_counts(words, "y", ["sex", "race"], favourable_value=1)
    assert r["status"] == "could_not_check"
    assert "does not occur" in r["reason"] and r["cells"] == []
    # Control: naming the value that occurs counts the same events as 0/1.
    named = SG.intersection_cell_counts(words, "y", ["sex", "race"], favourable_value="approved")
    assert _events(named) == _events(SG.intersection_cell_counts(df, "y", ["sex", "race"]))


def test_text_and_boolean_outcomes_count_the_events_they_spell():
    df = _cells_frame()
    base = _events(SG.intersection_cell_counts(df, "y", ["sex", "race"]))
    expected = df.groupby("sex")["y"].sum().to_dict()
    assert base["sex=f"][0] == expected["f"] and base["sex=m"][0] == expected["m"]
    for spelled, fav in (
        (df["y"].astype(str), 1),
        (df["y"].astype(str), None),
        (df["y"].astype(bool), None),
    ):
        r = SG.intersection_cell_counts(
            df.assign(y=spelled), "y", ["sex", "race"], favourable_value=fav
        )
        assert r["status"] == "measured", r["reason"]
        assert _events(r) == base


def test_control_a_zero_one_column_with_no_event_is_measured_as_zero():
    df = _cells_frame().assign(y=0)
    r = SG.intersection_cell_counts(df, "y", ["sex", "race"], favourable_value=1)
    assert r["status"] == "measured"
    assert all(c["events"] == 0 for c in r["cells"])


# ---------------------------------------------------------------------------
# legitimate_factor_gap, LegitimateFactor, LegitimateFactorSet
# ---------------------------------------------------------------------------


def test_a_float_group_column_finds_the_declared_focal_group():
    pay, grp, data, fs = _pay_frame()
    as_text = REG.legitimate_factor_gap(pay, grp, fs, data=data, focal="f")
    g01 = (grp == "f").astype(float)
    r = REG.legitimate_factor_gap(pay, g01, fs, data=data, focal=1)
    assert r["status"] == as_text["status"] == "limit_exceeded"
    assert r["n_per_group"] == as_text["n_per_group"]
    assert r["coefficient"]["value"] == pytest.approx(as_text["coefficient"]["value"])
    g01[:3] = np.nan
    r = REG.legitimate_factor_gap(pay, g01, fs, data=data, focal=1)
    assert r["n_per_group"]["focal"] > 400


@pytest.mark.parametrize("basis", [None, NAN, 5, "", "   "])
def test_a_factor_without_a_written_basis_is_refused(basis):
    with pytest.raises(ValueError, match="written legitimacy basis"):
        REG.LegitimateFactor("exp", basis)


@pytest.mark.parametrize("version", [None, NAN, "", True])
def test_a_factor_set_without_a_version_is_refused(version):
    with pytest.raises(ValueError, match="a version is required"):
        REG.LegitimateFactorSet("pay", version, (REG.LegitimateFactor("exp", "x"),))


def test_control_a_written_basis_and_a_version_are_accepted_and_echoed():
    for version in ("2026.1", 3):
        fs = REG.LegitimateFactorSet("pay", version, (REG.LegitimateFactor("exp", "seniority"),))
        assert fs.to_dict()["version"] == version
        assert fs.to_dict()["factors"][0]["basis"] == "seniority"


# ---------------------------------------------------------------------------
# permutation tests: labels read before they are counted
# ---------------------------------------------------------------------------


def _eo_data():
    rng = np.random.default_rng(5)
    a = np.array([0] * 200 + [1] * 200)
    y = rng.integers(0, 2, 400)
    pred = np.where(a == 0, rng.uniform(size=400) < 0.8, rng.uniform(size=400) < 0.4).astype(int)
    return y, pred, a, rng


def test_text_labels_measure_the_same_equal_opportunity_test():
    y, pred, a, _ = _eo_data()
    base = ROB.permutation_test_equal_opportunity(y, pred, a, n_permutations=500, random_state=0)
    tprs = [pred[(a == k) & (y == 1)].mean() for k in (0, 1)]
    assert base.observed_statistic == pytest.approx(max(tprs) - min(tprs))
    for yt, yp in ((y.astype(str), pred), (y.astype(bool), pred.astype(str))):
        r = ROB.permutation_test_equal_opportunity(yt, yp, a, n_permutations=500, random_state=0)
        assert r.observed_statistic == pytest.approx(base.observed_statistic)
        assert r.p_value == pytest.approx(base.p_value)
        assert r.significant_at_05 is True and r.groups_omitted == ()


@pytest.mark.parametrize("which", ["probability_pred", "word_labels"])
def test_columns_that_are_not_zero_one_are_refused_never_published_as_a_gap(which):
    y, pred, a, rng = _eo_data()
    if which == "probability_pred":
        yt, yp = y, np.where(pred == 1, rng.uniform(0.5, 1, 400), rng.uniform(0, 0.5, 400))
    else:
        yt, yp = np.where(y == 1, "yes", "no"), pred
    r = ROB.permutation_test_equal_opportunity(yt, yp, a, n_permutations=200, random_state=0)
    assert math.isnan(r.observed_statistic) and math.isnan(r.p_value)
    assert r.significant_at_05 is None and r.significant_at_01 is None
    assert r.design_note.startswith("COULD NOT CHECK") and "0 or 1" in r.design_note


def test_demographic_parity_and_the_comprehensive_test_read_predictions_the_same_way():
    y, pred, a, rng = _eo_data()
    proba = np.where(pred == 1, rng.uniform(0.5, 1, 400), rng.uniform(0, 0.5, 400))
    r = ROB.permutation_test_demographic_parity(proba, a, n_permutations=200, random_state=0)
    assert r.significant_at_05 is None and "0 or 1" in r.design_note
    ok = ROB.permutation_test_demographic_parity(
        pred.astype(str), a, n_permutations=200, random_state=0
    )
    rates = [pred[a == k].mean() for k in (0, 1)]
    assert ok.observed_statistic == pytest.approx(max(rates) - min(rates))
    c = ROB.comprehensive_fairness_test(y, proba, a, n_permutations=100, random_state=0)
    assert sorted(c["not_assessable"]) == sorted(
        ["demographic_parity", "equal_opportunity", "predictive_parity"]
    )
    assert c["any_significant"] is None and c["n_tests"] == 0
    base = ROB.comprehensive_fairness_test(y, pred, a, n_permutations=100, random_state=0)
    text = ROB.comprehensive_fairness_test(
        y.astype(str), pred.astype(str), a, n_permutations=100, random_state=0
    )
    assert text["p_values"] == pytest.approx(base["p_values"]) and text["not_assessable"] == []


# ---------------------------------------------------------------------------
# alternative_model_probe: a search that never ran is not "none found"
# ---------------------------------------------------------------------------


def test_an_unorientable_reference_gap_leaves_the_search_undecided():
    df = _never_selected_frame()
    r = MULT.alternative_model_probe(
        df,
        label="y",
        protected_attribute="g",
        scores="s",
        n_bootstrap=300,
        metric="selection_rate_ratio",
    )
    assert r["verdict"] is None
    assert r["verdict"] != MULT.VERDICT_NONE
    assert "No verdict is given" in r["statement"]
    for fam in r["families"]:
        assert fam["status"] == "could_not_check" and fam["verdict"] is None
        assert "never selects group(s) B" in fam["reason"]
        assert "selection_rate_difference" in fam["reason"]
    # Control: the difference metric on the same rows finds and confirms one.
    d = MULT.alternative_model_probe(
        df,
        label="y",
        protected_attribute="g",
        scores="s",
        n_bootstrap=300,
        metric="selection_rate_difference",
    )
    assert d["verdict"] == MULT.VERDICT_FOUND


def test_a_candidate_the_confirmation_could_not_judge_leaves_the_search_undecided():
    df = _never_selected_frame()
    r = MULT.alternative_model_probe(
        df, label="y", protected_attribute="g", scores="s", n_bootstrap=5
    )
    assert r["verdict"] is None
    assert "fewer than the 10" in r["verdict_reason"]
    for fam in r["families"]:
        assert fam["least_disparate"]["confirmed"] is None
        assert fam["verdict"] is None


def test_the_retrain_route_reads_the_same_three_states():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(7)
    n = 1200
    g = np.array(["A"] * (n // 2) + ["B"] * (n // 2))
    x = rng.normal(size=n) + np.where(g == "A", 0.8, 0.0)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-x))).astype(int)
    df = pd.DataFrame({"x": x, "x2": rng.normal(size=n), "g": g, "y": y})
    kw = dict(
        label="y",
        protected_attribute="g",
        estimator=LogisticRegression(),
        n_seeds=2,
        n_resamples=2,
        feature_sets=[["x2"]],
    )
    r = MULT.alternative_model_probe(df, n_bootstrap=5, **kw)
    assert r["least_disparate"] is not None
    assert r["least_disparate"]["confirmed"] is None
    assert r["verdict"] is None and "fewer than the 10" in r["verdict_reason"]
    ok = MULT.alternative_model_probe(df, n_bootstrap=200, **kw)
    assert ok["verdict"] in (MULT.VERDICT_FOUND, MULT.VERDICT_NONE)
    assert ok["verdict_reason"] is None


# ---------------------------------------------------------------------------
# disparity_root_cause: control for the data_multiple refusal
# ---------------------------------------------------------------------------


def test_control_a_finite_data_multiple_still_decomposes():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(5)
    m = 1500
    G = np.array(["A"] * (m // 2) + ["B"] * (m // 2))
    x1, x2 = rng.normal(size=m), rng.normal(size=m)
    Y = (rng.uniform(size=m) < 1 / (1 + np.exp(-(1.5 * x1 + 0.5 * x2)))).astype(int)
    Y = np.where((G == "B") & (rng.uniform(size=m) < 0.2), 1 - Y, Y)
    D = pd.DataFrame({"x1": x1, "x2": x2, "g": G, "y": Y})
    kw = dict(
        label="y",
        protected_attribute="g",
        estimator=LogisticRegression(),
        n_seeds=1,
        n_bootstrap=100,
        flexible_estimator=LogisticRegression(C=10),
    )
    with pytest.raises(ConfigurationError, match="data_multiple"):
        RC.disparity_root_cause(D, data_multiple=NAN, **kw)
    r = RC.disparity_root_cause(D, data_multiple=4.0, **kw)
    c = r["comparisons"][0]
    assert r["status"] == "measured"
    parts = c["parts"]
    assert sum(parts[k]["value"] for k in ("variance", "model_class", "noise")) == pytest.approx(
        c["gap"]["value"]
    )


# ---------------------------------------------------------------------------
# GroupAdvantage: a field nobody supplied is not measured
# ---------------------------------------------------------------------------


def test_a_group_advantage_built_without_its_rates_does_not_report_the_best_values():
    cell = INTER.GroupAdvantage("g", 0.5, 10, 1.0, 1.0, 0.0, "info")
    d = cell.to_dict()
    for name in ("false_positive_rate", "ground_truth_rate", "prediction_delta"):
        assert d[name] is None, name
        assert d["unmeasured"][name]
    # A reason the producer gave is kept, not overwritten.
    given = INTER.GroupAdvantage(
        "g",
        0.5,
        10,
        1.0,
        1.0,
        0.0,
        "info",
        0.4,
        NAN,
        0.1,
        unmeasured={"false_positive_rate": "no actual negatives"},
    )
    assert given.unmeasured == {"false_positive_rate": "no actual negatives"}


def test_control_the_producer_still_reports_measured_cells_as_measured():
    rng = np.random.default_rng(0)
    n = 600
    attr = rng.choice(["a", "b", "c"], n)
    y = rng.integers(0, 2, n)
    p = rng.integers(0, 2, n)
    res = INTER.identify_privileged_groups(y, p, attr, min_group_size=30)
    cells = res["all_groups"]
    assert cells
    for cell in cells:
        c = cell if isinstance(cell, dict) else cell.to_dict()
        assert c["unmeasured"] == {}
        grp = c["group"]
        neg = (attr == grp) & (y == 0)
        assert c["false_positive_rate"] == pytest.approx(p[neg].mean())


# ---------------------------------------------------------------------------
# Holding pins: the containers' serialisation carries every field it is given
# ---------------------------------------------------------------------------


def test_group_advantage_to_dict_carries_the_unmeasured_ratios_and_the_grade():
    cell = INTER.GroupAdvantage(
        group="night_shift",
        positive_rate=0.37,
        size=48,
        relative_to_overall=NAN,
        relative_to_best=NAN,
        disparity_contribution=0.21,
        severity="critical",
        ground_truth_rate=0.4,
        false_positive_rate=0.12,
        prediction_delta=-0.03,
        low_n_warning=True,
        unmeasured={"relative_to_overall": "overall rate 0", "relative_to_best": "best rate 0"},
    )
    d = cell.to_dict()
    assert d["relative_to_overall"] is None and d["relative_to_best"] is None
    assert d["severity"] == "critical"
    assert d["low_n_warning"] is True
    assert d["positive_rate"] == pytest.approx(0.37)
    measured = INTER.GroupAdvantage("g", 0.2, 100, 0.8, 0.5, 0.05, "high", 0.25, 0.1, -0.05)
    md = measured.to_dict()
    assert (
        md["relative_to_overall"],
        md["relative_to_best"],
        md["severity"],
        md["low_n_warning"],
    ) == (
        pytest.approx(0.8),
        pytest.approx(0.5),
        "high",
        False,
    )


def test_ranking_result_to_dict_keeps_an_unmeasured_value_unmeasured():
    r = RANK.attention_weighted_rank_fairness(np.arange(10), ["a"] * 10)
    d = r.to_dict()
    assert d["value"] is None and d["is_fair"] is None
    hand = RANK.RankingFairnessResult("ndkl", NAN, {"a": 1.0}, None, None, 0.1).to_dict()
    assert hand["value"] is None and hand["group_attentions"] is None
    real = RANK.RankingFairnessResult("ndkl", 0.07, {"a": 0.5}, {"a": 0.4}, True, 0.1).to_dict()
    assert real["value"] == pytest.approx(0.07) and real["group_attentions"] == {"a": 0.4}


def test_recourse_to_dict_carries_its_measurements():
    rec = REC.Recourse(
        [REC.FeatureChange("income", 30.0, 45.0)], 1, 0.125, 0.83, "Raise income to 45."
    )
    d = rec.to_dict()
    assert d["n_changes"] == 1 and d["proximity"] == pytest.approx(0.125)
    assert d["prediction_after"] == pytest.approx(0.83)
    assert d["changes"] == [{"feature": "income", "from_value": 30.0, "to_value": 45.0}]
    unmeasured = REC.Recourse([], 2, NAN, NAN, "").to_dict()
    assert unmeasured["proximity"] is None and unmeasured["prediction_after"] is None
    assert unmeasured["n_changes"] == 2


def test_recourse_result_to_dict_carries_notes_counterfactuals_and_the_score():
    rec = REC.Recourse([REC.FeatureChange("income", 30.0, 45.0)], 1, 0.125, 0.83, "Raise income.")
    res = REC.RecourseResult(
        True, 0.42, 0.5, "above_threshold", [rec], 300, ["dropped 'zip': no finite value"], 300
    )
    d = res.to_dict()
    assert d["notes"] == ["dropped 'zip': no finite value"]
    assert d["counterfactuals"] == [rec.to_dict()]
    assert d["prediction_before"] == pytest.approx(0.42)
    unscored = REC.RecourseResult(None, NAN, 0.5, "above_threshold", [], 10).to_dict()
    assert unscored["prediction_before"] is None and unscored["found"] is None
    # Through the producer: a decision that already holds has no counterfactual.
    out = REC.generate_recourse(
        lambda X: (np.asarray(X)[:, 0] > 0.5).astype(float),
        np.array([0.9, 0.1]),
        np.random.default_rng(0).uniform(0, 1, (200, 2)),
        n_candidates=200,
    )
    od = out.to_dict()
    assert od["prediction_before"] == pytest.approx(1.0)
    assert len(od["counterfactuals"]) == len(out.counterfactuals)
    assert od["notes"] == list(out.notes)


def test_contingency_result_to_dict_keeps_could_not_check_fields_unflattened():
    r = ROB.contingency_test(np.ones(50, dtype=int), np.array([0] * 25 + [1] * 25))
    d = r.to_dict()
    assert d["odds_ratio"] is None and d["cramers_v"] is None
    assert d["p_value"] is None and d["statistic"] is None
    real = ROB.ContingencyTestResult(
        "chi_square",
        7.5,
        0.006,
        np.array([[10, 20], [30, 5]]),
        np.ones((2, 2)),
        True,
        0.083,
        0.34,
        1,
    ).to_dict()
    assert real["odds_ratio"] == pytest.approx(0.083) and real["cramers_v"] == pytest.approx(0.34)
    assert real["p_value"] == pytest.approx(0.006) and real["statistic"] == pytest.approx(7.5)


def test_permutation_result_to_dict_keeps_an_unmeasured_statistic_unmeasured():
    r = ROB.permutation_test_equal_opportunity(
        np.zeros(40, dtype=int),
        np.ones(40, dtype=int),
        np.array([0, 1] * 20),
        n_permutations=50,
        random_state=0,
    )
    assert r.to_dict()["observed_statistic"] is None
    real = ROB.PermutationTestResult(
        0.31, 0.01, np.array([0.1, 0.2]), 2, True, False, "positive"
    ).to_dict()
    assert real["observed_statistic"] == pytest.approx(0.31)


def test_sensitivity_result_to_dict_carries_the_draw_count():
    r = ROB.SensitivityResult(
        0.2, np.array([0.21, 0.19]), 0.2, 0.01, 0.01, True, 0.95, "label_noise", 37, 3
    )
    d = r.to_dict()
    assert d["n_iterations_run"] == 37 and d["n_unmeasurable"] == 3


def test_subgroup_audit_result_to_dict_carries_the_flagged_list_and_the_dropped_rows():
    r = ROB.SubgroupAuditResult(
        subgroup_metrics={"a|x": {"n": 80}},
        flagged_subgroups=[("a|x", 0.31)],
        worst_subgroup="a|x",
        worst_disparity=0.31,
        gerrymandering_detected=True,
        n_subgroups_analyzed=4,
        n_subgroups_flagged=1,
        n_rows_missing_prediction=4,
    )
    d = r.to_dict()
    assert d["flagged_subgroups"] == [("a|x", 0.31)]
    assert d["n_rows_missing_prediction"] == 4
    json.dumps(d)
