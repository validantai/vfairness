"""Fix wave G2-02: what the second examiner of batch G2-02 proved, pinned.

The G2 examiner of batch G2-02 overturned sixteen grades to DEFECT OPEN, each a
value nobody measured or a refusal that refused real data: an unvalidated proxy
threshold returning "no proxies", confidence intervals judged against zero for a
ratio, report refusals the explainer graded anyway, text outcomes refused by the
fragility reading, rows never swapped counted as "did not flip", an unvalidated
neighbour count, one-group Theil decompositions, a reference threshold that
selects nobody, an absent success value read as "everyone failed", a permutation
test that never ran, a 1/2 coded event column, an unnamed factor set, an exact
fit tested as significant, a missing group's price read as parity, and an
undefined threshold published as 0.0. It also named four out-of-batch defects:
integer column names in classify_column_roles, a text higher_is_favourable read
by truthiness, n_perturbations=0 in multi_seed_adversarial_probe and an absent
LegitimateFactor column.

Every section has a healthy control proving that real data is still measured,
and expected numbers are recomputed here rather than copied from the output.
"""

from __future__ import annotations

import importlib
import json
import math
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError

TEXT_NODE = re.compile(r"<text\b[^>]*>(.*?)</text>", re.S | re.I)
TAG = re.compile(r"<[^>]+>")


def visible(svg: str) -> str:
    return " | ".join(
        TAG.sub("", raw).strip() for raw in TEXT_NODE.findall(svg) if TAG.sub("", raw).strip()
    )


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# 1. identify_proxy_features: correlation_threshold is validated
# ---------------------------------------------------------------------------


def _proxy_frame(seed: int = 11, n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "gender": rng.choice(["male", "female"], n),
            "age": rng.integers(18, 80, n),
            "income": rng.normal(50000, 10000, n),
        }
    )
    df["proxy"] = np.where(df.gender == "male", rng.normal(1, 0.3, n), rng.normal(0, 0.3, n))
    return df


@pytest.mark.parametrize("bad", [1.5, 1.0000001, float("nan"), float("inf"), -0.1, True, "0.3"])
def test_a_proxy_threshold_no_association_can_reach_is_refused(bad):
    from vfairness.evaluation.vfairness_metrics.discovery import identify_proxy_features

    with pytest.raises(ConfigurationError, match="correlation_threshold"):
        quiet(identify_proxy_features, _proxy_frame(), "gender", correlation_threshold=bad)


@pytest.mark.parametrize("seed", [11, 12])
def test_control_a_planted_proxy_is_still_found_inside_the_range(seed):
    from vfairness.evaluation.vfairness_metrics.discovery import identify_proxy_features

    df = _proxy_frame(seed)
    for thr in (0.0, 0.3, np.float32(0.5)):
        found = quiet(identify_proxy_features, df, "gender", correlation_threshold=thr)
        assert "proxy" in [p["column"] for p in found], thr
    # A bound of exactly 1 is reachable (a perfect proxy) and so not refused.
    assert quiet(identify_proxy_features, df, "gender", correlation_threshold=1.0) is not None


# ---------------------------------------------------------------------------
# 2. explain_confidence_interval: parity is 1 for a ratio; an inverted interval
# ---------------------------------------------------------------------------


def _ci(*args):
    from vfairness.evaluation.vfairness_metrics.explainer import FairExplAIner

    return FairExplAIner().explain_confidence_interval(*args)


@pytest.mark.parametrize("bounds", [(0.9, 1.1), (0.95, 1.0), (1.0, 1.3)])
def test_a_ratio_interval_containing_parity_is_not_significant(bounds):
    lo, hi = bounds
    e = _ci("demographic_parity_ratio", (lo + hi) / 2, lo, hi)
    assert "includes parity (1)" in e.evaluation
    assert "statistically significant." not in e.evaluation.replace("may not be statistically", "")
    assert "excludes" not in e.evaluation


@pytest.mark.parametrize(
    "metric, point, lo, hi",
    [
        ("demographic_parity_difference", 0.2, 0.3, 0.1),
        ("demographic_parity_ratio", 0.9, 1.2, 0.7),
        ("equalized_odds_difference", np.float32(0.1), np.float32(0.2), np.float32(-0.1)),
    ],
)
def test_an_inverted_interval_is_could_not_check(metric, point, lo, hi):
    e = _ci(metric, point, lo, hi)
    assert e.severity == "could_not_check"
    assert "COULD NOT CHECK" in e.evaluation
    assert "precise" not in e.evaluation and "significant" not in e.evaluation.split("says")[0]


def test_control_intervals_are_still_judged_against_their_parity():
    e = _ci("demographic_parity_ratio", 0.7, 0.6, 0.8)
    assert "excludes parity (1)" in e.evaluation and "is statistically significant" in e.evaluation
    e = _ci("disparate_impact", 0.7, 0.6, 0.8)
    assert "excludes parity (1)" in e.evaluation
    e = _ci("demographic_parity_difference", 0.2, 0.1, 0.3)
    assert "excludes zero" in e.evaluation and e.severity != "could_not_check"
    e = _ci("demographic_parity_difference", 0.1, -0.05, 0.2)
    assert "includes zero" in e.evaluation
    # A zero-width interval is exact: never "highly uncertain".
    e = _ci("demographic_parity_difference", 0.0, 0.0, 0.0)
    assert "very precise" in e.evaluation and "includes zero" in e.evaluation


# ---------------------------------------------------------------------------
# 3. explain_fairness_report honours the report's per-metric refusals
# 16. regression_fairness_report: an undefined threshold is None, not 0.0
# ---------------------------------------------------------------------------

SCALE_RELATIVE = ("mae_parity_difference", "rmse_parity_difference", "mean_prediction_difference")


def _regression_data(seed: int, n: int = 400):
    rng = np.random.default_rng(seed)
    g = np.array(["A", "B"] * (n // 2))
    pred = 1 + rng.normal(0, 0.5, n) + 0.3 * (g == "B")
    return rng, g, pred


def _constant_report(seed: int = 3, **kw):
    from vfairness.evaluation.vfairness_metrics.report import regression_fairness_report

    _rng, g, pred = _regression_data(seed)
    return quiet(regression_fairness_report, np.ones(len(g)), pred, g, **kw)


@pytest.mark.parametrize("seed", [3, 4])
def test_explainer_does_not_grade_what_the_report_refused(seed):
    from vfairness.evaluation.vfairness_metrics.explainer import explain_fairness_report

    rep = _constant_report(seed)
    refused = {e["metric"] for e in rep["assessment"]["not_assessable_metrics"]}
    assert set(SCALE_RELATIVE) <= refused
    ex = quiet(explain_fairness_report, rep, task_type="regression")
    for m in SCALE_RELATIVE:
        card = ex["metrics"][m]
        assert card["severity"] == "could_not_check", (m, card["evaluation"])
        assert "scale-relative threshold is undefined" in card["evaluation"]
        assert "Excellent" not in card["evaluation"]
    assert "CRITICAL" not in ex["summary"]
    assert "could be computed" not in ex["summary"]


@pytest.mark.parametrize("y_std", [0.0, float("nan"), -1.0, float("inf")])
def test_a_relative_threshold_over_a_degenerate_y_std_is_not_graded(y_std):
    from vfairness.evaluation.vfairness_metrics.explainer import FairExplAIner

    e = FairExplAIner(task_type="regression", y_std=y_std).explain_metric(
        "mae_parity_difference", 0.05
    )
    assert e.severity == "could_not_check"
    assert "no usable threshold" in e.evaluation


def test_control_a_real_y_std_and_a_healthy_report_are_still_graded():
    from vfairness.evaluation.vfairness_metrics.explainer import (
        FairExplAIner,
        explain_fairness_report,
    )
    from vfairness.evaluation.vfairness_metrics.report import regression_fairness_report

    # 0.15 * 2.0 = 0.3: a gap of 2.0 is far beyond it, a gap of 0.001 well inside.
    big = FairExplAIner(task_type="regression", y_std=2.0).explain_metric(
        "mae_parity_difference", 2.0
    )
    small = FairExplAIner(task_type="regression", y_std=2.0).explain_metric(
        "mae_parity_difference", 0.001
    )
    assert big.severity == "critical" and small.severity == "info"
    # Without any y_std the documented absolute fallback is kept.
    assert (
        FairExplAIner(task_type="regression")
        .explain_metric("mean_prediction_difference", -0.45)
        .severity
        == "critical"
    )
    rng, g, pred = _regression_data(5)
    y = pred + rng.normal(0, 1.0, len(g))
    rep = quiet(regression_fairness_report, y, pred, g)
    ex = quiet(explain_fairness_report, rep, task_type="regression")
    graded = {e["metric"] for e in rep["assessment"]["passed_metrics"]} | {
        e["metric"] for e in rep["assessment"]["failed_metrics"]
    }
    assert set(SCALE_RELATIVE) <= graded
    for m in SCALE_RELATIVE:
        assert ex["metrics"][m]["severity"] != "could_not_check"


@pytest.mark.parametrize("seed", [3, 4])
def test_an_undefined_threshold_is_published_as_null_and_drawn_as_no_data(seed):
    from vfairness.rendering.adapters import fairness_report_to_svg
    from vfairness.rendering.adapters_fairness import metrics_bar_chart_to_svg

    rep = _constant_report(seed)
    for m in SCALE_RELATIVE:
        assert m in rep["thresholds_used"] and rep["thresholds_used"][m] is None
    assert rep["thresholds_used"]["r2_parity_difference"] == pytest.approx(0.1)
    json.dumps(rep["thresholds_used"], allow_nan=False)
    bar = visible(metrics_bar_chart_to_svg(rep))
    dash = visible(fairness_report_to_svg(rep))
    assert "FAIL" not in bar and "0 of 3 checked" not in bar
    assert "UNFAIR" not in dash and "0.00" not in dash.split("THRESHOLD")[-1]
    assert "could be computed" not in rep["assessment"]["summary"]
    assert "could be graded" in rep["assessment"]["summary"]


def test_control_real_and_explicit_thresholds_are_still_used():
    from vfairness.evaluation.vfairness_metrics.report import regression_fairness_report

    rng, g, pred = _regression_data(6)
    y = pred + rng.normal(0, 1.0, len(g))
    rep = quiet(regression_fairness_report, y, pred, g)
    sd = float(np.std(y))
    assert rep["thresholds_used"]["mae_parity_difference"] == pytest.approx(0.15 * sd)
    assert rep["thresholds_used"]["mean_prediction_difference"] == pytest.approx(0.10 * sd)
    # An explicit absolute threshold over a constant target is graded, not refused.
    explicit = _constant_report(3, thresholds={"mae_parity_difference": 0.5})
    assert explicit["thresholds_used"]["mae_parity_difference"] == pytest.approx(0.5)
    graded = {e["metric"] for e in explicit["assessment"]["passed_metrics"]} | {
        e["metric"] for e in explicit["assessment"]["failed_metrics"]
    }
    assert "mae_parity_difference" in graded


# ---------------------------------------------------------------------------
# 4. finding_fragility: text outcomes are matched by value; tied rates
# ---------------------------------------------------------------------------


def _fragility_data(seed: int):
    rng = np.random.default_rng(seed)
    y = np.r_[rng.integers(0, 2, 300), (rng.random(300) < 0.3).astype(int)]
    g = np.array(["A"] * 300 + ["B"] * 300)
    return y, g


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize(
    "spell, fav",
    [("str", 1), ("str", "1"), ("float", 1), ("bool", 1), ("int", True), ("str", 1.0)],
)
def test_text_and_other_spellings_of_the_favourable_value_are_measured(seed, spell, fav):
    from vfairness.evaluation.vfairness_metrics.fragility import finding_fragility

    y, g = _fragility_data(seed)
    yy = {"str": y.astype(str), "float": y.astype(float), "bool": y.astype(bool), "int": y}[spell]
    r = finding_fragility(yy, g, favourable=fav, bound=1.0)
    assert r["status"] in ("measured", "not_a_finding"), r["reason"]
    rate = {k: float(np.mean(y[g == k] == 1)) for k in ("A", "B")}
    focal, ref = min(rate, key=rate.get), max(rate, key=rate.get)
    assert r["focal_group"] == focal and r["reference_group"] == ref
    assert r["observed"]["estimate"] == pytest.approx(rate[focal] / rate[ref], rel=1e-9)


def test_tied_rates_compare_two_groups_and_one_group_says_so():
    from vfairness.evaluation.vfairness_metrics.fragility import finding_fragility

    g = np.array(["A"] * 300 + ["B"] * 300)
    r = finding_fragility(np.ones(600), g, favourable=1, bound=0.8)
    assert "same group" not in str(r["reason"])
    assert {r["focal_group"], r["reference_group"]} == {"A", "B"}
    assert r["observed"]["estimate"] == pytest.approx(1.0)
    one = finding_fragility(
        np.r_[np.ones(300), np.zeros(300)], ["A"] * 600, favourable=1, bound=1.0
    )
    assert one["status"] == "could_not_check" and "only one group" in one["reason"]


def test_control_an_absent_favourable_value_is_still_refused():
    from vfairness.evaluation.vfairness_metrics.fragility import finding_fragility

    y, g = _fragility_data(1)
    for fav in (7, "yes", 2.0):
        r = finding_fragility(y.astype(str), g, favourable=fav, bound=1.0)
        assert r["status"] == "could_not_check" and "does not occur" in r["reason"]


# ---------------------------------------------------------------------------
# 5. counterfactual_flip: a row with no level is not a "did not flip"
# ---------------------------------------------------------------------------


def _flip_model(frame: pd.DataFrame) -> np.ndarray:
    return 1 / (1 + np.exp(-(frame["x1"].to_numpy() + 2 * (frame["grp"] == "A").to_numpy())))


@pytest.mark.parametrize("seed, share", [(0, 0.5), (1, 0.3)])
def test_rows_without_a_level_are_left_out_of_the_flip_rate(seed, share):
    from vfairness.evaluation.vfairness_metrics.individual import counterfactual_flip

    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.normal(size=600), "grp": rng.choice(["A", "B"], 600)})
    df.loc[rng.random(600) < share, "grp"] = None
    has = df["grp"].notna().to_numpy()
    # Independent recomputation on the rows that carry a level.
    x1 = df["x1"].to_numpy()
    is_a = (df["grp"] == "A").to_numpy()
    base = 1 / (1 + np.exp(-(x1 + 2 * is_a)))
    swapped = 1 / (1 + np.exp(-(x1 + 2 * (~is_a & has))))
    expected = float(np.mean((base[has] >= 0.5) != (swapped[has] >= 0.5)))
    entry = counterfactual_flip(df, ["grp"], _flip_model)["per_attribute"][0]
    assert entry["n_rows"] == int(has.sum())
    assert entry["n_no_level"] == int((~has).sum())
    assert entry["flip_rate"] == pytest.approx(expected, abs=1e-12)


def test_control_a_complete_column_is_compared_on_every_row():
    from vfairness.evaluation.vfairness_metrics.individual import counterfactual_flip

    rng = np.random.default_rng(2)
    df = pd.DataFrame({"x1": rng.normal(size=400), "grp": rng.choice(["A", "B"], 400)})
    entry = counterfactual_flip(df, ["grp"], _flip_model)["per_attribute"][0]
    assert entry["n_rows"] == 400 and entry["n_no_level"] == 0 and entry["flip_rate"] > 0.1


# ---------------------------------------------------------------------------
# 6. knn_consistency: k is a whole number of at least 1
# 7. theil_decomposition: fewer than two recorded groups is not decomposed
# ---------------------------------------------------------------------------


def _individual_frame(seed: int, n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {"x1": rng.normal(size=n), "x2": rng.normal(size=n), "grp": rng.choice(["A", "B"], n)}
    )


@pytest.mark.parametrize("k", [0, -3, 1.5, True, "10", np.float64(3.0)])
def test_a_neighbour_count_that_is_not_a_count_is_refused(k):
    from vfairness.evaluation.vfairness_metrics.individual import knn_consistency

    df = _individual_frame(0)
    with pytest.raises(ConfigurationError, match="k must be a whole number"):
        knn_consistency(df, (df.x1 > 0).astype(int).to_numpy(), ["grp"], k=k)


@pytest.mark.parametrize("seed, k", [(0, 3), (1, np.int64(5))])
def test_control_knn_consistency_is_measured_and_matches_a_brute_force_count(seed, k):
    from vfairness.evaluation.vfairness_metrics.individual import knn_consistency

    df = _individual_frame(seed)
    dec = (df.x1 + 0.3 * df.x2 > 0).astype(int).to_numpy()
    r = knn_consistency(df, dec, ["grp"], k=k)
    X = df[["x1", "x2"]].to_numpy(dtype=float)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    d = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, : int(k)]
    expected = float(np.mean((dec[nn] == dec[:, None]).mean(axis=1)))
    assert r["available"] is True and r["k"] == int(k)
    assert r["consistency"] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "column",
    [
        lambda df: None,
        lambda df: "A",
        lambda df: np.where(df.x1 > 0, "A", None),
    ],
)
def test_a_column_with_fewer_than_two_recorded_groups_is_not_decomposed(column):
    from vfairness.evaluation.vfairness_metrics.individual import theil_decomposition

    df = _individual_frame(0)
    fav = (df.x1 > 0.2).astype(int).to_numpy()
    r = theil_decomposition(df.assign(grp=column(df)), fav, ["grp"])
    assert r["available"] is False and r["reason_code"] == "no_group_comparison"
    assert r["worst"] is None and r["per_attribute"] == []
    assert "grp" in r["not_decomposed"]


def test_an_unknown_column_is_named_not_skipped():
    from vfairness.evaluation.vfairness_metrics.individual import theil_decomposition

    df = _individual_frame(1)
    fav = (df.x1 > 0).astype(int).to_numpy()
    alone = theil_decomposition(df, fav, ["nope"])
    assert alone["available"] is False and "nope" in alone["not_decomposed"]
    mixed = theil_decomposition(df, fav, ["grp", "nope"])
    assert mixed["available"] is True
    assert [r["attribute"] for r in mixed["per_attribute"]] == ["grp"]
    assert mixed["not_decomposed"] == {"nope": "not a column of the data"}


@pytest.mark.parametrize("seed", [0, 1])
def test_control_two_groups_are_decomposed_to_the_textbook_value(seed):
    from vfairness.evaluation.vfairness_metrics.individual import theil_decomposition

    df = _individual_frame(seed)
    fav = ((df.x1 + 0.8 * (df.grp == "A")) > 0.3).astype(int).to_numpy()
    r = theil_decomposition(df, fav, ["grp"])
    mu = fav.mean()
    between = sum(
        (np.mean(df.grp == k))
        * (fav[df.grp == k].mean() / mu)
        * math.log(fav[df.grp == k].mean() / mu)
        for k in ("A", "B")
    )
    row = r["per_attribute"][0]
    assert r["available"] is True
    assert row["total"] == pytest.approx(math.log(1 / mu))
    assert row["between_share"] == pytest.approx(between / math.log(1 / mu))
    assert r["not_decomposed"] == {}


# ---------------------------------------------------------------------------
# 8. alternative_model_probe: reference_threshold
# ---------------------------------------------------------------------------


def _probe_frame(seed: int, n: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B"], n)
    s = np.clip(rng.normal(0.5, 0.2, n) + 0.15 * (g == "A"), 0, 1)
    return pd.DataFrame({"g": g, "s": s, "y": (rng.random(n) < s).astype(int)})


def _probe(df, **kw):
    from vfairness.evaluation.vfairness_metrics.multiplicity import alternative_model_probe

    return quiet(
        alternative_model_probe,
        df,
        label="y",
        protected_attribute="g",
        scores="s",
        route="outputs",
        n_bootstrap=50,
        **kw,
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "0.5", None])
def test_a_reference_threshold_that_is_not_a_number_is_refused(bad):
    with pytest.raises(ConfigurationError, match="reference_threshold"):
        _probe(_probe_frame(0), reference_threshold=bad)


@pytest.mark.parametrize("thr, word", [(2.0, "nobody"), (1.01, "nobody"), (-1.0, "everybody")])
def test_a_threshold_that_selects_nobody_or_everybody_is_could_not_check(thr, word):
    r = _probe(_probe_frame(1), reference_threshold=thr)
    assert r["status"] == "could_not_check"
    assert word in r["reason"] and "need two" in r["reason"]
    assert "verdict" not in r or r.get("verdict") is None


@pytest.mark.parametrize("seed", [0, 2])
def test_control_a_usable_threshold_is_still_measured(seed):
    r = _probe(_probe_frame(seed), reference_threshold=np.float64(0.5))
    assert r["status"] == "measured"
    rates = r["reference"]["confirmation"]["group_rates"]
    assert 0 < rates["A"] < 1 and 0 < rates["B"] < 1


# ---------------------------------------------------------------------------
# 9. outcome_test: an absent declared value is refused, not counted as zero
# ---------------------------------------------------------------------------


def _outcome_data(seed: int, n: int = 3000):
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B"], n)
    sc = rng.random(n)
    dec = (sc > np.where(g == "B", 0.6, 0.5)).astype(int)
    out = (rng.random(n) < sc).astype(int)
    return dec, out, g, sc


@pytest.mark.parametrize(
    "kw", [dict(success_value=5), dict(success_value=-1), dict(selected_value=7)]
)
def test_a_declared_value_no_row_holds_is_refused(kw):
    ot = importlib.import_module("vfairness.evaluation.vfairness_metrics.outcome_test")
    dec, out, g, sc = _outcome_data(0)
    r = quiet(ot.outcome_test, dec, out, g, score=sc, **kw)
    assert r["status"] == "could_not_check"
    assert "does not occur" in r["reason"]
    assert r["comparisons"] == []


@pytest.mark.parametrize("seed", [0, 1])
def test_control_declared_values_that_occur_are_still_measured(seed):
    ot = importlib.import_module("vfairness.evaluation.vfairness_metrics.outcome_test")
    dec, out, g, sc = _outcome_data(seed)
    r = quiet(ot.outcome_test, dec, out, g, score=sc, success_value=1)
    assert r["status"] == "measured"
    info = r["attributes"]["group"]["groups"]
    for k in ("A", "B"):
        sel = (dec == 1) & (g == k)
        assert info[k]["n_success"] == int(out[sel].sum())
        assert info[k]["success_rate"]["value"] == pytest.approx(out[sel].mean())
    # A 0/1 outcome in which nobody succeeded is a real reading, not a refusal.
    none = quiet(ot.outcome_test, dec, np.zeros_like(out), g, score=sc, success_value=1)
    assert none["status"] == "measured"


# ---------------------------------------------------------------------------
# 10. distribution_distance: n_permutations and the permutation floor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -5, -2, 1.5, True, "99"])
def test_a_permutation_count_below_one_is_refused(bad):
    from vfairness.evaluation.vfairness_metrics.output_metrics import distribution_distance

    rng = np.random.default_rng(0)
    with pytest.raises(ConfigurationError, match="n_permutations"):
        distribution_distance(rng.normal(size=200), np.array(["A", "B"] * 100), n_permutations=bad)


def _six_groups(seed: int, shifted=("A",)):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=360)
    g = np.repeat(list("ABCDEF"), 60)
    for k in shifted:
        v[g == k] += 1.0
    return v, g


@pytest.mark.parametrize("seed", [1, 2])
def test_a_floor_no_lone_difference_can_pass_is_could_not_check(seed):
    from vfairness.evaluation.vfairness_metrics.output_metrics import distribution_distance

    v, g = _six_groups(seed)
    r = distribution_distance(
        v, g, reference="B", n_permutations=99, n_bootstrap=20, correction="bonferroni"
    )
    # 1 / (99 + 1) * 5 comparisons = 0.05, not below alpha 0.05.
    assert r["min_attainable_p_adjusted"] == pytest.approx(5 / 100)
    a = next(c for c in r["comparisons"] if c["group"] == "A")
    assert a["state"] == "could_not_check" and "permutation" in a["reason"]
    assert not any(c["state"] == "no_difference_shown" for c in r["comparisons"])


@pytest.mark.parametrize("seed", [1, 2])
def test_control_enough_draws_or_a_shown_difference_is_still_read(seed):
    from vfairness.evaluation.vfairness_metrics.output_metrics import distribution_distance

    v, g = _six_groups(seed)
    r = distribution_distance(
        v, g, reference="B", n_permutations=499, n_bootstrap=20, correction="bonferroni"
    )
    states = {c["group"]: c["state"] for c in r["comparisons"]}
    assert states["A"] == "distributions_differ"
    assert "could_not_check" not in states.values()
    # Every group shifted, BH at 99 draws: the shown differences stay shown.
    v2, g2 = _six_groups(seed, shifted=("A", "C", "D", "E", "F"))
    r2 = distribution_distance(
        v2, g2, reference="B", n_permutations=99, n_bootstrap=20, correction="benjamini_hochberg"
    )
    assert all(c["state"] == "distributions_differ" for c in r2["comparisons"])


# ---------------------------------------------------------------------------
# 11. survival_disparity: the event is read as 0/1 or refused
# ---------------------------------------------------------------------------


def _survival_data(seed: int):
    rng = np.random.default_rng(seed)
    g = np.array(["A"] * 100 + ["B"] * 100)
    t = rng.exponential(10, 200)
    e = rng.integers(0, 2, 200)
    return t, e, g


@pytest.mark.parametrize(
    "recode",
    [
        lambda e: e + 1,
        lambda e: np.where(e == 1, 2, np.arange(len(e)) % 2),
        lambda e: np.where(e == 1, "yes", "no"),
    ],
)
def test_an_event_column_not_coded_0_1_is_refused(recode):
    from vfairness.evaluation.vfairness_metrics.output_metrics import survival_disparity

    t, e, g = _survival_data(1)
    r = survival_disparity(t, recode(e), g, horizon=5.0)
    assert r["status"] == "could_not_check"
    assert "not a 0 or 1" in r["reason"]
    assert "groups" not in r or not r.get("groups")


def _km_at(t, e, h):
    s = 1.0
    for u in np.unique(t[(e == 1) & (t <= h)]):
        at_risk = np.sum(t >= u)
        d = np.sum((t == u) & (e == 1))
        s *= 1 - d / at_risk
    return s


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("spell", ["int", "bool", "str", "float"])
def test_control_0_1_events_in_any_spelling_are_measured_by_kaplan_meier(seed, spell):
    from vfairness.evaluation.vfairness_metrics.output_metrics import survival_disparity

    t, e, g = _survival_data(seed)
    ev = {"int": e, "bool": e.astype(bool), "str": e.astype(str), "float": e.astype(float)}[spell]
    r = survival_disparity(t, ev, g, horizon=5.0, min_events=5)
    assert r["status"] == "measured"
    for k in ("A", "B"):
        m = g == k
        assert r["groups"][k]["survival_at_horizon"]["value"] == pytest.approx(
            _km_at(t[m], e[m], 5.0), abs=1e-12
        )


# ---------------------------------------------------------------------------
# 12-14. LegitimateFactorSet, its to_dict, legitimate_factor_gap; out-of-batch
# LegitimateFactor column
# ---------------------------------------------------------------------------


def _fs(name="pay", version="1", column="exp"):
    from vfairness.evaluation.vfairness_metrics.regression import (
        LegitimateFactor,
        LegitimateFactorSet,
    )

    return LegitimateFactorSet(name, version, (LegitimateFactor(column, "law"),))


@pytest.mark.parametrize("name", [None, "", "   ", float("nan"), 5, pd.NA])
def test_a_factor_set_without_a_name_is_refused(name):
    with pytest.raises(ValueError, match="a name is required"):
        _fs(name=name)


@pytest.mark.parametrize(
    "version, shown", [(np.int64(3), 3), (np.float64(2.5), 2.5), (3, 3), ("v1", "v1")]
)
def test_a_numpy_version_is_a_version_and_to_dict_is_strict_json(version, shown):
    fs = _fs(version=version)
    out = json.loads(json.dumps(fs.to_dict(), allow_nan=False))
    assert out["version"] == shown and out["name"] == "pay"


@pytest.mark.parametrize(
    "version", [None, float("nan"), np.float32("nan"), True, np.True_, "", float("inf")]
)
def test_control_an_absent_version_is_still_refused(version):
    with pytest.raises(ValueError, match="a version is required"):
        _fs(version=version)


def test_to_dict_writes_null_for_a_nan_that_reached_the_object():
    fs = _fs()
    object.__setattr__(fs, "name", float("nan"))
    out = fs.to_dict()
    assert "name" in out and out["name"] is None
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize("column", [None, float("nan"), pd.NA, "", "  ", True])
def test_a_factor_without_a_column_is_refused_at_construction(column):
    from vfairness.evaluation.vfairness_metrics.regression import LegitimateFactor

    with pytest.raises(ValueError, match="column must be named"):
        LegitimateFactor(column, "law")


def test_control_named_factors_including_integer_names_are_accepted():
    from vfairness.evaluation.vfairness_metrics.regression import LegitimateFactor

    assert LegitimateFactor("exp", "law").column == "exp"
    assert LegitimateFactor(0, "law").column == 0
    assert LegitimateFactor(np.int64(2), "law").column == 2


def _pay_data(seed: int, n: int = 400):
    rng = np.random.default_rng(seed)
    g = np.array(["A", "B"] * (n // 2))
    data = pd.DataFrame({"exp": rng.integers(0, 30, n).astype(float)})
    return rng, g, data


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize(
    "make, log",
    [
        (lambda d: np.full(len(d), 5.0), True),
        (lambda d: np.exp(1 + 0.03 * d.exp.to_numpy()), True),
        (lambda d: 1000 + 30 * d.exp.to_numpy(), False),
        (lambda d: np.full(len(d), 1e6), False),
    ],
)
def test_an_exact_fit_is_not_tested_as_a_finding(seed, make, log):
    from vfairness.evaluation.vfairness_metrics.regression import legitimate_factor_gap

    _rng, g, data = _pay_data(seed)
    r = quiet(legitimate_factor_gap, make(data), g, _fs(), data=data, focal="B", log_outcome=log)
    assert r["status"] == "could_not_check" and r["available"] is False
    assert "fit the outcome exactly" in r["reason"]
    assert "significant" not in r and "direction" not in r
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("seed", [0, 1])
def test_control_real_pay_is_measured_with_the_ols_coefficient(seed):
    from vfairness.evaluation.vfairness_metrics.regression import legitimate_factor_gap

    rng, g, data = _pay_data(seed)
    pay = np.exp(8 + 0.03 * data.exp.to_numpy() - 0.06 * (g == "B") + rng.normal(0, 0.1, len(g)))
    r = quiet(legitimate_factor_gap, pay, g, _fs(version=np.int64(2)), data=data, focal="B")
    X = np.column_stack([np.ones(len(g)), data.exp.to_numpy(), (g == "B").astype(float)])
    beta = np.linalg.lstsq(X, np.log(pay), rcond=None)[0]
    assert r["available"] is True and r["significant"] is True
    assert r["coefficient"]["value"] == pytest.approx(beta[-1], abs=1e-9)
    assert r["factor_set"]["version"] == 2
    json.dumps(r, allow_nan=False)
    # Pay recorded to the cent is not an exact fit: measured, not refused.
    cents = np.round(np.exp(8 + 0.03 * data.exp.to_numpy()), 2)
    assert quiet(legitimate_factor_gap, cents, g, _fs(), data=data, focal="B")["available"] is True


# ---------------------------------------------------------------------------
# 15. pricing_disparity_with_ci: a group with no price is not parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1])
def test_a_group_whose_prices_are_all_missing_is_not_read_as_parity(seed):
    from vfairness.evaluation.vfairness_metrics.regression import pricing_disparity_with_ci

    rng = np.random.default_rng(seed)
    g = np.array(["A"] * 200 + ["B"] * 200)
    price = 5 + rng.normal(0, 1, 400) + 4.6 * (g == "A")
    r = quiet(
        pricing_disparity_with_ci,
        np.where(g == "B", np.nan, price),
        g,
        None,
        random_state=0,
        n_bootstrap=100,
    )
    assert not (r.point_estimate == r.point_estimate) or r.point_estimate is None
    assert r.to_dict()["point_estimate"] is None
    g3 = np.array(["A"] * 200 + ["B"] * 200 + ["C"] * 200)
    p3 = np.r_[price, rng.normal(5, 1, 200)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r3 = pricing_disparity_with_ci(
            np.where(g3 == "C", np.nan, p3), g3, None, random_state=0, n_bootstrap=100
        )
    assert r3.metadata["n_groups"] == 2
    assert r3.point_estimate == pytest.approx(abs(price[g == "A"].mean() - price[g == "B"].mean()))
    named = [str(w.message) for w in caught if "no finite price" in str(w.message)]
    assert len(named) == 1 and "'C'" in named[0]


@pytest.mark.parametrize("seed", [0, 1])
def test_control_healthy_and_partly_missing_prices_are_measured(seed):
    from vfairness.evaluation.vfairness_metrics.regression import pricing_disparity_with_ci

    rng = np.random.default_rng(seed)
    g = np.array(["A"] * 200 + ["B"] * 200)
    price = 5 + rng.normal(0, 1, 400) + 0.6 * (g == "A")
    r = quiet(pricing_disparity_with_ci, price, g, None, random_state=0, n_bootstrap=200)
    assert r.point_estimate == pytest.approx(abs(price[g == "A"].mean() - price[g == "B"].mean()))
    assert r.lower_bound <= r.point_estimate <= r.upper_bound
    holes = price.copy()
    holes[rng.random(400) < 0.1] = np.nan
    ok = np.isfinite(holes)
    r2 = quiet(pricing_disparity_with_ci, holes, g, None, random_state=0, n_bootstrap=200)
    expected = abs(holes[ok & (g == "A")].mean() - holes[ok & (g == "B")].mean())
    assert r2.point_estimate == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Out of batch: classify_column_roles with integer column names
# ---------------------------------------------------------------------------


def test_integer_column_names_are_classified_not_crashed():
    from vfairness.evaluation.vfairness_metrics.discovery import (
        classify_column_roles,
        detect_protected_attributes,
    )

    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            0: rng.choice(["m", "f"], 300),
            "age": rng.integers(18, 80, 300),
            "y": rng.integers(0, 2, 300),
            1: rng.normal(size=300),
        }
    )
    r = quiet(classify_column_roles, df, declared_protected=[0], declared_target="y")
    roles = {c["column"]: c["role"] for c in r["roles"]}
    assert roles[0] == "protected" and 1 in roles
    assert 0 in r["protected"]
    quiet(classify_column_roles, pd.DataFrame(rng.normal(size=(60, 3))))
    quiet(detect_protected_attributes, df)


def test_control_string_names_keep_their_roles():
    from vfairness.evaluation.vfairness_metrics.discovery import classify_column_roles

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"gender": rng.choice(["m", "f"], 300), "y": rng.integers(0, 2, 300)})
    r = quiet(classify_column_roles, df, declared_protected=["gender"], declared_target="y")
    roles = {c["column"]: c["role"] for c in r["roles"]}
    assert roles["gender"] == "protected" and roles["y"] == "oracle"


# ---------------------------------------------------------------------------
# Out of batch: higher_is_favourable is a truth value
# ---------------------------------------------------------------------------


def _score_data(seed: int):
    rng = np.random.default_rng(seed)
    g = np.array(["A", "B"] * 200)
    s = rng.normal(size=400) + 0.5 * (g == "A")
    y = (rng.random(400) < 1 / (1 + np.exp(-s))).astype(int)
    return s, g, y


@pytest.mark.parametrize("flag", ["False", "True", "no", None, 2, 0.5])
def test_a_direction_that_is_not_a_truth_value_is_refused(flag):
    from vfairness.evaluation.vfairness_metrics.output_metrics import scoring_rate, xauc_difference

    s, g, y = _score_data(0)
    with pytest.raises(ConfigurationError, match="higher_is_favourable must be True or False"):
        scoring_rate(s, g, higher_is_favourable=flag, n_bootstrap=20)
    with pytest.raises(ConfigurationError, match="higher_is_favourable must be True or False"):
        xauc_difference(y, s, g, higher_is_favourable=flag)


@pytest.mark.parametrize("seed", [0, 1])
def test_control_truth_values_in_every_form_set_the_direction(seed):
    from vfairness.evaluation.vfairness_metrics.output_metrics import scoring_rate, xauc_difference

    s, g, y = _score_data(seed)
    up = scoring_rate(s, g, higher_is_favourable=True, n_bootstrap=20)
    down = scoring_rate(s, g, higher_is_favourable=False, n_bootstrap=20)
    assert up["highest_group"] == "A" and down["highest_group"] == "B"
    for spelt in (np.False_, 0, 0.0):
        assert (
            scoring_rate(s, g, higher_is_favourable=spelt, n_bootstrap=20)["highest_group"] == "B"
        )
        assert xauc_difference(y, s, g, higher_is_favourable=spelt)["higher_is_favourable"] is False
    med = np.median(s)
    assert up["groups"]["A"]["scoring_rate"] == pytest.approx(np.mean(s[g == "A"] > med))


def test_the_detector_refuses_both_score_readings_for_a_text_direction():
    from vfairness.preprocessing.bias_detection.detector import BiasDetector

    rng = np.random.default_rng(14)
    n = 600
    g = np.where(rng.random(n) < 0.5, "A", "B")
    z = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(2 * z + np.where(g == "B", -0.6, 0.6))))
    df = pd.DataFrame(
        {
            "gender": g,
            "label": (rng.random(n) < p).astype(int),
            "pred": (p >= 0.5).astype(int),
            "score": p,
        }
    )

    def audit(direction):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (
                BiasDetector(
                    df,
                    ["gender"],
                    label_column="label",
                    prediction_column="pred",
                    score_column="score",
                    higher_is_favourable={"score": direction},
                )
                .full_audit(problem_type="classification")
                .output_readings
            )

    bad = audit("False")["attributes"]["gender"]
    for reading in ("xauc_difference", "scoring_rate"):
        assert bad[reading]["status"] == "could_not_check"
        assert "True or False" in bad[reading]["reason"]
    good = audit(False)["attributes"]["gender"]
    assert good["scoring_rate"]["status"] == "measured"
    assert good["scoring_rate"]["higher_is_favourable"] is False


# ---------------------------------------------------------------------------
# Out of batch: multi_seed_adversarial_probe n_perturbations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -3, 1.5, True, "200"])
def test_a_perturbation_count_below_one_is_a_named_refusal(bad):
    from vfairness.evaluation.vfairness_metrics.explanation_diagnostics import (
        multi_seed_adversarial_probe,
    )

    X = np.random.default_rng(0).normal(size=(200, 3))
    with pytest.raises(ConfigurationError, match="n_perturbations"):
        multi_seed_adversarial_probe(
            lambda x: 1 / (1 + np.exp(-np.atleast_2d(x)[:, 0])), X[0], X, n_perturbations=bad
        )


def test_control_a_real_perturbation_count_runs_the_probe():
    from vfairness.evaluation.vfairness_metrics.explanation_diagnostics import (
        multi_seed_adversarial_probe,
    )

    X = np.random.default_rng(0).normal(size=(200, 3))
    r = quiet(
        multi_seed_adversarial_probe,
        lambda x: 1 / (1 + np.exp(-np.atleast_2d(x)[:, 0])),
        X[0],
        X,
        n_perturbations=np.int64(50),
    )
    assert r.flag in (True, False) and np.isfinite(r.mean_gap)
