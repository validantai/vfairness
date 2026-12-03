"""P2-05 fix wave: the fairness-metric findings the second examiner proved.

One block per audited unit, each with a healthy control that shows real data is
still measured, and holding pins for the result containers whose serialisation
no test held. Expected values are recomputed independently (numpy least squares,
scipy distributions, the textbook formulas), never copied from the output.

The JSON rule taken for the whole package: a to_dict writes null for an
unmeasured number (the key kept), the object keeps NaN. Where a container's
to_dict is not yet on that rule, its pin accepts NaN or None and refuses only a
number standing in for a measurement nobody made.
"""

from __future__ import annotations

import importlib
import json
import math
import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.exceptions import ConfigurationError

SE = importlib.import_module("vfairness.evaluation.vfairness_metrics._stats_engine")
DP = importlib.import_module("vfairness.evaluation.vfairness_metrics.differential_prediction")
CL = importlib.import_module("vfairness.evaluation.vfairness_metrics.classification")
DEC = importlib.import_module("vfairness.evaluation.vfairness_metrics.decomposition")
DISC = importlib.import_module("vfairness.evaluation.vfairness_metrics.discovery")
ED = importlib.import_module("vfairness.evaluation.vfairness_metrics.explanation_diagnostics")
FR = importlib.import_module("vfairness.evaluation.vfairness_metrics.fragility")
IND = importlib.import_module("vfairness.evaluation.vfairness_metrics.individual")
INT = importlib.import_module("vfairness.evaluation.vfairness_metrics.integrations")
AN = importlib.import_module("vfairness.evaluation.vfairness_metrics.analyzer")
AT = importlib.import_module("vfairness.evaluation.vfairness_metrics.attribution")
CF = importlib.import_module("vfairness.evaluation.vfairness_metrics.counterfactual_metric")
FD = importlib.import_module("vfairness.evaluation.vfairness_metrics.fairness_decomposition")
EX = importlib.import_module("vfairness.evaluation.vfairness_metrics.explainer")

NAN = float("nan")

pytestmark = pytest.mark.filterwarnings("ignore")


def _unmeasured(v) -> bool:
    """None or NaN: the two spellings of 'not measured'."""
    return v is None or (isinstance(v, float) and math.isnan(v))


def _strict(obj) -> str:
    return json.dumps(obj, allow_nan=False)


def _ssr(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return float(r @ r)


# ---------------------------------------------------------------------------
# _stats_engine.fit: an outcome that never varies is refused
# ---------------------------------------------------------------------------

_RNG = np.random.default_rng(0)
_S = _RNG.normal(size=400)
_B = np.r_[np.zeros(200), np.ones(200)]
_X0 = np.column_stack([np.ones(400), _S])
_X1 = np.column_stack([_X0, _B])


@pytest.mark.parametrize("level", [0.3, 50000.0, 0.0, -7.25])
def test_a_constant_outcome_is_refused_by_the_fit_at_any_scale(level):
    f = SE.fit(np.full(400, level), _X1, ["c", "x", "b"], SE.LINEAR)
    assert f.converged is False
    assert "one value" in f.reason
    assert f.wald("b")["pvalue"] is None
    assert np.isnan(f.rsquared)


def test_a_constant_binary_outcome_is_refused_by_the_logistic_fit():
    f = SE.fit(np.ones(400), _X1, ["c", "x", "b"], SE.LOGISTIC)
    assert f.converged is False and "one value" in f.reason


def test_control_a_varying_outcome_is_still_fitted():
    y = 0.5 * _S + 0.8 * _B + _RNG.normal(size=400)
    f = SE.fit(y, _X1, ["c", "x", "b"], SE.LINEAR)
    assert f.converged is True and f.reason is None
    beta, *_ = np.linalg.lstsq(_X1, y, rcond=None)
    assert f.params == pytest.approx(beta, rel=1e-9)
    assert 0.0 < f.rsquared < 1.0


# ---------------------------------------------------------------------------
# _stats_engine.compare: scale-aware residual floor, and the F test held
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_an_exact_fit_leaves_no_f_test_to_read_at_any_scale(scale):
    # A varying outcome that the big model reproduces exactly: its residual is
    # float rounding, and the F test must not be read from it.
    y = scale * (1.0 + 2.0 * _B)
    small = SE.fit(y, _X0, ["c", "x"], SE.LINEAR)
    big = SE.fit(y, _X1, ["c", "x", "b"], SE.LINEAR)
    # Since the G2 audit (2026-12-01) fit itself refuses the exact fit, so its
    # Wald values are never read either; compare carries that reason.
    assert small.converged and not big.converged
    out = SE.compare(big, small)
    assert out["statistic"] is None and out["pvalue"] is None
    assert "reproduce the outcome exactly" in out["reason"]


def test_compare_reads_the_f_test_with_its_numerator_df_and_the_f_distribution():
    rng = np.random.default_rng(11)
    n = 400
    s = rng.normal(size=n)
    b1 = rng.normal(size=n)
    b2 = rng.normal(size=n)
    y = 0.4 * s + 0.08 * b1 + 0.08 * b2 + rng.normal(size=n)
    Xs = np.column_stack([np.ones(n), s])
    Xb = np.column_stack([Xs, b1, b2])
    small = SE.fit(y, Xs, ["c", "s"], SE.LINEAR)
    big = SE.fit(y, Xb, ["c", "s", "b1", "b2"], SE.LINEAR)
    out = SE.compare(big, small)
    ssr_s, ssr_b = _ssr(y, Xs), _ssr(y, Xb)
    ddf, rdf = 2, n - 4
    F = ((ssr_s - ssr_b) / ddf) / (ssr_b / rdf)
    assert out["test"] == "F"
    assert out["df"] == [ddf, float(rdf)]
    assert out["statistic"] == pytest.approx(F, rel=1e-8)
    assert out["pvalue"] == pytest.approx(float(stats.f.sf(F, ddf, rdf)), rel=1e-8)
    # The two readings the sabotage would substitute differ materially here.
    assert abs(float(stats.chi2.sf(F, ddf)) - out["pvalue"]) > 0.01


def test_compare_reads_the_likelihood_ratio_for_a_logistic_pair():
    rng = np.random.default_rng(12)
    n = 800
    s = rng.normal(size=n)
    b = rng.integers(0, 2, n).astype(float)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.7 * s + 0.6 * b)))).astype(float)
    Xs = np.column_stack([np.ones(n), s])
    Xb = np.column_stack([Xs, b])
    small = SE.fit(y, Xs, ["c", "s"], SE.LOGISTIC)
    big = SE.fit(y, Xb, ["c", "s", "b"], SE.LOGISTIC)
    out = SE.compare(big, small)
    lr = 2.0 * (big.llf - small.llf)
    assert out["statistic"] == pytest.approx(lr, rel=1e-9)
    assert out["pvalue"] == pytest.approx(float(stats.chi2.sf(lr, 1)), rel=1e-9)


# ---------------------------------------------------------------------------
# _stats_engine.nagelkerke: the refusal held
# ---------------------------------------------------------------------------


def _likelihood_fit(converged, llf, llnull, nobs=400):
    return SE.Fit(
        family=SE.LOGISTIC,
        names=["c"],
        params=np.array([0.0]),
        bse=np.array([1.0]),
        llf=llf,
        nobs=nobs,
        df_model=1,
        converged=converged,
        llnull=llnull,
    )


def test_nagelkerke_refuses_an_unconverged_fit_whose_likelihoods_are_finite():
    # A separated fit: finite llf and llnull, converged False. Its pseudo R
    # squared would be a number from coefficients that are not estimates.
    assert math.isnan(SE.nagelkerke(_likelihood_fit(False, -5.7e-07, -276.65)))
    assert math.isnan(SE.nagelkerke(_likelihood_fit(False, -241.9, -276.65)))


def test_nagelkerke_refuses_a_non_finite_null_or_model_likelihood():
    assert math.isnan(SE.nagelkerke(_likelihood_fit(True, -200.0, NAN)))
    assert math.isnan(SE.nagelkerke(_likelihood_fit(True, NAN, -276.65)))


def test_control_nagelkerke_of_a_converged_fit_is_the_textbook_value():
    llf, llnull, n = -200.0, -276.65, 400
    cox = 1 - math.exp(2 * (llnull - llf) / n)
    ceiling = 1 - math.exp(2 * llnull / n)
    assert SE.nagelkerke(_likelihood_fit(True, llf, llnull, n)) == pytest.approx(cox / ceiling)


# ---------------------------------------------------------------------------
# differential_prediction and feature_dif
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level,n", [(5.0, 400), (50000.0, 3000)])
def test_differential_prediction_refuses_an_outcome_that_never_varies(level, n):
    rng = np.random.default_rng(1)
    g = ["A"] * (n // 2) + ["B"] * (n - n // 2)
    r = DP.differential_prediction(np.full(n, level), rng.normal(size=n), g)
    assert r["available"] is False
    assert r["status"] == DP.COULD_NOT_CHECK
    assert "one value" in r["reason"]
    assert "tests" not in r and "groups" not in r


def test_control_differential_prediction_still_finds_a_shifted_intercept():
    rng = np.random.default_rng(2)
    n = 2000
    g = np.array(["A"] * 1000 + ["B"] * 1000)
    s = rng.normal(size=n)
    eta = 1.0 * s + np.where(g == "B", 0.8, 0.0)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(int)
    r = DP.differential_prediction(y, s, g, reference="A", score_transform="none")
    assert r["available"] is True and r["status"] == DP.FOUND
    assert r["groups"]["B"]["prediction_direction"] == "under_predicted"
    assert r["groups"]["B"]["intercept_difference"]["value"] == pytest.approx(0.8, abs=0.35)


@pytest.mark.parametrize("fn", ["differential_prediction", "feature_dif"])
def test_a_nan_alpha_is_refused_by_both_dif_tests(fn):
    # Closed on the integration branch by the P2-06 shared level check; held here.
    rng = np.random.default_rng(3)
    if fn == "differential_prediction":
        call = lambda: DP.differential_prediction(  # noqa: E731
            rng.normal(size=100), rng.normal(size=100), ["A", "B"] * 50, alpha=NAN
        )
    else:
        df = pd.DataFrame({"g": ["A", "B"] * 50, "m": rng.normal(size=100), "f": [0, 1] * 50})
        call = lambda: DP.feature_dif(df, ["f"], "m", "g", alpha=NAN)  # noqa: E731
    with pytest.raises(ConfigurationError):
        call()


def _dif_frame():
    rng = np.random.default_rng(4)
    n = 3000
    g = np.array(["A"] * 1494 + ["B"] * 1494 + [None] * 12, dtype=object)
    crit = rng.normal(size=n)
    const = np.full(n, 3.3)
    const[-12:] = np.arange(12)  # 12 distinct values overall, so it is read as linear
    shifted = crit + np.where(g == "B", 1.0, 0.0) + rng.normal(size=n)
    return pd.DataFrame({"g": g, "crit": crit, "c": const, "f": shifted})


def test_feature_dif_refuses_a_feature_constant_over_the_rows_read_and_still_finds_a_real_one():
    r = DP.feature_dif(_dif_frame(), ["c", "f"], "crit", "g", reference="A")
    by = {row["feature"]: row for row in r["features"]}
    assert by["c"]["status"] == DP.COULD_NOT_CHECK
    assert "one value" in by["c"]["reason"]
    assert "tests" not in by["c"]
    # Control on the same call: the shifted feature is measured and found.
    assert by["f"]["status"] == DP.FOUND and by["f"]["model"] == SE.LINEAR
    assert r["status"] == DP.FOUND and r["family_size"] == 1


# ---------------------------------------------------------------------------
# selection_rate_disparity_matrix
# ---------------------------------------------------------------------------

_SEL_RNG = np.random.default_rng(5)
_SEL = (_SEL_RNG.uniform(size=200) < np.r_[np.full(100, 0.44), np.full(100, 0.18)]).astype(int)
_GRP = ["A"] * 100 + ["B"] * 100


@pytest.mark.parametrize(
    "coded",
    [np.where(_SEL == 1, 2, 1), np.where(_SEL == 1, 1, -1), np.where(_SEL == 1, 1, 2)],
    ids=["1-2", "-1-1", "1-2-majority-1"],
)
def test_two_codes_that_are_not_zero_one_are_refused_not_read_as_everyone_selected(coded):
    with pytest.raises(ValueError, match="which one means"):
        CL.selection_rate_disparity_matrix(coded, _GRP)


@pytest.mark.parametrize("level", [NAN, 1.5, 0.0, 95, True, "0.95"])
def test_a_confidence_level_outside_zero_one_is_refused(level):
    with pytest.raises(ConfigurationError):
        CL.selection_rate_disparity_matrix(_SEL, _GRP, confidence_level=level)


def test_control_zero_one_predictions_are_measured_as_before():
    r = CL.selection_rate_disparity_matrix(_SEL, _GRP)
    ra, rb = _SEL[:100].mean(), _SEL[100:].mean()
    assert r["rates"]["A"]["rate"] == pytest.approx(ra)
    assert r["rates"]["B"]["rate"] == pytest.approx(rb)
    assert r["min_ratio"] == pytest.approx(min(ra, rb) / max(ra, rb))
    assert r["max_difference"] == pytest.approx(abs(ra - rb))
    # Wilson at 99% is wider than at 95%, recomputed by hand for A.
    z = stats.norm.ppf(0.995)
    n, p = 100, ra
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = (z / d) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    r99 = CL.selection_rate_disparity_matrix(_SEL, _GRP, confidence_level=0.99)
    # The function's own normal quantile is a rational approximation, so the
    # bounds agree with scipy's to about 1e-4.
    assert r99["rates"]["A"]["ci_low"] == pytest.approx(c - m, abs=1e-4)
    assert r99["rates"]["A"]["ci_high"] == pytest.approx(c + m, abs=1e-4)


def test_two_scores_inside_zero_one_select_the_higher_even_when_the_lower_is_the_majority():
    # 0.1 is the more frequent score, so its median is 0.1 and the median cut
    # selected everybody; the higher score is the selected one.
    scores = np.where(_SEL == 1, 0.9, 0.1)
    r = CL.selection_rate_disparity_matrix(scores, _GRP)
    ra, rb = _SEL[:100].mean(), _SEL[100:].mean()
    assert r["rates"]["A"]["rate"] == pytest.approx(ra)
    assert r["rates"]["B"]["rate"] == pytest.approx(rb)
    assert r["min_ratio"] == pytest.approx(min(ra, rb) / max(ra, rb))


# ---------------------------------------------------------------------------
# disparity_decomposition
# ---------------------------------------------------------------------------


def _kitagawa_frame(shared: bool):
    rng = np.random.default_rng(6)
    g = ["F"] * 200 + ["C"] * 200
    dept = ["a", "b"] * 100 + (["a", "b"] if shared else ["c", "d"]) * 100
    y = np.r_[rng.uniform(size=200) < 0.7, rng.uniform(size=200) < 0.3].astype(float)
    return y, g, dept


def test_kitagawa_with_no_shared_cell_decomposes_nothing_and_says_so():
    y, g, dept = _kitagawa_frame(shared=False)
    r = DEC.disparity_decomposition(
        y, g, {"dept": dept}, focal="F", comparison="C", method="kitagawa", n_bootstrap=99
    )
    assert r["available"] is False and r["status"] == "could_not_check"
    assert r["cells_common"] == 0
    assert "no cell" in r["reason"]
    for part in ("gap", "explained", "unexplained", "explained_share"):
        assert part not in r


def test_kitagawa_point_parts_are_nan_not_zero_when_no_cell_is_shared():
    codes = np.r_[np.zeros(5, int), np.ones(5, int)]
    is_f = np.r_[np.ones(5, bool), np.zeros(5, bool)]
    out = DEC._kitagawa(np.r_[np.ones(5), np.zeros(5)], codes, is_f, 2)
    assert math.isnan(out["explained"]) and math.isnan(out["unexplained"])


def test_control_kitagawa_with_shared_cells_sums_to_the_gap():
    y, g, dept = _kitagawa_frame(shared=True)
    r = DEC.disparity_decomposition(
        y, g, {"dept": dept}, focal="F", comparison="C", method="kitagawa", n_bootstrap=99
    )
    assert r["available"] is True and r["cells_common"] == 2
    gap = y[:200].mean() - y[200:].mean()
    assert r["gap"]["value"] == pytest.approx(gap)
    assert r["explained"]["value"] + r["unexplained"]["value"] == pytest.approx(gap)


def _oaxaca_frame():
    rng = np.random.default_rng(7)
    g = np.array(["F"] * 200 + ["C"] * 200)
    x = (g == "F").astype(float)
    return g, x, x + rng.normal(size=400), rng


@pytest.mark.parametrize(
    "transform,kw",
    [
        (lambda x: x, {}),
        (lambda x: 5 * x + 3, {}),
        (lambda x: x, {"reference": "comparison"}),
        (lambda x: x, {"reference": "focal"}),
        (lambda x: x, {"three_fold": True}),
        (lambda x: np.where(x == 1, "yes", "no"), {}),
    ],
    ids=["pooled", "rescaled", "comparison", "focal", "three_fold", "categorical"],
)
def test_oaxaca_refuses_a_factor_that_is_the_group_under_another_name(transform, kw):
    g, x, y, _ = _oaxaca_frame()
    r = DEC.disparity_decomposition(
        y, g, {"x": transform(x)}, focal="F", comparison="C", n_bootstrap=99, **kw
    )
    assert r["available"] is False and r["status"] == "could_not_check"
    assert "collinear" in r["reason"] and "'x'" in r["reason"]
    assert "explained_share" not in r


def test_control_oaxaca_with_a_factor_that_carries_half_the_gap_is_measured():
    g, x, _, rng = _oaxaca_frame()
    z = 0.5 * x + rng.normal(scale=0.5, size=400)
    y = z + 0.5 * x + rng.normal(scale=0.3, size=400)
    r = DEC.disparity_decomposition(y, g, {"z": z}, focal="F", comparison="C", n_bootstrap=199)
    assert r["available"] is True
    # Independent pooled two-fold: the mean difference of z priced at the
    # pooled coefficient of a regression of y on z and the group indicator.
    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(400), z, x]), y, rcond=None)
    explained = (z[x == 1].mean() - z[x == 0].mean()) * beta[1]
    gap = y[x == 1].mean() - y[x == 0].mean()
    assert r["explained"]["value"] == pytest.approx(explained, rel=1e-9)
    assert r["explained_share"]["value"] == pytest.approx(explained / gap, rel=1e-9)


# ---------------------------------------------------------------------------
# classify_column_roles
# ---------------------------------------------------------------------------


def _roles_frame():
    rng = np.random.default_rng(8)
    n = 400
    return pd.DataFrame(
        {
            "gender": rng.choice(["male", "female"], n),
            "age": rng.integers(18, 70, n),
            "salary": rng.normal(5e4, 1e4, n),
            "hired": rng.integers(0, 2, n),
            "score": rng.uniform(size=n),
        }
    )


@pytest.mark.parametrize(
    "other,inferred", [("declared_target", "oracle"), ("declared_prediction", "model_output")]
)
def test_a_protected_column_also_declared_target_or_output_is_disclosed(other, inferred):
    df = _roles_frame()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = DISC.classify_column_roles(df, declared_protected=["gender"], **{other: "gender"})
    assert "gender" not in r["protected"]
    hit = [m for m in r["mismatches"] if m["column"] == "gender"]
    assert len(hit) == 1
    assert hit[0]["declared"] == "protected" and hit[0]["inferred"] == inferred
    assert any(s.startswith("gender: declared as BOTH a protected") for s in r["not_assessable"])
    assert any("gender" in str(w.message) and "BOTH" in str(w.message) for w in caught)
    assert r["refuse"] is False


def test_control_separate_declarations_raise_no_collision():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = DISC.classify_column_roles(
            _roles_frame(), declared_protected=["gender"], declared_target="hired"
        )
    assert "gender" in r["protected"]
    assert not [m for m in r["mismatches"] if m["column"] == "gender"]
    assert not any("BOTH" in str(w.message) for w in caught)


@pytest.mark.parametrize("bad", [NAN, float("inf"), -0.1, 1.5, True, "0.3"])
def test_a_protected_confidence_that_is_not_a_probability_is_refused(bad):
    with pytest.raises(ConfigurationError, match="min_protected_confidence"):
        DISC.classify_column_roles(_roles_frame(), min_protected_confidence=bad)
    with pytest.raises(ConfigurationError, match="min_confidence"):
        DISC.detect_protected_attributes(_roles_frame(), min_confidence=bad)


def test_control_default_confidence_still_detects_gender():
    r = DISC.classify_column_roles(_roles_frame())
    assert "gender" in r["protected"]
    assert DISC.classify_column_roles(_roles_frame(), min_protected_confidence=0.0)["protected"]


# ---------------------------------------------------------------------------
# multi_seed_adversarial_probe and AdversarialProbeResult
# ---------------------------------------------------------------------------

_BG_RNG = np.random.default_rng(9)
_BG0 = _BG_RNG.normal(size=400)
_BG = np.column_stack([_BG0, _BG0 + _BG_RNG.normal(scale=0.05, size=400)])
_X = _BG[0]


def _scaffolded(Z):
    Z = np.asarray(Z)
    return np.where(np.abs(Z[:, 1] - Z[:, 0]) < 0.2, 0.1, 0.9)


@pytest.mark.parametrize("level", [0.3, 0.5, 1e6, -2.5])
def test_a_constant_model_is_clean_at_threshold_zero_whatever_its_constant(level):
    res = ED.multi_seed_adversarial_probe(lambda Z: np.full(len(Z), level), _X, _BG, threshold=0.0)
    assert res.flag is False
    assert res.mean_gap == 0.0 and res.fired_fraction == 0.0


def test_control_a_scaffolded_model_fires_at_zero_and_at_the_default_threshold():
    for threshold in (0.0, 0.3):
        res = ED.multi_seed_adversarial_probe(_scaffolded, _X, _BG, threshold=threshold)
        assert res.flag is True and res.fired_fraction == 1.0
        assert res.mean_gap > 0.5


@pytest.mark.parametrize("n_seeds", [1, 0, -5, True, 2.5, "8"])
def test_fewer_than_two_seeds_have_no_agreement_and_are_refused(n_seeds):
    with pytest.raises(ConfigurationError, match="n_seeds"):
        ED.multi_seed_adversarial_probe(_scaffolded, _X, _BG, n_seeds=n_seeds)


def test_control_two_seeds_run():
    res = ED.multi_seed_adversarial_probe(_scaffolded, _X, _BG, n_seeds=2)
    assert res.flag is True and res.confidence == 1.0


def test_the_refusal_record_keeps_its_confidence_unmeasured():
    res = ED.multi_seed_adversarial_probe(_scaffolded, _X, _BG, threshold=NAN)
    assert res.flag is None
    assert math.isnan(res.confidence)
    assert math.isnan(res.mean_gap) and math.isnan(res.fired_fraction)
    assert res.not_run_because


# ---------------------------------------------------------------------------
# finding_fragility
# ---------------------------------------------------------------------------


def test_no_favourable_outcome_in_either_group_is_a_ratio_of_zero_over_zero():
    y = np.r_[np.zeros(600), np.ones(50)]
    g = ["A"] * 300 + ["B"] * 300 + ["C"] * 50
    r = FR.finding_fragility(y, g, favourable=1, bound=0.8, focal="A", reference="B")
    assert r["status"] == "could_not_check"
    assert "0/0" in r["reason"]
    assert r["observed"]["estimate"] is None and r["observed"]["interval"] is None
    _strict(r)


def test_control_the_difference_metric_reads_the_same_rows():
    y = np.r_[np.zeros(600), np.ones(50)]
    g = ["A"] * 300 + ["B"] * 300 + ["C"] * 50
    r = FR.finding_fragility(
        y, g, favourable=1, bound=0.0, metric="selection_rate_difference", focal="A", reference="B"
    )
    assert r["status"] == "not_a_finding"
    assert r["observed"]["estimate"] == 0.0
    lo, hi = r["observed"]["interval"]
    assert math.isfinite(lo) and math.isfinite(hi) and lo < 0 < hi


def _fragility_frame(missing_b=0, all_missing_c=False):
    rng = np.random.default_rng(10)
    y = np.r_[rng.uniform(size=300) < 0.2, rng.uniform(size=300) < 0.5].astype(object)
    g = ["A"] * 300 + ["B"] * 300
    if missing_b:
        y[300 : 300 + missing_b] = None
    if all_missing_c:
        y = np.r_[y, np.full(200, None, dtype=object)]
        g = g + ["C"] * 200
    return y, g


def test_missing_outcomes_are_counted_per_group_and_named_in_the_limits():
    y, g = _fragility_frame(missing_b=120, all_missing_c=True)
    r = FR.finding_fragility(y, g, favourable=True, bound=0.8)
    assert r["status"] == "measured"
    assert r["observed"]["reference"]["n"] == 180
    assert r["n_rows_dropped"] == {"no_outcome": 320, "no_group": 0}
    assert r["missing_outcomes_by_group"] == {"B": 120, "C": 200}
    assert any("group B: 120" in line for line in r["limits"])


def test_control_no_missing_outcome_reports_zero_counts():
    y, g = _fragility_frame()
    r = FR.finding_fragility(y, g, favourable=True, bound=0.8)
    assert r["status"] == "measured"
    assert r["n_rows_dropped"] == {"no_outcome": 0, "no_group": 0}
    assert r["missing_outcomes_by_group"] == {}
    assert len(r["limits"]) == 2


# ---------------------------------------------------------------------------
# counterfactual_flip
# ---------------------------------------------------------------------------

_I_RNG = np.random.default_rng(13)
_IDF = pd.DataFrame(
    {
        "x1": _I_RNG.normal(size=600),
        "x2": _I_RNG.normal(size=600),
        "grp": _I_RNG.choice(["A", "B"], 600),
    }
)


def _model(frame):
    return 1 / (1 + np.exp(-(frame["x1"].to_numpy() + 2 * (frame["grp"].to_numpy() == "A"))))


def _swapped(df):
    out = df.copy()
    out["grp"] = np.where(df["grp"] == "A", "B", "A")
    return out


@pytest.mark.parametrize("bad", [NAN, float("inf"), 0.0, 1.0, True, "0.5"])
def test_counterfactual_flip_refuses_a_threshold_that_is_not_a_probability(bad):
    with pytest.raises(ConfigurationError, match="threshold"):
        IND.counterfactual_flip(_IDF, ["grp"], _model, threshold=bad)


@pytest.mark.parametrize("binary", [False, True])
def test_a_missing_score_is_neither_a_flip_nor_a_non_flip(binary):
    def model(frame):
        p = _model(frame)
        if binary:
            p = (p >= 0.5).astype(float)
        p[:100] = np.nan
        return p

    entry = IND.counterfactual_flip(_IDF, ["grp"], model)["per_attribute"][0]
    base = (_model(_IDF) >= 0.5)[100:]
    flipped = (_model(_swapped(_IDF)) >= 0.5)[100:]
    assert entry["n_rows"] == 500 and entry["n_unscored"] == 100
    assert entry["flip_rate"] == pytest.approx(float(np.mean(base != flipped)))
    assert math.isfinite(entry["mean_abs_delta"])


def test_a_missing_score_is_left_out_of_the_level_scan_too():
    df = _IDF.copy()
    df["grp"] = np.random.default_rng(14).choice(["A", "B", "C"], 600)

    def model(frame):
        p = _model(frame)
        p[:50] = np.nan
        return p

    entry = IND.counterfactual_flip(df, ["grp"], model)["per_attribute"][0]
    decs = []
    for lev in ("A", "B", "C"):
        f = df.copy()
        f["grp"] = lev
        decs.append((_model(f) >= 0.5)[50:])
    expected = float(np.mean((np.vstack(decs) != decs[0]).any(axis=0)))
    assert entry["n_rows"] == 550 and entry["n_unscored"] == 50
    assert entry["flip_rate"] == pytest.approx(expected)


def test_control_flip_rates_of_a_model_that_ignores_the_attribute_and_one_that_uses_it():
    ignore = IND.counterfactual_flip(_IDF, ["grp"], lambda f: 1 / (1 + np.exp(-f["x1"].to_numpy())))
    assert ignore["per_attribute"][0]["flip_rate"] == 0.0
    uses = IND.counterfactual_flip(_IDF, ["grp"], _model)["per_attribute"][0]
    expected = float(np.mean((_model(_IDF) >= 0.5) != (_model(_swapped(_IDF)) >= 0.5)))
    assert uses["flip_rate"] == pytest.approx(expected) and uses["n_unscored"] == 0


# ---------------------------------------------------------------------------
# fliptest_quantile
# ---------------------------------------------------------------------------


def _flip_frame(groups, m, seed=15):
    rng = np.random.default_rng(seed)
    g = rng.choice(groups, m)
    x1 = rng.normal(size=m) - np.where(g != "A", 1.0, 0.0)
    return pd.DataFrame({"x1": x1, "grp": g})


def _flip(df, **kw):
    return IND.fliptest_quantile(
        df,
        "grp",
        lambda f: 1 / (1 + np.exp(-2 * f["x1"].to_numpy())),
        reference_group="A",
        model_features=["x1"],
        max_rows=len(df),
        **kw,
    )


def test_six_groups_at_default_permutations_cannot_reach_significance_and_say_so():
    r = _flip(_flip_frame(list("ABCDEF"), 1500))
    assert r["min_attainable_p_adjusted"] == pytest.approx(5 / 100)
    assert r["reading"] == "could_not_check"
    for row in r["comparisons"]:
        assert row["reading"] == "could_not_check"
        assert row["n_positive"] > 50 and row["n_negative"] == 0
        assert "at least 100 permutations" in row["reason"]


def test_control_six_groups_with_enough_permutations_are_read():
    r = _flip(_flip_frame(list("ABCDEF"), 1500), n_permutations=199)
    assert r["min_attainable_p_adjusted"] == pytest.approx(5 / 200)
    assert r["reading"] == "counterparts_favoured"
    assert all(row["reading"] == "counterparts_favoured" for row in r["comparisons"])


@pytest.mark.parametrize("n_permutations", [0, 9])
def test_too_few_permutations_for_one_comparison_is_not_a_clean_reading(n_permutations):
    r = _flip(_flip_frame(list("AB"), 600), n_permutations=n_permutations)
    assert r["reading"] == "could_not_check"
    assert r["comparisons"][0]["reading"] == "could_not_check"


def test_control_two_groups_at_defaults_are_read():
    r = _flip(_flip_frame(list("AB"), 600))
    assert r["reading"] == "counterparts_favoured"
    assert r["min_attainable_p_adjusted"] == pytest.approx(0.01)


@pytest.mark.parametrize("bad", [NAN, 0.0, 1.0, True])
def test_fliptest_refuses_a_threshold_that_is_not_a_probability(bad):
    with pytest.raises(ConfigurationError, match="threshold"):
        _flip(_flip_frame(list("AB"), 600), threshold=bad)


# ---------------------------------------------------------------------------
# knn_consistency
# ---------------------------------------------------------------------------

_DEC = (_IDF["x1"] > 0).astype(float).to_numpy()


def test_rows_with_no_decision_are_left_out_and_counted():
    d = _DEC.copy()
    d[:200] = np.nan
    r = IND.knn_consistency(_IDF, d, ["grp"])
    direct = IND.knn_consistency(_IDF.iloc[200:], _DEC[200:], ["grp"])
    assert r["n_dropped"] == 200 and r["n_rows"] == 400 and r["n_evaluated"] == 400
    assert r["consistency"] == pytest.approx(direct["consistency"])
    assert r["consistency"] > 0.85


def test_probability_scores_are_refused_not_read_as_zero_agreement():
    r = IND.knn_consistency(_IDF, _model(_IDF), ["grp"])
    assert r["available"] is False and r["reason_code"] == IND.NOT_DECISIONS


def test_a_group_under_the_floor_is_named_with_its_count():
    df = _IDF.copy()
    df.loc[:2, "grp"] = "C"
    r = IND.knn_consistency(df, _DEC, ["grp"])
    assert "C" not in r["per_group"]["grp"]
    assert r["groups_not_shown"] == {"grp": {"C": 3}}


def test_knn_refuses_decisions_that_are_not_one_per_row():
    with pytest.raises(ValueError, match="aligned"):
        IND.knn_consistency(_IDF.iloc[:300], _DEC, ["grp"])


def test_control_knn_on_complete_decisions_matches_a_hand_count():
    r = IND.knn_consistency(_IDF, _DEC, ["grp"], k=5)
    X = _IDF[["x1", "x2"]].to_numpy()
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    nn = np.argsort(d2, axis=1, kind="stable")[:, :5]
    expected = float((_DEC[nn] == _DEC[:, None]).mean())
    assert r["n_dropped"] == 0 and r["groups_not_shown"] == {}
    assert r["consistency"] == pytest.approx(expected, abs=0.01)


# ---------------------------------------------------------------------------
# situation_testing
# ---------------------------------------------------------------------------

_SDEC = ((_IDF["x1"] + 1.0 * (_IDF["grp"] == "A")) > 0.5).astype(int).to_numpy()


def _st(decisions, df=_IDF, **kw):
    return IND.situation_testing(
        df, decisions, "grp", reference_group="A", feature_columns=["x1", "x2"], **kw
    )


@pytest.mark.parametrize("coded", [_SDEC + 1, _model(_IDF)], ids=["1-2", "probabilities"])
def test_decisions_that_are_not_zero_one_are_refused(coded):
    r = _st(coded)
    assert r["available"] is False and r["reason_code"] == IND.NOT_DECISIONS
    assert "not a 0 or 1" in r["reason"]


@pytest.mark.parametrize("bad", [NAN, 0.0, 1.5, True])
def test_situation_testing_refuses_a_t_that_is_not_a_rate_gap(bad):
    with pytest.raises(ConfigurationError, match="t must"):
        _st(_SDEC, t=bad)


def test_situation_testing_refuses_decisions_that_are_not_one_per_row():
    with pytest.raises(ValueError, match="aligned"):
        _st(_SDEC, df=_IDF.iloc[:400])


def test_control_zero_one_decisions_read_the_planted_disadvantage():
    r = _st(_SDEC)
    assert r["available"] is True and r["reading"] == "worse_than_similar_reference"
    # The caller recoding 1/2 to 0/1 gets the same reading.
    assert _st((_SDEC + 1) - 1)["reading"] == "worse_than_similar_reference"


# ---------------------------------------------------------------------------
# theil_decomposition
# ---------------------------------------------------------------------------

_FAV = ((_IDF["x1"] > 0) | (_IDF["grp"] == "A")).astype(int).to_numpy()


def _theil_share(y, g):
    mu = y.mean()
    total = math.log(1 / mu)
    between = 0.0
    for lab in np.unique(g):
        m = g == lab
        mu_g = y[m].mean()
        if mu_g > 0:
            between += (m.sum() / len(y)) * (mu_g / mu) * math.log(mu_g / mu)
    return between / total


@pytest.mark.parametrize("coded", [_FAV + 1, _model(_IDF)], ids=["1-2", "probabilities"])
def test_theil_refuses_outcomes_that_are_not_zero_one(coded):
    r = IND.theil_decomposition(_IDF, coded, ["grp"])
    assert r["available"] is False and r["reason_code"] == IND.NOT_DECISIONS
    assert r["worst"] is None and r["per_attribute"] == []


def test_one_missing_outcome_is_left_out_not_a_refusal_with_a_false_reason():
    f = _FAV.astype(float)
    f[0] = np.nan
    r = IND.theil_decomposition(_IDF, f, ["grp"])
    assert r["available"] is True and r["n_dropped"] == 1
    g = _IDF["grp"].to_numpy()[1:]
    assert r["worst"]["between_share"] == pytest.approx(_theil_share(_FAV[1:], g))


def test_everyone_favoured_has_no_inequality_to_split():
    r = IND.theil_decomposition(_IDF, np.ones(600), ["grp"])
    assert r["available"] is False
    assert r["reason_code"] == IND.NO_UNFAVOURABLE_OUTCOMES
    assert r["worst"] is None


def test_theil_refuses_outcomes_that_are_not_one_per_row():
    with pytest.raises(ValueError, match="aligned"):
        IND.theil_decomposition(_IDF.iloc[:300], _FAV, ["grp"])


def test_control_theil_between_share_is_the_textbook_value():
    r = IND.theil_decomposition(_IDF, _FAV, ["grp"])
    assert r["available"] is True and r["n_dropped"] == 0
    assert r["worst"]["between_share"] == pytest.approx(_theil_share(_FAV, _IDF["grp"].to_numpy()))
    assert r["worst"]["total"] == pytest.approx(math.log(1 / _FAV.mean()))


# ---------------------------------------------------------------------------
# log_fairness_to_mlflow / log_fairness_to_wandb
# ---------------------------------------------------------------------------


class _Mlflow(types.ModuleType):
    def __init__(self):
        super().__init__("mlflow")
        self.metrics, self.tags, self.params, self.artifacts = {}, {}, {}, []

    def active_run(self):
        return object()

    def log_metric(self, key, value):
        self.metrics[key] = value

    def log_param(self, key, value):
        self.params[key] = value

    def set_tag(self, key, value):
        self.tags[key] = value

    def log_artifact(self, path, name=None):
        with open(path) as fh:
            self.artifacts.append(fh.read())


class _WandbArtifact:
    def __init__(self, name, type):
        self.files = []

    def add_file(self, path, name=None):
        with open(path) as fh:
            self.files.append(fh.read())


class _Wandb(types.ModuleType):
    def __init__(self):
        super().__init__("wandb")
        self.run = types.SimpleNamespace(summary={})
        self.logged = {}
        self.artifacts = []
        self.Artifact = _WandbArtifact

    def log(self, data):
        self.logged.update(data)

    def log_artifact(self, artifact):
        self.artifacts.extend(artifact.files)


@pytest.fixture
def trackers(monkeypatch):
    m, w = _Mlflow(), _Wandb()
    monkeypatch.setitem(sys.modules, "mlflow", m)
    monkeypatch.setitem(sys.modules, "wandb", w)
    return m, w


def _tracker_report(score, metric=0.05):
    return {
        "metrics": {"demographic_parity_difference": metric},
        "assessment": {"fairness_score": score},
        "data_info": {},
    }


def _scores(trackers, score):
    m, w = trackers
    INT.log_fairness_to_mlflow(_tracker_report(score), group_labels="names", log_artifacts=False)
    INT.log_fairness_to_wandb(_tracker_report(score), group_labels="names", log_artifacts=False)
    return (
        m.metrics.get("fairness.fairness_score"),
        m.tags["fairness.fairness_score_status"],
        w.logged.get("fairness/fairness_score"),
        w.logged["fairness/fairness_score_status"],
    )


@pytest.mark.parametrize("score", [np.float32(0.8), np.float64(0.8), 0.8, np.int64(1)])
def test_a_measured_numpy_score_is_logged_as_assessed(trackers, score):
    m_val, m_status, w_val, w_status = _scores(trackers, score)
    assert m_val == pytest.approx(float(score)) and w_val == pytest.approx(float(score))
    assert m_status == "assessed" and w_status == "assessed"


@pytest.mark.parametrize("score", [True, np.bool_(True), None, NAN, "0.8"])
def test_a_flag_or_an_unmeasured_score_is_not_logged(trackers, score):
    m_val, m_status, w_val, w_status = _scores(trackers, score)
    assert m_val is None and w_val is None
    assert m_status == "not_assessable" and w_status == "not_assessable"


def test_the_uploaded_report_is_strict_json_with_null_for_the_unmeasured(trackers):
    m, w = trackers
    report = _tracker_report(NAN, metric=np.float32("nan"))
    report["metrics"]["equal_opportunity_difference"] = np.float32(0.25)
    report["data_info"] = {"n_samples": np.int64(150)}
    INT.log_fairness_to_mlflow(report, group_labels="names", log_artifacts=True)
    INT.log_fairness_to_wandb(report, group_labels="names", log_artifacts=True)
    assert len(m.artifacts) == 1 and len(w.artifacts) == 1

    def _refuse(token):
        raise ValueError(token)

    for text in (m.artifacts[0], w.artifacts[0]):
        parsed = json.loads(text, parse_constant=_refuse)
        assert "demographic_parity_difference" in parsed["metrics"]
        assert parsed["metrics"]["demographic_parity_difference"] is None
        assert parsed["assessment"]["fairness_score"] is None
        # Control: a measured number is written unchanged.
        assert parsed["metrics"]["equal_opportunity_difference"] == pytest.approx(0.25)
        assert parsed["data_info"]["n_samples"] == 150


# ---------------------------------------------------------------------------
# MetricResult.to_dict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [NAN, np.float32("nan"), float("inf"), None, pd.NA, "0.9"])
def test_metric_result_to_dict_writes_null_for_an_unmeasured_value(value):
    d = AN.MetricResult("m", value, confidence_interval=(NAN, NAN), effect_size=NAN).to_dict()
    assert d["value"] is None
    assert d["confidence_interval"] == {"lower": None, "upper": None}
    assert d["effect_size"] is None
    assert d["assessable"] is False
    _strict(d)


def test_control_metric_result_to_dict_keeps_measured_numbers():
    r = AN.MetricResult(
        "m",
        np.float32(0.125),
        confidence_interval=(np.float64(0.05), 0.2),
        effect_size=np.float64(0.31),
        group_sizes={"A": np.int64(10)},
        is_fair=np.bool_(False),
        verdict="insufficient_evidence",
    )
    d = r.to_dict()
    assert d["value"] == pytest.approx(0.125)
    assert d["confidence_interval"] == {"lower": pytest.approx(0.05), "upper": pytest.approx(0.2)}
    assert d["effect_size"] == pytest.approx(0.31)
    assert d["assessable"] is True and d["group_sizes"] == {"A": 10}
    assert type(d["is_fair"]) is bool
    _strict(d)
    # A healthy value with the default, never-computed interval: the value is
    # kept and the interval is null, not a fabricated [0, 0].
    healthy = AN.MetricResult("m", 0.12).to_dict()
    assert healthy["value"] == pytest.approx(0.12)
    assert healthy["confidence_interval"] == {"lower": None, "upper": None}


# ---------------------------------------------------------------------------
# Container pins (SEMI-PROVEN to a holding pin)
# ---------------------------------------------------------------------------


def _constant_column_attribution():
    rng = np.random.default_rng(16)
    X = pd.DataFrame(
        {"const": np.ones(80), "drv": rng.normal(size=80), "noise": rng.normal(size=80)}
    )
    y = 2 * X["drv"].to_numpy() + rng.normal(scale=0.1, size=80)
    explainer = AT.FeatureAttributionExplainer(lambda Z: 2 * np.asarray(Z, dtype=float)[:, 1])
    return explainer.global_importance(X, y=y, n_repeats=5)


def test_attribution_result_to_dict_keeps_every_unmeasured_feature_and_its_notes():
    res = _constant_column_attribution()
    d = res.to_dict()
    feats = {c["feature"]: c for c in d["contributions"]}
    assert set(feats) == {"const", "drv", "noise"}
    assert _unmeasured(feats["const"]["importance"])
    assert feats["const"]["direction"] == "not_assessed"
    assert d["notes"] == list(res.notes) and d["notes"]
    assert any("const" in note for note in d["notes"])
    # Control: the measured driver keeps its number.
    assert feats["drv"]["importance"] > 1.0 and feats["drv"]["direction"] == "increase"


def test_counterfactual_result_to_dict_keeps_unmeasured_differences_and_notes():
    res = CF.counterfactual_fairness([NAN] * 5, [NAN] * 5)
    d = res.to_dict()
    assert d["flip_rate"] is None and d["severity"] == "not_assessed"
    assert _unmeasured(d["mean_abs_diff"]) and _unmeasured(d["max_abs_diff"])
    assert d["notes"] == list(res.notes) and d["notes"]
    healthy = CF.counterfactual_fairness([0.2, 0.7, 0.4, 0.9], [0.6, 0.7, 0.4, 0.1]).to_dict()
    assert healthy["mean_abs_diff"] == pytest.approx((0.4 + 0 + 0 + 0.8) / 4)
    assert healthy["max_abs_diff"] == pytest.approx(0.8)
    assert healthy["flip_rate"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "value,disparity,severity", [(0.3, 0.3, "critical"), (NAN, NAN, "high"), (0.12, 0.08, "medium")]
)
def test_fairness_violation_to_dict_forwards_its_verdict_and_magnitudes(value, disparity, severity):
    v = DISC.FairnessViolation("sex", "dpd", value, 0.1, severity, "m", "f", disparity)
    d = v.to_dict()
    assert d["severity"] == severity
    for key, expected in (("value", value), ("disparity", disparity)):
        if math.isnan(expected):
            assert _unmeasured(d[key])
        else:
            assert d[key] == pytest.approx(expected)
    assert d["threshold"] == pytest.approx(0.1)
    assert (d["privileged_group"], d["disadvantaged_group"]) == ("m", "f")


def test_protected_candidate_defaults_to_an_unknown_category():
    c = DISC.ProtectedAttributeCandidate("col", 0.5, "r", 2, ["a", "b"])
    assert c.category == "unknown" and c.proxy_for is None
    assert c.to_dict()["category"] == "unknown"


def test_protected_candidate_to_dict_forwards_category_and_proxy_target():
    c = DISC.ProtectedAttributeCandidate(
        "zip", NAN, "r", 900, [pd.NA, None], category="geographic", proxy_for="race"
    )
    d = c.to_dict()
    assert d["category"] == "geographic" and d["proxy_for"] == "race"
    assert _unmeasured(d["confidence"])
    # Control through the real producer.
    df = pd.DataFrame({"gender": ["m", "f"] * 50, "x": range(100)})
    found = {p.column: p.to_dict() for p in DISC.detect_protected_attributes(df)}
    assert found["gender"]["category"] == "demographic"


def _decomposition(severity, flagged, notes):
    return FD.FairnessDecompositionResult(
        metric="demographic_parity",
        protected_attribute="sex",
        group_advantaged="m",
        group_disadvantaged="f",
        total_disparity=NAN if severity == "not_assessable" else 0.25,
        base_value=0.4,
        per_feature={"zip": 0.2},
        proxy_scores={"zip": 0.7, "age": None},
        flagged_proxies=flagged,
        residual=0.0,
        n=200,
        severity=severity,
        interpretation="i",
        notes=notes,
    )


@pytest.mark.parametrize("severity", ["not_assessable", "not_assessed", "critical"])
def test_decomposition_to_dict_forwards_severity_flagged_proxies_and_notes(severity):
    res = _decomposition(severity, ["zip"], ["age could not be measured"])
    d = res.to_dict()
    assert d["severity"] == severity
    assert d["flagged_proxies"] == ["zip"]
    assert d["notes"] == ["age could not be measured"]
    assert d["proxy_scores"]["age"] is None


# ---------------------------------------------------------------------------
# Out of batch: occlusion at the baseline, and the explanation card
# ---------------------------------------------------------------------------


def _occlusion(row_shift):
    rng = np.random.default_rng(17)
    bg = rng.normal(size=(200, 2))
    row = np.median(bg, axis=0).reshape(1, -1).copy()
    row[0, 1] += row_shift
    explainer = AT.FeatureAttributionExplainer(
        lambda Z: np.asarray(Z)[:, 0] + 3 * np.asarray(Z)[:, 1]
    )
    return explainer._occlusion_local(row, bg, ["a", "b"]), row, bg


def test_a_feature_at_the_baseline_is_zero_by_definition_and_the_notes_say_nothing_was_occluded():
    res, _, _ = _occlusion(1.0)
    a, b = res.contributions
    # The shift from the baseline is exactly 0.0 (the estimand, held by the
    # over-correction control in test_bgl5_evaluation_4); what was missing was
    # the statement that this 0.0 holds for every model.
    assert (a.importance, a.direction, a.signed_value) == (0.0, "neutral", 0.0)
    assert len(res.notes) == 1
    assert "(a)" in res.notes[0] and "nothing was occluded" in res.notes[0]
    assert "any model" in res.notes[0]
    # Control: the moved feature is measured, 3 x 1.0, and is not named.
    assert b.signed_value == pytest.approx(3.0) and b.direction == "increase"
    assert "b)" not in res.notes[0]


def test_control_no_feature_at_the_baseline_measures_both():
    _, row, bg = _occlusion(1.0)
    row2 = row + np.array([[0.5, 0.0]])
    explainer = AT.FeatureAttributionExplainer(
        lambda Z: np.asarray(Z)[:, 0] + 3 * np.asarray(Z)[:, 1]
    )
    res2 = explainer._occlusion_local(row2, bg, ["a", "b"])
    assert res2.notes == []
    assert res2.contributions[0].signed_value == pytest.approx(0.5)
    assert res2.contributions[1].signed_value == pytest.approx(3.0)


def test_the_interval_card_prints_no_raw_dict_and_serialises_strictly():
    card = EX.FairExplAIner().explain_confidence_interval("dp", NAN, NAN, NAN)
    line = [ln for ln in str(card).splitlines() if "YOUR RESULT" in ln][0]
    assert "N/A" in line and "{" not in line and "nan" not in line
    d = card.to_dict()
    assert d["value"] == {"point_estimate": None, "ci": [None, None]}
    _strict(d)


def test_control_a_measured_interval_card_prints_its_numbers():
    card = EX.FairExplAIner().explain_confidence_interval("dp", 0.1, np.float64(0.05), 0.15)
    line = [ln for ln in str(card).splitlines() if "YOUR RESULT" in ln][0]
    assert "0.1000" in line and "0.0500" in line and "0.1500" in line and "{" not in line
    d = card.to_dict()
    assert d["value"] == {"point_estimate": 0.1, "ci": [0.05, 0.15]}
    _strict(d)


@pytest.mark.parametrize("value", [np.float32(0.12), np.int64(3), np.float64(0.12)])
def test_a_measured_numpy_card_value_serialises(value):
    card = EX.MetricExplanation("m", "d", "g", value, "e", "b", "r", severity="low")
    d = json.loads(_strict(card.to_dict()))
    assert d["value"] == pytest.approx(float(value))
