"""P2-13 fix wave: the preprocessing findings the second examiner proved.

Three patterns recur and each is fixed once per module:

* a transform that cannot move a column (a constant column under 'mask', a
  column already equal to its own bin indices, ResidualTransformer at
  smoothing 1.0) no longer lists it in ``features_modified``: it is named in
  the not-assessed record with a warning;
* a setting every comparison is False against, or that turns the method
  around (a NaN threshold, NaN or negative lambda_fairness, epochs 0, a NaN
  or negative target share, smoothing outside [0, 1]), is refused with
  ``_statistics.validate_parameter``;
* labels and lengths are read, not cast: a y of the wrong length raises in
  every resampler, LabelMassager refuses anything but 0/1 labels, and
  target_parity refuses a score.

One block per audited unit, each with a healthy control that proves real data
is still measured.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.feature_engineering.analyzer import FeatureEngineeringAnalyzer
from vfairness.preprocessing.feature_engineering.correlation import (
    FeatureCorrelationMatrix,
    ProxyChainResult,
    find_proxy_chains,
)
from vfairness.preprocessing.feature_engineering.data_balancing import SyntheticResampler
from vfairness.preprocessing.feature_engineering.significance import paired_metric_significance
from vfairness.preprocessing.feature_engineering.transformers import (
    FairRepresentationTransformer,
    FeatureSuppressor,
    LabelMassager,
    Resampler,
    ResidualTransformer,
    ReweightingTransformer,
    TransformationResult,
)
from vfairness.preprocessing.protected_binning import prepare_protected_attributes

NAN = float("nan")
INF = float("inf")


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _recorded(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(w.message) for w in caught]


def _two_group_frame(n: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    g = np.array(["a"] * (n // 2) + ["b"] * (n - n // 2))
    f1 = rng.normal(0, 1, n) + (g == "b") * 1.0
    f2 = rng.normal(0, 1, n)
    y = (f1 + rng.normal(0, 1, n) > 0.5).astype(int)
    return pd.DataFrame({"gender": g, "f1": f1, "f2": f2}), y


# ---------------------------------------------------------------------------
# FeatureEngineeringAnalyzer.get_explanation: an analysis that screened zero
# pairs is not handed back at severity 'info'


def _race_frame(n: int = 300, seed: int = 1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {"race": ["x"] * (n // 2) + ["y"] * (n - n // 2), "income": rng.normal(0, 1, n)}
    )


@pytest.mark.parametrize("feature_columns", [[], ["race"]])
def test_explanation_of_an_analysis_that_screened_nothing_is_not_info(feature_columns):
    analyzer = FeatureEngineeringAnalyzer(_race_frame(), ["race"], feature_columns=feature_columns)
    report = _quiet(analyzer.full_analysis)
    assert report.not_screened_reason is not None
    assert report.proxy_screen_complete is False
    explanation = _quiet(analyzer.get_explanation, report)
    assert explanation.severity != "info"
    assert explanation.summary.startswith("COULD NOT CHECK")
    assert "no feature/attribute pair was screened" in explanation.summary
    assert all(item.severity != "info" for item in explanation.explanations)


def test_explanation_of_a_complete_analysis_keeps_its_own_severity():
    from vfairness.explainer import FairnessExplainer

    analyzer = FeatureEngineeringAnalyzer(_race_frame(), ["race"], feature_columns=["income"])
    report = _quiet(analyzer.full_analysis)
    assert report.proxy_screen_complete is True
    raw = _quiet(FairnessExplainer.explain, report)
    qualified = _quiet(analyzer.get_explanation, report)
    assert qualified.severity == raw.severity
    assert not qualified.summary.startswith("COULD NOT CHECK")


# ---------------------------------------------------------------------------
# ProxyChainResult / find_proxy_chains: a search that compared nothing is not
# complete


def _chain_frame(n: int = 400, seed: int = 2):
    """income -> zipcode -> race: zipcode is tied to race, income to zipcode, and
    income only weakly to race directly, so the chain is an indirect one."""
    rng = np.random.default_rng(seed)
    race = np.array(["x"] * (n // 2) + ["y"] * (n - n // 2))
    zipcode = (race == "y") * 1.0 + rng.normal(0, 1, n)
    return pd.DataFrame(
        {"race": race, "zipcode": zipcode, "income": zipcode + rng.normal(0, 1.5, n)}
    )


@pytest.mark.parametrize(
    "kwargs, columns",
    [
        ({"correlation_threshold": NAN}, None),
        ({"correlation_threshold": INF}, None),
        ({"correlation_threshold": 2.0}, None),
        ({}, ["race"]),
    ],
    ids=["nan-threshold", "inf-threshold", "threshold-above-one", "protected-only-frame"],
)
def test_a_chain_search_that_compared_nothing_is_not_complete(kwargs, columns):
    df = _chain_frame()
    if columns is not None:
        df = df[columns]
    result, messages = _recorded(find_proxy_chains, df, "race", **kwargs)
    assert len(result) == 0
    assert result.complete is False
    assert result.not_compared_reason is not None
    assert result.coverage_note.startswith("COULD NOT CHECK")
    payload = result.to_dict()
    assert payload["complete"] is False
    assert payload["not_compared_reason"] == result.not_compared_reason
    json.dumps(payload, allow_nan=False)
    assert any("not_compared_reason" in m for m in messages)


def test_a_chain_search_that_compared_nothing_reaches_the_analyzer_report():
    report = _quiet(
        FeatureEngineeringAnalyzer(
            _chain_frame(), ["race"], correlation_threshold=NAN
        ).full_analysis
    )
    assert report.proxy_screen_complete is False
    assert any("proxy-chain search" in str(e.get("reason")) for e in report.screens_not_run)


def test_a_real_chain_search_is_still_complete_and_finds_the_chain():
    result = _quiet(find_proxy_chains, _chain_frame(), "race", correlation_threshold=0.3)
    assert result.not_compared_reason is None
    assert result.complete is True
    assert result.coverage_note == ""
    chains = {tuple(c["chain"]) for c in result}
    assert ("income", "zipcode", "race") in chains


def test_proxy_chain_result_complete_reads_the_not_compared_term():
    assert ProxyChainResult([]).complete is True
    assert ProxyChainResult([], not_compared_reason="nothing compared").complete is False


# ---------------------------------------------------------------------------
# SyntheticResampler: a one-group frame is disclosed, a y of the wrong length
# is refused


def _synth_frame(groups, seed: int = 3):
    rng = np.random.default_rng(seed)
    n = len(groups)
    return pd.DataFrame({"g": groups, "f": rng.normal(0, 1, n), "h": rng.normal(0, 1, n)})


def test_synthetic_resampler_discloses_a_one_group_frame_like_resampler():
    df = _synth_frame(["a"] * 40)
    y = np.array([0] * 30 + [1] * 10)
    r = SyntheticResampler(["g"]).fit(df, y)
    (X2, y2), messages = _recorded(r.get_resampled_data, df, y)
    assert len(X2) == 60
    needle = "between-group balance was NOT measured"
    assert any(needle in w for w in r.fit_result.warnings)
    assert needle in r.fit_result.fit_metrics["could_not_check"]
    assert any(needle in m for m in messages)
    # the same sentence the sibling Resampler writes on the same frame
    res = Resampler(["g"]).fit(df, y)
    _quiet(res.get_resampled_data, df, y)
    assert res.resample_result["could_not_check"] == r.fit_result.fit_metrics["could_not_check"]

    # a healthy call afterwards does not inherit the refusal
    df2 = _synth_frame(["a"] * 40 + ["b"] * 40)
    y_two = np.array(([0] * 30 + [1] * 10) * 2)
    _quiet(r.get_resampled_data, df2, y_two)
    assert "could_not_check" not in r.fit_result.fit_metrics
    assert not any(needle in w for w in r.fit_result.warnings)


@pytest.mark.parametrize("extra", [10, -10])
def test_synthetic_resampler_refuses_a_label_vector_of_the_wrong_length(extra):
    df = _synth_frame(["a"] * 30 + ["b"] * 30)
    y = np.array([0, 1] * 30)
    y_bad = np.concatenate([y, np.full(extra, 7)]) if extra > 0 else y[:extra]
    r = SyntheticResampler(["g"]).fit(df, y)
    with pytest.raises(ValueError, match="y has length"):
        r.get_resampled_data(df, y_bad)


def test_synthetic_resampler_healthy_two_group_frame_is_balanced_without_the_refusal():
    df = _synth_frame(["a"] * 40 + ["b"] * 40)
    y = np.array([0] * 30 + [1] * 10 + [0] * 20 + [1] * 20)
    r = SyntheticResampler(["g"]).fit(df, y)
    X2, y2 = _quiet(r.get_resampled_data, df, y)
    cells = pd.Series(list(zip(X2["g"], y2))).value_counts()
    assert set(cells.to_numpy().tolist()) == {30}
    assert "could_not_check" not in r.fit_result.fit_metrics


# ---------------------------------------------------------------------------
# significance.paired_metric_significance: no effect size from scores, no
# silent demographic parity for a misspelt metric


def _sig_inputs(seed: int = 4):
    rng = np.random.default_rng(seed)
    s = np.array(["A"] * 150 + ["B"] * 150)
    yt = np.array([0, 1] * 150)
    return rng, s, yt


def test_score_predictions_get_no_effect_size():
    rng, s, yt = _sig_inputs()
    before = np.where(s == "A", rng.uniform(0.8, 0.9, 300), rng.uniform(0.2, 0.3, 300))
    after = rng.uniform(0.45, 0.55, 300)
    out = _quiet(paired_metric_significance, yt, before, s, yt, after, s, n_bootstrap=30)
    assert math.isnan(out["value_before"])
    assert math.isnan(out["effect_size"])
    assert math.isnan(out["effect_size_after"])
    assert "negligible" not in out["interpretation"]
    assert "Effect size unavailable" in out["interpretation"]


@pytest.mark.parametrize("metric", ["equalised_odds", "demographic_parity_diff", "", "DP"])
def test_an_unknown_metric_name_is_refused(metric):
    _rng, s, yt = _sig_inputs()
    preds = np.array([1, 0] * 150)
    with pytest.raises(ConfigurationError, match="unknown metric"):
        paired_metric_significance(yt, preds, s, yt, preds, s, metric=metric, n_bootstrap=5)


@pytest.mark.parametrize("coding", ["int", "bool", "text"])
def test_binary_predictions_still_get_cohens_h(coding):
    rng, s, yt = _sig_inputs()
    before = (rng.uniform(0, 1, 300) < np.where(s == "A", 0.7, 0.3)).astype(int)
    after = (rng.uniform(0, 1, 300) < 0.5).astype(int)
    p = {g: before[s == g].mean() for g in ("A", "B")}
    expected = abs(2 * math.asin(math.sqrt(p["A"])) - 2 * math.asin(math.sqrt(p["B"])))
    conv = {"int": lambda a: a, "bool": lambda a: a.astype(bool), "text": lambda a: a.astype(str)}
    out = _quiet(
        paired_metric_significance,
        yt,
        conv[coding](before),
        s,
        yt,
        conv[coding](after),
        s,
        n_bootstrap=30,
    )
    assert out["effect_size"] == pytest.approx(expected, rel=1e-9)
    assert out["metric"] == "demographic_parity"


# ---------------------------------------------------------------------------
# FairRepresentationTransformer.fit: degenerate training settings are refused


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lambda_fairness": NAN},
        {"lambda_fairness": -5.0},
        {"lambda_fairness": INF},
        {"epochs": 0},
        {"epochs": -3},
        {"alpha_reconstruction": NAN},
    ],
    ids=["lambda-nan", "lambda-negative", "lambda-inf", "epochs-0", "epochs-negative", "alpha-nan"],
)
def test_fair_representation_refuses_a_degenerate_training_setting(kwargs):
    pytest.importorskip("torch")
    df, _ = _two_group_frame()
    params = {"epochs": 10, **kwargs}
    with pytest.raises(ConfigurationError):
        FairRepresentationTransformer(["gender"], **params).fit(df)


def test_fair_representation_healthy_fit_records_its_epochs_and_is_finite():
    pytest.importorskip("torch")
    df, _ = _two_group_frame()
    t = _quiet(FairRepresentationTransformer(["gender"], epochs=15).fit, df)
    assert t.fit_result.fit_metrics["epochs"] == 15
    assert t.fit_result.fit_metrics["lambda_fairness"] == pytest.approx(1.0)
    out = t.transform(df)
    assert np.isfinite(out.to_numpy()).all()
    assert t.fit_result.warnings == []


def test_fair_representation_refuses_an_encoder_that_diverged():
    pytest.importorskip("torch")
    df, _ = _two_group_frame()
    with pytest.raises(ValueError, match="training diverged"):
        _quiet(FairRepresentationTransformer(["gender"], lr=1e6, epochs=20).fit, df)


def test_fair_representation_lambda_zero_is_accepted_and_disclosed():
    pytest.importorskip("torch")
    df, _ = _two_group_frame()
    t, messages = _recorded(
        FairRepresentationTransformer(["gender"], lambda_fairness=0.0, epochs=10).fit, df
    )
    assert any("ordinary autoencoding" in w for w in t.fit_result.warnings)
    assert any("ordinary autoencoding" in m for m in messages)


# ---------------------------------------------------------------------------
# FeatureSuppressor.fit: a NaN threshold is refused, a mask or a binning that
# moves nothing is not reported as a suppression


def _proxy_frame():
    df, _ = _two_group_frame()
    return df.assign(proxy=(df["gender"] == "b").astype(float))


@pytest.mark.parametrize("threshold", [NAN, INF, -0.1, 1.5, "0.3", True])
def test_feature_suppressor_refuses_a_threshold_it_cannot_compare_against(threshold):
    with pytest.raises(ConfigurationError, match="correlation_threshold"):
        FeatureSuppressor(["gender"], correlation_threshold=threshold).fit(_proxy_frame())


def test_feature_suppressor_removes_the_perfect_proxy_at_a_real_threshold():
    fs = _quiet(FeatureSuppressor(["gender"], correlation_threshold=0.3).fit, _proxy_frame())
    assert "proxy" in fs.fit_result.features_removed
    assert "f2" not in fs.fit_result.features_removed


def test_feature_suppressor_mask_on_a_constant_column_is_not_a_suppression():
    df = _two_group_frame()[0].assign(proxy=7.0)
    fs, messages = _recorded(
        FeatureSuppressor(["gender"], strategy="mask", features_to_suppress=["proxy"]).fit, df
    )
    assert "proxy" not in fs.fit_result.features_modified
    assert "proxy" in fs.fit_result.fit_metrics["features_not_suppressed"]
    assert any("already equals the mask value" in w for w in fs.fit_result.warnings)
    assert any("could not be suppressed" in m for m in messages)
    out = fs.transform(df)
    np.testing.assert_array_equal(out["proxy"].to_numpy(), df["proxy"].to_numpy())


def test_feature_suppressor_mask_on_a_varying_column_still_masks():
    df = _two_group_frame()[0]
    df = df.assign(proxy=np.linspace(0.0, 9.0, len(df)))
    fs = _quiet(
        FeatureSuppressor(["gender"], strategy="mask", features_to_suppress=["proxy"]).fit, df
    )
    assert "proxy" in fs.fit_result.features_modified
    out = fs.transform(df)
    assert out["proxy"].to_numpy() == pytest.approx(np.full(len(df), 4.5))


def test_feature_suppressor_bin_that_returns_the_column_is_not_a_suppression():
    df = _two_group_frame()[0]
    codes = np.tile(np.arange(5.0), len(df) // 5)
    df = df.assign(codes=codes, wide=np.linspace(0.0, 100.0, len(df)))
    fs = _quiet(
        FeatureSuppressor(
            ["gender"], strategy="bin", n_bins=5, features_to_suppress=["codes", "wide"]
        ).fit,
        df,
    )
    assert "codes" not in fs.fit_result.features_modified
    assert "codes" in fs.fit_result.fit_metrics["features_not_suppressed"]
    assert "wide" in fs.fit_result.features_modified
    out = fs.transform(df)
    np.testing.assert_array_equal(out["codes"].to_numpy(), codes)
    assert not np.array_equal(out["wide"].to_numpy(), df["wide"].to_numpy())


# ---------------------------------------------------------------------------
# FeatureSuppressor.transform (SEMI-PROVEN): the FITTED noise scale is applied,
# and a column the fit refused draws no noise at all


def test_feature_suppressor_transform_applies_the_fitted_scale_and_skips_a_refused_column():
    rng = np.random.default_rng(5)
    n = 120
    gender = np.array(["a", "b"] * (n // 2))
    fit_frame = pd.DataFrame(
        {"gender": gender, "proxy": np.full(n, 7.0), "f9": rng.normal(0, 2.0, n)}
    )
    fs = _quiet(
        FeatureSuppressor(
            ["gender"], strategy="noise", noise_scale=0.5, features_to_suppress=["proxy", "f9"]
        ).fit,
        fit_frame,
    )
    assert fs.fit_result.fit_metrics["features_not_suppressed"] == ["proxy"]
    fitted_scale = 0.5 * float(np.nanstd(fit_frame["f9"].to_numpy()))

    # A new frame where the refused column VARIES and f9 has a different spread,
    # so a per-call recomputation would perturb proxy and scale f9 differently.
    new = pd.DataFrame(
        {"gender": gender, "proxy": rng.normal(50, 10, n), "f9": rng.normal(0, 20.0, n)}
    )
    np.random.seed(123)
    out = fs.transform(new)
    np.random.seed(123)
    expected_noise = np.random.normal(0, fitted_scale, size=n)

    np.testing.assert_array_equal(out["proxy"].to_numpy(), new["proxy"].to_numpy())
    assert out["f9"].to_numpy() - new["f9"].to_numpy() == pytest.approx(expected_noise, abs=1e-9)


# ---------------------------------------------------------------------------
# LabelMassager.get_massaged_labels: only 0/1 labels are massaged


@pytest.mark.parametrize(
    "recode",
    [lambda y: 2 * y - 1, lambda y: y + 1, lambda y: np.where(y == 1, 1.0, 0.25)],
    ids=["minus-one-one", "one-two", "fractional"],
)
def test_label_massager_refuses_labels_other_than_zero_one(recode):
    df, y = _two_group_frame()
    with pytest.raises(ValueError, match="not a 0 or 1"):
        LabelMassager(["gender"]).fit(df, recode(y))
    m = _quiet(LabelMassager(["gender"]).fit, df, y)
    with pytest.raises(ValueError, match="not a 0 or 1"):
        m.get_massaged_labels(df, recode(y))


def test_label_massager_refuses_missing_labels_and_a_wrong_length():
    df, y = _two_group_frame()
    y_nan = y.astype(float)
    y_nan[:5] = np.nan
    with pytest.raises(ValueError, match="missing label"):
        LabelMassager(["gender"]).fit(df, y_nan)
    m = _quiet(LabelMassager(["gender"]).fit, df, y)
    with pytest.raises(ValueError, match="missing label"):
        m.get_massaged_labels(df, y_nan)
    with pytest.raises(ValueError, match="y has length"):
        m.get_massaged_labels(df, y[:150])


@pytest.mark.parametrize("coding", ["int", "bool", "text", "float"])
def test_label_massager_massages_zero_one_labels_in_any_spelling(coding):
    df, y = _two_group_frame()
    conv = {
        "int": lambda a: a,
        "bool": lambda a: a.astype(bool),
        "text": lambda a: a.astype(str),
        "float": lambda a: a.astype(float),
    }
    m = _quiet(LabelMassager(["gender"]).fit, df, conv[coding](y))
    out = _quiet(m.get_massaged_labels, df, conv[coding](y))
    assert set(out.tolist()) <= {0, 1}
    assert m.n_promoted_ == m.n_demoted_ > 0
    changed = int((out != y).sum())
    assert changed == m.n_labels_flipped_
    # the same flips whatever the spelling
    ref = _quiet(LabelMassager(["gender"]).fit, df, y)
    np.testing.assert_array_equal(out, _quiet(ref.get_massaged_labels, df, y))


# ---------------------------------------------------------------------------
# Resampler.get_resampled_data: no silent truncation, a one-group frame is a
# could-not-check on the metrics channel too


@pytest.mark.parametrize("cut", [150, 250])
def test_resampler_refuses_a_label_vector_of_the_wrong_length(cut):
    df, y = _two_group_frame()
    df = df.assign(row_id=np.arange(len(df)))
    y_bad = y[:cut] if cut < len(y) else np.concatenate([y, y[: cut - len(y)]])
    r = Resampler(["gender"]).fit(df, y)
    with pytest.raises(ValueError, match="y has length"):
        r.get_resampled_data(df, y_bad)


def test_resampler_one_group_frame_sets_could_not_check():
    df, y = _two_group_frame()
    df = df.assign(gender="a")
    r = Resampler(["gender"]).fit(df, y)
    _quiet(r.get_resampled_data, df, y)
    cnc = r.resample_result["could_not_check"]
    assert cnc is not None and "between-group balance was NOT measured" in cnc
    assert r.fit_result.fit_metrics["could_not_check"] == cnc
    assert cnc in r.fit_result.warnings


def test_resampler_healthy_frame_keeps_every_observation_and_no_refusal():
    df, y = _two_group_frame()
    df = df.assign(row_id=np.arange(len(df)))
    r = Resampler(["gender"]).fit(df, y)
    X2, y2 = _quiet(r.get_resampled_data, df, y)
    assert r.resample_result["could_not_check"] is None
    assert set(X2["row_id"]) == set(range(len(df)))
    sizes = r.resample_result["cell_sizes_after"]
    assert len(set(sizes.values())) == 1


# ---------------------------------------------------------------------------
# ResidualTransformer.fit: smoothing is validated, and smoothing 1.0 is not a
# residualization


@pytest.mark.parametrize("smoothing", [2.0, -0.5, NAN, INF])
def test_residual_transformer_refuses_smoothing_outside_zero_one(smoothing):
    df, _ = _two_group_frame()
    with pytest.raises(ConfigurationError, match="smoothing"):
        ResidualTransformer(["gender"], smoothing=smoothing).fit(df)


def test_residual_transformer_smoothing_one_residualizes_nothing_and_says_so():
    df, _ = _two_group_frame()
    t, messages = _recorded(ResidualTransformer(["gender"], smoothing=1.0).fit, df)
    assert t.fit_result.features_modified == []
    assert set(t.features_not_residualized_) == {"f1", "f2"}
    assert any("every conditional mean" in w for w in t.fit_result.warnings)
    assert any("every conditional mean" in m for m in messages)
    out = t.transform(df)
    assert out[["f1", "f2"]].to_numpy() == pytest.approx(df[["f1", "f2"]].to_numpy(), abs=1e-12)


@pytest.mark.parametrize("smoothing", [0.0, 0.5])
def test_residual_transformer_real_smoothing_still_residualizes(smoothing):
    df, _ = _two_group_frame()
    t = _quiet(ResidualTransformer(["gender"], smoothing=smoothing).fit, df)
    assert t.fit_result.features_modified == ["f1", "f2"]
    assert t.features_not_residualized_ == {}
    # f1's group gap shrinks by exactly the factor (1 - smoothing)
    gap = df.groupby("gender")["f1"].mean()
    out = t.transform(df)
    gap_after = out.assign(gender=df["gender"]).groupby("gender")["f1"].mean()
    assert (gap_after["b"] - gap_after["a"]) == pytest.approx(
        smoothing * (gap["b"] - gap["a"]), abs=1e-9
    )


# ---------------------------------------------------------------------------
# ReweightingTransformer.fit: shares, scores and unused categories


@pytest.mark.parametrize(
    "shares",
    [{"a": NAN, "b": 0.5}, {"a": -0.5, "b": 0.5}, {"a": INF, "b": 0.5}, {"a": "0.5", "b": 0.5}],
    ids=["nan", "negative", "inf", "text"],
)
def test_reweighting_refuses_a_target_share_that_is_not_a_finite_non_negative_number(shares):
    df, _ = _two_group_frame()
    with pytest.raises(ConfigurationError, match="target_distribution"):
        ReweightingTransformer(["gender"], method="custom", target_distribution=shares).fit(df)


def test_reweighting_refuses_all_zero_shares():
    df, _ = _two_group_frame()
    with pytest.raises(ValueError, match="share of 0"):
        ReweightingTransformer(
            ["gender"], method="custom", target_distribution={"a": 0.0, "b": 0.0}
        ).fit(df)


def test_reweighting_custom_shares_give_the_expected_weights():
    df, _ = _two_group_frame()
    df = pd.concat([df, df[df.gender == "a"]], ignore_index=True)  # a: 200, b: 100
    n = len(df)
    t = _quiet(
        ReweightingTransformer(
            ["gender"], method="custom", target_distribution={"a": 0.5, "b": 0.5}
        ).fit,
        df,
    )
    w = _quiet(t.get_sample_weights, df)
    raw = {"a": 0.5 / (200 / n), "b": 0.5 / (100 / n)}
    scale = n / (raw["a"] * 200 + raw["b"] * 100)
    assert w[df.gender.to_numpy() == "a"] == pytest.approx(np.full(200, raw["a"] * scale))
    assert w[df.gender.to_numpy() == "b"] == pytest.approx(np.full(100, raw["b"] * scale))
    assert w.sum() == pytest.approx(n)


def test_reweighting_target_parity_refuses_a_score():
    df, _ = _two_group_frame()
    scores = np.random.default_rng(6).uniform(0, 1, len(df))
    with pytest.raises(ValueError, match="discrete label"):
        ReweightingTransformer(["gender"], method="target_parity").fit(df, scores)


@pytest.mark.parametrize("coding", ["int", "one-two", "float"])
def test_reweighting_target_parity_still_takes_a_discrete_label(coding):
    df, y = _two_group_frame()
    yy = {"int": y, "one-two": y + 1, "float": y.astype(float)}[coding]
    t = _quiet(ReweightingTransformer(["gender"], method="target_parity").fit, df, yy)
    w = _quiet(t.get_sample_weights, df, yy)
    # Kamiran & Calders: weighted positive rates equalize across the groups
    pos = yy == yy.max()
    g = df.gender.to_numpy()
    rates = [np.sum(w[(g == k) & pos]) / np.sum(w[g == k]) for k in ("a", "b")]
    assert rates[0] == pytest.approx(rates[1], abs=1e-9)
    assert t.fit_result.fit_metrics["n_labels_observed"] == 2


def test_reweighting_an_unused_category_is_not_a_group():
    df, _ = _two_group_frame()
    df = df.iloc[:150]  # a: 100, b: 50
    cat = df.assign(gender=pd.Categorical(df.gender, categories=["a", "b", "c"]))
    t_cat = _quiet(ReweightingTransformer(["gender"]).fit, cat)
    t_str = _quiet(ReweightingTransformer(["gender"]).fit, df)
    assert t_cat.fit_result.fit_metrics["n_groups_observed"] == 2
    assert t_cat.fit_result.fit_metrics["group_weights"] == pytest.approx(
        t_str.fit_result.fit_metrics["group_weights"]
    )
    # inverse frequency over the two observed groups: n / (2 * n_g)
    assert t_cat.fit_result.fit_metrics["group_weights"]["a"] == pytest.approx(150 / 200)
    assert t_cat.fit_result.fit_metrics["group_weights"]["b"] == pytest.approx(150 / 100)


# ---------------------------------------------------------------------------
# TransformationResult: correlation_reduction reads magnitudes; to_dict writes
# null for an unmeasured number


@pytest.mark.parametrize(
    "before, after, expected",
    [
        (-0.5, -0.1, 0.8),
        (-0.5, 0.3, 0.4),
        (0.5, -0.1, 0.8),
        (-0.5, 0.0, 1.0),
        (0.8, 0.2, 0.75),
        (0.0, 0.0, 0.0),
        ("-0.8", "0.2", 0.75),
    ],
)
def test_correlation_reduction_is_a_reduction_in_magnitude(before, after, expected):
    tr = TransformationResult(
        "x", 1, 1, 10, correlation_before={"race": before}, correlation_after={"race": after}
    )
    red = _quiet(lambda: tr.correlation_reduction)
    assert red["race"] == pytest.approx(expected)


def test_correlation_reduction_still_refuses_a_rise_from_nothing():
    tr = TransformationResult(
        "x", 1, 1, 10, correlation_before={"race": 0.0}, correlation_after={"race": -0.3}
    )
    red, messages = _recorded(lambda: tr.correlation_reduction)
    assert "race" not in red
    assert any("INTRODUCED" in m for m in messages)


def test_transformation_result_to_dict_writes_null_for_an_unmeasured_number():
    tr = TransformationResult(
        "x",
        2,
        2,
        10,
        correlation_before={"race": 0.4, "sex": NAN, "age": INF},
        correlation_after={"race": 0.1, "sex": NAN},
    )
    payload = tr.to_dict()
    assert payload["correlation_before"] == {"race": 0.4, "sex": None, "age": None}
    assert payload["correlation_after"] == {"race": 0.1, "sex": None}
    json.dumps(payload, allow_nan=False)


# ---------------------------------------------------------------------------
# plot_correlation_bars / plot_correlation_heatmap


def _matrix(values):
    index = [chr(ord("a") + i) for i in range(len(values))]
    return FeatureCorrelationMatrix(
        correlations=pd.DataFrame({"race": values}, index=index),
        pvalues=pd.DataFrame({"race": [0.0] * len(values)}, index=index),
        feature_names=index,
        protected_attributes=["race"],
        method="pearson",
    )


@pytest.mark.parametrize("threshold", [NAN, INF, -0.1, 1.5, "0.3"])
def test_plot_correlation_bars_refuses_a_threshold_it_cannot_draw(threshold):
    pytest.importorskip("matplotlib")
    from vfairness.preprocessing.feature_engineering.visualization import plot_correlation_bars

    with pytest.raises(ConfigurationError, match="threshold"):
        plot_correlation_bars(_matrix([0.8, 0.1]), "race", threshold=threshold)


def test_plot_correlation_bars_colours_by_a_real_threshold_and_skips_an_infinite_cell():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vfairness.preprocessing.feature_engineering.visualization import plot_correlation_bars

    ax, messages = _recorded(plot_correlation_bars, _matrix([0.8, 0.1, INF]), "race", threshold=0.3)
    bars = {
        label.get_text(): patch.get_facecolor()[:3]
        for label, patch in zip(ax.get_yticklabels()[1:], ax.patches)
    }
    assert bars["a"] == pytest.approx(matplotlib.colors.to_rgb("#D32F2F"))
    assert bars["b"] == pytest.approx(matplotlib.colors.to_rgb("#4CAF50"))
    assert len(ax.patches) == 2
    assert ax.get_yticklabels()[0].get_text() == "c (not measured)"
    assert any("could not be" in m and "'c'" in m for m in messages)
    plt.close("all")


def _outlined(ax):
    import matplotlib.patches as mpatches

    return sorted(
        (round(p.get_x() + 0.5), round(p.get_y() + 0.5))
        for p in ax.patches
        if isinstance(p, mpatches.Rectangle) and not p.get_fill()
    )


@pytest.mark.parametrize("bad", [INF, -INF])
def test_plot_correlation_heatmap_never_outlines_an_unmeasured_cell(bad):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vfairness.preprocessing.feature_engineering.visualization import plot_correlation_heatmap

    ax = _quiet(plot_correlation_heatmap, _matrix([0.8, 0.1, bad]))
    marked = _outlined(ax)
    assert len(marked) == 1  # only 'a'; 'c' is counted NOT MEASURED, not over the line
    assert "1 of 3 cell(s) NOT MEASURED" in ax.get_xlabel()
    plt.close("all")


def test_plot_correlation_heatmap_outlines_every_measured_cell_over_the_threshold():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vfairness.preprocessing.feature_engineering.visualization import plot_correlation_heatmap

    values = [0.8, 0.1, -0.45, 0.3]
    ax = _quiet(plot_correlation_heatmap, _matrix(values))
    expected = sum(1 for v in values if abs(v) >= 0.3)
    assert len(_outlined(ax)) == expected == 3
    assert "NOT MEASURED" not in ax.get_xlabel()
    plt.close("all")


# ---------------------------------------------------------------------------
# protected_binning.prepare_protected_attributes / PreparedProtected: a
# spelling of absence is not a group, and a sentinel age is not an age


def _single_group_note(prepared, col):
    return [d for label, d in prepared.notes if label == "Coverage" and "only one distinct" in d]


@pytest.mark.parametrize("absent", ["", "   ", "nan", "None", "NULL"])
def test_a_partially_absence_spelled_column_gets_the_single_group_note(absent):
    p = prepare_protected_attributes(
        pd.DataFrame({"gender": ["F"] * 60 + [absent] * 40}), ["gender"]
    )
    assert p.usable == ["gender"]
    assert _single_group_note(p, "gender")
    assert any("spells absence" in d for _, d in p.notes)
    # the frame is not edited: the rows are kept and disclosed
    assert len(p.frame) == 100


def test_the_none_version_of_the_same_column_answers_the_same():
    blank = prepare_protected_attributes(
        pd.DataFrame({"gender": ["F"] * 60 + [""] * 40}), ["gender"]
    )
    none = prepare_protected_attributes(
        pd.DataFrame({"gender": ["F"] * 60 + [None] * 40}), ["gender"]
    )
    assert bool(_single_group_note(blank, "gender")) == bool(_single_group_note(none, "gender"))
    assert blank.usable == none.usable == ["gender"]


def test_two_real_groups_plus_blanks_have_no_single_group_note_but_disclose_the_blanks():
    p = prepare_protected_attributes(
        pd.DataFrame({"gender": ["F"] * 35 + ["M"] * 35 + [""] * 30}), ["gender"]
    )
    assert p.usable == ["gender"]
    assert not _single_group_note(p, "gender")
    assert any("30 of 100 rows" in d and "spells absence" in d for _, d in p.notes)


def test_a_healthy_categorical_column_carries_no_note():
    p = prepare_protected_attributes(pd.DataFrame({"gender": ["F"] * 50 + ["M"] * 50}), ["gender"])
    assert p.usable == ["gender"]
    assert p.notes == []


def test_low_cardinality_age_sentinels_are_not_published_as_age_groups():
    p = prepare_protected_attributes(pd.DataFrame({"age": [-999, 25, 35, 45, 999] * 20}), ["age"])
    assert p.usable == ["age"]
    levels = sorted(str(v) for v in p.frame["age"].dropna().unique())
    assert levels == ["25", "35", "45"]
    assert any("40 of 100 rows" in d and "outside 0-120" in d for _, d in p.notes)


@pytest.mark.parametrize("sentinel", [-999, 999, 200, -1])
def test_high_cardinality_age_sentinels_are_not_banded_as_age_groups(sentinel):
    """REFUSAL, held here on its own (G2-15 audit, 2026-12-01: disabling the
    high-cardinality window left this file green; a sibling file held it). 60
    real ages 18-77 plus 20 impossible ones: the impossible rows land in no age
    band (an age of -999 is not 'under_18', 999 is not '65+'), and a note
    counts them."""
    real = list(range(18, 78))
    p = prepare_protected_attributes(pd.DataFrame({"age": real * 2 + [sentinel] * 20}), ["age"])
    assert p.usable == ["age"]
    levels = p.frame["age"].dropna()
    # The impossible rows are the disclosed 'missing' level, not an age band.
    assert int((levels == "missing").sum()) == 20
    banded = levels[levels != "missing"]
    # Recomputed by hand: only the 120 real rows are banded; under_18 holds none
    # of them and 65+ holds the 13 real ages 65-77, twice each.
    assert len(banded) == 120
    assert int((banded == "under_18").sum()) == 0
    assert int((banded == "65+").sum()) == 2 * sum(1 for a in real if a >= 65)
    assert any("20 of 140 rows" in d and "outside 0-120" in d for _, d in p.notes)


def test_a_single_real_age_plus_a_sentinel_is_a_single_group():
    p = prepare_protected_attributes(pd.DataFrame({"age": [30] * 80 + [-1] * 20}), ["age"])
    assert _single_group_note(p, "age")
    assert sorted(str(v) for v in p.frame["age"].dropna().unique()) == ["30"]


def test_healthy_ages_are_untouched_low_and_high_cardinality():
    low = prepare_protected_attributes(pd.DataFrame({"age": [25, 35, 45] * 20}), ["age"])
    assert low.notes == []
    assert sorted(low.frame["age"].unique().tolist()) == [25, 35, 45]
    ages = np.arange(18, 78)
    high = prepare_protected_attributes(pd.DataFrame({"age": np.tile(ages, 3)}), ["age"])
    assert set(high.frame["age"].unique()) <= {
        "under_18",
        "18-24",
        "25-34",
        "35-44",
        "45-54",
        "55-64",
        "65+",
    }
    assert not any("outside 0-120" in d for _, d in high.notes)
