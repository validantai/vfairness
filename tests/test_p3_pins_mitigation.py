"""Pins for seven mitigation and bias-detection units graded SEMI-PROVEN.

``RejectionOptionClassifier.predict``, ``ThresholdOptimizer.fit``,
``BiasAuditReport.summary``, ``CorrelationResult.to_dict``, the ``transform`` of
``FairRepresentationTransformer`` and ``IntersectionalTransformer``, and
``plot_feature_correlation_matrix``. Each was run and judged honest before; none
had a pin that was sabotaged for that unit alone. Nothing was changed in the
library for these seven on 2026-11-28: re-run on healthy and degenerate input,
each still measured or refused correctly.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.post_processing.reweighting.reweighter import RejectionOptionClassifier
from vfairness.post_processing.threshold_optimization.optimizer import ThresholdOptimizer
from vfairness.preprocessing.bias_detection.detector import BiasDetector
from vfairness.preprocessing.feature_engineering.correlation import (
    CorrelationResult,
    CorrelationType,
)
from vfairness.preprocessing.feature_engineering.transformers import (
    FairRepresentationTransformer,
    IntersectionalTransformer,
)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# RejectionOptionClassifier.predict
# ---------------------------------------------------------------------------


def _roc_data():
    """Group a is favoured (high scores), group b is not. Scores sit on a grid
    so every row's position against the 0.4 / 0.5 / 0.6 edges is known."""
    grid = np.array([0.2, 0.42, 0.48, 0.52, 0.58, 0.8])
    groups = np.array(["a"] * 60 + ["b"] * 60)
    y_prob = np.r_[np.tile(grid, 10), np.tile(grid - 0.1, 10)]
    y_prob = np.clip(y_prob, 0.01, 0.99)
    y_true = (y_prob >= 0.5).astype(int)
    return y_true, y_prob, groups


def _expected_roc(y_prob, groups, unprivileged, threshold=0.5, theta=0.1):
    """Kamiran's rule, written out: inside [t - theta, t + theta] the
    unprivileged group is raised above the threshold and the privileged group
    is lowered below it; outside, the score decides."""
    inside = (y_prob >= threshold - theta) & (y_prob <= threshold + theta)
    decided = (y_prob >= threshold).astype(int)
    decided[inside & (groups == unprivileged)] = 1
    decided[inside & (groups != unprivileged)] = 0
    return decided


def test_rejection_option_predict_applies_the_rule_to_every_row():
    y_true, y_prob, groups = _roc_data()
    roc = _quiet(
        RejectionOptionClassifier(theta=0.1).fit,
        y_true=y_true,
        y_prob=y_prob,
        sensitive_attr=groups,
    )
    assert list(roc.detected_unprivileged_groups_) == ["b"]

    predicted = _quiet(roc.predict, y_prob, groups)
    assert predicted.dtype.kind == "i"
    np.testing.assert_array_equal(predicted, _expected_roc(y_prob, groups, "b"))

    # The threshold argument is honoured: at 0.7 the critical region is
    # [0.6, 0.8] and nothing below 0.6 can be a positive.
    at_07 = _quiet(roc.predict, y_prob, groups, threshold=0.7)
    assert int(at_07[y_prob < 0.6].sum()) == 0
    assert int(at_07[(y_prob > 0.8)].sum()) == int((y_prob > 0.8).sum())


def test_rejection_option_predict_refuses_to_decide_unscored_or_unseen_rows():
    """REFUSAL. RejectionOptionClassifier.predict on a row with no score and on
    a group it never saw at fit time: NaN in a float array, with a warning,
    never the hard 0 (a measured rejection) that `nan >= t` used to produce."""
    y_true, y_prob, groups = _roc_data()
    roc = _quiet(
        RejectionOptionClassifier(theta=0.1).fit,
        y_true=y_true,
        y_prob=y_prob,
        sensitive_attr=groups,
    )

    scores = y_prob.copy()
    scores[3] = np.nan
    unseen = groups.copy()
    unseen[7] = "c"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predicted = roc.predict(scores, unseen)

    assert predicted.dtype.kind == "f"
    assert math.isnan(predicted[3]) and math.isnan(predicted[7])
    assert int(np.isnan(predicted).sum()) == 2
    expected = _expected_roc(y_prob, groups, "b").astype(float)
    keep = ~np.isnan(predicted)
    np.testing.assert_array_equal(predicted[keep], expected[keep])
    assert any("no decision was made" in str(w.message) for w in caught)


# ---------------------------------------------------------------------------
# ThresholdOptimizer.fit
# ---------------------------------------------------------------------------


def _gap_data(n: int = 400):
    rng = np.random.default_rng(4)
    groups = np.array(["a"] * (n // 2) + ["b"] * (n // 2))
    y_prob = np.clip(np.where(groups == "a", rng.beta(5, 3, n), rng.beta(3, 5, n)), 0.01, 0.99)
    y_true = (rng.random(n) < y_prob).astype(int)
    return y_true, y_prob, groups


def test_threshold_optimizer_fit_reports_the_gap_of_the_threshold_it_chose():
    y_true, y_prob, groups = _gap_data()
    opt = _quiet(
        ThresholdOptimizer(constraint="demographic_parity", n_thresholds=25).fit,
        y_true=y_true,
        y_prob=y_prob,
        sensitive_attr=groups,
    )
    result = opt.result_
    t = result.global_threshold
    decided = (y_prob >= t).astype(int)
    # Independently: the parity gap and the accuracy at the chosen threshold.
    gap = abs(decided[groups == "a"].mean() - decided[groups == "b"].mean())
    assert result.constraint_violations[0].violation == pytest.approx(gap)
    assert result.performance_metrics["accuracy"] == pytest.approx(
        float((decided == y_true).mean())
    )
    assert isinstance(result.is_feasible, bool)
    assert result.optimization_details["constraint_measured"] is True
    assert result.group_thresholds == {"a": t, "b": t}


def test_threshold_optimizer_fit_does_not_assess_a_single_group():
    """REFUSAL. ThresholdOptimizer.fit with one group: the parity violation is
    NaN and feasibility is None (not assessed), never False or True."""
    y_true, y_prob, _ = _gap_data()
    opt = _quiet(
        ThresholdOptimizer(constraint="demographic_parity", n_thresholds=25).fit,
        y_true=y_true,
        y_prob=y_prob,
        sensitive_attr=np.array(["a"] * len(y_true)),
    )
    assert opt.result_.is_feasible is None
    assert math.isnan(opt.result_.constraint_violations[0].violation)
    assert opt.result_.optimization_details["constraint_measured"] is False
    assert "Feasible: not assessed" in opt.result_.summary()


# ---------------------------------------------------------------------------
# BiasAuditReport.summary
# ---------------------------------------------------------------------------


def _biased_frame(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    g = rng.choice(["male", "female"], size=n)
    approved = np.where(g == "male", rng.random(n) < 0.85, rng.random(n) < 0.15).astype(int)
    return pd.DataFrame({"gender": g, "approved": approved, "income": rng.normal(50_000, 5_000, n)})


def test_bias_audit_report_summary_prints_the_measured_findings():
    report = _quiet(
        BiasDetector(
            _biased_frame(), protected_attributes=["gender"], outcome_column="approved"
        ).full_audit
    )
    text = report.summary()

    assert report.overall_risk_score > 0.0, "the 85 % / 15 % split found nothing"
    assert f"Overall Risk Score: {report.overall_risk_score:.1%}" in text
    assert f"Statistical Disparities: {len(report.disparity_findings)}" in text
    assert len(report.disparity_findings) >= 1
    assert "Dataset: 600 rows" in text
    assert "measures nothing" not in text and "not a measurement of low risk" not in text


def test_bias_audit_report_summary_says_a_zero_measured_nothing():
    """REFUSAL. BiasAuditReport.summary of a two-row audit where every module
    refused: the 0.0% is printed beside the sentence that it measures nothing."""
    frame = pd.DataFrame({"gender": ["M", "F"], "approved": [1, 0], "income": [50_000, 52_000]})
    text = _quiet(
        BiasDetector(frame, protected_attributes=["gender"], outcome_column="approved").full_audit
    ).summary()
    assert "Overall Risk Score: 0.0%" in text
    assert "none of them assessed anything" in text
    assert "not a measurement of low risk" in text


# ---------------------------------------------------------------------------
# CorrelationResult.to_dict
# ---------------------------------------------------------------------------


def test_correlation_result_to_dict_carries_a_measured_association():
    rng = np.random.default_rng(8)
    x = rng.normal(size=300)
    y = 0.6 * x + rng.normal(size=300)
    r = float(np.corrcoef(x, y)[0, 1])
    payload = CorrelationResult(
        feature="zip",
        protected_attribute="race",
        correlation=r,
        correlation_type=CorrelationType.PEARSON,
        pvalue=1e-12,
        mutual_information=0.0,
        cramers_v=0.31,
        sample_size=300,
    ).to_dict()
    assert payload["correlation"] == pytest.approx(r)
    assert 0.4 < payload["correlation"] < 0.7
    assert payload["correlation_type"] == "pearson"
    # A measured zero stays a zero: it is evidence of independence.
    assert payload["mutual_information"] == pytest.approx(0.0, abs=1e-12)
    assert payload["cramers_v"] == pytest.approx(0.31)
    assert payload["sample_size"] == 300


def test_correlation_result_to_dict_keeps_what_was_not_computed():
    """REFUSAL. CorrelationResult.to_dict for an undefined correlation (a
    constant feature) with no p-value and no mutual information: NaN and None
    survive, never 0.0 (which would read as measured independence)."""
    payload = CorrelationResult(
        feature="const",
        protected_attribute="race",
        correlation=float("nan"),
        correlation_type=CorrelationType.PEARSON,
    ).to_dict()
    assert payload["correlation"] is None
    assert payload["pvalue"] is None
    assert payload["mutual_information"] is None
    assert payload["cramers_v"] is None
    assert payload["sample_size"] == 0


# ---------------------------------------------------------------------------
# FairRepresentationTransformer.transform
# ---------------------------------------------------------------------------


def _representation_frame(n: int = 120):
    rng = np.random.default_rng(0)
    gender = np.array(["a"] * (n // 2) + ["b"] * (n - n // 2))
    return pd.DataFrame(
        {
            "proxy": np.where(gender == "a", 0.0, 6.0) + rng.normal(0, 1.0, n),
            "clean": rng.normal(0, 1.0, n),
            "gender": gender,
        }
    )


def _encode_by_hand(transformer, frame):
    torch = pytest.importorskip("torch")
    x = frame[transformer._numeric_features].to_numpy(dtype=float)  # noqa: SLF001
    xs = (x - transformer._feature_mu) / transformer._feature_sd  # noqa: SLF001
    with torch.no_grad():
        return transformer._encoder(torch.tensor(xs, dtype=torch.float32)).numpy()  # noqa: SLF001


def test_fair_representation_transform_is_the_fitted_encoder_on_standardised_input():
    pytest.importorskip("torch")
    frame = _representation_frame()
    transformer = _quiet(
        FairRepresentationTransformer(
            protected_attributes=["gender"], representation_dim=2, epochs=5
        ).fit,
        frame,
    )
    z = transformer.transform(frame)
    np.testing.assert_allclose(
        z.to_numpy(), _encode_by_hand(transformer, frame), rtol=1e-6, atol=1e-6
    )
    assert transformer.transform_result["n_values_imputed"] == 0
    assert float(np.ptp(z.to_numpy())) > 0.1, "the representation is a constant"


def test_fair_representation_transform_refuses_a_missing_column_and_counts_a_hole():
    """REFUSAL. FairRepresentationTransformer.transform without a fitted column
    raises; a missing VALUE is imputed with the fit-time mean (not 0.0, which
    is an observation several sd out), counted, and warned about."""
    pytest.importorskip("torch")
    frame = _representation_frame()
    transformer = _quiet(
        FairRepresentationTransformer(
            protected_attributes=["gender"], representation_dim=2, epochs=5
        ).fit,
        frame,
    )
    with pytest.raises(ValueError, match="absent"):
        transformer.transform(frame.drop(columns=["proxy"]))

    holed = frame.copy()
    holed.loc[holed.index[:3], "proxy"] = np.nan
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        z = transformer.transform(holed)
    assert transformer.transform_result["n_values_imputed"] == 3
    assert any("fit-time mean" in str(w.message) for w in caught)
    filled = holed.copy()
    mu = dict(zip(transformer._numeric_features, transformer._feature_mu))  # noqa: SLF001
    filled["proxy"] = filled["proxy"].fillna(mu["proxy"])
    np.testing.assert_allclose(
        z.to_numpy(), _encode_by_hand(transformer, filled), rtol=1e-6, atol=1e-6
    )


# ---------------------------------------------------------------------------
# IntersectionalTransformer.transform
# ---------------------------------------------------------------------------


def _intersectional_frame(lone_row: bool = False):
    rng = np.random.default_rng(11)
    parts = [
        pd.DataFrame({"gender": g, "race": a, "score": rng.normal(mu, sd, 40)})
        for g, a, mu, sd in [("f", "x", 9.6, 2.0), ("f", "y", 14.8, 3.0), ("m", "x", -0.5, 1.0)]
    ]
    if lone_row:
        parts.append(pd.DataFrame({"gender": ["z"], "race": ["x"], "score": [999.0]}))
    return pd.concat(parts, ignore_index=True)


def test_intersectional_transform_standardises_within_each_intersection():
    frame = _intersectional_frame()
    transformer = IntersectionalTransformer(
        protected_attributes=["gender", "race"], min_group_size=1
    )
    out = _quiet(transformer.fit_transform, frame)

    # Independently: z within the intersection (sample sd), mapped onto the
    # pooled mean and population sd of the column.
    score = frame["score"].to_numpy()
    cell = frame["gender"] + "|" + frame["race"]
    stats = frame.groupby(cell)["score"].agg(["mean", "std"])
    z = (score - stats.loc[cell, "mean"].to_numpy()) / stats.loc[cell, "std"].to_numpy()
    expected = z * score.std() + score.mean()
    np.testing.assert_allclose(out["score"].to_numpy(), expected, rtol=1e-9)
    assert transformer.rows_not_transformed_.tolist() == []
    # Each intersection now shares one mean, which is what the transform claims.
    means = out["score"].groupby(cell.to_numpy()).mean()
    assert float(means.max() - means.min()) == pytest.approx(0.0, abs=1e-9)


def test_intersectional_transform_counts_a_row_it_could_not_standardise():
    """REFUSAL. IntersectionalTransformer.transform with a one-row intersection
    (no sample sd): the row is left raw, counted in rows_not_transformed_, and
    warned about, never quietly passed off as transformed."""
    frame = _intersectional_frame(lone_row=True)
    transformer = IntersectionalTransformer(
        protected_attributes=["gender", "race"], min_group_size=1
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = transformer.fit_transform(frame)
    assert out["score"].iloc[-1] == pytest.approx(999.0)
    assert transformer.rows_not_transformed_.tolist() == [len(frame) - 1]
    assert transformer.fit_result.fit_metrics["n_rows_not_transformed"] == 1
    assert any("UNTRANSFORMED" in str(w.message) for w in caught)

    holed = _intersectional_frame()
    holed.loc[0, "score"] = np.nan
    transformer = IntersectionalTransformer(
        protected_attributes=["gender", "race"], min_group_size=1
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = transformer.fit_transform(holed)
    assert math.isnan(out["score"].iloc[0])
    assert transformer.rows_not_transformed_.tolist() == [0]
    assert transformer.fit_result.fit_metrics["n_values_not_finite"] == 1


# ---------------------------------------------------------------------------
# plot_feature_correlation_matrix
# ---------------------------------------------------------------------------


def _heatmap_cells(axes):
    meshes = [c for c in axes.collections if hasattr(c, "get_array")]
    assert meshes, "the heatmap drew no mesh"
    return np.ma.asarray(meshes[0].get_array())


@pytest.fixture
def _plotting():
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("seaborn")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vfairness.preprocessing.feature_engineering import visualization

    yield visualization
    plt.close("all")


def test_plot_feature_correlation_matrix_draws_the_measured_correlations(_plotting):
    rng = np.random.default_rng(2)
    x = rng.normal(size=400)
    frame = pd.DataFrame({"x": x, "y": 0.8 * x + rng.normal(size=400), "z": rng.normal(size=400)})
    axes = _quiet(_plotting.plot_feature_correlation_matrix, frame, feature_columns=["x", "y", "z"])
    cells = _heatmap_cells(axes)
    assert np.ma.count_masked(cells) == 0
    np.testing.assert_allclose(
        np.asarray(cells).reshape(3, 3), np.corrcoef(frame.to_numpy().T), atol=1e-9
    )


def test_plot_feature_correlation_matrix_leaves_unmeasurable_cells_blank(_plotting):
    """REFUSAL. plot_feature_correlation_matrix with a constant feature and a
    feature sharing only five rows with the others: those cells are masked
    (blank), never painted as a measured 0.0, and the features stay on the axis."""
    rng = np.random.default_rng(2)
    sparse = np.full(400, np.nan)
    sparse[:5] = rng.normal(size=5)
    frame = pd.DataFrame({"x": rng.normal(size=400), "const": 1.0, "sparse": sparse})
    axes = _quiet(
        _plotting.plot_feature_correlation_matrix, frame, feature_columns=["x", "const", "sparse"]
    )
    cells = _heatmap_cells(axes).reshape(3, 3)

    assert not np.ma.is_masked(cells[0, 0]), "a feature against itself is measurable"
    for i, j in [(0, 1), (1, 0), (0, 2), (2, 0), (1, 1), (1, 2), (2, 1)]:
        assert np.ma.is_masked(cells[i, j]), f"cell {(i, j)} carries a number"
    assert [t.get_text() for t in axes.get_xticklabels()] == ["x", "const", "sparse"]
