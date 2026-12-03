"""In-processing estimators read a DataFrame of features as a feature matrix.

Found 2026-12-03 while documenting 0.3.0: FairClassifier, FairRegressor,
ExponentiatedGradient, GridSearch and FairnessTrainingAnalyzer passed X through
``coerce_to_array``, which reads ONE column. A DataFrame with two or more feature
columns raised "X is a DataFrame with 2 columns. Use a Series or specify a single
column.", and a one-column DataFrame was flattened to the 1-D array scikit-learn
rejects. A DataFrame is now read as its 2-D values (``coerce_to_matrix``); an
ndarray goes through unchanged, so the controls below hold the old path.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from vfairness.evaluation.vfairness_metrics._validation import coerce_to_matrix
from vfairness.in_processing import ExponentiatedGradient, FairClassifier
from vfairness.in_processing.analyzer import FairnessTrainingAnalyzer
from vfairness.in_processing.constraints.reductions import GridSearch
from vfairness.in_processing.wrappers.sklearn_wrappers import FairRegressor


def _data(n: int = 400, seed: int = 3):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"income": rng.normal(size=n), "tenure": rng.normal(size=n)})
    group = rng.choice(["f", "m"], n)
    shift = np.where(group == "m", 0.6, 0.0)
    y_cls = (
        (frame["income"] + 0.5 * frame["tenure"] + shift + rng.normal(0, 0.5, n) > 0)
        .astype(int)
        .to_numpy()
    )
    y_reg = (2 * frame["income"] - frame["tenure"] + shift + rng.normal(0, 0.3, n)).to_numpy()
    return frame, group, y_cls, y_reg


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def test_the_helper_keeps_every_column_of_a_frame():
    frame, _, _, _ = _data()
    assert coerce_to_matrix(frame).shape == (400, 2)
    assert coerce_to_matrix(frame[["income"]]).shape == (400, 1)


def test_control_the_helper_leaves_an_ndarray_as_it_is():
    arr = np.arange(12.0).reshape(6, 2)
    assert coerce_to_matrix(arr) is arr
    flat = np.arange(6.0)
    assert coerce_to_matrix(flat).shape == (6,)


def test_fair_classifier_fits_and_predicts_on_a_frame_as_on_its_values():
    frame, group, y, _ = _data()
    on_frame = _quiet(FairClassifier(LogisticRegression()).fit, frame, y, sensitive_attr=group)
    on_values = _quiet(
        FairClassifier(LogisticRegression()).fit, frame.to_numpy(), y, sensitive_attr=group
    )
    p_frame = _quiet(on_frame.predict, frame)
    p_values = _quiet(on_values.predict, frame.to_numpy())
    np.testing.assert_array_equal(p_frame, p_values)
    np.testing.assert_allclose(
        _quiet(on_frame.predict_proba, frame), _quiet(on_values.predict_proba, frame.to_numpy())
    )
    np.testing.assert_array_equal(
        _quiet(on_frame.predict_with_sensitive_attr, frame, sensitive_attr=group),
        _quiet(on_values.predict_with_sensitive_attr, frame.to_numpy(), sensitive_attr=group),
    )
    assert _quiet(on_frame.score, frame, y) == pytest.approx(
        _quiet(on_values.score, frame.to_numpy(), y)
    )


def test_a_one_feature_frame_fits_like_a_one_column_matrix():
    frame, group, y, _ = _data()
    one = frame[["income"]]
    on_frame = _quiet(FairClassifier(LogisticRegression()).fit, one, y, sensitive_attr=group)
    on_values = _quiet(
        FairClassifier(LogisticRegression()).fit, one.to_numpy(), y, sensitive_attr=group
    )
    np.testing.assert_array_equal(
        _quiet(on_frame.predict, one), _quiet(on_values.predict, one.to_numpy())
    )


def test_fair_regressor_fits_and_predicts_on_a_frame_as_on_its_values():
    frame, group, _, y = _data()
    on_frame = _quiet(FairRegressor(LinearRegression()).fit, frame, y, sensitive_attr=group)
    on_values = _quiet(
        FairRegressor(LinearRegression()).fit, frame.to_numpy(), y, sensitive_attr=group
    )
    np.testing.assert_allclose(
        _quiet(on_frame.predict, frame), _quiet(on_values.predict, frame.to_numpy())
    )
    np.testing.assert_allclose(
        _quiet(on_frame.predict_with_sensitive_attr, frame, sensitive_attr=group),
        _quiet(on_values.predict_with_sensitive_attr, frame.to_numpy(), sensitive_attr=group),
    )
    assert _quiet(on_frame.score, frame, y) == pytest.approx(
        _quiet(on_values.score, frame.to_numpy(), y)
    )


@pytest.mark.parametrize("reduction", [ExponentiatedGradient, GridSearch])
def test_reductions_fit_on_a_frame_as_on_its_values(reduction):
    frame, group, y, _ = _data()
    kwargs = (
        {"max_iterations": 10} if reduction is ExponentiatedGradient else {"n_lambda_values": 5}
    )
    on_frame = reduction(LogisticRegression(), "demographic_parity", **kwargs)
    on_values = reduction(LogisticRegression(), "demographic_parity", **kwargs)
    _quiet(on_frame.fit, frame, y, sensitive_attr=group)
    _quiet(on_values.fit, frame.to_numpy(), y, sensitive_attr=group)
    np.testing.assert_array_equal(
        np.asarray(_quiet(on_frame.predict, frame.to_numpy())),
        np.asarray(_quiet(on_values.predict, frame.to_numpy())),
    )


def test_the_training_analyzer_keeps_the_frame_two_dimensional():
    frame, group, y, _ = _data()
    analyzer = FairnessTrainingAnalyzer(frame, y, group)
    assert analyzer.X.shape == (400, 2)
