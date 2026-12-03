"""G2-R3 re-audit fixes: fairness_decomposition, knn_consistency, the BCa jackknife.

fairness_decomposition (1) read a row with no group label as a group named
'nan' or 'None' and graded it, (2) merged the labels 1 and '1' through
np.asarray, and (3) still graded sampling noise past its 8-row floor: a model
blind to the group read high or critical in 12 of 40 seeds with an 8-row third
group and 17 of 40 at 8 + 8 rows. knn_consistency checked its floors against the
rows supplied while only ``sample_cap`` of them were evaluated, and
``bootstrap_ci(method='bca')`` raised numpy's percentile error when the
jackknife was undefined.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.evaluation.vfairness_metrics._statistics import bootstrap_ci
from vfairness.evaluation.vfairness_metrics.fairness_decomposition import (
    _grade,
    fairness_decomposition,
)
from vfairness.evaluation.vfairness_metrics.individual import knn_consistency
from vfairness.exceptions import ConfigurationError


def _predict(X):
    X = np.asarray(X, dtype=float)
    return 1.0 / (1.0 + np.exp(-(X[:, 0] + 0.5 * X[:, 1])))


def _decompose(X, groups, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fairness_decomposition(_predict, X, groups, n_permutations=3, max_rows=5000, **kw)


def _strict(result):
    return json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, allow_nan=False)


# Absent group labels


@pytest.mark.parametrize(
    "absent", [np.nan, None, pd.NA, "", "  ", "nan", "None", np.float32("nan")]
)
def test_a_row_without_a_group_label_is_no_group(absent):
    X = np.random.default_rng(0).normal(size=(430, 2))
    X[400:, 0] += 1.5  # the unlabelled rows score high: they were read as the advantaged group
    g = np.array(["a"] * 200 + ["b"] * 200 + [absent] * 30, dtype=object)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = fairness_decomposition(_predict, X, g, n_permutations=3, max_rows=5000)
    assert {r.group_advantaged, r.group_disadvantaged} == {"a", "b"}
    assert r.n_rows_without_group == 30 and r.n == 400 and r.n_rows_supplied == 430
    preds = _predict(X[:400])
    expected = abs(preds[:200].mean() - preds[200:400].mean())
    assert abs(r.total_disparity) == pytest.approx(expected, abs=1e-9)
    assert any("30 row(s) with no group label" in n for n in r.notes)
    assert any("30 of 430 row(s) have no group label" in str(w.message) for w in caught)
    _strict(r)


def test_a_pandas_string_column_with_na_is_read():
    X = np.random.default_rng(1).normal(size=(430, 2))
    s = pd.Series(["a"] * 200 + ["b"] * 200 + [pd.NA] * 30, dtype="string")
    r = _decompose(X, s)
    assert r.n_rows_without_group == 30
    assert {r.group_advantaged, r.group_disadvantaged} == {"a", "b"}


def test_control_labelled_rows_count_no_absent_rows():
    X = np.random.default_rng(2).normal(size=(400, 2))
    r = _decompose(X, ["a"] * 200 + ["b"] * 200)
    assert r.n_rows_without_group == 0 and r.n == 400
    assert not any("no group label" in n for n in r.notes)


def test_every_row_unlabelled_is_could_not_check():
    X = np.random.default_rng(3).normal(size=(40, 2))
    with pytest.raises(ValueError, match="COULD NOT CHECK: all 40 rows have no group label"):
        _decompose(X, [None] * 20 + [np.nan] * 20)


# Label types


def test_labels_1_and_text_1_are_two_groups():
    X = np.random.default_rng(4).normal(size=(400, 2))
    X[200:, 0] += 2.0
    r = _decompose(X, [1] * 200 + ["1"] * 200)
    assert (r.group_advantaged, r.group_disadvantaged) == ("'1'", "1")
    preds = _predict(X)
    assert r.total_disparity == pytest.approx(preds[200:].mean() - preds[:200].mean(), abs=1e-9)
    assert r.n_advantaged == 200 and r.n_disadvantaged == 200


def test_control_a_column_of_one_type_keeps_plain_names():
    X = np.random.default_rng(4).normal(size=(400, 2))
    X[200:, 0] += 2.0
    r = _decompose(X, np.array([1] * 200 + [2] * 200))
    assert (r.group_advantaged, r.group_disadvantaged) == ("2", "1")


def test_a_small_text_group_beside_an_integer_group_stays_apart():
    # Merged, 1 and '1' made one group of 10 rows above the floor of 8; apart, each
    # holds 5 and only the group 0 is left, so nothing can be compared.
    X = np.random.default_rng(5).normal(size=(210, 2))
    with pytest.raises(ValueError, match="fewer than two groups"):
        _decompose(X, [0] * 200 + [1] * 5 + ["1"] * 5)


# Severity graded only where the uncertainty excludes the band below


def _blind(sizes, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(sum(sizes), 2))
    g = np.array(sum(([chr(97 + i)] * n for i, n in enumerate(sizes)), []), dtype=object)
    return _decompose(X, g, random_state=seed)


@pytest.mark.parametrize("sizes", [[200, 200, 8], [8, 8]])
def test_a_group_blind_model_is_never_graded_high_from_noise(sizes):
    graded_high = 0
    point_in_high_band = 0
    for seed in range(14):
        r = _blind(sizes, seed)
        _strict(r)
        graded_high += r.severity in ("high", "critical")
        # The same point the old rule graded by: at least one seed of these lands in
        # the high or critical band, so the fixture reaches the defect.
        point_in_high_band += _grade(r.total_disparity) in ("high", "critical")
        if r.severity == "not_graded":
            assert r.severity_reason and "does not exclude" in r.severity_reason
            assert "No severity is graded" in r.interpretation
            assert np.isfinite(r.total_disparity)
    assert point_in_high_band >= 1
    assert graded_high == 0


def test_a_group_blind_model_at_200_rows_is_not_graded_medium():
    for seed in range(6):
        r = _blind([200, 200], seed)
        assert r.severity not in ("medium", "high", "critical"), (seed, r.severity)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_control_a_large_real_disparity_is_still_graded_critical(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(400, 2))
    X[200:, 0] += 2.0
    r = _decompose(X, ["a"] * 200 + ["b"] * 200)
    assert r.severity == "critical" and r.severity_reason is None
    preds = _predict(X)
    hi, lo = preds[200:], preds[:200]
    va, vd = hi.var(ddof=1) / 200, lo.var(ddof=1) / 200
    dof = (va + vd) ** 2 / (va**2 / 199 + vd**2 / 199)
    expected_lower = (hi.mean() - lo.mean()) - stats.t.ppf(0.975, dof) * np.sqrt(va + vd)
    assert r.disparity_lower_bound == pytest.approx(expected_lower, abs=1e-9)
    assert r.disparity_lower_bound >= 0.20


def test_a_disparity_without_sampling_spread_is_graded_from_its_value():
    X = np.column_stack([np.r_[np.zeros(20), np.ones(20)], np.zeros(40)])
    r = _decompose(X, ["a"] * 20 + ["b"] * 20)
    expected = _predict(np.array([[1.0, 0.0]]))[0] - _predict(np.array([[0.0, 0.0]]))[0]
    assert r.total_disparity == pytest.approx(expected)
    assert r.severity == "critical" and r.disparity_lower_bound == pytest.approx(expected)


# knn_consistency: the floors read the evaluated rows


def _knn_frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {"x": rng.normal(size=n), "z": rng.normal(size=n), "g": ["a", "b"] * (n // 2)}
    )
    return df, (df.x > 0).astype(int).to_numpy()


@pytest.mark.parametrize("cap", [0, 1, 2, 11])
def test_a_sample_cap_below_k_plus_two_is_not_a_reading(cap):
    df, dec = _knn_frame()
    r = knn_consistency(df, dec, ["g"], sample_cap=cap, min_rows=1)
    json.dumps(r, allow_nan=False)
    assert r["available"] is False and r["reason_code"] == "too_few_rows"
    assert "consistency" not in r and r["n_evaluated"] == cap
    assert f"sample_cap={cap} evaluates {cap} of the 300 rows" in r["reason"]
    assert "k + 2 = 12" in r["reason"]


def test_control_k_plus_two_evaluated_rows_is_a_reading():
    df, dec = _knn_frame()
    r = knn_consistency(df, dec, ["g"], sample_cap=12, min_rows=1)
    assert r["available"] is True and r["n_evaluated"] == 12 and r["k"] == 10
    assert 0.0 <= r["consistency"] <= 1.0


def test_the_row_floor_reads_the_evaluated_rows():
    df, dec = _knn_frame()
    r = knn_consistency(df, dec, ["g"], sample_cap=50)
    assert r["available"] is False and r["reason_code"] == "too_few_rows"
    assert "sample_cap=50 evaluates 50 of the 300" in r["reason"]


def test_control_a_sampled_reading_is_recomputed_exactly():
    df, dec = _knn_frame()
    r = knn_consistency(df, dec, ["g"], sample_cap=150)
    idx = np.sort(np.random.default_rng(0).choice(300, 150, replace=False))
    F = df[["x", "z"]].to_numpy(float)[idx]
    F = (F - F.mean(axis=0)) / F.std(axis=0)
    d2 = ((F[:, None, :] - F[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    nn = np.argsort(d2, axis=1)[:, :10]
    y = dec[idx]
    assert r["available"] is True and r["sampled"] is True
    assert r["consistency"] == pytest.approx(float((y[nn] == y[:, None]).mean()), abs=1e-12)


@pytest.mark.parametrize("cap", [1.5, True, -1, "200"])
def test_a_sample_cap_that_is_not_a_row_count_is_refused(cap):
    df, dec = _knn_frame()
    with pytest.raises(ConfigurationError, match="sample_cap must be a whole number"):
        knn_consistency(df, dec, ["g"], sample_cap=cap)


# BCa with an undefined jackknife


_N = 40
_X = np.random.default_rng(6).normal(size=_N)


@pytest.mark.parametrize(
    "statistic, words",
    [
        (lambda a: float(a.mean()) if len(a) == _N else float("nan"), "not a finite number on 40"),
        (lambda a: float(a.mean()) if len(a) == _N else float("inf"), "not a finite number on 40"),
        (lambda a: float(a.mean()) if len(a) == _N else 0.0, "same value on every leave-one-out"),
    ],
)
def test_bca_with_an_undefined_jackknife_is_could_not_check(statistic, words):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = bootstrap_ci(_X, statistic, 300, method="bca", random_state=6)
    assert np.isnan(r.lower_bound) and np.isnan(r.upper_bound)
    assert r.metadata["could_not_check"] is True and words in r.metadata["could_not_check_reason"]
    assert r.point_estimate == pytest.approx(_X.mean())
    assert any("No BCa interval was estimated" in str(w.message) for w in caught)
    _strict(r)


def test_control_bca_on_healthy_data_is_measured():
    x = np.random.default_rng(9).exponential(size=150)
    r = bootstrap_ci(x, np.median, 500, method="bca", random_state=9)
    assert np.isfinite(r.lower_bound) and np.isfinite(r.upper_bound)
    assert r.lower_bound < np.median(x) < r.upper_bound
    assert not r.metadata.get("could_not_check")
