"""G-25: proxy use read on the audited model, apart from association.

Before this change a feature associated with a protected attribute was
reported as a proxy whether or not the model used it: the bias audit had no
way to take a model, and the decomposition that can tell the two apart
(``fairness_decomposition``) was never called by it. Direct use of the
attribute itself (the counterfactual flip) lived only in Pulse.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics.fairness_decomposition import fairness_decomposition
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import (
    PROXY_USE_STATES,
    BiasDetector,
    assess_proxy_use,
)
from vfairness.preprocessing.bias_detection.proxy_use import (
    STATE_COULD_NOT_CHECK,
    STATE_NO_MODEL_ACCESS,
    STATE_NOT_USED,
    STATE_USED,
    STATE_USED_DECLARED_LEGITIMATE,
    _state,
)


def _frame(n: int = 1500, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    race = rng.choice(["a", "b"], n)
    agree = rng.random(n) < 0.8
    zip_score = np.where(agree, race == "a", race != "a").astype(float) + rng.normal(0, 0.3, n)
    return pd.DataFrame(
        {
            "race": race,
            "zip_score": zip_score,
            "income": rng.normal(size=n),
            "district": np.where(zip_score > 0.5, "north", "south"),
        }
    )


def _uses(f: pd.DataFrame) -> np.ndarray:
    return 1 / (1 + np.exp(-(2 * f["zip_score"].to_numpy() + f["income"].to_numpy())))


def _ignores(f: pd.DataFrame) -> np.ndarray:
    return 1 / (1 + np.exp(-f["income"].to_numpy()))


def _features(res):
    return {f["feature"]: f for f in res["features"]}


def test_a_proxy_the_model_uses_is_used_and_one_it_ignores_is_not():
    df = _frame()
    used = assess_proxy_use(df, "race", {"zip_score": 0.6}, _uses, ["zip_score", "income"])
    assert used["status"] == "measured" and used["model_access"] is True
    z = _features(used)["zip_score"]
    assert z["state"] == STATE_USED and z["in_model"] is True
    assert z["share"] > 0.5 and z["contribution_ci"][0] > 0
    assert "zip_score" in used["decomposition"]["flagged_by_decomposition"]
    assert used["decomposition"]["additivity_verified"] is True

    ignored = assess_proxy_use(df, "race", {"zip_score": 0.6}, _ignores, ["zip_score", "income"])
    z = _features(ignored)["zip_score"]
    assert z["state"] == STATE_NOT_USED
    assert z["contribution"] == pytest.approx(0.0, abs=1e-12)


def test_a_candidate_the_model_does_not_take_is_not_used_by_construction():
    res = assess_proxy_use(_frame(), "race", {"zip_score": 0.6}, _ignores, ["income"])
    z = _features(res)["zip_score"]
    assert z["state"] == STATE_NOT_USED and z["in_model"] is False
    assert "not a model input" in z["reason"]


def test_a_used_proxy_the_user_declared_legitimate_says_so():
    res = assess_proxy_use(
        _frame(),
        "race",
        {"zip_score": 0.6},
        _uses,
        ["zip_score", "income"],
        declared_legitimate={"zip_score": "delivery cost depends on it"},
    )
    z = _features(res)["zip_score"]
    assert z["state"] == STATE_USED_DECLARED_LEGITIMATE
    assert "delivery cost" in z["reason"] and z["declared_legitimate"]


def test_without_a_model_the_proxy_is_recorded_as_unchecked():
    res = assess_proxy_use(_frame(), "race", {"zip_score": 0.6})
    assert res["status"] == "not_run" and res["model_access"] is False
    assert _features(res)["zip_score"]["state"] == STATE_NO_MODEL_ACCESS


def test_a_categorical_model_input_is_passed_as_its_categories():
    seen = []

    def by_district(f):
        seen.append(set(f["district"].dropna().unique()))
        return np.where(f["district"] == "north", 0.8, 0.3)

    res = assess_proxy_use(_frame(), "race", {"district": 0.5}, by_district, ["district", "income"])
    assert _features(res)["district"]["state"] == STATE_USED
    # Every call saw real categories, never a code or a fractional reference.
    assert all(s <= {"north", "south"} for s in seen)


def test_direct_use_of_the_attribute_is_reported_apart():
    df = _frame()

    def on_race(f):
        return 0.2 * _ignores(f) + 0.7 * (f["race"] == "a").to_numpy()

    res = assess_proxy_use(df, "race", {"zip_score": 0.6}, on_race, ["race", "zip_score", "income"])
    du = res["direct_use"]
    assert du["status"] == "measured"
    assert du["per_attribute"][0]["flip_rate"] > 0.5
    # The proxy carries none of it: the model reads the attribute itself.
    assert _features(res)["zip_score"]["state"] == STATE_NOT_USED
    none = assess_proxy_use(df, "race", {"zip_score": 0.6}, _uses, ["zip_score", "income"])
    assert none["direct_use"]["not_applicable"] is True


def test_a_model_that_cannot_be_read_is_could_not_check_never_not_used():
    df = _frame()
    res = assess_proxy_use(
        df, "race", {"zip_score": 0.6}, lambda f: np.full(len(f), np.nan), ["zip_score", "income"]
    )
    assert res["status"] == "could_not_check"
    assert _features(res)["zip_score"]["state"] == STATE_COULD_NOT_CHECK
    assert "not a finite number" in res["reason"]
    res = assess_proxy_use(df, "race", {"zip_score": 0.6}, _uses, ["zip_score", "missing_col"])
    assert res["status"] == "could_not_check" and "missing_col" in res["reason"]


def test_an_interval_across_zero_or_the_bar_is_not_settled():
    # (contribution, interval, gross difference, bar, group) -> state.
    assert _state(0.05, [0.01, 0.09], 0.2, 0.10, "'a'")[0] == STATE_USED
    # Pushing toward the other group is use as well (offset by another input).
    assert _state(-0.05, [-0.09, -0.01], 0.2, 0.10, "'b'")[0] == STATE_USED
    assert _state(0.01, [-0.01, 0.015], 0.2, 0.10, "'a'")[0] == STATE_NOT_USED
    assert _state(0.03, [-0.01, 0.07], 0.2, 0.10, "'a'")[0] == STATE_COULD_NOT_CHECK
    assert _state(0.01, [0.001, 0.03], 0.2, 0.10, "'a'")[0] == STATE_COULD_NOT_CHECK
    assert _state(0.0, [0.0, 0.0], 0.0, 0.10, "'a'")[0] == STATE_NOT_USED
    assert _state(0.0, None, float("nan"), 0.10, "'a'")[0] == STATE_COULD_NOT_CHECK
    assert set(PROXY_USE_STATES) >= {STATE_USED, STATE_NOT_USED, STATE_NO_MODEL_ACCESS}


def test_a_proxy_offset_by_another_input_is_still_used():
    # zip pushes toward 'a', a chance income gap the other way: the net gap is
    # near zero and its direction unsettled, and zip is still used.
    rng = np.random.default_rng(0)
    n = 800
    race = np.array(["a", "b"] * (n // 2), dtype=object)
    zip_score = (race == "a").astype(float) + rng.normal(0, 0.5, n)
    income = (race == "b").astype(float) * 0.6 + rng.normal(size=n)
    df = pd.DataFrame({"race": race, "zip_score": zip_score, "income": income})

    def model(f):
        return 0.6 * f["zip_score"].to_numpy() + f["income"].to_numpy()

    res = assess_proxy_use(df, "race", {"zip_score": 0.7}, model, ["zip_score", "income"])
    z = _features(res)["zip_score"]
    assert abs(res["decomposition"]["total_disparity"]) < abs(z["contribution"])
    assert z["state"] == STATE_USED and z["toward_group"] == "a"


# ── the bootstrap on fairness_decomposition ──────────────────────────────


def test_decomposition_intervals_are_off_by_default_and_hold_the_point():
    df = _frame(600)
    X = df[["zip_score", "income"]].to_numpy()

    def model(x):
        return 1 / (1 + np.exp(-(2 * x[:, 0] + x[:, 1])))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = fairness_decomposition(model, X, df["race"].to_numpy(), ["zip_score", "income"])
        boot = fairness_decomposition(
            model, X, df["race"].to_numpy(), ["zip_score", "income"], n_bootstrap=300
        )
    assert (
        plain.n_bootstrap == 0 and plain.per_feature_ci == {} and plain.total_disparity_ci is None
    )
    assert plain.per_feature == boot.per_feature
    lo, hi = boot.total_disparity_ci
    assert lo < boot.total_disparity < hi
    for name, (a, b) in boot.per_feature_ci.items():
        assert a <= boot.per_feature[name] <= b
    s_lo, s_hi = boot.per_feature_share_ci["zip_score"]
    assert s_lo <= boot.per_feature["zip_score"] / boot.total_disparity <= s_hi
    assert any("bootstrap" in n for n in boot.notes)


def test_a_share_interval_is_withheld_when_the_gap_changes_side():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 2))
    g = rng.choice(["a", "b"], 400)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fairness_decomposition(
            lambda x: x[:, 1], X, g, ["f0", "f1"], n_bootstrap=400, max_rows=400
        )
    assert res.total_disparity_ci[0] < 0 < res.total_disparity_ci[1]
    assert res.per_feature_share_ci == {"f0": None, "f1": None}
    assert res.per_feature_ci["f1"] is not None
    # The interval has the width of the two groups' sampling error together.
    m = [res.group_advantaged, res.group_disadvantaged]
    se = np.sqrt(sum(X[g == k, 1].var(ddof=1) / (g == k).sum() for k in m))
    lo, hi = res.total_disparity_ci
    assert (hi - lo) / 2 == pytest.approx(1.96 * se, rel=0.2)


# ── in the bias audit ────────────────────────────────────────────────────


def _audit(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BiasDetector(df, ["race"], **kw).full_audit(include_historical=False)


def test_the_audit_reads_proxy_use_on_the_proxies_its_screen_found():
    df = _frame()
    df["pred"] = (_uses(df) > 0.5).astype(int)
    report = _audit(
        df, prediction_column="pred", predict_fn=_uses, model_features=["zip_score", "income"]
    )
    assert "proxy_use" in report.modules_run
    pu = report.proxy_use
    assert pu["status"] == "measured" and pu["model_access"] is True
    screened = {p.feature for p in report.proxy_findings if p.protected_attribute == "race"}
    states = _features(pu["attributes"]["race"])
    assert set(states) == screened - {"race"}
    assert states["zip_score"]["state"] == STATE_USED
    json.dumps(report.to_dict(), default=str)


def test_the_audit_without_a_model_records_could_be_a_proxy():
    df = _frame()
    report = _audit(df)
    pu = report.proxy_use
    assert pu["status"] == "not_run" and "no model access" in pu["reason"]
    assert "proxy_use" not in report.modules_run
    assert _features(pu["attributes"]["race"])["zip_score"]["state"] == STATE_NO_MODEL_ACCESS
    off = BiasDetector(df, ["race"]).full_audit(include_historical=False, include_proxies=False)
    assert off.proxy_use["status"] == "not_run" and "did not run" in off.proxy_use["reason"]


def test_a_legitimate_factor_counts_as_declared():
    df = _frame()
    df["approved"] = (_uses(df) > 0.5).astype(int)
    report = _audit(
        df,
        prediction_column="approved",
        predict_fn=_uses,
        model_features=["zip_score", "income"],
        legitimate_factors=["zip_score"],
        feature_columns=["zip_score", "income", "district"],
    )
    z = _features(report.proxy_use["attributes"]["race"])["zip_score"]
    assert z["state"] == STATE_USED_DECLARED_LEGITIMATE


def test_a_model_without_its_features_is_refused():
    with pytest.raises(ConfigurationError, match="model_features"):
        BiasDetector(_frame(), ["race"], predict_fn=_uses)
    with pytest.raises(ConfigurationError, match="not columns"):
        BiasDetector(_frame(), ["race"], predict_fn=_uses, model_features=["nope"])
