"""G-25, Pulse half: with a supplied model, Pulse reads which features the
model uses to carry a protected attribute (the library's assess_proxy_use) and
marks its proxy screen with the result, within a stated scoring budget.

Before this change Pulse ran only the counterfactual flip with the model; a
proxy in the ProxyLeakage panel read "could be a proxy" whether or not the
model used it.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.operations.pulse import scoring as S
from vfairness.operations.pulse.orchestrator import _attach_proxy_use, run_pulse
from vfairness.operations.pulse.scoring import score_model_over_frame

WEIGHTS = {"zip_index": 1.5, "income": 1.0, "tenure": 0.0}


def _frame(n=400, seed=3):
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < 0.5, "female", "male").astype(object)
    return pd.DataFrame(
        {
            "gender": g,
            "zip_index": rng.normal(0, 1, n) + np.where(g == "female", -0.9, 0.0),
            "tenure": rng.normal(0, 1, n) + np.where(g == "female", -0.7, 0.0),
            "income": rng.normal(0, 1, n),
        }
    )


class Model:
    """A logistic model on named columns; counts its batch calls."""

    def __init__(self, weights=None):
        self.weights = weights or WEIGHTS
        self.calls = 0

    def __call__(self, _payload, model_cols):
        cols = list(model_cols)

        def predict(X):
            self.calls += 1
            X = np.asarray(X, dtype=float)
            z = sum(self.weights.get(c, 0.0) * X[:, j] for j, c in enumerate(cols))
            return 1.0 / (1.0 + np.exp(-z))

        return predict, "stub"


def _score(df, inputs, model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return score_model_over_frame(df, inputs, {"model_base64": "ZmFrZQ=="}, model)


def _states(block, attr="gender"):
    return {f["feature"]: f["state"] for f in block["attributes"][attr]["features"]}


def test_a_supplied_model_gets_a_proxy_use_reading_per_feature():
    inputs = {"protected_attributes": ["gender"], "feature_columns": list(WEIGHTS)}
    model = Model()
    _score(_frame(), inputs, model)
    block = inputs["_proxy_use"]
    assert block["available"] is True
    assert block["modelFeatures"] == ["zip_index", "income", "tenure"]
    states = _states(block)
    assert states["zip_index"] == "used_by_model"
    assert states["tenure"] == "not_used"
    reading = block["attributes"]["gender"]
    assert reading["status"] == "measured"
    assert reading["decomposition"]["additivityVerified"] is True
    used = next(f for f in reading["features"] if f["feature"] == "zip_index")
    assert used["contributionCi"][0] > 0 and used["towardGroup"] == "male"


def test_the_budget_is_stated_and_kept():
    inputs = {"protected_attributes": ["gender"], "feature_columns": list(WEIGHTS)}
    model = Model()
    _score(_frame(), inputs, model)
    budget = inputs["_proxy_use"]["budget"]
    assert budget["maxModelCalls"] == S._PROXY_USE_MAX_MODEL_CALLS
    assert budget["nPermutations"] == S._PROXY_USE_PERMUTATIONS
    assert budget["rowsPerCall"] == S._PROXY_USE_ROWS
    used = budget["modelCallsUsed"]
    # 25 permutations x 3 inputs, plus the reference call.
    assert 75 <= used <= 80
    assert used == inputs["_proxy_use"]["attributes"]["gender"]["modelCalls"]
    # base scoring (1 call) + proxy use; gender is not a model input: no flips.
    assert model.calls == 1 + used


def test_many_inputs_lower_the_permutations_and_an_attribute_over_budget_is_not_read(
    monkeypatch,
):
    monkeypatch.setattr(S, "_PROXY_USE_MAX_MODEL_CALLS", 60)
    df = _frame()
    df["region"] = np.where(np.arange(len(df)) % 3 == 0, "north", "south")
    df["band"] = np.where(np.arange(len(df)) % 2 == 0, "a", "b")
    inputs = {
        "protected_attributes": ["gender", "region", "band"],
        "feature_columns": list(WEIGHTS),
    }
    _score(df, inputs, Model())
    block = inputs["_proxy_use"]
    budget = block["budget"]
    assert budget["nPermutations"] == S._PROXY_USE_MIN_PERMUTATIONS
    assert budget["modelCallsUsed"] <= 60
    assert block["skipped"], "an attribute over the budget must be recorded, not run"
    for attr in block["skipped"]:
        assert block["attributes"][attr]["status"] == "could_not_check"
        assert "budget" in block["attributes"][attr]["reason"]


def test_a_declared_legitimate_factor_is_reported_as_such():
    inputs = {
        "protected_attributes": ["gender"],
        "feature_columns": list(WEIGHTS),
        "legitimate_factors": ["zip_index"],
    }
    _score(_frame(), inputs, Model())
    assert _states(inputs["_proxy_use"])["zip_index"] == "used_declared_legitimate"


def test_a_stored_decision_column_makes_proxy_use_not_applicable():
    df = _frame()
    df["decision"] = 1
    inputs = {"protected_attributes": ["gender"], "feature_columns": list(WEIGHTS)}
    _score(df, inputs, Model())
    assert inputs["_proxy_use"]["notApplicable"] is True


def test_a_collapse_degrades_and_keeps_the_scores(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model went away")

    monkeypatch.setattr(S, "_proxy_use_pass", boom)
    inputs = {"protected_attributes": ["gender"], "feature_columns": list(WEIGHTS)}
    out, _f, _n, degr = _score(_frame(), inputs, Model())
    assert "prediction" in out.columns
    assert inputs["_proxy_use"]["available"] is False
    assert any("proxy-use pass" in d["detail"] for d in degr)


def test_the_proxy_screen_is_marked_and_nothing_else_moves():
    proxies = {
        "proxies": [
            {"protectedAttribute": "gender", "feature": "zip_index", "strength": 0.4},
            {"protectedAttribute": "gender", "feature": "postcode", "strength": 0.3},
            {"protectedAttribute": "age", "feature": "tenure", "strength": 0.2},
            {"protectedAttribute": "(decision outcome)", "feature": "zip_index"},
        ],
        "summary": "s",
    }
    before = {k: v for k, v in proxies.items()}
    block = {
        "modelFeatures": ["zip_index", "income"],
        "attributes": {
            "gender": {
                "status": "measured",
                "features": [
                    {
                        "feature": "zip_index",
                        "state": "used_by_model",
                        "inModel": True,
                        "share": 0.8,
                        "shareCi": [0.6, 1.0],
                        "reason": "r",
                    }
                ],
            },
            "age": {"status": "could_not_check", "reason": "over budget"},
        },
    }
    _attach_proxy_use(proxies, block)
    p = proxies["proxies"]
    assert p[0]["proxyUse"]["state"] == "used_by_model"
    assert p[0]["proxyUse"]["shareCi"] == [0.6, 1.0]
    assert p[1]["proxyUse"]["state"] == "not_used" and p[1]["proxyUse"]["inModel"] is False
    assert "proxyUse" not in p[2]  # the attribute was not read
    assert "proxyUse" not in p[3]  # not a protected attribute
    assert proxies["proxyUse"] is block
    assert proxies["summary"] == before["summary"]
    assert p[0]["strength"] == pytest.approx(0.4)


def test_run_pulse_attaches_the_scoring_pass_to_its_proxy_screen():
    df = _frame(300)
    inputs = {"protected_attributes": ["gender"], "feature_columns": list(WEIGHTS)}
    scored, _f, _n, _d = _score(df, inputs, Model())
    scored["prediction"] = (scored["prediction"] > 0.5).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_pulse(scored, inputs)
    prox = res["data"]["proxies"]
    assert prox["proxyUse"]["available"] is True
    marked = {
        p["feature"]: p["proxyUse"]["state"]
        for p in prox["proxies"]
        if p.get("protectedAttribute") == "gender" and "proxyUse" in p
    }
    assert marked.get("zip_index") == "used_by_model"
