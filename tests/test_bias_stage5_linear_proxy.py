"""G-25b: the proxy program of Yeom, Datta and Fredrikson for linear models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vfairness.preprocessing.bias_detection import BiasDetector, linear_proxy_use
from vfairness.preprocessing.bias_detection.linear_proxy import _Moments, _solve, _witness


def _frame(n: int, shift: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < 0.5, "a", "b")
    z = (g == "b").astype(float)
    return pd.DataFrame(
        {
            "group": g,
            "x1": rng.normal(size=n) + shift * z,
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n) + 0.8 * z,
        }
    )


COEFS = {"x1": 1.0, "x2": 0.5}


def test_a_used_proxy_is_found_and_confirmed_on_held_out_rows():
    res = linear_proxy_use(_frame(2000, 0.8, 1), "group", COEFS)
    assert res["status"] == "measured"
    assert res["state"] == "used_by_model"
    reading = res["readings"][0]
    assert "x1" in [c["feature"] for c in reading["component"]]
    confirmed = [p for p in reading["programs"] if p.get("found")][0]["holdout"]
    assert confirmed["confirmed"] is True
    assert confirmed["association"]["lower_bound"] >= 0.05
    # One-sided LOWER bounds: below the held-out estimate, never above it.
    assert confirmed["association"]["lower_bound"] < confirmed["association"]["value"]
    assert confirmed["influence"]["lower_bound"] < confirmed["influence"]["value"]
    assert res["split"]["holdout_rows"] + res["split"]["search_rows"] == 2000


def test_an_associated_column_the_model_does_not_take_is_ruled_out_by_the_bound():
    # x3 carries the group strongly, but the model takes only x1 and x2.
    res = linear_proxy_use(_frame(2000, 0.0, 2), "group", COEFS)
    assert res["state"] == "not_used"
    bound = res["readings"][0]["bound"]
    assert bound["rules_out"] is True
    for sign in bound["signs"].values():
        assert sign["bound"] < bound["threshold"]


@pytest.mark.parametrize("scale", [0.01, 1.0, 100.0])
def test_the_reading_does_not_depend_on_the_scale_of_the_coefficients(scale):
    # Association and influence are scale-free, and so is the Theorem 2 threshold.
    scaled = {k: v * scale for k, v in COEFS.items()}
    assert linear_proxy_use(_frame(2000, 0.0, 2), "group", scaled)["state"] == "not_used"
    assert linear_proxy_use(_frame(2000, 0.8, 1), "group", scaled)["state"] == "used_by_model"


def test_a_proxy_under_epsilon_is_not_reported_as_used():
    # True association of x1 is 0.038 < 0.05; over 20 seeds it must almost never be used.
    used = sum(
        linear_proxy_use(_frame(1000, 0.4, s), "group", COEFS, random_state=s)["state"]
        == "used_by_model"
        for s in range(20)
    )
    assert used <= 2


def test_a_proxy_made_of_two_inputs_neither_of_which_is_one_alone():
    rng = np.random.default_rng(3)
    n = 3000
    g = np.where(rng.random(n) < 0.5, "a", "b")
    z = (g == "b").astype(float)
    u = rng.normal(0, 2.0, n)
    df = pd.DataFrame(
        {
            "group": g,
            "x1": u + 0.3 * z + rng.normal(0, 0.5, n),
            "x2": -u + 0.3 * z + rng.normal(0, 0.5, n),
            "x4": rng.normal(0, 0.5, n),
        }
    )
    for single in ("x1", "x2"):
        r2 = np.corrcoef(df[single], z)[0, 1] ** 2
        assert r2 < 0.05
    res = linear_proxy_use(df, "group", {"x1": 1.0, "x2": 1.0, "x4": 1.0})
    assert res["state"] == "used_by_model"
    comp = {c["feature"]: c["alpha"] for c in res["readings"][0]["component"]}
    assert comp.get("x1", 0) > 0.5 and comp.get("x2", 0) > 0.5


def test_an_exempt_proxy_is_used_and_declared_never_cleared():
    df = _frame(2000, 0.8, 4)
    res = linear_proxy_use(df, "group", COEFS, exempt={"x1": "a stated business need"})
    assert res["state"] == "used_declared_legitimate"
    assert "a stated business need" in res["readings"][0]["reason"]
    assert res["exempt"] == {"x1": "a stated business need"}


def test_exempting_one_input_does_not_hide_a_second_proxy():
    rng = np.random.default_rng(5)
    df = _frame(3000, 0.8, 5)
    z = (df["group"] == "b").to_numpy(dtype=float)
    df["x5"] = rng.normal(size=len(df)) + 0.8 * z
    res = linear_proxy_use(df, "group", {"x1": 1.0, "x2": 0.5, "x5": 1.0}, exempt={"x1": "kept"})
    assert res["state"] == "used_by_model"
    comp = [c["feature"] for c in res["readings"][0]["component"]]
    assert "x5" in comp


def test_problem_two_matches_a_conic_solver():
    cp = pytest.importorskip("cvxpy")
    rng = np.random.default_rng(6)
    for _rep in range(6):
        k = int(rng.integers(2, 7))
        X = rng.normal(size=(300, k))
        z = (rng.random(300) < 0.5).astype(float)
        X[:, 0] += rng.normal() * z
        beta = rng.normal(size=k)
        m = _Moments(X * beta, z)
        for eps in (0.02, 0.05):
            for s in (1, -1):
                v, _a = _solve(m, s, eps, [], False, 2, rng)
                L = np.linalg.cholesky(m.M + 1e-12 * np.eye(k))
                a = cp.Variable(k)
                cons = [
                    a >= 0,
                    a <= 1,
                    cp.norm(L.T @ a) <= s * (m.g @ a) / (np.sqrt(eps) * np.sqrt(m.var_z)),
                ]
                prob = cp.Problem(cp.Maximize(m.c @ a), cons)
                prob.solve()
                ref = max(prob.value or 0.0, 0.0)
                assert v == pytest.approx(ref, rel=1e-5, abs=1e-6)


def test_the_bound_is_never_below_the_influence_of_a_witness():
    # Theorem 2: c'a >= ||A'a||, so Problem 2's optimum is at least sqrt(Infl Var(Y_hat))
    # of any component with the same association.
    rng = np.random.default_rng(7)
    for seed in range(5):
        df = _frame(1500, 0.8, seed)
        terms = df[["x1", "x2"]].to_numpy(dtype=float) * np.array([1.0, 0.5])
        m = _Moments(terms, (df["group"] == "b").to_numpy(dtype=float))
        w = _witness(m, 0.05, 0.05, [], rng)
        assert w is not None
        bound, _a = _solve(m, w["sign"], 0.05, [], False, 2, rng)
        assert bound >= np.sqrt(w["influence"] * m.var_y) - 1e-9


def test_several_levels_are_read_one_against_the_rest_with_bonferroni():
    rng = np.random.default_rng(8)
    n = 3000
    g = rng.choice(["a", "b", "c"], n)
    df = pd.DataFrame(
        {"g": g, "x1": rng.normal(size=n) + 0.9 * (g == "c"), "x2": rng.normal(size=n)}
    )
    res = linear_proxy_use(df, "g", COEFS)
    assert res["attribute_coding"] == "one_vs_rest"
    assert res["family_size"] == 3 and res["correction"] == "bonferroni"
    by = {r["value"]: r["state"] for r in res["readings"]}
    assert by["c"] == "used_by_model"
    for r in res["readings"]:
        for prog in r.get("programs", []):
            if prog.get("found"):
                assert prog["holdout"]["bound_level"] == pytest.approx(0.05 / 3)
    assert res["state"] == "used_by_model"


def test_a_fitted_logistic_model_is_read_on_its_log_odds():
    from sklearn.linear_model import LogisticRegression

    df = _frame(2000, 0.8, 9)
    rng = np.random.default_rng(9)
    y = (rng.random(2000) < 1 / (1 + np.exp(-(df["x1"] + 0.5 * df["x2"])))).astype(int)
    model = LogisticRegression().fit(df[["x1", "x2"]], y)
    res = linear_proxy_use(df, "group", model, link="logit")
    assert res["scale"] == "linear predictor (log-odds)"
    assert any("log-odds" in x for x in res["limits"])
    assert res["state"] == "used_by_model"


@pytest.mark.parametrize(
    "kwargs, words",
    [
        ({"coefficients": {"x1": 1.0, "group": 1.0}}, "direct use"),
        ({"coefficients": {"x9": 1.0}}, "not columns"),
        ({"coefficients": {"x1": 0.0}}, "no nonzero"),
        ({"coefficients": object()}, "coef_"),
    ],
)
def test_inputs_it_cannot_read_are_could_not_check_with_the_reason(kwargs, words):
    res = linear_proxy_use(_frame(500, 0.8, 10), "group", **kwargs)
    assert res["status"] == "could_not_check"
    assert res["state"] == "could_not_check"
    assert words in res["reason"]


def test_a_text_input_and_too_few_rows_are_refused():
    df = _frame(500, 0.8, 11)
    df["t"] = "x"
    assert "not numeric" in linear_proxy_use(df, "group", {"t": 1.0})["reason"]
    assert "complete rows" in linear_proxy_use(df.head(50), "group", COEFS)["reason"]
    one = df.assign(group="a")
    assert "one value" in linear_proxy_use(one, "group", COEFS)["reason"]


def test_bad_settings_raise():
    df = _frame(300, 0.0, 12)
    with pytest.raises(ValueError):
        linear_proxy_use(df, "group", COEFS, link="probit")
    with pytest.raises(ValueError):
        linear_proxy_use(df, "group", COEFS, epsilon=0.0)
    with pytest.raises(ValueError):
        linear_proxy_use(df, "group", COEFS, holdout=1.0)


def test_full_audit_carries_the_linear_program_beside_the_feature_reading():
    df = _frame(1500, 0.8, 13)
    rng = np.random.default_rng(13)
    df["y"] = (df["x1"] + 0.5 * df["x2"] + rng.normal(size=len(df)) > 0).astype(int)
    det = BiasDetector(
        df,
        ["group"],
        prediction_column="y",
        model_coefficients=COEFS,
        declared_legitimate={"x2": "kept"},
    )
    report = det.full_audit(include_historical=False)
    lp = report.proxy_use["linear_program"]
    assert lp["status"] == "measured"
    assert lp["attributes"]["group"]["state"] == "used_by_model"
    assert lp["attributes"]["group"]["exempt"] == {"x2": "kept"}
    assert "proxy_use" in report.modules_run
    assert report.to_dict()["proxy_use"]["linear_program"]["link"] == "identity"


def test_full_audit_without_coefficients_is_unchanged():
    df = _frame(800, 0.8, 14)
    df["y"] = (df["x1"] > 0).astype(int)
    report = BiasDetector(df, ["group"], prediction_column="y").full_audit(include_historical=False)
    assert "linear_program" not in report.proxy_use
