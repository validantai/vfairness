"""G-21: explained and unexplained parts of a gap over declared legitimate factors.

Reference parity of the Oaxaca-Blinder parts with statsmodels' OaxacaBlinder
(BSD-3-Clause), Kitagawa's identity (the components sum to the gap), and
planted frames where the gap is all composition or carries a direct part.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from vfairness.evaluation.vfairness_metrics.decomposition import (  # noqa: E402
    BOUND_STATEMENT,
    disparity_decomposition,
)


def _wages(n=4000, tau=-0.2, seed=0):
    rng = np.random.default_rng(seed)
    g = np.where(np.arange(n) % 2 == 0, "A", "B")
    b = g == "B"
    edu = rng.normal(size=n) - 0.5 * b
    lvl = rng.choice(["x", "y", "z"], n, p=[0.5, 0.3, 0.2])
    y = 1 + 0.5 * edu + 0.3 * (lvl == "y") + 0.6 * (lvl == "z") + tau * b + rng.normal(size=n)
    return y, g, pd.DataFrame({"edu": edu, "lvl": lvl})


def _depts(n=8000, tau=0.0, seed=0):
    rng = np.random.default_rng(seed)
    k = rng.integers(0, 4, n)
    b = rng.random(n) < np.array([0.2, 0.35, 0.65, 0.8])[k]
    y = (rng.random(n) < np.array([0.7, 0.5, 0.3, 0.15])[k] + tau * b).astype(int)
    return y, np.where(b, "B", "A"), pd.DataFrame({"dept": k.astype(str)})


class TestOaxaca:
    def test_two_fold_pooled_matches_statsmodels(self):
        from statsmodels.stats.oaxaca import OaxacaBlinder

        y, g, cov = _wages(seed=1)
        res = disparity_decomposition(y, g, cov, focal="B", comparison="A", n_bootstrap=50)
        X = np.column_stack(
            [
                np.ones(len(y)),
                cov["edu"],
                (cov["lvl"] == "y").astype(float),
                (cov["lvl"] == "z").astype(float),
                (g == "B").astype(float),
            ]
        )
        unexpl, expl, gap = OaxacaBlinder(y, X, bifurcate=4, hasconst=True).two_fold().params
        # statsmodels reads the gap from the higher group (A) down; ours is B - A.
        assert res["gap"]["value"] == pytest.approx(-gap, abs=1e-9)
        assert res["explained"]["value"] == pytest.approx(-expl, abs=1e-9)
        assert res["unexplained"]["value"] == pytest.approx(-unexpl, abs=1e-9)

    def test_three_fold_matches_statsmodels_from_the_same_viewpoint(self):
        from statsmodels.stats.oaxaca import OaxacaBlinder

        y, g, cov = _wages(seed=2)
        # focal A, comparison B: endowments priced at B's coefficients, as
        # statsmodels prices them at the lower group's.
        res = disparity_decomposition(
            y, g, cov, focal="A", comparison="B", three_fold=True, n_bootstrap=50
        )
        X = np.column_stack(
            [
                np.ones(len(y)),
                cov["edu"],
                (cov["lvl"] == "y").astype(float),
                (cov["lvl"] == "z").astype(float),
                (g == "B").astype(float),
            ]
        )
        endow, coef, inter, gap = (
            OaxacaBlinder(y, X, bifurcate=4, hasconst=True).three_fold().params
        )
        assert res["explained"]["value"] == pytest.approx(endow, abs=1e-9)
        assert res["coefficients"]["value"] == pytest.approx(coef, abs=1e-9)
        assert res["interaction"]["value"] == pytest.approx(inter, abs=1e-9)

    def test_explained_detail_sums_to_the_explained_part(self):
        y, g, cov = _wages(seed=3)
        res = disparity_decomposition(y, g, cov, focal="B", comparison="A", n_bootstrap=50)
        assert sum(res["by_covariate"].values()) == pytest.approx(res["explained"]["value"])
        assert set(res["by_covariate"]) == {"edu", "lvl"}

    def test_a_direct_part_is_shown_and_its_interval_covers_it(self):
        y, g, cov = _wages(tau=-0.2, seed=4)
        res = disparity_decomposition(y, g, cov, focal="B", comparison="A", n_bootstrap=299)
        assert res["status"] == "unexplained_shown"
        lo, hi = res["unexplained"]["ci"]
        assert lo <= -0.2 <= hi < 0
        assert res["explained_share"]["value"] is not None

    def test_a_gap_that_is_all_composition_shows_no_unexplained_part(self):
        y, g, cov = _wages(tau=0.0, seed=5)
        res = disparity_decomposition(y, g, cov, focal="B", comparison="A", n_bootstrap=299)
        assert res["status"] == "not_shown"
        lo, hi = res["explained"]["ci"]
        assert hi < 0


class TestKitagawa:
    def test_components_sum_to_the_gap(self):
        y, g, cov = _depts(tau=-0.05, seed=6)
        res = disparity_decomposition(
            y, g, cov, focal="B", comparison="A", method="kitagawa", n_bootstrap=50
        )
        assert res["explained"]["value"] + res["unexplained"]["value"] == pytest.approx(
            res["gap"]["value"]
        )
        assert res["cells_common"] == 4

    def test_a_within_cell_gap_is_the_rate_component(self):
        y, g, cov = _depts(tau=-0.05, seed=7)
        res = disparity_decomposition(
            y, g, cov, focal="B", comparison="A", method="kitagawa", n_bootstrap=299
        )
        lo, hi = res["unexplained"]["ci"]
        assert lo <= -0.05 <= hi < 0

    def test_cells_only_one_group_occupies_are_off_support_and_said(self):
        y, g, cov = _depts(seed=8)
        cov = cov.copy()
        # Half of A's rows in department 0 move to a cell B never occupies.
        rows = np.flatnonzero((g == "A") & (cov["dept"] == "0").to_numpy())[::2]
        cov.loc[rows, "dept"] = "only_a"
        res = disparity_decomposition(
            y, g, cov, focal="B", comparison="A", method="kitagawa", n_bootstrap=50
        )
        assert res["off_support"]["comparison"] > 0
        assert res["off_support"]["focal"] == pytest.approx(0.0)
        assert any("only one group" in w for w in res["warnings"])


class TestRiskAdjusted:
    def _frame(self, tau, seed, n=6000):
        rng = np.random.default_rng(seed)
        g = np.where(np.arange(n) % 2 == 0, "A", "B")
        b = g == "B"
        x1 = rng.normal(size=n) - 0.5 * b
        x2 = rng.normal(size=n)
        risk = 1 / (1 + np.exp(-(x1 + 0.5 * x2)))
        target = (rng.random(n) < risk).astype(int)
        d = (rng.random(n) < 0.2 + 0.6 * risk + tau * b).astype(int)
        return d, g, pd.DataFrame({"x1": x1, "x2": x2}), target

    def test_a_decision_that_follows_risk_alone_shows_no_unexplained_part(self):
        d, g, cov, t = self._frame(0.0, 1)
        res = disparity_decomposition(
            d,
            g,
            cov,
            focal="B",
            comparison="A",
            method="risk_adjusted",
            risk_target=t,
            n_bootstrap=199,
        )
        assert res["gap"]["ci"][1] < 0
        assert res["status"] == "not_shown"
        assert res["risk_model"]["folds"] == 5

    def test_a_direct_part_beyond_risk_is_shown(self):
        d, g, cov, t = self._frame(-0.08, 2)
        res = disparity_decomposition(
            d,
            g,
            cov,
            focal="B",
            comparison="A",
            method="risk_adjusted",
            risk_target=t,
            n_bootstrap=199,
        )
        assert res["status"] == "unexplained_shown"
        lo, hi = res["unexplained"]["ci"]
        assert lo <= -0.08 <= hi

    def test_risk_adjusted_needs_a_risk_target(self):
        d, g, cov, _t = self._frame(0.0, 3, n=200)
        with pytest.raises(ValueError):
            disparity_decomposition(d, g, cov, focal="B", comparison="A", method="risk_adjusted")


class TestGuards:
    def test_a_mediator_not_resolving_raises_an_included_variable_warning(self):
        y, g, cov = _wages(seed=9, n=600)
        res = disparity_decomposition(
            y,
            g,
            cov,
            focal="B",
            comparison="A",
            n_bootstrap=20,
            roles={
                "lvl": {"role": "mediator", "resolving": False},
                "edu": {"role": "mediator", "resolving": True},
            },
        )
        assert len(res["warnings"]) == 1 and "'lvl'" in res["warnings"][0]
        assert "included-variable" in res["warnings"][0]

    def test_every_result_says_the_unexplained_part_is_a_bound(self):
        y, g, cov = _wages(seed=10, n=600)
        res = disparity_decomposition(y, g, cov, focal="B", comparison="A", n_bootstrap=20)
        assert res["statement"] == BOUND_STATEMENT
        assert "bounds discrimination and does not measure it" in res["reading"]

    def test_a_gap_near_zero_has_no_share(self):
        y, g, cov = _wages(tau=0.0, seed=11, n=2000)
        b = g == "B"
        y = y + 0.5 * b * 0 - (y[b].mean() - y[~b].mean()) * b  # gap exactly zero
        res = disparity_decomposition(y, g, cov, focal="B", comparison="A", n_bootstrap=99)
        assert res["explained_share"]["value"] is None
        assert res["explained_share"]["reason"]

    def test_too_few_rows_is_could_not_check(self):
        y, g, cov = _wages(seed=12, n=40)
        res = disparity_decomposition(y, g, cov, focal="B", comparison="A")
        assert res["status"] == "could_not_check" and res["available"] is False

    @pytest.mark.parametrize(
        "kw",
        [{"method": "blinder"}, {"reference": "median"}, {"focal": "A", "comparison": "A"}],
    )
    def test_bad_arguments_raise(self, kw):
        y, g, cov = _wages(seed=13, n=100)
        args = {"focal": "B", "comparison": "A"}
        args.update(kw)
        with pytest.raises(ValueError):
            disparity_decomposition(y, g, cov, **args)


def test_pulse_splits_each_attribute_widest_gap_over_the_declared_factors():
    from vfairness.operations.pulse.orchestrator import _legitimate_decomposition

    y, g, cov = _depts(tau=-0.05, seed=20)
    frame = cov.assign(group=g)
    rates = {k: float(y[g == k].mean()) for k in ("A", "B")}
    per_variable = [
        {
            "attribute": "group",
            "assessable": True,
            "groups": [{"label": k, "rate": v} for k, v in rates.items()],
        }
    ]
    adjusted = [{"attribute": "group", "adjustedGap": 0.1}]
    out = _legitimate_decomposition(
        per_variable, lambda a: (frame, y, None), ["dept"], adjusted, 30
    )
    row = out["perAttribute"][0]
    assert out["available"] is True
    assert (row["focalGroup"], row["comparisonGroup"]) == ("B", "A")
    assert row["status"] == "unexplained_shown"
    assert adjusted[0]["legitimateDecomposition"] is row
    assert adjusted[0]["adjustedGap"] == 0.1
    none = _legitimate_decomposition(per_variable, lambda a: (frame, y, None), [], [], 30)
    assert none["available"] is False and none["reason"]
