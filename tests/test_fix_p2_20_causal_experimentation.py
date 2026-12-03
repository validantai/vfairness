"""P2-20 fix wave: the causal ops and the experiment analysis the second examiner proved.

One block per audited unit. Each refusal sits beside a healthy control that shows
real data is still measured, and expected values are recomputed independently
(least squares with numpy, the E-value formula, scipy's regression test, a mean
over the rows a fix keeps), never copied from the output.
"""

from __future__ import annotations

import json
import math
import warnings

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.exceptions import ConfigurationError
from vfairness.operations.causal import task_handlers as th
from vfairness.operations.causal.graph_tests import (
    check_graph_against_data,
    e_value_for_estimate,
)
from vfairness.operations.causal.identify import identify_paths
from vfairness.operations.causal.refute import run_refutation_suite
from vfairness.operations.causal.role_decomposition import decompose_disparity_by_roles
from vfairness.operations.causal.scm_counterfactual import (
    NO_CAUSAL_PATH,
    scm_counterfactual_fairness,
)
from vfairness.operations.experimentation.analysis import ExperimentAnalysis
from vfairness.operations.experimentation.experiment import (
    ExperimentResult,
    IntersectionEffect,
)

pytest.importorskip("dowhy")


def _gml(nodes, edges):
    parts = ["graph [", "  directed 1"]
    for i, n in enumerate(nodes):
        parts.append(f'  node [ id {i} label "{n}" ]')
    idx = {n: i for i, n in enumerate(nodes)}
    for a, b in edges:
        parts.append(f"  edge [ source {idx[a]} target {idx[b]} ]")
    parts.append("]")
    return "\n".join(parts)


def _e_value(rr: float) -> float:
    r = rr if rr >= 1 else 1 / rr
    return r + math.sqrt(r * (r - 1))


# ---------------------------------------------------------------------------
# graph_tests.check_graph_against_data
# ---------------------------------------------------------------------------


def _contradicted_chain(n=500, seed=0):
    """x -> m -> y plus a direct x -> y: the graph x -> m -> y is contradicted."""
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    m = x + r.normal(size=n)
    y = m + x + r.normal(size=n)
    return pd.DataFrame({"x": x, "m": m, "y": y})


CHAIN = nx.DiGraph([("x", "m"), ("m", "y")])


class TestGraphTestsNonFiniteAndFloors:
    @pytest.mark.parametrize("seed", [0, 1])
    @pytest.mark.parametrize("bad", [-np.inf, np.inf])
    def test_an_infinite_cell_leaves_its_row_and_the_contradiction_stands(self, seed, bad):
        data = _contradicted_chain(seed=seed)
        broken = data.copy()
        broken.loc[5, "y"] = bad
        res = check_graph_against_data(CHAIN, broken)
        (t,) = res.tests
        # Recomputed on the frame without that row: the same statement, the same p.
        (expected,) = check_graph_against_data(CHAIN, data.drop(index=5)).tests
        assert t.state == "contradicted"
        assert math.isfinite(t.p_value) and math.isfinite(t.p_value_holm)
        assert t.p_value == pytest.approx(expected.p_value, rel=1e-9)
        assert t.n == len(data) - 1
        assert any("infinite value" in w and "'y' (1 of 500 rows)" in w for w in res.warnings)

    def test_control_finite_data_says_nothing_about_infinite_cells(self):
        res = check_graph_against_data(CHAIN, _contradicted_chain())
        assert res.tests[0].state == "contradicted"
        assert res.tests[0].n == 500
        assert not any("infinite" in w for w in res.warnings)

    def test_the_handler_publishes_the_contradiction_from_a_csv_holding_inf(self):
        data = _contradicted_chain()
        data.loc[5, "y"] = -np.inf
        out = th.handle_test_graph(
            {
                "serialized": {"gml": "\n".join(nx.generate_gml(CHAIN))},
                "dataset_ref": {"inline_csv": data.to_csv(index=False)},
            }
        )
        assert out["success"] is True
        assert out["data"]["counts"] == {"consistent": 0, "contradicted": 1, "not_tested": 0}
        assert "unmeasured_fields" not in out

    def test_values_too_large_for_a_product_are_tested_on_their_scaled_values(self):
        # The graph test scales a number whose spread lies outside 2^-10 to 2^10 by a power of
        # two (exactly) to a spread near 1 before any product, so every column multiplied by
        # 1e200 gives the p-value of the same data unscaled: never a NaN read as "consistent",
        # and no refusal either. This holds for a column multiplied as a whole; a few values
        # far out of their column are left out as empty cells (test_causal_graph_tests.py,
        # test_a_value_far_out_is_left_out_as_an_empty_cell_is).
        (t,) = check_graph_against_data(CHAIN, _contradicted_chain() * 1e200).tests
        (expected,) = check_graph_against_data(CHAIN, _contradicted_chain()).tests
        assert t.state == "contradicted"
        assert math.isfinite(t.p_value) and math.isfinite(t.p_value_holm)
        assert t.p_value == pytest.approx(expected.p_value, rel=1e-9)

    @pytest.mark.parametrize("min_rows", [float("nan"), 0, -5, 2.5, True, "30"])
    def test_a_floor_that_is_not_a_positive_integer_is_refused(self, min_rows):
        with pytest.raises(ConfigurationError, match="min_rows"):
            check_graph_against_data(CHAIN, _contradicted_chain().iloc[:8], min_rows=min_rows)

    def test_control_a_real_floor_is_honoured_in_both_directions(self):
        small = _contradicted_chain().iloc[:8]
        assert check_graph_against_data(CHAIN, small).tests[0].state == "not_tested"
        tested = check_graph_against_data(CHAIN, small, min_rows=5).tests[0]
        assert tested.state in {"consistent", "contradicted"}
        assert tested.n == 8

    @pytest.mark.parametrize(
        "edges", [[("x", "m"), ("m", "x")], [("x", "m"), ("m", "y"), ("y", "x")]]
    )
    def test_a_cycle_is_refused_not_read_as_a_graph_with_nothing_to_test(self, edges):
        with pytest.raises(ValueError, match="not acyclic"):
            check_graph_against_data(nx.DiGraph(edges), _contradicted_chain())
        out = th.handle_test_graph(
            {
                "serialized": {"gml": "\n".join(nx.generate_gml(nx.DiGraph(edges)))},
                "dataset_ref": {"inline_csv": _contradicted_chain().to_csv(index=False)},
            }
        )
        assert out["success"] is False
        assert "not acyclic" in out["error"]

    def test_control_a_dag_with_no_statement_still_says_so(self):
        res = check_graph_against_data(nx.DiGraph([("x", "y")]), _contradicted_chain())
        assert res.tests == []
        assert any("implies no independence" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# graph_tests.e_value_for_estimate
# ---------------------------------------------------------------------------


def _two_groups(seed=0, n=100):
    r = np.random.default_rng(seed)
    y = pd.Series(np.r_[r.normal(1, 1, n), r.normal(0, 1.5, n)])
    t = pd.Series([1] * n + [0] * n)
    return y, t


def _pooled(y, t):
    a, b = y[t == 1], y[t == 0]
    return math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(y) - 2))


class TestEValueReadsTwoGroupsWhateverTheirCoding:
    @pytest.mark.parametrize("seed", [0, 3])
    @pytest.mark.parametrize(
        "coding", [{1: "b", 0: "a"}, {1: "treated", 0: "control"}, {1: 1, 0: -1}, {1: 5, 0: 2}]
    )
    def test_the_pooled_sd_is_used_for_text_and_any_two_numbers(self, seed, coding):
        y, t = _two_groups(seed)
        expected = _e_value(math.exp(0.91 * 1.0 / _pooled(y, t)))
        got = e_value_for_estimate(1.0, y, t.map(coding))
        assert got["e_value"] == pytest.approx(expected, rel=1e-9)
        assert got["method"] == "standardised_difference_exp_0.91d"

    def test_control_no_treatment_still_reads_the_outcome_spread(self):
        y, _ = _two_groups()
        expected = _e_value(math.exp(0.91 / float(y.std(ddof=1))))
        assert e_value_for_estimate(1.0, y)["e_value"] == pytest.approx(expected, rel=1e-9)

    def test_a_binary_outcome_with_a_text_attribute_names_the_missing_reference(self):
        y, t = _two_groups()
        got = e_value_for_estimate(0.2, (y > 0.5).astype(int), t.map({1: "b", 0: "a"}))
        assert got["e_value"] is None
        assert "stored as text" in got["reason"]
        assert "two-valued" not in got["reason"]

    def test_control_a_binary_outcome_with_a_0_1_attribute_is_measured(self):
        y, t = _two_groups()
        yb = (y > 0.5).astype(int)
        p0 = float(yb[t == 0].mean())
        got = e_value_for_estimate(0.2, yb, t)
        assert got["e_value"] == pytest.approx(_e_value((p0 + 0.2) / p0), rel=1e-9)

    @pytest.mark.parametrize("bad", [np.inf, -np.inf])
    def test_an_infinite_outcome_is_refused_for_that_reason(self, bad):
        y, t = _two_groups()
        y.iloc[-1] = bad
        got = e_value_for_estimate(1.0, y, t)
        assert got["e_value"] is None
        assert "infinite" in got["reason"]
        assert "does not vary" not in got["reason"]

    @pytest.mark.parametrize("lo,hi", [(-1, 1), (0, 2), (2, 5)])
    def test_a_per_step_estimate_is_scaled_to_the_gap_between_the_two_values(self, lo, hi):
        y, t = _two_groups(seed=4)
        yb = (y > 0.5).astype(int)
        gap = float(yb[t == 1].mean() - yb[t == 0].mean())
        p0 = float(yb[t == 0].mean())
        coded = t.map({1: hi, 0: lo})
        got = e_value_for_estimate(gap / (hi - lo), yb, coded, per_step=True)
        assert got["e_value"] == pytest.approx(_e_value((p0 + gap) / p0), rel=1e-9)
        assert got["mapping"] == {f"{float(lo):g}": 0, f"{float(hi):g}": 1}
        assert f"multiplied by {hi - lo:g}" in got["note"]

    @pytest.mark.parametrize("lo,hi", [(0, 1), (1, 2)])
    def test_control_one_step_apart_needs_no_scaling_and_no_note(self, lo, hi):
        y, t = _two_groups(seed=4)
        yb = (y > 0.5).astype(int)
        coded = t.map({1: hi, 0: lo})
        assert e_value_for_estimate(0.2, yb, coded, per_step=True) == e_value_for_estimate(
            0.2, yb, coded
        )


# ---------------------------------------------------------------------------
# identify.identify_paths
# ---------------------------------------------------------------------------

IV = _gml(["Z", "U", "X", "Y"], [("Z", "X"), ("U", "X"), ("U", "Y"), ("X", "Y")])
CONF = _gml(["U", "X", "Y"], [("U", "X"), ("U", "Y"), ("X", "Y")])
ZXY = _gml(["Z", "X", "Y"], [("Z", "X"), ("X", "Y")])


class TestIdentificationRespectsTheDataset:
    def test_an_instrument_the_dataset_lacks_identifies_nothing(self):
        (p,) = identify_paths(IV, ["X"], ["Y"], dataset_columns=["X", "Y"]).paths
        assert p.is_identifiable is False
        assert "identifiable:" not in p.verdict
        assert "We cannot cleanly separate" in p.verdict
        assert (
            "The adjustment set names variable(s) the dataset was not said to hold: ['Z']. "
            "Without them this effect is not identifiable from that dataset."
        ) in p.notes

    def test_control_the_measured_instrument_still_identifies_the_effect(self):
        (p,) = identify_paths(IV, ["X"], ["Y"], dataset_columns=["Z", "X", "Y"]).paths
        assert p.is_identifiable is True
        assert "an instrument is available (Z)" in p.verdict
        assert p.notes == []

    @pytest.mark.parametrize(
        "columns,missing", [(["Y", "U"], "'X'"), (["X", "U"], "'Y'"), (["U"], "'X' or 'Y'")]
    )
    def test_an_effect_whose_treatment_or_outcome_is_not_measured_is_not_identifiable(
        self, columns, missing
    ):
        (p,) = identify_paths(CONF, ["X"], ["Y"], dataset_columns=columns).paths
        assert p.is_identifiable is False
        assert f"it does not hold {missing}" in p.verdict
        assert any("so this effect cannot be estimated from it" in n for n in p.notes)

    def test_control_the_measured_confounder_still_identifies_the_effect(self):
        (p,) = identify_paths(CONF, ["X"], ["Y"], dataset_columns=["X", "Y", "U"]).paths
        assert p.is_identifiable is True
        assert "controlling for U" in p.verdict

    def test_an_unused_unmeasured_instrument_does_not_contradict_a_backdoor_verdict(self):
        (p,) = identify_paths(ZXY, ["X"], ["Y"], dataset_columns=["X", "Y"]).paths
        assert p.is_identifiable is True
        assert p.verdict.startswith("This effect is identifiable directly from the graph.")
        assert "instrument" not in p.verdict
        assert (
            "The graph also offers variable(s) the dataset was not said to hold: ['Z']. "
            "The effect is identifiable without them."
        ) in p.notes

    def test_the_handler_carries_the_dataset_verdict_to_the_envelope(self):
        out = th.handle_identify(
            {
                "serialized": {
                    "gml": IV,
                    "treatments": ["X"],
                    "outcomes": ["Y"],
                    "observed": ["X", "Y"],
                }
            }
        )
        assert out["data"]["paths"][0]["is_identifiable"] is False


# ---------------------------------------------------------------------------
# refute.run_refutation_suite: each guard pinned on its own
# ---------------------------------------------------------------------------

REFUTE_GML = _gml(["T", "Y", "C"], [("T", "Y"), ("C", "T"), ("C", "Y")])
CONSTANT = "single value in every row"


def _refute_frame(n=300, seed=0):
    r = np.random.default_rng(seed)
    c = r.normal(0, 1, n)
    t = 0.5 * c + r.normal(0, 1, n)
    y = 0.3 * t + 0.8 * c + r.normal(0, 0.5, n)
    return pd.DataFrame({"T": t, "Y": y, "C": c})


class TestRefutationGuardsEachHold:
    def test_a_constant_treatment_is_refused_before_the_graph_is_read(self):
        """The top guard alone: with a graph DoWhy cannot read, the per-quantity
        guard is never reached and the refusal used to be DoWhy's parse error."""
        frame = _refute_frame()
        frame["T"] = 1.0
        res = run_refutation_suite("not gml", frame, "T", "Y")
        assert res.base_estimate is None and res.robustness_score is None
        assert any(CONSTANT in w for w in res.warnings)
        assert not any("Could not establish base estimate" in w for w in res.warnings)

    def test_a_treatment_constant_on_the_analysed_rows_is_refused(self):
        """The guard on the analysed rows alone: T varies over the frame, but its
        only other value sits in rows whose outcome is empty."""
        frame = _refute_frame()
        frame["T"] = 1.0
        frame.loc[:19, "T"] = 0.0
        frame.loc[:19, "Y"] = np.nan
        res = run_refutation_suite(REFUTE_GML, frame, "T", "Y")
        assert res.base_estimate is None and res.robustness_score is None
        assert res.outcomes == []
        assert any(CONSTANT in w for w in res.warnings)
        assert any("20 of 300" in w for w in res.warnings)

    def test_an_estimate_that_is_not_finite_is_not_published(self, monkeypatch):
        # An infinite cell no longer reaches the estimator (G2-05: its row is left out
        # and counted), so the estimator is made to return NaN to pin the guard.
        from dowhy import CausalModel

        real = CausalModel.estimate_effect

        def nan_estimate(self, *args, **kwargs):
            base = real(self, *args, **kwargs)
            base.value = float("nan")
            return base

        monkeypatch.setattr(CausalModel, "estimate_effect", nan_estimate)
        res = run_refutation_suite(REFUTE_GML, _refute_frame(), "T", "Y")
        assert res.base_estimate is None and res.robustness_score is None
        assert res.outcomes == []
        assert any("not a finite number" in w for w in res.warnings)
        json.dumps(res.to_dict(), allow_nan=False)

    def test_an_infinite_outcome_cell_leaves_its_row_and_the_rest_is_stress_tested(self):
        """G2-05: one inf in Y gave 'the estimator returned nan'; an empty cell was measured."""
        frame = _refute_frame()
        frame.loc[3, "Y"] = np.inf
        res = run_refutation_suite(REFUTE_GML, frame, "T", "Y")
        blank = frame.copy()
        blank.loc[3, "Y"] = np.nan
        same = run_refutation_suite(REFUTE_GML, blank, "T", "Y")
        assert res.base_estimate == pytest.approx(same.base_estimate, rel=1e-9)
        assert any(f"Y (1 of {len(frame)})" in w for w in res.warnings)

    def test_control_finite_varying_data_still_gets_a_base_estimate(self):
        frame = _refute_frame()
        T, C, Y = (frame[k].to_numpy() for k in ("T", "C", "Y"))
        beta = np.linalg.lstsq(np.column_stack([np.ones(len(T)), T, C]), Y, rcond=None)[0]
        res = run_refutation_suite(REFUTE_GML, frame.iloc[:60], "T", "Y")
        assert res.base_estimate is not None
        assert not any(CONSTANT in w for w in res.warnings)
        full = run_refutation_suite(REFUTE_GML, frame, "T", "Y")
        # The decomposition's fit, not plain least squares, so a close match only.
        assert full.base_estimate == pytest.approx(beta[1], abs=0.01)


# ---------------------------------------------------------------------------
# role_decomposition.decompose_disparity_by_roles
# ---------------------------------------------------------------------------


def _roles_frame(n=3000, gap=-0.2, seed=1):
    r = np.random.default_rng(seed)
    g = r.choice(["f", "r"], n)
    z = r.normal(size=n)
    w = (g == "f") * -0.5 + r.normal(size=n)
    y = 0.3 * z + 0.5 * w + (g == "f") * gap + r.normal(size=n)
    return pd.DataFrame({"g": g, "z": z, "w": w, "y": y})


def _roles(df, **kw):
    kw.setdefault("confounders", ["z"])
    kw.setdefault("mediators", ["w"])
    return decompose_disparity_by_roles(df, "y", "g", focal="f", reference="r", **kw)


class TestRoleDecompositionSaysWhatItDidNotCheck:
    @pytest.mark.parametrize("n_bootstrap", [0, 10])
    def test_no_interval_reads_as_not_computed_not_as_a_measured_null(self, n_bootstrap):
        out = _roles(_roles_frame(), n_bootstrap=n_bootstrap)
        assert out["status"] == "measured"
        assert out["n_bootstrap_used"] == n_bootstrap
        for k in ("total", "direct", "indirect", "spurious"):
            assert out["parts"][k]["ci"] is None
            assert out["parts"][k]["shown"] is None
        for k in ("direct", "indirect", "spurious"):
            assert out["parts"][k]["share"] == {
                "value": None,
                "reason": "the total gap's interval was not computed, so no share is defined",
            }
        assert "not computed" in out["statement"]
        assert "not shown to differ" not in out["statement"]
        # The point estimate is still published, and it is the plain mean gap.
        df = _roles_frame()
        gap = df.loc[df.g == "f", "y"].mean() - df.loc[df.g == "r", "y"].mean()
        assert out["parts"]["total"]["value"] == pytest.approx(gap, rel=1e-9)

    def test_control_resamples_still_show_a_real_gap(self):
        out = _roles(_roles_frame(), n_bootstrap=100)
        assert out["parts"]["total"]["shown"] is True
        assert "is shown" in out["statement"]

    def test_control_a_real_null_still_reads_not_shown(self):
        # The focal group's rows are a copy of the reference group's: the gap is
        # exactly 0, so its interval holds 0 and the null is a measured one.
        r = np.random.default_rng(5)
        n = 750
        half = pd.DataFrame({"z": r.normal(size=n), "w": r.normal(size=n), "y": r.normal(size=n)})
        df = pd.concat([half.assign(g="r"), half.assign(g="f")], ignore_index=True)
        out = _roles(df, n_bootstrap=100)
        assert out["parts"]["total"]["value"] == pytest.approx(0.0, abs=1e-12)
        assert out["parts"]["total"]["shown"] is False
        assert "not shown to differ from 0" in out["statement"]

    @pytest.mark.parametrize("bad", [float("nan"), 0, 1, -3, 2.5, True])
    def test_a_group_floor_that_is_not_an_integer_of_two_or_more_is_refused(self, bad):
        with pytest.raises(ConfigurationError, match="min_group_size"):
            _roles(_roles_frame(), n_bootstrap=0, min_group_size=bad)

    @pytest.mark.parametrize("bad", [float("nan"), -1, 2.5, True])
    def test_a_resample_count_that_is_not_a_whole_number_is_refused(self, bad):
        with pytest.raises(ConfigurationError, match="n_bootstrap"):
            _roles(_roles_frame(), n_bootstrap=bad)

    def test_control_the_floor_still_refuses_a_small_group_and_measures_when_lowered(self):
        df = _roles_frame()
        small = pd.concat([df[df.g == "r"].head(200), df[df.g == "f"].head(3)])
        assert _roles(small, n_bootstrap=0)["status"] == "could_not_check"
        assert _roles(small, n_bootstrap=0, min_group_size=3)["status"] == "measured"

    @pytest.mark.parametrize("column", ["y", "z"])
    def test_an_infinite_value_leaves_its_row_counted_rather_than_publishing_inf(self, column):
        df = _roles_frame()
        broken = df.copy()
        broken.loc[3, column] = np.inf
        out = _roles(broken, n_bootstrap=0)
        kept = df.drop(index=3)
        gap = kept.loc[kept.g == "f", "y"].mean() - kept.loc[kept.g == "r", "y"].mean()
        assert out["status"] == "measured"
        assert out["parts"]["total"]["value"] == pytest.approx(gap, rel=1e-9)
        assert out["n_rows_dropped"] == 1
        assert any("infinite" in w and f"'{column}' (1 row(s))" in w for w in out["warnings"])
        json.dumps(out, allow_nan=False)


# ---------------------------------------------------------------------------
# scm_counterfactual
# ---------------------------------------------------------------------------


def _scm_world(n=2000, seed=2):
    r = np.random.default_rng(seed)
    a = r.integers(0, 2, n)
    m = a + r.normal(size=n)
    y = 0.5 * a + 0.8 * m + r.normal(size=n)
    return pd.DataFrame({"A": a, "M": m, "Y": y})


EDGES = [("A", "M"), ("M", "Y"), ("A", "Y")]


class TestSCMCounterfactualFloorsAndEdges:
    @pytest.mark.parametrize("bad", [float("nan"), 0, 1, -2, 2.5, True])
    def test_a_group_floor_that_is_not_an_integer_of_two_or_more_is_refused(self, bad):
        df = _scm_world()
        tiny = pd.concat([df[df.A == 0].head(200), df[df.A == 1].head(2)])
        with pytest.raises(ConfigurationError, match="min_per_group"):
            scm_counterfactual_fairness(tiny, EDGES, "A", "Y", 0, 1, min_per_group=bad)

    @pytest.mark.parametrize("bad", [float("nan"), -1, 0.5, True])
    def test_a_resample_count_that_is_not_a_whole_number_is_refused(self, bad):
        with pytest.raises(ConfigurationError, match="n_bootstrap"):
            scm_counterfactual_fairness(_scm_world(), EDGES, "A", "Y", 0, 1, n_bootstrap=bad)

    def test_control_the_default_floor_refuses_two_rows_and_an_explicit_one_measures(self):
        df = _scm_world()
        tiny = pd.concat([df[df.A == 0].head(200), df[df.A == 1].head(2)])
        with pytest.raises(ValueError, match="Too few complete rows: 200 and 2"):
            scm_counterfactual_fairness(tiny, EDGES, "A", "Y", 0, 1, n_bootstrap=0)
        r = scm_counterfactual_fairness(tiny, EDGES, "A", "Y", 0, 1, n_bootstrap=0, min_per_group=2)
        assert r.state == "measured" and r.mean_change_interval is None

    @pytest.mark.parametrize("extra", [[("A", "Y")], [("M", "Y"), ("A", "Y")], [("A", "M")]])
    def test_a_repeated_edge_is_one_arrow_and_keeps_its_coefficient(self, extra):
        df = _scm_world()
        once = scm_counterfactual_fairness(df, EDGES, "A", "Y", 0, 1, n_bootstrap=0)
        twice = scm_counterfactual_fairness(df, EDGES + extra, "A", "Y", 0, 1, n_bootstrap=0)
        # Recomputed: Y on M and A by least squares.
        X = np.column_stack([np.ones(len(df)), df["M"], df["A"]])
        beta = np.linalg.lstsq(X, df["Y"].to_numpy(), rcond=None)[0]
        assert twice.equations["Y"]["A"] == pytest.approx(beta[2], rel=1e-9)
        assert twice.equations["Y"]["M"] == pytest.approx(beta[1], rel=1e-9)
        assert twice.equations.keys() == once.equations.keys()
        for node, terms in once.equations.items():
            assert twice.equations[node] == pytest.approx(terms, rel=1e-9)
        assert twice.mean_change == pytest.approx(once.mean_change, rel=1e-9)


class TestSCMResultToDict:
    def test_no_path_stays_null_and_says_so(self):
        r = scm_counterfactual_fairness(_scm_world(), [("M", "Y")], "A", "Y", 0, 1)
        d = r.to_dict()
        assert r.state == NO_CAUSAL_PATH
        assert d["state"] == NO_CAUSAL_PATH
        assert d["mean_change"] is None and d["mean_change_interval"] is None
        assert d["flip_rate"] is None and d["flip_rate_interval"] is None
        json.loads(json.dumps(d, allow_nan=False))

    def test_a_measured_result_carries_its_numbers_and_intervals_as_lists(self):
        r = scm_counterfactual_fairness(
            _scm_world(), EDGES, "A", "Y", 0, 1, threshold=1.0, n_bootstrap=60
        )
        d = r.to_dict()
        assert d["state"] == "measured"
        assert d["mean_change"] == pytest.approx(r.mean_change, rel=1e-12)
        for key in ("mean_change_interval", "flip_rate_interval"):
            assert isinstance(d[key], list) and len(d[key]) == 2
            assert d[key] == pytest.approx(list(getattr(r, key)), rel=1e-12)
        # The truth is 0.5 + 0.8 * 1 = 1.3 for every reference person.
        assert d["mean_change_interval"][0] < 1.3 < d["mean_change_interval"][1]
        json.loads(json.dumps(d, allow_nan=False))


# ---------------------------------------------------------------------------
# task_handlers.handle_refute: the E-value of a two-valued attribute that holds numbers
# ---------------------------------------------------------------------------

HANDLER_GML = _gml(["T", "Y", "C"], [("T", "Y"), ("C", "Y")])


def _refute_payload(coding, n=600, seed=3):
    r = np.random.default_rng(seed)
    t01 = r.integers(0, 2, n)
    c = r.normal(size=n)
    y = (r.random(n) < 0.2 + 0.33 * t01).astype(int)
    t = np.where(t01 == 1, coding[1], coding[0])
    frame = pd.DataFrame({"T": t, "Y": y, "C": c})
    payload = {
        "serialized": {"gml": HANDLER_GML},
        "options": {"treatment": "T", "outcome": "Y"},
        "dataset_ref": {"inline_csv": frame.to_csv(index=False)},
    }
    return payload, frame, t01


class TestHandleRefuteEValue:
    @pytest.mark.parametrize("coding", [(0, 1), (-1, 1), (0, 2), (1, 2), (3, 7)])
    def test_every_coding_of_two_groups_gets_the_e_value_of_the_group_gap(self, coding):
        payload, frame, t01 = _refute_payload(coding)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = th.handle_refute(payload)
        data = out["data"]
        step = coding[1] - coding[0]
        # Recomputed: the base estimate is per step, so the gap is it times the
        # step; the baseline risk is the lower-coded group's.
        gap = data["base_estimate"] * step
        p0 = float(frame.loc[t01 == 0, "Y"].mean())
        assert data["e_value"]["e_value"] == pytest.approx(_e_value((p0 + gap) / p0), rel=1e-6)
        assert data["e_value"]["method"] == "risk_ratio_from_risk_difference"
        if step != 1:
            assert data["e_value"]["mapping"] == {str(coding[0]): 0, str(coding[1]): 1}
            assert f"multiplied by {step}" in data["e_value"]["note"]
        else:
            assert "note" not in data["e_value"]

    def test_text_groups_keep_their_contrast_reading(self):
        payload, frame, t01 = _refute_payload(("A", "B"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = th.handle_refute(payload)
        data = out["data"]
        # The reference is the largest group; the baseline risk is read from it.
        p0 = float(frame.loc[frame["T"] == data["control_value"], "Y"].mean())
        gap = data["base_estimate"]
        assert data["e_value"]["e_value"] == pytest.approx(_e_value((p0 + gap) / p0), rel=1e-6)
        assert "note" not in data["e_value"]


class TestStoredMediationEValueReadsTheSameWay:
    """The traced sibling caller: causal_roles reads a stored decomposition of an
    attribute that holds numbers, whose direct effect is for one step up."""

    @pytest.mark.parametrize("lo,hi", [(-1, 1), (0, 2), (0, 1)])
    def test_the_direct_effect_is_read_as_the_gap_between_the_two_values(self, lo, hi):
        from vfairness.preprocessing.bias_detection.causal_roles import _mediation_reading

        r = np.random.default_rng(6)
        t01 = r.integers(0, 2, 800)
        y = (r.random(800) < 0.2 + 0.3 * t01).astype(int)
        df = pd.DataFrame({"T": np.where(t01 == 1, hi, lo), "Y": y})
        gap = 0.25
        row = {
            "treatment": "T",
            "outcome": "Y",
            "mediator": "M",
            "total_effect": 0.3 / (hi - lo),
            "natural_direct_effect": gap / (hi - lo),
            "natural_indirect_effect": 0.05 / (hi - lo),
        }
        p0 = float(df.loc[t01 == 0, "Y"].mean())
        got = _mediation_reading(df, row)["e_value_direct"]
        assert got["e_value"] == pytest.approx(_e_value((p0 + gap) / p0), rel=1e-9)

    def test_control_a_stored_contrast_of_two_groups_is_not_scaled(self):
        from vfairness.preprocessing.bias_detection.causal_roles import _mediation_reading

        r = np.random.default_rng(6)
        t01 = r.integers(0, 2, 800)
        y = (r.random(800) < 0.2 + 0.3 * t01).astype(int)
        df = pd.DataFrame({"T": np.where(t01 == 1, "B", "A"), "Y": y})
        row = {
            "treatment": "T",
            "outcome": "Y",
            "mediator": "M",
            "treatment_value": "B",
            "control_value": "A",
            "total_effect": 0.3,
            "natural_direct_effect": 0.25,
            "natural_indirect_effect": 0.05,
        }
        p0 = float(df.loc[t01 == 0, "Y"].mean())
        got = _mediation_reading(df, row)["e_value_direct"]
        assert got["e_value"] == pytest.approx(_e_value((p0 + 0.25) / p0), rel=1e-9)
        assert "note" not in got


# ---------------------------------------------------------------------------
# experimentation.analysis
# ---------------------------------------------------------------------------


class TestParetoRefusesAnUnknownDirection:
    METRICS = {"A": {"acc": 0.9, "gap": 0.1}, "B": {"acc": 0.5, "gap": 0.5}}

    @pytest.mark.parametrize("maximize", [["accuracy"], ["ACC"], ["acc", "fairness"]])
    def test_a_name_that_matches_no_metric_is_refused(self, maximize):
        with pytest.raises(ConfigurationError, match="match no metric"):
            ExperimentAnalysis(None).compute_pareto_frontier(self.METRICS, maximize=maximize)

    def test_control_a_real_name_is_honoured(self):
        points = ExperimentAnalysis(None).compute_pareto_frontier(self.METRICS, maximize=["acc"])
        verdict = {p.variant: (p.is_pareto_optimal, p.dominates) for p in points}
        assert verdict == {"A": (True, ["B"]), "B": (False, [])}

    def test_control_an_empty_list_still_minimises_everything(self):
        points = ExperimentAnalysis(None).compute_pareto_frontier(self.METRICS, maximize=[])
        assert {p.variant for p in points if p.is_pareto_optimal} == {"A", "B"}


def _effect(name, effect, p, significant, powered):
    return IntersectionEffect(
        intersection=(name,),
        control_mean=0.0,
        treatment_mean=effect,
        effect=effect,
        ci_lower=effect - 0.1,
        ci_upper=effect + 0.1,
        p_value=p,
        effect_size_d=effect,
        n_control=200,
        n_treatment=200,
        significant=significant,
        powered=powered,
    )


def _result(effects, powers=None):
    return ExperimentResult(
        overall_effect=0.5,
        overall_ci=(0.3, 0.7),
        overall_p_value=0.001,
        intersection_effects=effects,
        heterogeneity_detected=False,
        heterogeneity_p_value=0.5,
        power_results=powers if powers is not None else {str(e.intersection): 0.9 for e in effects},
        n_intersections=len(effects),
    )


HARMED = [_effect("a", 0.8, 0.001, True, True), _effect("b", -0.2, 0.001, True, True)]


class TestDecisionRecommendationWeighsFairnessTheRightWay:
    @pytest.mark.parametrize(
        "fw,bw",
        [(0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (1.0, 0.0), (0.0, 1.0), (0.3, 0.3), (0.45, 0.55)],
    )
    def test_a_heavier_fairness_weight_accepts_less_harm(self, fw, bw):
        rec = ExperimentAnalysis(_result(HARMED)).decision_recommendation(fw, bw)
        # Recomputed: deploy when the harm (0.2) is below the overall effect (0.5)
        # times the business share of the weights.
        deploy = 0.2 < 0.5 * (bw / (fw + bw))
        assert rec.decision.value == ("deploy_treatment" if deploy else "investigate_further")

    def test_the_decision_moves_one_way_as_fairness_weighs_more(self):
        order = {"deploy_treatment": 0, "investigate_further": 1}
        seen = [
            order[
                ExperimentAnalysis(_result(HARMED)).decision_recommendation(w, 1 - w).decision.value
            ]
            for w in np.linspace(0.0, 1.0, 11)
        ]
        assert seen == sorted(seen) and seen[0] == 0 and seen[-1] == 1

    @pytest.mark.parametrize(
        "fw,bw",
        [
            (float("nan"), 0.5),
            (-1.0, 0.5),
            (0.5, float("inf")),
            (True, 0.5),
            ("0.5", 0.5),
            (1.5, 0.5),
        ],
    )
    def test_a_weight_that_is_not_a_number_in_0_to_1_is_refused(self, fw, bw):
        with pytest.raises(ConfigurationError):
            ExperimentAnalysis(_result(HARMED)).decision_recommendation(fw, bw)

    def test_two_zero_weights_are_refused(self):
        with pytest.raises(ConfigurationError, match="both 0"):
            ExperimentAnalysis(_result(HARMED)).decision_recommendation(0.0, 0.0)

    def test_no_power_figure_is_not_reported_as_zero_percent_powered(self):
        effects = [_effect("a", 0.8, 0.001, True, None), _effect("b", 0.6, 0.001, True, None)]
        rec = ExperimentAnalysis(
            _result(effects, {"('a',)": float("nan"), "('b',)": float("nan")})
        ).decision_recommendation()
        joined = " ".join(rec.reasoning)
        assert "NO intersection carries a power figure" in joined
        assert "Only 0%" not in joined

    def test_control_measured_powers_are_reported_with_their_share(self):
        effects = [
            _effect("a", 0.8, 0.001, True, True),
            _effect("b", 0.6, 0.001, True, False),
            _effect("c", 0.6, 0.001, True, None),
        ]
        powers = {"('a',)": 0.9, "('b',)": 0.3, "('c',)": float("nan")}
        rec = ExperimentAnalysis(_result(effects, powers)).decision_recommendation()
        joined = " ".join(rec.reasoning)
        share = f"{1 / 3:.0%}"
        assert f"Only {share} of intersections are adequately powered" in joined
        assert "1 of 3 carry no power figure" in joined

    def test_an_underpowered_negative_intersection_is_not_a_group_that_came_to_no_harm(self):
        effects = [_effect("a", 0.8, 0.001, True, True), _effect("b", -0.9, 0.2, False, False)]
        rec = ExperimentAnalysis(_result(effects)).decision_recommendation()
        joined = " ".join(rec.reasoning)
        assert "with no harmed groups" not in joined
        assert "UNDERPOWERED" in joined and "('b',)" in joined
        assert rec.decision.value == "extend_experiment"
        assert any("not evidence of safety" in c for c in rec.caveats)

    def test_control_a_powered_null_intersection_still_deploys_with_no_harmed_groups(self):
        effects = [_effect("a", 0.8, 0.001, True, True), _effect("b", -0.05, 0.6, False, True)]
        rec = ExperimentAnalysis(_result(effects)).decision_recommendation()
        assert "with no harmed groups" in " ".join(rec.reasoning)
        assert rec.decision.value == "deploy_treatment"
        assert rec.confidence == pytest.approx(0.85)


class _Experiment:
    def __init__(self, control, treatment, outcome="y"):
        self.control, self.treatment, self.outcome = control, treatment, outcome


def _mediation(m_of_t, y_of_tm, n=200, seed=4):
    r = np.random.default_rng(seed)
    frames = []
    for t in (0, 1):
        m = m_of_t(t, r, n)
        frames.append(pd.DataFrame({"m": m, "y": y_of_tm(t, m, r, n)}))
    return ExperimentAnalysis(None, _Experiment(*frames))


class TestMediationSeparatesWhatTheDataCanSeparate:
    @pytest.mark.parametrize("scale", [1.0, 2.0, -3.0])
    def test_a_mediator_the_treatment_determines_is_not_split(self, scale):
        analysis = _mediation(
            lambda t, r, n: np.full(n, scale * t + 1.0),
            lambda t, m, r, n: 3 * m + r.normal(size=n),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dec = analysis.mediation_analysis("m")
        exp = analysis.experiment
        total = exp.treatment["y"].mean() - exp.control["y"].mean()
        assert dec.total_effect == pytest.approx(total, rel=1e-9)
        assert math.isnan(dec.direct_effect) and math.isnan(dec.indirect_effect)
        assert math.isnan(dec.proportion_mediated)
        assert dec.steps_satisfied["step3_mediator_controls_treatment"] is None
        assert dec.steps_satisfied["step4_mediator_significant"] is None
        assert dec.steps_satisfied["step2_treatment_to_mediator"] is True

    def test_control_a_mediator_that_varies_apart_from_the_treatment_is_split(self):
        analysis = _mediation(
            lambda t, r, n: t + r.normal(size=n),
            lambda t, m, r, n: 3 * m + r.normal(size=n),
        )
        dec = analysis.mediation_analysis("m")
        assert dec.indirect_effect == pytest.approx(3.0, abs=0.6)
        assert 0.6 < dec.proportion_mediated <= 1.0
        assert dec.steps_satisfied["step4_mediator_significant"] is True

    @pytest.mark.parametrize("seed", [0, 1, 4])
    @pytest.mark.parametrize("effect", [2.0, -1.5, 0.3])
    def test_an_exact_total_effect_is_measured_and_a_noise_mediator_is_not_certified(
        self, effect, seed
    ):
        # A residual of rounding size (1e-27) used to give the noise mediator a t
        # of 12 or more, depending on the draw, so several seeds are run.
        analysis = _mediation(
            lambda t, r, n: r.normal(size=n),
            lambda t, m, r, n: np.full(n, effect * t),
            seed=seed,
        )
        dec = analysis.mediation_analysis("m")
        assert dec.total_effect == pytest.approx(effect, rel=1e-12)
        assert dec.steps_satisfied["step1_treatment_to_outcome"] is True
        assert dec.steps_satisfied["step4_mediator_significant"] is False
        assert dec.proportion_mediated == pytest.approx(0.0, abs=1e-9)

    def test_control_the_same_effect_with_a_little_noise_reads_alike(self):
        analysis = _mediation(
            lambda t, r, n: r.normal(size=n),
            lambda t, m, r, n: 2.0 * t + r.normal(0, 0.01, n),
        )
        dec = analysis.mediation_analysis("m")
        assert dec.steps_satisfied["step1_treatment_to_outcome"] is True
        assert dec.steps_satisfied["step4_mediator_significant"] is False
        assert dec.proportion_mediated < 0.01


def _drift(effects, per=20, noise=0.0, seed=0):
    """Control and treatment rows interleaved in time, so each period bin holds
    ``per`` of each; the treatment's outcome in period i is ``effects[i]``."""
    r = np.random.default_rng(seed)
    rows_c, rows_t, k = [], [], 0
    for e in effects:
        for _ in range(per):
            rows_c.append({"time": k, "y": float(r.normal(0, noise)) if noise else 0.0})
            rows_t.append({"time": k + 1, "y": float(e + (r.normal(0, noise) if noise else 0.0))})
            k += 2
    return ExperimentAnalysis(None, _Experiment(pd.DataFrame(rows_c), pd.DataFrame(rows_t)))


class TestTemporalStabilityTestsWhatItCan:
    @pytest.mark.parametrize("effects", [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [0, 0.5, 1.0, 1.5]])
    def test_a_noise_free_drift_is_a_trend_at_p_zero(self, effects):
        res = _drift(effects).temporal_stability_check("time", len(effects))
        assert res.is_stable is False
        assert res.trend_p_value == 0.0
        assert res.trend_slope == pytest.approx(
            stats.linregress(range(len(effects)), effects).slope
        )

    def test_control_a_noise_free_steady_effect_is_stable_at_p_one(self):
        res = _drift([1.0] * 5).temporal_stability_check("time", 5)
        assert res.is_stable is True
        assert res.trend_p_value == 1.0
        assert res.trend_slope == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("effects", [[0, 5], [3, -1], [1, 1]])
    def test_two_periods_cannot_reach_alpha_and_say_so(self, effects):
        with pytest.warns(UserWarning, match="could reach alpha"):
            res = _drift(effects).temporal_stability_check("time", 2)
        assert res.is_stable is None
        assert math.isnan(res.trend_p_value)
        assert res.trend_slope == pytest.approx(effects[1] - effects[0])
        assert res.to_dict()["trend_p_value"] is None

    def test_control_three_periods_are_tested(self):
        res = _drift([0, 5, 10], noise=0.5, seed=2).temporal_stability_check("time", 3)
        assert res.is_stable in (True, False)
        assert math.isfinite(res.trend_p_value)

    @pytest.mark.parametrize(
        "effects",
        [[0, 0.35, 0.1, 0.55, 0.5], [0, 0.2, 0.1, 0.35, 0.3], [0, 0.1, 0.5, 0.2, 0.9, 0.6]],
    )
    def test_the_trend_p_value_is_the_t_test_at_n_minus_2(self, effects):
        res = _drift(effects).temporal_stability_check("time", len(effects))
        exact = stats.linregress(np.arange(len(effects)), res.effects_over_time).pvalue
        assert res.trend_p_value == pytest.approx(exact, rel=1e-6)
        assert res.is_stable is bool(exact >= 0.05)
