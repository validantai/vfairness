"""G2-05 fix wave: what the second examiner proved in ``vfairness.operations.causal``.

Every defect below was reproduced by running it on main before the fix; each test
names what it measured and carries a healthy control, so a guard that refuses
everything cannot pass this file. Expected values are recomputed independently
(scipy, numpy least squares, the closed-form E-value), never copied from output.

* ``attribute_distribution_change`` read the levels of a 0/1 outcome as text, so
  two windows of ONE process, one read as int and one as float, differed at
  p = 1e-129 and their noise was apportioned; one infinite cell became a level of
  its own (0/1 outcome) or refused the whole run (a quantity).
* ``compute_counterfactual`` extrapolated a record whose own treatment lies outside
  the training values with no note.
* ``decompose_mediation`` refused everything over one infinite cell, reported an
  indirect effect through a mediator the graph places on no path, and answered an
  empty request with an empty result and no warning.
* ``run_refutation_suite`` (and ``handle_refute``, the same root cause) published
  DoWhy's graph-asserted 0.0 as the base estimate of a graph with no path, and an
  E-value of 1.0 from it; one infinite outcome cell refused the stress tests.
* ``decompose_disparity_by_roles`` read a mediator the group fully determines as
  "direct = the whole gap", and refused the E-value of a risk of exactly 1.
* ``scm_counterfactual_fairness`` published lstsq's minimum-norm split of a rank
  deficient equation as equations and as a path-specific mean change.
* ``CausalFairnessGraph``: ``to_gml`` raised on a numpy integer name and wrote 3 and
  '3' as one label twice; a path through another protected attribute was called
  possibly explainable.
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

pytest.importorskip("dowhy")

from vfairness.operations.causal.attribute import attribute_distribution_change  # noqa: E402
from vfairness.operations.causal.counterfactual import compute_counterfactual  # noqa: E402
from vfairness.operations.causal.graph import CausalFairnessGraph  # noqa: E402
from vfairness.operations.causal.mediate import decompose_mediation  # noqa: E402
from vfairness.operations.causal.refute import run_refutation_suite  # noqa: E402
from vfairness.operations.causal.role_decomposition import (  # noqa: E402
    _e_value_with_reason,
    decompose_disparity_by_roles,
)
from vfairness.operations.causal.scm_counterfactual import (  # noqa: E402
    scm_counterfactual_fairness,
)
from vfairness.operations.causal.task_handlers import (  # noqa: E402
    handle_attribute,
    handle_refute,
)


def _gml(nodes, edges):
    parts = ["graph [", "  directed 1"]
    parts += [f'  node [ id {i} label "{n}" ]' for i, n in enumerate(nodes)]
    idx = {n: i for i, n in enumerate(nodes)}
    parts += [f"  edge [ source {idx[a]} target {idx[b]} ]" for a, b in edges]
    return "\n".join(parts + ["]"])


def _closed_form_e_value(rr: float) -> float:
    r = rr if rr >= 1 else 1 / rr
    return r + math.sqrt(r * (r - 1))


# --------------------------------------------------------------------------- attribution

ABY = _gml(["A", "B", "Y"], [("A", "Y"), ("B", "Y")])


def _binary_window(n, pa, seed):
    r = np.random.default_rng(seed)
    a = r.binomial(1, pa, n)
    b = r.binomial(1, 0.5, n)
    y = (r.random(n) < 0.1 + 0.6 * a + 0.1 * b).astype(int)
    return pd.DataFrame({"A": a, "B": b, "Y": y})


def _chi2_p(b: pd.Series, c: pd.Series) -> float:
    """The level-count chi-square, levels read as numbers, recomputed here."""
    levels = sorted(set(b.astype(float)) | set(c.astype(float)))
    table = [
        [int((b.astype(float) == v).sum()) for v in levels],
        [int((c.astype(float) == v).sum()) for v in levels],
    ]
    return float(stats.chi2_contingency(np.array(table))[1])


def _attribute(*args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return attribute_distribution_change(*args)


@pytest.mark.parametrize("hole", ["float column", "one empty cell"])
@pytest.mark.parametrize("seeds", [(1, 2), (5, 6), (9, 10)])
def test_one_process_read_as_int_and_as_float_shows_no_change(hole, seeds):
    """G2 audit: '1' and '1.0' were two levels, p 1e-129, noise apportioned as shares."""
    base, cur = _binary_window(300, 0.3, seeds[0]), _binary_window(300, 0.3, seeds[1])
    cur = cur.astype({"Y": float})
    if hole == "one empty cell":
        cur.loc[0, "Y"] = np.nan
    res = _attribute(ABY, base, cur, "Y")
    expected = _chi2_p(base["Y"], cur["Y"].dropna())
    assert res.outcome_change_p_value == pytest.approx(expected, rel=1e-9)
    assert res.outcome_change_p_value >= 0.05
    assert res.contributions == []
    assert res.not_assessable and "no change" in res.not_assessable[0]


def test_a_real_shift_read_as_int_and_as_float_is_tested_on_its_values():
    """Healthy control: a real drift with the same dtype split is measured and apportioned."""
    base, cur = _binary_window(300, 0.2, 1), _binary_window(300, 0.8, 2)
    res = _attribute(ABY, base, cur.astype({"Y": float}), "Y")
    assert res.outcome_change_p_value == pytest.approx(_chi2_p(base["Y"], cur["Y"]), rel=1e-9)
    assert res.outcome_change_p_value < 1e-10
    assert res.not_assessable == []
    assert res.contributions and res.contributions[0].node == "A"
    assert sum(abs(c.share) for c in res.contributions) == pytest.approx(1.0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_an_infinite_cell_in_a_binary_outcome_is_no_level_of_its_own(sign):
    """G2 audit: one inf in the current Y read p 1.5e-128 'changed' and was apportioned."""
    base, cur = _binary_window(300, 0.3, 1), _binary_window(300, 0.3, 2).astype({"Y": float})
    cur.loc[0, "Y"] = sign * np.inf
    res = _attribute(ABY, base, cur, "Y")
    assert res.outcome_change_p_value == pytest.approx(
        _chi2_p(base["Y"], cur["Y"].iloc[1:]), rel=1e-9
    )
    assert res.contributions == []
    assert any("infinite" in w and "'Y' (1 of 300 rows)" in w for w in res.warnings)
    assert any("1 of 300 row(s) of the current window" in w for w in res.warnings)


def _quantity_window(n, mu, seed):
    r = np.random.default_rng(seed)
    a = r.normal(mu, 1, n)
    b = r.normal(0, 1, n)
    return pd.DataFrame({"A": a, "B": b, "Y": 2 * a + b + r.normal(0, 1, n)})


@pytest.mark.parametrize("column", ["Y", "A"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_an_infinite_cell_in_a_quantity_is_left_out_and_counted_not_refused(column, sign):
    """G2 audit: one inf refused the whole attribution ('Input y contains infinity')."""
    base, cur = _quantity_window(300, 0.0, 3), _quantity_window(300, 1.0, 4)
    cur.loc[0, column] = sign * np.inf
    res = _attribute(ABY, base, cur, "Y")
    expected = float(stats.ks_2samp(base["Y"], cur["Y"].iloc[1:]).pvalue)
    assert res.outcome_change_p_value == pytest.approx(expected, rel=1e-9)
    assert res.not_assessable == []
    assert {c.node for c in res.contributions} == {"A", "B", "Y"}
    assert any(f"'{column}' (1 of 300 rows)" in w for w in res.warnings)
    json.dumps(res.to_dict(), allow_nan=False)


def test_infinite_cells_above_the_ceiling_refuse_with_the_count():
    """The ceiling an empty cell meets applies: 25% infinite outcome cells refuse, counted."""
    base, cur = _quantity_window(300, 0.0, 3), _quantity_window(300, 1.0, 4)
    cur.loc[:74, "Y"] = np.inf
    res = _attribute(ABY, base, cur, "Y")
    assert res.contributions == []
    assert res.not_assessable and "75 of 300 row(s) of the current window" in res.not_assessable[0]


def test_the_handler_reads_an_infinite_text_cell_as_left_out():
    """The examiner's door: windows sent as JSON with 'inf' in the current Y."""
    base, cur = _binary_window(300, 0.3, 1), _binary_window(300, 0.3, 2).astype(object)
    cur.loc[0, "Y"] = "inf"
    env = handle_attribute(
        {
            "serialized": {"gml": ABY},
            "options": {"outcome": "Y"},
            "dataset_ref": {
                "inline_json_baseline": base.to_dict(orient="records"),
                "inline_json_current": cur.to_dict(orient="records"),
            },
        }
    )
    data = env["data"]
    assert data["contributions"] == []
    assert data["outcome_change_p_value"] >= 0.05
    assert any("infinite" in w for w in data["warnings"])


# --------------------------------------------------------------------------- counterfactual

TY = _gml(["T", "Y"], [("T", "Y")])


def _ty(seed=0, n=400):
    r = np.random.default_rng(seed)
    t = r.integers(0, 2, n).astype(float)
    return pd.DataFrame({"T": t, "Y": 3 * t + r.normal(0, 0.1, n)})


@pytest.mark.parametrize("held", [5, 50, -2.0, "5"])
def test_a_factual_treatment_outside_the_training_values_is_said(held):
    """G2 audit: T = 5 against T in {0, 1} was answered effect -42.1 with notes []."""
    res = compute_counterfactual(TY, _ty(), "T", "Y", {"T": held, "Y": 15.0}, 1)
    notes = [n for n in res.notes if n.startswith("The factual value")]
    assert len(notes) == 1
    assert "outside the values of 'T' in the training data (0 to 1)" in notes[0]
    assert res.counterfactual_value is not None  # still computed, as the intervention side is


# (0.5, 1) left this list at G2-R3 (2026-12-01): 0.5 lies between the levels of
# this 0/1 column, no row held it, and it is refused since then
# (test_fix_g2r3_stats_counterfactual.py); the interior control is a continuous T.
@pytest.mark.parametrize("held, to", [(0, 1), (1, 0)])
def test_a_factual_treatment_inside_the_training_values_gets_no_note(held, to):
    """Healthy control: a record inside the range is answered with no extrapolation note."""
    res = compute_counterfactual(TY, _ty(), "T", "Y", {"T": held, "Y": 3.0 * held}, to)
    assert not [n for n in res.notes if "outside the values" in n]
    assert res.effect is not None and math.isfinite(res.effect)


# --------------------------------------------------------------------------- mediation

AMY = _gml(["A", "M", "Y"], [("A", "M"), ("M", "Y"), ("A", "Y")])
NO_AM = _gml(["A", "M", "Y"], [("M", "Y"), ("A", "Y")])
NO_PATH = _gml(["A", "M", "Y"], [("M", "Y")])


def _amy(seed=0, n=400):
    r = np.random.default_rng(seed)
    a = r.integers(0, 2, n).astype(float)
    m = a + r.normal(0, 1, n)
    return pd.DataFrame({"A": a, "M": m, "Y": 2.5 * a + m + r.normal(0, 1, n)})


def _gap(d):
    return float(d.loc[d.A == 1, "Y"].mean() - d.loc[d.A == 0, "Y"].mean())


@pytest.mark.parametrize("column", ["Y", "M"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("seed", [0, 1])
def test_one_infinite_cell_is_left_out_and_the_split_measured(column, sign, seed):
    """G2 audit: one inf in 400 rows: 'Mediation raised: endog contains inf or nans'."""
    d = _amy(seed)
    d.loc[0, column] = sign * np.inf
    dec = decompose_mediation(AMY, d, ["A"], ["Y"], ["M"]).decompositions[0]
    # The total effect of a 0/1 attribute with nothing to hold equal is the raw gap
    # over the rows analysed.
    assert dec.total_effect == pytest.approx(_gap(d.iloc[1:]), rel=1e-9)
    assert dec.natural_direct_effect is not None and dec.natural_indirect_effect is not None
    assert any(f"{column} (1 of 400)" in n and "DROPPED" in n for n in dec.notes)


def test_healthy_rows_are_all_analysed():
    """Healthy control: no row is left out and the total is the gap over all 400."""
    d = _amy(0)
    dec = decompose_mediation(AMY, d, ["A"], ["Y"], ["M"]).decompositions[0]
    assert dec.total_effect == pytest.approx(_gap(d), rel=1e-9)
    assert not any("DROPPED" in n for n in dec.notes)
    assert dec.natural_indirect_effect == pytest.approx(
        dec.total_effect - dec.natural_direct_effect
    )


def test_no_indirect_effect_through_a_mediator_the_graph_puts_on_no_path():
    """G2 audit: without A -> M the same NIE 1.251 and proportion 0.364 were reported."""
    d = _amy(0)
    dec = decompose_mediation(NO_AM, d, ["A"], ["Y"], ["M"]).decompositions[0]
    assert dec.total_effect == pytest.approx(_gap(d), rel=1e-9)
    assert dec.natural_direct_effect is None
    assert dec.natural_indirect_effect is None
    assert dec.proportion_mediated is None
    assert any("draws no directed path from 'A' through 'M' to 'Y'" in n for n in dec.notes)
    healthy = decompose_mediation(AMY, d, ["A"], ["Y"], ["M"]).decompositions[0]
    assert healthy.natural_indirect_effect is not None
    assert not any("through 'M'" in n for n in healthy.notes)


@pytest.mark.parametrize(
    "treatments, outcomes, mediators, said",
    [
        ([], ["Y"], ["M"], "No treatments or no outcomes"),
        (["A"], [], ["M"], "No treatments or no outcomes"),
        (["A"], ["Y"], [], "No mediators"),
    ],
)
def test_an_empty_request_says_nothing_was_decomposed(treatments, outcomes, mediators, said):
    """G2 audit: treatments [] returned an empty result with warnings []."""
    res = decompose_mediation(AMY, _amy(0), treatments, outcomes, mediators)
    assert res.decompositions == []
    assert len(res.warnings) == 1 and res.warnings[0].startswith(said)


# --------------------------------------------------------------------------- refutation


def test_a_graph_with_no_path_gets_no_base_estimate():
    """G2 audit: base_estimate 0.0 (DoWhy's graph-asserted zero) on a raw gap of 3.44."""
    d = _amy(0, n=300)
    res = run_refutation_suite(NO_PATH, d, "A", "Y")
    assert res.base_estimate is None
    assert res.robustness_score is None
    assert res.outcomes == []
    assert res.warnings[-1].startswith("The graph holds no directed path from 'A' to 'Y'")


def test_the_refute_handler_derives_no_e_value_from_the_graphs_zero():
    """G2 audit: handle_refute answered base 0.0 and E-value 1.0, success true."""
    d = _amy(0, n=300)
    env = handle_refute(
        {
            "serialized": {"gml": NO_PATH},
            "dataset_ref": {"inline_csv": d.to_csv(index=False)},
            "options": {"treatment": "A", "outcome": "Y"},
        }
    )
    json.dumps(env, allow_nan=False)
    assert env["data"]["base_estimate"] is None
    assert env["data"]["e_value"]["e_value"] is None
    assert env["data"]["e_value"]["reason"]


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_drawn_path_is_stress_tested_and_one_infinite_cell_left_out(sign):
    """Healthy control, and G2 audit: one inf outcome cell gave 'estimator returned nan'."""
    d = _amy(0, n=300)
    d.loc[0, "Y"] = sign * np.inf
    res = run_refutation_suite(AMY, d, "A", "Y")
    assert res.base_estimate == pytest.approx(_gap(d.iloc[1:]), rel=1e-6)
    assert any("Y (1 of 300)" in w for w in res.warnings)


# --------------------------------------------------------------------------- role split


def _roles_frame(seed, determined, n=2000):
    r = np.random.default_rng(seed)
    g = np.where(r.random(n) < 0.5, "b", "a")
    w = (g == "b").astype(float) + (0.0 if determined else r.normal(0, 1, n))
    y = 1.0 * (g == "b") + 1.5 * w + r.normal(0, 1, n)
    return pd.DataFrame({"g": g, "W": w, "Y": y})


@pytest.mark.parametrize("seed", [0, 1])
def test_a_mediator_the_group_determines_leaves_the_split_unreported(seed):
    """G2 audit: direct = whole gap with a tight interval and E 7.75, indirect 0.0."""
    df = _roles_frame(seed, determined=True)
    out = decompose_disparity_by_roles(
        df, "Y", "g", mediators=["W"], focal="b", reference="a", n_bootstrap=60
    )
    assert out["status"] == "measured"
    gap = float(df.loc[df.g == "b", "Y"].mean() - df.loc[df.g == "a", "Y"].mean())
    assert out["parts"]["total"]["value"] == pytest.approx(gap, rel=1e-9)
    for k in ("direct", "indirect"):
        part = out["parts"][k]
        assert part["value"] is None and part["ci"] is None and part["shown"] is None
        assert part["e_value"] is None and "not identified" in part["e_value_reason"]
        assert "['W']" in part["reason"]
    assert out["counterfactual_means"]["focal_switched_with_reference_mediators"] is None
    assert any(
        w.startswith("the direct and indirect part(s) are not identified") for w in out["warnings"]
    )
    assert not any("extrapolated" in w for w in out["warnings"])
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize("seed", [0, 1])
def test_a_mediator_that_varies_within_the_group_is_split(seed):
    """Healthy control: the direct part is the mediation formula recomputed by least squares."""
    df = _roles_frame(seed, determined=False)
    out = decompose_disparity_by_roles(
        df, "Y", "g", mediators=["W"], focal="b", reference="a", n_bootstrap=60
    )
    f, r = df[df.g == "b"], df[df.g == "a"]
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(f)), f.W]), f.Y.to_numpy(), rcond=None)
    cross = float(np.mean(coef[0] + coef[1] * r.W.to_numpy()))
    assert out["parts"]["direct"]["value"] == pytest.approx(cross - r.Y.mean(), rel=1e-6)
    assert out["parts"]["direct"]["value"] == pytest.approx(1.0, abs=0.2)
    assert out["parts"]["indirect"]["value"] is not None
    assert not [w for w in out["warnings"] if "not identified" in w]


def test_a_confounder_the_group_determines_leaves_direct_and_spurious_unreported():
    """With no mediator the indirect part is 0 by construction and stays; the rest is unread."""
    r = np.random.default_rng(2)
    g = np.where(r.random(1500) < 0.5, "b", "a")
    z = (g == "b").astype(float)
    df = pd.DataFrame({"g": g, "Z": z, "Y": 1.0 * (g == "b") + 2.0 * z + r.normal(0, 1, 1500)})
    out = decompose_disparity_by_roles(
        df, "Y", "g", confounders=["Z"], focal="b", reference="a", n_bootstrap=40
    )
    assert out["parts"]["direct"]["value"] is None
    assert out["parts"]["spurious"]["value"] is None
    assert out["parts"]["indirect"]["value"] == pytest.approx(0.0, abs=1e-12)
    assert out["parts"]["total"]["value"] is not None


@pytest.mark.parametrize("num, den", [(0.6, 1.0), (1.0, 0.6), (1.0, 1.0), (0.25, 0.5)])
def test_a_risk_of_exactly_one_has_an_e_value(num, den):
    """G2 audit: _e_value(0.6, 1.0) gave None with no reason; the ratio 0.6 is defined."""
    value, reason = _e_value_with_reason(num, den, True, 0.5)
    assert reason is None
    assert value == pytest.approx(_closed_form_e_value(num / den), rel=1e-12)


@pytest.mark.parametrize("num, den", [(0.0, 0.5), (0.5, 0.0), (1.2, 0.5)])
def test_an_undefined_risk_ratio_says_why(num, den):
    value, reason = _e_value_with_reason(num, den, True, 0.5)
    assert value is None and "risk ratio" in reason


def test_a_reference_group_all_favourable_gets_its_e_value():
    """Through the public function: reference all favourable, the direct part's E-value."""
    r = np.random.default_rng(3)
    n = 1200
    g = np.where(r.random(n) < 0.5, "b", "a")
    w = r.normal(0, 1, n)
    y = np.where(g == "a", 1, (r.random(n) < 0.6).astype(int))
    df = pd.DataFrame({"g": g, "W": w, "Y": y})
    out = decompose_disparity_by_roles(
        df, "Y", "g", mediators=["W"], focal="b", reference="a", n_bootstrap=0
    )
    means = out["counterfactual_means"]
    assert means["reference"] == pytest.approx(1.0)
    rr = means["focal_switched_with_reference_mediators"] / means["reference"]
    assert out["parts"]["direct"]["e_value"] == pytest.approx(_closed_form_e_value(rr), rel=1e-9)


# --------------------------------------------------------------------------- SCM counterfactual


def _scm_frame(seed, determined, n=600):
    r = np.random.default_rng(seed)
    a = np.where(r.random(n) < 0.5, "a", "b")
    m = (a == "b").astype(float) + (0.0 if determined else r.normal(0, 1, n))
    y = 1.0 * (a == "b") + 2.0 * m + r.normal(0, 1, n)
    return pd.DataFrame({"A": a, "M": m, "Y": y})


EDGES = [("A", "M"), ("M", "Y"), ("A", "Y")]


@pytest.mark.parametrize("paths", [[["A", "Y"]], [["A", "M", "Y"]]])
@pytest.mark.parametrize("seed", [0, 1])
def test_a_path_specific_counterfactual_of_a_determined_mediator_is_refused(paths, seed):
    """G2 audit: mean change 1.424 [1.35, 1.51] from lstsq's minimum-norm split, notes []."""
    with pytest.raises(ValueError, match="is not identified"):
        scm_counterfactual_fairness(
            _scm_frame(seed, True), EDGES, "A", "Y", "a", "b", n_bootstrap=40, unfair_paths=paths
        )


@pytest.mark.parametrize("seed", [0, 1])
def test_the_total_counterfactual_of_a_determined_mediator_is_measured_without_its_split(seed):
    """The total change does not depend on the split: measured, the tied coefficients withheld."""
    df = _scm_frame(seed, True)
    res = scm_counterfactual_fairness(df, EDGES, "A", "Y", "a", "b", n_bootstrap=40)
    gap = float(df.loc[df.A == "b", "Y"].mean() - df.loc[df.A == "a", "Y"].mean())
    assert res.mean_change == pytest.approx(gap, rel=1e-6)
    assert res.equations["Y"]["A"] is None and res.equations["Y"]["M"] is None
    assert any("are not identified" in n for n in res.notes)
    json.dumps(res.to_dict(), allow_nan=False)


@pytest.mark.parametrize("seed", [0, 1])
def test_a_mediator_with_its_own_noise_gets_its_path_specific_change(seed):
    """Healthy control: along A -> Y alone the change is A's coefficient, recomputed by lstsq."""
    df = _scm_frame(seed, False)
    res = scm_counterfactual_fairness(
        df, EDGES, "A", "Y", "a", "b", n_bootstrap=40, unfair_paths=[["A", "Y"]]
    )
    X = np.column_stack([np.ones(len(df)), df.M, (df.A == "b").astype(float)])
    coef, *_ = np.linalg.lstsq(X, df.Y.to_numpy(), rcond=None)
    assert res.mean_change == pytest.approx(coef[2], rel=1e-6)
    assert res.equations["Y"]["A"] == pytest.approx(coef[2], rel=1e-6)
    assert not any("not identified" in n for n in res.notes)


# --------------------------------------------------------------------------- graph


def test_a_numpy_integer_name_is_written_to_gml_and_read_back():
    """G2 audit: to_gml raised NetworkXError 'np.int64(3) is not a string'."""
    g = CausalFairnessGraph()
    g.add_variable(np.int64(3), protected=True)
    g.add_variable("y", outcome=True)
    g.add_edge(np.int64(3), "y")
    back = nx.parse_gml(g.to_gml())
    assert sorted(back.nodes) == ["3", "y"]
    assert back.nodes["3"]["protected"] == 1 and back.nodes["y"]["outcome"] == 1
    assert list(back.edges) == [("3", "y")]


def test_two_names_with_one_text_are_refused_not_written_twice():
    """G2 audit: 3 and '3' were written as two nodes both labelled "3"."""
    g = CausalFairnessGraph()
    g.add_variable(3, protected=True)
    g.add_variable("3")
    g.add_variable("y", outcome=True)
    g.add_edge(3, "3")
    g.add_edge("3", "y")
    with pytest.raises(ValueError, match="both be written as the GML label '3'"):
        g.to_gml()


def _three(protected_mid: bool) -> CausalFairnessGraph:
    g = CausalFairnessGraph()
    g.add_variable("race", protected=True)
    g.add_variable("mid", protected=protected_mid)
    g.add_variable("hiring", outcome=True)
    g.add_edge("race", "mid")
    g.add_edge("mid", "hiring")
    return g


def test_a_path_through_another_protected_attribute_is_not_called_explainable():
    """G2 audit: race -> gender -> hiring read 'may be explainable'."""
    path = next(p for p in _three(True).discrimination_paths() if p.source == "race")
    assert path.kind == "indirect"
    assert "is itself protected" in path.verdict and "may be explainable" not in path.verdict
    healthy = next(p for p in _three(False).discrimination_paths() if p.source == "race")
    assert "may be explainable" in healthy.verdict and "itself protected" not in healthy.verdict


# --------------------------------------------------------------------------- SEMI-PROVEN pins
#
# The examiner's sabotages of these three left every pin green. Each pin below
# holds the behaviour the sabotage broke.

from vfairness.operations.causal.identify import identify_paths  # noqa: E402
from vfairness.operations.causal.mediate import (  # noqa: E402
    MediationDecomposition,
    MediationResult,
)

XY_CONFOUNDED = _gml(["X", "U", "Y"], [("U", "X"), ("U", "Y"), ("X", "Y")])


@pytest.mark.parametrize(
    "gml, treatments, outcomes, columns, expected",
    [
        (_gml(["X", "Y"], [("X", "Y"), ("Y", "X")]), ["X"], ["Y"], None, None),
        (_gml(["X", "Y"], [("X", "Y")]), ["X"], ["X"], None, None),
        (XY_CONFOUNDED, ["X"], ["Y"], ["X", "Y"], False),
        (XY_CONFOUNDED, ["X"], ["Y"], ["X", "Y", "U"], True),
    ],
)
def test_identification_to_dict_keeps_the_third_state(gml, treatments, outcomes, columns, expected):
    """IdentificationResult.to_dict: None (nothing decided) is never written as False."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = identify_paths(gml, treatments, outcomes, dataset_columns=columns)
    (path,) = res.to_dict()["paths"]
    assert path["is_identifiable"] is expected
    assert path["is_identifiable"] is res.paths[0].is_identifiable
    json.dumps(res.to_dict(), allow_nan=False)


def test_a_mediation_result_forwards_its_warnings():
    """MediationResult: the refusals surface in warnings, so they must reach the dict."""
    res = decompose_mediation(NO_PATH, _amy(0), ["A"], ["Y"], ["M"])
    assert any("no directed path from 'A' to 'Y'" in w for w in res.to_dict()["warnings"])
    assert MediationResult(warnings=["a", "b"]).to_dict()["warnings"] == ["a", "b"]


@pytest.mark.parametrize("total", [None, float("nan"), float("inf")])
def test_mediation_to_dict_writes_an_unmeasured_total_as_null(total):
    """MediationResult.to_dict: an unmeasured total is null with its key kept, never 0.0."""
    dec = MediationDecomposition("A", "Y", "M", total_effect=total, natural_direct_effect=1.25)
    (row,) = MediationResult([dec]).to_dict()["decompositions"]
    assert "total_effect" in row and row["total_effect"] is None
    assert row["natural_direct_effect"] == pytest.approx(1.25)


def test_mediation_to_dict_keeps_a_measured_total():
    """Healthy control: a measured total reaches the dict as the raw gap."""
    d = _amy(0)
    (row,) = decompose_mediation(AMY, d, ["A"], ["Y"], ["M"]).to_dict()["decompositions"]
    assert row["total_effect"] == pytest.approx(_gap(d), rel=1e-9)
