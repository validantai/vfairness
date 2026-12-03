"""A graph variable with no column in the data is refused before any fit, by name.

Measured before the fix, on a graph race -> credit_score -> approved,
race -> approved plus socioeconomic_background -> credit_score and -> approved
over a table without that column: ``compute_counterfactual`` returned no value
and the single note "Counterfactual raised: \"['socioeconomic_background'] not in
index\"" (DoWhy's error from inside the fit; another DoWhy version wrote
"Counterfactual raised: 'socioeconomic_background'"), which names no reason.
``attribute_distribution_change`` fits a mechanism for every node of the graph in
the same way and failed the same way, as "Attribution raised: ...".

A what-if or an attribution from data needs every variable of the graph measured,
and dropping an unmeasured cause from the graph would hide the confounding it
carries, so both now refuse, naming each such variable. Each refusal has a
control on the same data with every variable measured, so a guard that refuses
everything cannot pass this file.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("dowhy")

from vfairness.operations.causal.attribute import attribute_distribution_change  # noqa: E402
from vfairness.operations.causal.counterfactual import compute_counterfactual  # noqa: E402
from vfairness.operations.causal.task_handlers import (  # noqa: E402
    handle_attribute,
    handle_counterfactual,
)


def _gml(nodes, edges):
    parts = ["graph [", "  directed 1"]
    parts += [f'  node [ id {i} label "{n}" ]' for i, n in enumerate(nodes)]
    idx = {n: i for i, n in enumerate(nodes)}
    parts += [f"  edge [ source {idx[a]} target {idx[b]} ]" for a, b in edges]
    return "\n".join(parts + ["]"])


MEASURED = (["T", "X", "Y"], [("T", "X"), ("X", "Y"), ("T", "Y")])

# Where the unmeasured variable sits: a common cause of X and Y, a cause of the
# treatment, a child of the outcome, a node with no arrow, two at once.
UNMEASURED = {
    "common cause": (["U"], [("U", "X"), ("U", "Y")]),
    "cause of the treatment": (["U"], [("U", "T")]),
    "child of the outcome": (["U"], [("Y", "U")]),
    "no arrow": (["U"], []),
    "two of them": (["U", "V"], [("U", "Y"), ("V", "X")]),
}


def _with(extra):
    nodes, edges = MEASURED
    more_nodes, more_edges = extra
    return _gml(nodes + more_nodes, edges + more_edges), sorted(more_nodes)


def _data(n=400, seed=1, shift=0.0):
    r = np.random.default_rng(seed)
    t = r.integers(0, 2, n).astype(float)
    x = 2.0 * t + r.normal(shift, 1.0, n)
    y = 3.0 * t + 0.5 * x + r.normal(0.0, 0.1, n)
    return pd.DataFrame({"T": t, "X": x, "Y": y})


def _cf(gml, data=None, treatment="T", outcome="Y"):
    data = _data() if data is None else data
    factual = {"T": 0.0, "X": float(data["X"].iloc[0]), "Y": float(data["Y"].iloc[0])}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compute_counterfactual(gml, data, treatment, outcome, factual, 1.0)


def _refusals(notes):
    return [n for n in notes if "have no column in the training data" in n]


@pytest.mark.parametrize("where", sorted(UNMEASURED))
def test_the_what_if_refuses_a_graph_variable_with_no_column_naming_it(where):
    gml, missing = _with(UNMEASURED[where])
    result = _cf(gml)
    assert result.counterfactual_value is None
    assert result.effect is None
    assert result.factual_value is None
    refusals = _refusals(result.notes)
    assert len(refusals) == 1, result.notes
    assert f"The graph's variable(s) {missing} have no column" in refusals[0]
    assert "needs every variable of the graph measured" in refusals[0]
    assert refusals[0].endswith("so no counterfactual was computed.")
    assert not any("raised" in n for n in result.notes), result.notes


def test_the_what_if_on_a_graph_of_measured_variables_still_computes():
    """CONTROL: the same data and the graph without the unmeasured node."""
    result = _cf(_gml(*MEASURED))
    assert result.counterfactual_value is not None
    assert result.effect is not None
    assert _refusals(result.notes) == []


def test_a_treatment_with_no_column_keeps_its_own_note_and_is_not_named_twice():
    gml, _ = _with(UNMEASURED["common cause"])
    data = _data().drop(columns=["T"])
    result = _cf(gml, data)
    assert result.counterfactual_value is None
    assert any(n.startswith("The treatment 'T' is not a column") for n in result.notes)
    refusals = _refusals(result.notes)
    assert len(refusals) == 1, result.notes
    assert "['U']" in refusals[0]
    assert "'T'" not in refusals[0]


def test_the_handler_returns_the_refusal_in_the_result_shape_the_platform_reads():
    gml, _ = _with(UNMEASURED["common cause"])
    data = _data()
    row = data.iloc[0]
    envelope = handle_counterfactual(
        {
            "serialized": {"gml": gml},
            "dataset_ref": {"inline_csv": data.to_csv(index=False)},
            "options": {
                "treatment": "T",
                "outcome": "Y",
                "factual": {k: str(v) for k, v in row.items()},
                "intervention_value": 1.0,
            },
        }
    )
    assert envelope["success"] is True
    body = envelope["data"]
    assert body["counterfactual_value"] is None and body["effect"] is None
    assert any("['U'] have no column in the training data" in n for n in body["notes"])


def _attribute(gml, baseline=None, current=None):
    baseline = _data(150, 1) if baseline is None else baseline
    current = _data(150, 2, shift=1.5) if current is None else current
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return attribute_distribution_change(gml, baseline, current, "Y")


@pytest.mark.parametrize("where", sorted(UNMEASURED))
def test_the_attribution_refuses_a_graph_variable_with_no_column_naming_it(where):
    gml, missing = _with(UNMEASURED[where])
    result = _attribute(gml)
    assert result.contributions == []
    assert len(result.not_assessable) == 1, result.not_assessable
    reason = result.not_assessable[0]
    assert reason.startswith(f"the graph's variable(s) {missing} have no column in either window.")
    assert reason.endswith("so nothing was attributed")
    assert reason in result.warnings
    assert not any("raised" in w for w in result.warnings)


@pytest.mark.parametrize("window", ["baseline", "current"])
def test_a_variable_missing_from_one_window_names_that_window(window):
    gml = _gml(*MEASURED)
    frames = {"baseline": _data(150, 1), "current": _data(150, 2, shift=1.5)}
    frames[window] = frames[window].drop(columns=["X"])
    result = _attribute(gml, frames["baseline"], frames["current"])
    assert result.contributions == []
    assert result.not_assessable == [
        f"the graph's variable(s) ['X'] have no column in the {window} window. An attribution "
        "from data needs every variable of the graph measured, and leaving out an unmeasured "
        "cause would hide the confounding it carries, so nothing was attributed"
    ]


def test_the_attribution_on_a_graph_of_measured_variables_still_attributes():
    """CONTROL: X shifts between the windows and carries the change in Y."""
    result = _attribute(_gml(*MEASURED))
    assert result.not_assessable == []
    assert result.contributions
    assert result.contributions[0].node == "X"


def test_the_attribution_handler_returns_the_refusal_as_a_result():
    gml, _ = _with(UNMEASURED["common cause"])
    payload = {
        "serialized": {"gml": gml},
        "options": {"outcome": "Y"},
        "dataset_ref": {
            "inline_json_baseline": _data(150, 1).to_dict(orient="records"),
            "inline_json_current": _data(150, 2, shift=1.5).to_dict(orient="records"),
        },
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        envelope = handle_attribute(payload)
    assert envelope["success"] is True
    assert envelope["data"]["contributions"] == []
    assert envelope["data"]["not_assessable"][0].startswith(
        "the graph's variable(s) ['U'] have no column in either window."
    )
