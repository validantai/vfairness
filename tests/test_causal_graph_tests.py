"""Testing a stated causal graph against the data, the E-value, and path-specific counterfactuals.

Each group has a control asserting the healthy case's real answer, so a check
that refuses everything cannot pass this file.
"""

from __future__ import annotations

import dataclasses
import io
import json
import math
from typing import List, Optional, Sequence, cast

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.operations.causal import (
    GraphTestResult,
    IndependenceTest,
    check_graph_against_data,
    e_value_for_estimate,
    e_value_from_risk_ratio,
    implied_independencies,
    scm_counterfactual_fairness,
)
from vfairness.operations.causal import graph_tests as _gt
from vfairness.operations.causal.task_handlers import _HANDLERS, handle_test_graph


def _graph(edges, nodes=()):
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from(edges)
    return g


def _gml(nodes, edges):
    lines = ["graph [", "  directed 1"]
    idx = {n: i for i, n in enumerate(nodes)}
    for n in nodes:
        lines += ["  node [", f"    id {idx[n]}", f'    label "{n}"', "  ]"]
    for a, b in edges:
        lines += ["  edge [", f"    source {idx[a]}", f"    target {idx[b]}", "  ]"]
    lines.append("]")
    return "\n".join(lines)


@pytest.fixture(scope="module")
def chain_data():
    rng = np.random.default_rng(7)
    n = 2000
    x = rng.normal(size=n)
    m = 0.8 * x + rng.normal(size=n)
    y = 0.6 * m + rng.normal(size=n)
    return pd.DataFrame({"X": x, "M": m, "Y": y})


# ---------------------------------------------------------------- implied independencies


def test_a_chain_implies_its_ends_are_independent_given_the_middle():
    (s,) = implied_independencies(_graph([("X", "M"), ("M", "Y")]))
    assert {s["x"], s["y"]} == {"X", "Y"}
    assert s["given"] == ["M"]


def test_an_unmeasured_node_is_never_in_a_statement():
    g = _graph([("X", "U"), ("U", "Y")])
    assert implied_independencies(g, observed=["X", "Y"]) == []
    # An unmeasured node with a measured non-descendant (Z) is still never named,
    # and Y, whose parent is not measured, gives no statement of its own.
    g = _graph([("X", "U"), ("U", "Y")], nodes=["Z"])
    got = implied_independencies(g, observed=["X", "Y", "Z"])
    assert sorted(tuple(sorted((s["x"], s["y"]))) for s in got) == [("X", "Z"), ("Y", "Z")]
    assert all("U" not in (s["x"], s["y"], *s["given"]) for s in got)


def test_a_fully_connected_graph_implies_nothing():
    assert implied_independencies(_graph([("X", "M"), ("M", "Y"), ("X", "Y")])) == []


# ---------------------------------------------------------------- testing against data


def test_data_from_the_stated_chain_do_not_contradict_it(chain_data):
    """CONTROL: the graph that generated the data is not contradicted."""
    r = check_graph_against_data(_graph([("X", "M"), ("M", "Y")]), chain_data)
    (t,) = r.tests
    assert t.state == "consistent"
    assert t.n == 2000
    assert abs(t.partial_correlation) < 0.1


def test_a_missing_arrow_is_found(chain_data):
    """The data have X -> M -> Y; a graph claiming M and Y are unrelated given X is contradicted."""
    data = chain_data.copy()
    r = check_graph_against_data(_graph([("X", "M"), ("X", "Y")]), data)
    states = {(t.x, t.y): t.state for t in r.tests}
    assert states[("M", "Y")] == "contradicted"
    assert r.counts()["contradicted"] == 1


# The conditioning variables are accounted for flexibly: a correct graph whose
# relations are curved must not read as contradicted (the linear adjustment
# contradicted each of these in every run at 20000 rows).


def _curved_chain(n, seed, kind, direct=0.0):
    """X -> M -> Y with a two-valued X; ``direct`` adds X -> Y, which makes the chain graph wrong."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n).astype(float)
    m = 1.2 * x + rng.normal(0, 1, n)
    if kind == "logistic":
        y = (rng.random(n) < 1 / (1 + np.exp(-(2.0 * m - 1.0 + direct * x)))).astype(float)
    elif kind == "exponential":
        y = np.exp(0.8 * m) + rng.normal(0, 1, n) + direct * x
    else:  # a threshold
        y = (m > 1.0).astype(float) * 2 + rng.normal(0, 0.5, n) + direct * x
    return pd.DataFrame({"X": x, "M": m, "Y": y})


_CHAIN = [("X", "M"), ("M", "Y")]


@pytest.mark.parametrize("kind", ["logistic", "exponential", "threshold"])
def test_a_correct_graph_with_a_curved_relation_is_not_contradicted(kind):
    """Across seeds, so that one lucky draw cannot pass it: at most the nominal share is contradicted."""
    states = [
        check_graph_against_data(_graph(_CHAIN), _curved_chain(20000, seed, kind)).tests[0]
        for seed in range(12)
    ]
    assert all(t.adjustment == "flexible" for t in states)
    assert sum(t.state == "contradicted" for t in states) <= 3
    assert max(abs(t.partial_correlation) for t in states) < 0.03


@pytest.mark.parametrize("kind", ["logistic", "exponential", "threshold"])
def test_a_missing_arrow_is_still_found_when_the_relations_are_curved(kind):
    """CONTROL for the test above: the flexible adjustment does not explain a real direct link away."""
    for seed in range(4):
        (t,) = check_graph_against_data(
            _graph(_CHAIN), _curved_chain(20000, seed, kind, direct=1.0)
        ).tests
        assert t.state == "contradicted", (kind, seed)
        assert abs(t.partial_correlation) > 0.1


def test_a_relation_that_needs_two_conditioning_variables_together_is_not_a_contradiction():
    """X and Y each follow the product of their two shared parents, and nothing links X and Y themselves.

    An adjustment that takes each parent on its own leaves the product in both,
    which then reads as a link between X and Y.
    """
    g = _graph([("A", "X"), ("B", "X"), ("A", "Y"), ("B", "Y")])
    contradicted = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        n = 20000
        a = rng.normal(0, 1, n)
        b = rng.normal(0, 1, n)
        x = a * b + rng.normal(0, 1, n)
        y = a * b + rng.normal(0, 1, n)
        r = check_graph_against_data(g, pd.DataFrame({"A": a, "B": b, "X": x, "Y": y}))
        (t,) = [t for t in r.tests if {t.x, t.y} == {"X", "Y"}]
        assert t.given == ["A", "B"]
        assert abs(t.partial_correlation) < 0.05, seed
        contradicted += t.state == "contradicted"
    assert contradicted <= 2


def test_the_adjustment_is_only_as_rich_as_the_rows_carry():
    g = _graph(_CHAIN)
    by_rows = {
        n: check_graph_against_data(g, _curved_chain(n, 3, "exponential")).tests[0].adjustment
        for n in (40, 80, 400)
    }
    assert by_rows == {40: "linear", 80: "cubic", 400: "flexible"}
    # No conditioning variable: nothing to adjust for.
    (t,) = check_graph_against_data(
        _graph([], nodes=["X", "Y"]), _curved_chain(400, 3, "exponential")[["X", "Y"]]
    ).tests
    assert t.adjustment == "none"


def test_a_two_valued_conditioning_variable_needs_only_itself_and_repeated_terms_cost_nothing():
    rng = np.random.default_rng(5)
    n = 4000
    x = rng.normal(0, 1, n)
    two = (x + rng.normal(0, 1, n) > 0).astype(float)
    three = np.digitize(x + rng.normal(0, 1, n), [-0.5, 0.5]).astype(float)
    for m, name in ((two, "two"), (three, "three")):
        y = 0.7 * m + rng.normal(0, 1, n)
        (t,) = check_graph_against_data(
            _graph(_CHAIN), pd.DataFrame({"X": x, "M": m, "Y": y})
        ).tests
        assert t.state == "consistent", name
        assert t.p_value is not None and 0.0 <= t.p_value <= 1.0


def test_the_p_value_counts_the_terms_that_were_adjusted_for():
    """Fourteen terms were removed (the variable, its square and cube, nine steps, and one data-chosen step per tested variable), not one variable.

    Both tested variables are numbers, so the covariance measure tests them on
    those terms, each row's term divided by one minus its leverage on them.
    The two steps are found here by trying every cut (``_reference_steps``).
    """
    data = _curved_chain(400, 9, "exponential")
    data["X"] = data["X"] + np.random.default_rng(9).normal(0, 1, 400)
    (t,) = check_graph_against_data(_graph(_CHAIN), data).tests
    terms, level = _gt._adjustment(data[["M"]].to_numpy())
    assert (t.adjustment, level, terms.shape[1], t.test) == ("flexible", "flexible", 12, "gcm")
    x, y, m = (data[c].to_numpy() for c in ("X", "Y", "M"))
    steps = _reference_steps([m], [(x, 0), (y, 0)], terms)
    assert steps.shape[1] == 2
    ref = _reference_covariance(x, y, np.column_stack([terms, steps]))
    assert 1e-6 < ref < 0.9 and t.p_value == pytest.approx(ref, rel=1e-9)
    # CONTROL: without the two steps the p-value is another one.
    assert abs(_reference_covariance(x, y, terms) - ref) > 1e-4


def test_a_weak_contradicted_link_says_that_it_is_weak():
    """Significant with many rows, yet weak: the reason says so and the state does not hide it."""
    rng = np.random.default_rng(11)
    n = 200000
    x = rng.normal(0, 1, n)
    m = x + rng.normal(0, 1, n)
    y = m + 0.03 * x + rng.normal(0, 1, n)
    (t,) = check_graph_against_data(_graph(_CHAIN), pd.DataFrame({"X": x, "M": m, "Y": y})).tests
    assert t.state == "contradicted"
    assert abs(t.partial_correlation) < 0.05
    assert "weak link" in t.reason
    # CONTROL: a strong one carries no such remark.
    y2 = m + 0.8 * x + rng.normal(0, 1, n)
    (t2,) = check_graph_against_data(_graph(_CHAIN), pd.DataFrame({"X": x, "M": m, "Y": y2})).tests
    assert t2.state == "contradicted" and t2.reason == ""


def test_the_result_names_its_method_and_states_its_limit(chain_data):
    r = check_graph_against_data(_graph(_CHAIN), chain_data)
    assert r.method == "partial_correlation_flexible_adjustment_fisher_z_holm"
    assert any("straight line" in a for a in r.assumptions)
    assert r.to_dict()["tests"][0]["adjustment"] in {"flexible", "cubic", "linear"}


def test_what_cannot_be_tested_is_said_not_passed(chain_data):
    """A date or a duration is neither a number nor a set of groups: said, with no p-value."""
    for when in (
        pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(len(chain_data)), unit="D"),
        pd.to_timedelta(np.arange(len(chain_data)), unit="h"),
    ):
        data = chain_data.assign(M=when)
        (t,) = check_graph_against_data(_graph([("X", "M"), ("M", "Y")]), data).tests
        assert t.state == "not_tested"
        assert t.reason == "Not numeric, so this test does not apply: M."
        assert t.p_value is None and t.test == "" and t.strength is None
    few = check_graph_against_data(_graph([("X", "M"), ("M", "Y")]), chain_data.head(10))
    assert few.tests[0].state == "not_tested"
    assert "complete rows" in few.tests[0].reason


_TEXT_ASSUMPTION = (
    "A column stored as text is compared by its groups, never as a quantity. Held equal, it "
    "enters with one 0/1 column per group except the first, and these take part in the pairwise "
    "products; where two or more are held equal and the rows carry them beside each number held "
    "equal with its square and its cube, within the limit of rows times terms, one 0/1 column per "
    "combination of their groups that occurs, except the first, takes their place, at most 400, "
    "and the groups of each still take part in the "
    "products with numbers. Tested, all its groups are compared at once with a score test whose "
    "variance follows each row's fitted group shares, so it holds when the other variable's "
    "spread changes with the variables held equal; groups with fewer than 30 rows are left out. "
    "Against a number this finds a difference between groups in the average, not a difference in "
    "spread only; against another text column, a difference in its mix of groups. The strength is "
    "on the same 0 to 1 scale."
)
_NUMBERS_ASSUMPTION = (
    "Where both tested variables are numbers (or yes/no columns) and the limits below name no "
    "other test, the test is the generalised covariance measure (Shah and Peters 2020). Its "
    "variance is taken under the implied independence, from each row's fitted spread of both "
    "numbers (for a yes/no variable, its fitted rate), divided by one minus the row's leverage, "
    "so it holds when the spread of the two numbers moves with the terms of the adjustment and "
    "when many groups are held equal on few rows."
)
_LIMIT_ASSUMPTION = (
    "Where a statement's p-value is below the level and one row carries more than half of its score "
    "(three quarters of its statistic), the p-value is raised to that of the same test over the "
    "other rows where that is larger, so a contradiction does not rest on that row alone. Two "
    "variables of two values each, with only text or nothing held equal, are tested by Fisher's "
    "exact count of the rows where their rarer values meet. Where few rows carry another statement "
    "(fewer than 5 rows expected in a combination of categories, a score whose kurtosis exceeds "
    "1/5, as a heavy tail or a rare value gives, or a number with a value beyond the bound that as "
    "many rows of normal noise cross with chance 1/20 where its spread is known, read against the "
    "spread the other rows give it on the variables held equal (clean data cross it more often, as "
    "that spread is estimated), as a data-entry error gives), two numbers both enter by the normal "
    "scores of the ranks of what a Huber fit on the variables held equal leaves of each. A group or "
    "a yes/no value against such a number takes its p-value from the chi-square where the normal "
    "scores of the number's ranks leave the score's kurtosis at 1/50 or below, as about 150 rows of "
    "a rare group give, and otherwise from rearranging the rows within the groups held equal when "
    "only text or nothing is held equal, and from drawing each row's group or yes/no value from its "
    "fitted shares when a number is held equal; the number enters by the normal scores of the ranks "
    "of what a robust fit on the variables held equal leaves of it (a Huber fit, or with only text "
    "or nothing held equal its distance from the median of its group), and the one row where that "
    "is most extreme is left out. Categories against categories are rearranged the same way with "
    "only text or nothing held equal, and are not tested with a number held equal (text, or a "
    "number of two values, with fewer than 5 rows expected in a combination). A rearranged or drawn "
    "p-value takes as many draws as Holm's threshold across the statements tested needs, within a "
    "limit of rows times draws."
)
_STRENGTH_ASSUMPTION = (
    "The strength of a comparison by group is corrected for what chance alone adds, so with no link it is "
    "0 or near 0 for any number of groups."
)
_FIRST_ASSUMPTION = (
    "Each statement is tested after the conditioning variables are accounted for flexibly, with "
    "these terms as far as the rows carry them (20 rows per term), at most 400000000 rows times "
    "terms in all: each number with its square and its cube, or, with 5 to 40 values, by each of "
    "its values as text is by its groups, as far as the rows and that limit carry that beside the "
    "other terms, the numbers of fewest values first; each text column by its groups, or, where "
    "two or more are held equal and the rows and that limit carry their combinations beside each "
    "number with its square and its cube (10 rows per combination where three or more are held "
    "equal), all of them together by the combinations of their groups that occur, at most 400; "
    "the products of every pair of conditioning variables, of the numbers themselves and the "
    "groups of each text column (none between text columns that enter by their combinations), at "
    "most 100 columns; where the rows carry all of these and 9 steps at the quantiles of each "
    "number of more than 10 values that does not enter by its values (each number of 5 to 10 "
    "values by its values), those steps, up to about the cube root of the rows from 858 rows (at "
    "most 40) as far as the rows and that limit carry them; and in the rows left within that "
    "limit, for each "
    "tested variable (a yes/no one with at least 20 rows of its rarer value) one "
    "more step of each number not followed at each of its values, where it best separates what a "
    "smooth fit on the conditioning variables leaves of that variable. Where the rows or that "
    "limit do not carry each number's square and cube beside the groups of each text column, the "
    "numbers enter by themselves alone, with no product or step. So a "
    "curved, stepped or joint relation of one tested variable with the conditioning variables "
    "does not by itself read as a contradiction. Where both tested variables follow the same "
    "curve, step or joint relation, what the adjustment misses of it can still read as a "
    "contradiction, the more often the more rows a statement is tested on or the fewer terms they "
    "carry. The "
    "terms do not follow a joint relation of two conditioning variables beyond their product (a "
    "joint threshold, the square of a number times another number or a group), several steps of "
    "one number that fall between its quantile steps, or a joint relation of three or more "
    "conditioning variables except of text columns by their combinations."
)
#: The first sentence where no statement that names text was compared: word for word the one before
#: text was read, which is true there.
_MAIN_FIRST_ASSUMPTION = (
    "Each statement is tested with a partial correlation after the conditioning variables are accounted for "
    "flexibly (each with its square, its cube and steps at its quantiles, and their pairwise products, when the "
    "rows carry these terms), so a curved or stepped relation with a conditioning variable does not by itself "
    "read as a contradiction."
)
_TOO_FEW_MEET = (
    "Fewer than 5 rows are expected in a combination of the categories of both tested variables, so this "
    "test does not apply: {}, {}."
)


def test_a_mediator_stored_as_text_is_held_equal_by_its_groups(chain_data):
    """The "high"/"low" split of the chain's mediator, held equal, leaves X and Y linked.

    That is the true answer: within each half of M the two ends still covary
    (0.174 on average in the population), so the graph that names only the
    split as the mediator is contradicted. It used to be refused as not numeric.
    """
    data = chain_data.copy()
    data["M"] = np.where(data["M"] > 0, "high", "low")
    r = check_graph_against_data(_graph([("X", "M"), ("M", "Y")]), data)
    (t,) = r.tests
    assert t.state == "contradicted"
    assert t.test == "gcm", "the tested variables are numbers and M, held equal, is text"
    assert t.n == 2000 and t.adjustment == "flexible"
    assert 0.12 < t.partial_correlation < 0.26
    assert t.strength == pytest.approx(abs(t.partial_correlation), rel=1e-12)
    assert t.groups == {}, "no label of a column held equal is written"
    plain = check_graph_against_data(_graph([("X", "M"), ("M", "Y")]), chain_data)
    assert r.assumptions == [*plain.assumptions[:4], _TEXT_ASSUMPTION, *plain.assumptions[4:]]
    assert plain.assumptions[0] == _FIRST_ASSUMPTION
    assert plain.assumptions[4:] == [_NUMBERS_ASSUMPTION, _LIMIT_ASSUMPTION]
    # CONTROL: the continuous mediator itself accounts for the link.
    assert plain.tests[0].state == "consistent"


def test_a_graph_without_testable_statements_says_so(chain_data):
    r = check_graph_against_data(_graph([("X", "M"), ("M", "Y"), ("X", "Y")]), chain_data)
    assert r.tests == []
    assert r.warnings


def test_holm_adjusted_p_values_are_never_below_the_raw_ones():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({k: rng.normal(size=300) for k in "ABCDE"})
    r = check_graph_against_data(_graph([], nodes=list("ABCDE")), df)
    assert len(r.tests) == 10
    for t in r.tests:
        assert t.p_value_holm >= t.p_value
    # The Holm step-down by hand: sort, scale the k-th smallest by (m - k), keep it monotone.
    raw = sorted(t.p_value for t in r.tests)
    expected, running = [], 0.0
    for k, p in enumerate(raw):
        running = max(running, min(1.0, (len(raw) - k) * p))
        expected.append(running)
    got = sorted(t.p_value_holm for t in r.tests)
    assert got == pytest.approx(expected)
    assert got[0] == pytest.approx(min(1.0, 10 * raw[0]))


def test_the_handler_reads_the_graph_and_the_measured_set(chain_data):
    payload = {
        "serialized": {
            "gml": _gml(["X", "M", "Y"], [("X", "M"), ("M", "Y")]),
            "observed": ["X", "M", "Y"],
        },
        "dataset_ref": {"inline_csv": chain_data.to_csv(index=False)},
    }
    out = handle_test_graph(payload)
    assert out["success"] is True, out
    assert out["data"]["counts"] == {"consistent": 1, "contradicted": 0, "not_tested": 0}
    json.dumps(out)  # the envelope is valid JSON
    assert _HANDLERS["vfairness_causal_test_graph"] is handle_test_graph
    assert handle_test_graph({"serialized": payload["serialized"]})["success"] is False, (
        "no dataset, no test"
    )


def test_a_variable_that_does_not_vary_is_not_tested(chain_data):
    data = chain_data.copy()
    data["M"] = 1.0
    (t,) = check_graph_against_data(_graph([("X", "M"), ("M", "Y")]), data).tests
    assert t.state == "not_tested"
    assert t.p_value is None and t.partial_correlation is None
    assert "does not vary" in t.reason


def test_a_column_the_data_lack_is_not_tested(chain_data):
    g = _graph([("X", "M"), ("M", "Y")])
    (t,) = check_graph_against_data(g, chain_data.drop(columns="M"), observed=["X", "M", "Y"]).tests
    assert t.state == "not_tested"
    assert "Not a column" in t.reason


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_an_unusable_alpha_is_refused(chain_data, alpha):
    with pytest.raises(ValueError, match="alpha"):
        check_graph_against_data(_graph([("X", "M"), ("M", "Y")]), chain_data, alpha=alpha)


def test_only_the_first_statements_are_tested_and_the_rest_are_said():
    """Twelve unrelated variables give 66 statements; 60 are tested, 6 say why not."""
    rng = np.random.default_rng(9)
    cols = [f"V{i:02d}" for i in range(12)]
    df = pd.DataFrame({c: rng.normal(size=200) for c in cols})
    r = check_graph_against_data(_graph([], nodes=cols), df)
    assert len(r.tests) == 66
    counts = r.counts()
    assert counts["consistent"] + counts["contradicted"] == 60
    assert counts["not_tested"] == 6
    capped = [t for t in r.tests if t.state == "not_tested"]
    assert all("first 60" in t.reason and t.p_value is None for t in capped)


def test_the_counts_and_the_dict_agree_with_the_tests(chain_data):
    data = chain_data.copy()
    data["Z"] = np.random.default_rng(2).normal(size=len(data))
    data["Z"] = data["Z"] + 0.5 * data["Y"]
    g = _graph([("X", "M"), ("M", "Y")], nodes=["Z"])
    r = check_graph_against_data(g, data)
    states = [t.state for t in r.tests]
    assert r.counts() == {s: states.count(s) for s in ("consistent", "contradicted", "not_tested")}
    assert r.counts()["contradicted"] >= 1, "Z depends on Y, so Z independent of Y is contradicted"
    d = r.to_dict()
    assert d["counts"] == r.counts()
    assert [t["state"] for t in d["tests"]] == states
    json.dumps(d)


def test_the_handler_refuses_a_payload_without_a_graph(chain_data):
    out = handle_test_graph({"dataset_ref": {"inline_csv": chain_data.to_csv(index=False)}})
    assert out["success"] is False


# ---------------------------------------------------------------- numeric statements unchanged


def _random_case(rng, text_columns=0):
    """A random graph over numeric, 0/1, integer, yes/no, skewed, three-valued, constant and partly missing columns.

    ``text_columns`` of the columns are stored as text instead (2 to 5 groups).
    """
    m = int(rng.integers(3, 8))
    cols = [f"V{i}" for i in range(m)]
    graph = _graph(
        [(cols[i], cols[j]) for i in range(m) for j in range(i + 1, m) if rng.random() < 0.3],
        nodes=cols,
    )
    n = int(rng.integers(25, 1500))
    text = (
        set(rng.choice(cols, size=text_columns, replace=False).tolist()) if text_columns else set()
    )
    data = {}
    for c in cols:
        kind = rng.choice(["normal", "binary", "int", "bool", "skew", "three"])
        if c in text:
            data[c] = rng.choice([f"g{i}" for i in range(int(rng.integers(2, 6)))], n)
        elif kind == "normal":
            data[c] = rng.normal(size=n)
        elif kind == "binary":
            data[c] = (rng.random(n) < rng.uniform(0.05, 0.6)).astype(float)
        elif kind == "int":
            data[c] = rng.integers(0, 50, n)
        elif kind == "bool":
            data[c] = rng.random(n) < 0.4
        elif kind == "three":
            data[c] = rng.integers(0, 3, n).astype(float)
        else:
            data[c] = np.exp(rng.normal(size=n))
    df = pd.DataFrame(data)
    for i, c in enumerate(cols[1:], 1):  # dependence along the order, so not every statement holds
        if df[c].dtype == float and rng.random() < 0.6:
            parent = cols[int(rng.integers(0, i))]
            if df[parent].dtype.kind in "fiub":
                df[c] = df[c] + 0.5 * df[parent].astype(float)
    if rng.random() < 0.3:
        c = cols[int(rng.integers(0, m))]
        if df[c].dtype == float:
            df.loc[rng.random(n) < 0.1, c] = np.nan
    if rng.random() < 0.05:
        df[cols[0]] = 1.0
    return graph, df, text


def _bits(v):
    """A float by its bits (``float.hex``), anything else as it is."""
    return v.hex() if isinstance(v, float) else v


_OLD_FIELDS = [
    "x",
    "y",
    "given",
    "state",
    "n",
    "partial_correlation",
    "p_value",
    "p_value_holm",
    "reason",
    "adjustment",
]


def test_numeric_statements_keep_their_rows_and_adjustment_and_take_the_covariance_measure():
    """T1. A statement of numbers and yes/no columns, against the code before text was supported (frozen below).

    Over 80 seeded random graphs that code tested every pair of numbers with
    Fisher's z, which assumes one spread and no few carrying rows (issue
    #132; a 0/1 column of 20 ones against a lognormal number gave 7.5 times
    the level at 0.001). Each statement now takes the covariance measure or,
    where few rows carry it, the exact count, rearranged or drawn rows, as a
    statement that names text does. What a statement was refused for stays
    the same, and so do its rows, its partial correlation where the measure
    reads it on the same terms, and below 858 rows its adjustment, bit for
    bit; the results keep their method and their warnings. The measure reads
    other terms where a number is held equal at the flexible or the cubic
    level (its data-chosen steps, or a step at each value of a number of 5
    to 40 values), and other values where few rows carry two numbers:
    then both enter by the normal scores of the ranks of their Huber
    residuals, and r is that of those scores, recomputed here.
    """
    rng = np.random.default_rng(2026)
    tested = drawn = same = scored = 0
    for _ in range(80):
        graph, df, _text = _random_case(rng)
        old = _main_check_graph_against_data(graph, df)
        new = check_graph_against_data(graph, df)
        for key in ("alpha", "n_rows", "method", "warnings"):
            assert _bits(getattr(new, key)) == _bits(getattr(old, key)), key
        assert _MAIN_FIRST_ASSUMPTION not in new.assumptions
        for t, b in zip(new.tests, old.tests):
            assert (t.x, t.y, t.given) == (b.x, b.y, b.given)
            assert t.groups == {}
            if b.p_value is None:
                assert (t.p_value, t.reason, t.test, t.strength) == (None, b.reason, "", None)
                continue
            assert t.n == b.n
            if t.n < 858:
                assert t.adjustment == b.adjustment
            if t.p_value is None:
                # A refusal the measure has and Fisher's z did not: few expected rows, or determined.
                assert t.reason in (
                    _TOO_FEW_MEET.format(t.x, t.y),
                    "The residuals do not vary once the conditioning variables are accounted for.",
                ), t.reason
                continue
            tested += 1
            assert t.test in ("gcm", "permutation", "randomization", "rank_score"), t.test
            if t.test == "gcm" and t.n < 858:
                assert t.strength == pytest.approx(
                    abs(cast(float, t.partial_correlation)), rel=1e-12
                )
                rows = df[[t.x, t.y, *t.given]].dropna().astype(float)
                stepped = t.adjustment in ("flexible", "cubic") and any(
                    rows[g].nunique() > 2 for g in t.given
                )
                if not stepped:
                    if t.partial_correlation == pytest.approx(
                        b.partial_correlation, rel=1e-8, abs=1e-12
                    ):
                        same += 1
                    else:
                        assert t.partial_correlation == pytest.approx(
                            _scores_correlation(rows, t), rel=1e-8, abs=1e-12
                        )
                        scored += 1
            drawn += t.test != "gcm"
    assert tested > 300 and drawn > 10 and same > 100 and scored > 5, (tested, drawn, same, scored)


def _scores_correlation(rows, t):
    """r of the normal scores of the ranks of both numbers' Huber residuals, on the statement's own terms.

    The basis comes from the module's own ``_basis``: residuals equal in exact
    arithmetic (an integer number given a yes/no column) differ in their last
    bits where the SVD's rounding treats some rows apart, and their ranks
    then follow the LAPACK routine that made the basis, not the test.
    """
    held = rows[t.given].to_numpy()
    terms, _ = _gt._adjustment(held if t.given else np.empty((len(rows), 0)))
    n = len(rows)
    Q = _gt._basis(np.column_stack([np.ones(n), terms]))
    scores = [_gt._rank_scores(_gt._robust_residual(rows[c].to_numpy(), Q)) for c in (t.x, t.y)]
    rx, ry = (v - Q @ (Q.T @ v) for v in scores)
    return float(rx @ ry) / math.sqrt(float(rx @ rx) * float(ry @ ry))


def test_an_unrelated_text_column_leaves_the_numeric_statements_alone():
    """T1. Text columns change nothing in the statements of numbers that do not name them.

    One or two columns of each random graph are stored as text, connected to
    the others, and an isolated text column T is added. Against the same data
    with those columns as numbers (their group codes) and without T, every
    statement that names no text column keeps its n, adjustment, reason, r and
    raw p-value; only the Holm family changes, so p_value_holm and the state
    may move.
    """
    rng = np.random.default_rng(7)
    compared = named = 0
    for case in range(40):
        graph, df, text = _random_case(rng, text_columns=1 + case % 2)
        numbers = df.assign(**{c: pd.factorize(df[c], sort=True)[0].astype(float) for c in text})
        base = {(t.x, t.y): t for t in check_graph_against_data(graph, numbers).tests}
        df["T"] = rng.choice(["p", "q", "r"], size=len(df))
        graph.add_node("T")
        mixed = check_graph_against_data(graph, df)
        for t in mixed.tests:
            if {"T", *text} & {t.x, t.y, *t.given}:
                named += 1
                continue
            b = base[(t.x, t.y)]
            compared += 1
            assert (t.n, t.adjustment, t.given) == (b.n, b.adjustment, b.given)
            if b.p_value is None:
                assert t.p_value is None and t.reason == b.reason
            else:
                assert t.test == b.test
                assert t.partial_correlation == pytest.approx(b.partial_correlation, rel=1e-12)
                assert t.p_value == pytest.approx(b.p_value, rel=1e-12)
    assert compared > 100 and named > 100, (compared, named)


# ---------------------------------------------------------------- columns stored as text
#
# A column stored as text (race, gender) is read as groups, never as a quantity.
# Held equal, it enters the adjustment as a 0/1 block; tested, all its groups are
# compared at once by the group score test. The scenarios are the ones the
# design was chosen on, at 1000 rows with fixed seeds.

_BASE = {
    2: [0.7, 0.3],
    4: [0.55, 0.25, 0.13, 0.07],
    8: [0.40, 0.18, 0.12, 0.10, 0.07, 0.06, 0.04, 0.03],
}
#: Shares that rise with z for the rare groups, and shares that move both ways.
_ALIGNED = {2: [0, 0.6], 4: [0, 0.3, 0.5, 0.7], 8: [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}
_MIXED = {2: [0, -0.6], 4: [0, 0.6, -0.5, 0.7], 8: [0, 0.5, -0.4, 0.6, -0.6, 0.7, -0.5, 0.8]}
#: How each group moves the outcome when the link the graph leaves out is there.
_PATTERN = {2: [0, 1], 4: [0, 1, -1, 1], 8: [0, 1, -1, 1, -1, 1, -1, 1]}
_LETTERS = np.array(list("abcdefghij"))


def _logistic(v):
    return 1.0 / (1.0 + np.exp(-v))


def _draw(eta, rng):
    """One group per row from the shares softmax(eta)."""
    p = np.exp(eta - eta.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    u = rng.random(len(p))[:, None]
    return np.minimum((u > p.cumsum(axis=1)).sum(axis=1), p.shape[1] - 1)


def _text(prefix, codes):
    """Labels "<prefix>a", "<prefix>b", ...: their sorted order is the order of the codes."""
    return np.char.add(prefix, _LETTERS[codes])


def _scenario(kind, groups, n, seed, delta=0.0):
    """One draw: (graph, frame) whose statement A independent of B given the rest holds when delta is 0.

    A is text with ``groups`` groups whose shares move with Z. B is a number
    (kind "plain", "hetero" with spread exp(0.5 z), "skew"), a 0/1 outcome
    ("yes_no"), a number with a four-group text column G held equal as well
    ("text_held"), or text with four groups, given Z and Z2 ("text_vs_text").
    delta > 0 adds the link the graph leaves out.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    base, pattern = np.log(_BASE[groups]), np.array(_PATTERN[groups], float)
    curve = 0.8 * z + 0.4 * z**2
    frame = {"Z": z}
    edges = [("Z", "A"), ("Z", "B")]
    if kind == "text_held":
        g = _draw(np.log([0.4, 0.3, 0.2, 0.1]) + np.outer(z, [0, 0.4, -0.3, 0.5]), rng)
        tilt = np.array([0, 0.5, -0.4, 0.3])[g]
        a = _draw(base + np.outer(z, _MIXED[groups]) + np.outer(tilt, pattern), rng)
        b = curve + np.array([0, -0.4, 0.6, 0.8])[g] + np.exp(0.3 * z) * rng.normal(size=n)
        frame["G"] = _text("c", g)
        edges += [("Z", "G"), ("G", "A"), ("G", "B")]
    elif kind == "text_vs_text":
        z2 = rng.uniform(-1.7, 1.7, n)
        drive = z + 0.5 * z2
        a = _draw(base + np.outer(z, _MIXED[groups]), rng)
        mix = np.outer(pattern, [0, 1, -1, 1])
        eta = np.log([0.5, 0.25, 0.15, 0.10]) + np.outer(drive, [0, 0.5, -0.5, 0.7])
        b = _text("h", _draw(eta + delta * mix[a], rng))
        frame["Z2"] = z2
        # The arrow Z -> Z2 is not in the data; it only keeps "Z independent of Z2"
        # out of the Holm family, so that A and B are the one statement.
        edges += [("Z", "Z2"), ("Z2", "A"), ("Z2", "B")]
    else:
        a = _draw(
            base + np.outer(z, (_ALIGNED if kind in ("hetero", "skew") else _MIXED)[groups]), rng
        )
        if kind == "hetero":
            b = curve + np.exp(0.5 * z) * rng.normal(size=n)
        elif kind == "skew":
            e = (np.exp(0.8 * rng.normal(size=n)) - math.exp(0.32)) / math.sqrt(
                (math.exp(0.64) - 1) * math.exp(0.64)
            )
            b = curve + np.exp(0.4 * z) * e
        elif kind == "yes_no":
            b = (rng.random(n) < _logistic(-1.2 + z + 0.3 * z**2 + delta * pattern[a])).astype(
                float
            )
        else:
            b = curve + rng.normal(size=n)
    if kind not in ("text_vs_text", "yes_no"):
        b = b + delta * pattern[a]
    frame["A"] = _text("g", a)
    frame["B"] = b
    return _graph(edges), pd.DataFrame(frame)


def _pair(result, a, b):
    (t,) = [t for t in result.tests if {t.x, t.y} == {a, b}]
    return t


def _p_of(graph, frame):
    """The p-value of A against B, from the group score or, where few rows carry it with Z held equal, from the ranks."""
    t = _pair(check_graph_against_data(graph, frame), "A", "B")
    assert t.test in ("group_score", "randomization", "rank_score"), t.reason
    return t.p_value


def test_the_group_score_holds_its_size_when_spread_and_shares_move_with_z():
    """T5a. Eight groups whose rare shares rise with z, an outcome whose spread is exp(0.5 z).

    On these 400 seeds (13 of them with groups drawn, where few rows carry the
    score) 0.0375 of these correct graphs are rejected at 0.05.
    """
    ps = np.array([_p_of(*_scenario("hetero", 8, 1000, seed)) for seed in range(400)])
    assert np.mean(ps < 0.05) < 0.08


def test_the_group_score_holds_its_size_across_outcomes_and_group_counts():
    """T5b. 2, 4 and 8 groups against a spreading number, a skewed number, a 0/1 outcome, and with text held equal.

    All 600 skewed draws have their groups drawn; the rates are 0.025 to
    0.075, 0.053 on average.
    """
    rates = {}
    for k, kind in enumerate(("hetero", "skew", "yes_no", "text_held")):
        for groups in (2, 4, 8):
            ps = [_p_of(*_scenario(kind, groups, 1000, [k, groups, seed])) for seed in range(200)]
            rates[(kind, groups)] = float(np.mean(np.array(ps) < 0.05))
    assert max(rates.values()) <= 0.11, rates
    assert np.mean(list(rates.values())) <= 0.07, rates


def test_a_small_second_group_where_a_rare_outcome_rises_holds_its_size():
    """T5c. 30 rows of a second group, placed where a 10% outcome rises, Z held equal.

    On these 400 seeds Fisher's z on the same two groups, as a yes/no column,
    rejected 0.115 of these correct graphs at 0.05. Where fewer than 5 rows
    are expected in the second group with the outcome (222 of the 400 here)
    the chi-square is not trusted, and with a number held equal the statement
    is not tested; the 178 tested reject 5 (0.028).
    """
    graph = _graph([("Z", "A"), ("Z", "B")])
    rejected = tested = 0
    for seed in range(400):
        rng = np.random.default_rng(seed)
        z = rng.normal(size=1000)
        weight = np.exp(z)
        minority = rng.choice(1000, size=30, replace=False, p=weight / weight.sum())
        a = np.full(1000, "majority", dtype=object)
        a[minority] = "minority"
        b = (rng.random(1000) < _logistic(-2.6 + 0.8 * z)).astype(float)
        t = _pair(check_graph_against_data(graph, pd.DataFrame({"Z": z, "A": a, "B": b})), "A", "B")
        assert t.n == 1000
        if t.p_value is None:
            assert t.reason == _TOO_FEW_MEET.format("A", "B")
            continue
        assert t.test == "group_score"
        tested += 1
        rejected += t.p_value < 0.05
    assert tested >= 100
    assert rejected / tested < 0.08


def _pillai_of_the_left_out_link(kind, groups, delta, n=100000):
    """The squared canonical correlations of A and B after the adjustment, summed, on one large draw."""
    graph, frame = _scenario(kind, groups, n, 99, delta)
    terms, _ = _gt._adjustment(frame[["Z", "Z2"] if "Z2" in frame else ["Z"]].to_numpy())
    Q = _gt._basis(np.column_stack([np.ones(n), terms]))

    def block(col):
        v = frame[col]
        if _gt._is_text(v):
            levels = sorted(set(v.tolist()))
            M = _gt._indicators(_gt._codes(v.astype(str), levels), len(levels))
        else:
            M = v.to_numpy(dtype=float)[:, None]
        return _gt._basis(M - Q @ (Q.T @ M))

    return float(np.sum(np.linalg.svd(block("A").T @ block("B"), compute_uv=False) ** 2))


@pytest.mark.parametrize(
    "kind, groups, delta, at_least",
    [("plain", 4, 0.2281, 34), ("yes_no", 8, 0.4759, 30), ("text_vs_text", 4, 0.3482, 29)],
)
def test_the_group_score_finds_a_moderate_link_the_graph_leaves_out(kind, groups, delta, at_least):
    """T6. Power at Pillai's V = 0.02, 40 seeds at 1000 rows.

    delta was calibrated so that the population V is 0.02 (200000 rows); a
    100000-row draw checks it here. These seeds find it in 39, 39 and 29 of 40
    runs (30 before the data-chosen steps); the design's own simulation
    measured 0.978, 0.922 and 0.896, and on 300 of these seeds this head
    finds 0.963, 0.937 and 0.867 where the head before the steps found
    0.963, 0.937 and 0.863.
    """
    assert 0.017 < _pillai_of_the_left_out_link(kind, groups, delta) < 0.023
    found = 0
    for seed in range(40):
        graph, frame = _scenario(kind, groups, 1000, [7, groups, seed], delta)
        t = _pair(check_graph_against_data(graph, frame), "A", "B")
        found += t.state == "contradicted"
    assert found >= at_least


def test_text_held_equal_takes_part_in_the_products_as_one_variable():
    """T7. Race (5 groups), gender and income held equal; each tested number follows income with a race-specific slope.

    Counted by column, the six 0/1 and number columns exceed the five-variable
    limit and no product is built: on these 100 seeds 0.41 of these correct
    graphs were contradicted. Counted by variable there are three, and the
    rate is 0.06.
    """
    edges = [("race", "income"), ("gender", "income")]
    edges += [(v, w) for v in ("race", "gender", "income") for w in ("X", "Y")]
    graph = _graph(edges)
    slope = np.array([0.0, 0.6, 0.3, -0.3, 0.6])
    rejected = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        n = 1000
        race = rng.choice(5, n, p=[0.6, 0.13, 0.17, 0.07, 0.03])
        gender = rng.integers(0, 2, n)
        income = rng.normal(size=n) + 0.3 * gender - 0.2 * (race == 1)
        frame = pd.DataFrame(
            {
                "race": _text("r", race),
                "gender": np.where(gender == 1, "female", "male"),
                "income": income,
                "X": slope[race] * income + 0.3 * gender + rng.normal(size=n),
                "Y": slope[race] * income - 0.2 * gender + rng.normal(size=n),
            }
        )
        t = _pair(check_graph_against_data(graph, frame), "X", "Y")
        assert t.test == "gcm" and t.adjustment == "flexible"
        rejected += t.p_value < 0.05
    assert rejected / 100 <= 0.10


def test_small_groups_of_a_column_held_equal_are_kept():
    """T8. Two groups of 8 rows, held equal, whose X and Y sit far apart: kept, the test holds its size.

    On these 200 seeds the kept groups give 0.050; merged into one group they
    contradict the correct graph in 133 of the 200 runs, because within the
    merged group X and Y move together.
    """
    graph = _graph([("G", "X"), ("G", "Y")])
    shift = np.array([0, 0.3, -0.3, 0.5, 2.5, -2.5])
    rejected = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        g = rng.choice(4, 1000, p=[0.4, 0.3, 0.2, 0.1])
        g[:8], g[8:16] = 4, 5
        frame = pd.DataFrame(
            {
                "G": _text("s", g),
                "X": shift[g] + rng.normal(size=1000),
                "Y": shift[g] + rng.normal(size=1000),
            }
        )
        t = _pair(check_graph_against_data(graph, frame), "X", "Y")
        assert t.n == 1000
        rejected += t.p_value < 0.05
    assert rejected / 200 <= 0.10


_LEFT_OUT = (
    "Groups with fewer than 30 rows (in the sample, where one was drawn) were left out, with their "
    "rows, where these columns were compared by group: A."
)
_TOO_FEW = "Fewer than two groups with at least 30 rows, so this test does not apply: A."


def _grouped(codes, seed, labels="abcde"):
    """Z, A (text with the given codes) and B, which follows Z only."""
    rng = np.random.default_rng(seed)
    n = len(codes)
    z = rng.normal(size=n)
    frame = pd.DataFrame({"Z": z, "A": np.array(list(labels))[codes], "B": z + rng.normal(size=n)})
    return check_graph_against_data(_graph([("Z", "A"), ("Z", "B")]), frame)


def test_small_groups_of_a_tested_column_are_left_out_with_their_rows():
    """T9. A group under 30 rows is left out of a tested column with its rows, and the result says so."""
    rng = np.random.default_rng(31)
    codes = rng.choice(4, size=1000)
    codes[:20] = 4  # a fifth group of 2%
    r = _grouped(codes, 1)
    (t,) = r.tests
    assert t.test == "group_score" and t.state != "not_tested"
    assert t.n == 980
    assert t.groups == {"A": ["a", "b", "c", "d"]}
    assert t.partial_correlation is None, "four groups have no signed correlation"
    assert r.warnings == [_LEFT_OUT]
    # Three groups, one of them small: tested on the other two, with a signed correlation.
    three = rng.choice(2, size=600)
    three[:10] = 2
    (t,) = _grouped(three, 2).tests
    assert (t.n, t.groups) == (590, {"A": ["a", "b"]})
    assert t.partial_correlation is not None and t.test == "group_score"
    # Every group small, or a two-group column with a minority of 20 rows: nothing to compare.
    for codes, seed in (
        (np.repeat(np.arange(5), 20), 3),
        (np.r_[np.zeros(980, int), np.ones(20, int)], 4),
    ):
        r = _grouped(codes, seed)
        (t,) = r.tests
        assert t.state == "not_tested" and t.reason == _TOO_FEW
        assert t.p_value is None and t.test == "" and t.groups == {}
    # CONTROL: no small group, no warning, every row used.
    r = _grouped(rng.choice(5, size=1000), 5)
    assert r.warnings == [] and r.tests[0].n == 1000
    assert r.tests[0].groups == {"A": list("abcde")}
    # Two tested text columns: leaving out B's 15-row group "z", all inside A's
    # 40-row group "a2", leaves "a2" 25 rows, so it goes in the next pass.
    a = np.repeat(["a0", "a1", "a2"], [280, 280, 40])
    b = np.where(np.arange(600) % 2 == 0, "p", "q")
    b[560:575] = "z"
    frame = pd.DataFrame({"Z": rng.normal(size=600), "A": a, "B": b})
    r = check_graph_against_data(_graph([("Z", "A"), ("Z", "B")]), frame)
    (t,) = r.tests
    assert (t.n, t.groups) == (560, {"A": ["a0", "a1"], "B": ["p", "q"]})
    assert r.warnings == [
        "Groups with fewer than 30 rows (in the sample, where one was drawn) were left out, with "
        "their rows, where these columns were compared by group: B, A."
    ]


def test_too_many_groups_is_said_before_too_few():
    """Rule (b) before rule (c): with both, the reason names the column of more than 20 groups."""
    rng = np.random.default_rng(75)
    n = 1000
    many = rng.permutation(np.repeat(np.arange(25), 40))
    few = np.where(np.arange(n) < 20, "rare", "common")
    frame = pd.DataFrame(
        {"Z": rng.normal(size=n), "A": np.char.add("m", many.astype(str)), "B": few}
    )
    (t,) = check_graph_against_data(_graph([("Z", "A"), ("Z", "B")]), frame).tests
    assert t.reason == "More than 20 groups, so this test does not apply: A."


def test_rows_with_a_missing_label_of_a_column_held_equal_are_left_out():
    """A missing label is not a group: exactly the 50 rows without one are left out."""
    rng = np.random.default_rng(77)
    n = 1000
    h = rng.choice(np.array(["north", "south", "west"]), size=n).astype(object)
    h[rng.choice(n, size=50, replace=False)] = None
    x, y = rng.normal(size=n), rng.normal(size=n)
    for labels in (
        pd.Series(h, dtype=object),
        pd.Series(h, dtype="string"),
        pd.Series(h).astype("category"),
    ):
        frame = pd.DataFrame({"H": labels, "X": x, "Y": y})
        t = _pair(check_graph_against_data(_graph([("H", "X"), ("H", "Y")]), frame), "X", "Y")
        assert (t.n, t.test, t.given) == (950, "gcm", ["H"]), labels.dtype


def test_a_name_that_more_than_one_column_carries_is_said_not_tested(chain_data):
    """Two columns named M: every statement that names M says so; the others are tested."""
    data = pd.concat([chain_data, chain_data[["M"]] * 2.0], axis=1)
    data["W"] = np.random.default_rng(3).normal(size=len(data))
    assert list(data.columns) == ["X", "M", "Y", "M", "W"]
    r = check_graph_against_data(_graph([("X", "M"), ("M", "Y")], nodes=["W"]), data)
    named = [t for t in r.tests if "M" in (t.x, t.y, *t.given)]
    others = [t for t in r.tests if "M" not in (t.x, t.y, *t.given)]
    assert len(named) == 2 and len(others) == 2
    for t in named:
        assert t.state == "not_tested" and t.p_value is None
        assert t.reason == "More than one column has this name, so this test does not apply: M."
    assert all(t.test == "gcm" and t.state != "not_tested" for t in others)


def test_what_a_text_column_cannot_be_tested_on_is_said():
    """T10. Identifiers, too many groups, one group, no labels: each said, never a p-value."""
    rng = np.random.default_rng(41)
    n = 500
    z = rng.normal(size=n)
    ids = np.array([f"cust-{i:05d}" for i in range(n)])
    refused = []
    tested_ids = pd.DataFrame({"Z": z, "A": ids, "B": z + rng.normal(size=n)})
    r = check_graph_against_data(_graph([("Z", "A"), ("Z", "B")]), tested_ids)
    assert r.tests[0].reason == _TOO_FEW
    assert "cust-" not in json.dumps(r.to_dict())
    refused += r.tests
    held_ids = pd.DataFrame({"ID": ids, "X": z, "Y": z + rng.normal(size=n)})
    r = check_graph_against_data(_graph([("ID", "X"), ("ID", "Y")]), held_ids)
    (t,) = r.tests
    assert t.reason == "More than 20 groups, so this test does not apply: ID."
    assert "cust-" not in json.dumps(r.to_dict()), "no label of a column held equal is written"
    refused.append(t)
    many = np.repeat(np.arange(25), 40)
    (t,) = _grouped(many, 6, labels="abcdefghijklmnopqrstuvwxy").tests
    assert t.reason == "More than 20 groups, so this test does not apply: A."
    refused.append(t)
    (t,) = _grouped(np.zeros(500, int), 7).tests
    assert t.reason == "A variable does not vary in these rows."
    refused.append(t)
    missing = pd.DataFrame({"Z": z, "A": pd.Series([None] * n, dtype=object), "B": z})
    (t,) = check_graph_against_data(_graph([("Z", "A"), ("Z", "B")]), missing).tests
    assert t.reason == "Only 0 complete rows; at least 30 are needed."
    refused.append(t)
    for t in refused:
        assert t.state == "not_tested"
        assert (t.p_value, t.partial_correlation, t.test, t.strength, t.groups) == (
            None,
            None,
            "",
            None,
            {},
        )


def test_the_warning_names_a_column_only_where_it_was_compared(monkeypatch):
    """Groups left out of a statement that was then refused, or cut by the cap, were never compared."""
    rng = np.random.default_rng(42)
    n = 500
    z = rng.normal(size=n)
    ids = pd.DataFrame(
        {"Z": z, "A": [f"cust-{i:05d}" for i in range(n)], "B": z + rng.normal(size=n)}
    )
    r = check_graph_against_data(_graph([("Z", "A"), ("Z", "B")]), ids)
    assert r.tests[0].reason == _TOO_FEW and r.warnings == []
    # Statements that name T, whose fourth group has 12 rows, tested: the warning names T (CONTROL) ...
    codes = rng.choice(3, size=n)
    codes[:12] = 3
    frame = pd.DataFrame(
        {
            "Q1": rng.normal(size=n),
            "Q2": rng.normal(size=n),
            "T": np.array(list("abcd"))[codes],
            "Y": z + rng.normal(size=n),
            "Z": z,
        }
    )
    graph = _graph([("Z", "T"), ("Z", "Y")], nodes=["Q1", "Q2"])
    r = check_graph_against_data(graph, frame)
    assert _pair(r, "T", "Y").state != "not_tested"
    assert r.warnings == [_LEFT_OUT.replace("group: A.", "group: T.")]
    # ... and nothing once the cap cuts them: only the first statement, Q1 and Q2, is tested.
    monkeypatch.setattr(_gt, "MAX_TESTS", 1)
    r = check_graph_against_data(graph, frame)
    assert [(t.x, t.y) for t in r.tests if t.p_value is not None] == [("Q1", "Q2")]
    assert _pair(r, "T", "Y").reason == "Only the first 1 statements are tested in one run."
    assert r.warnings == []


def test_text_held_equal_that_leaves_no_degrees_of_freedom_is_said():
    """Three text columns of 20 groups held equal on 60 rows take 57 terms: nothing is left to test with."""
    rng = np.random.default_rng(45)
    n = 60
    labels = np.array([f"k{i:02d}" for i in range(20)])
    held = {h: labels[rng.permutation(np.repeat(np.arange(20), 3))] for h in ("H1", "H2", "H3")}
    numbers = pd.DataFrame({**held, "X": rng.normal(size=n), "Y": rng.normal(size=n)})
    grouped = numbers.assign(X=np.repeat(["p", "q"], 30))
    edges = [(h, v) for h in held for v in ("X", "Y")]
    for frame, test in ((numbers, "Fisher's z"), (grouped, "the group score")):
        t = _pair(check_graph_against_data(_graph(edges), frame), "X", "Y")
        assert t.given == ["H1", "H2", "H3"] and t.adjustment == "linear", test
        assert t.state == "not_tested", test
        assert t.reason == "Only 60 complete rows for 57 adjustment terms.", test
        assert (t.p_value, t.test, t.strength, t.groups) == (None, "", None, {}), test


def test_text_dtypes_agree_and_true_false_as_text_is_the_yes_no_column():
    """T10. Object, string and category columns give one answer; True/False stored as text, the yes/no one."""
    rng = np.random.default_rng(43)
    n = 800
    z = rng.normal(size=n)
    codes = rng.choice(3, size=n)
    b = z + 0.2 * (codes == 1) + rng.normal(size=n)
    graph = _graph([("Z", "A"), ("Z", "B")])
    labels = pd.Series(np.array(["red", "green", "blue"])[codes], dtype=object)
    ps = []
    for dtype in (object, "string", "category"):
        frame = pd.DataFrame({"Z": z, "A": labels.astype(dtype), "B": b})
        (t,) = check_graph_against_data(graph, frame).tests
        assert t.test == "group_score" and t.groups == {"A": ["blue", "green", "red"]}
        ps.append(t.p_value)
    assert ps[1] == pytest.approx(ps[0], rel=1e-12) and ps[2] == pytest.approx(ps[0], rel=1e-12)
    flag = codes == 1
    as_text = pd.DataFrame({"Z": z, "A": pd.Series(flag, dtype=object), "B": b})
    as_bool = as_text.assign(A=flag)
    (t_text,) = check_graph_against_data(graph, as_text).tests
    (t_bool,) = check_graph_against_data(graph, as_bool).tests
    assert (t_text.test, t_bool.test) == ("group_score", "gcm")
    assert t_text.groups == {"A": ["False", "True"]}
    assert t_text.partial_correlation == pytest.approx(t_bool.partial_correlation, rel=1e-12)
    # A yes/no column against a number: the same score, variance and p-value either way.
    assert t_text.p_value == pytest.approx(t_bool.p_value, rel=1e-8)


def test_no_label_of_a_column_held_equal_reaches_the_result():
    """A tested statement with text held equal lists the tested column's groups only."""
    rng = np.random.default_rng(47)
    n = 1200
    held = rng.choice(np.array(["held-north", "held-south", "held-west"]), size=n)
    z = rng.normal(size=n) + (held == "held-west")
    tested = np.where(rng.random(n) < _logistic(z), "yes", "no")
    frame = pd.DataFrame({"H": held, "Z": z, "A": tested, "B": z + rng.normal(size=n)})
    edges = [("H", "Z"), ("H", "A"), ("Z", "A"), ("H", "B"), ("Z", "B")]
    r = check_graph_against_data(_graph(edges), frame)
    t = _pair(r, "A", "B")
    assert t.given == ["H", "Z"] and t.test == "group_score"
    assert t.groups == {"A": ["no", "yes"]}
    assert "held-" not in json.dumps(r.to_dict())


@pytest.mark.parametrize("text_is_x", [True, False], ids=["text-as-x", "text-as-y"])
@pytest.mark.parametrize("n", [200, 1000, 5000])
@pytest.mark.parametrize("share", [0.05, 0.10, 0.50])
def test_a_two_group_text_column_matches_its_yes_no_coding(share, n, text_is_x):
    """T3. Two groups tested against a 0/1 column give the yes/no column's r, by the group score.

    The second group in sorted order is the one coded 1, so the sign reads the
    same way. p and the strength, corrected for chance, are the group score's
    own, computed independently. A minority under 30 rows is left out, which
    leaves one group.
    """
    rng = np.random.default_rng([n, int(share * 100), int(text_is_x)])
    z = rng.normal(size=n)
    flag = np.zeros(n, dtype=bool)
    flag[rng.choice(n, size=round(share * n), replace=False)] = True
    other = (rng.random(n) < _logistic(-1 + 0.8 * z + 0.6 * flag)).astype(float)
    name, partner = ("T", "U") if text_is_x else ("V", "U")
    graph = _graph([("Z", name), ("Z", partner)])
    text = pd.DataFrame({"Z": z, name: np.where(flag, "second", "first"), partner: other})
    (t_text,) = check_graph_against_data(graph, text).tests
    (t_bool,) = check_graph_against_data(graph, text.assign(**{name: flag})).tests
    assert (t_text.x == name) is text_is_x
    if round(share * n) < 30:
        assert t_text.state == "not_tested"
        assert (
            t_text.reason
            == f"Fewer than two groups with at least 30 rows, so this test does not apply: {name}."
        )
        return
    assert (t_text.test, t_bool.test) == ("group_score", "gcm")
    assert t_text.groups == {name: ["first", "second"]}
    assert t_text.partial_correlation == pytest.approx(t_bool.partial_correlation, rel=1e-12)
    terms = _gt._adjustment(z[:, None])[0]
    if t_text.adjustment in ("flexible", "cubic"):
        terms = np.column_stack(
            [terms, _reference_steps([z], [(flag.astype(int), 2), (other, 0)], terms)]
        )
    ref = _reference_score(flag.astype(int), 2, other, 0, terms)
    assert t_text.p_value == pytest.approx(ref["p"], rel=1e-10)
    assert t_text.strength == pytest.approx(ref["strength"], rel=1e-10, abs=1e-12)
    assert t_text.n == t_bool.n == n


@pytest.mark.parametrize("n", [60, 200, 1000, 5000])
@pytest.mark.parametrize("share", [0.05, 0.10, 0.50])
def test_a_two_group_text_column_held_equal_matches_its_yes_no_coding(share, n, monkeypatch):
    """T3. Held equal beside a number, two groups as text and as a yes/no column adjust the other pair alike.

    At every adjustment level: 60 rows carry only the linear one, 200 the
    cubic one, 1000 and 5000 the flexible one. A group held equal is never
    left out, also when it has 3 rows. The pair's r is the same; with text
    held equal it is tested by the generalised covariance measure, whose p
    is computed here from the yes/no version's adjustment terms by
    ``_reference_covariance``. The link is weak enough that p lies between
    1e-6 and 0.9, where a relative tolerance means something.
    """
    # The outlier rule, which clean data cross in some draws at its chance of 1/20, is switched
    # off: this is the chi-square's formula.
    monkeypatch.setattr(_gt, "_outlying", lambda *a, **k: False)
    rng = np.random.default_rng([n, int(share * 100), 9])
    w = rng.normal(size=n)
    flag = np.zeros(n, dtype=bool)
    flag[rng.choice(n, size=round(share * n), replace=False)] = True
    x = 0.5 * flag + 0.4 * w + rng.normal(size=n)
    y = 2.0 / math.sqrt(n) * x - 0.3 * flag + 0.5 * w + np.exp(0.3 * w) * rng.normal(size=n)
    graph = _graph([("G", "X"), ("W", "X"), ("G", "Y"), ("W", "Y")])
    text = pd.DataFrame({"G": np.where(flag, "b", "a"), "W": w, "X": x, "Y": y})
    t_text = _pair(check_graph_against_data(graph, text), "X", "Y")
    t_bool = _pair(check_graph_against_data(graph, text.assign(G=flag)), "X", "Y")
    assert (t_text.test, t_bool.test) == ("gcm", "gcm")
    level = {60: "linear", 200: "cubic"}.get(n, "flexible")
    assert t_text.adjustment == t_bool.adjustment == level and t_text.n == t_bool.n == n
    assert t_text.partial_correlation == pytest.approx(t_bool.partial_correlation, rel=1e-10)
    terms, _ = _gt._adjustment(np.column_stack([flag.astype(float), w]))
    if level in ("flexible", "cubic"):
        # The data-chosen steps of w, at the cubic level too; the group, of two values, takes none.
        smooth = np.column_stack(
            [
                flag.astype(float),
                w,
                ((w - w.mean()) / w.std()) ** 2,
                ((w - w.mean()) / w.std()) ** 3,
            ]
        )
        terms = np.column_stack([terms, _reference_steps([w], [(x, 0), (y, 0)], terms, smooth)])
    ref = _reference_covariance(x, y, terms)
    assert 1e-6 < ref < 0.99, ref
    assert t_text.p_value == pytest.approx(ref, rel=1e-8)
    assert t_text.strength == pytest.approx(t_bool.strength, rel=1e-10)
    # The groups and their yes/no coding span the same adjustment: the same p-value.
    assert t_text.p_value == pytest.approx(t_bool.p_value, rel=1e-8)


def _reference_covariance(x, y, terms):
    """The covariance measure's p from its formulas, to check the library against.

    Residuals on [1, terms]; a variable of two values contributes the fitted
    rate's p (1 - p), clipped to [0, 1], a number the fit of its squared
    residuals, floored at 0; one number against a two-valued variable takes
    its squared residual, two numbers the average of both one-sided forms;
    each row's term is divided by one minus its leverage.
    """
    n = len(x)
    X = np.column_stack([np.ones(n), terms])
    u, sv, _ = np.linalg.svd(X, full_matrices=False)
    Q = u[:, sv > sv[0] * max(X.shape) * np.finfo(float).eps]

    def fit(v):
        return Q @ (Q.T @ v)

    rx, ry = x - fit(x), y - fit(y)

    def two(v):
        values = np.unique(v)
        return values if len(values) == 2 else None

    def model(v, r):
        values = two(v)
        if values is None:
            return None
        rate = np.clip((v - r - values[0]) / (values[1] - values[0]), 0.0, 1.0)
        return (values[1] - values[0]) ** 2 * rate * (1.0 - rate)

    vx, vy = model(x, rx), model(y, ry)
    if vx is not None and vy is not None:
        terms_ = vx * vy
    elif vx is not None:
        terms_ = vx * ry**2
    elif vy is not None:
        terms_ = rx**2 * vy
    else:
        sx, sy = np.maximum(fit(rx**2), 0.0), np.maximum(fit(ry**2), 0.0)
        terms_ = (sx * ry**2 + rx**2 * sy) / 2.0
    room = 1.0 - np.sum(Q * Q, axis=1)
    divided = np.where(room > 1e-12, terms_ / np.where(room > 1e-12, room, 1.0), 0.0)
    T = float(np.sum(rx * ry)) ** 2 / float(np.sum(divided))
    return float(stats.chi2.sf(T, 1))


def _reference_steps(held, sides, terms, smooth=None):
    """The data-chosen steps of the adjustment, by trying every cut one at a time, to check the library against.

    ``smooth`` are the smooth terms the cuts are read against: each held
    number with its square and cube and the 0/1 blocks (by default the held
    numbers given, each with its square and cube).
    ``held`` lists the held numbers, ``sides`` the two tested variables as
    (values, groups): group codes and their count for text, a number and 0.
    For each side and held number every cut between two of its distinct
    values with at least 20 rows on each side is tried, and the one whose
    step explains most of what [1, smooth] leave of the side wins: that
    residual's R^2 on the step (of the whole residual block of the 0/1
    columns of every group of a text side; for a number of three or more
    values, the residual of the normal scores of its ranks). A yes/no side whose rarer value has
    fewer than 20 rows chooses none. Per held number, the cuts with the
    larger R^2 first, each at least 20 rows from the cuts kept before it.
    """
    n = len(held[0]) if held else len(terms)
    if smooth is None:
        smooth = np.column_stack(
            [
                c
                for h in held
                for c in (h, ((h - h.mean()) / h.std()) ** 2, ((h - h.mean()) / h.std()) ** 3)
            ]
        )

    def residual(v):
        return np.column_stack([_reference_residual(v[:, j], smooth) for j in range(v.shape[1])])

    candidates = {j: [] for j in range(len(held))}
    for values, groups in sides:
        if groups:
            block = (np.asarray(values)[:, None] == np.arange(groups)[None, :]).astype(float)
            left = residual(block)
        else:
            distinct = np.unique(values)
            if len(distinct) == 2 and min((values == d).sum() for d in distinct) < 20:
                continue
            values = np.asarray(values, float)
            if len(distinct) > 2:
                values = stats.norm.ppf((stats.rankdata(values) - 0.5) / n)
            left = residual(values[:, None])
        left = left - left.mean(axis=0)
        # Orthonormal columns spanning the residual block, by Gram-Schmidt on a QR.
        basis, tri = np.linalg.qr(left)
        left = basis[:, np.abs(np.diag(tri)) > 1e-9 * np.abs(np.diag(tri)).max()]
        for j, h in enumerate(held):
            best = None
            for cut in np.unique(h)[:-1]:
                below = h <= cut
                k = int(below.sum())
                if k < 20 or n - k < 20:
                    continue
                r2 = float((left[below].sum(axis=0) ** 2).sum()) * n / (k * (n - k))
                if best is None or r2 > best[0]:
                    best = (r2, k, cut)
            if best is not None:
                candidates[j].append(best)
    steps = []
    for j, h in enumerate(held):
        kept = []
        for r2, k, cut in sorted(candidates[j], key=lambda c: (-c[0], c[1])):
            if all(abs(k - other) >= 20 for other in kept):
                kept.append(k)
                steps.append((h > cut).astype(float))
    return np.column_stack(steps) if steps else np.empty((n, 0))


def test_products_are_built_for_every_pair_the_rows_carry_and_are_counted_by_variable():
    """A 0/1 block is one variable in the pairwise products; every pair gets its products where the rows carry them.

    Until this change a pair needing more than 19 product columns, or any
    pair where more than five variables were held equal, got none whatever
    the rows. Now the cheapest pairs come first, at most 100 product columns
    in all; where the cubic terms fit but not with every product, the cubic
    level keeps the pairs the rows carry, and the pairs left out are said.
    """
    rng = np.random.default_rng(83)
    n = 2000
    z = rng.normal(size=n)[:, None]
    four = _gt._indicators(rng.choice(4, size=n), 4)  # 3 columns
    five = _gt._indicators(rng.choice(5, size=n), 5)  # 4 columns
    six = _gt._indicators(rng.choice(6, size=n), 6)  # 5 columns
    dropped: List = []
    terms, level = _gt._adjustment(z, [four, five], dropped)
    # z: itself, square, cube, 13 steps at 2000 rows (16); the blocks (3 + 4); products z x four
    # (3), z x five (4) and four x five (12).
    assert (level, terms.shape[1], dropped) == ("flexible", 16 + 7 + 3 + 4 + 12, [])
    terms, _ = _gt._adjustment(np.empty((n, 0)), [five, six], dropped)
    assert terms.shape[1] == 4 + 5 + 20 and dropped == [], "4 x 5 = 20 product columns, kept"
    # At the cap: two blocks of 20 groups would need 361 product columns, over 100: none, and said.
    twenty = _gt._indicators(np.arange(n) % 20, 20)  # 19 columns
    other = _gt._indicators(rng.choice(20, size=n), 20)
    terms, level = _gt._adjustment(np.empty((n, 0)), [twenty, other], dropped)
    assert (level, terms.shape[1], dropped) == ("flexible", 19 + 19, [(0, 1)])
    terms, level = _gt._adjustment(z, [twenty])
    assert (level, terms.shape[1]) == ("flexible", 16 + 19 + 19)
    # Six numbers on 500 rows: no level carries all 15 products; the cubic one keeps the first
    # 7 pairs (18 + 7 = 25 terms, 20 rows each) and says the other 8.
    six_numbers = rng.normal(size=(500, 6))
    dropped = []
    terms, level = _gt._adjustment(six_numbers, (), dropped)
    pairs = [(a, b) for a in range(6) for b in range(a + 1, 6)]
    assert (level, terms.shape[1], dropped) == ("cubic", 25, pairs[7:])
    # Six numbers on 3000 rows: all 15 products beside 14 steps each.
    terms, level = _gt._adjustment(rng.normal(size=(3000, 6)))
    assert (level, terms.shape[1]) == ("flexible", 6 * 17 + 15)
    # With no block, and below 858 rows, the adjustment is the one for numbers alone, bit for bit.
    zz = rng.normal(size=(800, 2))
    got, want = _gt._adjustment(zz), _main_adjustment(zz)
    assert got[1] == want[1] and got[0].shape == want[0].shape
    assert got[0].tobytes() == want[0].tobytes()


def _alone(frame, test="group_score"):
    """The one statement of two columns with nothing held equal, tested by ``test``."""
    (t,) = check_graph_against_data(_graph([], nodes=list(frame.columns)), frame).tests
    assert t.given == [] and t.test == test
    return t


def test_with_nothing_held_equal_the_group_score_is_n_minus_one_r_squared_and_kruskal_wallis(
    monkeypatch,
):
    """T4. Text against a number: T = (n - 1) R^2 of the number on the groups; on ranks T = Kruskal-Wallis H.

    With nothing held equal every row's leverage is 1 / n, so dividing each
    row's term by 1 - 1 / n turns n R^2 into (n - 1) R^2. The strength is R
    corrected for what chance adds: sqrt(((n - 1) R^2 - (G - 1)) / n), whose
    square has mean 0 with no link.
    """
    # The outlier rule, which clean data cross in some draws at its chance of 1/20, is switched
    # off: this is the chi-square's formula.
    monkeypatch.setattr(_gt, "_outlying", lambda *a, **k: False)
    sm = pytest.importorskip("statsmodels.regression.linear_model")
    rng = np.random.default_rng(51)
    for groups, n in ((2, 300), (3, 500), (5, 1500)):
        codes = rng.choice(groups, size=n)
        y = rng.normal(size=n) + 0.25 * (codes == 1)
        t = _alone(pd.DataFrame({"A": _text("g", codes), "B": y}))
        X = np.column_stack([np.ones(n), _gt._indicators(codes, groups)])
        r2 = sm.OLS(y, X).fit().rsquared
        assert t.p_value == pytest.approx(stats.chi2.sf((n - 1) * r2, groups - 1), rel=1e-8)
        assert (n - 1) * r2 > groups - 1, "the fixture needs a link above the chance level"
        assert t.strength == pytest.approx(math.sqrt(((n - 1) * r2 - (groups - 1)) / n), rel=1e-6)
        ranks = stats.rankdata(y)
        t = _alone(pd.DataFrame({"A": _text("g", codes), "B": ranks}))
        h = stats.kruskal(*[y[codes == j] for j in range(groups)]).statistic
        assert t.p_value == pytest.approx(stats.chi2.sf(h, groups - 1), rel=1e-8)


def test_two_text_columns_with_nothing_held_equal_give_pearsons_chi_square_and_cramers_v():
    """T4. The symmetric form for two text columns is (n - 1) / n times Pearson's chi-square, without correction.

    The association is weak enough that every p-value lies between 1e-6 and
    0.5, where a relative tolerance means something. The strength is Cramer's
    V corrected for chance: sqrt(V^2 (n - 1) / n - df / (n min(r - 1, c - 1))).
    Two columns of two groups each take the exact count instead, with the
    same statistic behind their strength.
    """
    rng = np.random.default_rng(53)
    for gx, gy, n, linked in ((2, 2, 400, 0.15), (3, 4, 900, 0.06), (5, 3, 2000, 0.05)):
        a = rng.choice(gx, size=n)
        b = np.where(rng.random(n) < linked, a % gy, rng.choice(gy, size=n))
        frame = pd.DataFrame({"A": _text("g", a), "B": _text("h", b)})
        two = (gx, gy) == (2, 2)
        t = _alone(frame, "permutation" if two else "group_score")
        table = pd.crosstab(frame["A"], frame["B"]).to_numpy()
        ref = stats.chi2_contingency(table, correction=False)
        statistic = ref.statistic * (n - 1) / n
        assert 1e-6 < ref.pvalue < 0.5, (gx, gy, ref.pvalue)
        if two:
            assert t.p_value == pytest.approx(
                _exact_by_enumeration(np.zeros(n, int), a == 1, b == 1), rel=1e-9
            )
        else:
            assert t.p_value == pytest.approx(stats.chi2.sf(statistic, ref.dof), rel=1e-8, abs=0.0)
            assert stats.chi2.isf(t.p_value, ref.dof) == pytest.approx(statistic, rel=1e-8)
        cramer = stats.contingency.association(table, method="cramer")
        chance = ref.dof / (n * (min(gx, gy) - 1))
        assert cramer**2 * (n - 1) / n > chance, "the fixture needs a link above the chance level"
        assert t.strength == pytest.approx(math.sqrt(cramer**2 * (n - 1) / n - chance), rel=1e-8)
        assert (t.partial_correlation is None) == (max(gx, gy) >= 3)


def test_a_text_stratum_held_equal_gives_the_cochran_mantel_haenszel_statistic():
    """T4. Two groups against a 0/1 column, a text stratum held equal: T is the CMH statistic.

    Each row's term of the variance is divided by 1 - 1 / n_k, which turns
    each stratum's p (1 - p) into the hypergeometric variance. The p-value is
    the exact stratified count's (only text is held equal); T shows in the
    strength, sqrt((T - 1) / n).
    """
    ct = pytest.importorskip("statsmodels.stats.contingency_tables")
    rng = np.random.default_rng(57)
    n, strata = 1500, 4
    s = rng.choice(strata, size=n)
    a = (rng.random(n) < 0.3 + 0.1 * (s % 2)).astype(int)
    b = (rng.random(n) < 0.4 - 0.05 * s + 0.08 * a).astype(float)
    frame = pd.DataFrame({"S": _text("s", s), "A": np.where(a == 1, "yes", "no"), "B": b})
    t = _pair(check_graph_against_data(_graph([("S", "A"), ("S", "B")]), frame), "A", "B")
    assert t.given == ["S"] and t.test == "permutation"
    tables = []
    for k in range(strata):
        m = s == k
        tables.append(
            [
                [np.sum((a[m] == 1) & (b[m] == 1)), np.sum((a[m] == 1) & (b[m] == 0))],
                [np.sum((a[m] == 0) & (b[m] == 1)), np.sum((a[m] == 0) & (b[m] == 0))],
            ]
        )
    cmh = (
        ct.StratifiedTable(np.dstack(tables).astype(float))
        .test_null_odds(correction=False)
        .statistic
    )
    assert cmh > 1.0, "the fixture needs a link above the chance level"
    assert n * t.strength**2 + 1.0 == pytest.approx(cmh, rel=1e-8)
    assert t.p_value == pytest.approx(_exact_by_convolution(s, a == 1, b == 1), rel=1e-9)


def _steep(seed, n=1500):
    """Four groups whose shares follow Z so steeply that the fitted shares leave [0, 1]."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    codes = _draw(np.log([0.4, 0.3, 0.2, 0.1]) + np.outer(z, [0.0, 1.5, -1.8, 2.2]), rng)
    b = 0.5 * z + np.exp(0.4 * z) * rng.normal(size=n) + 0.15 * (codes == 2)
    return z, codes, b


def _reference_score(x, x_groups, y, y_groups, terms):
    """The group score from its formulas, to check the library against: einsum over all rows at once.

    ``x`` and ``y`` are group codes with ``*_groups`` groups, or the values of
    a number when that count is 0; ``terms`` are the adjustment terms. Each
    row's term of the variance is divided by one minus its leverage.
    """
    n = len(x)
    X = np.column_stack([np.ones(n), terms])
    u, sv, _ = np.linalg.svd(X, full_matrices=False)
    Q = u[:, sv > sv[0] * max(X.shape) * np.finfo(float).eps]
    room = 1.0 - np.sum(Q * Q, axis=1)
    lever = np.where(room > 1e-12, 1.0 / np.where(room > 1e-12, room, 1.0), 0.0)
    clipped = []

    def side(values, groups):
        if groups == 0:
            v = np.asarray(values, dtype=float)[:, None]
            return v - Q @ (Q.T @ v), None, v - v.mean()
        ind = (np.asarray(values)[:, None] == np.arange(groups)[None, :]).astype(float)
        fit = Q @ (Q.T @ ind)
        clipped.append(bool((fit < 0).any() or (fit > 1).any()))
        P = np.clip(fit, 0.0, 1.0)
        P = (P / P.sum(axis=1, keepdims=True))[:, 1:]
        V = np.einsum("ia,ab->iab", P, np.eye(groups - 1)) - np.einsum("ia,ib->iab", P, P)
        return (ind - fit)[:, 1:], V, ind[:, 1:] - ind[:, 1:].mean(axis=0)

    EX, VX, CX = side(x, x_groups)
    EY, VY, CY = side(y, y_groups)
    p, q = EX.shape[1], EY.shape[1]
    s = np.einsum("ia,ib->ab", EX, EY).reshape(p * q)
    parts = []
    if VX is not None:
        parts.append(np.einsum("iac,ib,id,i->abcd", VX, EY, EY, lever).reshape(p * q, p * q))
    if VY is not None:
        parts.append(np.einsum("ia,ic,ibd,i->abcd", EX, EX, VY, lever).reshape(p * q, p * q))
    S = sum(parts) / len(parts)
    w, U = np.linalg.eigh((S + S.T) / 2)
    good = w > 1e-10 * max(w.max(), 0.0)
    T = float(np.sum((U[:, good].T @ s) ** 2 / w[good]))
    df = int(good.sum())

    def rank(E, centred):
        e = np.linalg.svd(E, compute_uv=False)
        keep = (e > e[0] * max(E.shape) * np.finfo(float).eps) & (
            e > 1e-10 * np.linalg.norm(centred)
        )
        return int(keep.sum())

    qx, qy = rank(EX, CX), rank(EY, CY)
    strength = math.sqrt(min(1.0, max(0.0, (T - df) / (n * min(qx, qy)))))
    return {
        "T": T,
        "df": df,
        "p": float(stats.chi2.sf(T, df)),
        "strength": strength,
        "clipped": any(clipped),
        "qx": qx,
        "qy": qy,
    }


def test_the_group_score_does_not_depend_on_the_reference_group_or_the_order_of_two_text_columns():
    """T4. Relabelled groups (another reference), and two text columns swapped, with Z held equal.

    The fixture is one where clipping the fitted shares binds, so a share
    clipped column by column, rather than as one vector per row, would show.
    """
    z, codes, b = _steep(61)
    terms, _ = _gt._adjustment(z[:, None])
    Q = _gt._basis(np.column_stack([np.ones(len(z)), terms]))
    fitted = Q @ (Q.T @ (codes[:, None] == np.arange(4)[None, :]).astype(float))
    assert (fitted < 0).any() and (fitted > 1).any(), "the clipping must bind on this fixture"
    graph = _graph([("Z", "A"), ("Z", "B")])
    one = pd.DataFrame({"Z": z, "A": _text("g", codes), "B": b})
    other = one.assign(A=_text("g", np.array([3, 0, 2, 1])[codes]))
    (t1,) = check_graph_against_data(graph, one).tests
    (t2,) = check_graph_against_data(graph, other).tests
    assert t1.p_value == pytest.approx(t2.p_value, rel=1e-10)
    assert t1.strength == pytest.approx(t2.strength, rel=1e-10)
    assert t1.groups == {"A": ["ga", "gb", "gc", "gd"]}, "every group keeps 30 rows here"
    rng = np.random.default_rng(62)
    second = _draw(
        np.log([0.5, 0.3, 0.2]) + np.outer(z, [0, 1.0, -1.2]) + np.outer(codes == 1, [0, 0.4, 0]),
        rng,
    )
    pair = pd.DataFrame({"Z": z, "A": _text("g", codes), "B": _text("h", second)})
    swapped = pair.assign(A=pair["B"], B=pair["A"])
    (t1,) = check_graph_against_data(graph, pair).tests
    (t2,) = check_graph_against_data(graph, swapped).tests
    assert t1.p_value == pytest.approx(t2.p_value, rel=1e-10)
    assert t1.strength == pytest.approx(t2.strength, rel=1e-10)


def test_the_fitted_shares_are_clipped_and_the_strength_is_corrected_for_chance():
    """T4. Where clipping binds, p and the strength equal the group score computed from its formulas.

    The reference below fits the shares, clips them to [0, 1] and divides each
    row by its sum, and takes the strength as sqrt((T - df) / (n min(qx, qy))).
    Unclipped shares moved p from 0.019 to 0.014 on the first fixture.
    """
    graph = _graph([("Z", "A"), ("Z", "B")])
    for seed in (61, 63):
        z, codes, b = _steep(seed)
        (t,) = check_graph_against_data(
            graph, pd.DataFrame({"Z": z, "A": _text("g", codes), "B": b})
        ).tests
        terms = _gt._adjustment(z[:, None])[0]
        terms = np.column_stack([terms, _reference_steps([z], [(codes, 4), (b, 0)], terms)])
        ref = _reference_score(codes, 4, b, 0, terms)
        assert ref["clipped"], "the clipping must bind on this fixture"
        assert t.p_value == pytest.approx(ref["p"], rel=1e-10)
        assert t.strength == pytest.approx(ref["strength"], rel=1e-10)
        assert 0.0 < t.strength < math.sqrt(ref["T"] / len(z))
        assert t.partial_correlation is None


def test_the_adjustment_basis_keeps_only_the_directions_its_terms_carry():
    """A three-valued number held equal enters with its square and its cube, which repeat it.

    [1, Z, Z^2, Z^3] has rank 3, so the basis keeps three directions (the
    rank rule of numpy's lstsq) and k is 2. p equals the reference's.
    """
    graph = _graph([("Z", "A"), ("Z", "B")])
    for seed in range(3):
        rng = np.random.default_rng([65, seed])
        n = 1200
        z = rng.integers(0, 3, n).astype(float)
        codes = _draw(np.log([0.5, 0.3, 0.2]) + np.outer(z, [0.0, 0.5, -0.4]), rng)
        b = 0.6 * z + np.exp(0.3 * z) * rng.normal(size=n) + 0.1 * (codes == 1)
        terms, level = _gt._adjustment(z[:, None])
        assert (level, terms.shape[1]) == ("flexible", 3)
        assert np.linalg.matrix_rank(np.column_stack([np.ones(n), terms])) == 3
        (t,) = check_graph_against_data(
            graph, pd.DataFrame({"Z": z, "A": _text("g", codes), "B": b})
        ).tests
        ref = _reference_score(codes, 3, b, 0, terms)
        assert t.p_value == pytest.approx(ref["p"], rel=1e-10)
        assert t.strength == pytest.approx(ref["strength"], rel=1e-10, abs=1e-12)


def test_the_degrees_of_freedom_are_the_directions_the_variance_carries():
    """A group of the tested column that a column held equal determines adds no direction: df is 1, not 2.

    A is "gc" exactly where W is its third group, so given W the share of "gc"
    is 0 or 1 in every row and its variance is 0.
    """
    rng = np.random.default_rng(67)
    n = 1500
    w = rng.choice(3, size=n, p=[0.4, 0.35, 0.25])
    a = np.where(w == 2, 2, (rng.random(n) < 0.4 + 0.2 * (w == 1)).astype(int))
    b = 0.5 * w + rng.normal(size=n) + 0.15 * (a == 1)
    frame = pd.DataFrame({"W": _text("w", w), "A": _text("g", a), "B": b})
    t = _pair(check_graph_against_data(_graph([("W", "A"), ("W", "B")]), frame), "A", "B")
    ref = _reference_score(a, 3, b, 0, _gt._indicators(w, 3))
    assert (ref["df"], ref["qx"]) == (1, 1)
    assert t.test == "group_score" and t.groups == {"A": ["ga", "gb", "gc"]}
    assert t.p_value == pytest.approx(ref["p"], rel=1e-10)
    assert t.strength == pytest.approx(ref["strength"], rel=1e-10, abs=1e-12)


def test_the_group_score_is_the_same_in_chunks_of_rows(monkeypatch):
    """25000 rows, three chunks of at most 10000: every result equals the one computed in a single chunk."""
    rng = np.random.default_rng(69)
    n = 25000
    z = rng.normal(size=n)
    a = _draw(np.log([0.5, 0.3, 0.2]) + np.outer(z, [0.0, 0.6, -0.5]), rng)
    c = _draw(np.log([0.6, 0.4]) + np.outer(z, [0.0, 0.5]) + np.outer(a == 2, [0.0, 0.06]), rng)
    b = 0.5 * z + np.exp(0.4 * z) * rng.normal(size=n) + 0.02 * (a == 1)
    frame = pd.DataFrame({"Z": z, "A": _text("g", a), "B": b, "C": _text("h", c)})
    graph = _graph([("Z", "A"), ("Z", "B"), ("Z", "C")])
    chunked = check_graph_against_data(graph, frame).tests
    monkeypatch.setattr(_gt, "_CHUNK_ROWS", 10**9)
    whole = check_graph_against_data(graph, frame).tests
    assert [t.test for t in chunked] == ["group_score"] * 3
    for t, u in zip(chunked, whole):
        assert (t.x, t.y, t.state, t.reason) == (u.x, u.y, u.state, u.reason)
        assert 1e-8 < u.p_value < 0.9, "p must lie where a relative tolerance means something"
        assert t.p_value == pytest.approx(u.p_value, rel=1e-10, abs=0.0)
        assert t.strength == pytest.approx(u.strength, rel=1e-10, abs=1e-12)
    # One extreme value in the third chunk, in a 60-row group whose other rows show no link
    # (0.81 without it). At 16 noise SDs the score's kurtosis is 0.12, below 1/5, but the value
    # lies beyond the outlier bound (4.75 robust SDs at 25000 rows), so the groups are drawn, the
    # number entering by its ranks without that row.
    monkeypatch.undo()
    extreme = 0.5 * z + rng.normal(size=n)
    extreme[24000] += 16.0
    rare = np.zeros(n, dtype=bool)
    rare[np.random.default_rng([69, 5]).choice(n, size=60, replace=False)] = True
    rare[24000] = True
    late = pd.DataFrame({"Z": z, "E": np.where(rare, "rare", "usual"), "F": extreme})
    (t,) = check_graph_against_data(_graph([("Z", "E"), ("Z", "F")]), late).tests
    assert (t.test, t.state, t.reason) == ("randomization", "consistent", "")
    assert abs(t.p_value - 0.81) < 0.1, t.p_value


def test_a_tested_variable_that_the_variables_held_equal_determine_is_said_not_tested():
    """Region follows city exactly; with city held equal nothing of region, or of a number made from city, is left.

    Its residuals are rounding noise, far below the variable's own spread, and
    the noise must not be compared.
    """
    rng = np.random.default_rng(79)
    n = 1200
    city = rng.choice(6, size=n)
    frame = pd.DataFrame(
        {
            "city": _text("c", city),
            "region": _text("r", np.array([0, 0, 1, 1, 2, 2])[city]),
            "B": 0.4 * city + rng.normal(size=n),
            "D": np.array([1.5, -0.3, 2.2, 0.7, 4.1, -1.9])[city],
        }
    )
    graph = _graph([("city", "region"), ("city", "B"), ("city", "D")])
    r = check_graph_against_data(graph, frame)
    for pair in (("region", "B"), ("region", "D"), ("B", "D")):
        t = _pair(r, *pair)
        assert t.given == ["city"], pair
        assert (
            t.reason
            == "The residuals do not vary once the conditioning variables are accounted for."
        )
        assert (t.state, t.p_value, t.test, t.strength) == ("not_tested", None, "", None), pair


def test_a_weak_link_between_many_groups_says_that_it_is_weak():
    """Eight groups, 5000 rows, one group 0.08 higher: contradicted, and weak once chance is taken out.

    Uncorrected, the strength sqrt(T / n) would read 0.058 and hide the weak
    link; chance alone adds about df / n = 0.0014 to T / n here.
    """
    graph = _graph([], nodes=["A", "B"])
    for seed, weak in ((22, True), (25, False)):
        rng = np.random.default_rng([71, seed])
        n = 5000
        codes = rng.integers(0, 8, n)
        frame = pd.DataFrame(
            {"A": _text("g", codes), "B": 0.08 * (codes == 7) + rng.normal(size=n)}
        )
        (t,) = check_graph_against_data(graph, frame).tests
        T = stats.chi2.isf(t.p_value, 7)
        assert t.state == "contradicted" and t.test == "group_score"
        assert t.strength == pytest.approx(math.sqrt((T - 7) / n), rel=1e-8)
        if weak:
            assert t.strength < 0.05 < math.sqrt(T / n)
            assert "weak link" in t.reason
        else:
            # CONTROL: a stronger difference carries no remark.
            assert t.strength > 0.05 and t.reason == ""


@pytest.mark.parametrize("held, test", [("number", "randomization"), ("text", "permutation")])
def test_one_extreme_value_in_a_small_group_neither_makes_nor_hides_a_contradiction(held, test):
    """One value 60 SDs high in a 40-row group, or outside it, a number or a four-group text column held equal.

    With the number held equal the group score's chi-square gives 1.9e-5
    with the value in the group: that row alone makes the contradiction.
    Few rows carry the score, so the number enters by its ranks and its most
    extreme row is left out, and the groups are drawn (a number held) or the
    rows rearranged (text held): the statement is tested on the other rows,
    wherever the value lies, within 0.15 of the p-value without it, which
    is the chi-square's on the numbers, another statistic (0.988 against
    0.881 with the number held). CONTROL: without the extreme value the
    chi-square is read.
    """
    rng = np.random.default_rng(73)
    n = 1000
    z = rng.normal(size=n)
    minority = np.zeros(n, dtype=bool)
    minority[rng.choice(n, size=40, replace=False)] = True
    b = 0.5 * z + rng.normal(size=n)
    frame = pd.DataFrame({"A": np.where(minority, "minority", "majority")})
    if held == "number":
        frame = frame.assign(Z=z)
    else:
        g = rng.choice(4, size=n)
        b = np.array([0.0, 0.5, -0.5, 1.0])[g] + rng.normal(size=n)
        frame = frame.assign(Z=_text("h", g))
    graph = _graph([("Z", "A"), ("Z", "B")])
    (t,) = check_graph_against_data(graph, frame.assign(B=b)).tests
    assert t.test == "group_score" and t.p_value > 0.05, (t.test, t.p_value)
    plain = t.p_value
    terms = _gt._adjustment(z[:, None])[0]
    for row, chi_square in (
        (np.flatnonzero(minority)[0], 1e-5),
        (np.flatnonzero(~minority)[0], 1.0),
    ):
        extreme = b.copy()
        extreme[row] += 60.0
        r = check_graph_against_data(graph, frame.assign(B=extreme))
        (t,) = r.tests
        if held == "number":
            assert (
                _reference_score(minority.astype(int), 2, extreme, 0, terms)["p"] < 10 * chi_square
            )
        assert (t.test, t.state) == (test, "consistent"), t.reason
        assert abs(t.p_value - plain) < 0.15, (t.p_value, plain)
        assert _LIMIT_ASSUMPTION in r.assumptions


def test_drawn_groups_vary_as_the_score_variance_says():
    """A 30-row group of 150 against a number, w and 20 groups held equal (mean leverage 0.14), 20 seeds.

    Each row's group is drawn from its fitted shares, and the number's scores
    are divided by sqrt(1 - h_ii), so that the draws vary as S, with its HC2
    term, says. Where the scores are close to normal, the p-value of the
    draws is then the chi-square's of the same statistic, computed here from
    its formulas without the most extreme row: on average 0.003 below it.
    Draws without the leverage term vary less, and their p-values fall short.
    """
    gaps = []
    for seed in range(20):
        rng = np.random.default_rng([139, seed])
        n = 150
        held = np.concatenate([np.arange(20), rng.integers(0, 20, n - 20)])
        w = rng.standard_normal(n)
        codes = np.zeros(n, dtype=int)
        codes[rng.choice(n, 30, replace=False)] = 1
        y = (
            rng.standard_normal(n)
            + 0.3 * np.random.default_rng([139, seed, 1]).standard_normal(20)[held]
        )
        Z, _ = _gt._adjustment(w[:, None], [_gt._indicators(held, 20)])
        Q = _gt._basis(np.column_stack([np.ones(n), Z]))
        EX, PX, _, shares = _gt._tested_side(codes, 2, Q)
        e = _gt._robust_residual(y, Q)
        lever = _gt._inverse_room(Q)
        p = _gt._randomized(shares, EX, cast(np.ndarray, PX), y, Q, lever, 0.05).p
        psi = stats.norm.ppf((stats.rankdata(e) - 0.5) / n)
        psi = psi - Q @ (Q.T @ psi)
        kept = np.arange(n) != np.argmax(np.abs(e - np.median(e)))
        S = np.sum(PX[kept, 0] * (1 - PX[kept, 0]) * psi[kept] ** 2 * lever[kept])
        gaps.append(p - stats.chi2.sf((EX[kept, 0] @ psi[kept]) ** 2 / S, 1))
    assert np.mean(np.abs(gaps)) < 0.015, gaps
    assert np.mean(gaps) > -0.012, np.mean(gaps)


def _one_wrong_value(kind, seed):
    """A correct graph with one data-entry error: one value 100 SDs off, on the rare side.

    "number": a two-group text column (a 60-row group of 1000) against a
    number that follows w, w held equal, the error in a row of the small
    group. "yes_no": a 5% 0/1 column against a number that follows w, w and a
    three-group text column held equal, the error in a row where the 0/1 is 1.
    "text": as "number" with a four-group text column held equal instead.
    "yes_no_text": as "yes_no" with only the text column held equal.
    """
    rng = np.random.default_rng([137, seed])
    n = 1000
    w = rng.standard_normal(n)
    if kind == "yes_no":
        y = (rng.random(n) < 0.05).astype(float)
        x = 0.5 * w + rng.standard_normal(n)
        x[rng.choice(np.flatnonzero(y == 1))] += 100.0
        frame = pd.DataFrame({"x": x, "y": y, "w": w, "g": rng.choice(["a", "b", "c"], size=n)})
        return frame, [("w", "x"), ("w", "y"), ("g", "x"), ("g", "y")]
    if kind == "yes_no_text":
        y = (rng.random(n) < 0.05).astype(float)
        g = rng.choice(3, size=n)
        x = np.array([0.0, 0.5, -0.5])[g] + rng.standard_normal(n)
        x[rng.choice(np.flatnonzero(y == 1))] += 100.0
        frame = pd.DataFrame({"x": x, "y": y, "g": _text("g", g)})
        return frame, [("g", "x"), ("g", "y")]
    codes = np.zeros(n, dtype=int)
    codes[rng.choice(n, size=60, replace=False)] = 1
    held = rng.choice(4, size=n)
    y = (
        0.5 * w if kind == "number" else np.array([0.0, 0.5, -0.5, 1.0])[held]
    ) + rng.standard_normal(n)
    y[rng.choice(np.flatnonzero(codes == 1))] += 100.0
    frame = pd.DataFrame({"x": np.where(codes == 1, "g1", "g0"), "y": y})
    if kind == "number":
        return frame.assign(w=w), [("w", "x"), ("w", "y")]
    return frame.assign(h=_text("h", held)), [("h", "x"), ("h", "y")]


@pytest.mark.parametrize(
    "kind, test",
    [
        ("number", "randomization"),
        ("yes_no", "randomization"),
        ("text", "permutation"),
        ("yes_no_text", "permutation"),
    ],
)
def test_one_wrong_value_on_the_rare_side_does_not_make_a_contradiction(kind, test):
    """One value 100 SDs off, always on the rare side, 100 seeds: contradicted about as often as the level says.

    The independent check's setting. Keeping the p-value at a tenth of the
    other rows' at least contradicted 542 of 1174 such draws of its 60-row
    group setting (20000 seeds), and 447 of 954 of its 5% 0/1 setting;
    rearranging the rows with the number as it is, 937 of 1199 with a text
    column held equal. Here the number enters by its ranks and its most
    extreme row is left out: 0, 2, 1 and 4 of these 100 draws are
    contradicted ("number", "yes_no", "text", "yes_no_text").
    """
    contradicted = 0
    for seed in range(100):
        frame, edges = _one_wrong_value(kind, seed)
        t = _pair(check_graph_against_data(_graph(edges), frame), "x", "y")
        assert t.test == test and t.p_value is not None, (t.test, t.reason)
        contradicted += t.state == "contradicted"
    assert contradicted <= 12, contradicted


def test_a_heavy_tail_against_a_small_group_does_not_read_as_contradicted():
    """Pareto(1.5) noise against a group of about 33 rows, Z held equal, 200 seeds at 1000 rows.

    Without a check on single rows, the chi-square gave 3 of these correct
    graphs p < 0.001 and 5 p < 0.05 (of 126 tested). Few rows carry the
    score, so the groups are drawn, the number entering by its ranks: all
    126 are tested, 5 below 0.05 and none below 0.001. The other 74 draws
    have fewer than 30 rows in the group.
    """
    graph = _graph([("Z", "A"), ("Z", "B")])
    small_p = []
    for seed in range(200):
        rng = np.random.default_rng([31, 2, 3, 33, 1000, seed, 1])
        z = rng.standard_normal(1000)
        codes = _draw(np.log(np.tile([1 - 0.033, 0.033], (1000, 1))), rng)
        b = 0.5 * z + rng.pareto(1.5, 1000)
        frame = pd.DataFrame({"Z": z, "A": _text("g", codes), "B": b})
        t = _pair(check_graph_against_data(graph, frame), "A", "B")
        if t.state == "not_tested":
            assert t.reason.startswith("Fewer than two groups with at least 30 rows"), t.reason
        else:
            assert t.test == "randomization", t.reason
            small_p.append(t.p_value)
    assert len(small_p) >= 100, len(small_p)
    assert sum(p < 0.001 for p in small_p) == 0
    assert sum(p < 0.05 for p in small_p) <= 0.08 * len(small_p)


def test_two_numbers_with_text_held_equal_hold_their_size_when_their_spread_differs_by_group():
    """Both numbers 2.5 times as spread in one of four groups held equal, 300 seeds at 1000 rows.

    Fisher's z, which assumes one spread, rejected 0.150 of these correct
    graphs at 0.05; the generalised covariance measure 0.037.
    """
    graph = _graph([("W", "X"), ("W", "Y")])
    spread = np.array([1.0, 1.0, 2.5, 1.0])
    ps = []
    for seed in range(300):
        rng = np.random.default_rng([84, seed])
        w = rng.choice(4, size=1000, p=[0.4, 0.3, 0.2, 0.1])
        x = np.array([0.0, 1.0, -0.5, 2.0])[w] + spread[w] * rng.normal(size=1000)
        y = np.array([0.0, -0.8, 1.2, 1.5])[w] + spread[w] * rng.normal(size=1000)
        t = _pair(
            check_graph_against_data(graph, pd.DataFrame({"W": _text("w", w), "X": x, "Y": y})),
            "X",
            "Y",
        )
        assert t.test in ("gcm", "permutation") and t.n == 1000
        ps.append(t.p_value)
    assert np.mean(np.array(ps) < 0.05) < 0.08


def test_the_assumptions_say_how_each_kind_of_statement_was_compared(chain_data):
    """Each sentence appears once, in this order, and only where a statement of its kind was tested."""
    # G is M's upper or lower part, with noise: a split exactly at M > 0.5 is a function of M, which
    # the data-chosen step finds, and G given M is then said to be determined.
    noise = np.random.default_rng(19).normal(0.0, 0.5, len(chain_data))
    data = chain_data.assign(G=np.where(chain_data["M"] + noise > 0.5, "upper", "lower"))
    plain = check_graph_against_data(_graph([("X", "M"), ("M", "Y")]), chain_data).assumptions
    # Numbers only: the covariance measure, and no partial correlation any more.
    assert plain[0] == _FIRST_ASSUMPTION and _MAIN_FIRST_ASSUMPTION not in plain
    assert plain[4:] == [_NUMBERS_ASSUMPTION, _LIMIT_ASSUMPTION]
    # G held equal between two numbers; G tested against Y given M.
    both = check_graph_against_data(_graph([("X", "G"), ("G", "M"), ("M", "Y")]), data)
    tests = {(t.x, t.y): t for t in both.tests}
    assert {t.test for t in tests.values()} == {"gcm", "group_score"}, tests
    assert both.assumptions == [*plain[:4]] + [
        _TEXT_ASSUMPTION,
        _NUMBERS_ASSUMPTION,
        _LIMIT_ASSUMPTION,
        _STRENGTH_ASSUMPTION,
    ]
    tested = check_graph_against_data(_graph([("G", "M"), ("M", "Y")]), data)
    assert tested.assumptions == [*plain[:4]] + [
        _TEXT_ASSUMPTION,
        _LIMIT_ASSUMPTION,
        _STRENGTH_ASSUMPTION,
    ]


def test_an_assumption_describes_only_statements_that_were_tested(monkeypatch):
    """A held-equal identifier of 600 groups is refused, and a statement cut by the cap was never compared.

    Neither adds the sentences the statement would have needed; the sentence
    on text columns says how they are read.
    """
    rng = np.random.default_rng(5)
    n = 600
    ids = pd.DataFrame(
        {
            "ID": np.array([f"id{i:03d}" for i in range(n)], dtype=object),
            "X": rng.standard_normal(n),
            "Y": rng.standard_normal(n),
        }
    )
    r = check_graph_against_data(_graph([("ID", "X"), ("ID", "Y")]), ids)
    (t,) = r.tests
    assert t.reason == "More than 20 groups, so this test does not apply: ID."
    assert r.assumptions[0] == _FIRST_ASSUMPTION and r.assumptions[4:] == [_TEXT_ASSUMPTION]
    # Q1 and Q2 come first and fill a cap of one; W held equal between X and Y comes after.
    frame = pd.DataFrame(
        {
            "Q1": rng.standard_normal(n),
            "Q2": rng.standard_normal(n),
            "W": rng.choice(np.array(["a", "b", "c"]), size=n),
            "X": rng.standard_normal(n),
            "Y": rng.standard_normal(n),
        }
    )
    graph = _graph([("W", "X"), ("W", "Y")], nodes=["Q1", "Q2"])
    full = check_graph_against_data(graph, frame)
    assert _pair(full, "X", "Y").test == "gcm" and _pair(full, "Q1", "W").test == "group_score"
    assert full.assumptions[0] == _FIRST_ASSUMPTION and full.assumptions[4:] == [
        _TEXT_ASSUMPTION,
        _NUMBERS_ASSUMPTION,
        _LIMIT_ASSUMPTION,
        _STRENGTH_ASSUMPTION,
    ]
    monkeypatch.setattr(_gt, "MAX_TESTS", 1)
    capped = check_graph_against_data(graph, frame)
    assert [(t.x, t.y) for t in capped.tests if t.p_value is not None] == [("Q1", "Q2")]
    # Only Q1 and Q2, two numbers, were compared within the cap.
    assert capped.assumptions[0] == _FIRST_ASSUMPTION and capped.assumptions[4:] == [
        _TEXT_ASSUMPTION,
        _NUMBERS_ASSUMPTION,
        _LIMIT_ASSUMPTION,
    ]


def test_a_weak_link_between_groups_says_that_it_is_weak():
    """T11. Five groups, 200000 rows, one group 0.04 higher: contradicted, with the weak-link remark."""
    rng = np.random.default_rng(71)
    n = 200000
    codes = rng.choice(5, size=n)
    m = 0.5 * codes + rng.normal(size=n)
    graph = _graph([("G", "M"), ("M", "Y")])
    for shift, weak in ((0.04, True), (0.8, False)):
        y = m + shift * (codes == 1) + rng.normal(size=n)
        frame = pd.DataFrame({"G": _text("g", codes), "M": m, "Y": y})
        (t,) = check_graph_against_data(graph, frame).tests
        assert t.state == "contradicted" and t.test == "group_score"
        assert t.partial_correlation is None
        if weak:
            assert t.strength < 0.05 and "weak link" in t.reason
        else:
            # CONTROL: a strong one carries no such remark.
            assert t.strength > 0.2 and t.reason == ""


def test_the_new_fields_serialise_survive_replace_and_are_cleared_by_the_cap():
    """T12. Twelve unrelated variables, two stored as text: 66 statements, the last six over the cap."""
    rng = np.random.default_rng(9)
    cols = [f"V{i:02d}" for i in range(12)]
    df = pd.DataFrame({c: rng.normal(size=200) for c in cols})
    for c in ("V10", "V11"):
        df[c] = np.where(rng.random(200) < 0.5, "p", "q")
    r = check_graph_against_data(_graph([], nodes=cols), df)
    capped = [t for t in r.tests if t.state == "not_tested"]
    assert len(capped) == 6 and sum({t.x, t.y} & {"V10", "V11"} != set() for t in capped) == 5
    for t in capped:
        assert t.reason == "Only the first 60 statements are tested in one run."
        assert (t.p_value, t.partial_correlation, t.test, t.strength, t.groups) == (
            None,
            None,
            "",
            None,
            {},
        )
    tested = [t for t in r.tests if t.state != "not_tested"]
    assert {t.test for t in tested} == {"gcm", "group_score"}
    d = json.loads(json.dumps(r.to_dict()))
    grouped = [t for t in d["tests"] if t["test"] == "group_score"]
    assert grouped and all(t["groups"] and 0.0 <= t["strength"] <= 1.0 for t in grouped)
    # Appended with defaults: positional construction and dataclasses.replace still work.
    t0 = IndependenceTest("A", "B", [], "not_tested", 0, None, None, None, "", "linear")
    assert (t0.adjustment, t0.test, t0.strength, t0.groups) == ("linear", "", None, {})
    one = next(t for t in tested if t.test == "group_score")
    copy = dataclasses.replace(one, state="consistent")
    assert (copy.test, copy.strength, copy.groups) == (one.test, one.strength, one.groups)


def test_the_handler_tests_race_and_gender_read_from_a_csv():
    """T13. An inline CSV with race and gender as text: every statement tested, the text ones by group."""
    rng = np.random.default_rng(13)
    n = 1500
    race = rng.choice(["Asian", "Black", "Hispanic", "White"], size=n, p=[0.1, 0.15, 0.2, 0.55])
    gender = rng.choice(["Female", "Male"], size=n)
    income = 40 + 5 * (gender == "Male") - 4 * (race == "Black") + rng.normal(0, 8, n)
    approved = (rng.random(n) < _logistic((income - 40) / 8)).astype(int)
    frame = pd.DataFrame({"race": race, "gender": gender, "income": income, "approved": approved})
    nodes = ["race", "gender", "income", "approved"]
    edges = [("race", "income"), ("gender", "income"), ("income", "approved")]
    payload = {
        "serialized": {"gml": _gml(nodes, edges), "observed": nodes},
        "dataset_ref": {"inline_csv": frame.to_csv(index=False)},
    }
    out = handle_test_graph(payload)
    assert out["success"] is True, out
    tests = {frozenset((t["x"], t["y"])): t for t in out["data"]["tests"]}
    assert set(tests) == {
        frozenset(("gender", "race")),
        frozenset(("approved", "race")),
        frozenset(("approved", "gender")),
    }
    assert all(t["state"] in ("consistent", "contradicted") for t in tests.values())
    assert all(t["test"] == "group_score" for t in tests.values())
    assert tests[frozenset(("approved", "race"))]["groups"] == {
        "race": ["Asian", "Black", "Hispanic", "White"]
    }
    assert tests[frozenset(("gender", "race"))]["given"] == []
    json.dumps(out)


# ---------------------------------------------------------------- few rows, one row, few rows per group
#
# Where few rows carry a statement the chi-square is not trusted: with only text
# held equal the p-value comes from rearranging rows within its groups, with a
# number held equal two-valued variables are not tested. A contradiction that
# one row makes is not one. Many groups held equal on few rows are corrected for.


def _exact_rule(probabilities, own):
    """The exact count's p: Fisher's, the totals' probabilities that are no larger than ``own``."""
    return min(1.0, sum(p for p in probabilities if p <= own * (1 + 1e-7)))


def _exact_by_enumeration(strata, xr, yr):
    """The stratified exact count's p from every combination of the strata's counts, to check the library against."""
    import itertools

    supports, observed = [], 0
    for k in np.unique(strata):
        m = strata == k
        nk, mk, rk = int(m.sum()), int(xr[m].sum()), int(yr[m].sum())
        observed += int((xr[m] & yr[m]).sum())
        a = np.arange(max(0, mk + rk - nk), min(mk, rk) + 1)
        supports.append((a, stats.hypergeom.pmf(a, nk, mk, rk)))
    totals: dict = {}
    for combo in itertools.product(*[range(len(a)) for a, _ in supports]):
        total = sum(int(supports[j][0][i]) for j, i in enumerate(combo))
        prob = math.prod(float(supports[j][1][i]) for j, i in enumerate(combo))
        totals[total] = totals.get(total, 0.0) + prob
    return _exact_rule(list(totals.values()), totals[observed])


def _exact_by_convolution(strata, xr, yr):
    """The same p from the convolution of every stratum's whole hypergeometric support, for strata too large to enumerate."""
    dist, low, observed = np.ones(1), 0, 0
    for k in np.unique(strata):
        m = strata == k
        nk, mk, rk = int(m.sum()), int(xr[m].sum()), int(yr[m].sum())
        observed += int((xr[m] & yr[m]).sum())
        a = np.arange(max(0, mk + rk - nk), min(mk, rk) + 1)
        low += int(a[0])
        dist = np.convolve(dist, stats.hypergeom.pmf(a, nk, mk, rk))
    dist = dist / dist.sum()
    return _exact_rule(dist.tolist(), float(dist[observed - low]))


def _rare_in_small_group(n, minority, events_inside, events_outside, seed):
    """A two-group text column with ``minority`` rows in group "g1" and a 0/1 outcome with the given events."""
    rng = np.random.default_rng(seed)
    codes = np.zeros(n, dtype=int)
    codes[rng.choice(n, size=minority, replace=False)] = 1
    y = np.zeros(n)
    y[rng.choice(np.flatnonzero(codes == 1), size=events_inside, replace=False)] = 1.0
    y[rng.choice(np.flatnonzero(codes == 0), size=events_outside, replace=False)] = 1.0
    return rng, codes, y


def test_a_rare_outcome_against_a_small_group_is_tested_by_the_exact_count(monkeypatch):
    """A 40-row group against a 3% outcome: 1.2 rows expected where both meet, 4 observed.

    The chi-square's tail is too thin there (0.0070 of correct graphs below
    0.001 in the re-examination). Nothing held equal, the p-value is the exact
    count's, Fisher's exact p (0.0283; the mid-p before it was 0.0229). One of
    the 4 rows where both meet carries 0.54 of the count's statistic, under
    three quarters (half of its score): four rows carry the contradiction,
    and the p-value stays Fisher's. With the bound at half of the statistic,
    as before the seventh check, it became that of the other rows' count, 3
    of 29 events in 39 rows of 999 (0.0997), consistent. With a two-group
    text column held equal it is the stratified count's, the one the
    enumeration gives; with a number held equal the statement is not tested.
    """
    rng, codes, y = _rare_in_small_group(1000, 40, 4, 26, 91)
    frame = pd.DataFrame({"x": np.where(codes == 1, "g1", "g0"), "y": y})
    (t,) = check_graph_against_data(_graph([], nodes=["x", "y"]), frame).tests
    assert (t.test, t.n, t.groups) == ("permutation", 1000, {"x": ["g0", "g1"]})
    table = [[4, 36], [26, 934]]
    fisher = stats.fisher_exact(table).pvalue
    own = stats.hypergeom.pmf(4, 1000, 40, 30)
    assert fisher - 0.5 * own < own < fisher < 0.05, (fisher, own)
    assert fisher == pytest.approx(
        _exact_by_enumeration(np.zeros(1000, int), codes == 1, y == 1), rel=1e-9
    )
    assert t.p_value == pytest.approx(fisher, rel=1e-9) and t.state == "contradicted"
    assert 0.0 < t.strength < 1.0 and t.partial_correlation is not None
    rest = stats.fisher_exact([[3, 36], [26, 934]]).pvalue
    monkeypatch.setattr(_gt, "_ONE_ROW", 0.5)
    (half,) = check_graph_against_data(_graph([], nodes=["x", "y"]), frame).tests
    assert rest > 0.05 and half.p_value == pytest.approx(rest, rel=1e-9)
    assert half.state == "consistent"
    monkeypatch.undo()
    # Held equal: w, two groups with different rates of the outcome.
    w = rng.integers(0, 2, 1000)
    held = frame.assign(w=np.where(w == 1, "w1", "w0"))
    t = _pair(check_graph_against_data(_graph([("w", "x"), ("w", "y")]), held), "x", "y")
    assert t.test == "permutation"
    # The stratified count's p, or where one of the meeting rows carries more than half of
    # it and the count is below the level, the other rows' (larger) one.
    stratified = _exact_by_enumeration(w, codes == 1, y == 1)
    assert stratified < 0.05 and stratified * (1 - 1e-9) <= t.p_value <= 1.0
    # A number held equal: no rearrangement keeps it equal, so the statement is not tested.
    numbered = frame.assign(z=rng.normal(size=1000))
    t = _pair(check_graph_against_data(_graph([("z", "x"), ("z", "y")]), numbered), "x", "y")
    assert (t.state, t.reason) == ("not_tested", _TOO_FEW_MEET.format("x", "y"))
    assert (t.p_value, t.test, t.strength, t.partial_correlation) == (None, "", None, None)


def test_a_raised_rate_in_a_small_group_is_found():
    """30 rows at 20% against 1% elsewhere, nothing held equal, 40 seeds at 1000 rows.

    Computed exactly over both counts, Fisher's exact test finds it in 0.977
    of draws and the exact count 0.980; a check that refused every row of
    large contribution found none. Here 37 of 40.
    """
    found = 0
    for seed in range(40):
        rng = np.random.default_rng([93, seed])
        codes = np.zeros(1000, dtype=int)
        codes[rng.choice(1000, size=30, replace=False)] = 1
        y = (rng.random(1000) < np.where(codes == 1, 0.2, 0.01)).astype(float)
        frame = pd.DataFrame({"x": np.where(codes == 1, "g1", "g0"), "y": y})
        (t,) = check_graph_against_data(_graph([], nodes=["x", "y"]), frame).tests
        assert t.test == "permutation", t.reason
        found += t.state == "contradicted"
    assert found >= 37


def _exact_size(n, m, r):
    """The rate of p < 0.05 given both margins: every count of events in the m-row group, run through the library, weighted by its probability."""
    codes = np.zeros(n, dtype=int)
    codes[:m] = 1
    size = 0.0
    tests = set()
    for k in range(max(0, m + r - n), min(m, r) + 1):
        y = np.zeros(n)
        y[:k] = 1.0
        y[m : m + r - k] = 1.0
        frame = pd.DataFrame({"x": np.where(codes == 1, "g1", "g0"), "y": y})
        (t,) = check_graph_against_data(_graph([], nodes=["x", "y"]), frame).tests
        tests.add(t.test)
        size += stats.hypergeom.pmf(k, n, m, r) * (t.p_value < 0.05)
    assert tests == {"permutation"}, tests
    return size


def test_the_exact_count_of_large_strata_equals_the_whole_convolution():
    """Two text strata of 12000 and 8000 rows, two groups against a 0/1 column.

    Far in its tails a stratum's count has a probability below the smallest
    float; those counts are dropped before the strata are combined, and p
    equals the convolution of every stratum's whole support. So does a count
    far out in a skewed tail that a float still carries.
    """
    rng = np.random.default_rng(119)
    s = np.repeat([0, 1], [12000, 8000])
    a = (rng.random(20000) < np.where(s == 0, 0.4, 0.3)).astype(int)
    b = (rng.random(20000) < np.where(s == 0, 0.3, 0.2) + 0.012 * a).astype(float)
    assert stats.hypergeom.pmf(0, 12000, int(a[s == 0].sum()), int(b[s == 0].sum())) == 0.0
    frame = pd.DataFrame({"S": _text("s", s), "A": np.where(a == 1, "yes", "no"), "B": b})
    t = _pair(check_graph_against_data(_graph([("S", "A"), ("S", "B")]), frame), "A", "B")
    ref = _exact_by_convolution(s, a == 1, b == 1)
    assert t.test == "permutation" and 1e-6 < ref < 0.9, (t.test, ref)
    assert t.p_value == pytest.approx(ref, rel=1e-9)
    # 200 of 1000 events in a 1000-row group of 100000 rows, where 10 are expected: a count whose
    # probability a float still carries, beyond the first window of 40 standard deviations.
    x = np.zeros(100000, dtype=int)
    x[:1000] = 1
    y = np.zeros(100000)
    y[:200] = 1.0
    y[1000:1800] = 1.0
    t = _alone(pd.DataFrame({"x": np.where(x == 1, "g1", "g0"), "y": y}), "permutation")
    ref = _exact_by_convolution(np.zeros(100000, dtype=int), x == 1, y == 1)
    assert 0.0 < ref < 1e-150, ref
    assert t.p_value == pytest.approx(ref, rel=1e-9, abs=0.0)


def test_a_count_that_one_or_two_rows_carry_is_not_a_contradiction():
    """Two variables of two values, nothing held equal: the size given the margins stays at or below the level.

    One event in a 95-row group of 1000 rows has probability 0.095 and a
    mid-p of 0.0475: the mid-p alone rejected 0.095 of correct graphs with
    these margins, and 2 of 2 events in a 95-row group of 300 rows 0.0996.
    Fisher's p is never below the observed count's own probability, so
    neither contradicts; the mid-p kept at that probability at least still
    rejected 0.0744 with 80 and 85 rows of 3000 meeting. Above 5 expected
    rows the count is exact too: the chi-square rejected 0.0861 with 13
    events against a 425-row group of 1000. 2 of 2 and 3 of 3 events in the
    95-row group (probabilities 0.0089 and 0.00083) are a contradiction: each
    meeting row carries half of the statistic or less (0.499, 0.332), so the
    one-row rule does not read them.
    """
    sizes = {
        margins: _exact_size(*margins)
        for margins in (
            (1000, 95, 1),
            (300, 95, 2),
            (300, 149, 13),
            (1000, 425, 13),
            (3000, 1390, 3),
            (3000, 80, 85),
        )
    }
    assert max(sizes.values()) <= 0.05, sizes
    assert sizes[(1000, 95, 1)] == 0.0 and sizes[(300, 95, 2)] == 0.0, sizes
    codes = np.zeros(1000, dtype=int)
    codes[:95] = 1
    for events, state in ((1, "consistent"), (2, "contradicted"), (3, "contradicted")):
        y = np.zeros(1000)
        y[:events] = 1.0
        frame = pd.DataFrame({"x": np.where(codes == 1, "g1", "g0"), "y": y})
        (t,) = check_graph_against_data(_graph([], nodes=["x", "y"]), frame).tests
        own = math.prod((95 - i) / (1000 - i) for i in range(events))
        assert (t.test, t.state) == ("permutation", state)
        # The count's own p: one event is not below the level, and each of 2 or 3 meeting rows
        # carries half of the statistic or less (0.499 and 0.332), so the p-value stays.
        assert t.p_value == pytest.approx(own, rel=1e-9)
    # Two 0/1 numbers given a text column: a single 1 in x, on a row where y is 1.
    rng = np.random.default_rng(115)
    w = rng.integers(0, 2, 10000)
    x = np.zeros(10000)
    y = (rng.random(10000) < 0.09).astype(float)
    x[np.flatnonzero(y == 1)[0]] = 1.0
    frame = pd.DataFrame({"w": _text("w", w), "x": x, "y": y})
    t = _pair(check_graph_against_data(_graph([("w", "x"), ("w", "y")]), frame), "x", "y")
    one = w[x == 1][0]
    assert (t.test, t.state) == ("permutation", "consistent")
    assert t.p_value == pytest.approx(y[w == one].mean(), rel=1e-9)


def test_two_rare_yes_no_columns_given_text_hold_their_size():
    """Two 3% columns, independent given a four-group text column, 200 seeds at 1000 rows.

    About 0.9 rows are expected where both are 1. The covariance measure with
    each row's own products as its variance rejected 0.39 of these correct
    graphs at 0.05 in the re-examination, because its variance collapses when
    no row has both. The exact stratified count rejects 7 of 200 here (0 at
    the one-row bound of half of the statistic, which raised counts that two
    or three rows carry). With a number held equal as well the statement is
    not tested.
    """
    graph = _graph([("w", "x"), ("w", "y")])
    rejected = 0
    for seed in range(200):
        rng = np.random.default_rng([95, seed])
        w = rng.choice(4, size=1000, p=[0.4, 0.3, 0.2, 0.1])
        x = (rng.random(1000) < 0.03).astype(float)
        y = (rng.random(1000) < 0.03).astype(float)
        frame = pd.DataFrame({"w": _text("w", w), "x": x, "y": y})
        t = _pair(check_graph_against_data(graph, frame), "x", "y")
        assert t.test == "permutation" and t.groups == {}
        rejected += t.p_value < 0.05
    assert rejected <= 0.08 * 200
    z = rng.normal(size=1000)
    t = _pair(
        check_graph_against_data(
            _graph([("w", "x"), ("w", "y"), ("z", "x"), ("z", "y")]), frame.assign(z=z)
        ),
        "x",
        "y",
    )
    assert (t.state, t.reason, t.p_value) == ("not_tested", _TOO_FEW_MEET.format("x", "y"), None)


def test_a_yes_no_variable_takes_its_spread_from_its_fitted_rate(monkeypatch):
    """A 0/1 column against a number, and two 0/1 columns, with a text column held equal.

    A yes/no variable's part of the variance is its fitted rate p (1 - p),
    clipped to [0, 1], times the other side's squared residual (both sides
    yes/no: the product of both rates' terms), each row's term divided by one
    minus its leverage: the p-value equals ``_reference_covariance``. Two 0/1
    columns with only text held equal take the exact stratified count; with a
    number held equal as well, the covariance measure.
    """
    # The outlier rule, which clean data cross in some draws at its chance of 1/20, is switched
    # off: this is the chi-square's formula.
    monkeypatch.setattr(_gt, "_outlying", lambda *a, **k: False)
    rng = np.random.default_rng(97)
    n = 1500
    w = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    blocks = (w[:, None] == np.arange(1, 3)[None, :]).astype(float)
    x = (rng.random(n) < np.array([0.2, 0.4, 0.6])[w]).astype(float)
    number = (
        np.array([0.0, 1.0, -1.0])[w] + 0.12 * x + np.array([1.0, 2.0, 0.5])[w] * rng.normal(size=n)
    )
    other = (rng.random(n) < np.array([0.3, 0.5, 0.25])[w] + 0.05 * x).astype(float)
    graph = _graph([("w", "x"), ("w", "y")])
    frame = pd.DataFrame({"w": _text("w", w), "x": x, "y": number})
    t = _pair(check_graph_against_data(graph, frame), "x", "y")
    assert t.test == "gcm", t.reason
    ref = _reference_covariance(x, number, blocks)
    assert 1e-6 < ref < 0.9, ref
    assert t.p_value == pytest.approx(ref, rel=1e-8)
    t = _pair(check_graph_against_data(graph, frame.assign(y=other)), "x", "y")
    assert t.test == "permutation", t.reason
    assert t.p_value == pytest.approx(_exact_by_convolution(w, x == 1, other == 1), rel=1e-9)
    # A number held equal as well, on which x rises so steeply that its fitted rate leaves [0, 1].
    z = rng.normal(size=n)
    steep = (rng.random(n) < _logistic(-1.0 + 3.0 * z + 0.5 * (w == 1))).astype(float)
    wide = 0.5 * z + 0.1 * steep + np.exp(0.3 * z) * rng.normal(size=n)
    edges = [("w", "x"), ("w", "y"), ("z", "x"), ("z", "y")]
    frame = pd.DataFrame({"w": _text("w", w), "x": steep, "y": wide, "z": z})
    terms, _ = _gt._adjustment(z[:, None], [blocks])
    fit = steep - _reference_residual(steep, terms)
    assert (fit < 0).any() and (fit > 1).any(), "the clipping must bind on this fixture"
    flip = (rng.random(n) < _logistic(-0.4 + 0.8 * z + 0.25 * steep)).astype(float)
    for y in (wide, flip):
        t = _pair(check_graph_against_data(_graph(edges), frame.assign(y=y)), "x", "y")
        smooth = np.column_stack(
            [z, ((z - z.mean()) / z.std()) ** 2, ((z - z.mean()) / z.std()) ** 3, blocks]
        )
        stepped = np.column_stack(
            [terms, _reference_steps([z], [(steep, 0), (y, 0)], terms, smooth)]
        )
        ref = _reference_covariance(steep, y, stepped)
        assert t.test == "gcm" and 1e-6 < ref < 0.9, (t.reason, ref)
        assert t.p_value == pytest.approx(ref, rel=1e-8)


def _reference_residual(v, terms):
    """What is left of v on [1, terms], by least squares."""
    X = np.column_stack([np.ones(len(v)), terms])
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    return v - X @ beta


def test_many_groups_held_equal_on_few_rows_hold_their_size():
    """20 groups held equal on 30 rows (one or two rows per group), two normal numbers, 400 seeds.

    Each row's squared residual is shrunk by its leverage; dividing each
    row's term by one minus its leverage (HC2) holds the size. Without it the
    covariance measure rejected 0.116 of these correct graphs at 0.05 in the
    re-examination; here 26 of 400.
    """
    graph = _graph([("w", "x"), ("w", "y")])
    rejected = tested = 0
    for seed in range(400):
        rng = np.random.default_rng([99, seed])
        w = rng.integers(0, 20, 30)
        x = rng.normal(size=20)[w] + rng.normal(size=30)
        y = rng.normal(size=20)[w] + rng.normal(size=30)
        frame = pd.DataFrame({"w": np.char.add("k", w.astype(str)), "x": x, "y": y})
        t = _pair(check_graph_against_data(graph, frame), "x", "y")
        if t.p_value is None:
            continue
        assert t.test in ("gcm", "permutation")
        tested += 1
        rejected += t.p_value < 0.05
    assert tested >= 350
    assert rejected / tested < 0.08


def _many_held_on_few_rows(seed, n=60, held=20):
    """Two groups of n / 2 rows against a number, independent given ``held`` groups held equal, each present."""
    rng = np.random.default_rng([113, seed])
    w = np.concatenate([np.arange(held), rng.integers(0, held, n - held)])
    rng.shuffle(w)
    x = np.zeros(n, dtype=int)
    x[rng.choice(n, size=n // 2, replace=False)] = 1
    y = rng.normal(size=held)[w] + rng.normal(size=n)
    labels = np.char.add("k", np.char.zfill(w.astype(str), 2))
    frame = pd.DataFrame({"x": np.where(x == 1, "g1", "g0"), "y": y, "w": labels})
    return frame, x, y, w


def test_a_tested_text_column_with_many_groups_held_equal_on_few_rows_holds_its_size():
    """Two groups of 30 rows against a number, 20 groups held equal on 60 rows, 400 seeds.

    With groups held equal a row's leverage is one over its group's size, and
    the fitted shares' p (1 - p) is low by one minus it; each row's term of
    the variance is divided by that (HC2). Without it the group score
    rejected 0.089 of these correct graphs at 0.05 in the re-examination
    (4000 seeds), and 37 of these 400; with it 17. p equals
    ``_reference_score``; where clean data cross the outlier bound (at its
    chance of 1/20, 5 of the 400) the number enters by its ranks, read by
    the chi-square of their score.
    """
    graph = _graph([("w", "x"), ("w", "y")])
    frame, x, y, w = _many_held_on_few_rows(0)
    t = _pair(check_graph_against_data(graph, frame), "x", "y")
    ref = _reference_score(x, 2, y, 0, _gt._indicators(w, 20))
    assert t.test == "group_score" and 1e-6 < ref["p"] < 0.9, (t.reason, ref["p"])
    assert t.p_value == pytest.approx(ref["p"], rel=1e-10)
    rejected = 0
    for seed in range(400):
        frame, *_ = _many_held_on_few_rows(seed)
        t = _pair(check_graph_against_data(graph, frame), "x", "y")
        assert t.test in ("group_score", "rank_score") and t.n == 60, t.reason
        rejected += t.p_value < 0.05
    assert rejected / 400 < 0.07


def test_a_shifted_small_group_with_heavy_tailed_noise_is_found():
    """A 33-row group 2 noise SDs higher, lognormal noise, Z held equal, 40 seeds at 1000 rows.

    A check that refused every row whose own contribution exceeded df left
    0.7475 of 400 such draws found; the pre-fix branch found all. Judged
    without the row that carries most of T, no single row decides these: 40
    of 40 are found.
    """
    found = 0
    for seed in range(40):
        rng = np.random.default_rng([101, seed])
        n = 1000
        z = rng.standard_normal(n)
        codes = np.zeros(n, dtype=int)
        codes[rng.choice(n, size=33, replace=False)] = 1
        e = rng.lognormal(0.0, 1.0, n)
        y = 0.5 * z + e + 2.0 * e.std() * codes
        frame = pd.DataFrame({"x": np.where(codes == 1, "g1", "g0"), "y": y, "z": z})
        t = _pair(check_graph_against_data(_graph([("z", "x"), ("z", "y")]), frame), "x", "y")
        found += t.state == "contradicted"
    assert found >= 38


def _without_one_row_reference(codes, y, terms):
    """A two-group text column against a number: the p-value, and the p-value and share without the row that lowers T most."""
    n = len(y)
    X = np.column_stack([np.ones(n), terms])
    u, sv, _ = np.linalg.svd(X, full_matrices=False)
    Q = u[:, sv > sv[0] * max(X.shape) * np.finfo(float).eps]
    D = np.column_stack([codes == 0, codes == 1]).astype(float)
    fitted = Q @ (Q.T @ D)
    shares = np.clip(fitted, 0.0, 1.0)
    share2 = shares[:, 1] / shares.sum(axis=1)
    ex = D[:, 1] - fitted[:, 1]
    ey = y - Q @ (Q.T @ y)
    c = ex * ey
    v = share2 * (1.0 - share2) * ey**2 / (1.0 - np.sum(Q * Q, axis=1))
    T = c.sum() ** 2 / v.sum()
    left = (c.sum() - c) ** 2 / (v.sum() - v)
    return float(stats.chi2.sf(T, 1)), float(stats.chi2.sf(left.min(), 1)), 1.0 - left.min() / T


def test_a_contradiction_that_one_row_carries_takes_the_other_rows_p_value(monkeypatch):
    """A 40-row group shifted by 0.3 SD or not at all, plus one value 4 SDs high in it, z held equal.

    The score's kurtosis stays below 1/5, and with the outlier rule switched
    off here the chi-square is read. With the bound at half of T (the bound
    before the seventh check), the high row carries more of it, and the
    p-value becomes the other rows': 0.030 (raw 0.0020, the row 0.51 of T),
    contradicted; 0.080 (raw 0.0083, 0.56) and with no shift 0.14 (raw
    0.019, 0.61), consistent. At the bound of three quarters of T (half of
    the score) the second stays at its raw 0.0083, contradicted, while a row
    6 or 7 SDs high carries 0.83 and 0.78 of T and the p-value becomes 0.35
    (raw 0.027) and 0.27 (raw 0.020). The rule itself now sends such values to the ranks (their spread
    fitted without their own row), so the judgement of the chi-square is
    reached only by a row the rule does not flag. CONTROL: 9 SDs high, with
    the rule, the groups are drawn, the number entering by its ranks without
    that row.
    """
    graph = _graph([("z", "x"), ("z", "y")])
    rule = _gt._outlying
    for shift, seed, state, high, bound in (
        (0.3, 499, "contradicted", 4.0, 0.5),
        (0.3, 4, "consistent", 4.0, 0.5),
        (0.0, 7, "consistent", 4.0, 0.5),
        (0.3, 4, "raw", 4.0, 0.75),
        (0.3, 121, "consistent", 6.0, 0.75),
        (0.0, 31, "consistent", 7.0, 0.75),
        (0.3, 499, None, 9.0, 0.75),
    ):
        rng = np.random.default_rng(seed)
        n = 1000
        z = rng.standard_normal(n)
        codes = np.zeros(n, dtype=int)
        codes[rng.choice(n, size=40, replace=False)] = 1
        y = 0.5 * z + rng.standard_normal(n) + shift * codes
        y[np.flatnonzero(codes == 1)[0]] += high
        frame = pd.DataFrame({"x": np.where(codes == 1, "g1", "g0"), "y": y, "z": z})
        monkeypatch.setattr(_gt, "_outlying", rule if state is None else (lambda *a, **k: False))
        monkeypatch.setattr(_gt, "_ONE_ROW", bound)
        t = _pair(check_graph_against_data(graph, frame), "x", "y")
        if state is None:
            assert t.test == "randomization", t.reason
            continue
        terms = _gt._adjustment(z[:, None])[0]
        terms = np.column_stack([terms, _reference_steps([z], [(codes, 2), (y, 0)], terms)])
        p, without, share = _without_one_row_reference(codes, y, terms)
        if state == "raw":
            assert 0.5 < share <= 0.75 and t.p_value == pytest.approx(p, rel=1e-8)
            assert t.state == "contradicted"
            continue
        assert share > bound and p < 0.05 and p < without, (shift, p, without, share)
        assert (t.test, t.state, t.reason) == ("group_score", state, ""), (shift, p, without)
        assert t.p_value == pytest.approx(without, rel=1e-8)


def _without_one_row_of_several_directions(codes, groups, y, terms, rows=5):
    """A text column of ``groups`` groups against a number: p, the p-value without the row that lowers T most, and that row's share.

    From the formulas, per row with einsum: S sums each row's
    (diag(P_i) - P_i P_i') e_y,i^2 / (1 - h_ii); the ``rows`` rows of largest
    c_i' S^+ s are each taken out of s and S.
    """
    n = len(y)
    X = np.column_stack([np.ones(n), terms])
    u, sv, _ = np.linalg.svd(X, full_matrices=False)
    Q = u[:, sv > sv[0] * max(X.shape) * np.finfo(float).eps]
    lever = 1.0 / (1.0 - np.sum(Q * Q, axis=1))
    D = (codes[:, None] == np.arange(groups)[None, :]).astype(float)
    fit = Q @ (Q.T @ D)
    P = np.clip(fit, 0.0, 1.0)
    P = (P / P.sum(axis=1, keepdims=True))[:, 1:]
    ey = y - Q @ (Q.T @ y)
    V = np.einsum("ia,ab->iab", P, np.eye(groups - 1)) - np.einsum("ia,ib->iab", P, P)
    Si = V * (ey**2 * lever)[:, None, None]
    S = Si.sum(axis=0)
    c = (D - fit)[:, 1:] * ey[:, None]
    s = c.sum(axis=0)

    def quad(M, v):
        w, U = np.linalg.eigh((M + M.T) / 2)
        keep = w > 1e-10 * max(w.max(), 0.0)
        whiten = U[:, keep] / np.sqrt(w[keep])
        return float(np.sum((whiten.T @ v) ** 2)), int(keep.sum()), whiten

    T, df, whiten = quad(S, s)
    lowest, df_lowest = T, df
    for i in np.argsort(-(c @ (whiten @ (whiten.T @ s))), kind="stable")[:rows]:
        Ti, dfi, _ = quad(S - Si[i], s - c[i])
        if stats.chi2.sf(Ti, dfi) > stats.chi2.sf(lowest, df_lowest):
            lowest, df_lowest = Ti, dfi
    return float(stats.chi2.sf(T, df)), float(stats.chi2.sf(lowest, df_lowest)), 1.0 - lowest / T


def test_the_judgement_reads_only_a_row_that_carries_more_than_half_of_a_contradiction():
    """The one-row judgement case by case, at the levels 0.05 and 0.01.

    A row that carries three quarters of the statistic or less (half of the
    score) leaves p as it is, however much larger the p-value without it;
    above that, a contradiction's p-value becomes at least the other rows',
    whatever that is, and Holm reads it, so the statement stays in the
    family. A statement that is not contradicted is not judged.
    """

    def judged(p, without, share, alpha):
        t = IndependenceTest(
            x="x",
            y="y",
            given=[],
            state="tested",
            p_value=p,
            partial_correlation=0.3,
            test="group_score",
            strength=0.2,
            groups={"x": ["a", "b"]},
        )
        _gt._judge_without_one_row(t, (without, share), alpha)
        return t

    for alpha in (0.05, 0.01):
        p = alpha / 1000
        for share in (0.2, 0.5, 0.75):
            t = judged(p, alpha / 20, share, alpha)
            assert t.state == "tested" and t.p_value == pytest.approx(p, rel=1e-12), share
        for without in (alpha / 20, 0.999 * alpha, 10 * alpha, 0.9):
            t = judged(p, without, 0.76, alpha)
            assert (t.state, t.reason, t.test) == ("tested", "", "group_score")
            assert t.p_value == pytest.approx(without, rel=1e-12)
        t = judged(p, p / 2, 0.9, alpha)
        assert t.p_value == pytest.approx(p, rel=1e-12), "never below the statement's own p-value"
        t = judged(2 * alpha, 0.9, 0.99, alpha)
        assert t.state == "tested" and t.p_value == pytest.approx(2 * alpha, rel=1e-12)


def test_with_several_directions_each_row_taken_out_keeps_its_leverage(monkeypatch):
    """Three groups, one of 30 rows, against a number with one extreme row; z and 20 groups held equal, 600 rows.

    The statistic has two directions. The five rows of largest part of T are
    each taken out of s and of S, their terms divided by one minus their
    leverage as in S; the row that lowers T most carries 0.53 of it, and the
    p-value is the 0.034 the other rows give, as computed from the formulas,
    with the bound at half of T as before the seventh check. At the bound of
    three quarters of T the row carries too little to be judged and the
    p-value stays the raw 0.00069. The adjustment is the cubic one with the
    data-chosen steps of z (22 terms on 600 rows, no product). The outlier rule, which now flags the
    extreme row (its spread fitted without it), is switched off here, so
    that the chi-square is read.
    """
    monkeypatch.setattr(_gt, "_outlying", lambda *a, **k: False)
    rng = np.random.default_rng([121, 53])
    n = 600
    w = np.concatenate([np.arange(20), rng.integers(0, 20, n - 20)])
    rng.shuffle(w)
    codes = rng.permutation(np.repeat([0, 1, 2], [285, 30, 285]))
    z = rng.normal(size=n)
    y = rng.normal(size=20)[w] + 0.5 * z + rng.normal(size=n) + 0.5 * (codes == 1)
    rows = np.flatnonzero(codes == 1)
    y[rows[np.argmin(np.bincount(w)[w[rows]])]] += 7.0
    frame = pd.DataFrame(
        {
            "x": np.array(["ga", "gb", "gc"])[codes],
            "y": y,
            "w": np.char.add("k", np.char.zfill(w.astype(str), 2)),
            "z": z,
        }
    )
    edges = [("w", "x"), ("w", "y"), ("z", "x"), ("z", "y"), ("w", "z")]
    t = _pair(check_graph_against_data(_graph(edges), frame), "x", "y")
    # The cubic level: z, its square and cube and the 20 groups (22 terms on 600 rows), no product
    # (z by the groups would need 41), and z's data-chosen steps.
    groups20 = _gt._indicators(w, 20)
    terms = np.column_stack(
        [z, ((z - z.mean()) / z.std()) ** 2, ((z - z.mean()) / z.std()) ** 3, groups20]
    )
    terms = np.column_stack(
        [terms, _reference_steps([z], [(codes, 3), (y, 0)], terms, np.column_stack([terms]))]
    )
    p, without, share = _without_one_row_of_several_directions(codes, 3, y, terms)
    assert (t.test, t.adjustment, t.state) == ("group_score", "cubic", "contradicted"), t.reason
    assert 0.5 < share <= 0.75 and p < without / 10 and without < 0.05, (p, without, share)
    assert t.p_value == pytest.approx(p, rel=1e-10)
    monkeypatch.setattr(_gt, "_ONE_ROW", 0.5)
    t = _pair(check_graph_against_data(_graph(edges), frame), "x", "y")
    assert t.p_value == pytest.approx(without, rel=1e-10)


def _rare_against_skewed(seed, shift, n=1000):
    """A 2% 0/1 column x and a lognormal number y, both following z and a four-group text column w; x raises y by ``shift`` noise IQRs."""
    rng = np.random.default_rng([117, seed])
    w = _draw(np.log(np.tile([0.4, 0.3, 0.2, 0.1], (n, 1))), rng)
    z = rng.normal(size=n)
    x = rng.random(n) < _logistic(
        math.log(0.02 / 0.98) + 0.5 * z + np.array([0, 0.3, -0.3, 0.5])[w]
    )
    noise = rng.lognormal(0.0, 1.0, n)
    iqr = float(np.subtract(*np.percentile(noise, [75, 25])))
    y = 0.6 * z + np.array([0.0, -0.8, 1.2, 1.5])[w] + noise + shift * iqr * x
    return pd.DataFrame({"x": x.astype(float), "y": y, "w": _text("w", w), "z": z})


def test_a_rare_yes_no_against_a_skewed_number_keeps_its_power_and_its_size():
    """A 2% 0/1 column against lognormal noise, a number and a four-group text column held equal, 200 seeds.

    A single extreme row on the rare value often carried most of the
    chi-square's T: asking the other rows to reach the level found a shift of
    half the noise IQR in 40 of these 200 draws, keeping the p-value at a
    tenth of theirs in 63 (Fisher's z before the checks: 0.319 of 1000
    draws). Few rows carry the products here, so the 0/1 values are drawn
    from their fitted rate and the number enters by its ranks, its most
    extreme row left out: 187 of 200 found, and with no shift 8 of 200
    correct graphs are contradicted.
    """
    edges = [("w", "x"), ("w", "y"), ("z", "x"), ("z", "y"), ("w", "z")]
    found = rejected = 0
    for seed in range(200):
        for shift in (0.0, 0.5):
            t = _pair(
                check_graph_against_data(_graph(edges), _rare_against_skewed(seed, shift)), "x", "y"
            )
            assert t.test in ("randomization", "rank_score") and t.given == ["w", "z"], t.reason
            if shift:
                found += t.state == "contradicted"
            else:
                rejected += t.state == "contradicted"
    assert found >= 160, found
    assert rejected <= 0.08 * 200, rejected


def test_a_heavy_tail_against_a_small_group_with_only_text_held_is_rearranged():
    """Lognormal(1.5) against a 33-row group, nothing held equal: few rows carry the score.

    The p-value comes from rearranging the rows: the same on every call, never
    below 1 / 5000, and on 60 correct graphs 3 below 0.05 and none below
    0.001. CONTROL: a group 2 SDs higher reaches the smallest p-value, 1/5000.
    """
    graph = _graph([], nodes=["x", "y"])
    small = 0
    for seed in range(60):
        rng = np.random.default_rng([105, seed])
        codes = np.zeros(1000, dtype=int)
        codes[rng.choice(1000, size=33, replace=False)] = 1
        frame = pd.DataFrame(
            {"x": np.where(codes == 1, "g1", "g0"), "y": rng.lognormal(0.0, 1.5, 1000)}
        )
        (t,) = check_graph_against_data(graph, frame).tests
        assert t.test == "permutation" and t.p_value >= 1.0 / 5000
        assert t.p_value > 0.001
        small += t.p_value < 0.05
        if seed == 0:
            (again,) = check_graph_against_data(graph, frame).tests
            assert again.p_value == t.p_value
    assert small <= 6
    shifted = frame.assign(y=frame["y"] + 2.0 * frame["y"].std() * codes)
    (t,) = check_graph_against_data(graph, shifted).tests
    assert (t.test, t.state) == ("permutation", "contradicted")
    assert t.p_value == pytest.approx(1.0 / 5000)


def test_a_shifted_small_group_with_heavy_tailed_noise_is_found_with_only_text_held():
    """A 33-row group 0.3 noise SDs higher, lognormal(1.5) noise, a four-group text column held equal, 30 seeds.

    Few rows carry the score, so the rows are rearranged within the groups
    held equal, the number entering by its ranks: 30 of 30 found. CONTROL:
    with no shift 2 of these 30 correct graphs are contradicted.
    """
    found = {0.0: 0, 0.3: 0}
    for shift in found:
        for seed in range(30):
            rng = np.random.default_rng([141, seed])
            n = 1000
            g = rng.choice(4, size=n)
            codes = np.zeros(n, dtype=int)
            codes[rng.choice(n, size=33, replace=False)] = 1
            e = rng.lognormal(0.0, 1.5, n)
            y = np.array([0.0, 0.5, -0.5, 1.0])[g] + e + shift * e.std() * codes
            frame = pd.DataFrame(
                {"h": _text("h", g), "x": np.where(codes == 1, "g1", "g0"), "y": y}
            )
            t = _pair(check_graph_against_data(_graph([("h", "x"), ("h", "y")]), frame), "x", "y")
            assert t.test == "permutation", t.reason
            found[shift] += t.state == "contradicted"
    assert found[0.3] >= 27 and found[0.0] <= 4, found


def test_two_heavy_tailed_numbers_given_text_enter_by_their_normal_scores():
    """Two lognormal(2) numbers, independent given a four-group text column, 40 seeds at 1000 rows.

    The covariance measure on the numbers rejected 0.16 of these correct
    graphs at 0.05 in the re-examination; rearranging their products within
    the groups held the level but lost the link (lognormal(1.5) numbers whose
    logs correlate by 0.15: found in 0.233 of draws where a rank analysis of
    covariance found 0.988). Both now enter by the normal scores of the ranks
    of their Huber residuals and take the covariance measure on those
    scores: r is theirs, and the level holds. CONTROL: the linked pair is
    found in all 40.
    """
    graph = _graph([("w", "x"), ("w", "y")])
    rejected = found = 0
    for seed in range(40):
        rng = np.random.default_rng([107, seed])
        w = rng.choice(4, size=1000, p=[0.4, 0.3, 0.2, 0.1])
        x = np.array([0.0, 1.0, -0.5, 2.0])[w] + rng.lognormal(0.0, 2.0, 1000)
        y = np.array([0.0, -0.8, 1.2, 1.5])[w] + rng.lognormal(0.0, 2.0, 1000)
        frame = pd.DataFrame({"w": _text("w", w), "x": x, "y": y})
        t = _pair(check_graph_against_data(graph, frame), "x", "y")
        assert t.test == "gcm", t.reason
        rows = frame.assign(w=w.astype(float))
        terms = _gt._indicators(w, 4)
        X = np.column_stack([np.ones(1000), terms])
        u, sv, _ = np.linalg.svd(X, full_matrices=False)
        Q = u[:, sv > sv[0] * max(X.shape) * np.finfo(float).eps]
        scores = [_gt._rank_scores(_gt._robust_residual(rows[c].to_numpy(), Q)) for c in "xy"]
        rx, ry = (v - Q @ (Q.T @ v) for v in scores)
        assert t.partial_correlation == pytest.approx(
            float(rx @ ry) / math.sqrt(float(rx @ rx) * float(ry @ ry)), rel=1e-8
        )
        rejected += t.p_value < 0.05
        z = rng.standard_normal(1000)
        linked = frame.assign(
            x=x + np.exp(2.0 * z), y=y + np.exp(2.0 * (0.5 * z + 0.87 * rng.standard_normal(1000)))
        )
        found += _pair(check_graph_against_data(graph, linked), "x", "y").state == "contradicted"
    assert rejected <= 4 and found == 40, (rejected, found)


def test_two_text_columns_with_a_sparse_cell_are_rearranged():
    """Two three-group text columns, each with one group of 30 rows, nothing held equal.

    0.9 rows are expected where the two small groups meet: the p-value comes
    from random tables with every margin fixed, in [1/5000, 1].
    """
    rng = np.random.default_rng(109)

    def column():
        c = np.concatenate([np.arange(970) % 2, np.full(30, 2)])
        rng.shuffle(c)
        return c

    frame = pd.DataFrame({"x": _text("a", column()), "y": _text("b", column())})
    (t,) = check_graph_against_data(_graph([], nodes=["x", "y"]), frame).tests
    assert t.test == "permutation" and 1.0 / 5000 <= t.p_value <= 1.0
    assert t.groups == {"x": ["aa", "ab", "ac"], "y": ["ba", "bb", "bc"]}
    # With a number held equal no rearrangement keeps it equal: the sparse combination is said.
    numbered = frame.assign(z=rng.normal(size=1000))
    t = _pair(check_graph_against_data(_graph([("z", "x"), ("z", "y")]), numbered), "x", "y")
    assert (t.state, t.reason, t.p_value) == ("not_tested", _TOO_FEW_MEET.format("x", "y"), None)


def test_a_number_read_as_inf_from_a_csv_counts_as_missing():
    """One cell 'inf' in a number read from a CSV: every statement is still tested, on the other rows."""
    rng = np.random.default_rng(111)
    n = 400
    frame = pd.DataFrame(
        {
            "z": rng.standard_normal(n),
            "x": rng.standard_normal(n),
            "y": rng.standard_normal(n),
            "g": rng.choice(["a", "b", "c"], size=n),
        }
    )
    lines = frame.to_csv(index=False).splitlines()
    z0, x0, _, g0 = lines[1].split(",")
    csv = "\n".join([lines[0], f"{z0},{x0},inf,{g0}", *lines[2:]]) + "\n"
    assert np.isinf(pd.read_csv(io.StringIO(csv))["y"].iloc[0])
    nodes = ["z", "x", "y", "g"]
    payload = {
        "serialized": {"gml": _gml(nodes, [("z", "g"), ("z", "y"), ("g", "x")]), "observed": nodes},
        "dataset_ref": {"inline_csv": csv},
    }
    out = handle_test_graph(payload)
    assert out["success"] is True, out
    tests = {frozenset((t["x"], t["y"])): t for t in out["data"]["tests"]}
    for key in (frozenset(("g", "y")), frozenset(("x", "y"))):
        assert tests[key]["state"] in ("consistent", "contradicted"), tests[key]
        assert tests[key]["n"] == n - 1
    # The same frame in memory, the inf held equal and tested.
    data = frame.assign(y=frame["y"].where(np.arange(n) > 0, np.inf))
    for edges, pair in (
        ([("y", "g"), ("y", "x")], ("g", "x")),
        ([("g", "x"), ("g", "y")], ("x", "y")),
    ):
        t = _pair(check_graph_against_data(_graph(edges), data), *pair)
        assert t.p_value is not None and t.n == n - 1, (pair, t.reason)
    # Numbers alone: the code before this change read the inf as a number and gave p NaN.
    t = _pair(check_graph_against_data(_graph([("z", "x"), ("z", "y")]), data), "x", "y")
    assert t.test == "gcm" and t.n == n - 1 and 0.0 <= t.p_value <= 1.0, t.reason


def test_a_number_of_few_values_is_tested_as_a_number_where_few_rows_carry_it():
    """A number of three values (90%, 8% and 2% of rows) against a 30-row group of 600, w held equal.

    0.6 rows are expected where the 30-row group meets the rarest value, but
    the group score compares one mean per group, so Cochran's rule for cell
    counts does not judge it: its kurtosis does, and sends it to drawn groups
    (a text column held equal instead: rearranged rows). The rule read for
    counts refused every 5-, 7- and 10-point score against 40-row groups with
    a number held equal; read as one number with the chi-square, this one
    rejected 0.0032 of correct graphs below 0.001. CONTROL: with its values
    at 40%, 40% and 20% the group score's chi-square is read.
    """
    rng = np.random.default_rng(127)
    n = 600
    w = rng.standard_normal(n)
    g = rng.choice(["a", "b", "c", "d"], size=n)
    x = np.where(np.arange(n) < 30, "q", "p")
    rng.shuffle(x)
    rare = rng.choice([0.0, 1.0, 2.0], size=n, p=[0.9, 0.08, 0.02])
    common = rng.choice([0.0, 1.0, 2.0], size=n, p=[0.4, 0.4, 0.2])
    numbered = _graph([("w", "x"), ("w", "y")])
    texted = _graph([("g", "x"), ("g", "y")])
    t = _pair(
        check_graph_against_data(numbered, pd.DataFrame({"w": w, "x": x, "y": rare})), "x", "y"
    )
    assert t.test == "randomization" and 1.0 / 5000 <= t.p_value <= 1.0, t.reason
    t = _pair(check_graph_against_data(texted, pd.DataFrame({"g": g, "x": x, "y": rare})), "x", "y")
    assert t.test == "permutation" and 1.0 / 5000 <= t.p_value <= 1.0, t.reason
    t = _pair(
        check_graph_against_data(numbered, pd.DataFrame({"w": w, "x": x, "y": common})), "x", "y"
    )
    assert t.test == "group_score" and t.state in ("consistent", "contradicted"), t.reason


def test_a_rearranged_p_value_can_reach_a_small_level_across_sixty_statements():
    """With 4999 draws the smallest p-value is 1/5000, and Holm across 60 statements turns it into 0.012.

    At a level of 0.012 or less such a statement could never be contradicted
    in a family of 60. Where the 4999 draws give a p-value at or below the
    level, or their smallest, there are as many draws as make the family's
    size times the smallest p-value half the level, at most 199999 and at
    most 1e9 rows times draws; at 0.05 nothing changes for 60 statements.
    A graph with one statement at 1e-4 needs 19999 draws, where the stage
    sized for 60 drew 199999 (one statement of 1e6 rows at 0.001 took 21
    minutes in the fourth check). CONTROL: a statistic that every draw
    reaches keeps p = 1.
    """

    def never(rng, size):
        return np.zeros(size)

    def always(rng, size):
        return np.full(size, 2.0)

    for alpha, smallest in (
        (0.05, 1 / 5000),
        (0.01, 1 / 12000),
        (0.001, 1 / 120000),
        (1e-4, 1 / 200000),
    ):
        assert _gt._rearranged(never, 1.0, alpha) == pytest.approx(smallest, rel=1e-12), alpha
        assert 60 * smallest < alpha or alpha < 0.0003
        assert _gt._rearranged(always, 1.0, alpha) == 1.0
        # One statement needs only 2 / alpha draws; rows times draws are capped at 1e9.
        one = _gt._rearranged(never, 1.0, alpha, 1)
        assert one == pytest.approx(1 / max(5000, math.ceil(2 / alpha)), rel=1e-12) and one < alpha
    # 1e5 rows: the cap of 1e9 rows times draws stops at 10000 draws, where 60 times 1/10001 is
    # above 0.001; the draws go on to 1e10 rows times draws, 100000, which decide it.
    undecided: List[float] = []
    token = _gt._UNDECIDED.set(undecided)
    try:
        assert _gt._rearranged(never, 1.0, 0.001, 60, 100000) == pytest.approx(
            1 / 100001, rel=1e-12
        )
        assert undecided == []
        # 1e6 rows: 10000 draws at most, 1/10001, still short of what Holm needs: recorded.
        assert _gt._rearranged(never, 1.0, 0.001, 60, 1000000) == pytest.approx(
            1 / 10001, rel=1e-12
        )
        assert undecided == [pytest.approx(1 / 10001, rel=1e-12)]
    finally:
        _gt._UNDECIDED.reset(token)
    # A 60-row group 2 SDs higher against a lognormal number, a text column held equal: at the
    # level 1e-4 the one statement is contradicted on p = 1/20000.
    rng = np.random.default_rng(131)
    n = 1000
    g = rng.choice(["a", "b"], size=n)
    codes = np.zeros(n, dtype=int)
    codes[rng.choice(n, size=60, replace=False)] = 1
    y = rng.lognormal(0.0, 1.5, n)
    y = y + 2.0 * y.std() * codes
    frame = pd.DataFrame({"g": g, "x": np.where(codes == 1, "g1", "g0"), "y": y})
    graph = _graph([("g", "x"), ("g", "y")])
    t = _pair(check_graph_against_data(graph, frame, alpha=1e-4), "x", "y")
    assert (t.test, t.state) == ("permutation", "contradicted"), t.reason
    assert t.p_value == pytest.approx(1 / 20000, rel=1e-12)
    t = _pair(check_graph_against_data(graph, frame), "x", "y")
    assert t.p_value == pytest.approx(1 / 5000, rel=1e-12)


def _strong_drawn_link(n=1000):
    """A 5% 0/1 column raising a lognormal number by 20, w held equal, beside three independent numbers: 13 statements."""
    rng = np.random.default_rng(29)
    w = rng.standard_normal(n)
    x = (rng.random(n) < 0.05).astype(float)
    y = 0.5 * w + rng.lognormal(0.0, 2.0, n) + 20.0 * x
    frame = pd.DataFrame(
        {"x": x, "y": y, "w": w, **{f"u{i}": rng.standard_normal(n) for i in range(3)}}
    )
    return _graph([("w", "x"), ("w", "y")], nodes=["u0", "u1", "u2"]), frame


def test_a_strong_link_the_draws_cannot_reach_is_said_not_tested_never_consistent(monkeypatch):
    """M1 of the seventh check: draws capped below what Holm needs must not read a strong link as consistent.

    The link of ``_strong_drawn_link`` on 1000 rows, the drawn path, its
    chi-square of the ranks switched off (with its 63 ones the ranks' score
    has a kurtosis below 1/50, see the next test); alpha 0.001,
    13 statements, so a contradiction needs p below 0.001 / 13 and Holm's
    sizing 25999 draws. With the limits of rows times draws lowered here so
    that only 4999 fit (on these 1000 rows), no draw reaches the statistic
    and p is 1/5000: Holm 0.0026, which the capped code read as consistent.
    Now the statement is said not tested, with the reason, which gives the
    p-value the draws reached. CONTROL: with the limits as they are, the
    draws go on and it is contradicted.
    """
    monkeypatch.setattr(_gt, "_rank_chi_square", lambda *a: None)
    graph, frame = _strong_drawn_link()
    full = check_graph_against_data(graph, frame, alpha=0.001)
    t = _pair(full, "x", "y")
    assert len(full.tests) == 13 and (t.test, t.state) == ("randomization", "contradicted")
    assert t.p_value < 0.001 / 13
    monkeypatch.setattr(_gt, "_ROW_DRAWS", 5_000_000)
    monkeypatch.setattr(_gt, "_ROW_DRAWS_UNDECIDED", 5_000_000)
    capped = check_graph_against_data(graph, frame, alpha=0.001)
    t = _pair(capped, "x", "y")
    assert (t.state, t.p_value, t.p_value_holm, t.test) == ("not_tested", None, None, ""), t
    assert t.reason == (
        "Telling this statement apart at the level, across the statements tested, needs more "
        "draws than the limit of rows times draws allows (the draws made give it a p-value of "
        "0.0002, at or below the level), so this test does not apply: x, y."
    )
    # The other statements keep their state, and the limit is said among the assumptions.
    assert sum(u.state == "consistent" for u in capped.tests) == 12
    assert any("within a limit of rows times draws" in a for a in capped.assumptions)


def test_a_strong_link_that_many_rows_carry_is_decided_without_draws(monkeypatch):
    """M3 of the eighth check: where the ranks' score is near normal, its chi-square decides, whatever the limit of draws.

    The link of ``_strong_drawn_link`` on 5000 rows, with the limits of rows
    times draws lowered so far (1000 draws) that the draws cannot reach
    Holm's threshold: 238 ones carry the ranks' score, its kurtosis is
    below 1/50, so its chi-square is read and the statement is contradicted.
    At 1e6 rows the draws stopped short for every such link (a graph of 28
    statements with 4 strong links of 0.5% of the rows, alpha 0.001: 4 not
    tested after 678.5 s in the eighth check). CONTROL: with the chi-square
    of the ranks switched off, the statement is said not tested; and a 0/1
    column of 5 ones keeps the draws (its score's kurtosis is above 1/50).
    """
    monkeypatch.setattr(_gt, "_ROW_DRAWS", 5_000_000)
    monkeypatch.setattr(_gt, "_ROW_DRAWS_UNDECIDED", 5_000_000)
    graph, frame = _strong_drawn_link(5000)
    t = _pair(check_graph_against_data(graph, frame, alpha=0.001), "x", "y")
    assert (t.test, t.state) == ("rank_score", "contradicted"), t
    assert t.p_value < 1e-10 and t.strength > _gt.WEAK_LINK
    monkeypatch.setattr(_gt, "_rank_chi_square", lambda *a: None)
    drawn = _pair(check_graph_against_data(graph, frame, alpha=0.001), "x", "y")
    assert drawn.state == "not_tested" and drawn.reason.startswith("Telling this statement apart")
    monkeypatch.undo()
    few = frame.assign(x=0.0)
    few.loc[[int(i) for i in np.flatnonzero(frame["x"].to_numpy() == 1)[:5]], "x"] = 1.0
    t = _pair(check_graph_against_data(graph, few), "x", "y")
    assert t.test == "randomization", t.test


@pytest.mark.parametrize("scale", [1e160, 1e-170])
def test_numbers_of_any_magnitude_are_tested_as_at_their_own_scale(scale):
    """Numbers scaled by 1e160 or 1e-170: every statistic is the same for a number and its multiples.

    Unscaled, squares and fourth powers left the range of a float, and the
    statements read "The residuals do not vary" (two numbers given text and a
    number above about 1e154 and below 1e-100; a text column against a number
    above about 1e154). Each number is now scaled by a power of two first.
    """
    rng = np.random.default_rng(7)
    n = 400
    w = rng.standard_normal(n)
    g = rng.choice(["a", "b", "c", "d"], size=n)
    x = w + rng.standard_normal(n)
    y = w + rng.standard_normal(n) + 0.15 * x
    xt = rng.choice(["p", "q"], size=n)
    yt = y + 0.5 * (xt == "q")
    for frame, edges in (
        (
            pd.DataFrame({"x": x, "y": y, "w": w, "g": g}),
            [("w", "x"), ("w", "y"), ("g", "x"), ("g", "y")],
        ),
        (pd.DataFrame({"x": xt, "y": yt, "w": w}), [("w", "x"), ("w", "y")]),
    ):
        plain = _pair(check_graph_against_data(_graph(edges), frame), "x", "y")
        numbers = [c for c in ("x", "y") if frame[c].dtype.kind == "f"]
        scaled = frame.assign(**{c: frame[c] * scale for c in numbers})
        t = _pair(check_graph_against_data(_graph(edges), scaled), "x", "y")
        assert plain.test in ("gcm", "group_score") and 1e-8 < plain.p_value < 0.9, plain.reason
        assert (t.test, t.state) == (plain.test, plain.state), t.reason
        assert t.p_value == pytest.approx(plain.p_value, rel=1e-8)
        assert t.strength == pytest.approx(plain.strength, rel=1e-8)


def test_one_wrong_value_on_a_flagged_row_does_not_contradict_a_statement_of_numbers_alone():
    """A mixed graph: a 5% 0/1 flag against an amount with one value 100 SDs off on a flagged row, w held equal.

    One statement of six names text, so the sentence on one row is
    published; the statement of the flag and the amount names none. Fisher's
    z, which tested it before, read it as contradicted in 20 of 20 seeds
    (Holm p 1.6e-4, 4.2e-4 and 4.7e-5 in the first three): none of the guards
    for few carrying rows reached a statement of numbers alone. Through the
    covariance measure the flag's rows are drawn from its fitted rate, the
    amount enters by its ranks without its most extreme row: 0 of 20.
    """
    hits = []
    for seed in range(20):
        rng = np.random.default_rng(900 + seed)
        n = 1000
        w = rng.standard_normal(n)
        flag = (rng.random(n) < 0.05).astype(float)
        amount = 0.5 * w + rng.standard_normal(n)
        amount[rng.choice(np.flatnonzero(flag == 1))] += 100.0
        region = rng.choice(["a", "b", "c"], size=n)
        score = 0.5 * w + rng.standard_normal(n)
        frame = pd.DataFrame(
            {"w": w, "flag": flag, "amount": amount, "region": region, "score": score}
        )
        g = _graph([("w", "flag"), ("w", "amount"), ("region", "score"), ("w", "score")])
        result = check_graph_against_data(g, frame)
        t = _pair(result, "flag", "amount")
        assert t.test == "randomization", t.reason
        assert any(
            a.startswith("Where a statement's p-value is below the level")
            for a in result.assumptions
        )
        if t.state == "contradicted":
            hits.append(seed)
    assert hits == []


def _eleven(rng, n, held):
    """Eleven variables of a correct graph: three text, three 0/1, three heavy-tailed and two normal numbers."""
    w = rng.standard_normal(n)
    base = 0.6 * w if held else 0.0
    frame = {}
    t1 = np.array(["p"] * (n - 35) + ["q"] * 35, dtype=object)
    rng.shuffle(t1)
    frame["t1"] = t1
    frame["t2"] = rng.choice(np.array(["a", "b", "c"], dtype=object), n, p=[0.45, 0.45, 0.10])
    frame["t3"] = rng.choice(np.array(["u", "v"], dtype=object), n)
    for name, rate in (("b1", 0.02), ("b2", 0.05), ("b3", 0.3)):
        lin = np.log(rate / (1 - rate)) + (0.8 * w if held else 0.0)
        frame[name] = (rng.random(n) < 1 / (1 + np.exp(-lin))).astype(float)
    frame["h1"] = base + rng.lognormal(0, 2, n)
    frame["h2"] = base + rng.pareto(1.5, n)
    frame["h3"] = base + rng.standard_cauchy(n)
    frame["z1"] = base + rng.standard_normal(n)
    frame["z2"] = base + rng.standard_normal(n)
    if held:
        frame["w"] = w
    return pd.DataFrame(frame)


def test_a_correct_graph_of_eleven_variables_holds_its_family_wise_level():
    """55 statements per graph, 1000 rows: nothing held equal (an empty graph), and every variable after w.

    Three text columns (a 35-row group; 45/45/10%; 50/50), 0/1 columns at 2%,
    5% and 30%, lognormal(2), pareto(1.5) and cauchy numbers and two normal
    ones. With Fisher's z for the statements of numbers alone, 0.174 and
    0.162 of 1000 such data sets had a contradiction at 0.05, 168 and 157 of
    the contradicted statements Fisher's z; on these 50 data sets 7. Through
    the covariance measure, 3 of these 50 (1 and 2).
    """
    names = ["t1", "t2", "t3", "b1", "b2", "b3", "h1", "h2", "h3", "z1", "z2"]
    hits = 0
    for held in (False, True):
        for seed in range(25):
            frame = _eleven(np.random.default_rng([134, seed]), 1000, held)
            g = _graph([("w", v) for v in names] if held else [], nodes=names)
            result = check_graph_against_data(g, frame)
            assert len(result.tests) == 55
            hits += any(t.state == "contradicted" for t in result.tests)
    assert hits <= 4


def _issue_132(case, n, rng):
    """The correct graphs of issue #132: the frame and the variables held equal."""
    if case == "spread":
        w = rng.choice(4, size=n, p=[0.4, 0.3, 0.2, 0.1])
        spread = np.array([1.0, 1.0, 2.5, 1.0])[w]
        x = np.array([0.0, 1.0, -0.5, 2.0])[w] + spread * rng.standard_normal(n)
        y = np.array([0.0, -0.8, 1.2, 1.5])[w] + spread * rng.standard_normal(n)
        return pd.DataFrame({"x": x, "y": y, "w": w.astype(float)}), "w"
    if case == "minority":
        z = rng.standard_normal(n)
        x = (rng.random(n) < 1 / (1 + np.exp(-(np.log(30 / n) - 0.5 + z)))).astype(float)
        y = (rng.random(n) < 1 / (1 + np.exp(-(np.log(0.1 / 0.9) - 0.4 + z)))).astype(float)
        return pd.DataFrame({"x": x, "y": y, "z": z}), "z"
    x = rng.integers(0, 2, n).astype(float)
    m = 1.2 * x + rng.standard_normal(n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(2.0 * m - 1.0)))).astype(float)
    return pd.DataFrame({"x": x, "y": y, "m": m}), "m"


@pytest.mark.parametrize("case, n", [("spread", 1000), ("minority", 1000), ("chain", 2000)])
def test_the_cases_of_issue_132_hold_the_level(case, n):
    """Numbers alone, a correct graph, 1000 seeds: at most 0.08 below 0.05 and 0.004 below 0.001.

    The issue's end condition. spread: a pair given a numeric group code, both
    2.5 times as spread in one of four groups; minority: a 0/1 of about 30
    rows and a 10% outcome, both rising with z; chain: x -> m -> y with y
    logistic in m, 2000 rows. Fisher's z on these seeds: 190, 123 and 84 of
    1000 below 0.05, 22, 11 and 2 below 0.001. The covariance measure: 43 of
    1000, 26 of 606 tested (two 0/1 columns with fewer than 5 rows expected
    where their rarer values meet are not tested) and 59 of 1000; 1, 0 and 1.
    """
    held = {"spread": "w", "minority": "z", "chain": "m"}[case]
    g = _graph([(held, "x"), (held, "y")] if case != "chain" else [("x", "m"), ("m", "y")])
    ps = []
    for seed in range(1000):
        frame, _ = _issue_132(case, n, np.random.default_rng(132000 + seed))
        t = _pair(check_graph_against_data(g, frame), "x", "y")
        assert t.test == "gcm" or t.state == "not_tested", t.reason
        if t.p_value is not None:
            ps.append(t.p_value)
    p = np.array(ps)
    assert len(p) >= 600
    assert np.mean(p < 0.05) <= 0.08 and np.mean(p < 0.001) <= 0.004


def test_a_step_that_both_tested_variables_follow_does_not_grow_into_a_contradiction():
    """A step at the 75th percentile of w raises a group's share from 0.10 to 0.30 and the number by 1 SD; 3000 rows.

    The graph is correct: both follow w. With 9 steps at w's deciles the
    adjustment misses part of the step on both sides, and the product of the
    two misses grew with the rows (the group score at 3000 rows: 105, 24 and 4
    of these 1000 seeds below 0.05, 0.01 and 0.001; 0.1037 at 0.05 over 4000
    seeds, 0.2640 at 10000 rows). With about n^(1/3) steps (14 here): 59, 11
    and 1; with the data-chosen step of each tested variable as well, 45, 9
    and 0.
    """
    edge = stats.norm.ppf(0.75)
    ps = []
    for seed in range(1000):
        rng = np.random.default_rng([133, seed])
        n = 3000
        w = rng.standard_normal(n)
        step = (w > edge).astype(float)
        x = np.where(rng.random(n) < 0.10 + 0.20 * step, "q", "p")
        frame = pd.DataFrame({"x": x, "y": step + rng.standard_normal(n), "w": w})
        t = _pair(check_graph_against_data(_graph([("w", "x"), ("w", "y")]), frame), "x", "y")
        assert t.test in ("group_score", "randomization", "rank_score"), t.reason
        ps.append(t.p_value)
    p = np.array(ps)
    assert np.sum(p < 0.05) <= 70 and np.sum(p < 0.01) <= 15


def test_the_steps_of_the_adjustment_grow_with_the_rows():
    """9 steps below 858 rows, about n^(1/3) from there, at most 40, while the rows carry the terms.

    One held number enters with itself, its square, its cube and the steps;
    below 240 rows (20 per term) the steps are dropped.
    """
    for n, steps in ((300, 9), (857, 9), (858, 10), (3000, 14), (10000, 22), (100000, 40)):
        w = np.random.default_rng(1).standard_normal(n)
        terms, kind = _gt._adjustment(w[:, None])
        assert (kind, terms.shape[1]) == ("flexible", steps + 3), n
    terms, kind = _gt._adjustment(np.random.default_rng(1).standard_normal((200, 1)))
    assert (kind, terms.shape[1]) == ("cubic", 3)


@pytest.mark.parametrize("held", [["g"], ["w", "g"], ["w"]])
def test_a_single_event_does_not_make_a_contradiction(held):
    """A 0/1 column with one event, on the row of the largest, second or fifth largest number.

    Rearranged rows (text held only) read the event on the second row as
    contradicted at p 0.0048, Fisher's z (w held only) every one of the three
    at 8.1e-5 to 0.0075. A single event is one row, so it is no
    contradiction. Two events on the second and third rows: rearranged, each
    carries more than half of the statistic and the other alone still gives
    0.004, so they are contradicted; drawn (w held), each carries about half
    of the score, the bound itself, so they are not asserted here. CONTROL:
    three events on the second to fourth
    rows reach the level (0.0002, 0.0268 and 0.018; with w and g held two
    statements share Holm's family, which reads 0.0268 as 0.054), and four
    on the second to fifth rows are contradicted with every set held equal.
    """
    rng = np.random.default_rng(3)
    n = 1000
    w = rng.standard_normal(n)
    g = rng.choice(["a", "b", "c", "d"], size=n)
    x = 0.5 * w + rng.standard_normal(n)
    order = np.argsort(-(x - 0.5 * w))
    edges = [(v, c) for v in held for c in ("x", "y")]
    for ranks, expected in (
        ([1], "consistent"),
        ([2], "consistent"),
        ([5], "consistent"),
        ([2, 3], "contradicted" if held == ["g"] else None),
        ([2, 3, 4], "below the level"),
        ([2, 3, 4, 5], "contradicted"),
    ):
        y = np.zeros(n)
        y[order[np.array(ranks) - 1]] = 1.0
        frame = pd.DataFrame({"x": x, "y": y, "w": w, "g": g})[["x", "y", *held]]
        t = _pair(check_graph_against_data(_graph(edges), frame), "x", "y")
        assert t.test in ("permutation", "randomization"), t.reason
        if expected == "below the level":
            assert cast(float, t.p_value) < 0.05, (ranks, t.p_value)
        elif expected is not None:
            assert t.state == expected, (ranks, t.p_value)


def test_a_small_group_in_clean_data_keeps_its_level():
    """A 35-row group of 1000 against normal noise, w held equal, 1000 correct graphs: about 0.05 below 0.05.

    Near the level the row of a small group with the largest residual often
    carries more than a fifth of T, and removing it pushes p above the level,
    although no row is wrong. With the one-row bound at a fifth, 13 of these
    1000 were contradicted (0.0176 of 20000 in the check's setting); at half,
    with data-entry errors sent to the ranks instead, 53; at three quarters
    (half of the score), the errors read by the rule's spread without their
    own row, 51.
    """
    graph = _graph([("w", "x"), ("w", "y")])
    ps = []
    for seed in range(1000):
        rng = np.random.default_rng([140, seed])
        n = 1000
        w = rng.standard_normal(n)
        x = np.where(np.arange(n) < 35, "q", "p")
        rng.shuffle(x)
        frame = pd.DataFrame({"x": x, "y": 0.5 * w + rng.standard_normal(n), "w": w})
        ps.append(_pair(check_graph_against_data(graph, frame), "x", "y").p_value)
    rejected = int(np.sum(np.array(ps) < 0.05))
    assert 30 <= rejected <= 75, rejected


def test_a_count_of_two_yes_no_numbers_that_one_row_carries_is_not_a_contradiction(monkeypatch):
    """Two 0/1 columns stored as numbers, a two-group text column held equal: 2 rows of 30 meet 5 events.

    The exact stratified count gives 0.0085, but each of the two meeting
    rows carries more than half of the statistic, and the count of the other
    rows gives 0.111: consistent. CONTROL: with the one-row rule off, the
    same statement reads contradicted on the count alone.
    """
    rng = np.random.default_rng([7, 0])
    n = 1000
    w = rng.integers(0, 2, n)
    x = np.zeros(n)
    x[rng.choice(n, 30, replace=False)] = 1.0
    y = np.zeros(n)
    y[np.flatnonzero(x == 1)[:2]] = 1.0
    y[rng.choice(np.flatnonzero(x == 0), 3, replace=False)] = 1.0
    frame = pd.DataFrame({"w": _text("w", w), "x": x, "y": y})
    graph = _graph([("w", "x"), ("w", "y")])
    t = _pair(check_graph_against_data(graph, frame), "x", "y")
    assert (t.test, t.state) == ("permutation", "consistent"), t.reason
    assert t.p_value == pytest.approx(0.111, abs=5e-4)
    monkeypatch.setattr(_gt, "_ONE_ROW", 1.01)
    t = _pair(check_graph_against_data(graph, frame), "x", "y")
    assert (t.test, t.state) == ("permutation", "contradicted")
    assert t.p_value == pytest.approx(0.0085, abs=5e-4)


def _lognormal_iqr():
    big = np.random.default_rng(99).lognormal(0, 2, 400000)
    return float(np.subtract(*np.quantile(big, [0.75, 0.25])))


def test_a_large_shift_against_a_heavy_tail_is_not_called_weak():
    """A 60-row group of 1000 raised by one IQR against lognormal(2) noise, w held equal, 20 seeds.

    The strength was the chi-square's on the raw number, near 0 under the
    heavy tail: 20 of 20 found, 17 of them with the remark of a weak link.
    The strength now comes from the rank scores the p-value tests: no remark.
    """
    iqr = _lognormal_iqr()
    for seed in range(20):
        rng = np.random.default_rng([135, seed])
        n = 1000
        w = rng.standard_normal(n)
        x = np.where(np.arange(n) < 60, "q", "p")
        rng.shuffle(x)
        y = 0.5 * w + rng.lognormal(0, 2, n) + iqr * (x == "q")
        t = _pair(
            check_graph_against_data(
                _graph([("w", "x"), ("w", "y")]), pd.DataFrame({"x": x, "y": y, "w": w})
            ),
            "x",
            "y",
        )
        assert t.state == "contradicted" and t.test in ("randomization", "rank_score"), t.p_value
        assert t.strength >= _gt.WEAK_LINK and "weak link" not in t.reason, t.strength


def test_a_small_shift_against_a_heavy_tail_is_found_by_its_ranks():
    """A 35-row group of 1000 raised by a quarter IQR against lognormal(2) noise, w held equal, 60 seeds.

    Ranking the residual of a least-squares fit, which the outliers drive,
    found 15 of these 60 (0.282 of 2000 in the check); the ranks of the
    residual of a robust (Huber) fit find 54.
    """
    iqr = _lognormal_iqr()
    found = 0
    for seed in range(60):
        rng = np.random.default_rng([136, seed])
        n = 1000
        w = rng.standard_normal(n)
        x = np.where(np.arange(n) < 35, "q", "p")
        rng.shuffle(x)
        y = 0.5 * w + rng.lognormal(0, 2, n) + 0.25 * iqr * (x == "q")
        t = _pair(
            check_graph_against_data(
                _graph([("w", "x"), ("w", "y")]), pd.DataFrame({"x": x, "y": y, "w": w})
            ),
            "x",
            "y",
        )
        found += t.state == "contradicted"
    assert found >= 40


# ---------------------------------------------------------------- joint relations, sharp steps, draws (seventh check)

_LEFT_OUT_PAIRS = (
    " In at least one statement the rows or the limit of rows times terms do not carry the products "
    "of these pairs beside the terms before them, or they pass the 100 columns, so their joint "
    "relation is not adjusted for there: {}."
)


def _cells_case(seed, n, size=0.3, kind="numbers"):
    """Two text columns of 6 and 5 groups held equal; both tested variables follow the same pattern of their 30 cells."""
    rng = np.random.default_rng([139, seed])
    g1, g2 = rng.integers(0, 6, n), rng.integers(0, 5, n)
    cell = g1 * 5 + g2
    pattern = np.random.default_rng(12345).standard_normal(30)
    x = np.linspace(-1, 1, 6)[g1] + np.linspace(0, 1, 5)[g2] + size * pattern[cell]
    y = np.linspace(1, -1, 6)[g1] + np.linspace(-0.5, 0.5, 5)[g2] + size * pattern[cell]
    if kind == "yes_no":
        x = (rng.random(n) < _logistic(-1.0 + 0.3 * x)).astype(float)
    else:
        x = x + rng.standard_normal(n)
    frame = pd.DataFrame(
        {"g1": _text("d", g1), "g2": _text("l", g2), "x": x, "y": y + rng.standard_normal(n)}
    )
    return frame, _graph([("g1", "x"), ("g2", "x"), ("g1", "y"), ("g2", "y")])


def test_text_columns_held_equal_are_adjusted_for_by_the_combinations_of_their_groups():
    """B1 of the seventh check: text columns held equal enter as one factor of the combinations of their groups.

    Two text columns of 6 and 5 groups, both tested variables following the
    same pattern of the 30 cells (SD 0.3 against noise 1), 3000 rows: the
    columns with no products (20 product columns, over the old cap of 19)
    read 0.9972 of these correct graphs as contradicted at 0.05 in 4000
    seeds, and a 0/1 column against a number 0.6617; by the combinations of
    the groups 0.0440 and 0.0470. Here 20 seeds each. Where the rows do not
    carry the 29 columns of the combinations (500 rows, 20 rows per column),
    the columns enter on their own with the products the rows carry, here
    none, and the first assumption says which pair is left out. Three text
    columns of two groups each, both numbers following the parity of their
    groups (a joint relation of all three, which no main term and no
    pairwise product holds), 1000 rows: with the products of the pairs only,
    13 of these 20 correct graphs read as contradicted; by the 8
    combinations at most 3. CONTROL: a real link between the numbers is
    found.
    """
    for kind in ("numbers", "yes_no"):
        contradicted = 0
        for seed in range(20):
            frame, graph = _cells_case(seed, 3000, kind=kind)
            r = check_graph_against_data(graph, frame)
            t = _pair(r, "x", "y")
            assert (t.test, t.adjustment, t.given) == ("gcm", "flexible", ["g1", "g2"]), t.reason
            contradicted += t.state == "contradicted"
            assert r.assumptions[0] == _FIRST_ASSUMPTION
        assert contradicted <= 3, (kind, contradicted)
    frame, graph = _cells_case(0, 500)
    r = check_graph_against_data(graph, frame)
    assert _pair(r, "x", "y").adjustment == "linear"
    assert r.assumptions[0] == _FIRST_ASSUMPTION + _LEFT_OUT_PAIRS.format("g1 and g2")
    frame, graph = _cells_case(1, 3000)
    linked = frame.assign(y=frame["y"] + 0.15 * frame["x"])
    assert _pair(check_graph_against_data(graph, linked), "x", "y").state == "contradicted"
    contradicted = 0
    graph = _graph([(f"g{i}", v) for i in range(3) for v in ("x", "y")])
    for seed in range(20):
        rng = np.random.default_rng([181, seed])
        g = [rng.integers(0, 2, 1000) for _ in range(3)]
        parity = 1.0 - 2.0 * ((g[0] + g[1] + g[2]) % 2)
        frame = pd.DataFrame(
            {
                **{f"g{i}": _text("t", g[i]) for i in range(3)},
                "x": 0.3 * g[0] + 0.3 * parity + rng.standard_normal(1000),
                "y": -0.2 * g[1] + 0.3 * parity + rng.standard_normal(1000),
            }
        )
        t = _pair(check_graph_against_data(graph, frame), "x", "y")
        assert (t.test, t.given) == ("gcm", ["g0", "g1", "g2"]), t.reason
        contradicted += t.state == "contradicted"
    assert contradicted <= 3, contradicted


def test_six_held_numbers_keep_the_products_of_every_pair():
    """B1 of the seventh check: past five held numbers the pairwise products were dropped whatever the rows.

    Six held numbers, both tested numbers following 0.2 w0 w1, 3000 rows:
    0.5300 of these correct graphs were contradicted at 0.05 without the
    products; with all 15 of them, here at most 3 of 20 seeds. On 500 rows
    the cubic terms are carried with 7 of the 15 products, and the first
    assumption names the 8 pairs left out.
    """
    names = [f"w{i}" for i in range(6)]
    graph = _graph([(w, v) for w in names for v in ("x", "y")])
    contradicted = 0
    for seed in range(20):
        rng = np.random.default_rng([149, seed])
        W = rng.standard_normal((3000, 6))
        f = 0.3 * W.sum(axis=1) + 0.2 * W[:, 0] * W[:, 1]
        frame = pd.DataFrame(
            {
                **{w: W[:, i] for i, w in enumerate(names)},
                "x": f + rng.standard_normal(3000),
                "y": f + rng.standard_normal(3000),
            }
        )
        r = check_graph_against_data(graph, frame)
        t = _pair(r, "x", "y")
        assert (t.test, t.adjustment) == ("gcm", "flexible") and r.assumptions[
            0
        ] == _FIRST_ASSUMPTION
        contradicted += t.state == "contradicted"
    assert contradicted <= 3, contradicted
    r = check_graph_against_data(graph, frame.iloc[:500])
    assert _pair(r, "x", "y").adjustment == "cubic"
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    assert r.assumptions[0] == _FIRST_ASSUMPTION + _LEFT_OUT_PAIRS.format(
        "; ".join(f"{a} and {b}" for a, b in pairs[7:])
    )


def test_a_sharp_step_between_the_quantile_steps_does_not_grow_into_a_contradiction():
    """B2 of the seventh check: a jump at w > 1.0 that both tested variables follow, 10000 rows.

    Both rise by 1.5 SD where w passes 1.0, which falls between the quantile
    steps; what the steps miss of the jump multiplies on both sides, and
    0.5655 of these correct graphs read as contradicted at 0.05 at 10000
    rows (0.1927 at 1000, 0.1820 at 30000). The step that best separates
    each tested variable lands on the jump; here at most 3 of 20 seeds. The
    same for a group whose share jumps at a cut drawn anywhere in [-1.5, 1.5]
    (3000 rows). CONTROL: a real link is found.
    """
    graph = _graph([("w", "x"), ("w", "y")])
    for kind in ("numbers", "group"):
        contradicted = 0
        for seed in range(20):
            rng = np.random.default_rng([151, seed])
            n = 10000 if kind == "numbers" else 3000
            w = rng.standard_normal(n)
            jump = (w > (1.0 if kind == "numbers" else rng.uniform(-1.5, 1.5))).astype(float)
            y = 1.5 * jump - 0.3 * w + rng.standard_normal(n)
            if kind == "numbers":
                x = 1.5 * jump + 0.5 * w + rng.standard_normal(n)
            else:
                x = np.where(rng.random(n) < 0.15 + 0.25 * jump, "hi", "lo")
            frame = pd.DataFrame({"x": x, "y": y, "w": w})
            t = _pair(check_graph_against_data(graph, frame), "x", "y")
            assert t.test in ("gcm", "group_score", "rank_score"), t.reason
            contradicted += t.state == "contradicted"
        assert contradicted <= 3, (kind, contradicted)
        if kind == "numbers":
            linked = frame.assign(y=frame["y"] + 0.05 * frame["x"])
            assert _pair(check_graph_against_data(graph, linked), "x", "y").state == "contradicted"


def test_a_data_chosen_step_is_not_placed_by_one_extreme_value():
    """The cut for a number is read from the ranks of its residual, so one 100 SD error does not choose it.

    The number jumps by 1 SD where w passes 0.7, between two quantile steps,
    and one value at the largest w is 100 SDs off. On the raw residual the
    error picks a cut that leaves it among the 20 rows at the top, and the
    step then moves those rows by 5 SD each; on what the smooth terms (w,
    its square and cube) leave of the number's rank scores the cut lands on
    the jump, within the 20 rows a step must keep on each side, in each of
    20 seeds.
    """
    for seed in range(20):
        rng = np.random.default_rng([157, seed])
        n = 1000
        w = rng.standard_normal(n)
        y = 0.5 * w + 1.0 * (w > 0.7) + rng.standard_normal(n)
        y[int(np.argmax(w))] += 100.0
        smooth = _gt._basis(np.column_stack([np.ones(n), _gt._spread_terms(w[:, None])]))
        scores = _gt._rank_scores(y)
        found = _gt._best_cut(w, (scores - smooth @ (smooth.T @ scores))[:, None])
        assert found is not None
        assert abs(found[1] - int((w <= 0.7).sum())) < 20, (seed, found)


def test_a_yes_no_variable_with_few_rows_of_its_rarer_value_places_no_step(monkeypatch):
    """A cut fitted to a handful of events would take them into a step of their own: such a side chooses none.

    Per tested variable: a 0/1 column with 12 ones places no cut, one with 60
    does, and a number always does; the other side is a number. The sides
    handed to ``_with_steps`` are recorded.
    """
    seen: List[int] = []
    choose = _gt._with_steps

    def record(Q, held, sides, room, smooth=None, rows_room=0, bounded=None):
        seen.append(len(sides))
        return choose(Q, held, sides, room, smooth, rows_room, bounded)

    monkeypatch.setattr(_gt, "_with_steps", record)
    rng = np.random.default_rng(191)
    n = 1000
    w = rng.standard_normal(n)
    y = 0.5 * w + rng.standard_normal(n)
    graph = _graph([("w", "x"), ("w", "y")])
    for ones, sides in ((12, 1), (60, 2)):
        x = np.zeros(n)
        x[rng.choice(n, size=ones, replace=False)] = 1.0
        seen.clear()
        t = _pair(check_graph_against_data(graph, pd.DataFrame({"x": x, "y": y, "w": w})), "x", "y")
        assert t.adjustment == "flexible" and seen == [sides], (ones, seen)


def test_a_data_chosen_step_does_not_hide_an_error_from_the_rules_on_few_rows():
    """The rules on few carrying rows read the adjustment before its data-chosen steps.

    A data-chosen cut can fall next to a quantile step, and the rows between
    them then get a column of their own; an error among them is taken into
    that column. Here the extra column holds only the row of one 15 SD error
    in a number tested against a 5% 0/1 column, w held equal: read with the
    column, the error leaves no residual and the chi-square is read; read
    before it, the outlier rule sends the statement to the drawn values.
    """
    rng = np.random.default_rng(193)
    n = 1000
    w = rng.standard_normal(n)
    x = (rng.random(n) < 0.05).astype(float)
    y = 0.5 * w + rng.standard_normal(n)
    row = int(np.flatnonzero(x == 0)[0])
    y[row] += 15.0
    terms, _ = _gt._adjustment(w[:, None])
    base = _gt._basis(np.column_stack([np.ones(n), terms]))
    band = np.zeros(n)
    band[row] = 1.0
    band = band - base @ (base.T @ band)
    Q = np.column_stack([base, band / np.linalg.norm(band)])
    smooth = _gt._basis(np.column_stack([np.ones(n), _gt._spread_terms(w[:, None])]))
    t = IndependenceTest(x="x", y="y", given=["w"], state="not_tested")
    _gt._covariance_measure(t, x, y, Q, n, None, 0.05, 1, base.shape[1], smooth)
    assert t.test == "randomization", t.test
    # CONTROL: read with the extra column, the rule finds nothing.
    assert not _gt._outlying(y - Q @ (Q.T @ y), Q, smooth)


def test_two_numbers_with_one_data_entry_error_or_a_heavy_tail_keep_their_link():
    """M2 of the seventh check: two numbers that few rows carry enter by the normal scores of their Huber residuals.

    A link of 0.1 between two numbers, w held equal, 1000 rows, one value of
    x 100 SDs off: the chi-square on the numbers found it in 0.038 of 2000
    draws, a rank analysis of covariance in 0.869; two lognormal(1.5)
    numbers whose logs correlate by 0.15: 0.202 against 0.989. Now 0.873 and
    0.996; here at least 14 and 18 of 20 seeds. CONTROL: without the link
    the error makes no contradiction (at most 3 of 20).
    """
    graph = _graph([("w", "x"), ("w", "y")])
    found = {"error": 0, "lognormal": 0, "no link": 0}
    for seed in range(20):
        rng = np.random.default_rng([163, seed])
        n = 1000
        w = rng.standard_normal(n)
        ex = rng.standard_normal(n)
        x = 0.5 * w + ex
        x[rng.integers(n)] += 100.0
        noise = rng.standard_normal(n)
        z1 = rng.standard_normal(n)
        z2 = 0.15 * z1 + math.sqrt(1 - 0.15**2) * rng.standard_normal(n)
        for name, frame in (
            ("error", pd.DataFrame({"x": x, "y": -0.5 * w + 0.1 * ex + noise, "w": w})),
            ("no link", pd.DataFrame({"x": x, "y": -0.5 * w + noise, "w": w})),
            (
                "lognormal",
                pd.DataFrame(
                    {"x": 0.5 * w + np.exp(1.5 * z1), "y": -0.5 * w + np.exp(1.5 * z2), "w": w}
                ),
            ),
        ):
            t = _pair(check_graph_against_data(graph, frame), "x", "y")
            assert t.test == "gcm", (name, t.reason)
            found[name] += t.state == "contradicted"
    assert found["error"] >= 14 and found["lognormal"] >= 18 and found["no link"] <= 3, found


def test_a_data_entry_error_does_not_hide_from_the_outlier_rule():
    """M3 of the seventh check: each row's spread is fitted without that row.

    With the row's own squared residual in the fit, an error inflated the
    spread it was divided by: one 7 SD error at 300 rows, w held equal, was
    found in 0.156 of 1000 draws, and read by the chi-square in a 30-row
    group it made 0.0041 of correct graphs contradicted below 0.001. Now
    0.963 of them are found; here at least 45 of 50. CONTROL: clean normal
    noise with 10 groups of 10 rows held equal, where a spread fitted from
    the other 9 rows of a group is noisy, crossed the bound at its chance of
    1/1000 in 6 of these 300 draws (0.027 of 1000; 0.109 against the normal
    bound); at the chance of 1/20 since the eighth check in 57, here at most
    70 (such data then take the ranks). There a 7 SD error is found in 49
    of 50 (31 at 1/1000), here at least 40: the t bound's degrees of freedom
    are at least 30, where the 9 rows alone give 9 and found 0.017 at
    1/1000.
    """
    found = 0
    for seed in range(50):
        rng = np.random.default_rng([167, seed])
        n = 300
        w = rng.standard_normal(n)
        terms, _ = _gt._adjustment(w[:, None])
        Q = _gt._basis(np.column_stack([np.ones(n), terms]))
        S = _gt._basis(np.column_stack([np.ones(n), _gt._spread_terms(w[:, None])]))
        x = rng.standard_normal(n)
        x[int(rng.integers(n))] += 7.0
        found += _gt._outlying(x - Q @ (Q.T @ x), Q, S)
    assert found >= 45, found
    crossed = 0
    for seed in range(300):
        rng = np.random.default_rng([173, seed])
        codes = rng.permutation(np.arange(100) % 10)
        Q = _gt._basis(np.column_stack([np.ones(100), _gt._indicators(codes, 10)]))
        x = rng.standard_normal(100)
        crossed += _gt._outlying(x - Q @ (Q.T @ x), Q, Q)
    assert crossed <= 70, crossed
    found = 0
    for seed in range(50):
        rng = np.random.default_rng([197, seed])
        codes = rng.permutation(np.arange(100) % 10)
        Q = _gt._basis(np.column_stack([np.ones(100), _gt._indicators(codes, 10)]))
        x = rng.standard_normal(100)
        x[int(rng.integers(100))] += 7.0
        found += _gt._outlying(x - Q @ (Q.T @ x), Q, Q)
    assert found >= 40, found


def test_the_draws_are_seeded_from_the_data():
    """M4 of the seventh check: a fixed seed gave data sets with alike margins nearly the same draws.

    Their Monte Carlo error then did not average out: text against text,
    nothing held equal, read 0.0018 of correct graphs as contradicted below
    0.001 in 20000 seeds. The seed now comes from the observed statistic: the
    same data give the same draws and p-value, other data other draws.
    """
    seen = []

    def draw(rng, size):
        values = rng.random(size)
        seen.append(float(values[0]))
        return values

    observed = [0.9990 + 0.00001 * k for k in range(30)]
    ps = [_gt._rearranged(draw, v, 0.05, 1, 1000) for v in observed]
    firsts = seen[:: len(seen) // len(observed)] if len(seen) == len(observed) else None
    assert len(set(seen)) == len(seen), "every data set draws its own numbers"
    seen.clear()
    again = [_gt._rearranged(draw, v, 0.05, 1, 1000) for v in observed]
    assert again == ps, "the same data give the same p-value"
    assert firsts is None or len(set(firsts)) == len(firsts)
    # A last-bit difference of the arithmetic leaves the draws as they are.
    assert _gt._seed(0.5, 7) == _gt._seed(math.nextafter(0.5, 1.0), 7)
    assert _gt._seed(0.5, 7) != _gt._seed(0.5, 8)


def test_the_covariance_sentence_appears_only_where_a_statement_took_the_covariance_measure():
    """Minor 6 of the seventh check: two yes/no columns with only text held equal take the exact count.

    The sentence on the covariance measure then describes no statement and is
    not written; the limits name the exact count. CONTROL: a number in place
    of one of them takes the covariance measure, and the sentence is there.
    """
    rng = np.random.default_rng(179)
    n = 2000
    g = rng.choice(3, size=n)
    frame = pd.DataFrame(
        {
            "g": _text("g", g),
            "x": (rng.random(n) < 0.2 + 0.1 * g).astype(float),
            "y": (rng.random(n) < 0.3 + 0.1 * g).astype(float),
        }
    )
    graph = _graph([("g", "x"), ("g", "y")])
    r = check_graph_against_data(graph, frame)
    assert _pair(r, "x", "y").test == "permutation"
    assert r.assumptions[4:] == [_TEXT_ASSUMPTION, _LIMIT_ASSUMPTION]
    r = check_graph_against_data(graph, frame.assign(y=rng.standard_normal(n) + 0.3 * g))
    assert _pair(r, "x", "y").test == "gcm"
    assert r.assumptions[4:] == [_TEXT_ASSUMPTION, _NUMBERS_ASSUMPTION, _LIMIT_ASSUMPTION]


# ---------------------------------------------------------------- E-value


# ---------------------------------------------------------------- terms the rows carry (eighth check)

_UNCOMBINED = (
    " In at least one statement the rows or the limit of rows times terms do not carry the "
    "combinations of the groups of these text columns held equal beside each number with its "
    "square and its cube, or there are more than 400 of them, so what three or more of them do "
    "together is not adjusted for there: {}."
)
_UNVALUED = (
    " In at least one statement the rows or the limit of rows times terms do not carry a step at "
    "each value of these numbers beside the other terms, so a pattern over their values is "
    "followed there only by their square and cube and, where the rows and that limit leave room, "
    "by steps at their quantiles and the step chosen from the data for each tested variable: {}."
)
_BOUNDED = (
    " In the statements of these pairs the rows carry more terms than 400000000 rows times terms "
    "allow, so fewer are used there (fewer steps, no combinations or a simpler level), and what "
    "they miss of a curve, step or joint relation that both tested variables follow can read as a "
    "contradiction there: {}."
)


def _held_graph(held):
    """Every held variable a cause of x and y and of the held variables after it: x independent of y given them is the only statement."""
    edges = [(a, b) for i, a in enumerate(held) for b in held[i + 1 :]]
    return _graph(edges + [(h, v) for h in held for v in ("x", "y")])


def _held_level(seed, n, values, both=True, others=0):
    """A held number of ``values`` values (a fixed pattern of SD 0.3 over them) that both tested numbers follow, or only x."""
    rng = np.random.default_rng([197, seed, values])
    pattern = 0.3 * np.random.default_rng(777).standard_normal(values)
    level = rng.integers(0, values, n)
    W = rng.standard_normal((n, others))
    f = pattern[level] + 0.2 * W.sum(axis=1)
    frame = pd.DataFrame(
        {
            "level": level.astype(float),
            **{f"w{i}": W[:, i] for i in range(others)},
            "x": f + 0.3 * level + rng.standard_normal(n),
            "y": (f if both else 0.2 * W.sum(axis=1)) - 0.2 * level + rng.standard_normal(n),
        }
    )
    return frame, _held_graph(["level", *[f"w{i}" for i in range(others)]])


def test_a_held_number_of_few_values_is_followed_at_each_of_its_values():
    """B1 of the eighth check: a held number of 5 to 10 values got no steps, only its square and cube.

    Both tested numbers follow a fixed pattern over the ten values of a held
    level: 0.5370 of these correct graphs read as contradicted at 0.05 at
    3000 rows in the check (0.9740 at 10000). The number now enters with a
    step at each value between its lowest and highest, which with itself
    follows every pattern over its values: here at most 3 of 20 seeds. Its
    terms span each value's 0/1 column at the flexible level and, beside
    five other held numbers on 1000 rows, at the cubic one; where the rows
    do not carry them, it takes its square and cube (one number and a
    20-group text on 460 rows). CONTROL: a real link is found, and with only
    x following the pattern nothing changes the level.
    """
    contradicted = 0
    for seed in range(20):
        frame, graph = _held_level(seed, 3000, 10)
        t = _pair(check_graph_against_data(graph, frame), "x", "y")
        assert (t.test, t.adjustment) == ("gcm", "flexible"), t.reason
        contradicted += t.state == "contradicted"
    assert contradicted <= 3, contradicted
    linked = frame.assign(y=frame["y"] + 0.1 * frame["x"])
    assert _pair(check_graph_against_data(graph, linked), "x", "y").state == "contradicted"

    def spans_each_value(terms, level):
        Q = _gt._basis(np.column_stack([np.ones(len(level)), terms]))
        values = (level[:, None] == np.unique(level)[None, :]).astype(float)
        return float(np.abs(values - Q @ (Q.T @ values)).max()) < 1e-8

    rng = np.random.default_rng(199)
    for n, others, level_name in ((3000, 0, "flexible"), (1000, 5, "cubic")):
        level = rng.integers(0, 7, n).astype(float)
        saturated: List[int] = []
        Z = np.column_stack([level, rng.standard_normal((n, others))])
        terms, got = _gt._adjustment(Z, (), None, None, saturated)
        assert got == level_name and spans_each_value(terms, level) and 0 in saturated, got
        smooth = _gt._spread_terms(Z, (), [0])
        assert spans_each_value(smooth, level)
    # 460 rows, a 20-group text beside it: 1 + 5 steps + 19 = 25 terms need 500 rows; the square
    # and cube (22 terms) fit, and the number is no longer followed at each value.
    level = rng.integers(0, 7, 460).astype(float)
    saturated = []
    terms, got = _gt._adjustment(
        level[:, None], [_gt._indicators(np.arange(460) % 20, 20)], None, None, saturated
    )
    assert (got, terms.shape[1], saturated) == ("cubic", 22, [])


def test_three_or_more_text_columns_held_equal_enter_by_their_combinations():
    """B2 of the eighth check: three held text columns beyond 100 combinations, or beside a held number, entered additively.

    Three text columns of 5 groups (125 combinations), both tested numbers
    following a fixed effect of each combination (SD 0.3): 0.6112 of these
    correct graphs read as contradicted at 0.05 at 3000 rows in the check,
    with the combinations capped at 100; three of 3 groups beside a held
    number, 0.5190 at 10000 rows, as no combination was formed beside a
    number. Now the combinations enter where the rows carry them beside the
    numbers' terms (10 rows per combination for three or more text columns,
    at most 400): here at most 3 of 20 seeds each. Where they do not (64
    combinations on 600 rows, or the limit of rows times terms lowered), the
    first assumption names the text columns.
    """

    def case(seed, n, groups, number):
        rng = np.random.default_rng([211, seed, groups])
        g = [rng.integers(0, groups, n) for _ in range(3)]
        cell = (g[0] * groups + g[1]) * groups + g[2]
        effect = 0.3 * np.random.default_rng(4242).standard_normal(groups**3)
        frame = {f"g{i}": _text("t", g[i]) for i in range(3)}
        base = 0.5 * g[0] - 0.3 * g[1] + 0.2 * g[2]
        if number:
            frame["w"] = rng.standard_normal(n)
            base = base + 0.5 * frame["w"]
        frame["x"] = base + effect[cell] + rng.standard_normal(n)
        frame["y"] = -base + effect[cell] + rng.standard_normal(n)
        held = [f"g{i}" for i in range(3)] + (["w"] if number else [])
        return pd.DataFrame(frame), _held_graph(held)

    for n, groups, number in ((3000, 5, False), (10000, 3, True)):
        contradicted = 0
        for seed in range(20):
            frame, graph = case(seed, n, groups, number)
            r = check_graph_against_data(graph, frame)
            t = _pair(r, "x", "y")
            assert t.test == "gcm" and r.assumptions[0] == _FIRST_ASSUMPTION, t.reason
            contradicted += t.state == "contradicted"
        assert contradicted <= 3, (groups, number, contradicted)
    frame, graph = case(0, 600, 4, False)
    r = check_graph_against_data(graph, frame)
    assert r.assumptions[0] == (
        _FIRST_ASSUMPTION + _LEFT_OUT_PAIRS.format("g1 and g2") + _UNCOMBINED.format("g0, g1, g2")
    )


def test_combinations_of_text_held_equal_stay_within_rows_times_terms(monkeypatch):
    """The combinations count in the limit of rows times terms, and where it keeps them out, that is said.

    100 combinations took 4778 MB at 1e6 rows in the eighth check; 400 would
    take about four times as much. With the limit lowered to 3000 rows times
    50 terms, 3000 rows of 125 combinations do not enter by them: the first
    assumption names the text columns, the pair of the two whose product the
    limit left out, and the statement the limit cut short. CONTROL: two text
    columns of 25 combinations fit, and nothing is said.
    """
    monkeypatch.setattr(_gt, "_ROW_TERMS", 3000 * 50)
    rng = np.random.default_rng(223)
    n = 3000
    g = {f"g{i}": _text("t", rng.integers(0, 5, n)) for i in range(3)}
    frame = pd.DataFrame({**g, "x": rng.standard_normal(n), "y": rng.standard_normal(n)})
    graph = _graph([(h, v) for h in g for v in ("x", "y")])
    r = check_graph_against_data(graph, frame)
    lowered = (
        _FIRST_ASSUMPTION
        + _LEFT_OUT_PAIRS.format("g1 and g2")
        + _UNCOMBINED.format("g0, g1, g2")
        + _BOUNDED.format("x and y")
    )
    assert r.assumptions[0] == lowered.replace("400000000", "150000")
    two = _graph([(h, v) for h in ("g0", "g1") for v in ("x", "y")])
    r = check_graph_against_data(two, frame.drop(columns="g2"))
    assert r.assumptions[0] == _FIRST_ASSUMPTION.replace("400000000", "150000")


def test_the_cubic_level_keeps_its_terms_and_gains_the_data_chosen_steps():
    """B3 of the eighth check: the cubic level took no data-chosen step, and fell to linear where no product fit.

    Six held numbers on 1000 rows (the cubic level), both tested numbers
    following a jump of 1 SD of w0 at a cut drawn in [-1, 1]: 0.4083 of these
    correct graphs read as contradicted at 0.05 in the check; with the
    data-chosen steps at the cubic level, here at most 3 of 20 seeds. One
    held number and a 20-group text on 700 rows, both following 0.3 (w^2 -
    1): the square and cube fit but no product, and the adjustment fell to
    linear, 0.9665 contradicted; now cubic, at most 3 of 20, and the pair
    left out is said.
    """
    names = [f"w{i}" for i in range(6)]
    graph = _held_graph(names)
    contradicted = 0
    for seed in range(20):
        rng = np.random.default_rng([227, seed])
        W = rng.standard_normal((1000, 6))
        jump = (W[:, 0] > rng.uniform(-1.0, 1.0)).astype(float)
        frame = pd.DataFrame(
            {
                **{w: W[:, i] for i, w in enumerate(names)},
                "x": jump - 0.2 * W.sum(axis=1) + rng.standard_normal(1000),
                "y": jump + 0.2 * W.sum(axis=1) + rng.standard_normal(1000),
            }
        )
        t = _pair(check_graph_against_data(graph, frame), "x", "y")
        assert (t.test, t.adjustment) == ("gcm", "cubic"), t.reason
        contradicted += t.state == "contradicted"
    assert contradicted <= 3, contradicted
    graph = _held_graph(["w", "g"])
    contradicted = 0
    for seed in range(20):
        rng = np.random.default_rng([229, seed])
        n = 700
        w, g = rng.standard_normal(n), rng.integers(0, 20, n)
        f = 0.3 * (w * w - 1.0)
        frame = pd.DataFrame(
            {
                "w": w,
                "g": np.char.add("r", np.char.zfill(g.astype(str), 2)),
                "x": f + 0.3 * w + 0.1 * g + rng.standard_normal(n),
                "y": f - 0.2 * w + rng.standard_normal(n),
            }
        )
        r = check_graph_against_data(graph, frame)
        t = _pair(r, "x", "y")
        assert (t.test, t.adjustment) == ("gcm", "cubic"), t.reason
        contradicted += t.state == "contradicted"
    assert contradicted <= 3, contradicted
    assert r.assumptions[0] == _FIRST_ASSUMPTION + _LEFT_OUT_PAIRS.format("w and g")


def test_one_error_inside_the_old_outlier_bound_takes_the_ranks(monkeypatch):
    """M2 of the eighth check: one error just inside the outlier bound, on the rare side, was read by the chi-square.

    One value 4.5 SDs high in a 60-row group of 1000, w held equal. At the
    bound's old chance of 1/1000 (4.89 robust SDs) it stays inside, and the
    group score's chi-square reads it; errors of 4 to 6 SDs on the rare side
    read 0.0659 to 0.0678 of correct graphs as contradicted at 0.05 and
    0.0154 to 0.0164 at 0.01 in the check. At the chance of 1/20 (4.06 robust
    SDs) the outlier rule flags it, and the number enters by its ranks
    without that row: the groups are drawn. CONTROL: with the old chance the
    chi-square is read.
    """
    graph = _graph([("w", "x"), ("w", "y")])
    for seed in (1, 4):
        rng = np.random.default_rng([233, seed])
        n = 1000
        w = rng.standard_normal(n)
        label = np.array(["p"] * (n - 60) + ["q"] * 60)
        rng.shuffle(label)
        y = 0.5 * w + rng.standard_normal(n)
        y[np.flatnonzero(label == "q")[0]] += 4.5
        frame = pd.DataFrame({"x": label, "y": y, "w": w})
        t = _pair(check_graph_against_data(graph, frame), "x", "y")
        assert (t.test, t.state) == ("randomization", "consistent"), (seed, t.test)
        with monkeypatch.context() as m:
            m.setattr(_gt, "_OUTLIER", 0.001)
            t = _pair(check_graph_against_data(graph, frame), "x", "y")
        assert t.test == "group_score", (seed, t.test)


# ---------------------------------------------------------------- terms the rows carry (ninth check)


def _spans_each_value(terms, level):
    """Whether the basis of [1, terms] holds the 0/1 column of each value of ``level``."""
    Q = _gt._basis(np.column_stack([np.ones(len(level)), terms]))
    values = (level[:, None] == np.unique(level)[None, :]).astype(float)
    return float(np.abs(values - Q @ (Q.T @ values)).max()) < 1e-8


def test_text_combinations_leave_room_for_the_terms_of_each_held_number():
    """B1 of the ninth check: the combinations of held text columns took the rows a held number's square and cube need.

    Two text columns of 10 groups and one held number on 2000 rows, both
    tested numbers following 0.2 (w^2 - 1): the 99 combinations and the
    number's three terms need 2040 rows, so every held number entered
    linearly, and 0.878 of these correct graphs read as contradicted at 0.05
    in the check. The combinations now form only where the rows carry them
    beside each number's terms; here the text columns enter by their groups,
    the number by its cubic terms, and at most 3 of 20 seeds read as
    contradicted. The pair of text columns whose product the rows do not
    carry is named.

    F2 of the tenth check: counted by its steps at each value, a held number
    of 10 values kept the combinations out until 99 + 9 terms fitted (2160
    rows), and the joint relation of the two text columns was left out in
    their place; beside an age of 36 values on 2500 rows, both tested
    numbers following a cell effect of SD 0.3, 0.93 of correct graphs read
    as contradicted at 0.05 in the check. Now each number counts by its
    square and cube: on 2030 rows the text columns enter by their groups
    and the number by its values, on 2100 rows by their combinations and
    the number by its cubic terms (named: its 9 value columns do not fit
    beside them), on 2200 rows by their combinations and the number by its
    values. With the age of 36 values at most 3 of 20 seeds read as
    contradicted, and the age is named.
    """
    graph = _held_graph(["g0", "g1", "w"])
    contradicted = 0
    for seed in range(20):
        rng = np.random.default_rng([301, seed])
        n = 2000
        g = [rng.integers(0, 10, n) for _ in range(2)]
        w = rng.standard_normal(n)
        f = 0.2 * (w * w - 1.0)
        frame = pd.DataFrame(
            {
                "g0": _text("t", g[0]),
                "g1": _text("t", g[1]),
                "w": w,
                "x": f + 0.02 * g[0] + 0.04 * g[1] + 0.3 * w + rng.standard_normal(n),
                "y": f - 0.015 * g[0] - 0.03 * g[1] - 0.2 * w + rng.standard_normal(n),
            }
        )
        r = check_graph_against_data(graph, frame)
        t = _pair(r, "x", "y")
        assert (t.test, t.adjustment) == ("gcm", "cubic"), t.reason
        contradicted += t.state == "contradicted"
    assert contradicted <= 3, contradicted
    assert r.assumptions[0] == _FIRST_ASSUMPTION + _LEFT_OUT_PAIRS.format("g0 and g1")
    seen: List[np.ndarray] = []
    measure = _gt._covariance_measure

    def record(t, x, y, Q, *rest):
        seen.append(Q)
        return measure(t, x, y, Q, *rest)

    for n, combined, valued in ((2030, False, True), (2100, True, False), (2200, True, True)):
        rng = np.random.default_rng([303, n])
        level = rng.integers(0, 10, n).astype(float)
        frame = pd.DataFrame(
            {
                "g0": _text("t", rng.integers(0, 10, n)),
                "g1": _text("t", rng.integers(0, 10, n)),
                "w": level,
                "x": rng.standard_normal(n),
                "y": rng.standard_normal(n),
            }
        )
        seen.clear()
        with pytest.MonkeyPatch.context() as m:
            m.setattr(_gt, "_covariance_measure", record)
            r = check_graph_against_data(graph, frame)
        cells = (frame["g0"] + frame["g1"]).to_numpy()
        combinations = (cells[:, None] == np.unique(cells)[None, :]).astype(float)
        (Q,) = seen
        assert _spans_each_value(Q, level) == valued and _pair(r, "x", "y").adjustment == "cubic"
        spanned = float(np.abs(combinations - Q @ (Q.T @ combinations)).max()) < 1e-8
        assert spanned == combined, n
        assert (_UNVALUED.format("w") in r.assumptions[0]) == (not valued), n
    cell = np.random.default_rng(4242).standard_normal(100)
    contradicted = 0
    for seed in range(20):
        rng = np.random.default_rng([305, seed])
        n = 2500
        g = [rng.integers(0, 10, n) for _ in range(2)]
        age = rng.integers(0, 36, n)
        z = (age - 17.5) / 10.4
        shared = 0.3 * cell[g[0] * 10 + g[1]] + 0.2 * z * z
        frame = pd.DataFrame(
            {
                "g0": _text("t", g[0]),
                "g1": _text("t", g[1]),
                "w": 25.0 + age,
                "x": shared + 0.04 * g[0] + 0.3 * z + rng.standard_normal(n),
                "y": shared + 0.05 * g[1] - 0.2 * z + rng.standard_normal(n),
            }
        )
        r = check_graph_against_data(graph, frame)
        t = _pair(r, "x", "y")
        assert t.test == "gcm" and _UNVALUED.format("w") in r.assumptions[0], t.reason
        contradicted += t.state == "contradicted"
    assert contradicted <= 3, contradicted


def test_a_held_number_of_up_to_40_values_is_followed_at_each_of_its_values():
    """M-K of the ninth check: a held number of 11 to 40 values got steps at its quantiles, which miss a pattern over its values.

    Both tested numbers follow a fixed pattern over the values of a held
    number: with 20 values on 1000 rows 0.093 of these correct graphs read
    as contradicted at 0.05 in the check, with 30 values on 10000 rows 0.56.
    Such a number now enters by its values where the rows carry them: 20
    values of SD 0.5 on 3000 rows, at most 3 of 20 seeds. Its terms span each
    value's 0/1 column at the flexible level, beside its value steps the data
    choose no step for it, and where the rows do not carry them (40 values on
    600 rows) it keeps its square, cube and quantile steps, and is named.
    """
    graph = _held_graph(["w"])
    contradicted = 0
    for seed in range(20):
        rng = np.random.default_rng([303, seed, 20])
        n = 3000
        pattern = 0.5 * np.random.default_rng(777).standard_normal(20)
        level = rng.integers(0, 20, n)
        frame = pd.DataFrame(
            {
                "w": level.astype(float),
                "x": pattern[level] + 0.03 * level + rng.standard_normal(n),
                "y": pattern[level] - 0.02 * level + rng.standard_normal(n),
            }
        )
        t = _pair(check_graph_against_data(graph, frame), "x", "y")
        assert (t.test, t.adjustment) == ("gcm", "flexible"), t.reason
        contradicted += t.state == "contradicted"
    assert contradicted <= 3, contradicted
    rng = np.random.default_rng(307)
    for values, n in ((12, 300), (20, 1000), (40, 1000)):
        level = rng.integers(0, values, n).astype(float)
        saturated: List[int] = []
        unvalued: List[int] = []
        terms, got = _gt._adjustment(level[:, None], (), None, None, saturated, unvalued)
        assert (got, saturated, unvalued) == ("flexible", [0], []), (values, got)
        assert _spans_each_value(terms, level) and terms.shape[1] == values - 1
    level = rng.integers(0, 40, 600).astype(float)
    saturated, unvalued = [], []
    terms, got = _gt._adjustment(level[:, None], (), None, None, saturated, unvalued)
    assert (got, saturated, unvalued, terms.shape[1]) == ("flexible", [], [0], 12)
    frame = pd.DataFrame({"w": level, "x": rng.standard_normal(600), "y": rng.standard_normal(600)})
    r = check_graph_against_data(graph, frame)
    assert r.assumptions[0] == _FIRST_ASSUMPTION + _UNVALUED.format("w")


def test_value_steps_go_number_by_number_and_the_numbers_left_without_are_named():
    """M-few of the ninth check: at the cubic level every held number of few values got its value steps, or none did.

    Six held numbers of 10 values on 600 rows carry the value steps of two of
    them beside the square and cube of the other four, not of all six; with
    none, two tested numbers following a pattern of SD 0.5 over the values
    of the first read as contradicted in 20 of 20 seeds at e6fd7c89. The
    steps now go number by number, the fewest values first, then in the
    order held: here the first two, and at most 3 of 20 seeds read as
    contradicted. The four left with their square and cube are named. A
    number of 6 values among them takes its steps first.
    """
    names = [f"w{i}" for i in range(6)]
    graph = _held_graph(names)
    contradicted = 0
    for seed in range(20):
        rng = np.random.default_rng([307, seed])
        n = 600
        levels = rng.integers(0, 10, (n, 6))
        pattern = 0.5 * np.random.default_rng(777).standard_normal(10)
        f = pattern[levels[:, 0]] + 0.1 * levels.sum(axis=1)
        frame = pd.DataFrame(
            {
                **{w: levels[:, i].astype(float) for i, w in enumerate(names)},
                "x": f + rng.standard_normal(n),
                "y": f + rng.standard_normal(n),
            }
        )
        r = check_graph_against_data(graph, frame)
        t = _pair(r, "x", "y")
        assert (t.test, t.adjustment) == ("gcm", "cubic"), t.reason
        contradicted += t.state == "contradicted"
    assert contradicted <= 3, contradicted
    pairs = "; ".join(f"w{a} and w{b}" for a in range(6) for b in range(a + 1, 6))
    assert r.assumptions[0] == (
        _FIRST_ASSUMPTION + _LEFT_OUT_PAIRS.format(pairs) + _UNVALUED.format("w2, w3, w4, w5")
    )
    Z = frame[names].to_numpy()
    for six, expected in ((None, [0, 1]), (3, [0, 3])):
        if six is not None:
            Z = Z.copy()
            Z[:, six] = np.minimum(Z[:, six], 5.0)
        saturated: List[int] = []
        unvalued: List[int] = []
        terms, got = _gt._adjustment(Z, (), None, None, saturated, unvalued)
        assert (got, sorted(saturated), terms.shape[1]) == ("cubic", expected, 30)
        assert sorted(unvalued) == [j for j in range(6) if j not in expected]
        assert all(_spans_each_value(terms, Z[:, j]) for j in expected)


def test_three_text_columns_enter_by_their_combinations_at_ten_rows_each():
    """The r8 B2 remainder: three held text columns whose combinations the rows did not carry at 20 rows per column.

    Three text columns of 4 groups on 1000 rows: the 63 combination columns
    needed 1260 rows, so the columns entered by their groups and pairwise
    products, and both tested numbers following a fixed effect of each
    combination (SD 0.3) read 0.30 of these correct graphs as contradicted
    at 0.05 in the ninth check (SD 0.5 here: 20 of 20 seeds at e6fd7c89).
    Their combinations now take 10 rows per column, and at most 3 of 20
    seeds read as contradicted. Two text columns keep 20 rows per
    combination, as their product does (2 x 10 groups on 1500 rows: not
    combined).
    """
    graph = _held_graph(["g0", "g1", "g2"])
    contradicted = 0
    for seed in range(20):
        rng = np.random.default_rng([311, seed])
        n = 1000
        g = [rng.integers(0, 4, n) for _ in range(3)]
        cell = (g[0] * 4 + g[1]) * 4 + g[2]
        effect = 0.5 * np.random.default_rng(4242).standard_normal(64)
        frame = pd.DataFrame(
            {
                **{f"g{i}": _text("t", g[i]) for i in range(3)},
                "x": 0.5 * g[0] - 0.3 * g[1] + effect[cell] + rng.standard_normal(n),
                "y": -0.4 * g[0] + 0.3 * g[2] + effect[cell] + rng.standard_normal(n),
            }
        )
        r = check_graph_against_data(graph, frame)
        assert r.assumptions[0] == _FIRST_ASSUMPTION
        contradicted += _pair(r, "x", "y").state == "contradicted"
    assert contradicted <= 3, contradicted
    rng = np.random.default_rng(313)
    n = 1500
    two = pd.DataFrame(
        {
            "g0": _text("t", rng.integers(0, 10, n)),
            "g1": _text("t", rng.integers(0, 10, n)),
            "x": rng.standard_normal(n),
            "y": rng.standard_normal(n),
        }
    )
    r = check_graph_against_data(_held_graph(["g0", "g1"]), two)
    assert r.assumptions[0] == _FIRST_ASSUMPTION + _LEFT_OUT_PAIRS.format("g0 and g1")


def test_an_error_beside_ten_row_combinations_is_read_against_the_spread_of_the_groups():
    """The outlier rule beside three or more text columns that enter by their combinations at 10 rows each.

    Three text columns of 4 groups on 1000 rows (64 combinations of about 16
    rows), a 5% 0/1 column and one value 5 SDs high on one of its ones: with
    each row's spread fitted on the combinations it rests on as few rows,
    the error stays inside the bound and the chi-square reads it (here
    p 0.026, contradicted); 0.0686 of such correct graphs read as
    contradicted at 0.05 in 10000 seeds. On the groups of each column the
    error crosses the bound and the rows are rearranged (0.0578, the columns
    not combined 0.0563). CONTROL: without the error the chi-square is read.
    """
    rng = np.random.default_rng([331, 50])
    n = 1000
    g = [rng.integers(0, 4, n) for _ in range(3)]
    x = (rng.random(n) < 0.05).astype(float)
    y = 0.2 * g[0] - 0.1 * g[1] + 0.1 * g[2] + rng.standard_normal(n)
    clean = y.copy()
    y[np.flatnonzero(x == 1)[0]] += 5.0
    graph = _held_graph(["g0", "g1", "g2"])
    frame = pd.DataFrame({"x": x, "y": y, **{f"g{i}": _text("t", g[i]) for i in range(3)}})
    r = check_graph_against_data(graph, frame)
    t = _pair(r, "x", "y")
    assert (t.test, t.state) == ("permutation", "consistent"), (t.test, t.p_value)
    assert r.assumptions[0] == _FIRST_ASSUMPTION
    t = _pair(check_graph_against_data(graph, frame.assign(y=clean)), "x", "y")
    assert t.test == "gcm", t.test


def test_the_terms_stay_within_rows_times_terms_and_the_limit_is_said(monkeypatch):
    """M-mem of the ninth check: at 1e6 rows the terms beside the combinations had no limit.

    Two text columns of 10 groups held by their combinations beside five
    held numbers took 13858 MB at 1e6 rows, and beside eight did not finish
    within 16 GB. Every term now counts in one limit of rows times terms,
    the data-chosen steps too. Five held numbers on 3000 rows take 14
    quantile steps each (95 terms). With the limit lowered to 3000 rows
    times 80 terms they take 11 each (80 terms) and no data-chosen step.

    F1 of the tenth check: where the limit, not the rows, kept 9 steps out,
    the cubic level took the flexible one's place, and a curve both tested
    variables followed read as a contradiction near 1e6 rows. The eleventh
    check's fix took as many steps as the limit left, down to one, and few
    steps failed about as often (review r12). No statement is now tested
    on more than 200000 rows, where the limit turns 9 steps away only
    beside more than 125 held numbers, so there the cubic level (25 terms)
    takes the flexible one's place again: at 60 and at 29 terms, with
    data-chosen steps within the limit. The first assumption then names
    the statement. CONTROL: at the real limit nothing is said.
    """
    names = [f"w{i}" for i in range(5)]
    rng = np.random.default_rng(317)
    n = 3000
    W = rng.standard_normal((n, 5))
    jump = (W[:, 0] > 0.3).astype(float)
    frame = pd.DataFrame(
        {
            **{w: W[:, i] for i, w in enumerate(names)},
            "x": jump + 0.2 * W.sum(axis=1) + rng.standard_normal(n),
            "y": jump - 0.2 * W.sum(axis=1) + rng.standard_normal(n),
        }
    )
    graph = _held_graph(names)
    seen: List[int] = []
    measure = _gt._covariance_measure

    def record(t, x, y, Q, *rest):
        seen.append(Q.shape[1] - 1)
        return measure(t, x, y, Q, *rest)

    monkeypatch.setattr(_gt, "_covariance_measure", record)
    bounded: List[bool] = []
    terms, got = _gt._adjustment(W, (), None, None, None, None, bounded)
    assert (got, terms.shape[1], bounded) == ("flexible", 5 * (3 + 14) + 10, [])
    r = check_graph_against_data(graph, frame)
    assert _pair(r, "x", "y").adjustment == "flexible" and seen[-1] > 95
    assert r.assumptions[0] == _FIRST_ASSUMPTION
    for limit, level, width in (
        (80, "flexible", 5 * (3 + 11) + 10),
        (60, "cubic", 25),
        (29, "cubic", 25),
    ):
        monkeypatch.setattr(_gt, "_ROW_TERMS", n * limit)
        bounded = []
        terms, got = _gt._adjustment(W, (), None, None, None, None, bounded)
        assert (got, terms.shape[1], bounded) == (level, width, [True]), limit
        r = check_graph_against_data(graph, frame)
        assert _pair(r, "x", "y").adjustment == level and width <= seen[-1] <= limit, seen
        sentence = _FIRST_ASSUMPTION + _BOUNDED.format("x and y")
        assert r.assumptions[0] == sentence.replace("400000000", str(n * limit))
    assert seen[-1] > 25


def test_variables_held_equal_that_pass_the_limit_by_themselves_are_not_tested(monkeypatch):
    """Minor 1 of the tenth check: "at most ... rows times terms in all" was not true of every result.

    Each number as itself and each text column by its groups always
    entered, and where they alone passed the limit the statement took them
    anyway: with the limit lowered to 10000 rows times 25 terms, two text
    columns of 20 groups and a number (39 columns) were tested on 39 terms.
    Such a statement is now not tested, with the reason; one whose
    variables held equal fit (two text columns of 10 groups and a number,
    19 columns) is tested, and its terms, the data-chosen steps included,
    stay within the limit.
    """
    n = 10000
    monkeypatch.setattr(_gt, "_ROW_TERMS", n * 25)
    seen: List[int] = []
    measure = _gt._covariance_measure

    def record(t, x, y, Q, *rest):
        seen.append(Q.shape[1] - 1)
        return measure(t, x, y, Q, *rest)

    monkeypatch.setattr(_gt, "_covariance_measure", record)
    graph = _held_graph(["g0", "g1", "w"])
    for groups, tested in ((20, False), (10, True)):
        rng = np.random.default_rng([331, groups])
        w = rng.standard_normal(n)
        labels = np.array([f"t{j:02d}" for j in range(groups)], dtype=object)
        frame = pd.DataFrame(
            {
                "g0": labels[rng.integers(0, groups, n)],
                "g1": labels[rng.integers(0, groups, n)],
                "w": w,
                "x": 0.3 * w + rng.standard_normal(n),
                "y": -0.2 * w + rng.standard_normal(n),
            }
        )
        seen.clear()
        t = _pair(check_graph_against_data(graph, frame), "x", "y")
        if tested:
            assert t.state != "not_tested" and seen and max(seen) <= 25, (t.reason, seen)
        else:
            assert (t.state, seen) == ("not_tested", []), t.state
            assert t.reason == (
                "The variables held equal take more than 250000 rows times terms by themselves "
                "(each number as itself, each text column by its groups), so this test does not "
                "apply: g0, g1, w."
            )


def _peak_bytes(call):
    """The peak of numpy's own allocations during ``call`` (tracemalloc), in bytes above where it started."""
    import tracemalloc

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        start = tracemalloc.get_traced_memory()[0]
        call()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return peak - start


def test_the_basis_is_built_in_place_with_few_copies_of_the_terms(monkeypatch):
    """F1 of the tenth check: the limit of rows times terms bounds columns, not memory.

    At its peak one statement held 3.4 copies of its widest matrix of terms
    (tracemalloc, two text columns of 10 groups and five numbers on 2e5
    rows): the terms built as a list of columns and stacked twice, numpy's
    SVD with three more copies inside, a separate fit of the smooth terms
    where they are the adjustment's own, and two weighted copies of the
    basis at once in the Huber fit. Now the terms are written in place into
    one column-ordered array, LAPACK's SVD works on it in place, the
    combinations of text enter as codes, one basis serves both where the
    terms are the same, and the Huber fit holds one weighted copy at a time.
    The peaks of numpy's allocations, in copies of the widest matrix (2.57,
    2.24, 1.04 and 1.04 now; 4.59, 6.25, 2.00 and 2.02 before): two text
    columns of 10 groups and three numbers on 20000 rows, at most 2.8; the
    two text columns alone, at most 2.5; the terms alone, at most 1.15
    copies of themselves; and in the Huber fit of two numbers that a 30 SD
    error sends to the ranks, at most 1.3 copies of the basis beside it.
    """
    n = 20000
    rng = np.random.default_rng(337)
    W = rng.standard_normal((n, 3))
    g = [rng.integers(0, 10, n) for _ in range(2)]
    frame = pd.DataFrame(
        {
            "g0": _text("t", g[0]),
            "g1": _text("t", g[1]),
            **{f"w{i}": W[:, i] for i in range(3)},
            "x": 0.3 * W.sum(axis=1) + 0.05 * g[0] + rng.standard_normal(n),
            "y": -0.2 * W.sum(axis=1) + 0.04 * g[1] + rng.standard_normal(n),
        }
    )
    widest = [0, 0]
    basis = _gt._basis

    def spy(R, *rest, **named):
        if R.shape[0] * R.shape[1] > widest[0] * widest[1]:
            widest[:] = list(R.shape)
        return basis(R, *rest, **named)

    monkeypatch.setattr(_gt, "_basis", spy)
    for held, most in ((["g0", "g1", "w0", "w1", "w2"], 2.8), (["g0", "g1"], 2.5)):
        widest[:] = [0, 0]
        graph = _held_graph(held)
        peak = _peak_bytes(lambda: check_graph_against_data(graph, frame[held + ["x", "y"]]))
        copies = peak / (8.0 * widest[0] * widest[1])
        assert widest[1] > 99 and copies <= most, (held, widest, copies)
    made: List = []
    peak = _peak_bytes(lambda: made.append(_gt._adjustment(W, intercept=True)[0]))
    assert made[0].shape == (n, 1 + 3 * (3 + 27) + 3)
    assert peak <= 1.15 * made[0].nbytes, peak / made[0].nbytes
    made.clear()
    huber = _gt._robust_residual
    inside: List[float] = []

    def measured(values, Q):
        import tracemalloc

        tracemalloc.reset_peak()
        start = tracemalloc.get_traced_memory()[0]
        out = huber(values, Q)
        inside.append((tracemalloc.get_traced_memory()[1] - start) / (8.0 * Q.size))
        return out

    monkeypatch.setattr(_gt, "_robust_residual", measured)
    wrong = frame.copy()
    wrong.loc[7, "x"] += 30.0
    held = ["w0", "w1", "w2"]
    _peak_bytes(lambda: check_graph_against_data(_held_graph(held), wrong[held + ["x", "y"]]))
    assert inside and max(inside) <= 1.3, inside


@pytest.mark.parametrize("rr, expected", [(1.8, 3.0), (1.3, 1.9244), (1.0, 1.0)])
def test_e_value_of_a_risk_ratio(rr, expected):
    assert e_value_from_risk_ratio(rr) == pytest.approx(expected, abs=1e-3)


def test_a_protective_ratio_uses_its_reciprocal():
    assert e_value_from_risk_ratio(1 / 1.8) == pytest.approx(3.0, abs=1e-3)


@pytest.mark.parametrize("bad", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_an_undefined_ratio_has_no_e_value(bad):
    assert e_value_from_risk_ratio(bad) is None


def test_e_value_for_a_continuous_outcome_uses_the_standardised_difference():
    y = pd.Series(np.random.default_rng(1).normal(0, 2.0, size=500))
    out = e_value_for_estimate(1.0, y)
    assert out["method"] == "standardised_difference_exp_0.91d"
    d = 1.0 / y.std(ddof=1)
    assert out["risk_ratio"] == pytest.approx(math.exp(0.91 * d))
    assert out["e_value"] == pytest.approx(e_value_from_risk_ratio(math.exp(0.91 * d)))


def test_e_value_for_a_binary_outcome_reads_the_reference_groups_risk():
    t = pd.Series([0] * 100 + [1] * 100)
    y = pd.Series([1] * 20 + [0] * 80 + [1] * 30 + [0] * 70)
    out = e_value_for_estimate(0.10, y, t)
    assert out["risk_ratio"] == pytest.approx(0.30 / 0.20)
    assert out["e_value"] == pytest.approx(e_value_from_risk_ratio(1.5))
    assert e_value_for_estimate(0.10, y)["e_value"] is None, "no attribute, no baseline risk"
    assert e_value_for_estimate(0.95, y, t)["e_value"] is None, "a risk above 1 is not a risk"
    assert e_value_for_estimate(None, y, t)["e_value"] is None


def test_e_value_for_a_continuous_outcome_reads_the_spread_within_the_two_groups():
    """The standardised difference of a two-valued attribute divides by the pooled SD of
    the outcome within its two groups, not by the spread over every row: measured
    before on four groups, 3.1643 (SD 1.928) where it is 3.4633 (pooled 1.725)."""
    rng = np.random.default_rng(2)
    t = pd.Series([0.0] * 300 + [1.0] * 200 + [np.nan] * 100)
    y = pd.Series(
        np.r_[rng.normal(0, 1.0, 300), rng.normal(2.0, 1.5, 200), rng.normal(5.0, 3.0, 100)]
    )
    out = e_value_for_estimate(2.0, y, t)
    a, b = y[:300], y[300:500]
    pooled = math.sqrt((299 * a.var(ddof=1) + 199 * b.var(ddof=1)) / 498)
    assert pooled < float(y.std(ddof=1))
    assert out["method"] == "standardised_difference_exp_0.91d"
    assert out["risk_ratio"] == pytest.approx(math.exp(0.91 * 2.0 / pooled))
    # No two-valued attribute: the outcome's own spread, as before.
    assert e_value_for_estimate(2.0, y)["risk_ratio"] == pytest.approx(
        math.exp(0.91 * 2.0 / y.std(ddof=1))
    )


def test_a_risk_of_one_has_a_risk_ratio():
    """p1 = 1 is a risk (ratio 1 / p0); it was refused as "outside 0 to 1"."""
    t = pd.Series([0] * 100 + [1] * 100)
    y = pd.Series([1] * 40 + [0] * 60 + [1] * 100)
    out = e_value_for_estimate(0.60, y, t)
    assert out["risk_ratio"] == pytest.approx(1.0 / 0.40)
    assert out["e_value"] == pytest.approx(e_value_from_risk_ratio(2.5))
    assert e_value_for_estimate(-0.40, y, t)["e_value"] is None, "a risk of 0 has no ratio"


def test_an_outcome_that_does_not_vary_has_no_e_value():
    out = e_value_for_estimate(0.5, pd.Series([2.0] * 50))
    assert out["e_value"] is None and out["risk_ratio"] is None
    assert "does not vary" in out["reason"]
    assert e_value_for_estimate(0.5, pd.Series([1.0]))["e_value"] is None


# ---------------------------------------------------------------- the sample of 200000 rows (eleventh check)

_SAMPLED = (
    "Where a statement has more than {0} complete rows once the rows of the groups of a tested text "
    "column with fewer than 30 complete rows are left out, as all the rows leave them out, it is "
    "tested on {0} of them, the first in a random order of its complete rows that comes from their "
    "values and the names of its columns, seeded by all of those rows together: the same rows give "
    "the same result in any order, and neither other columns nor other statements of the graph "
    "change which rows it takes, but one changed value, or one row more or less, draws another "
    "sample, so near the level a rerun can turn the verdict. Where one tested variable is text, "
    "every row of a group of it of which those {0} are expected to take fewer than 50 rows, or take "
    "fewer than 30, is tested too, and the strength and the signed correlation are estimates of "
    "those all the rows the sample is drawn from would give, each other row standing for as many "
    "rows as the sample's share leaves. Where both are text, a group with fewer "
    "than 30 rows in the sample is left out and the sample is drawn again from the rows of the other "
    "groups, or where those are {0} or fewer, every row is tested. A link of strength below about "
    "0.01 that all the rows would show can then pass at a level of 0.05, up to about 0.015 for a "
    "tested text column of many groups among many statements; at 0.001, below about 0.0125, up to "
    "about 0.017. These statements were tested so: {1}."
)


def _curve_frame(seed, n, c=1.0):
    """Five held numbers, the first lognormal; both tested numbers follow c log of it and the others' sum."""
    rng = np.random.default_rng([347, seed])
    W = rng.standard_normal((n, 5))
    W[:, 0] = np.exp(W[:, 0])
    shared = c * np.log(W[:, 0])
    return pd.DataFrame(
        {
            **{f"w{i}": W[:, i] for i in range(5)},
            "x": shared + 0.2 * W[:, 1:].sum(axis=1) + rng.standard_normal(n),
            "y": shared - 0.2 * W[:, 1:].sum(axis=1) + rng.standard_normal(n),
        }
    )


def test_a_statement_on_more_rows_than_the_limit_leaves_terms_for_is_tested_on_a_sample(
    monkeypatch,
):
    """Major 1 of the eleventh check: on all its rows the limit of rows times terms cut the terms.

    Near 1e6 rows and above, the limit left fewer than 9 quantile steps, or
    none, beside the products and the combinations of text, and a curve both
    tested variables follow read as a contradiction (two text columns of 20
    and 19 groups and a lognormal number held equal, both following 0.3 log
    of it: p 2.7e-56 at 1e6 rows). A statement with more complete rows than
    the sample takes is now tested on that many. Scaled down: five held
    numbers on 12000 rows with a limit of 40 columns there (160 at the 3000
    rows of the sample), both tested numbers following log w0: on all the
    rows the cubic level reads them contradicted; on the sample the flexible
    level reads p above 0.01 in each (0.0443, 0.135 and 0.717: a sample drawn
    afresh from each data set since the twelfth check), nothing cut by the
    limit, and the sample is said, with the power it costs (minor 4 of the twelfth check: "below
    about 0.01" alone understated it for a text column of 20 groups among
    60 statements, found with chance 0.29 at 0.010 and 0.92 at 0.015).
    """
    n = 12000
    monkeypatch.setattr(_gt, "_ROW_TERMS", n * 40)
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 3000)
    graph = _held_graph([f"w{i}" for i in range(5)])
    for seed in range(3):
        r = check_graph_against_data(graph, _curve_frame(seed, n))
        t = _pair(r, "x", "y")
        assert (t.n, t.adjustment, t.state != "not_tested") == (3000, "flexible", True), seed
        assert t.p_value > 0.01, (seed, t.p_value)
        assert not any("rows times terms allow" in a for a in r.assumptions), seed
        pairs = "; ".join(f"{u.x} and {u.y}" for u in r.tests if u.state != "not_tested")
        assert r.assumptions[-1] == _SAMPLED.format(3000, pairs)
    # CONTROL: with a sample larger than the rows, every row enters and nothing is said of a sample.
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", n)
    r = check_graph_against_data(graph, _curve_frame(0, n))
    assert (_pair(r, "x", "y").n, _pair(r, "x", "y").adjustment) == (n, "cubic")
    assert _pair(r, "x", "y").state == "contradicted"
    assert not any("random order" in a for a in r.assumptions)


def test_the_sample_comes_from_the_values_of_the_rows_whatever_their_order(monkeypatch):
    """The same rows give the same result in any order, and only complete rows reach the keys.

    The sample is the first rows in the order of keys taken from each
    complete row's values (``_row_keys``): the rows shuffled, the columns
    reordered and the index replaced give the same p-values, which a sample
    drawn by position would not, and so does the data without the rows that
    no statement of a column can use. Rows equal in every column count as
    so many copies, so data of few values keep their shares. A statement
    not tested says its rows were counted in the sample: two tested text
    columns, a group of 40 rows of 5000 has about 24 rows in a sample of
    3000 and is left out, which leaves fewer than two groups.
    """
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 3000)
    rng = np.random.default_rng(353)
    n = 5000
    w = rng.standard_normal(n)
    frame = pd.DataFrame(
        {
            "w": w,
            "x": 0.4 * w + rng.standard_normal(n),
            "y": -0.3 * w + rng.standard_normal(n),
            "z": 0.2 * w + rng.standard_normal(n),
            "g": _text("g", rng.integers(0, 3, n)),
        }
    )
    frame.loc[rng.random(n) < 0.1, "g"] = None
    graph = _graph([("w", "x"), ("w", "y"), ("w", "z"), ("g", "x")])
    r = check_graph_against_data(graph, frame)
    again = check_graph_against_data(
        graph,
        frame.sample(frac=1.0, random_state=7)[["z", "g", "y", "x", "w"]].reset_index(drop=True),
    )
    tested = [t for t in r.tests if t.state != "not_tested"]
    assert tested and all(t.n == 3000 for t in tested)
    for t, u in zip(r.tests, again.tests):
        assert (t.x, t.y, t.state) == (u.x, u.y, u.state)
        if t.p_value is not None:
            assert u.p_value == pytest.approx(t.p_value, rel=1e-12, abs=0.0), (t.x, t.y)
    # The rows without a label of g, dropped beforehand, change no statement that names g.
    kept = check_graph_against_data(graph, frame[frame["g"].notna()].iloc[::-1])
    named = [t for t in r.tests if "g" in (t.x, t.y, *t.given) and t.p_value is not None]
    assert named
    for t in named:
        u = _pair(kept, t.x, t.y)
        assert u.p_value == pytest.approx(t.p_value, rel=1e-12, abs=0.0), (t.x, t.y)
    # Copies: a frame of six distinct rows, each 1000 times, keeps its shares in the sample.
    copies = pd.DataFrame({"a": np.repeat([0.0, 1.0, 2.0], 2000), "b": np.tile([0.0, 1.0], 3000)})
    first = copies.iloc[np.argsort(_gt._row_keys(copies, []), kind="stable")[:3000]]
    shares = first.value_counts(normalize=True).to_numpy()
    assert len(shares) == 6 and np.all(np.abs(shares - 1 / 6) < 0.03), shares
    # A statement not tested in its sample says so.
    small = pd.DataFrame(
        {
            "w": w,
            "b": np.where(0.3 * w + rng.standard_normal(n) > 0, "high", "low").astype(object),
            "a": np.where(np.arange(n) < 40, "rare", "common").astype(object),
        }
    )
    t = _pair(check_graph_against_data(_graph([("w", "b"), ("w", "a")]), small), "a", "b")
    assert t.state == "not_tested"
    assert t.reason == (
        "Fewer than two groups with at least 30 rows, so this test does not apply: a. Counted in the "
        "random sample of 3000 of its 5000 complete rows that a statement with more than 3000 is "
        "tested on."
    )


def _cmh(x, y, z):
    """The Cochran-Mantel-Haenszel z of 0/1 x and y within the strata z."""
    top = bottom = 0.0
    for k in np.unique(z):
        m = z == k
        n, a, r, c = m.sum(), (x[m] * y[m]).sum(), x[m].sum(), y[m].sum()
        top += a - r * c / n
        bottom += r * (n - r) * c * (n - c) / (n * n * (n - 1))
    return top / math.sqrt(bottom)


def test_data_of_few_values_are_cut_afresh_in_each_data_set(monkeypatch):
    """Blocker 1 of the twelfth check: a key from each row's own values made one cut for every data set.

    Where every data set of one structure holds the same few value
    combinations (text columns, 0/1 columns, codes), the j-th copy of a
    combination took the same key in each, so the sample departed from the
    data the same way every time: on a random sample the thinning part of a
    statistic, (z of the sample - sqrt(f) z of all) / sqrt(1 - f), is a
    fresh standard normal; it varied with sd 0.035 to 0.044 over data sets
    of 1e6 rows, and a correct graph over a text column, a 0/1 outcome and a
    text column of 3 to 10 groups was contradicted in 0.345 to 0.478 of
    data sets at 0.05. The sum of all the keys, mixed into each, now draws
    the cut afresh: over 40 data sets of 5000 rows (a sample of 1000) of
    three 0/1 columns, and of a text column, a 0/1 one and a text column of
    3 groups, its sd is above 0.6 (0.17 without the sum); the same rows in
    another order still give the same sample.
    """
    n, size = 5000, 1000
    f = size / n
    for kind in ("numbers", "text"):
        parts = []
        for seed in range(40):
            rng = np.random.default_rng([367, seed])
            if kind == "numbers":
                z = (rng.random(n) < 0.3).astype(int)
                x = rng.random(n) < np.where(z, 0.6, 0.2)
                y = rng.random(n) < np.where(z, 0.1, 0.3)
                frame = pd.DataFrame({"x": x * 1.0, "y": y * 1.0, "z": z * 1.0})
                text: List[str] = []
            else:
                z = rng.choice(3, n, p=[0.2, 0.5, 0.3])
                x = rng.random(n) < np.array([0.3, 0.4, 0.6])[z]
                y = rng.random(n) < np.array([0.25, 0.15, 0.1])[z]
                frame = pd.DataFrame(
                    {
                        "A": np.where(x, "F", "M").astype(object),
                        "y": y * 1.0,
                        "R": _text("r", z).astype(object),
                    }
                )
                text = ["A", "R"]
            rows, added, _, _, _ = _gt._sample(
                frame, list(frame.columns), text, np.arange(n), size, []
            )
            again, _, _, _, _ = _gt._sample(
                frame.iloc[::-1].reset_index(drop=True),
                list(frame.columns),
                text,
                np.arange(n),
                size,
                [],
            )
            assert added == 0 and len(rows) == size
            backwards = frame.iloc[::-1].reset_index(drop=True).iloc[again]
            assert frame.iloc[rows].value_counts().equals(backwards.value_counts()), (kind, seed)
            a, b = x * 1.0, y * 1.0
            parts.append(
                (_cmh(a[rows], b[rows], z[rows]) - math.sqrt(f) * _cmh(a, b, z)) / math.sqrt(1 - f)
            )
        assert float(np.std(parts)) > 0.6, (kind, np.std(parts))
        assert abs(float(np.mean(parts))) < 0.6, (kind, np.mean(parts))


def test_a_statement_is_sampled_on_its_own_columns_alone(monkeypatch):
    """Major 1 of the twelfth check: one order over every statement's columns tied each sample to the graph.

    The keys read the columns of every statement that reached a test, so
    adding an unrelated node and edge to the graph moved the p-value of all
    21 unchanged statements in the check's case, and on 1e6 rows turned the
    verdict of an unchanged statement at 0.05 in 0.130 of data sets. Each
    statement now takes its keys, and their digest, from its own columns in
    its own complete rows: a node and an edge added, another column's values
    changed and its missing values leave every unchanged statement's
    p-value as it is.
    """
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 2000)
    rng = np.random.default_rng(373)
    n = 6000
    w = rng.standard_normal(n).round(1)
    frame = pd.DataFrame(
        {
            "w": w,
            "x": 0.3 * w + rng.standard_normal(n),
            "y": -0.2 * w + rng.standard_normal(n),
            "z": 0.1 * w + rng.standard_normal(n),
            "g": _text("g", rng.integers(0, 4, n)),
            "extra": rng.standard_normal(n),
        }
    )
    graph = _graph([("w", "x"), ("w", "y"), ("w", "z"), ("w", "g")])
    edited = graph.copy()
    edited.add_edge("x", "extra")
    changed = frame.copy()
    changed["extra"] = rng.standard_normal(n)
    changed.loc[rng.random(n) < 0.2, "extra"] = np.nan
    first = {
        (t.x, t.y, tuple(t.given)): t.p_value for t in check_graph_against_data(graph, frame).tests
    }
    assert len(first) == 6 and all(p is not None for p in first.values())
    for g, data in ((edited, frame), (edited, changed), (graph, changed)):
        later = {
            (t.x, t.y, tuple(t.given)): t.p_value for t in check_graph_against_data(g, data).tests
        }
        for k, p in first.items():
            assert later[k] == pytest.approx(p, rel=1e-12, abs=0.0), k


@pytest.mark.parametrize("marker", ["none", "nan", "pd_na", "category", "string"])
def test_a_missing_label_enters_no_key_whatever_pandas_makes_of_it(monkeypatch, marker):
    """Minor 1 of the twelfth check: pandas 2 and 3 ranked a missing label differently.

    The keys ranked ``column.astype(str)``: pandas 2 writes a missing label
    as "None", "nan" or "<NA>" and ranked it among the labels, pandas 3
    keeps it missing, so the same data drew other samples (b and g0: p
    0.0356 under pandas 3.1.1, 0.3590 under 2.2.3). A label's place now
    comes from the labels themselves, among those of the statement's
    complete rows, so a missing label enters no key: whichever way it is
    written, whatever the column's dtype, the p-values are those of the
    data with that column as object and the missing labels as None, and
    a label found only in rows another column leaves incomplete moves no
    other label's place.
    """
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 2000)
    rng = np.random.default_rng(379)
    n = 6000
    w = rng.standard_normal(n).round(1)
    labels = _text("g", rng.integers(0, 4, n)).astype(object)
    labels[:50] = None
    frame = pd.DataFrame({"w": w, "g": labels, "y": 0.2 * w + rng.standard_normal(n)})
    frame.loc[50:59, "y"] = np.nan
    frame.loc[50:59, "g"] = (
        "aa"  # only in rows that y leaves incomplete, sorted before every other label
    )
    graph = _graph([("w", "g"), ("w", "y")])
    base = _pair(check_graph_against_data(graph, frame), "g", "y")
    assert base.state != "not_tested" and base.n == 2000
    other = frame.copy()
    column = other["g"].copy()
    if marker in ("nan", "pd_na"):
        column = column.astype(object)
        column.iloc[:50] = np.nan if marker == "nan" else pd.NA
    elif marker == "category":
        column = column.astype("category")
    elif marker == "string":
        column = column.astype("string")
    other["g"] = column
    t = _pair(check_graph_against_data(graph, other.sample(frac=1.0, random_state=3)), "g", "y")
    assert t.p_value == pytest.approx(base.p_value, rel=1e-12, abs=0.0)
    keep = frame["g"].notna() & frame["y"].notna()
    u = _pair(check_graph_against_data(graph, frame[keep]), "g", "y")
    assert u.p_value == pytest.approx(base.p_value, rel=1e-12, abs=0.0)


def test_min_rows_above_the_sample_is_the_size_of_the_sample(monkeypatch):
    """Minor 2 of the twelfth check: min_rows above the sample made every sampled statement untestable.

    With ``min_rows`` 2500 above a sample of 2000, a statement on 10000
    complete rows read "Only 2000 complete rows; at least 2500 are needed",
    false of its rows, and none on more rows than the sample could be
    tested. The sample now takes ``min_rows`` rows where that is more.
    """
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 2000)
    rng = np.random.default_rng(383)
    n = 10000
    w = rng.standard_normal(n)
    frame = pd.DataFrame({"w": w, "x": w + rng.standard_normal(n), "y": w + rng.standard_normal(n)})
    r = check_graph_against_data(_graph([("w", "x"), ("w", "y")]), frame, min_rows=2500)
    t = _pair(r, "x", "y")
    assert (t.state, t.n) == ("consistent", 2500), t.reason
    assert r.assumptions[-1] == _SAMPLED.format(2500, "x and y")
    # Below the sample the sample keeps its size.
    t = _pair(
        check_graph_against_data(_graph([("w", "x"), ("w", "y")]), frame, min_rows=1500), "x", "y"
    )
    assert (t.state, t.n) == ("consistent", 2000)


def _groups_frame(rng, n, sizes, big=("a", "b")):
    """A text column g with groups of the given sizes and the rest split between ``big``, a number w and y following w."""
    g = np.array(big, dtype=object)[rng.integers(0, len(big), n)]
    start = 0
    for name, size in sizes.items():
        g[start : start + size] = name
        start += size
    g = g[rng.permutation(n)]
    w = rng.standard_normal(n)
    return pd.DataFrame(
        {
            "w": w,
            "g": g,
            "y": w + rng.standard_normal(n),
            "h": np.where(w + rng.standard_normal(n) > 0, "hi", "lo").astype(object),
        }
    )


def test_a_group_the_sample_would_cut_below_30_rows_keeps_its_rows(monkeypatch):
    """Minor 3 of the twelfth check: the sample left out small groups that all the rows compare.

    A tested group of 120 rows of 1e6 kept fewer than 30 rows in the sample
    with chance 0.89, one of 150 with 0.47, and the warning named a cause
    that was not so. Where one tested variable is text, every row of a group
    of it with at least 30 complete rows that the sample would leave with
    fewer is now tested beside the sample (rows chosen by that one tested
    variable keep the independence the graph implies), so the groups
    compared are those of all the rows; a group of fewer than 30 rows of all
    is left out, as without a sample, and the warning says where. Where both
    tested variables are text, rows chosen by both would not keep it, so
    such a group is left out of the sample, said so.
    """
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 2000)
    rng = np.random.default_rng(389)
    n = 10000
    frame = _groups_frame(rng, n, {"s20": 20, "s50": 50, "s100": 100})
    graph = _graph([("w", "g"), ("w", "y"), ("w", "h")])
    r = check_graph_against_data(graph, frame)
    rows, added, _, _, _ = _gt._sample(
        frame,
        ["g", "y", "w"],
        ["g"],
        _gt._complete_rows(frame, ["g", "y", "w"], ["g"]),
        2000,
        ["g"],
    )
    small = frame["g"].isin(["s50", "s100"]).to_numpy()
    assert added > 0 and small[rows].sum() == 150
    # The 20 rows of s20, which all the rows leave out, are left out before the sample.
    assert not (frame["g"].to_numpy()[rows] == "s20").any()
    t = _pair(r, "g", "y")
    assert t.state != "not_tested", t.reason
    assert t.groups == {"g": ["a", "b", "s100", "s50"]}
    assert t.n == len(rows) - int((frame["g"].to_numpy()[rows] == "s20").sum())
    assert r.warnings == [
        "Groups with fewer than 30 rows (in the sample, where one was drawn) were left out, with "
        "their rows, where these columns were compared by group: g."
    ]
    # Both tested variables text: the small groups are left out of the sample.
    t = _pair(r, "g", "h")
    assert t.state != "not_tested" and t.groups["g"] == ["a", "b"]
    # CONTROL: without a sample the same groups are compared.
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", n)
    assert _pair(check_graph_against_data(graph, frame), "g", "y").groups == {
        "g": ["a", "b", "s100", "s50"]
    }
    # A statement not tested after rows were added says how many.
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 2000)
    many = _groups_frame(
        rng, n, {f"t{i}": 60 for i in range(5)}, big=tuple(f"b{i:02d}" for i in range(20))
    )
    names = ["g", "y", "w"]
    rows, added, _, _, _ = _gt._sample(
        many, names, ["g"], _gt._complete_rows(many, names, ["g"]), 2000, ["g"]
    )
    t = _pair(check_graph_against_data(graph, many), "g", "y")
    assert t.reason == (
        "More than 20 groups, so this test does not apply: g. Counted in the random sample of 2000 "
        f"of its 10000 complete rows that a statement with more than 2000 is tested on, with the "
        f"{added} rows of the groups of g of which it is expected to take fewer than 50 rows or "
        "takes fewer than 30."
    )
    assert added > 200


def _small_group_frame(rng, n, k, delta, big=0.0, two=False, lognormal=False):
    """w -> v and w -> x: v two groups b0, b1 by w (one, b0, where ``two``) and groups s0, s1 of ``k`` rows at high w
    (s1 alone where ``two``); x shifted by ``delta`` in s1 and by ``big`` in b1, its noise normal or lognormal(0, 1)
    less its mean."""
    w = rng.standard_normal(n)
    v = np.where(rng.random(n) < 1 / (1 + np.exp(-0.6 * w)), "b0", "b1").astype(object)
    if two:
        v[:] = "b0"
    order = np.argsort(-np.log(rng.random(n)) / np.exp(0.8 * w))[: 2 * k]
    if not two:
        v[order[:k]] = "s0"
    v[order[k:]] = "s1"
    noise = rng.standard_normal(n)
    if lognormal:
        noise = np.exp(noise) - math.exp(0.5)
    x = 0.5 * w + noise + delta * (v == "s1") + big * (v == "b1")
    return pd.DataFrame({"w": w, "v": v, "x": x})


def test_the_strength_with_rows_added_for_small_groups_is_that_of_all_the_rows(monkeypatch):
    """Major 1 of the thirteenth check: the rows added for small groups made a link in them read stronger.

    The added rows carry all of a small group's part of the statistic,
    against a share of the other rows, and the strength divided it by the
    rows of the sample: a 150-row group of 1e5 rows shifted 0.6 SD, a
    sample of 2000 (the share 200000 has of 1e7), read a median strength
    of 0.1351 where all the rows give 0.0226, and the remark on a weak
    link (below 0.05) was never written, where all the rows write it each
    time. Since the fifteenth check the strength weighs each row by the
    rows it stands for (``_weighted_strength``). Along a large group the
    sample alone carries it, and that adds noise of about 1 / f - 1 to T
    in each such direction, a fixed amount that a link of strength s
    outweighs once the rows times s^2 exceed it: on these 1e5 rows with a
    sample of 2000 the link of 0.0205 in the first case reads 0 (T less
    what chance and the sampling add, 32.4 - 3 - 48.9), with the remark as
    all the rows write it, and with a sample of 20000 it reads 0.0211
    (1e7 rows and a sample of 200000 give that link 1e7 times 0.0205^2,
    about 4200, against that noise). The ratio is read with a sample of
    20000, the remark with both.
    """
    n = 100000
    monkeypatch.setattr(_gt, "_ROW_TERMS", 4_000_000)
    graph = _graph([("w", "v"), ("w", "x")])
    for case, (k, delta, big, two) in {
        "small": (150, 0.6, 0.0, False),
        "large": (150, 0.0, 0.3, False),
        "two": (150, 0.6, 0.0, True),
    }.items():
        frame = _small_group_frame(np.random.default_rng([409, len(case)]), n, k, delta, big, two)
        monkeypatch.setattr(_gt, "_SAMPLE_ROWS", n)
        u = _pair(check_graph_against_data(graph, frame), "v", "x")
        for size in (2000, 20000):
            monkeypatch.setattr(_gt, "_SAMPLE_ROWS", size)
            t = _pair(check_graph_against_data(graph, frame), "v", "x")
            assert t.n > size and u.n == n, (case, t.n, u.n)
            if size == 20000:
                assert 0.9 < t.strength / u.strength < 1.1, (case, t.strength, u.strength)
            if case != "large":
                assert t.state == u.state == "contradicted", case
                assert t.strength < 0.05 and t.reason.startswith("A weak link"), (case, t.strength)
                assert u.reason == t.reason
        if case == "two":
            assert 0.6 < t.partial_correlation / u.partial_correlation < 1.6, (
                t.partial_correlation,
                u.partial_correlation,
            )


def test_a_group_the_sample_is_expected_to_cut_keeps_its_rows_whatever_it_takes(monkeypatch):
    """Major 1 of the thirteenth check: whether a group kept all its rows turned on the count the sample took.

    A group was tested on all its rows only where the sample happened to
    take fewer than 30 of it, so the same data read p 1.8e-5 or 1.3e-34
    for a 150-row group of 1e6. A group of which the sample is expected to
    take fewer than 50 rows (its rows times the sample's share) is now
    tested on all of them whatever the sample takes, and one expected to
    take more is left to the sample (it takes fewer than 30 of a group
    expected at 50 with chance below 0.001, and then all its rows enter).
    """
    rng = np.random.default_rng(419)
    n = 10000
    frame = _groups_frame(rng, n, {"s200": 200, "s300": 300})
    names = ["g", "y", "w"]
    rows, added, eligible, lost, whole = _gt._sample(
        frame, names, ["g"], _gt._complete_rows(frame, names, ["g"]), 2000, ["g"]
    )
    labels = frame["g"].to_numpy()
    plain = labels[rows[:2000]]
    # The sample took 30 or more of s200 (expected 40): 4bc4aea8 added none of its other rows.
    assert (plain == "s200").sum() >= 30
    assert (labels[rows] == "s200").sum() == 200
    assert added == 200 - (plain == "s200").sum()
    # s300, expected at 60, has the rows the sample takes.
    assert (labels[rows] == "s300").sum() == (plain == "s300").sum() > 30
    assert (eligible, lost) == (n, [])
    # The rows of s200, taken whole, and no others are marked so (each stands for itself in the strength).
    assert np.array_equal(whole, labels[rows] == "s200")


def test_min_rows_above_the_sample_is_met_by_the_rows_the_test_compares(monkeypatch):
    """Minor 1 of the thirteenth check: groups left out after the sample took rows from it.

    With ``min_rows`` 2500 above the sample, a statement whose tested text
    column had a group of 10 rows read "Only 2497 complete rows; at least
    2500 are needed", and one of two tested text columns with a group of
    100 rows "Only 2477", where 9990 rows remain once the group is left
    out (1e6 rows and min_rows 250000: "Only 249999"). The rows of a group
    that all the rows leave out are now left out before the sample, and
    where both tested variables are text a group the sample leaves with
    fewer than 30 rows is left out and the sample drawn again from the
    others, so both are tested on 2500 rows.
    """
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 2000)
    rng = np.random.default_rng(421)
    n = 10000
    w = rng.standard_normal(n)
    a = _text("a", rng.integers(0, 3, n)).astype(object)
    a[:10] = "rare"
    frame = pd.DataFrame({"A": a, "w": w, "y": 0.3 * w + rng.standard_normal(n)})
    r = check_graph_against_data(_graph([("A", "w"), ("w", "y")]), frame, min_rows=2500)
    t = _pair(r, "A", "y")
    assert t.state != "not_tested" and t.n == 2500, t.reason
    assert "A" in r.warnings[0]
    z = rng.integers(0, 3, n)
    b = _text("b", (z + rng.integers(0, 2, n)) % 4).astype(object)
    b[rng.permutation(n)[:100]] = "small"
    both = pd.DataFrame(
        {
            "R": _text("r", z).astype(object),
            "A": _text("a", (z + rng.integers(0, 2, n)) % 3),
            "B": b,
        }
    )
    r = check_graph_against_data(_graph([("R", "A"), ("R", "B")]), both, min_rows=2500)
    t = _pair(r, "A", "B")
    assert t.state != "not_tested" and t.n == 2500, t.reason
    assert t.groups["B"] == ["ba", "bb", "bc", "bd"] and "B" in r.warnings[0]


def _with_and_without_sample(monkeypatch, graph, frame, size, a, b, **kw):
    """The statement a, b tested on a sample of ``size`` rows (with the rows added for small groups) and on all rows."""
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", size)
    t = _pair(check_graph_against_data(graph, frame, **kw), a, b)
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", len(frame) + 1)
    u = _pair(check_graph_against_data(graph, frame, **kw), a, b)
    return t, u


def test_with_rank_scores_the_strength_is_read_by_the_ranks_all_the_rows_give(monkeypatch):
    """Blocker of the fourteenth check: the sample alone was read by the raw statistic where the test took ranks.

    Against a heavy-tailed number the test with the added rows reads the
    normal scores of the number's ranks, and the sample alone was read by
    the raw group score: a link spread over the large groups against
    lognormal noise read 0.0459 with the weak-link remark where all the rows
    give 0.1049 with none (1e5 rows, a sample of 20000), and one data-entry
    error of -1000 in a small group's sampled row read 0.1466 with the sign
    opposite to all the rows' (0.0168, +0.0171). Since the fifteenth check
    the strength reads the normal scores of the weighted ranks, the ranks
    all the rows give (``_weighted_strength``).
    """
    monkeypatch.setattr(_gt, "_ROW_TERMS", 40_000_000)
    n = 100000
    graph = _graph([("w", "v"), ("w", "x")])
    for case, (big, nothing_held) in {"w held": (0.15, False), "nothing held": (0.5, True)}.items():
        frame = _small_group_frame(
            np.random.default_rng([437, len(case)]), n, 150, 0.0, big, lognormal=True
        )
        if nothing_held:
            # Only text or nothing held equal: the rows are rearranged within the strata.
            graph_here = _graph([("v", "z"), ("x", "z")])
            frame["z"] = frame["w"]
        else:
            graph_here = graph
        t, u = _with_and_without_sample(monkeypatch, graph_here, frame, 20000, "v", "x")
        assert t.n > 20000 and u.n == n, (case, t.n, u.n)
        assert t.test != "group_score" and u.test != "group_score", (case, t.test, u.test)
        assert 0.8 < t.strength / u.strength < 1.25, (case, t.strength, u.strength)
        assert t.state == u.state == "contradicted" and t.reason == u.reason == "", case
    # One data-entry error in a row of a 150-row group that the sample takes.
    rng = np.random.default_rng(5)
    w = rng.standard_normal(n)
    v = np.full(n, "b0", dtype=object)
    v[rng.permutation(n)[:150]] = "s0"
    frame = pd.DataFrame(
        {"w": w, "v": v, "x": 0.5 * w + rng.standard_normal(n) + 0.5 * (v == "s0")}
    )
    names = ["v", "x", "w"]
    for row in np.flatnonzero(v == "s0")[:60]:
        old = frame.at[row, "x"]
        frame.at[row, "x"] = -1000.0
        drawn = _gt._sample(
            frame, names, ["v"], _gt._complete_rows(frame, names, ["v"]), 20000, ["v"]
        )
        if row in set(drawn[0][:20000].tolist()):
            break
        frame.at[row, "x"] = old
    assert frame.at[row, "x"] == -1000.0
    t, u = _with_and_without_sample(monkeypatch, graph, frame, 20000, "v", "x")
    assert t.n > 20000 and t.test == u.test == "rank_score", (t.n, t.test, u.test)
    assert 0.6 < t.strength / u.strength < 1.6, (t.strength, u.strength)
    assert t.partial_correlation * u.partial_correlation > 0, (
        t.partial_correlation,
        u.partial_correlation,
    )
    assert t.reason == u.reason


def test_the_signed_correlation_keeps_the_sign_of_the_test_its_p_value_comes_from(monkeypatch):
    """Major 1 of the fourteenth check: the sample alone gave its own sign to the signed correlation.

    Where the strength of the sample alone was the larger, its correlation
    replaced the test's, and with a link in a group of which the sample holds
    few rows its sign was opposite to the test's in 0.040 of contradicted
    statements (a 500-row group shifted 0.2 SD, a sample of 2000 of 1e5
    rows). Since the fifteenth check the size is that of the weighted
    correlation all the rows would give (``_weighted_strength``), and since
    the sixteenth its sign too: here it is the test's sign and all the rows'.
    """
    n = 100000
    rng = np.random.default_rng(21000006)
    w = rng.standard_normal(n)
    rng.integers(0, 4, n)
    v = np.full(n, "b0", dtype=object)
    v[np.argsort(-np.log(rng.random(n)) / np.exp(0.8 * w))[:500]] = "s0"
    frame = pd.DataFrame(
        {"v": v, "w": w, "x": 0.5 * w + rng.standard_normal(n) + 0.2 * (v == "s0")}
    )
    monkeypatch.setattr(_gt, "_ROW_TERMS", 4_000_000)
    own = []
    weighted = _gt._weighted_strength

    def record(t, *args):
        own.append(t.partial_correlation)
        weighted(t, *args)

    monkeypatch.setattr(_gt, "_weighted_strength", record)
    t, u = _with_and_without_sample(
        monkeypatch, _graph([("w", "v"), ("w", "x")]), frame, 2000, "v", "x"
    )
    assert t.state == u.state == "contradicted" and len(own) == 1, (t.state, own)
    assert (
        t.partial_correlation * own[0] > 0 and t.partial_correlation * u.partial_correlation > 0
    ), (
        t.partial_correlation,
        own,
        u.partial_correlation,
    )
    # The rule itself: the weighted correlation keeps its own sign, whatever the test's.
    rng = np.random.default_rng(23)
    m = 400
    codes = (np.arange(m) < 100).astype(np.intp)
    weights = np.where(codes == 1, 1.0, 3.0)
    Q = np.ones((m, 1)) / math.sqrt(m)
    for sign in (1.0, -1.0):
        number = rng.standard_normal(m) + 0.5 * sign * codes
        test = _gt.IndependenceTest(
            x="v", y="x", given=[], state="tested", partial_correlation=-0.3 * sign, strength=0.3
        )
        _gt._weighted_strength(test, Q, codes, 2, number, weights, None, 400)
        g = codes - np.average(codes, weights=weights)
        e = number - np.average(number, weights=weights)
        size = np.sum(weights * g * e) / math.sqrt(
            np.sum(weights * g * g) * np.sum(weights * e * e)
        )
        assert size * sign > 0 and test.partial_correlation == pytest.approx(size), sign


def test_the_signed_correlation_has_the_sign_all_the_rows_give_where_the_test_weighs_a_stratum_less(
    monkeypatch,
):
    """Major 2 of the sixteenth check: the published correlation took the test's sign, opposite to all the rows'.

    A group of 2400 rows of 1e5, 2000 of them in a stratum of 3000 of a held
    text column, shifted +5 there and -0.5 elsewhere: the sample of 2000
    keeps few of the other rows of that stratum, so the test weighs it far
    less than all the rows do and its correlation is negative where all the
    rows' is positive. The weighted correlation had about all the rows'
    size and was published with the test's sign, opposite to theirs in 100
    of 100 data sets. It now keeps its own sign.
    """
    monkeypatch.setattr(_gt, "_ROW_TERMS", 4_000_000)
    n = 100000
    rng = np.random.default_rng([1717, 100])
    R = np.where(np.arange(n) < 3000, "r0", "r1").astype(object)
    v = np.full(n, "b0", dtype=object)
    v[rng.choice(3000, 2000, replace=False)] = "s0"
    v[3000 + rng.choice(n - 3000, 400, replace=False)] = "s0"
    w = rng.standard_normal(n)
    shift = np.where((v == "s0") & (R == "r0"), 5.0, 0.0) - np.where(
        (v == "s0") & (R == "r1"), 0.5, 0.0
    )
    frame = pd.DataFrame({"v": v, "R": R, "x": 0.5 * w + rng.standard_normal(n) + shift})
    own = []
    weighted = _gt._weighted_strength

    def record(t, *args):
        own.append(t.partial_correlation)
        weighted(t, *args)

    monkeypatch.setattr(_gt, "_weighted_strength", record)
    t, u = _with_and_without_sample(
        monkeypatch, _graph([("R", "v"), ("R", "x")]), frame, 2000, "v", "x"
    )
    assert t.state == u.state == "contradicted" and len(own) == 1, (t.state, u.state, own)
    assert own[0] < 0.0 < u.partial_correlation, (own, u.partial_correlation)
    assert t.partial_correlation > 0.0, (t.partial_correlation, u.partial_correlation)


def test_both_tested_text_columns_with_min_rows_near_the_complete_rows_test_every_row(monkeypatch):
    """Minor 1 of the fourteenth check: the redraw took fewer rows than ``min_rows`` where all the rows test it.

    With both tested variables text and ``min_rows`` 2005 of 2010 complete
    rows, ten 30-row groups of one of them, the sample of 2005 left one
    group below 30 rows, the redraw took the 1980 rows of the others, and the
    statement read "Only 1980 complete rows; at least 2005 are needed",
    where all the rows test it. Where the groups the sample keeps hold the
    sample's size or fewer, every complete row is now tested.
    """
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 2000)
    graph = _graph([("w", "A"), ("w", "B")])
    every = []
    for seed in (1, 2, 3, 4, 5):
        rng = np.random.default_rng(seed)
        n = 2010
        w = rng.standard_normal(n)
        A = np.full(n, "a0", dtype=object)
        idx = rng.permutation(n)[:300]
        for j in range(10):
            A[idx[30 * j : 30 * (j + 1)]] = f"a{j + 1}"
        B = np.array(["b0", "b1", "b2"], dtype=object)[rng.integers(0, 3, n)]
        frame = pd.DataFrame({"A": A, "B": B, "w": w})
        t = _pair(check_graph_against_data(graph, frame, min_rows=2005), "A", "B")
        drawn = _gt._sample(frame, ["A", "B", "w"], ["A", "B"], np.arange(n), 2005, ["A", "B"])
        assert t.state != "not_tested", (seed, t.reason)
        assert t.n == (n if drawn is None else 2005), (seed, t.n)
        if drawn is None:
            every.append(seed)
            monkeypatch.setattr(_gt, "_SAMPLE_ROWS", n + 1)
            u = _pair(check_graph_against_data(graph, frame, min_rows=2005), "A", "B")
            monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 2000)
            assert u.n == n and t.p_value == pytest.approx(u.p_value, rel=1e-12, abs=0.0), seed
    # The review's case: the sample of seed 3 leaves a group below 30 rows.
    assert every == [3]


def test_the_strength_with_rows_added_weighs_each_row_by_the_rows_it_stands_for(monkeypatch):
    """Minor 3 of the fourteenth check: the added rows weighed a small group's part of the spread too much.

    The statistic with the added rows, spread over all the rows the sample
    is drawn from, kept the variance of the test's rows, where a shifted
    small group weighs about 1 / f more than among all the rows (f the
    sample's share): a 150-row group of 1e5 rows shifted 1.6 SD, a sample
    of 2000, read 0.873 of the strength all the rows give (a 300-row group
    shifted 1.2 SD: 0.832). From then on it read that variance on the
    sample's own rows (0.976 and 0.934), which the fifteenth check found
    inflated where the held variables place small groups. Each row now weighs the rows it
    stands for, in the sums and in the fit of the shares and the number.
    """
    n = 100000
    monkeypatch.setattr(_gt, "_ROW_TERMS", 4_000_000)
    graph = _graph([("w", "v"), ("w", "x")])
    for seed, k, delta in ((449, 150, 1.6), (443, 300, 1.2)):
        frame = _small_group_frame(np.random.default_rng(seed), n, k, delta, two=True)
        t, u = _with_and_without_sample(monkeypatch, graph, frame, 2000, "v", "x")
        assert t.test == u.test == "group_score" and t.n > 2000, (seed, t.test, u.test, t.n)
        assert 0.9 < t.strength / u.strength < 1.1, (seed, t.strength, u.strength)


def _held_small_groups(seed, n, k, delta):
    """w -> v and w -> x: v two groups b0, b1 by w and two groups s0, s1 of ``k`` rows each, the 2k rows highest
    in w + 0.5 N(0, 1); x shifted by ``delta`` in s0."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n)
    v = np.where(rng.random(n) < 1 / (1 + np.exp(-0.6 * w)), "b0", "b1").astype(object)
    top = np.argsort(-(w + 0.5 * rng.standard_normal(n)))[: 2 * k]
    v[top[:k]] = "s0"
    v[top[k:]] = "s1"
    x = 0.5 * w + rng.standard_normal(n) + delta * (v == "s0")
    return pd.DataFrame({"w": w, "v": v, "x": x})


def test_the_strength_with_rows_added_tracks_all_the_rows_where_the_held_variables_place_small_groups(
    monkeypatch,
):
    """Blocker of the fifteenth check: the plain ratio inflated the strength up to 2.3 times all the rows'.

    Two groups of 1500 rows sit where a held number is highest, one shifted
    1.3 SD. The ratio of the statistic's variance over all the test's rows
    to that over the sample's rows measured how their fitted shares differ,
    not the variance it was meant to undo: on 1e5 rows with a sample of
    2000 the strength read 1.797 and 1.923 times all the rows' (0.1848
    against 0.1029, 0.2097 against 0.109), and a weak link of 0.5 SD read
    0.0729 without the remark that all the rows write (0.041). Each row
    now weighs the rows it stands for: 1.07 and 1.036 times all the rows',
    and the remark is written as all the rows write it.
    """
    monkeypatch.setattr(_gt, "_ROW_TERMS", 4_000_000)
    graph = _graph([("w", "v"), ("w", "x")])
    for seed in (463, 467):
        frame = _held_small_groups(seed, 100000, 1500, 1.3)
        t, u = _with_and_without_sample(monkeypatch, graph, frame, 2000, "v", "x")
        assert t.n > 2000 and u.n == 100000 and t.p_value < 1e-100, (seed, t.n, u.n, t.p_value)
        assert 0.85 < t.strength / u.strength < 1.2, (seed, t.strength, u.strength)
    frame = _held_small_groups(479, 100000, 1500, 0.5)
    t, u = _with_and_without_sample(monkeypatch, graph, frame, 2000, "v", "x")
    assert t.state == u.state == "contradicted" and u.strength < 0.05, (t.state, u.strength)
    assert t.reason == u.reason and t.reason.startswith("A weak link"), (t.strength, t.reason)


def test_the_weighted_ranks_are_the_ranks_of_the_rows_each_row_stands_for():
    """Minor 1 of the fifteenth check: a shifted small group's ranks were compressed among the test's rows.

    A small group that the added rows make a larger share of the test's rows
    than of all the rows took ranks compressed toward the middle, so where
    the test reads ranks the strength read 0.968 of all the rows' (a
    200-row group of 1e6 rows shifted 6 SD) and the weak-link remark was
    written where all the rows write none in 33 of 80 data sets. Each row
    now takes the place it has among the rows it stands for: a row of
    weight w is placed as its w copies are on average, ties at their mean.
    """
    rng = np.random.default_rng(29)
    values = np.round(rng.standard_normal(300), 1)
    weights = rng.integers(1, 5, 300).astype(float)
    scores = _gt._weighted_rank_scores(values, weights)
    copies = np.repeat(values, weights.astype(int))
    owner = np.repeat(np.arange(300), weights.astype(int))
    place = (stats.rankdata(copies) - 0.5) / len(copies)
    expected = np.bincount(owner, place) / weights
    assert stats.norm.cdf(scores) == pytest.approx(expected, rel=1e-12, abs=1e-15)
    # Equal weights give the unweighted scores.
    assert _gt._weighted_rank_scores(values, np.full(300, 7.0)) == pytest.approx(
        _gt._rank_scores(values), rel=1e-12, abs=1e-12
    )


def test_a_few_values_far_out_are_left_out_before_they_set_the_bar_of_the_huber_fit():
    """Major 1 of the fifteenth check: a sentinel set the bar below which a Huber fit counted as collapsed.

    The bar is 1e-9 times the standard deviation of the values, which one
    value 1e12 times their spread sets: the robust fit then took the
    least-squares residual, and a contradicted statement read consistent
    (main's chain data, 500 rows: one value of x times 1e12, p 0.919; five
    times 1e11, p 0.155). Such values are left out first (``_far_bound``),
    so the statement reads as with those cells empty. In the fifteenth
    check's fix the bar came from the values clipped to their 1% and 99%
    quantiles instead, which missed a collapse to a tiny step (the next
    test); five values are as many as the far rule leaves out at 500 rows.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    m = x + rng.normal(size=500)
    y = m + x + rng.normal(size=500)
    graph = _graph([("x", "m"), ("m", "y")])
    for k, big in ((1, 1e12), (1, 1e14), (5, 1e11), (5, 1e12)):
        frame = pd.DataFrame({"x": x.copy(), "m": m, "y": y})
        frame.loc[: k - 1, "x"] *= big
        empty = pd.DataFrame({"x": x.copy(), "m": m, "y": y})
        empty.loc[: k - 1, "x"] = np.nan
        result = check_graph_against_data(graph, frame)
        (t,) = result.tests
        (e,) = check_graph_against_data(graph, empty).tests
        assert t.state == e.state == "contradicted" and t.n == e.n == 500 - k, (k, big, t.p_value)
        assert t.p_value == pytest.approx(e.p_value, rel=1e-9), (k, big)
        assert any(f"'x' ({k} of 500 rows)" in w for w in result.warnings), result.warnings


def test_a_huber_fit_collapsed_to_a_tiny_step_leaves_the_least_squares_residual(monkeypatch):
    """Minor 2 of the sixteenth check: the clipped bar missed a collapse where the 1% to 99% band holds a tiny step.

    600 rows, a 30-row group: 98% of a number 5, 1.2% 5 + 1e-7, 0.8% 5 +
    U(1, 5). The fifteenth check's fix took the bar of the Huber fit from
    the values clipped to their 1% and 99% quantiles, which the tiny step
    alone sets here, so a fit collapsed to rounding kept reweighting and the
    ranks the test reads followed rounding: a 1e-15 relative change of the
    terms moved 589 to 597 of the 600 ranks in 8 of 12 data sets (591 to
    596 on Linux), and p with them (0.534 to 0.128). The bar is the standard deviation of all
    the values again (the far rule leaves out the sentinels it guarded
    against), and the ranks stay the same in 12 of 12. Until the
    seventeenth check this test counted equal p-values (11 of 12): the
    draws are seeded by the observed statistic, whose last bits such a
    change moves with every rank the same, and on a Linux runner 2 of 12
    p-values moved by 0.007 and 0.011, so it read 10 and failed.
    """
    graph = _graph([("w", "x"), ("w", "y")])
    basis = _gt._basis
    rank_scores = _gt._rank_scores

    def changed(R, *args, **kwargs):
        noise = np.random.default_rng(12345).standard_normal(R.shape)
        return basis(np.asfortranarray(R * (1.0 + 1e-15 * noise)), *args, **kwargs)

    def ranks_of(frame, chosen_basis):
        read = []

        def recorded(values):
            read.append(stats.rankdata(values))
            return rank_scores(values)

        monkeypatch.setattr(_gt, "_rank_scores", recorded)
        monkeypatch.setattr(_gt, "_basis", chosen_basis)
        _pair(check_graph_against_data(graph, frame), "x", "y")
        monkeypatch.setattr(_gt, "_rank_scores", rank_scores)
        monkeypatch.setattr(_gt, "_basis", basis)
        return read

    same = 0
    for seed in range(12):
        rng = np.random.default_rng([359, seed])
        n = 600
        w = rng.standard_normal(n)
        u = rng.random(n) + 0.003 * w
        y = np.where(u > 0.992, 5.0 + rng.uniform(1, 5, n), np.where(u > 0.98, 5.0 + 1e-7, 5.0))
        frame = pd.DataFrame(
            {
                "w": w,
                "y": y,
                "x": rng.permutation(np.array(["p"] * (n - 30) + ["q"] * 30, dtype=object)),
            }
        )
        a, b = ranks_of(frame, basis), ranks_of(frame, changed)
        same += len(a) == len(b) > 0 and all(np.array_equal(r, t) for r, t in zip(a, b))
    assert same == 12, same


def test_a_value_far_out_is_left_out_as_an_empty_cell_is():
    """Major 1 and minor 3 of the fifteenth check: values far out decided the verdict or ended the call.

    One value of the largest float in x read consistent (p 0.919 at 500
    rows, 0.354 at 20000) where the data say contradicted, as the values
    scaled with it fell to denormal numbers; one value of 1e15 in a held
    number left its adjustment without the bulk's terms and ended the whole
    call with "Eigenvalues did not converge" (17 of 3500 data sets of the
    check's fuzz). A value more than 2^26 times its column's spread from
    the median is now left out of every test that uses the column, as an
    empty cell is, and a warning counts the rows.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    m = x + rng.normal(size=500)
    y = m + x + rng.normal(size=500)
    chain = _graph([("x", "m"), ("m", "y")])
    big = np.finfo(float).max
    for column, values in (
        ("x", [big]),
        ("x", [big, -big]),
        ("y", [big]),
        ("m", [1e15]),
        ("x", [1e9]),
    ):
        frame = pd.DataFrame({"x": x, "m": m, "y": y})
        empty = frame.copy()
        for i, value in enumerate(values):
            frame.loc[i, column] = value
            empty.loc[i, column] = np.nan
        result = check_graph_against_data(chain, frame)
        (t,) = result.tests
        (e,) = check_graph_against_data(chain, empty).tests
        assert t.state == e.state == "contradicted" and t.n == e.n == 500 - len(values), column
        assert t.p_value == pytest.approx(e.p_value, rel=1e-9), (column, values)
        assert any(
            w.startswith("Rows holding a value farther from the median of its column's values")
            and f"'{column}' ({len(values)} of 500 rows)" in w
            for w in result.warnings
        ), result.warnings
    # CONTROL: a value 1e6 times the spread stays, and no warning is written.
    frame = pd.DataFrame({"x": x, "m": m, "y": y})
    frame.loc[0, "x"] = 1e6
    result = check_graph_against_data(chain, frame)
    assert result.tests[0].n == 500 and not any("farther from" in w for w in result.warnings)
    # The held number of the fuzz data that ended the call: every statement as with the cell empty.
    graph = _graph([("w", "v"), ("w", "x"), ("w", "m"), ("m", "y"), ("v", "y"), ("x", "m")])
    rng = np.random.default_rng(18000046)
    n = int(rng.integers(200, 3001))
    w = rng.standard_normal(n)
    groups = int(rng.integers(2, 7))
    v = np.array([f"g{j}" for j in range(groups)], dtype=object)[rng.integers(0, groups, n)]
    if rng.random() < 0.5:
        v[rng.choice(n, int(rng.integers(30, 41)), replace=False)] = "rare"
    x = 0.5 * w + rng.standard_normal(n)
    m = x + 0.3 * w + rng.standard_normal(n)
    y = m + 0.4 * (v == "g1") + rng.standard_normal(n) + rng.normal(0, 1) * x * (rng.random() < 0.3)
    frame = pd.DataFrame({"w": w, "v": v, "x": x, "m": m, "y": y})
    empty = frame.copy()
    frame.loc[2, "x"] = 1e15
    empty.loc[2, "x"] = np.nan
    tests = check_graph_against_data(graph, frame).tests
    expected = check_graph_against_data(graph, empty).tests
    assert len(tests) == 4 and all(a.state != "not_tested" for a in tests)
    for a, b in zip(tests, expected):
        assert (a.x, a.y, a.state, a.n) == (b.x, b.y, b.state, b.n)
        assert a.p_value == pytest.approx(b.p_value, rel=1e-9)


def _amounts(n, share, seed=0):
    """A column of computed amounts: most rows settled (paid minus invoiced, 0 or a float residue near 1e-14), ``share`` open with real amounts that follow ``region`` and ``size``."""
    rng = np.random.default_rng([17, seed])
    size = rng.normal(size=n)
    region = np.array(["north", "south", "west"], dtype=object)[rng.integers(0, 3, n)]
    k = rng.integers(2, 8, n)
    items = np.round(rng.uniform(1, 100, (n, 8)), 2)
    mask = np.arange(8)[None, :] < k[:, None]
    paid = np.zeros(n)
    for j in range(8):
        paid = paid + np.where(mask[:, j], items[:, j], 0.0)
    amount = paid - np.round(np.where(mask, items, 0.0).sum(axis=1), 2)
    chance = share * np.where(region == "south", 2.0, 0.5) * np.exp(0.3 * size) / np.exp(0.045)
    is_open = rng.random(n) < np.clip(chance, 0, 1)
    real = np.round(np.exp(rng.normal(4 + 0.8 * (region == "south") + 0.3 * size, 1.0)), 2)
    return pd.DataFrame({"size": size, "region": region, "open": np.where(is_open, real, amount)})


def test_real_values_beside_float_residues_are_not_read_as_codes(monkeypatch):
    """Major 1 of the sixteenth check, and the major of the eighteenth: real values beside float residues.

    A column of computed amounts, most rows 0 or a float residue near 1e-14
    and the open ones real: its median distance is a residue (2.84e-14), so
    every real amount lies beyond 2^26 times it. Until the sixteenth check
    they were left out and a contradicted statement read consistent (20000
    rows, 5% open: p 0.637 where all the rows give 2.96e-105). From then to
    the eighteenth check a clipped spread kept them, and codes in more rows
    than the clip were kept with it, so other data read wrong verdicts. Such
    values can be codes or real amounts, and the data cannot tell which:
    where more of them than 5 or 0.1% of the column lie that far, the
    statement is not tested, with its reason. Where fewer do, they are left
    out with a warning that names the price: a link they carry is not
    tested. Three sentinels among 280 values are left out, as with those
    cells empty; a lognormal column of sigma 5 on 1e5 rows loses its 25
    values that far.
    """
    graph = _graph([("size", "region"), ("size", "open")])
    for share in (0.05, 0.005):
        frame = _amounts(20000, share)
        result = check_graph_against_data(graph, frame)
        t = _pair(result, "region", "open")
        k = int(np.sum(frame["open"].abs() > 1e-9))
        assert t.state == "not_tested" and t.p_value is None, (share, t.state, t.p_value)
        assert t.reason.startswith(
            "Values lying farther from the median of a column's values than"
        ), t.reason
        assert f"'open' ({k} of 20000 rows)" in t.reason, (k, t.reason)
        assert not any("farther from" in w for w in result.warnings), result.warnings
    # Fewer real amounts than the cap: left out, and the warning says a link they carry is not tested.
    frame = _amounts(20000, 0.0005)
    result = check_graph_against_data(graph, frame)
    t = _pair(result, "region", "open")
    k = int(np.sum(frame["open"].abs() > 1e-9))
    assert 0 < k <= 20 and t.state != "not_tested" and t.n == 20000 - k, (k, t.state, t.n)
    (warning,) = [w for w in result.warnings if w.startswith("Rows holding a value farther")]
    assert f"'open' ({k} of 20000 rows)" in warning and "a link they carry is not tested" in warning
    # A heavy tail: lognormal of sigma 5 on 1e5 rows, its 25 values that far are left out.
    tail = np.exp(5 * np.random.default_rng(0).standard_normal(100000))
    bound = _gt._far_bound(tail)
    assert bound is not None and int(_gt._far_rows(tail, bound).sum()) == 25
    # Three sentinels among 280 values: left out as with those cells empty.
    rng = np.random.default_rng(0)
    x = rng.normal(size=280)
    m = x + rng.normal(size=280)
    y = m + x + rng.normal(size=280)
    chain = _graph([("x", "m"), ("m", "y")])
    frame = pd.DataFrame({"x": x, "m": m, "y": y})
    empty = frame.copy()
    frame.loc[:2, "x"] = 1e15
    empty.loc[:2, "x"] = np.nan
    result = check_graph_against_data(chain, frame)
    (t,) = result.tests
    (e,) = check_graph_against_data(chain, empty).tests
    assert t.state == e.state == "contradicted" and t.n == e.n == 277, (t.state, t.n, t.p_value)
    assert t.p_value == pytest.approx(e.p_value, rel=1e-9)
    assert any("'x' (3 of 280 rows)" in w for w in result.warnings), result.warnings


def _chain(n, link, column, k, code, kind="normal"):
    """Main's chain x -> m -> y on ``n`` rows (y = m + noise, plus x where ``link``), the first ``k`` values of ``column`` set to ``code``; also the frame with those cells empty. ``kind`` "int": x in integer steps."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    if kind == "int":
        x = np.round(3 * x)
    m = x + rng.normal(size=n)
    y = m + rng.normal(size=n) + (x if link else 0.0)
    frame = pd.DataFrame({"x": x, "m": m, "y": y})
    empty = frame.copy()
    frame.loc[: k - 1, column] = code
    empty.loc[: k - 1, column] = np.nan
    return frame, empty


def test_a_statement_that_reads_a_number_with_more_values_far_out_than_the_cap_is_not_tested():
    """The majors of the seventeenth and eighteenth checks: codes far out in more rows than the cap.

    Codes far out in a held number broke the arithmetic of the adjustment
    and a true statement read contradicted (main's chain, x _||_ y | m: six
    of 1e15 among 500 values of m, p 4.5e-105 where those cells empty give
    0.424); in a tested number they set the bar of its Huber fit and a link
    read consistent (six of 1e12 among 500 values of x: p 0.537 where those
    cells empty give 6.3e-36), also where the values repeat (x in integer
    steps). Such values can be codes or a column's own values, and the data
    cannot tell which: where more than 5 of a column's values, or 0.1% of
    them, lie farther than 2^26 times its median distance, every statement
    that reads the column is not tested, with that reason, and nothing is
    published as consistent or contradicted. At the cap they are left out,
    as those cells empty, and the warning names them.
    """
    graph = _graph([("x", "m"), ("m", "y")])
    for n, link, column, k, code, kind in (
        (500, False, "m", 6, 1e15, "normal"),
        (500, False, "m", 10, 1e12, "normal"),
        (2000, False, "m", 40, 1e15, "normal"),
        (500, True, "x", 6, 1e12, "normal"),
        (2000, True, "x", 40, 1e12, "int"),
        (2000, True, "x", 6, np.finfo(float).max, "normal"),
        (2000, True, "y", 6, -1e15, "normal"),
    ):
        frame, _ = _chain(n, link, column, k, code, kind)
        result = check_graph_against_data(graph, frame)
        (t,) = result.tests
        assert t.state == "not_tested" and t.p_value is None and t.strength is None, (n, column, k)
        assert t.reason.startswith(
            "Values lying farther from the median of a column's values than"
        ), t.reason
        assert t.reason.endswith(f"so this test does not apply: '{column}' ({k} of {n} rows)."), (
            t.reason
        )
        assert not any("farther from" in w for w in result.warnings), result.warnings
    for n, link, column, k, code, kind in (
        (500, False, "m", 5, 1e15, "normal"),
        (2000, True, "x", 5, 1e12, "int"),
    ):
        frame, empty = _chain(n, link, column, k, code, kind)
        result = check_graph_against_data(graph, frame)
        (t,) = result.tests
        (e,) = check_graph_against_data(graph, empty).tests
        assert t.state == e.state != "not_tested" and t.n == e.n == n - k, (n, k, t.state)
        assert t.p_value == pytest.approx(e.p_value, rel=1e-9), (n, k)
        assert any(f"'{column}' ({k} of {n} rows)" in w for w in result.warnings), result.warnings


def test_the_far_warning_counts_finite_rows_and_a_column_with_too_many_far_values_stops_its_statements():
    """The far warning and the reason, where a number is held in one statement and tested in another.

    Until the eighteenth check a row holding an infinite value was counted
    in the warning on values far out too (three values of 1e15 and one
    infinite value: "4 of 2000 rows"). Six such values among 2000 are more
    than the cap: every statement that reads the column is not tested, held
    or tested, and a statement without it is tested. The infinite warning
    then names no column: no compared statement read m (until the twentieth
    check it named m's row).
    """
    rng = np.random.default_rng(5)
    x = rng.normal(size=2000)
    m = x + rng.normal(size=2000)
    graph = _graph([("x", "m"), ("m", "y")], nodes=["z"])
    for k in (3, 6):
        frame = pd.DataFrame(
            {"x": x, "m": m.copy(), "y": m + rng.normal(size=2000), "z": rng.normal(size=2000)}
        )
        frame.loc[: k - 1, "m"] = 1e15
        frame.loc[10, "m"] = np.inf
        result = check_graph_against_data(graph, frame)
        reading = [t for t in result.tests if "m" in (t.x, t.y, *t.given)]
        assert len(reading) == 3 and _pair(result, "x", "z").state != "not_tested"
        far = [w for w in result.warnings if w.startswith("Rows holding a value farther")]
        infinite = [w for w in result.warnings if w.startswith("Rows holding an infinite value")]
        if k == 3:
            assert [t.n for t in reading] == [2000 - 4] * 3
            assert len(far) == 1 and "'m' (3 of 2000 rows)" in far[0]
            assert len(infinite) == 1 and "'m' (1 of 2000 rows)" in infinite[0]
        else:
            assert all(
                t.state == "not_tested" and "'m' (6 of 2000 rows)" in t.reason for t in reading
            )
            assert not far and not infinite, result.warnings


def _half(n, real, codes, code, tested, seed=0):
    """Main's chain with m (or a tested x linked to y) 0 but for a share ``real`` of real values, codes ``code`` in a share ``codes`` of the rows; also the frame with the code cells empty."""
    rng = np.random.default_rng([2020, 5, seed])
    x = rng.normal(size=n)
    is_real = rng.random(n) < real
    m = np.where(is_real, np.exp(x + 0.5 * rng.normal(size=n)), 0.0)
    y = 2.0 * m + rng.normal(size=n)
    is_code = rng.random(n) < codes
    if tested:
        x = np.where(is_real, np.exp(rng.normal(size=n)), 0.0)
        m = rng.normal(size=n)
        y = m + 2.0 * x + rng.normal(size=n)
    column = "x" if tested else "m"
    frame = pd.DataFrame({"x": x, "m": m, "y": y})
    frame.loc[is_code, column] = code
    empty = frame.copy()
    empty.loc[is_code, column] = np.nan
    return frame, empty, column, int(is_code.sum())


def test_codes_that_set_the_spread_beside_a_value_holding_half_the_column_make_the_statement_not_tested():
    """Major of the nineteenth check: codes beside a value that holds half a column or more set its spread.

    Where half the values or more equal the median, the spread is the
    median of the other distances, and codes that fill half of those other
    values, or half the rows, set it: nothing counted as far, the codes
    stayed in the arithmetic and verdicts were wrong (main's chain, m 0 but
    for 5% real values and 6% codes of 1e12 among 20000 rows: the true
    statement read contradicted, p 0.0066; a tested x with 1% real values
    and 1.2% codes among 20000 lost the link, p 0.503 where those cells
    empty give 4.1e-131). A value that holds half the
    values or more is now peeled off and the others read by their own median
    and spread, again while one value holds half: the codes lie far, more
    than the cap, and the statement is not tested, its reason counting them.
    The value is found among the two middle values: with the largest float
    in 60% of the rows their mean overflows. Codes of 1e20 in 56% of the
    rows beside zeros and 4% real values, and codes in 60% of a 0/1 column,
    are found too. A column of 60% zeros and lognormal values is read as
    before.
    """
    graph = _graph([("x", "m"), ("m", "y")])
    for n, real, codes, code, tested in (
        (2000, 0.05, 0.6, 1e20, False),
        (20000, 0.05, 0.06, 1e12, False),
        (2000, 0.05, 0.3, 1e20, False),
        (20000, 0.01, 0.012, 1e12, True),
        (2000, 0.02, 0.03, 1e12, True),
        (2000, 1.0, 0.6, np.finfo(float).max, False),
        (2000, 1.0, 0.6, np.finfo(float).max, True),
        (2000, 0.04, 0.56, 1e20, False),
    ):
        frame, _, column, k = _half(n, real, codes, code, tested)
        (t,) = check_graph_against_data(graph, frame).tests
        assert t.state == "not_tested" and t.p_value is None, (n, codes, t.state, t.p_value)
        assert t.reason.endswith(f"so this test does not apply: '{column}' ({k} of {n} rows)."), (
            t.reason
        )
    # Codes in 60% of a 0/1 column: the zeros' level beside them is a spread of values, not rounding.
    rng = np.random.default_rng(22)
    x = rng.normal(size=2000)
    m = (x + rng.normal(size=2000) > np.quantile(x, 0.7)).astype(float)
    frame = pd.DataFrame({"x": x, "m": m, "y": 2.0 * m + rng.normal(size=2000)})
    codes = rng.random(2000) < 0.6
    for code in (1e15, 9.96921e36):
        frame["m"] = np.where(codes, code, m)
        (t,) = check_graph_against_data(graph, frame).tests
        assert t.state == "not_tested" and t.reason.endswith(
            f"so this test does not apply: 'm' ({int(codes.sum())} of 2000 rows)."
        ), (code, t.state, t.reason)
    # Ordinary: 60% zeros and lognormal values of sigma 2, held: tested, nothing left out.
    rng = np.random.default_rng(7)
    x = rng.normal(size=20000)
    m = np.where(rng.random(20000) < 0.6, 0.0, np.exp(x + 2.0 * rng.normal(size=20000)))
    frame = pd.DataFrame({"x": x, "m": m, "y": np.log1p(m) + rng.normal(size=20000)})
    result = check_graph_against_data(graph, frame)
    assert result.tests[0].state != "not_tested" and result.tests[0].n == 20000
    assert _gt._far_bound(frame["m"].to_numpy()) is None
    assert not any("farther from" in w for w in result.warnings), result.warnings


def test_the_far_warning_names_only_columns_that_a_compared_statement_read():
    """Minor 1 of the nineteenth check: the far warning named a column that no compared statement read.

    Main's chain with six codes of 1e15 in m, more than the cap, and three
    of 1e12 in x: the only statement reads m and is not tested, yet the far
    warning said x's three rows were left out of each test that uses x. It
    now names a column only where a statement that reads it was compared;
    with an isolated z, x _||_ z is compared and the warning names x.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    m = x + rng.normal(size=2000)
    frame = pd.DataFrame(
        {"x": x, "m": m, "y": m + rng.normal(size=2000), "z": rng.normal(size=2000)}
    )
    frame.loc[:5, "m"] = 1e15
    frame.loc[10:12, "x"] = 1e12
    result = check_graph_against_data(_graph([("x", "m"), ("m", "y")]), frame.drop(columns="z"))
    (t,) = result.tests
    assert t.state == "not_tested" and "'m' (6 of 2000 rows)" in t.reason, t.reason
    assert not any(w.startswith("Rows holding a value farther") for w in result.warnings), (
        result.warnings
    )
    result = check_graph_against_data(_graph([("x", "m"), ("m", "y")], nodes=["z"]), frame)
    assert _pair(result, "x", "z").state != "not_tested"
    (warning,) = [w for w in result.warnings if w.startswith("Rows holding a value farther")]
    assert "'x' (3 of 2000 rows)" in warning and "'m'" not in warning, warning


def _zero_one(n, zeros, tested, seed):
    """Main's chain with m a 0/1 column (a share ``zeros`` of 0) that y follows, or a tested 0/1 x linked to y; the column's name."""
    rng = np.random.default_rng([21, seed])
    x = rng.normal(size=n)
    if tested:
        b = (rng.random(n) > zeros).astype(float)
        m = rng.normal(size=n)
        return pd.DataFrame({"x": b, "m": m, "y": m + b + rng.normal(size=n)}), "x"
    b = (x + rng.normal(size=n) > np.quantile(x, zeros)).astype(float)
    return pd.DataFrame({"x": x, "m": b, "y": 2.0 * b + rng.normal(size=n)}), "m"


def test_a_float_residue_beside_a_value_holding_half_the_column_sets_no_bound():
    """Major 1 of the twentieth check: one float residue in a 0/1 column made it not tested.

    With its zeros peeled off, the rest of a 0/1 column is its ones, and one
    of them stored as 0.9999999999999999 (or 1 + 2^-52) made the spread of
    the rest that residue's distance: every zero, the column's median, lay
    farther than 2^26 times it, and each statement that read the column was
    not tested, its reason counting the zeros (2000 rows, 1153 zeros: "'m'
    (1153 of 2000 rows)" where the exact column reads consistent, p 0.249).
    A level after the first now gives no bound where its spread is at most
    2^-40 of its median's magnitude: the column reads as the exact one, held
    or tested. Computed values that are rounding of one value beside half
    zeros (5 as (k * 0.005) / k * 1000, 0.3 as 0.1 * 3) set no bound either.
    The mirror, whose ones hold half and one zero is 0.1 * 3 - 0.3, stays
    not tested: the zeros' median is 0, their spread of 5.55e-17 is more
    than 2^-40 of it, and every one lies farther from that median than 2^26
    times that spread, as the reason says (1100 ones: "'m' (1100 of 2000
    rows)", where the exact column reads consistent, p 0.108).
    """
    graph = _graph([("x", "m"), ("m", "y")])
    for n, zeros, tested, seed in (
        (2000, 0.6, False, 0),
        (2000, 0.6, True, 2),
        (20000, 0.9, False, 3),
    ):
        exact, column = _zero_one(n, zeros, tested, seed)
        (e,) = check_graph_against_data(graph, exact).tests
        assert e.state != "not_tested" and e.n == n, (n, tested, e.state)
        for residue in (0.9999999999999999, 1.0000000000000002):
            frame = exact.copy()
            frame.loc[int(np.flatnonzero(exact[column].to_numpy() == 1.0)[0]), column] = residue
            assert _gt._far_bound(frame[column].to_numpy()) is None, (n, tested, residue)
            result = check_graph_against_data(graph, frame)
            (t,) = result.tests
            assert t.state == e.state and t.n == n, (n, tested, residue, t.state, t.reason)
            if not tested:
                assert t.p_value == pytest.approx(e.p_value, rel=1e-9), (n, residue)
            assert not any("farther" in w for w in result.warnings), result.warnings
    k = np.arange(1, 10001)
    rng = np.random.default_rng(21)
    for values in (
        np.where(rng.random(10000) < 0.6, 0.0, (k * 0.005) / k * 1000),
        np.where(rng.random(10000) < 0.9, 0.0, np.where(rng.random(10000) < 0.5, 0.1 * 3, 0.3)),
    ):
        assert len(set(values.tolist())) >= 3 and _gt._far_bound(values) is None
    # The mirror: not tested, and the reason is true of the rows it counts.
    for n, zeros, tested, seed in ((2000, 0.4, False, 0), (2000, 0.4, True, 2)):
        exact, column = _zero_one(n, zeros, tested, seed)
        frame = exact.copy()
        frame.loc[int(np.flatnonzero(exact[column].to_numpy() == 0.0)[0]), column] = 0.1 * 3 - 0.3
        values = frame[column].to_numpy()
        ones = values == 1.0
        left = values[~ones]
        assert 2 * int(ones.sum()) >= n and np.median(left) == 0.0
        spread = _gt._spread(left)
        assert spread > 2.0**-40 * abs(np.median(left))
        assert np.all(np.abs(values[ones] - np.median(left)) > _gt._FAR * spread)
        (t,) = check_graph_against_data(graph, frame).tests
        assert t.state == "not_tested", (n, tested, t.state)
        assert t.reason.endswith(
            f"so this test does not apply: '{column}' ({int(ones.sum())} of {n} rows)."
        ), t.reason
        assert "(unless their spread is at most 2^-40 of their median's size)" in t.reason


def test_the_infinite_warning_names_only_columns_that_a_compared_statement_read():
    """Minor 1 of the twentieth check: the infinite warning named a column that no compared statement read.

    Main's chain with six codes of 1e15 in m, more than the cap, and an
    infinite value in x: the only statement reads m and is not tested, yet
    the warning said x's row was left out of each test that uses x. It now
    names a column only where a statement that reads it was compared, as the
    far warning does: with an isolated z, x _||_ z is compared and the
    warning names x, not m, whose own infinite value no compared statement read.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    m = x + rng.normal(size=2000)
    frame = pd.DataFrame(
        {"x": x, "m": m, "y": m + rng.normal(size=2000), "z": rng.normal(size=2000)}
    )
    frame.loc[:5, "m"] = 1e15
    frame.loc[6, "m"] = np.inf
    frame.loc[7, "x"] = np.inf
    result = check_graph_against_data(_graph([("x", "m"), ("m", "y")]), frame.drop(columns="z"))
    (t,) = result.tests
    assert t.state == "not_tested" and "'m' (6 of 2000 rows)" in t.reason, t.reason
    assert not any("infinite" in w for w in result.warnings), result.warnings
    result = check_graph_against_data(_graph([("x", "m"), ("m", "y")], nodes=["z"]), frame)
    compared = _pair(result, "x", "z")
    assert compared.state != "not_tested" and compared.n == 1999, (compared.state, compared.n)
    (warning,) = [w for w in result.warnings if w.startswith("Rows holding an infinite value")]
    assert "'x' (1 of 2000 rows)" in warning and "'m'" not in warning, warning


def test_the_far_reason_names_the_values_it_measures_against_and_each_column():
    """Major 2 of the twentieth check and minor 2 of the nineteenth: what the far reason says.

    It named the column's median and spread, but codes of 1e20 in 60% of a
    column's rows are its median: they lie far from the values left once
    they are set aside, measured by those values' spread. It also called
    the values beyond the cap codes and kept the singular with several
    columns. It now names the median and spread of a column's values or of
    the values left each time a value that holds half of them is set aside,
    and it lists each column with its count.
    """
    graph = _graph([("x", "m"), ("m", "y")])
    frame, _, column, k = _half(2000, 1.0, 0.6, 1e20, False)
    values = frame[column].to_numpy()
    codes = values == 1e20
    left = values[~codes]
    assert np.median(values) == 1e20 and int(codes.sum()) == k
    assert np.all(np.abs(values[codes] - np.median(left)) > _gt._FAR * _gt._spread(left))
    (t,) = check_graph_against_data(graph, frame).tests
    assert t.state == "not_tested" and t.reason.startswith(
        "Values lying farther from the median of a column's values than 67 million times their "
        "spread, or from that of the values left each time a value that holds half of them is set aside"
    ), t.reason
    assert t.reason.endswith(f"so this test does not apply: '{column}' ({k} of 2000 rows)."), (
        t.reason
    )
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    m = x + rng.normal(size=2000)
    frame = pd.DataFrame({"x": x, "m": m, "y": m + rng.normal(size=2000)})
    frame.loc[:5, "m"] = 1e15
    frame.loc[10:49, "x"] = 1e12
    (t,) = check_graph_against_data(graph, frame).tests
    assert t.state == "not_tested" and t.reason.endswith(
        "so this test does not apply: 'm' (6 of 2000 rows), 'x' (40 of 2000 rows)."
    ), t.reason
    assert "than can be left out (5, or 0.1% of its values where that is more)" in t.reason
    assert "(unless their spread is at most 2^-40 of their median's size)" in t.reason
    assert "as codes" not in t.reason and "the column's median" not in t.reason


def test_one_statement_whose_linear_algebra_fails_leaves_the_others_tested(monkeypatch):
    """Minor 3 of the fifteenth check: a failure of the linear algebra in one statement ended the call.

    One value of 1e15 in a held number of the check's fuzz data left a
    statement's adjustment without its intercept, its fitted shares were
    not numbers and ``eigh`` raised; the call raised and the platform read
    "test_graph refused" for the whole graph. That statement is now not
    tested with its reason, and the others are tested. Whether the platform's
    LAPACK fails on such values differs between machines (with the far rule
    off, these data raise on one machine and are tested in full on the CI
    runner), so the failure is injected: the first eigendecomposition of the
    call raises numpy's LinAlgError. The real values, far rule off, must
    then only never end the call.
    """
    graph = _graph([("w", "v"), ("w", "x"), ("w", "m"), ("m", "y"), ("v", "y"), ("x", "m")])
    rng = np.random.default_rng(18000046)
    n = int(rng.integers(200, 3001))
    w = rng.standard_normal(n)
    groups = int(rng.integers(2, 7))
    v = np.array([f"g{j}" for j in range(groups)], dtype=object)[rng.integers(0, groups, n)]
    if rng.random() < 0.5:
        v[rng.choice(n, int(rng.integers(30, 41)), replace=False)] = "rare"
    x = 0.5 * w + rng.standard_normal(n)
    m = x + 0.3 * w + rng.standard_normal(n)
    y = m + 0.4 * (v == "g1") + rng.standard_normal(n) + rng.normal(0, 1) * x * (rng.random() < 0.3)
    frame = pd.DataFrame({"w": w, "v": v, "x": x, "m": m, "y": y})
    frame.loc[2, "x"] = 1e15
    quadratic = _gt._quadratic
    calls = []

    def fails_once(S, s):
        calls.append(len(S))
        if len(calls) == 1:
            raise np.linalg.LinAlgError("Eigenvalues did not converge")
        return quadratic(S, s)

    monkeypatch.setattr(_gt, "_quadratic", fails_once)
    tests = check_graph_against_data(graph, frame).tests
    failed = [t for t in tests if t.reason == _gt._ARITHMETIC_FAILED]
    assert len(calls) > 1 and len(tests) == 4
    assert len(failed) == 1 and failed[0].state == "not_tested", [
        (t.x, t.y, t.reason) for t in tests
    ]
    assert (failed[0].p_value, failed[0].strength, failed[0].test) == (None, None, "")
    assert sum(t.state in ("consistent", "contradicted") for t in tests) == 3
    # The real values with the far rule off: whatever the platform's LAPACK does, the call ends with
    # each statement tested, or not tested for this reason.
    monkeypatch.setattr(_gt, "_quadratic", quadratic)
    monkeypatch.setattr(_gt, "_FAR", math.inf)
    tests = check_graph_against_data(graph, frame).tests
    assert len(tests) == 4
    assert all(
        (t.state in ("consistent", "contradicted") and math.isfinite(t.p_value))
        or (t.state == "not_tested" and t.reason == _gt._ARITHMETIC_FAILED)
        for t in tests
    ), [(t.x, t.y, t.state, t.reason) for t in tests]
    # A p-value that is not a number is not read as consistent either.
    monkeypatch.setattr(_gt, "_FAR", 2.0**26)

    def broken(S, s):
        T, df, whiten = quadratic(S, s)
        return math.nan, df, whiten

    monkeypatch.setattr(_gt, "_quadratic", broken)
    tests = check_graph_against_data(graph, frame).tests
    assert any(t.reason == _gt._ARITHMETIC_FAILED for t in tests)
    assert all(t.state == "not_tested" or math.isfinite(t.p_value) for t in tests)


def test_a_failed_linear_algebra_on_a_sample_keeps_the_count_and_a_strength_not_a_number_is_caught(
    monkeypatch,
):
    """Minor 5 of the sixteenth check: the reason lost the sample's count, and a strength that was not a number read 0.

    The call's own catch of numpy's LinAlgError wrote the reason without the
    " Counted in the random sample ..." that every other reason of a
    statement tested on a sample carries but the memory one. And the strength
    was clipped by ``max(0.0, value)``, which is 0.0 for NaN in Python, so the
    guard against a strength that is not a number could not fire: a
    statement whose weighted strength was not a number read tested, strength
    0. Both now give the reason with the count.
    """
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 2000)
    rng = np.random.default_rng(31)
    n = 20000
    w = rng.standard_normal(n)
    v = np.where(rng.random(n) < 0.5, "b0", "b1").astype(object)
    v[rng.choice(n, 150, replace=False)] = "s0"
    frame = pd.DataFrame(
        {"w": w, "v": v, "x": 0.5 * w + rng.standard_normal(n) + 1.0 * (v == "s0")}
    )
    graph = _graph([("w", "v"), ("w", "x")])
    counted = " Counted in the random sample of 2000 of its 20000 complete rows"
    # CONTROL: tested on the sample with the small group's rows added.
    t = _pair(check_graph_against_data(graph, frame), "v", "x")
    assert t.state == "contradicted" and t.n > 2000, (t.state, t.n, t.reason)
    quadratic = _gt._quadratic

    def fails(S, s):
        raise np.linalg.LinAlgError("Eigenvalues did not converge")

    monkeypatch.setattr(_gt, "_quadratic", fails)
    t = _pair(check_graph_against_data(graph, frame), "v", "x")
    monkeypatch.setattr(_gt, "_quadratic", quadratic)
    assert t.state == "not_tested" and t.reason.startswith(_gt._ARITHMETIC_FAILED + counted), (
        t.reason
    )
    # A weighted strength that is not a number: the test's p-value stands, the strength does not.
    weighted = _gt._weighted_strength

    def not_a_number(*args):
        def nan_quadratic(S, s):
            return (math.nan,) + quadratic(S, s)[1:]

        monkeypatch.setattr(_gt, "_quadratic", nan_quadratic)
        try:
            weighted(*args)
        finally:
            monkeypatch.setattr(_gt, "_quadratic", quadratic)

    monkeypatch.setattr(_gt, "_weighted_strength", not_a_number)
    t = _pair(check_graph_against_data(graph, frame), "v", "x")
    assert t.state == "not_tested" and t.reason.startswith(_gt._ARITHMETIC_FAILED + counted), (
        t.state,
        t.strength,
        t.reason,
    )
    assert math.isnan(_gt._strength_of(math.nan))
    assert [_gt._strength_of(a) for a in (-1.0, 0.0, 0.25, 4.0)] == pytest.approx(
        [0.0, 0.0, 0.5, 1.0]
    )


def test_a_held_number_multiplied_by_a_constant_gives_the_same_p_value(monkeypatch):
    """Minor 3 of the fifteenth check: a column of values near 1e16 ended the call; near 1e12 or 1e-12 it moved p.

    A number was scaled only where its largest magnitude lay outside 2^-60
    to 2^60. Held unscaled, its own column beside the intercept left the
    adjustment without a direction: x times 1e16 ended the call (fuzz data
    18002653), times 1e12 or 1e-12 moved p from 0.0312 to 0.0188 or 0.0103
    (2000 rows). A number whose spread lies outside 2^-10 to 2^10 is now
    scaled by a power of two to a spread near 1, so that a column times any
    constant gives the same p-value.
    """
    graph = _graph([("w", "v"), ("w", "x"), ("w", "m"), ("m", "y"), ("v", "y"), ("x", "m")])
    rng = np.random.default_rng(1)
    n = 2000
    w = rng.standard_normal(n)
    v = np.array(["g0", "g1", "g2"], dtype=object)[rng.integers(0, 3, n)]
    x = 0.5 * w + rng.standard_normal(n)
    m = x + 0.3 * w + rng.standard_normal(n)
    y = m + 0.4 * (v == "g1") + rng.standard_normal(n)
    frame = pd.DataFrame({"w": w, "v": v, "x": x, "m": m, "y": y})
    plain = check_graph_against_data(graph, frame).tests
    for column in ("m", "x"):
        for factor in (1e16, 1e12, 1e-12, 1e-200):
            scaled = frame.copy()
            scaled[column] = scaled[column] * factor
            tests = check_graph_against_data(graph, scaled).tests
            for a, b in zip(tests, plain):
                assert (a.state, a.n) == (b.state, b.n), (column, factor)
                assert a.p_value == pytest.approx(b.p_value, rel=1e-6), (column, factor, a.x, a.y)


def test_a_held_number_with_a_large_offset_gives_the_p_value_of_the_plain_column():
    """Minor 1 of the sixteenth check: a held number of small spread and large offset lost a direction of its adjustment.

    Scaled to a spread near 1, a column 1 + 1e-6 z came to 2^19 times its
    size beside the adjustment's intercept 1 and raised the bar of the
    SVD's rank rule for every term: the adjustment lost a direction and p
    moved by up to 0.809 relative (y and w given m and v turned from
    consistent, 0.0312, to contradicted, 0.00595). A number is now scaled
    by the larger of its spread and the magnitude of its median, so such a
    column, and timestamps in milliseconds held (1.7e12 + 1e4 z), give the
    p-value of the plain column.
    """
    graph = _graph([("w", "v"), ("w", "x"), ("w", "m"), ("m", "y"), ("v", "y"), ("x", "m")])
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        n = 2000
        w = rng.standard_normal(n)
        v = np.array(["g0", "g1", "g2"], dtype=object)[rng.integers(0, 3, n)]
        x = 0.5 * w + rng.standard_normal(n)
        m = x + 0.3 * w + rng.standard_normal(n)
        y = m + 0.4 * (v == "g1") + rng.standard_normal(n)
        frame = pd.DataFrame({"w": w, "v": v, "x": x, "m": m, "y": y})
        plain = check_graph_against_data(graph, frame).tests
        for column, spread, offset in (
            ("m", 1e-6, 1.0),
            ("x", 1e-6, 1.0),
            ("m", 1e-4, 47.37),
            ("m", 1e4, 1.7e12),
            ("m", 1.0, 1e6),
        ):
            moved = frame.copy()
            moved[column] = offset + spread * moved[column]
            for a, b in zip(check_graph_against_data(graph, moved).tests, plain):
                assert (a.state, a.n) == (b.state, b.n), (seed, column, offset, a.x, a.y)
                assert a.p_value == pytest.approx(b.p_value, rel=1e-4), (
                    seed,
                    column,
                    offset,
                    a.x,
                    a.y,
                )


@pytest.mark.parametrize("pair", ["one_and_one_point_zero", "zero_and_minus_zero", "true_and_one"])
def test_labels_equal_in_python_but_not_as_text_give_one_sample_in_any_order(monkeypatch, pair):
    """Minor 2 of the thirteenth check: labels that Python holds equal shared one place among the keys.

    ``pd.factorize`` of the column took 1 and 1.0, 0.0 and -0.0, or True
    and 1 for one label, which the test compares as two groups, so rows
    that differ only there were told apart by their order: p 0.4478 to
    0.6468 over six orders of the same rows. Labels are now told apart as
    text, as the test's groups are, and every order gives one p-value.
    """
    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 1000)
    rng = np.random.default_rng(431)
    n = 4000
    z = rng.integers(0, 3, n)
    first, second = {
        "one_and_one_point_zero": (1, 1.0),
        "zero_and_minus_zero": (0.0, -0.0),
        "true_and_one": (True, 1),
    }[pair]
    u = rng.random(n)
    g = np.empty(n, dtype=object)
    g[:] = [first if a < 0.3 else second if a < 0.6 else "other" for a in u]
    frame = pd.DataFrame({"g": g, "y": (rng.random(n) < 0.2 + 0.1 * z) * 1.0, "z": z * 1.0})
    graph = _graph([("z", "g"), ("z", "y")])
    base = _pair(check_graph_against_data(graph, frame), "g", "y")
    assert base.state != "not_tested" and len(base.groups["g"]) == 3 and base.n == 1000
    for seed in (1, 2, 3):
        t = _pair(
            check_graph_against_data(graph, frame.sample(frac=1.0, random_state=seed)), "g", "y"
        )
        assert t.p_value == pytest.approx(base.p_value, rel=1e-12, abs=0.0), seed


def test_one_statement_out_of_memory_leaves_the_others_tested(monkeypatch):
    """Minor 6 of the twelfth check: one statement that ran out of memory failed the whole call.

    At 1e7 rows one statement of 50 variables ended the call with
    "RuntimeError: Memory error in scipy.linalg.svd." Such a statement is
    now not tested, with the reason, and the others are tested; any other
    error still ends the call.
    """
    real = _gt._test_by_group

    def failing(t, s, *rest):
        if (t.x, t.y) == ("x", "y"):
            raise MemoryError("Unable to allocate 3.2 GiB")
        if (t.x, t.y) == ("x", "z"):
            raise RuntimeError("Memory error in scipy.linalg.svd.")
        return real(t, s, *rest)

    monkeypatch.setattr(_gt, "_test_by_group", failing)
    rng = np.random.default_rng(397)
    n = 800
    w = rng.standard_normal(n)
    frame = pd.DataFrame(
        {
            "w": w,
            **{v: c * w + rng.standard_normal(n) for v, c in (("x", 0.3), ("y", -0.2), ("z", 0.1))},
        }
    )
    r = check_graph_against_data(_graph([("w", "x"), ("w", "y"), ("w", "z")]), frame)
    out = "The memory ran out while this statement was tested, so this test does not apply."
    for a, b in (("x", "y"), ("x", "z")):
        t = _pair(r, a, b)
        assert (t.state, t.reason, t.p_value, t.test, t.n) == ("not_tested", out, None, "", 0)
    t = _pair(r, "y", "z")
    assert t.state == "consistent" and t.p_value_holm == pytest.approx(t.p_value)

    def broken(t, s, *rest):
        raise RuntimeError("something else")

    monkeypatch.setattr(_gt, "_test_by_group", broken)
    with pytest.raises(RuntimeError, match="something else"):
        check_graph_against_data(_graph([("w", "x"), ("w", "y")]), frame)


def test_the_sample_copies_only_its_own_rows(monkeypatch):
    """Minor 6 of the twelfth check: each statement copied all its rows before the sample was drawn.

    The statement's columns, their complete rows and their finite rows were
    each copied whole, and every key sorted where only the first were
    needed: a statement of 50 variables took 14166 MB at 6e6 rows. The
    complete rows are now found column by column, the first chosen by
    ``np.argpartition`` and only they copied: one statement of 38 numbers on
    200000 rows (61 MB of data) peaks at 20 MB in the memory Python traces,
    below half the data (a copy of the statement's rows alone is the data).
    """
    import tracemalloc

    monkeypatch.setattr(_gt, "_SAMPLE_ROWS", 2000)
    rng = np.random.default_rng(401)
    n = 200000
    held = [f"w{i}" for i in range(36)]
    W = rng.standard_normal((n, len(held)))
    frame = pd.DataFrame({**dict(zip(held, W.T)), "x": W[:, 0] + rng.standard_normal(n)})
    frame["y"] = W[:, 1] + rng.standard_normal(n)
    frame.loc[rng.random(n) < 0.01, "w3"] = np.nan
    del W
    data_bytes = int(frame.memory_usage(index=False).sum())
    graph = _held_graph(held)
    tracemalloc.start()
    try:
        r = check_graph_against_data(graph, frame)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    t = _pair(r, "x", "y")
    assert t.state != "not_tested" and t.n == 2000, t.reason
    assert peak < data_bytes / 2, (peak, data_bytes)


def test_a_huber_fit_that_collapses_to_rounding_leaves_the_least_squares_residual(monkeypatch):
    """Minor 3 of the eleventh check: residual ranks followed rounding where the Huber scale collapsed.

    A number of three values (88% zeros) against a 30-row group of 600, a
    number held equal: the Huber fit came to fit the zeros exactly, its
    scale fell to rounding (4.1e-16) and passed ``scale <= 0.0``, and the
    ranks of residuals equal in exact arithmetic followed rounding: a 1e-15
    relative change of the terms moved p by more than 0.01 in 12 of 100 data
    sets (by up to 0.476), and two BLAS builds differed by up to 0.218. A
    scale of at most 1e-9 of the values' spread now leaves the least-squares
    residual, and that change of the terms leaves p as it was.
    """
    found = 0
    for seed in range(12):
        rng = np.random.default_rng([359, seed])
        n = 600
        w = rng.standard_normal(n)
        u = rng.random(n) + 0.03 * w
        frame = pd.DataFrame(
            {
                "w": w,
                "y": (u > 0.90).astype(float) + (u > 0.98).astype(float),
                "x": rng.permutation(np.array(["p"] * (n - 30) + ["q"] * 30, dtype=object)),
            }
        )
        graph = _graph([("w", "x"), ("w", "y")])
        p = _pair(check_graph_against_data(graph, frame), "x", "y").p_value
        basis = _gt._basis

        def changed(R, *args, **kwargs):
            noise = np.random.default_rng(12345).standard_normal(R.shape)
            return basis(np.asfortranarray(R * (1.0 + 1e-15 * noise)), *args, **kwargs)

        monkeypatch.setattr(_gt, "_basis", changed)
        q = _pair(check_graph_against_data(graph, frame), "x", "y").p_value
        monkeypatch.setattr(_gt, "_basis", basis)
        assert q == pytest.approx(p, rel=1e-6, abs=1e-9), seed
        # The fit the residual comes from: least squares where the scale collapsed.
        Q = _gt._basis(np.column_stack([np.ones(n), w, w * w, w**3]))
        values = frame["y"].to_numpy()
        least = values - Q @ (Q.T @ values)
        robust = _gt._robust_residual(values, Q)
        collapsed = np.mean(np.abs(least - robust) < 1e-12) == 1.0
        found += collapsed
    assert found >= 1
    # CONTROL: normal values keep their Huber fit.
    rng = np.random.default_rng(361)
    w = rng.standard_normal(600)
    values = w + rng.standard_t(3, 600)
    Q = _gt._basis(np.column_stack([np.ones(600), w]))
    assert not np.allclose(_gt._robust_residual(values, Q), values - Q @ (Q.T @ values))


# ---------------------------------------------------------------- path-specific counterfactuals


@pytest.fixture(scope="module")
def two_route_data():
    """A -> M -> Y (unfair) with effect 0.8 * 0.5, A -> R -> Y (fair) with effect 0.6 * 0.5."""
    rng = np.random.default_rng(11)
    n = 3000
    a = rng.integers(0, 2, size=n)
    m = 0.8 * a + rng.normal(scale=0.5, size=n)
    r = 0.6 * a + rng.normal(scale=0.5, size=n)
    y = 0.5 * m + 0.5 * r + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"A": np.where(a == 1, "b", "a"), "M": m, "R": r, "Y": y})


EDGES = [("A", "M"), ("M", "Y"), ("A", "R"), ("R", "Y")]


def test_the_total_counterfactual_moves_along_every_route(two_route_data):
    """CONTROL: without unfair paths the change is both routes together, 0.4 + 0.3."""
    res = scm_counterfactual_fairness(two_route_data, EDGES, "A", "Y", "a", "b", n_bootstrap=0)
    assert res.path_specific is False
    assert res.mean_change == pytest.approx(0.7, abs=0.05)


def test_a_path_specific_counterfactual_moves_along_the_unfair_route_only(two_route_data):
    res = scm_counterfactual_fairness(
        two_route_data,
        EDGES,
        "A",
        "Y",
        "a",
        "b",
        n_bootstrap=50,
        unfair_paths=[["A", "M", "Y"]],
    )
    assert res.path_specific is True
    assert res.active_paths == [["A", "M", "Y"]]
    assert res.mean_change == pytest.approx(0.4, abs=0.05)
    lo, hi = res.mean_change_interval
    assert lo < res.mean_change < hi
    assert any("Path-specific" in s for s in res.assumptions)


def test_an_unfair_path_that_is_not_in_the_graph_is_refused(two_route_data):
    with pytest.raises(ValueError, match="not in the stated graph"):
        scm_counterfactual_fairness(
            two_route_data, EDGES, "A", "Y", "a", "b", n_bootstrap=0, unfair_paths=[["A", "Y"]]
        )
    with pytest.raises(ValueError, match="must run from"):
        scm_counterfactual_fairness(
            two_route_data, EDGES, "A", "Y", "a", "b", n_bootstrap=0, unfair_paths=[["M", "Y"]]
        )
    with pytest.raises(ValueError, match="No unfair path"):
        scm_counterfactual_fairness(
            two_route_data, EDGES, "A", "Y", "a", "b", n_bootstrap=0, unfair_paths=[]
        )


def test_every_path_the_unfair_arrows_form_is_listed():
    """Arrows of A -> M -> Y and A -> N -> M -> R -> Y also form A -> M -> R -> Y."""
    rng = np.random.default_rng(5)
    n = 400
    a = rng.integers(0, 2, size=n)
    nn = a + rng.normal(size=n)
    m = a + nn + rng.normal(size=n)
    r = m + rng.normal(size=n)
    y = m + r + rng.normal(size=n)
    df = pd.DataFrame({"A": a, "N": nn, "M": m, "R": r, "Y": y})
    edges = [("A", "M"), ("A", "N"), ("N", "M"), ("M", "Y"), ("M", "R"), ("R", "Y")]
    res = scm_counterfactual_fairness(
        df,
        edges,
        "A",
        "Y",
        0,
        1,
        n_bootstrap=0,
        unfair_paths=[["A", "M", "Y"], ["A", "N", "M", "R", "Y"]],
    )
    assert ["A", "M", "R", "Y"] in res.active_paths
    assert len(res.active_paths) == 4


# ---------------------------------------------------------------- the numeric code path before text, frozen
#
# origin/main at dfd6440f (graph_tests.py, SHA-1 2dc743f8): _adjustment, _residual,
# _normal_two_sided and check_graph_against_data as they were before columns stored
# as text were compared by group. Copied, not imported, so that a change to the
# library cannot also change what it is compared against. The only edits: the
# names (a _main prefix), the docstrings left out, and its constants below.

_MAIN_MAX_TESTS = 60
_MAIN_STEPS = 9
_MAIN_ROWS_PER_TERM = 20
_MAIN_MAX_PRODUCT_VARIABLES = 5
_MAIN_WEAK_LINK = 0.05


def _main_adjustment(Z: np.ndarray) -> tuple[np.ndarray, str]:
    n, k = Z.shape
    if k == 0:
        return Z, "none"
    spread = [Z[:, j].std(ddof=0) for j in range(k)]
    scaled = [(Z[:, j] - Z[:, j].mean()) / spread[j] for j in range(k)]
    many_valued = [len(np.unique(Z[:, j])) for j in range(k)]

    def build(level: str) -> np.ndarray:
        cols: List[np.ndarray] = []
        for j in range(k):
            cols.append(Z[:, j])
            if level == "linear" or many_valued[j] <= 2:
                continue
            cols.extend([scaled[j] ** 2, scaled[j] ** 3])
            if level == "flexible" and many_valued[j] > _MAIN_STEPS + 1:
                edges = np.unique(
                    np.quantile(Z[:, j], np.linspace(0.0, 1.0, _MAIN_STEPS + 2)[1:-1])
                )
                for edge in edges:
                    step = (Z[:, j] > edge).astype(float)
                    if 0.0 < step.sum() < n:
                        cols.append(step)
        if level != "linear" and 2 <= k <= _MAIN_MAX_PRODUCT_VARIABLES:
            for a in range(k):
                for b in range(a + 1, k):
                    cols.append(scaled[a] * scaled[b])
        return np.column_stack(cols)

    for level in ("flexible", "cubic"):
        terms = build(level)
        if n >= _MAIN_ROWS_PER_TERM * terms.shape[1]:
            return terms, level
    return build("linear"), "linear"


def _main_residual(y: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, int]:
    if Z.shape[1] == 0:
        return y - y.mean(), 0
    X = np.column_stack([np.ones(len(y)), Z])
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta, max(int(rank) - 1, 0)


def _main_normal_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _main_check_graph_against_data(
    graph,
    data: pd.DataFrame,
    observed: Optional[Sequence[str]] = None,
    *,
    alpha: float = 0.05,
    min_rows: int = 30,
) -> GraphTestResult:
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")
    result = GraphTestResult(alpha=alpha, n_rows=int(len(data)))
    result.assumptions = [
        "Each statement is tested with a partial correlation after the conditioning variables are accounted for "
        "flexibly (each with its square, its cube and steps at its quantiles, and their pairwise products, when the "
        "rows carry these terms), so a curved or stepped relation with a conditioning variable does not by itself "
        "read as a contradiction.",
        "The link between the two tested variables themselves is measured as a straight line: a purely curved "
        "dependence between them can pass.",
        "A statement the data do not contradict does not prove the graph: other graphs imply the same independencies.",
        f"p-values are Holm-adjusted across the statements tested; a statement is contradicted when its adjusted p-value is below {alpha}.",
    ]
    columns = set(map(str, data.columns))
    # The caller's measured set when it gives one (a variable it marks as not
    # measured is never tested), else every graph node that is a column.
    measured = (
        [str(c) for c in observed]
        if observed is not None
        else [str(n) for n in graph.nodes() if str(n) in columns]
    )
    statements = implied_independencies(graph, measured)
    if not statements:
        result.warnings.append(
            "The graph implies no independence between measured variables, so there is nothing to test."
        )
        return result

    raw: List[IndependenceTest] = []
    for s in statements:
        t = IndependenceTest(x=s["x"], y=s["y"], given=list(s["given"]), state="not_tested")
        names = [s["x"], s["y"], *s["given"]]
        missing = [n for n in names if n not in columns]
        if missing:
            t.reason = f"Not a column of the data: {', '.join(missing)}."
            raw.append(t)
            continue
        sub = data[names]
        non_numeric = [
            n
            for n in names
            if not pd.api.types.is_numeric_dtype(sub[n]) and not pd.api.types.is_bool_dtype(sub[n])
        ]
        if non_numeric:
            t.reason = f"Not numeric, so this test does not apply: {', '.join(non_numeric)}."
            raw.append(t)
            continue
        sub = sub.dropna().astype(float)
        n = len(sub)
        t.n = int(n)
        k = len(s["given"])
        if n < max(min_rows, k + 4):
            t.reason = f"Only {n} complete rows; at least {max(min_rows, k + 4)} are needed."
            raw.append(t)
            continue
        if (sub.std(ddof=0) == 0).any():
            t.reason = "A variable does not vary in these rows."
            raw.append(t)
            continue
        Z, t.adjustment = _main_adjustment(sub[s["given"]].to_numpy() if k else np.empty((n, 0)))
        rx, terms_x = _main_residual(sub[s["x"]].to_numpy(), Z)
        ry, terms_y = _main_residual(sub[s["y"]].to_numpy(), Z)
        # The terms that were accounted for, in place of the count of conditioning variables.
        k = max(terms_x, terms_y)
        if n - k - 3 <= 0:
            t.reason = f"Only {n} complete rows for {k} adjustment terms."
            raw.append(t)
            continue
        denom = float(np.sqrt((rx @ rx) * (ry @ ry)))
        if denom == 0.0:
            t.reason = (
                "The residuals do not vary once the conditioning variables are accounted for."
            )
            raw.append(t)
            continue
        r = float(np.clip((rx @ ry) / denom, -0.999999, 0.999999))
        z = 0.5 * math.log((1.0 + r) / (1.0 - r)) * math.sqrt(n - k - 3)
        t.partial_correlation = r
        t.p_value = _main_normal_two_sided(z)
        t.state = "tested"
        raw.append(t)

    tested = [t for t in raw if t.state == "tested"]
    if len(tested) > _MAIN_MAX_TESTS:
        for t in tested[_MAIN_MAX_TESTS:]:
            t.state, t.reason, t.p_value, t.partial_correlation = (
                "not_tested",
                f"Only the first {_MAIN_MAX_TESTS} statements are tested in one run.",
                None,
                None,
            )
        tested = tested[:_MAIN_MAX_TESTS]
    # Holm step-down adjustment, monotone. Every tested statement has a p-value:
    # its state is "tested" only after the p-value was computed, so there is
    # no missing value to stand in for.
    pvals: List[float] = [cast(float, t.p_value) for t in tested]
    order = sorted(range(len(tested)), key=lambda i: pvals[i])
    running = 0.0
    m = len(tested)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        tested[i].p_value_holm = running
    for t in tested:
        if cast(float, t.p_value_holm) < alpha:
            t.state = "contradicted"
            if abs(cast(float, t.partial_correlation)) < _MAIN_WEAK_LINK:
                # Said, not hidden: with many rows a slight misfit of the adjustment is
                # significant too, and a weak real link can still matter for fairness.
                t.reason = (
                    f"A weak link (strength below {_MAIN_WEAK_LINK}). With this many rows a slight misfit of the "
                    "adjustment can be significant: check whether a real link is plausible here."
                )
        else:
            t.state = "consistent"
    result.tests = raw
    return result
