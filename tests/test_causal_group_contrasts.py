"""A protected attribute stored as text: each group compared with a reference group.

Until this change the decomposition, the stress tests, the what-if and the
attribution failed on every attribute written as words ("Found unknown
categories ['1']"): DoWhy was handed text and fell back to the treatment values
1 and 0. Each group is now compared with one reference group.

What these tests hold, each on data whose answer is known or computed another
way:

* numeric attributes: the eleven datasets recorded with these fits
  (``fixtures/causal_numeric_golden.json``) come back with the same keys,
  sentences and numbers (within 1e-12), and each decomposition equals an
  independent least-squares computation on the rows it rests on; an attribute
  that holds numbers stays one however many of its cells are empty;
* every effect is the mean over the rows of one least-squares fit per group
  (regression standardisation), so a total effect re-expresses exactly across
  references, and stays unbiased where a covariate tied to the groups acts on
  the outcome or the effect varies with a confounder; the direct effect lets
  the mediator act differently in each group;
* a contrast whose group the columns held equal tell apart is not measured, a
  group whose rows lack values of a column takes that column's effect from every
  group and says so, a group of fewer than 5 rows is not measured, and every
  number is unmoved by a recoding that changes no measurement;
* the stress tests rest on the rows the decomposition rests on, a row with an
  empty cell left out of both, and each base estimate is the decomposition's
  total effect;
* two groups give exactly what the same rows coded 0 and 1 give;
* three or more groups give what an independent least-squares computation
  gives, and recover known group effects;
* the answers do not depend on how the groups are spelled, and the reference
  rule, the refusals and the sentences are the ones a calling platform reads.

Every dataset is seeded (``numpy.random.RandomState``, whose stream is fixed
across numpy versions), and every stress test seeds the global generator the
refuters draw from right before it runs.

Two settings keep this module cheap on every leg of the full suite, and neither
changes what a test holds. Each refuter runs ``SIMULATIONS`` times instead of
DoWhy's 100: the stress tests' time is set by that count, not by the rows, and
the recorded results were recorded with the same count, so a numeric stress
test is still compared, number for number, with the recorded one. The what-if selects each mechanism's model in this process
(``gcm.config.default_n_jobs`` 1, put back afterwards): DoWhy's default starts a
pool of worker processes for it, and waiting on that pool was 17.2 s of a 17.4 s
fit in one measurement. The answer is the same to the last digit.
"""

from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("dowhy")

from vfairness.operations.causal import task_handlers as th  # noqa: E402

GOLDEN = Path(__file__).parent / "fixtures" / "causal_numeric_golden.json"

# ---------------------------------------------------------------- data with known effects
#
# C -> race, C -> M, C -> Y (C is the backdoor set); race -> M -> Y and race -> Y;
# E -> Y (a parent of the outcome only, which DoWhy treats as an effect
# modifier); with ``mo`` also R -> M and R -> Y (a cause of the mediator and the
# outcome that race does not cause). All linear and additive, so the true
# contrast of group g against White is DIRECT[g] for the direct effect,
# THETA * ALPHA[g] for the indirect one and their sum for the total. White is the
# reference and is not the group that sorts first.

LABELS = {
    2: (["White", "Black"], [0.62, 0.38]),
    3: (["White", "Black", "Asian"], [0.5, 0.3, 0.2]),
    4: (["White", "Black", "Asian", "Hispanic"], [0.45, 0.25, 0.17, 0.13]),
}
DIRECT = {"White": 0.0, "Black": -0.40, "Asian": 0.25, "Hispanic": -0.15}
ALPHA = {"White": 0.0, "Black": -1.00, "Asian": 0.60, "Hispanic": -0.50}
C_SHIFT = {"White": 0.0, "Black": 0.7, "Asian": -0.5, "Hispanic": 0.4}
THETA, LAM, GAM, BE, RM, RY = 0.9, 0.6, 0.8, 1.2, 0.9, 0.9
TEXT_LEVELS = {"low": 0.0, "mid": 0.6, "high": 1.2}


def truth(k: int) -> Dict[str, Dict[str, float]]:
    groups = LABELS[k][0]
    return {
        g: {"te": DIRECT[g] + THETA * ALPHA[g], "nde": DIRECT[g], "nie": THETA * ALPHA[g]}
        for g in groups
        if g != "White"
    }


def gml(edges: Sequence[Tuple[str, str]], nodes: Sequence[str] = ()) -> str:
    names: List[str] = list(nodes)
    for a, b in edges:
        for n in (a, b):
            if n not in names:
                names.append(n)
    idx = {n: i for i, n in enumerate(names)}
    parts = ["graph [", "  directed 1"]
    parts += [f'  node [ id {idx[n]} label "{n}" ]' for n in names]
    parts += [f"  edge [ source {idx[a]} target {idx[b]} ]" for a, b in edges]
    parts.append("]")
    return "\n".join(parts)


def route_edges(
    t: str = "race", *, confounder: bool = True, modifier: bool = True, mo: bool = False
) -> List[Tuple[str, str]]:
    edges = [(t, "Y"), (t, "M"), ("M", "Y")]
    if confounder:
        edges += [("C", t), ("C", "M"), ("C", "Y")]
    if modifier:
        edges += [("E", "Y")]
    if mo:
        edges += [("R", "M"), ("R", "Y")]
    return edges


def simulate(
    k: int,
    n: int,
    seed: int,
    *,
    confounder: bool = True,
    modifier: bool = True,
    mo: bool = False,
    text_confounder: bool = False,
) -> pd.DataFrame:
    rs = np.random.RandomState(seed)
    groups, p = LABELS[k]
    if text_confounder:
        level = rs.choice(list(TEXT_LEVELS), size=n, p=[0.4, 0.35, 0.25])
        c = np.array([TEXT_LEVELS[v] for v in level])
    else:
        c = rs.normal(0, 1, n) if confounder else np.zeros(n)
    b0 = np.log(np.array(p) / p[0])
    b1 = np.array([C_SHIFT[g] for g in groups])
    logits = b0[None, :] + c[:, None] * b1[None, :]
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    idx = np.minimum((prob.cumsum(1) < rs.random_sample(n)[:, None]).sum(1), k - 1)
    race = np.array(groups, dtype=object)[idx]
    e = rs.normal(0, 1, n)
    r = rs.normal(0, 1, n) if mo else np.zeros(n)
    m = 1.0 + np.array([ALPHA[g] for g in race]) + LAM * c + RM * r + rs.normal(0, 1, n)
    y = (
        2.0
        + np.array([DIRECT[g] for g in race])
        + THETA * m
        + GAM * c
        + (BE * e if modifier else 0.0)
        + RY * r
        + rs.normal(0, 1, n)
    )
    cols: Dict[str, Any] = {"race": race, "Y": y, "M": m}
    if text_confounder:
        cols["C"] = level
    elif confounder:
        cols["C"] = c
    if modifier:
        cols["E"] = e
    if mo:
        cols["R"] = r
    return pd.DataFrame(cols)


def as_read(df: pd.DataFrame) -> pd.DataFrame:
    """The frame as the handlers read it: through CSV text."""
    return pd.read_csv(io.StringIO(df.to_csv(index=False)))


def zero_one(df: pd.DataFrame, reference: str = "White") -> pd.DataFrame:
    out = df.copy()
    out["race"] = (out["race"] != reference).astype(int)
    return out


def payload(
    df: pd.DataFrame,
    graph: str,
    *,
    refs: Optional[Dict[str, Any]] = None,
    t: str = "race",
    mediators: Sequence[str] = ("M",),
) -> Dict[str, Any]:
    serialized: Dict[str, Any] = {
        "gml": graph,
        "treatments": [t],
        "outcomes": ["Y"],
        "mediators": list(mediators),
    }
    if refs is not None:
        serialized["reference_groups"] = refs
    return {
        "serialized": serialized,
        "dataset_ref": {"inline_csv": df.to_csv(index=False)},
        "options": {"treatment": t, "outcome": "Y"},
    }


#: Seed of the global generator the refuters draw from, set right before each run.
REFUTE_SEED = 11

#: Simulations each refuter runs in this module (DoWhy's default is 100). The
#: recorded stress tests were recorded with this count.
SIMULATIONS = 10


@contextmanager
def refuter_simulations(n: int = SIMULATIONS) -> Iterator[None]:
    from dowhy.causal_refuter import CausalRefuter

    before = CausalRefuter.DEFAULT_NUM_SIMULATIONS
    CausalRefuter.DEFAULT_NUM_SIMULATIONS = n
    try:
        yield
    finally:
        CausalRefuter.DEFAULT_NUM_SIMULATIONS = before


def refute(p: Dict[str, Any], seed: int = REFUTE_SEED) -> Dict[str, Any]:
    np.random.seed(seed)
    with refuter_simulations():
        env = th.handle_refute(p)
    assert env["success"] is True, env
    json.dumps(env, allow_nan=False)
    return env


def mediate(p: Dict[str, Any]) -> Dict[str, Any]:
    env = th.handle_mediate(p)
    assert env["success"] is True, env
    json.dumps(env, allow_nan=False)
    return env


# ---------------------------------------------------------------- 1. numeric attributes unchanged


#: Numeric attributes most of whose cells are empty, and how many of the 300 are.
MOSTLY_EMPTY = {
    "zero_one_51_percent_empty": 153,
    "zero_one_55_percent_empty": 165,
    "continuous_55_percent_empty": 165,
}


def numeric_fixtures() -> Dict[str, Tuple[pd.DataFrame, str]]:
    """The eleven datasets whose results are recorded.

    0/1 with and without a parent of the outcome only, continuous, yes/no, 0/1
    with 31 "unknown" markers, 0/1 with a three-level text confounder, 0/1 with
    40 missing mediator cells, a text attribute with one group, and 0/1 with 51%
    and 55% of its cells empty and a continuous one with 55% empty.
    """
    src = simulate(2, 300, seed=21)
    d01 = zero_one(src)
    full = gml(route_edges())
    out: Dict[str, Tuple[pd.DataFrame, str]] = {
        "zero_one_with_modifier": (d01, full),
        "zero_one_backdoor_only": (d01.drop(columns=["E"]), gml(route_edges(modifier=False))),
    }
    cont = d01.copy()
    cont["race"] = cont["race"] + np.random.RandomState(1).normal(0, 1, len(cont))
    out["continuous"] = (cont, full)
    yes_no = d01.copy()
    yes_no["race"] = yes_no["race"].astype(bool)
    out["yes_no"] = (yes_no, full)
    marked = d01.copy().astype({"race": object})
    marked.loc[marked.index[:31], "race"] = "unknown"
    out["zero_one_with_31_unknown_markers"] = (marked, full)
    text_c = d01.copy()
    text_c["C"] = pd.cut(text_c["C"], [-99, -0.5, 0.5, 99], labels=["low", "mid", "high"]).astype(
        str
    )
    out["zero_one_with_a_text_confounder"] = (text_c, full)
    holes = d01.copy()
    holes.loc[holes.index[:40], "M"] = np.nan
    out["zero_one_with_40_missing_mediator_cells"] = (holes, full)
    one = src.copy()
    one["race"] = "White"
    out["text_with_one_group"] = (one, full)
    for name, empty in MOSTLY_EMPTY.items():
        holed = (cont if name.startswith("continuous") else d01).copy().astype({"race": float})
        holed.loc[holed.index[:empty], "race"] = np.nan
        out[name] = (holed, full)
    return out


def record_numeric() -> Dict[str, Dict[str, Any]]:
    """Every fixture through both handlers, as the golden file stores them."""
    out: Dict[str, Dict[str, Any]] = {}
    for name, (df, graph) in numeric_fixtures().items():
        p = payload(df, graph)
        out[name] = {"mediate": th.handle_mediate(p), "refute": refute(p)}
    return out


def assert_same(got: Any, want: Any, where: str = "", tol: float = 1e-12) -> None:
    """Keys, order of keys and text exactly; numbers within ``tol``."""
    if isinstance(want, dict):
        assert isinstance(got, dict), where
        assert list(got) == list(want), f"{where}: keys {list(got)} != {list(want)}"
        for k in want:
            assert_same(got[k], want[k], f"{where}.{k}", tol)
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), f"{where}: {got!r} != {want!r}"
        for i, (a, b) in enumerate(zip(got, want)):
            assert_same(a, b, f"{where}[{i}]", tol)
    elif isinstance(want, bool) or want is None or isinstance(want, str):
        assert got == want, f"{where}: {got!r} != {want!r}"
    elif isinstance(want, (int, float)):
        assert isinstance(got, (int, float)) and not isinstance(got, bool), where
        assert got == pytest.approx(want, abs=tol, rel=0), f"{where}: {got!r} != {want!r}"
    else:  # pragma: no cover - the golden file holds JSON values only
        raise AssertionError(f"{where}: unexpected {type(want).__name__}")


@pytest.fixture(scope="module")
def golden() -> Dict[str, Dict[str, Any]]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def numeric_now() -> Dict[str, Dict[str, Any]]:
    return record_numeric()


def _recorded_stress_tests() -> List[Any]:
    out = []
    for name in sorted(numeric_fixtures()):
        marks = []
        if name == "zero_one_with_31_unknown_markers":
            marks.append(
                pytest.mark.skipif(
                    int(pd.__version__.split(".")[0]) < 3,
                    reason=(
                        "recorded with pandas 3, which reads a column of numbers and words as "
                        "text; pandas 2 reads it as objects, and DoWhy then fails on the "
                        "number 1 in a column of words, before this change as after it"
                    ),
                )
            )
        out.append(pytest.param(name, marks=marks))
    return out


@pytest.mark.parametrize("name", _recorded_stress_tests())
def test_a_numeric_attribute_gives_the_recorded_result(golden, numeric_now, name):
    """Recorded with one least-squares fit per group (this change): the numbers the
    numeric path gave before it, and why each moved, are in the CHANGELOG. Keys,
    sentences and numbers of both handlers, so an unintended change shows."""
    assert set(golden) == set(numeric_fixtures())
    assert_same(numeric_now[name], golden[name], name)


def _ols(columns: Sequence[np.ndarray], y: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, dtype=float) for c in columns])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def _indicators(s: pd.Series) -> List[np.ndarray]:
    levels = sorted(s.astype(str).unique())[1:]
    return [(s.astype(str) == v).to_numpy(dtype=float) for v in levels]


def _block_columns(rows: pd.DataFrame, name: str) -> List[np.ndarray]:
    s = rows[name]
    if s.dtype == object or isinstance(s.iloc[0], str):
        return _indicators(s)
    return [s.to_numpy(dtype=float)]


def _design(rows: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    """``names`` over ``rows`` as numeric columns (text as 0/1 columns), constants dropped."""
    return _design_and_source(rows, names)[0]


def _design_and_source(rows: pd.DataFrame, names: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    """The columns, constants and columns the earlier ones already span left out."""
    cols: List[np.ndarray] = []
    source: List[str] = []
    for n in names:
        for c in _block_columns(rows, n):
            if np.ptp(c) == 0:
                continue
            trial = np.column_stack([np.ones(len(c))] + cols + [c])
            if np.linalg.matrix_rank(trial) == trial.shape[1]:
                cols.append(c)
                source.append(n)
    X = np.column_stack(cols) if cols else np.empty((len(rows), 0))
    return X, source


def _off_mode(c: np.ndarray) -> int:
    return len(c) - int(pd.Series(c).value_counts().max()) if len(c) else 0


def own_columns(
    X: np.ndarray, source: Sequence[str], outside: Optional[Sequence[int]] = None
) -> List[int]:
    """The columns a group's rows estimate themselves, by the documented rule, recomputed:
    every column of a covariate (a text one's 0/1 columns together) has 5 rows or more
    off its commonest value; those that fewer than 5 rows of the other groups show
    (``outside``) come first; each covariate kept adds its full width to what the
    intercept and the other covariates span; and the rows number 5 beyond the
    coefficients, else none."""
    names = list(dict.fromkeys(source))
    cols = {n: [j for j, s in enumerate(source) if s == n] for n in names}

    def rank(idx: List[int]) -> int:
        parts = [np.ones(len(X))] + [X[:, j] / np.abs(X[:, j]).max() for j in idx]
        A = np.column_stack(parts)
        return int(np.linalg.matrix_rank(A, tol=1e-9 * max(A.shape)))

    def independent(keep: List[str], fixed: List[int]) -> List[str]:
        while True:
            everything = fixed + [j for n in keep for j in cols[n]]
            out = [
                n
                for n in keep
                if rank(everything) - rank(fixed + [j for o in keep if o != n for j in cols[o]])
                < len(cols[n])
            ]
            if not out:
                return keep
            keep = [n for n in keep if n not in out]

    supported = [n for n in names if all(_off_mode(X[:, j]) >= 5 for j in cols[n])]
    alone = [n for n in supported if outside is not None and any(outside[j] < 5 for j in cols[n])]
    first = independent(alone, [])
    rest = independent(
        [n for n in supported if n not in alone], [j for n in first for j in cols[n]]
    )
    kept = [j for n in first + rest for j in cols[n]]
    return kept if len(X) >= 1 + len(kept) + 5 else []


def group_means(
    labels: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    at: np.ndarray,
    taken: Optional[Dict[str, Sequence[int]]] = None,
    source: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Each group's least-squares fit of ``y`` on ``X`` within its own rows, at ``at``.

    Recomputed without the library. A group takes from the fit over every row (an
    intercept per group and one slope per column) the slopes of the columns ``taken``
    names for it, or, with ``source`` given, of every column :func:`own_columns` does
    not leave it; it fits the rest of ``y`` on its other columns.
    """
    taken = dict(taken or {})
    groups = sorted(set(labels))
    if source is not None:
        support = {g: [_off_mode(X[labels == g, j]) for j in range(X.shape[1])] for g in groups}
        for g in groups:
            if g not in taken:
                outside = [sum(support[h][j] for h in groups if h != g) for j in range(X.shape[1])]
                own = own_columns(X[labels == g], source, outside)
                taken[g] = [j for j in range(X.shape[1]) if j not in own]
    G = np.column_stack([(labels == g).astype(float) for g in groups])
    pooled = np.linalg.lstsq(np.column_stack([G, X]), y, rcond=None)[0][len(groups) :]
    out = {}
    for g in groups:
        rows = labels == g
        T = list(taken.get(g, ()))
        K = [j for j in range(X.shape[1]) if j not in T]
        rest = y[rows] - X[rows][:, T] @ pooled[T]
        b = np.linalg.lstsq(
            np.column_stack([np.ones(int(rows.sum())), X[rows][:, K]]), rest, rcond=None
        )[0]
        out[g] = float(b[0] + at[K] @ b[1:] + at[T] @ pooled[T])
    return out


def per_group_total(
    df: pd.DataFrame,
    reference: str,
    covariates: Sequence[str],
    taken: Optional[Dict[str, Sequence[int]]] = None,
) -> Dict[str, float]:
    """Each group's total effect: its fit minus the reference's, at the covariates'
    means over every row that holds a group."""
    rows = df[df["race"].notna()]
    labels = rows["race"].astype(str).to_numpy()
    X, source = _design_and_source(rows, covariates)
    means = group_means(
        labels, X, rows["Y"].to_numpy(dtype=float), X.mean(axis=0), taken, source=source
    )
    return {g: means[g] - means[reference] for g in means if g != reference}


def per_group_direct(
    df: pd.DataFrame, reference: str, covariates: Sequence[str], m: str = "M"
) -> Dict[str, float]:
    """Each group's direct effect: its fit of the outcome on the mediator and the
    covariates minus the reference's, at the covariates' means and at the mediator the
    reference's own fit of it on the covariates gives there."""
    rows = df[df["race"].notna()]
    labels = rows["race"].astype(str).to_numpy()
    W, w_source = _design_and_source(rows, covariates)
    M = np.column_stack(_block_columns(rows, m))
    w = W.mean(axis=0)
    ref = labels == reference
    # The reference's own fit of the mediator (the test data give it every slope).
    assert len(own_columns(W[ref], w_source, [99] * W.shape[1])) == W.shape[1]
    m_ref = [
        float(
            np.r_[1.0, w]
            @ np.linalg.lstsq(
                np.column_stack([np.ones(int(ref.sum())), W[ref]]), col[ref], rcond=None
            )[0]
        )
        for col in M.T
    ]
    at = np.concatenate([m_ref, w])
    means = group_means(
        labels,
        np.column_stack([M, W]),
        rows["Y"].to_numpy(dtype=float),
        at,
        source=[m] * M.shape[1] + w_source,
    )
    return {g: means[g] - means[reference] for g in means if g != reference}


def per_step(df: pd.DataFrame, covariates: Sequence[str], m: str = "M") -> Tuple[float, float]:
    """An attribute of three numbers or more: the total and the direct effect of one step
    up, averaged over the rows, recomputed without the library. The outcome on the
    attribute T, each covariate and T times each covariate (and, for the direct effect,
    the mediator and T times it), the mediator at its mean over the rows."""
    t = pd.to_numeric(df["race"], errors="coerce").to_numpy(dtype=float)
    W = _design(df, covariates)
    w = W.mean(axis=0)
    y = df["Y"].to_numpy(dtype=float)
    b = _ols([t] + list(W.T) + [t * c for c in W.T], y)
    k = W.shape[1]
    total = b[1] + float(w @ b[2 + k :])
    m_col = df[m].to_numpy(dtype=float)
    d = _ols([t, m_col] + list(W.T) + [t * m_col] + [t * c for c in W.T], y)
    direct = d[1] + d[3 + k] * float(m_col.mean()) + float(w @ d[4 + k :])
    return total, direct


@pytest.mark.parametrize(
    "name", sorted(set(numeric_fixtures()) - {"text_with_one_group"} - set(MOSTLY_EMPTY))
)
def test_a_numeric_decomposition_equals_least_squares_on_its_rows(numeric_now, name):
    """Recomputed without DoWhy or the library, on the rows where the attribute reads as
    a number and the mediator is present. A 0/1 attribute is two groups (one fit per
    group); a continuous one is one fit with the attribute times each covariate. The
    total effect holds the confounder C and the parent of the outcome E equal; the
    direct effect holds C and E equal too, with the mediator at its value in group 0."""
    df = as_read(numeric_fixtures()[name][0])
    rows = df[pd.to_numeric(df["race"], errors="coerce").notna() & df["M"].notna()].copy()
    rows["race"] = pd.to_numeric(rows["race"], errors="coerce").astype(float)
    covariates = ["C"] + (["E"] if "E" in rows else [])
    if rows["race"].nunique() == 2:
        groups = rows.assign(race=rows["race"].map(lambda v: "one" if v == 1.0 else "zero"))
        total = per_group_total(groups, "zero", covariates)["one"]
        direct = per_group_direct(groups, "zero", covariates)["one"]
    else:
        total, direct = per_step(rows, covariates)
    (dec,) = numeric_now[name]["mediate"]["data"]["decompositions"]
    assert dec["total_effect"] == pytest.approx(total, abs=1e-9)
    assert dec["natural_direct_effect"] == pytest.approx(direct, abs=1e-9)
    assert dec["natural_indirect_effect"] == pytest.approx(total - direct, abs=1e-9)
    (stress,) = [numeric_now[name]["refute"]["data"]["base_estimate"]]
    assert stress == pytest.approx(total, abs=1e-9)


@pytest.mark.parametrize(
    "cells, groups",
    [
        ([np.nan] * 6, False),
        ([1.0, 0.0] + [np.nan] * 4, False),
        ([0.25, 1.5, 2.0] + [np.nan] * 5, False),
        (["a", 1.0, 0.0, 1.0] + [np.nan] * 5, False),
        (["a", "b", 1.0, 0.0] + [np.nan] * 5, False),
        (["a", "b", "c", 1.0] + [np.nan] * 2, True),
        # Two numbers of five cells: fewer than half. Read before as a quantity, by
        # comparing 2 with 5 // 2.
        (["a", "b", "c", 1.0, 0.0], True),
        (["a", "b", 1.0, 0.0, 2.0], False),
        (["a", "b"] + [np.nan] * 4, True),
    ],
)
def test_a_column_is_read_as_groups_on_the_cells_that_hold_a_value(cells, groups):
    """Fewer than half of the cells that hold a value read as numbers; an empty cell
    counts on neither side, and half of them is still a quantity."""
    from vfairness.operations.causal._groups import _is_group_column

    assert _is_group_column(pd.Series(cells, dtype=object)) is groups


@pytest.mark.parametrize("name", sorted(MOSTLY_EMPTY))
def test_an_attribute_that_holds_numbers_stays_a_quantity_however_many_cells_are_empty(
    numeric_now, name
):
    """Counted over every cell, more than half of them empty read a 0/1 attribute as
    the groups '0.0' and '1.0' (a contrast that pointed against the per-unit effect
    where 1 was the commoner value) and refused a continuous one as 135 text values.
    Its empty cells are counted, and the ceiling refuses both the decomposition and the
    stress tests, which rest on the same rows (the stress tests failed with "exog
    contains inf or nans" before)."""
    from vfairness.operations.causal._groups import _groups_for

    df = numeric_fixtures()[name][0]
    assert _groups_for(df, "race") is None and _groups_for(as_read(df), "race") is None
    empty = MOSTLY_EMPTY[name]
    refusal = (
        f"Refused: {empty} of 300 row(s) ({empty / 300:.1%}) have a value that cannot be "
        f"read in race, above the 20% ceiling. The decomposition is NOT reported on the "
        f"remainder: whether the unreadable rows differ from the readable ones cannot be "
        f"established from the readable ones. Nothing was measured for the direct and "
        f"indirect split."
    )
    got = numeric_now[name]["mediate"]["data"]
    (dec,) = got["decompositions"]
    assert all(dec[key] is None for key in EFFECTS)
    assert dec["notes"] == [
        f"Unreadable values were DROPPED, not imputed: race ({empty} of 300). {empty} of 300 "
        f"row(s) left the NDE regression; it rests on the {300 - empty} row(s) that carry a "
        f"value for every variable.",
        refusal,
    ]
    assert got["warnings"] == [f"race -> M -> Y: {refusal}"]
    stress = numeric_now[name]["refute"]["data"]
    assert "treatment_value" not in stress and stress["base_estimate"] is None
    assert stress["warnings"] == [
        stress_unreadable(f"race ({empty} of 300)", empty, 300),
        f"Refused: {empty} of 300 row(s) ({empty / 300:.1%}) have a value that cannot be read "
        f"in race, above the 20% ceiling. The stress tests are NOT run on the remainder: "
        f"whether the unreadable rows differ from the readable ones cannot be established "
        f"from the readable ones. No base estimate is reported, and robustness_score is "
        f"unavailable.",
    ]


# ---------------------------------------------------------------- the sentences a platform reads
#
# A calling platform matches each sentence below with one rule and shows it in
# its own words. These are those rules' patterns: a sentence that no longer
# matches its rule reaches the reader with only a few words replaced, so a
# change to one of these sentences goes together with a change to its rule.

PLATFORM_RULES = {
    "contrast": r"^Contrast: '([^']+)' (.+?) against the reference group (.+?), on (\d+) and (\d+) row\(s\)\.",
    "largest": r"^No reference group was named for '([^']+)', so its largest group (.+?) \((\d+) of (\d+) rows\) is the reference",
    "not_a_group": r"^The reference group (.+?) named for '([^']+)' is not one of its groups \((.+)\), so its largest group (.+?) is the reference instead",
    "no_group": r"^(\d+) of (\d+) row\(s\) hold no value for '([^']+)', so they belong to no group",
    "too_many": r"^Refused: '([^']+)' holds (\d+) different text values, more than the (\d+) groups",
    "thin_not_measured": r"^Not measured: (.+?) of '([^']+)' has (\d+) row\(s\) and the reference group (.+?) has (\d+), below the (\d+) this module treats as a minimum, so nothing was measured for this contrast\.$",
    "no_reference_rows": r"^Refused: no row of the reference group (.+?) of '([^']+)' is left once the rows with an unreadable value are left out",
    "no_group_rows": r"^No row of (.+?) of '([^']+)' is left once the rows with an unreadable value are left out, so it is not compared with (.+?)\.$",
    "wrapper": r"^'([^']+)' holds (\d+) groups, so its effect is (\d+) contrasts, each group against the reference group (.+?), and each contrast is stress-tested on its own",
    "budget": r"^Not stress-tested in this run: testing (.+?) as well would have taken the stress tests of '([^']+)' past this module's time budget of (\d+) s\.$",
    "thin_not_tested": r"^Not stress-tested: (.+?) of '([^']+)' has (\d+) row\(s\) and the reference group (.+?) has (\d+), below the (\d+)",
    "quantity": r"^The reference group (.+?) named for '([^']+)' is not used: '[^']+' holds numbers",
    "intervention": r"^The intervention value (.+?) is not one of the groups of '([^']+)' \((.+)\), so there is no such group",
    "factual": r"^The factual record holds (.+?) for '([^']+)', which is not one of its groups \((.+)\)",
    "arrows": r"^Arrows into '([^']+)' were left out for this what-if",
    "also_adjusted": r"^NDE also adjusted for causes of the mediator or the outcome that '([^']+)' does not cause: (.+)$",
    "descendant": r"^The direct and indirect split is not identified: '([^']+)' causes both '([^']+)' and '([^']+)' and is itself caused by '([^']+)'",
    "hidden": r"^The direct and indirect split is not identified: a hidden common cause of '([^']+)' and '([^']+)' is drawn in the graph",
    "not_identified": r"^Not identified: every row where '([^']+)' is (.+?) holds (.+?), and no row where '[^']+' is (.+?) holds the same, so in these rows the effect of '[^']+' cannot be told apart from the effect of (.+?), and nothing was measured for this contrast\.$",
    "total_not_identified": r"^The total effect is not identified for this contrast: every row where '([^']+)' is (.+?) holds (.+?), and no row where '[^']+' is (.+?) holds the same, so in these rows the total effect of '[^']+' cannot be told apart from the effect of (.+?)\. Only the direct effect is reported\.$",
    "mediator_unknown": r"^The direct and indirect split is not identified for this contrast: the rows where '([^']+)' is (.+?) do not show what '([^']+)' would be in that group at the values of (.+?) that other rows hold, so the direct effect cannot be averaged over every row\. Only the total effect is reported\.$",
    "shared_slope": r"^Assumed for this contrast: the rows where '([^']+)' is (.+?) are too few or too alike to show the effect of (.+?) on '([^']+)' within that group, so the effect measured across all groups is used for them; if it differs in that group, the contrast is biased\.$",
    "thin_support": r"^Too little information: the rows where '([^']+)' is (.+?) do not show the effect of (.+?) on '([^']+)' on their own, and the effect measured across all groups gives this contrast the information of only (\d+\.\d) row\(s\), below the (\d+) this module treats as a minimum, so (nothing was measured for this contrast|only the direct effect is reported|only the total effect is reported)\.$",
    "reference_island": r"^The rows where '([^']+)' is (.+?) are the only rows that hold (.+?) for '([^']+)', so no group can be told apart from the reference group (.+?) there; another reference group may measure the contrasts between the other groups\.$",
    "small_group": r"^Small group: (.+?) of '([^']+)' has (\d+) row\(s\) and the reference group (.+?) has (\d+); no interval is given, and an effect measured on so few rows can be far from the true one\.$",
    "reference_direct": r"^The direct effect holds '([^']+)' at its value where '([^']+)' is (.+?); held at its value in another group, it can differ\.$",
    "little_information": r"^Little information: the rows where '([^']+)' is (.+?) do not show the effect of (.+?) on '([^']+)' on their own, and the effect measured across all groups gives this contrast the information of only (\d+\.\d) row\(s\); no interval is given, and an effect resting on so little can be far from the true one\.$",
    "each_row_direct": r"^The direct effect holds '([^']+)' at the value each row holds\.$",
    "straight_line": r"^The fits take (.+?) to change along a straight line in each variable held equal\.$",
    "step": r"^Each effect of '([^']+)' is the change in the outcome for one step up in '[^']+', averaged over the rows; the fits take it to change along a straight line in '[^']+'\.$",
    "open_path": r"^The direct and indirect split is not identified: a path between '([^']+)' and '([^']+)' through their causes stays open with the variables held equal",
    "hidden_columns": r"^The column\(s\) (.+?) named hidden \(latent\) were left out of every fit\.$",
    "hidden_route": r"^Refused: '([^']+)' is named hidden \(latent\) and is also the (attribute|mediator|outcome) here, so nothing was measured\.$",
    "whole_numbers": r"^'([^']+)' holds only the (\d+) whole numbers (.+?), so it is read as a quantity and each effect is the change in the outcome for one step up in '[^']+'\. If these numbers are codes for groups, store '[^']+' as text: each group is then compared with a reference group\.$",
    "graph_not_identified": r"^A directed path from '([^']+)' to '([^']+)' exists, and DoWhy found no identification strategy for it with the variables available\.$",
    "empty_training_cells": r"^The training data holds empty cells in (.+?), and no mechanism can be fitted on an empty cell, so no counterfactual was computed\.$",
    "split_not_identified": r"^The direct and indirect split is not identified for this contrast: every row where '([^']+)' is (.+?) holds (.+?), and no row where '[^']+' is (.+?) holds the same, so in these rows the direct effect of '[^']+' cannot be told apart from the effect of (.+?)\. Only the total effect is reported\.$",
    "stress_unreadable": r"^Unreadable values were DROPPED, not imputed: (.+)\. (\d+) of (\d+) row\(s\) left the stress tests; (\d+) row\(s\) carry a value for every variable they use\.$",
    "stress_ceiling": r"^Refused: (\d+) of (\d+) row\(s\) \(([\d.]+)%\) have a value that cannot be read in (.+), above the (\d+)% ceiling\. The stress tests are NOT run on the remainder",
}


def read_by(rule: str, sentence: str) -> Tuple[str, ...]:
    import re

    m = re.match(PLATFORM_RULES[rule], sentence)
    assert m is not None, f"the '{rule}' rule does not read: {sentence}"
    return m.groups()


def by_group(env: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {d["treatment_value"]: d for d in env["data"]["decompositions"]}


# ---------------------------------------------------------------- 2. two groups are the 0/1 coding

EFFECTS = (
    "total_effect",
    "natural_direct_effect",
    "natural_indirect_effect",
    "proportion_mediated",
)


@pytest.mark.parametrize("modifier", [True, False])
@pytest.mark.parametrize("refs", [None, {"race": "White"}])
def test_two_groups_give_what_the_same_rows_coded_0_and_1_give(modifier, refs):
    src = simulate(2, 300, seed=21)
    df = src if modifier else src.drop(columns=["E"])
    graph = gml(route_edges(modifier=modifier))
    env = mediate(payload(df, graph, refs=refs))
    (dec,) = env["data"]["decompositions"]
    # The same rows with White coded 0 and Black 1, through the numeric path
    # (which test_a_numeric_attribute_gives_the_recorded_result holds to the recorded
    # results); the notes name the groups as each path prints them.
    (want,) = mediate(payload(zero_one(df), graph))["data"]["decompositions"]
    assert (dec["treatment_value"], dec["control_value"]) == ("Black", "White")
    assert dec["reference_source"] == ("named" if refs else "largest")
    assert (dec["n_treatment"], dec["n_control"]) == (
        int((src["race"] == "Black").sum()),
        int((src["race"] == "White").sum()),
    )
    for key in EFFECTS:
        assert dec[key] == pytest.approx(want[key], abs=1e-9), key
    assert [n.replace("'White'", "0").replace("'Black'", "1") for n in dec["notes"][1:]] == want[
        "notes"
    ]
    (held_at,) = [n for n in dec["notes"] if n.startswith("The direct effect holds")]
    assert read_by("reference_direct", held_at) == ("M", "race", "'White'")
    assert read_by("contrast", dec["notes"][0]) == (
        "race",
        "'Black'",
        "'White'",
        str(dec["n_treatment"]),
        str(dec["n_control"]),
    )
    if refs:
        assert env["data"]["warnings"] == []
    else:
        (sentence,) = env["data"]["warnings"]
        assert sentence == (
            f"No reference group was named for 'race', so its largest group 'White' "
            f"({dec['n_control']} of 300 rows) is the reference each other group is "
            f"compared with."
        )
        read_by("largest", sentence)


@pytest.mark.parametrize("modifier, refs", [(True, None), (False, {"race": " White "})])
def test_two_groups_are_stress_tested_like_the_same_rows_coded_0_and_1(modifier, refs):
    src = simulate(2, 300, seed=21)
    df = src if modifier else src.drop(columns=["E"])
    graph = gml(route_edges(modifier=modifier))
    got = refute(payload(df, graph, refs=refs))["data"]
    want = refute(payload(zero_one(df), graph))["data"]
    assert "contrasts" not in got
    assert (got["treatment_value"], got["control_value"]) == ("Black", "White")
    assert got["reference_source"] == ("named" if refs else "largest")
    assert got["base_estimate"] == pytest.approx(want["base_estimate"], abs=1e-9)
    assert got["e_value"]["e_value"] == pytest.approx(want["e_value"]["e_value"], abs=1e-9)
    (dec,) = mediate(payload(df, graph, refs=refs))["data"]["decompositions"]
    assert got["base_estimate"] == pytest.approx(dec["total_effect"], abs=1e-12)
    mine = {o["test_name"]: o for o in got["outcomes"]}
    theirs = {o["test_name"]: o for o in want["outcomes"]}
    assert list(mine) == list(theirs)
    # Every refuter ran on the category keys, the placebo included: on the text
    # dtype DoWhy's placebo raises (see the pinned facts below). The placebo of groups
    # draws a group per row and that of numbers permutes them, so the refuters after
    # it draw other random numbers; each refits the same estimate either way.
    assert all(isinstance(o["refuted_effect"], float) for o in mine.values()), mine
    for outcomes in (mine, theirs):
        assert abs(outcomes["Placebo treatment"]["refuted_effect"]) < 0.1
        assert abs(outcomes["Dummy outcome"]["refuted_effect"]) < 0.1
        for name in ("Random common cause", "Data subset"):
            assert outcomes[name]["refuted_effect"] == pytest.approx(got["base_estimate"], abs=0.1)
        assert all(o["passed"] is True for o in outcomes.values())
    read_by("contrast", next(w for w in got["warnings"] if w.startswith("Contrast:")))


# ---------------------------------------------------------------- 3. four groups: independent fits


@pytest.fixture(scope="module")
def k4() -> pd.DataFrame:
    return as_read(simulate(4, 1000, seed=5))


def treatment_coded(df: pd.DataFrame, formula: str, reference: str = "White"):
    """The group coefficients of an ordinary least-squares fit with treatment coding.

    In ``formula`` the confounder is ``Z``: the formula language reads ``C`` as
    its categorical function.
    """
    smf = pytest.importorskip("statsmodels.formula.api")
    frame = df.rename(columns={"C": "Z"})
    fit = smf.ols(
        formula.format(race=f"C(race, Treatment(reference='{reference}'))"), data=frame
    ).fit()
    return {
        name.split("[T.")[1].rstrip("]"): float(value)
        for name, value in fit.params.items()
        if name.startswith("C(race")
    }


def test_four_groups_total_effects_equal_one_least_squares_fit_per_group(k4):
    """Each group's outcome fitted on C and E within its own rows; a group's effect is
    its fit minus the reference's, both at the means of C and E over every row."""
    got = by_group(mediate(payload(k4, gml(route_edges()))))
    groups = ["Black", "Asian", "Hispanic"]
    assert list(got) == groups, "largest group first"
    want = per_group_total(k4, "White", ["C", "E"])
    for g in groups:
        assert got[g]["total_effect"] == pytest.approx(want[g], abs=1e-9), g
        assert not any(n.startswith("Assumed") for n in got[g]["notes"]), g


def test_four_groups_direct_effects_hold_the_mediator_at_the_reference_groups_value(k4):
    """Each group's outcome fitted on M, C and E within its own rows, at the means of C
    and E and at the mediator the reference's own fit gives there (VanderWeele's
    regression approach with an interaction of the attribute and the mediator)."""
    df = k4.drop(columns=["E"])
    got = by_group(mediate(payload(df, gml(route_edges(modifier=False)))))
    total = per_group_total(df, "White", ["C"])
    direct = per_group_direct(df, "White", ["C"])
    assert set(got) == set(total) == {"Black", "Asian", "Hispanic"}
    for g, dec in got.items():
        assert dec["total_effect"] == pytest.approx(total[g], abs=1e-9)
        assert dec["natural_direct_effect"] == pytest.approx(direct[g], abs=1e-9)
        assert dec["natural_indirect_effect"] == pytest.approx(total[g] - direct[g], abs=1e-9)
        assert dec["proportion_mediated"] == pytest.approx(
            (total[g] - direct[g]) / total[g], abs=1e-9
        )


# ---------------------------------------------------------------- 4. known answers


@pytest.mark.parametrize(
    "k, text_confounder, seed", [(2, False, 102), (4, False, 104), (4, True, 105)]
)
def test_known_group_effects_are_recovered(k, text_confounder, seed):
    df = as_read(simulate(k, 20000, seed=seed, text_confounder=text_confounder))
    got = by_group(mediate(payload(df, gml(route_edges()))))
    assert set(got) == set(truth(k))
    for g, want in truth(k).items():
        assert got[g]["total_effect"] == pytest.approx(want["te"], abs=0.1), g
        assert got[g]["natural_direct_effect"] == pytest.approx(want["nde"], abs=0.1), g
        assert got[g]["natural_indirect_effect"] == pytest.approx(want["nie"], abs=0.1), g


# ---------------------------------------------------------------- 5. invariance

RENAME = {"White": "Zebra", "Black": "Bison", "Asian": "Aardvark", "Hispanic": "Heron"}


def test_renaming_every_group_changes_no_number(k4):
    graph = gml(route_edges())
    before = by_group(mediate(payload(k4, graph)))
    after = by_group(mediate(payload(k4.assign(race=k4["race"].map(RENAME)), graph)))
    assert list(after) == [RENAME[g] for g in before]
    for g, dec in before.items():
        assert after[RENAME[g]]["control_value"] == "Zebra"
        for key in EFFECTS:
            assert after[RENAME[g]][key] == pytest.approx(dec[key], abs=1e-9), (g, key)


@pytest.mark.parametrize("modifier", [True, False])
def test_a_total_effect_re_expresses_exactly_across_references(k4, modifier, no_refuters):
    """'g' against 'Black' is 'g' against 'White' minus 'Black' against 'White', in both
    handlers, and two groups swapped negate. Before, with a parent of the outcome only,
    DoWhy fitted it only as products with the group columns, so the fit itself moved
    with the reference: by up to 0.157 in the additive model, and the two totals of a
    swapped pair summed to up to 0.063 instead of 0."""
    df = k4 if modifier else k4.drop(columns=["E"])
    graph = gml(route_edges(modifier=modifier))
    white = by_group(mediate(payload(df, graph, refs={"race": "White"})))
    black = by_group(mediate(payload(df, graph, refs={"race": "Black"})))
    stress = by_group_stress(refute(payload(df, graph, refs={"race": "Black"}))["data"])
    assert {d["control_value"] for d in black.values()} == {"Black"}
    for g in ("Asian", "Hispanic"):
        te = white[g]["total_effect"] - white["Black"]["total_effect"]
        assert black[g]["total_effect"] == pytest.approx(te, abs=1e-12)
        assert stress[g]["base_estimate"] == pytest.approx(te, abs=1e-12)
    assert black["White"]["total_effect"] == pytest.approx(
        -white["Black"]["total_effect"], abs=1e-12
    )
    pair = df[df["race"].isin(["White", "Black"])]
    (w,) = mediate(payload(pair, graph, refs={"race": "White"}))["data"]["decompositions"]
    (b,) = mediate(payload(pair, graph, refs={"race": "Black"}))["data"]["decompositions"]
    assert w["total_effect"] + b["total_effect"] == pytest.approx(0.0, abs=1e-12)


def test_the_direct_effect_holds_the_mediator_at_the_reference_groups_value(k4):
    """The direct effect of 'g' against a reference sets the mediator to its value in
    that reference, so it re-expresses only when the mediator acts alike in every
    group; each one equals the independent computation for its own reference."""
    graph = gml(route_edges())
    for reference in ("White", "Black"):
        got = by_group(mediate(payload(k4, graph, refs={"race": reference})))
        want = per_group_direct(k4, reference, ["C", "E"])
        for g, dec in got.items():
            assert dec["natural_direct_effect"] == pytest.approx(want[g], abs=1e-9), (reference, g)


# ---------------------------------------------------------------- 6. which group is the reference


def test_by_default_the_reference_is_the_largest_group(k4):
    env = mediate(payload(k4, gml(route_edges())))
    counts = k4["race"].value_counts()
    assert {(d["control_value"], d["reference_source"]) for d in env["data"]["decompositions"]} == {
        ("White", "largest")
    }
    assert env["data"]["warnings"] == [
        f"No reference group was named for 'race', so its largest group 'White' "
        f"({counts['White']} of 1000 rows) is the reference each other group is compared with."
    ]


def test_a_tie_for_the_largest_group_goes_to_the_label_that_sorts_first():
    rs = np.random.RandomState(3)
    race = np.array(["b", "a", "c"] * 100 + ["b", "a"] * 50, dtype=object)
    m = (race == "b") * 0.5 + rs.normal(0, 1, len(race))
    y = (race == "c") * 0.3 + m + rs.normal(0, 1, len(race))
    df = pd.DataFrame({"race": race, "M": m, "Y": y})
    env = mediate(payload(df, gml([("race", "M"), ("M", "Y"), ("race", "Y")])))
    decs = env["data"]["decompositions"]
    assert [(d["treatment_value"], d["control_value"]) for d in decs] == [("b", "a"), ("c", "a")]
    read_by("largest", env["data"]["warnings"][0])


@pytest.mark.parametrize("named", ["Black", " Black ", "Black  "])
def test_a_named_reference_is_found_exactly_or_once_the_spaces_around_it_are_trimmed(k4, named):
    env = mediate(payload(k4, gml(route_edges()), refs={"race": named}))
    decs = env["data"]["decompositions"]
    assert {(d["control_value"], d["reference_source"]) for d in decs} == {("Black", "named")}
    assert [d["treatment_value"] for d in decs] == ["White", "Asian", "Hispanic"]
    assert env["data"]["warnings"] == []


@pytest.mark.parametrize("named", ["Purple", "black", "  "])
def test_a_reference_that_is_not_a_group_falls_back_to_the_largest(k4, named):
    env = mediate(payload(k4, gml(route_edges()), refs={"race": named}))
    decs = env["data"]["decompositions"]
    assert {(d["control_value"], d["reference_source"]) for d in decs} == {("White", "largest")}
    (sentence,) = env["data"]["warnings"]
    if not named.strip():
        # Nothing was named: a blank name is no name.
        read_by("largest", sentence)
        return
    assert sentence == (
        f"The reference group {named!r} named for 'race' is not one of its groups "
        f"('Asian', 'Black', 'Hispanic', 'White'), so its largest group 'White' is the "
        f"reference instead."
    )
    assert read_by("not_a_group", sentence)[1:] == (
        "race",
        "'Asian', 'Black', 'Hispanic', 'White'",
        "'White'",
    )


def test_two_groups_that_match_once_trimmed_match_neither():
    rs = np.random.RandomState(4)
    race = np.array(["a", " a", "b"] * 60, dtype=object)
    m = rs.normal(0, 1, len(race))
    df = pd.DataFrame({"race": race, "M": m, "Y": m + rs.normal(0, 1, len(race))})
    env = mediate(payload(df, gml([("race", "M"), ("M", "Y"), ("race", "Y")]), refs={"race": "a "}))
    assert {d["reference_source"] for d in env["data"]["decompositions"]} == {"largest"}
    read_by("not_a_group", env["data"]["warnings"][0])


def test_a_group_list_longer_than_eight_says_how_many_more(k4):
    df = k4.assign(race=[f"g{i % 12:02d}" for i in range(len(k4))])
    env = mediate(payload(df, gml(route_edges()), refs={"race": "x"}))
    assert env["data"]["warnings"] == [
        "The reference group 'x' named for 'race' is not one of its groups ('g00', 'g01', "
        "'g02', 'g03', 'g04', 'g05', 'g06', 'g07' and 4 more), so its largest group 'g00' "
        "is the reference instead."
    ]


QUANTITY_SENTENCE = (
    "The reference group '1' named for 'race' is not used: 'race' holds numbers, so it is "
    "read as a quantity and each effect is the change in the outcome for one step up in "
    "'race'."
)


@pytest.mark.parametrize("fixture", ["zero_one_backdoor_only", "continuous"])
def test_a_reference_named_for_a_numeric_attribute_is_not_used(fixture):
    df, graph = numeric_fixtures()[fixture]
    read_by("quantity", QUANTITY_SENTENCE)
    # The same rows with no reference named (test_a_numeric_decomposition_changes_
    # only_where_a_correction_applies holds those to the recorded results).
    want = mediate(payload(df, graph))["data"]
    for refs in ({"race": "1"}, {"race": 1}):
        got = mediate(payload(df, graph, refs=refs))["data"]
        assert got["warnings"] == [QUANTITY_SENTENCE] + want["warnings"]
        assert_same(got["decompositions"], want["decompositions"])


def test_a_reference_named_for_a_numeric_attribute_is_not_used_in_the_stress_tests():
    df, graph = numeric_fixtures()["zero_one_backdoor_only"]
    want = refute(payload(df, graph))
    got = refute(payload(df, graph, refs={"race": "1"}))
    assert got["data"]["warnings"] == [QUANTITY_SENTENCE] + want["data"]["warnings"]
    got["data"]["warnings"] = want["data"]["warnings"]
    assert_same(got, want)


# ---------------------------------------------------------------- 7. degenerate inputs


def test_more_than_twenty_groups_are_refused(k4):
    df = k4.assign(race=[f"g{i % 25}" for i in range(len(k4))])
    reason = (
        "Refused: 'race' holds 25 different text values, more than the 20 groups this module "
        "compares one by one, so nothing was measured for it. Merge rare values into larger "
        "groups, or record 'race' as a number if it is a quantity."
    )
    read_by("too_many", reason)
    env = mediate(payload(df, gml(route_edges())))
    (dec,) = env["data"]["decompositions"]
    assert dec["notes"] == [reason]
    assert all(dec[key] is None for key in EFFECTS)
    assert "treatment_value" not in dec
    assert env["data"]["warnings"] == [f"race -> M -> Y: {reason}"]
    stress = th.handle_refute(payload(df, gml(route_edges())))["data"]
    assert stress["warnings"] == [reason]
    assert stress["base_estimate"] is None and "contrasts" not in stress


def test_twenty_groups_are_still_compared(k4):
    df = k4.assign(race=[f"g{i % 20:02d}" for i in range(len(k4))])
    decs = mediate(payload(df, gml(route_edges())))["data"]["decompositions"]
    assert len(decs) == 19
    assert all(isinstance(d["total_effect"], float) for d in decs)


@pytest.mark.parametrize("n_rows", [1, 2, 3, 4])
def test_a_group_of_fewer_than_five_rows_is_not_measured(k4, n_rows, no_refuters):
    """As the stress tests do not stress-test it. Measured before with 2 'Asian' rows: a
    total effect of -1.08 against a truth of 0.79, published with a caution only."""
    keep = k4["race"].ne("Hispanic") | k4.index.isin(k4.index[k4["race"] == "Hispanic"][:n_rows])
    df = k4[keep]
    p = payload(df, gml(route_edges()))
    got = by_group(mediate(p))
    thin = got["Hispanic"]
    n_white = int((df["race"] == "White").sum())
    sentence = (
        f"Not measured: 'Hispanic' of 'race' has {n_rows} row(s) and the reference group "
        f"'White' has {n_white}, below the 5 this module treats as a minimum, so nothing was "
        f"measured for this contrast."
    )
    assert read_by("thin_not_measured", sentence)[2] == str(n_rows)
    assert thin["n_treatment"] == n_rows
    assert thin["notes"] == [sentence]
    assert all(thin[key] is None for key in EFFECTS)
    stress = by_group_stress(refute(p)["data"])
    read_by("thin_not_tested", stress["Hispanic"]["warnings"][0])
    assert stress["Hispanic"]["base_estimate"] is None
    for g in ("Black", "Asian"):
        assert isinstance(got[g]["total_effect"], float)
        assert stress[g]["base_estimate"] == pytest.approx(got[g]["total_effect"], abs=1e-12)


def test_a_reference_of_fewer_than_five_rows_refuses_every_contrast(k4, no_refuters):
    keep = k4["race"].ne("Hispanic") | k4.index.isin(k4.index[k4["race"] == "Hispanic"][:3])
    p = payload(k4[keep], gml(route_edges()), refs={"race": "Hispanic"})
    decs = mediate(p)["data"]["decompositions"]
    assert [d["treatment_value"] for d in decs] == ["White", "Black", "Asian"]
    for d in decs:
        assert d["notes"][0].startswith("Not measured: ") and d["n_control"] == 3
        assert all(d[key] is None for key in EFFECTS)


def _unreadable_mediator(df: pd.DataFrame, group: str) -> pd.DataFrame:
    out = df.copy().astype({"M": object})
    out.loc[out["race"] == group, "M"] = "unknown"
    return out


def test_a_group_with_no_usable_row_is_listed_with_no_numbers(k4):
    df = _unreadable_mediator(k4, "Hispanic")
    decs = mediate(payload(df, gml(route_edges())))["data"]["decompositions"]
    assert [d["treatment_value"] for d in decs] == ["Black", "Asian", "Hispanic"]
    gone = decs[-1]
    assert (gone["n_treatment"], gone["control_value"]) == (0, "White")
    assert all(gone[key] is None for key in EFFECTS)
    assert gone["notes"][0] == (
        "No row of 'Hispanic' of 'race' is left once the rows with an unreadable value are "
        "left out, so it is not compared with 'White'."
    )
    read_by("no_group_rows", gone["notes"][0])
    n_hisp = int((k4["race"] == "Hispanic").sum())
    assert f"M ({n_hisp} of 1000)" in gone["notes"][1]
    assert all(isinstance(d["total_effect"], float) for d in decs[:-1])


def test_a_reference_with_no_usable_row_is_refused(k4):
    df = _unreadable_mediator(k4, "Hispanic")
    env = mediate(payload(df, gml(route_edges()), refs={"race": "Hispanic"}))
    (dec,) = env["data"]["decompositions"]
    reason = (
        "Refused: no row of the reference group 'Hispanic' of 'race' is left once the rows "
        "with an unreadable value are left out, so no group was compared with it and "
        "nothing was measured."
    )
    read_by("no_reference_rows", reason)
    assert dec["notes"][-1] == reason
    assert all(dec[key] is None for key in EFFECTS)
    assert env["data"]["warnings"] == [f"race -> M -> Y: {reason}"]


def _missing_race(df: pd.DataFrame, rows: int) -> pd.DataFrame:
    out = df.copy().astype({"race": object})
    out.loc[out.index[:rows], "race"] = np.nan
    return out


def test_a_quarter_of_the_attribute_missing_is_refused_by_the_ceiling(k4):
    env = mediate(payload(_missing_race(k4, 250), gml(route_edges())))
    (dec,) = env["data"]["decompositions"]
    assert dec["notes"][0].startswith(
        "Unreadable values were DROPPED, not imputed: race (250 of 1000). 250 of 1000 row(s)"
    )
    assert dec["notes"][1].startswith(
        "Refused: 250 of 1000 row(s) (25.0%) have a value that cannot be read in race, above "
        "the 20% ceiling."
    )
    assert dec["total_effect"] is None and dec["natural_direct_effect"] is None


def test_a_few_missing_cells_leave_the_analysis_and_are_named(k4):
    df = _missing_race(k4, 60)
    df.loc[df.index[60:100], "M"] = np.nan
    decs = mediate(payload(df, gml(route_edges())))["data"]["decompositions"]
    note = (
        "Unreadable values were DROPPED, not imputed: M (40 of 1000), race (60 of 1000). "
        "100 of 1000 row(s) left the NDE regression; it rests on the 900 row(s) that carry "
        "a value for every variable."
    )
    kept = df.iloc[100:]
    for d in decs:
        assert note in d["notes"]
        assert d["n_treatment"] == int((kept["race"] == d["treatment_value"]).sum())
        assert d["n_control"] == int((kept["race"] == "White").sum())
    # One row set for the total and the direct effect: the same numbers as on
    # the 900 complete rows alone.
    alone = by_group(mediate(payload(kept, gml(route_edges()))))
    for d in decs:
        for key in EFFECTS:
            assert d[key] == pytest.approx(alone[d["treatment_value"]][key], abs=1e-9)


def test_empty_cells_in_the_backdoor_set_and_a_parent_of_the_outcome_leave_with_their_rows(k4):
    df = k4.copy()
    df.loc[df.index[:30], "C"] = np.nan
    df.loc[df.index[30:70], "E"] = np.nan
    decs = mediate(payload(df, gml(route_edges())))["data"]["decompositions"]
    note = (
        "Unreadable values were DROPPED, not imputed: C (30 of 1000), E (40 of 1000). "
        "70 of 1000 row(s) left the NDE regression; it rests on the 930 row(s) that carry "
        "a value for every variable."
    )
    alone = by_group(mediate(payload(df.iloc[70:], gml(route_edges()))))
    for d in decs:
        assert note in d["notes"]
        for key in EFFECTS:
            assert d[key] == pytest.approx(alone[d["treatment_value"]][key], abs=1e-9)


THIN_MEDIATOR = (
    "Thin contrast: only 3 of 400 row(s) differ from the modal value of mediator 'M' (0.0), "
    "below the 5 this module treats as a minimum elsewhere. The split below rests on those "
    "3 row(s)."
)


def test_a_mediator_few_rows_move_is_cautioned_as_for_an_attribute_that_holds_numbers():
    rs = np.random.RandomState(12)
    race = rs.choice(["White", "Black", "Asian"], size=400, p=[0.5, 0.3, 0.2]).astype(object)
    m = np.zeros(400)
    m[[5, 50, 300]] = 1.0
    df = pd.DataFrame({"race": race, "M": m, "Y": 0.4 * (race == "Black") + 0.7 * m})
    df["Y"] += rs.normal(0, 1, 400)
    graph = gml([("race", "M"), ("M", "Y"), ("race", "Y")])
    decs = mediate(payload(df, graph))["data"]["decompositions"]
    assert [d["treatment_value"] for d in decs] == ["Black", "Asian"]
    for d in decs:
        assert THIN_MEDIATOR in d["notes"]
    (numeric,) = mediate(payload(zero_one(df), graph))["data"]["decompositions"]
    assert THIN_MEDIATOR in numeric["notes"]


def test_the_share_mediated_is_undefined_where_a_contrast_is_noise_on_its_two_groups_rows():
    """The floor compares the total effect times the spread of the group's 0/1 column
    over the rows of the group and the reference with a millionth of the outcome's
    spread. Here the total effect of 'Big' sits between the floors that spread over
    those rows and over all rows give, so only the first reads it as no disparity."""
    rs = np.random.RandomState(13)
    race = np.array(["Big"] * 600 + ["Mid"] * 300 + ["Ref"] * 100, dtype=object)
    m = 0.5 * (race == "Mid") + rs.normal(0, 1, 1000)
    y = 0.8 * m + 0.3 * (race == "Mid") + rs.normal(0, 1, 1000)
    big, ref = race == "Big", race == "Ref"
    pair, everyone = float(np.std(big[big | ref])), float(np.std(big))
    y[big] -= y[big].mean() - y[ref].mean()
    tiny = 1e-6 * float(np.std(y)) / math.sqrt(pair * everyone)
    y[big] += tiny
    df = pd.DataFrame({"race": race, "M": m, "Y": y})
    decs = by_group(mediate(payload(df, gml(ROUTE), refs={"race": "Ref"})))
    noise = decs["Big"]
    assert noise["total_effect"] == pytest.approx(tiny, rel=1e-6)
    assert (
        noise["total_effect"] * pair
        < 1e-6 * float(np.std(df["Y"]))
        < (noise["total_effect"] * everyone)
    )
    assert noise["proportion_mediated"] is None
    assert noise["natural_indirect_effect"] == pytest.approx(
        noise["total_effect"] - noise["natural_direct_effect"], abs=1e-12
    )
    assert noise["notes"][-1] == (
        f"proportion_mediated is undefined: the total effect ({noise['total_effect']:.4g}) is "
        f"indistinguishable from zero at the scale of this data, so there is no disparity for "
        f"a share of it to be mediated."
    )
    assert isinstance(decs["Mid"]["proportion_mediated"], float)


def test_a_mediator_mostly_unreadable_is_refused_not_read_as_labels(k4):
    """A quantity with a majority of markers is still a quantity (BGL-S2b).

    Read as text, 600 "unknown" cells and 400 numbers would be 401 groups of
    one 0/1 column each. Its markers are unreadable instead, as on the numeric
    path, and the ceiling refuses the route.
    """
    df = k4.copy().astype({"M": object})
    df.loc[df.index[:600], "M"] = "unknown"
    env = mediate(payload(df, gml(route_edges())))
    (dec,) = env["data"]["decompositions"]
    assert dec["notes"][0].startswith(
        "Unreadable values were DROPPED, not imputed: M (600 of 1000). 600 of 1000 row(s)"
    )
    assert dec["notes"][1].startswith(
        "Refused: 600 of 1000 row(s) (60.0%) have a value that cannot be read in M, above "
        "the 20% ceiling."
    )
    assert all(dec[key] is None for key in EFFECTS)


# ---------------------------------------------------------------- 7a. the rows the stress tests rest on


def stress_unreadable(listing: str, dropped: int, before: int) -> str:
    return (
        f"Unreadable values were DROPPED, not imputed: {listing}. {dropped} of {before} "
        f"row(s) left the stress tests; {before - dropped} row(s) carry a value for every "
        f"variable they use."
    )


def test_an_empty_cell_of_a_text_modifier_leaves_its_row_out_of_the_stress_tests(no_refuters):
    """The stress tests rest on the decomposition's rows. Left in, the two empty
    'education' cells were one more value of it that only 'White' rows hold, so DoWhy's
    fit could not average any other group's effect over it: on these rows every contrast
    was refused ("no row where 'race' is 'Black' holds an empty cell for 'education'"),
    each of which the decomposition measured."""
    df = platform_like()
    pacific = (df["race"] == "Pacific").to_numpy()
    df.loc[pacific, "education"] = np.random.RandomState(9).choice(EDUCATION, int(pacific.sum()))
    assert (pd.crosstab(df["race"], df["education"]) > 0).all().all()
    white = np.flatnonzero(df["race"].to_numpy() == "White")[:2]
    df.loc[white, "education"] = None
    df = as_read(df)
    p = payload(df, PLATFORM_GRAPH)
    decs = by_group(mediate(p))
    stress = refute(p)["data"]
    note = stress_unreadable("education (2 of 800)", 2, 800)
    assert read_by("stress_unreadable", note) == ("education (2 of 800)", "2", "800", "798")
    assert stress["warnings"][-1] == note
    for d in decs.values():
        assert (
            "Unreadable values were DROPPED, not imputed: education (2 of 800). 2 of 800 row(s) "
            "left the NDE regression; it rests on the 798 row(s) that carry a value for every "
            "variable."
        ) in d["notes"]
    want = per_group_total(df.drop(index=white), "White", ["age", "education", "gender"])
    contrasts = by_group_stress(stress)
    assert list(contrasts) == list(decs) and set(decs) == {"Black", "Hispanic", "Asian", "Pacific"}
    for g, c in contrasts.items():
        assert c["base_estimate"] == pytest.approx(decs[g]["total_effect"], abs=1e-9), g
        assert c["base_estimate"] == pytest.approx(want[g], abs=1e-9), g


def test_empty_cells_of_numbers_and_of_the_outcome_leave_their_rows_out_of_the_stress_tests(
    no_refuters, k4
):
    """Left in, an empty cell of C or E failed DoWhy's fit ("exog contains inf or nans")
    and one of the outcome made it return nan, so no contrast had a base estimate, where
    the decomposition left their rows out."""
    df = k4.copy()
    df.loc[3, "C"] = np.nan
    df.loc[4, "E"] = np.nan
    df.loc[5, "Y"] = np.nan
    p = payload(df, gml(route_edges()))
    stress = refute(p)["data"]
    listing = "C (1 of 1000), E (1 of 1000), Y (1 of 1000)"
    assert stress["warnings"][-1] == stress_unreadable(listing, 3, 1000)
    decs = by_group(mediate(p))
    named = f"Unreadable values were DROPPED, not imputed: {listing}. 3 of 1000 row(s) left the NDE"
    for g, c in by_group_stress(stress).items():
        assert any(n.startswith(named) for n in decs[g]["notes"]), g
        assert c["base_estimate"] == pytest.approx(decs[g]["total_effect"], abs=1e-9), g


def test_a_quarter_of_a_modifier_empty_refuses_the_stress_tests_by_the_ceiling(no_refuters, k4):
    df = k4.copy()
    df.loc[df.index[:250], "E"] = np.nan
    p = payload(df, gml(route_edges()))
    stress = refute(p)["data"]
    refusal = (
        "Refused: 250 of 1000 row(s) (25.0%) have a value that cannot be read in E, above the "
        "20% ceiling. The stress tests are NOT run on the remainder: whether the unreadable "
        "rows differ from the readable ones cannot be established from the readable ones. No "
        "base estimate is reported, and robustness_score is unavailable."
    )
    assert read_by("stress_ceiling", refusal) == ("250", "1000", "25.0", "E", "20")
    read_by("largest", stress["warnings"][0])
    assert stress["warnings"][1:] == [stress_unreadable("E (250 of 1000)", 250, 1000), refusal]
    assert stress["base_estimate"] is None and stress["outcomes"] == []
    assert "contrasts" not in stress and stress["e_value"]["e_value"] is None
    (dec,) = mediate(p)["data"]["decompositions"]
    assert dec["notes"][1].startswith(
        "Refused: 250 of 1000 row(s) (25.0%) have a value that cannot be read in E, above the "
        "20% ceiling. The decomposition is NOT reported"
    )


@pytest.mark.parametrize("reference", [None, "Hispanic"])
def test_a_group_whose_rows_all_hold_an_empty_modifier_cell_is_left_out_of_the_stress_tests(
    no_refuters, k4, reference
):
    """As in the decomposition: the group is listed with no numbers, and as the reference
    it refuses every contrast."""
    df = k4.copy()
    hispanic = (df["race"] == "Hispanic").to_numpy()
    df.loc[hispanic, "E"] = np.nan
    n = int(hispanic.sum())
    p = payload(df, gml(route_edges()), refs=None if reference is None else {"race": reference})
    stress = refute(p)["data"]
    decs = mediate(p)["data"]["decompositions"]
    note = stress_unreadable(f"E ({n} of 1000)", n, 1000)
    if reference is None:
        gone = (
            "No row of 'Hispanic' of 'race' is left once the rows with an unreadable value are "
            "left out, so it is not compared with 'White'."
        )
        assert stress["warnings"][-1] == note
        contrasts = by_group_stress(stress)
        assert contrasts["Hispanic"]["warnings"] == [gone]
        assert (contrasts["Hispanic"]["n_treatment"], contrasts["Hispanic"]["base_estimate"]) == (
            0,
            None,
        )
        assert decs[-1]["notes"][0] == gone and decs[-1]["treatment_value"] == "Hispanic"
        totals = {d["treatment_value"]: d["total_effect"] for d in decs}
        for g in ("Black", "Asian"):
            n_g = int((df.loc[~hispanic, "race"] == g).sum())
            assert contrasts[g]["n_treatment"] == n_g
            assert contrasts[g]["base_estimate"] == pytest.approx(totals[g], abs=1e-9)
    else:
        reason = (
            "Refused: no row of the reference group 'Hispanic' of 'race' is left once the rows "
            "with an unreadable value are left out, so no group was compared with it and "
            "nothing was measured."
        )
        assert stress["warnings"] == [note, reason]
        assert "contrasts" not in stress and stress["base_estimate"] is None
        assert decs[0]["notes"][-1] == reason


def test_the_stress_tests_row_sentences_are_read_by_their_own_rules_alone():
    """The decomposition's note and refusal keep their words and their rules; the stress
    tests' two are read by their own rules, which read neither of the decomposition's."""
    import re

    sentences = {
        "stress_unreadable": stress_unreadable("E (2 of 588)", 2, 588),
        "stress_ceiling": (
            "Refused: 250 of 1000 row(s) (25.0%) have a value that cannot be read in E, above "
            "the 20% ceiling. The stress tests are NOT run on the remainder: whether the "
            "unreadable rows differ from the readable ones cannot be established from the "
            "readable ones. No base estimate is reported, and robustness_score is unavailable."
        ),
        "decomposition_note": (
            "Unreadable values were DROPPED, not imputed: E (2 of 588). 2 of 588 row(s) left "
            "the NDE regression; it rests on the 586 row(s) that carry a value for every "
            "variable."
        ),
        "decomposition_ceiling": (
            "Refused: 250 of 1000 row(s) (25.0%) have a value that cannot be read in E, above "
            "the 20% ceiling. The decomposition is NOT reported on the remainder: whether the "
            "unreadable rows differ from the readable ones cannot be established from the "
            "readable ones. Nothing was measured for the direct and indirect split."
        ),
    }
    for rule in ("stress_unreadable", "stress_ceiling"):
        read = {name for name, s in sentences.items() if re.match(PLATFORM_RULES[rule], s)}
        assert read == {rule}, rule


# ---------------------------------------------------------------- 7b. a group the covariates tell apart

ISLAND_GRAPH = gml(
    [("C", "race"), ("C", "M"), ("C", "Y"), ("race", "M"), ("race", "Y"), ("M", "Y")]
)


def island(n_asian: int = 60, seed: int = 7) -> pd.DataFrame:
    """Every 'Asian' row, and no other row, has C 'island'.

    The true direct effect of 'Asian' against 'White' is 1.0 and the effect of C
    'island' 2.0; no row separates the two. Measured before the check: an 'Asian'
    total effect of 2.04 and a direct effect of 1.45, with no note.
    """
    rs = np.random.RandomState(seed)
    race = np.array(
        ["White"] * 300 + ["Black"] * 150 + ["Hispanic"] * 90 + ["Asian"] * n_asian, dtype=object
    )
    n = len(race)
    c = np.where(race == "Asian", "island", rs.choice(["north", "south"], size=n))
    m = 1.0 + 0.5 * (race == "Black") + 0.8 * (c == "north") + rs.normal(0, 1, n)
    y = (
        1.0 * (race == "Asian")
        + 2.0 * (c == "island")
        - 0.4 * (race == "Black")
        + 0.6 * (c == "north")
        + 0.9 * m
        + rs.normal(0, 1, n)
    )
    return pd.DataFrame({"race": race, "C": c, "M": m, "Y": y})


def not_identified(g: str, r: str, held: str, names: str) -> str:
    return (
        f"Not identified: every row where 'race' is {g} holds {held}, and no row where 'race' "
        f"is {r} holds the same, so in these rows the effect of 'race' cannot be told apart "
        f"from the effect of {names}, and nothing was measured for this contrast."
    )


ISLAND_SENTENCE = not_identified("'Asian'", "'White'", "'island' for 'C'", "'C'")


@pytest.fixture
def no_refuters(monkeypatch):
    """The stress tests' base estimates only: no refuter runs."""
    from vfairness.operations.causal import refute as rf

    monkeypatch.setattr(rf, "_REFUTERS", [])


@pytest.mark.parametrize("n_asian", [60, 7])
def test_a_group_the_covariates_already_tell_apart_is_not_measured(no_refuters, n_asian):
    df = as_read(island(n_asian))
    p = payload(df, ISLAND_GRAPH)
    decs = by_group(mediate(p))
    assert read_by("not_identified", ISLAND_SENTENCE) == (
        "race",
        "'Asian'",
        "'island' for 'C'",
        "'White'",
        "'C'",
    )
    asian = decs["Asian"]
    assert all(asian[key] is None for key in EFFECTS)
    # No note on what a direct effect holds equal: none is reported.
    assert asian["notes"] == [ISLAND_SENTENCE]
    assert (asian["n_treatment"], asian["control_value"]) == (n_asian, "White")
    # Every other contrast's total effect is measured, and is what an independent
    # computation on the same rows gives: no other group holds 'island', so each takes
    # the effect of C from every group together, and the effect of 'island' itself,
    # which no row shows apart from 'Asian', drops out of their contrasts.
    taken = {g: [0, 1] for g in ("White", "Black", "Hispanic")}
    total = per_group_total(df, "White", ["C"], taken)
    mediator_unknown = (
        "The direct and indirect split is not identified for this contrast: the rows where "
        "'race' is 'White' do not show what 'M' would be in that group at the values of 'C' "
        "that other rows hold, so the direct effect cannot be averaged over every row. Only "
        "the total effect is reported."
    )
    assert read_by("mediator_unknown", mediator_unknown) == ("race", "'White'", "M", "'C'")
    for g in ("Black", "Hispanic"):
        assert decs[g]["total_effect"] == pytest.approx(total[g], abs=1e-9)
        assert not any(n.startswith("Not identified") for n in decs[g]["notes"])
        # The direct effect sets the mediator to its value in 'White' at every row's C,
        # and no 'White' row (nor any but 'Asian') shows the mediator at 'island'.
        assert decs[g]["notes"][-1] == mediator_unknown
        assert decs[g]["natural_direct_effect"] is None
    stress = {c["treatment_value"]: c for c in refute(p)["data"]["contrasts"]}
    assert stress["Asian"]["warnings"] == [ISLAND_SENTENCE]
    assert stress["Asian"]["base_estimate"] is None and stress["Asian"]["outcomes"] == []
    assert stress["Asian"]["e_value"]["e_value"] is None
    for g in ("Black", "Hispanic"):
        assert stress[g]["base_estimate"] == pytest.approx(decs[g]["total_effect"], abs=1e-12)


def test_an_attribute_that_holds_numbers_and_one_covariate_level_coincide_is_not_measured(
    no_refuters,
):
    df = island().assign(race=lambda d: (d["race"] == "Asian").astype(int))
    p = payload(df, ISLAND_GRAPH)
    sentence = not_identified("1", "0", "'island' for 'C'", "'C'")
    env = mediate(p)["data"]
    (dec,) = env["decompositions"]
    assert dec["notes"] == [sentence]
    assert all(dec[key] is None for key in EFFECTS)
    assert env["warnings"] == [f"race -> M -> Y: {sentence}"]
    stress = refute(p)["data"]
    assert stress["warnings"] == [sentence]
    assert stress["base_estimate"] is None and stress["e_value"]["e_value"] is None


@pytest.mark.parametrize("zero_one", [False, True])
def test_an_empty_cell_of_a_text_covariate_leaves_the_stress_tests_checked(no_refuters, zero_one):
    """Measured on these rows with the check skipped on such a cell: an 'Asian' base
    estimate of 2.40 (E-value 7.28), and 0.75 once 'north' was spelled 'a north', which
    changes no measurement; coded 0 and 1, 2.39 and 0.73. The stress tests of a text
    attribute leave the cell's row out, as its decomposition does; for an attribute that
    holds numbers DoWhy gets every row, the empty cell one more value of C, and the check
    takes it the same way."""
    df = island()
    df.loc[int(np.flatnonzero(df["race"].to_numpy() == "White")[0]), "C"] = None
    g, r = ("'Asian'", "'White'") if not zero_one else ("1", "0")
    if zero_one:
        df["race"] = (df["race"] == "Asian").astype(int)
    sentence = not_identified(g, r, "'island' for 'C'", "'C'")
    for frame in (df, df.assign(C=df["C"].replace({"north": "a north"}))):
        stress = refute(payload(frame, ISLAND_GRAPH))["data"]
        target = stress if zero_one else by_group_stress(stress)["Asian"]
        assert target["warnings"][-1] == sentence
        assert target["base_estimate"] is None and target["outcomes"] == []
        decs = mediate(payload(frame, ISLAND_GRAPH))["data"]["decompositions"]
        dec = decs[0] if zero_one else {d["treatment_value"]: d for d in decs}["Asian"]
        assert sentence in dec["notes"] and dec["total_effect"] is None
        if not zero_one:
            # The other groups are measured on the decomposition's rows.
            assert stress["warnings"][-1] == stress_unreadable("C (1 of 600)", 1, 600)
            totals = {d["treatment_value"]: d["total_effect"] for d in decs}
            for other in ("Black", "Hispanic"):
                assert by_group_stress(stress)[other]["base_estimate"] == pytest.approx(
                    totals[other], abs=1e-9
                )


def by_group_stress(stress: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {c["treatment_value"]: c for c in stress["contrasts"]}


def split_not_identified(g: str, r: str, held: str, names: str) -> str:
    return (
        f"The direct and indirect split is not identified for this contrast: every row where "
        f"'race' is {g} holds {held}, and no row where 'race' is {r} holds the same, so in "
        f"these rows the direct effect of 'race' cannot be told apart from the effect of "
        f"{names}. Only the total effect is reported."
    )


def rare_mediator(seed: int = 8) -> pd.DataFrame:
    """A text mediator whose value 'rare' every 'Asian' row holds, and no other row."""
    rs = np.random.RandomState(seed)
    race = np.array(["White"] * 300 + ["Black"] * 150 + ["Hispanic"] * 90 + ["Asian"] * 60)
    c = rs.normal(0, 1, len(race))
    latent = 0.5 * (race == "Black") + 0.6 * c + rs.normal(0, 1, len(race))
    m = np.where(latent > 0.4, "high", np.where(latent < -0.4, "low", "mid")).astype(object)
    m[race == "Asian"] = "rare"
    level = {"low": -1.0, "mid": 0.0, "high": 1.0, "rare": 0.5}
    y = (
        1.0 * (race == "Asian")
        - 0.4 * (race == "Black")
        + np.array([level[v] for v in m])
        - 0.4 * c
        + rs.normal(0, 1, len(race))
    )
    return pd.DataFrame({"race": race, "C": c, "M": m, "Y": y})


@pytest.mark.parametrize("case", ["two values", "rare value", "rare value, 0/1", "M is race"])
def test_a_group_only_the_mediator_tells_apart_keeps_its_total_effect(no_refuters, case):
    """The total effect holds no mediator equal, so a group only the mediator tells
    apart still has one: the decomposition's, the stress-tested base estimate and one
    least-squares fit per group on the backdoor set alike. Only the split is not identified,
    and it is not reported. Before, the whole contrast was refused, and with it a total
    effect the data identify."""
    if case == "two values":
        rs = np.random.RandomState(8)
        df = island()
        asian = (df["race"] == "Asian").to_numpy()
        df["M"] = np.where(asian, rs.choice(["reef", "lagoon"], size=len(df)), "land")
        df["C"] = rs.normal(0, 1, len(df))
        held = "'lagoon' or 'reef' for 'M'"
    elif case == "M is race":
        rs = np.random.RandomState(9)
        c = rs.normal(0, 1, 400)
        race = (rs.random_sample(400) < 1 / (1 + np.exp(-c))).astype(int)
        y = -1.2 * race + 0.5 * c + rs.normal(0, 1, 400)
        df = pd.DataFrame({"race": race, "C": c, "M": race.astype(float), "Y": y})
        held = "1 for 'M'"
    else:
        df = rare_mediator()
        held = "'rare' for 'M'"
    zero_one = case in ("rare value, 0/1", "M is race")
    if case == "rare value, 0/1":
        df["race"] = (df["race"] == "Asian").astype(int)
    df = as_read(df)
    p = payload(df, ISLAND_GRAPH)
    stress = refute(p)["data"]
    decs = mediate(p)["data"]["decompositions"]
    if zero_one:
        (dec,) = decs
        coded = df.assign(race=df["race"].map({1: "one", 0: "zero"}))
        total = per_group_total(coded, "zero", ["C"])["one"]
        base, g, r = stress["base_estimate"], "1", "0"
    else:
        dec = {d["treatment_value"]: d for d in decs}["Asian"]
        total = per_group_total(df, "White", ["C"])["Asian"]
        base, g, r = by_group_stress(stress)["Asian"]["base_estimate"], "'Asian'", "'White'"
        assert dec["notes"][0].startswith("Contrast: 'race' 'Asian'")
    sentence = split_not_identified(g, r, held, "'M'")
    assert read_by("split_not_identified", sentence)[:3] == ("race", g, held)
    assert dec["total_effect"] == pytest.approx(total, abs=1e-9)
    assert base == pytest.approx(total, abs=1e-9)
    assert dec["natural_direct_effect"] is None and dec["natural_indirect_effect"] is None
    assert dec["proportion_mediated"] is None
    assert dec["notes"][-1] == sentence
    assert not any(n.startswith("NDE adjusted") for n in dec["notes"])
    if not zero_one:
        black = {d["treatment_value"]: d for d in decs}["Black"]
        assert isinstance(black["natural_direct_effect"], float)
        assert "NDE adjusted for backdoor set: C" in black["notes"]


def assumed_names(notes: Sequence[str], g: str, v: str = "Y") -> List[str]:
    """The columns the shared-slope notes of ``notes`` name for group ``g`` (as printed) on
    ``v``; each note is read by its platform rule."""
    import re

    out: List[str] = []
    for n in notes:
        if n.startswith("Assumed for this contrast"):
            _, group, names, var = read_by("shared_slope", n)
            if group == g and var == v:
                out += re.findall(r"'([^']+)'", names)
    return out


def assumed(g: str, names: str, v: str = "Y") -> str:
    return (
        f"Assumed for this contrast: the rows where 'race' is {g} are too few or too alike to "
        f"show the effect of {names} on '{v}' within that group, so the effect measured "
        f"across all groups is used for them; if it differs in that group, the contrast is "
        f"biased."
    )


def test_modifiers_that_coincide_only_together_are_named_together():
    """Two other causes of the outcome that only together are the 'Asian' column, and are
    0 on every other row. Every effect holds them equal, so 'Asian' cannot be told apart
    from them; the other groups are measured, and the two columns, which hold one value
    on their rows, drop out of their contrasts."""
    rs = np.random.RandomState(8)
    df = island()
    asian = (df["race"] == "Asian").to_numpy()
    share = rs.uniform(0.2, 0.8, len(df))
    df = df.assign(X1=asian * share, X2=asian * (1 - share), Z=rs.normal(0, 1, len(df)))
    graph = gml(
        [("C", "race"), ("C", "M"), ("C", "Y"), ("race", "M"), ("race", "Y"), ("M", "Y")]
        + [("X1", "Y"), ("X2", "Y"), ("Z", "Y")]
    )
    df["C"] = rs.choice(["north", "south"], size=len(df))
    decs = by_group(mediate(payload(df, graph)))
    sentence = not_identified("'Asian'", "'White'", "values for 'X1' and 'X2'", "'X1' and 'X2'")
    assert decs["Asian"]["notes"] == [sentence]
    assert all(decs["Asian"][key] is None for key in EFFECTS)
    want = per_group_total(df, "White", ["C", "X1", "X2", "Z"])
    for g in ("Black", "Hispanic"):
        assert decs[g]["total_effect"] == pytest.approx(want[g], abs=1e-9), g
        assert not any(n.startswith(("Assumed", "Not identified")) for n in decs[g]["notes"])


def test_a_backdoor_column_and_a_modifier_that_coincide_only_within_a_group_are_measured(
    no_refuters,
):
    """The 'Asian' rows with E = 1 are exactly its rows with C 'island'. Within 'Asian' the
    effect of E cannot be told from that of C's 'island', so 'Asian' takes E's effect from
    every group together and says so; 'White' and 'Black', which hold no 'island', take C's.
    Before, DoWhy's fit took E only as products with the group columns, and the whole
    'Asian' contrast was refused."""
    rs = np.random.RandomState(3)
    race = np.array(["White"] * 300 + ["Black"] * 150 + ["Asian"] * 40, dtype=object)
    n = len(race)
    e = (rs.random_sample(n) < 0.5).astype(float)
    c = rs.choice(["north", "south"], size=n).astype(object)
    c[(race == "Asian") & (e == 1)] = "island"
    m = 0.3 * (race == "Black") + rs.normal(0, 1, n)
    y = 0.5 * (race == "Asian") + 0.8 * m + 0.4 * e + rs.normal(0, 1, n)
    df = as_read(pd.DataFrame({"race": race, "C": c, "E": e, "M": m, "Y": y}))
    p = payload(df, MODIFIER_GRAPH)
    decs = by_group(mediate(p))
    stress = by_group_stress(refute(p)["data"])
    asian = decs["Asian"]
    assert assumed("'Asian'", "'E'") in asian["notes"]
    assert assumed("'White'", "'C'") in asian["notes"]
    assert assumed("'Asian'", "'E'") in stress["Asian"]["warnings"]
    # C as 0/1 columns for 'north' and 'south' (indices 0, 1), then E (index 2).
    taken = {"Asian": [2], "White": [0, 1], "Black": [0, 1]}
    want = per_group_total(df, "White", ["C", "E"], taken)
    assert asian["total_effect"] == pytest.approx(want["Asian"], abs=1e-9)
    assert stress["Asian"]["base_estimate"] == pytest.approx(asian["total_effect"], abs=1e-12)
    assert stress["Black"]["base_estimate"] == pytest.approx(
        decs["Black"]["total_effect"], abs=1e-12
    )


@pytest.mark.parametrize("zero_one", [False, True])
def test_a_reference_whose_rows_hold_one_value_of_a_column_takes_its_effect_from_every_group(
    no_refuters, zero_one
):
    """B blocks the path from a hidden cause U of 'race' and is a parent of the outcome
    that 'race' does not cause. With B 0 on every 'White' row, the reference cannot show
    how B acts within it, takes that from every group together, and every contrast says
    so. Before, DoWhy took B as products with the group columns and every contrast was
    refused."""
    rs = np.random.RandomState(4)
    race = np.array(["White"] * 300 + ["Black"] * 150 + ["Asian"] * 80, dtype=object)
    n = len(race)
    b = rs.normal(0, 1, n)
    m = 0.5 * (race == "Black") + rs.normal(0, 1, n)
    y = 0.4 * (race == "Asian") + 0.7 * m + 0.6 * b + rs.normal(0, 1, n)
    graph = gml([("U", "race"), ("U", "B"), ("B", "Y"), ("race", "M"), ("race", "Y"), ("M", "Y")])
    held = pd.DataFrame({"race": race, "B": np.where(race == "White", 0.0, b), "M": m, "Y": y})
    reference, groups = "'White'", held
    if zero_one:
        held = held[held["race"] != "Black"]
        groups = held
        held = held.assign(race=(held["race"] == "Asian").astype(int))
        reference = "0"
    p = payload(held, graph)
    decs = mediate(p)["data"]["decompositions"]
    stress = refute(p)["data"]
    contrasts = [stress] if zero_one else stress["contrasts"]
    want = per_group_total(groups, "White", ["B"], {"White": [0]})
    assert len(decs) == len(contrasts) == (1 if zero_one else 2)
    for dec, contrast in zip(decs, contrasts):
        g = "Asian" if zero_one else dec["treatment_value"]
        assert assumed(reference, "'B'") in dec["notes"]
        assert assumed(reference, "'B'") in contrast["warnings"]
        assert dec["total_effect"] == pytest.approx(want[g], abs=1e-9)
        assert contrast["base_estimate"] == pytest.approx(dec["total_effect"], abs=1e-12)


def test_columns_that_coincide_only_with_each_other_leave_the_attribute_measured():
    """A design rank deficient in the other columns alone still measures the attribute,
    as the fit without the duplicate column does (only a rank deficiency in the
    attribute itself is refused)."""
    df = as_read(zero_one(simulate(2, 300, seed=21)))
    df["Z"] = 2.0 * df["C"] + 1.0
    edges = route_edges() + [("Z", "M")]
    (dec,) = mediate(payload(df, gml(edges)))["data"]["decompositions"]
    assert not any(n.startswith("Not identified") for n in dec["notes"])
    coded = df.assign(race=df["race"].map({1: "one", 0: "zero"}))
    want = per_group_direct(coded, "zero", ["C", "E", "Z"])["one"]
    assert dec["natural_direct_effect"] == pytest.approx(want, abs=1e-9)
    assert not any(n.startswith("Assumed") for n in dec["notes"])


# ---------------------------------------------------------------- 7c. the values a group's rows lack
#
# DoWhy's total-effect fit took a parent of the outcome (or of the mediator) that the
# attribute does not cause, an effect modifier, only as products with each group's 0/1
# column, so a group whose rows missed some of its values had no estimate there and the
# contrast was refused. Each group now has its own fit, and a group whose rows cannot
# show how a column acts takes that from every group together, and says so.


MODIFIER_GRAPH = gml(
    [("C", "race"), ("C", "M"), ("C", "Y"), ("race", "M"), ("race", "Y"), ("M", "Y"), ("E", "Y")]
)


def one_value_of_e(value: float, n_asian: int, seed: int = 21) -> pd.DataFrame:
    """E, a 0/1 parent of the outcome only, is ``value`` on every 'Asian' row.

    Refused before. The truth for 'Asian' against 'White' is 1.54 (1.0 direct, 0.9
    times 0.6 through M).
    """
    rs = np.random.RandomState(seed)
    race = np.array(
        ["White"] * 400 + ["Black"] * 200 + ["Hispanic"] * 100 + ["Asian"] * n_asian, dtype=object
    )
    n = len(race)
    c = rs.normal(0, 1, n)
    e = (rs.random_sample(n) < 0.5).astype(float)
    e[race == "Asian"] = value
    direct = {"White": 0.0, "Black": -0.4, "Hispanic": 0.3, "Asian": 1.0}
    alpha = {"White": 0.0, "Black": -1.0, "Hispanic": -0.5, "Asian": 0.6}
    m = np.array([alpha[g] for g in race]) + 0.6 * c + rs.normal(0, 1, n)
    y = np.array([direct[g] for g in race]) + 0.9 * m + 0.8 * c + 1.2 * e + rs.normal(0, 1, n)
    return pd.DataFrame({"race": race, "C": c, "E": e, "M": m, "Y": y})


#: Recodings of E that change no measurement.
RECODINGS = {
    "as it is": lambda e: e,
    "shifted by 10": lambda e: e + 10,
    "0 and 1 swapped": lambda e: 1 - e,
}


@pytest.mark.parametrize("value, n_asian", [(1.0, 9), (0.0, 12)])
def test_a_group_whose_rows_hold_one_value_of_a_modifier_takes_its_effect_from_every_group(
    no_refuters, value, n_asian
):
    """'Asian' is measured under each recoding, says it took the effect of E from every
    group (its 9 or 12 rows keep their own slope of C), and every number stays as it is;
    it equals the independent computation."""
    src = one_value_of_e(value, n_asian)
    seen: Dict[Tuple[str, str], List[Any]] = {}
    sentence = assumed("'Asian'", "'E'")
    assert read_by("shared_slope", sentence) == ("race", "'Asian'", "'E'", "Y")
    for recode in RECODINGS.values():
        df = as_read(src.assign(E=recode(src["E"])))
        p = payload(df, MODIFIER_GRAPH)
        decs = by_group(mediate(p))
        stress = by_group_stress(refute(p)["data"])
        assert "E" in assumed_names(decs["Asian"]["notes"], "'Asian'")
        assert "E" in assumed_names(stress["Asian"]["warnings"], "'Asian'")
        want = per_group_total(df, "White", ["C", "E"])
        for g in ("Black", "Hispanic", "Asian"):
            assert decs[g]["total_effect"] == pytest.approx(want[g], abs=1e-9), g
            assert stress[g]["base_estimate"] == pytest.approx(decs[g]["total_effect"], abs=1e-12)
            for key in EFFECTS:
                seen.setdefault((g, key), []).append(decs[g][key])
    for (g, key), values in seen.items():
        assert values == pytest.approx([values[0]] * len(values), abs=1e-9), (g, key)


def test_an_attribute_that_holds_numbers_and_one_value_of_a_modifier_is_measured(no_refuters):
    src = one_value_of_e(1.0, 12)
    src = src[src["race"].isin(["White", "Asian"])]
    totals = []
    for shift in (0.0, 10.0):
        df = as_read(src.assign(race=(src["race"] == "Asian").astype(int), E=src["E"] + shift))
        p = payload(df, MODIFIER_GRAPH)
        (dec,) = mediate(p)["data"]["decompositions"]
        assert "E" in assumed_names(dec["notes"], "1")
        stress = refute(p)["data"]
        assert "E" in assumed_names(stress["warnings"], "1")
        assert stress["base_estimate"] == pytest.approx(dec["total_effect"], abs=1e-12)
        totals.append(dec["total_effect"])
    assert totals[1] == pytest.approx(totals[0], abs=1e-9)
    want = per_group_total(as_read(src), "White", ["C", "E"])["Asian"]
    assert totals[0] == pytest.approx(want, abs=1e-9)


def lacking_a_value(seed: int = 5) -> pd.DataFrame:
    """E, a text parent of the outcome only, is 'a', 'b' or 'c', and no 'Asian' row is 'c'."""
    rs = np.random.RandomState(seed)
    race = np.array(
        ["White"] * 400 + ["Black"] * 200 + ["Hispanic"] * 100 + ["Asian"] * 15, dtype=object
    )
    n = len(race)
    c = rs.normal(0, 1, n)
    e = rs.choice(["a", "b", "c"], size=n, p=[0.4, 0.4, 0.2]).astype(object)
    asian = race == "Asian"
    e[asian] = rs.choice(["a", "b"], size=int(asian.sum()))
    effect = {"White": 0.0, "Black": -0.4, "Hispanic": 0.3, "Asian": 1.0}
    shift = {"a": 0.0, "b": 0.5, "c": 1.5}
    y = (
        np.array([effect[g] for g in race])
        + 0.8 * c
        + np.array([shift[v] for v in e])
        + rs.normal(0, 1, n)
    )
    return pd.DataFrame({"race": race, "C": c, "E": e, "Y": y})


@pytest.mark.parametrize("spelled", [{}, {"a": "z"}, {"c": "0c"}])
def test_a_group_that_lacks_a_value_of_a_text_modifier_is_measured_however_it_is_spelled(
    no_refuters, spelled
):
    """Refused before (the review's seed 4: an 'Asian' total of 0.7051 by least squares,
    truth 0.79). 'Asian' takes the effect of E, all its values together, from every
    group: taking only the value it lacks would make the number depend on which value
    the coding leaves out."""
    graph = gml([("C", "race"), ("C", "Y"), ("race", "Y"), ("E", "Y")])
    df = as_read(lacking_a_value().assign(E=lambda d: d["E"].replace(spelled)))
    stress = by_group_stress(refute(payload(df, graph, mediators=()))["data"])
    assert "E" in assumed_names(stress["Asian"]["warnings"], "'Asian'")
    want = per_group_total(as_read(lacking_a_value()), "White", ["C", "E"])
    for g in ("Black", "Hispanic", "Asian"):
        assert stress[g]["base_estimate"] == pytest.approx(want[g], abs=1e-9), g


def test_a_group_of_one_row_is_not_measured_however_a_modifier_is_coded(k4):
    """Measured before the checks: a 'Hispanic' total effect of -1.95, and -0.27, -3.73 and
    -2.13 with E recoded as 10 E, E + 5 and 1 - E."""
    keep = k4["race"].ne("Hispanic") | k4.index.isin(k4.index[k4["race"] == "Hispanic"][:1])
    for recode in (lambda e: e, lambda e: 10 * e, lambda e: e + 5, lambda e: 1 - e):
        df = as_read(k4[keep].assign(E=lambda d: recode(d["E"])))
        decs = by_group(mediate(payload(df, gml(route_edges()))))
        assert decs["Hispanic"]["notes"][0].startswith("Not measured: 'Hispanic' of 'race' has 1")
        assert all(decs["Hispanic"][key] is None for key in EFFECTS)
        assert all(isinstance(decs[g]["total_effect"], float) for g in ("Black", "Asian"))


def constant_e(seed: int = 0) -> pd.DataFrame:
    """Four groups, the backdoor set C and a mediator; E, added by the test, holds one value."""
    rs = np.random.RandomState(seed)
    race = np.array(
        ["White"] * 350 + ["Black"] * 180 + ["Hispanic"] * 90 + ["Asian"] * 11, dtype=object
    )
    rs.shuffle(race)
    n = len(race)
    c = rs.normal(0, 1, n) + 0.5 * (race == "Black")
    alpha = {"White": 0.0, "Black": -0.8, "Hispanic": -0.4, "Asian": 0.5}
    direct = {"White": 0.0, "Black": -0.5, "Hispanic": 0.35, "Asian": 0.9}
    m = np.array([alpha[g] for g in race]) + 0.5 * c + rs.normal(0, 1, n)
    y = np.array([direct[g] for g in race]) + 0.8 * m + 0.7 * c + rs.normal(0, 1, n)
    return pd.DataFrame({"race": race, "C": c, "M": m, "Y": y})


def test_a_modifier_that_holds_one_value_on_every_row_changes_no_number(no_refuters):
    """It modifies nothing and the fits leave it out. Measured before this was handled,
    on these rows with E = 1: a 'Black' total effect of -0.963 in both handlers, where
    least squares without E gives -1.168."""
    src = constant_e()
    want = per_group_total(src, "White", ["C"])
    for value in (1.0, 3.0, 10.0):
        p = payload(src.assign(E=value), MODIFIER_GRAPH)
        decs = by_group(mediate(p))
        stress = by_group_stress(refute(p)["data"])
        for g in ("Black", "Hispanic", "Asian"):
            assert decs[g]["total_effect"] == pytest.approx(want[g], abs=1e-9), (value, g)
            assert stress[g]["base_estimate"] == pytest.approx(want[g], abs=1e-9), (value, g)


PLATFORM_GRAPH = gml(
    [("race", "M"), ("race", "Y"), ("M", "Y")]
    + [(v, w) for v in ("gender", "age", "education") for w in ("M", "Y")]
)
EDUCATION = ["Bachelor", "High school", "Master", "Doctorate"]


def platform_like(seed: int = 12) -> pd.DataFrame:
    """The attribute a root and every covariate a parent of the mediator and the outcome,
    as the platform draws them, so DoWhy takes each covariate only as products with the
    group columns. No 'Pacific' row holds 'Doctorate'; no effect varies in truth."""
    rs = np.random.RandomState(seed)
    groups = ["White", "Black", "Hispanic", "Asian", "Pacific"]
    race = rs.choice(groups, size=800, p=[0.52, 0.2, 0.12, 0.12, 0.04]).astype(object)
    gender = (rs.random_sample(800) < 0.5).astype(int)
    age = np.round(rs.normal(40, 12, 800))
    education = rs.choice(EDUCATION, size=800, p=[0.3, 0.4, 0.2, 0.1]).astype(object)
    pacific = race == "Pacific"
    education[pacific] = rs.choice(EDUCATION[:3], size=int(pacific.sum()))
    gain = np.array(
        [{"Bachelor": 0.5, "High school": 0.0, "Master": 0.8}.get(v, 1.2) for v in education]
    )
    a = {"White": 0.0, "Black": -0.5, "Hispanic": -0.2, "Asian": 0.3, "Pacific": 0.4}
    d = {"White": 0.0, "Black": -0.4, "Hispanic": -0.15, "Asian": 0.25, "Pacific": 0.3}
    m = (
        np.array([a[g] for g in race])
        + 0.3 * gender
        + 0.02 * (age - 40)
        + gain
        + rs.normal(0, 1, 800)
    )
    y = (
        np.array([d[g] for g in race])
        + 0.8 * m
        - 0.2 * gender
        + 0.01 * (age - 40)
        + 0.3 * gain
        + rs.normal(0, 1, 800)
    )
    return pd.DataFrame(
        {"race": race, "gender": gender, "age": age, "education": education, "M": m, "Y": y}
    )


def test_spelling_one_value_of_a_covariate_otherwise_changes_no_reported_number(no_refuters):
    """'Bachelor' spelled 'Undergraduate' changes no measurement, so it changes no number
    in either handler. Measured on these data before the checks: a 'Pacific' total effect
    of 0.8489 in both handlers, and 0.8485 with the value spelled otherwise. 'Pacific',
    which holds no 'Doctorate', is measured and takes the effect of 'education' from
    every group."""
    df = as_read(platform_like())
    counts = pd.crosstab(df["race"], df["education"])
    assert counts.loc["Pacific", "Doctorate"] == 0
    assert (counts.drop(index="Pacific") > 0).all().all()
    runs = []
    for frame in (df, df.assign(education=df["education"].replace({"Bachelor": "Undergraduate"}))):
        p = payload(frame, PLATFORM_GRAPH)
        runs.append((by_group(mediate(p)), by_group_stress(refute(p)["data"])))
    for decs, stress in runs:
        assert "education" in assumed_names(decs["Pacific"]["notes"], "'Pacific'")
        assert "education" in assumed_names(stress["Pacific"]["warnings"], "'Pacific'")
        assert all(
            isinstance(decs[g]["total_effect"], float)
            for g in ("Black", "Hispanic", "Asian", "Pacific")
        )
    (decs, stress), (respelled, restressed) = runs
    for g in decs:
        for key in EFFECTS:
            a, b = decs[g][key], respelled[g][key]
            assert (a is None and b is None) or a == pytest.approx(b, abs=1e-9), (g, key)
        a, b = stress[g]["base_estimate"], restressed[g]["base_estimate"]
        assert (a is None and b is None) or a == pytest.approx(b, abs=1e-9), g


@pytest.mark.parametrize("case", ["text attribute, C", "0/1 attribute, C", "0/1 attribute, itself"])
def test_an_infinite_cell_is_left_to_the_fits_to_report(no_refuters, case):
    """A CSV cell 'inf' reads as an infinity. With the check taking the cell, the
    stress-test task failed with 'SVD did not converge'; then the fits failed on it and
    said so. G2-05 (2026-12-01): that refused everything over one cell an empty cell
    would not have refused, so the row is now left out and counted like one, and the
    rest is measured by the decomposition and the stress tests alike."""
    k, column = (3, "C") if case.startswith("text") else (2, "race" if "itself" in case else "C")
    df = simulate(k, 300, seed=4)
    if k == 2:
        df = zero_one(df).astype({"race": float})
    df = df.astype({column: object})
    df.loc[5, column] = "inf"
    p = payload(df, gml(route_edges()))
    stress = refute(p)["data"]
    results = stress["contrasts"] if k == 3 else [stress]
    assert results and all(isinstance(r["base_estimate"], float) for r in results)
    said = " ".join(stress["warnings"] + [w for c in results for w in c["warnings"]])
    assert f"{column} (1 of 300)" in said and "Could not establish base estimate" not in said
    decs = mediate(p)["data"]["decompositions"]
    assert decs and all(isinstance(d["total_effect"], float) for d in decs)
    assert all(any(f"{column} (1 of 300)" in n for n in d["notes"]) for d in decs)
    assert not any("Mediation raised" in n for d in decs for n in d["notes"])


def test_each_identification_sentence_is_read_by_its_own_rule_alone():
    """A platform tries its rules in order, so none of these may read another's sentence."""
    import re

    sentences = {
        "not_identified": ISLAND_SENTENCE,
        "split_not_identified": split_not_identified("'Asian'", "'White'", "'rare' for 'M'", "'M'"),
        "total_not_identified": (
            "The total effect is not identified for this contrast: every row where 'race' is "
            "'Asian' holds 1 for 'Q', and no row where 'race' is 'White' holds the same, so in "
            "these rows the total effect of 'race' cannot be told apart from the effect of 'Q'. "
            "Only the direct effect is reported."
        ),
        "mediator_unknown": (
            "The direct and indirect split is not identified for this contrast: the rows where "
            "'race' is 'White' do not show what 'M' would be in that group at the values of 'C' "
            "that other rows hold, so the direct effect cannot be averaged over every row. Only "
            "the total effect is reported."
        ),
        "shared_slope": assumed("'Asian'", "'E'"),
        "thin_not_measured": (
            "Not measured: 'Asian' of 'race' has 3 row(s) and the reference group 'White' has "
            "400, below the 5 this module treats as a minimum, so nothing was measured for this "
            "contrast."
        ),
        "whole_numbers": (
            "'race' holds only the 4 whole numbers 1, 2, 3 and 4, so it is read as a quantity and "
            "each effect is the change in the outcome for one step up in 'race'. If these "
            "numbers are codes for groups, store 'race' as text: each group is then compared "
            "with a reference group."
        ),
        "graph_not_identified": (
            "A directed path from 'race' to 'Y' exists, and DoWhy found no identification "
            "strategy for it with the variables available."
        ),
        "descendant": (
            "The direct and indirect split is not identified: 'W' causes both 'M' and 'Y' and is "
            "itself caused by 'race', so no adjustment separates the direct effect from the "
            "indirect one. Only the total effect is reported."
        ),
        "hidden": (
            "The direct and indirect split is not identified: a hidden common cause of 'M' and "
            "'Y' is drawn in the graph, so no adjustment separates the direct effect from the "
            "indirect one. Only the total effect is reported."
        ),
        "thin_not_tested": (
            "Not stress-tested: 'Asian' of 'race' has 3 row(s) and the reference group 'White' "
            "has 400, below the 5 this module treats as a minimum, so this contrast was not "
            "stress-tested."
        ),
    }
    for rule in sentences:
        read = {name for name, s in sentences.items() if re.match(PLATFORM_RULES[rule], s)}
        assert read == {rule}, rule


# ---------------------------------------------------------------- 8. stress tests

STRESS_GRAPH = gml([("race", "Y"), ("C", "race"), ("C", "Y"), ("E", "Y")])
SHIFT = {"White": 0.0, "Black": -0.12, "Asian": 0.05, "Hispanic": -0.07}


def binary_outcome(n: int = 600, seed: int = 77, no_group: int = 12) -> pd.DataFrame:
    rs = np.random.RandomState(seed)
    groups, p = LABELS[4]
    c = rs.normal(0, 1, n)
    e = rs.normal(0, 1, n)
    race = rs.choice(groups, size=n, p=p).astype(object)
    prob = np.clip(0.5 + np.array([SHIFT[g] for g in race]) + 0.05 * c + 0.04 * e, 0.02, 0.98)
    y = (rs.random_sample(n) < prob).astype(int)
    race[:no_group] = np.nan
    return pd.DataFrame({"race": race, "Y": y, "C": c, "E": e})


@pytest.fixture(scope="module")
def stressed() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    df = binary_outcome()
    return df, refute(payload(df, STRESS_GRAPH, mediators=()))


def test_three_or_more_groups_are_stress_tested_one_contrast_at_a_time(stressed):
    df, env = stressed
    d = env["data"]
    counts = df["race"].value_counts()
    assert d["base_estimate"] is None and d["outcomes"] == [] and d["robustness_score"] is None
    assert (d["control_value"], d["n_control"], d["reference_source"]) == (
        "White",
        int(counts["White"]),
        "largest",
    )
    assert d["warnings"] == [
        "'race' holds 4 groups, so its effect is 3 contrasts, each group against the "
        "reference group 'White', and each contrast is stress-tested on its own (see "
        "contrasts). No single effect of 'race' is reported.",
        f"No reference group was named for 'race', so its largest group 'White' "
        f"({counts['White']} of {int(counts.sum())} rows) is the reference each other group "
        f"is compared with.",
        stress_unreadable("race (12 of 600)", 12, 600),
    ]
    for rule, sentence in zip(("wrapper", "largest", "stress_unreadable"), d["warnings"]):
        read_by(rule, sentence)
    assert d["e_value"]["e_value"] is None
    assert d["e_value"]["reason"] == "There is no estimate to compute an E-value for."
    assert [c["treatment_value"] for c in d["contrasts"]] == ["Black", "Asian", "Hispanic"]
    for c in d["contrasts"]:
        g = c["treatment_value"]
        assert (c["control_value"], c["n_treatment"], c["n_control"]) == (
            "White",
            int(counts[g]),
            int(counts["White"]),
        )
        assert c["warnings"][0] == (
            f"Contrast: 'race' {g!r} against the reference group 'White', on {counts[g]} and "
            f"{counts['White']} row(s). Each effect is the change in the outcome when 'race' "
            f"is {g!r} instead of 'White'."
        )
        assert [o["test_name"] for o in c["outcomes"]] == [
            "Placebo treatment",
            "Random common cause",
            "Data subset",
            "Dummy outcome",
        ]
        assert isinstance(c["base_estimate"], float)
        assert "contrasts" not in c


def test_each_contrast_has_the_e_value_of_its_own_two_groups(stressed):
    """A 0/1 outcome: the risk ratio is read against the REFERENCE group's risk."""
    df, env = stressed
    p0 = float(df.loc[df["race"] == "White", "Y"].mean())
    for c in env["data"]["contrasts"]:
        rr = (p0 + c["base_estimate"]) / p0
        rr = rr if rr >= 1 else 1 / rr
        assert c["e_value"]["e_value"] == pytest.approx(rr + math.sqrt(rr * (rr - 1)), abs=1e-9)
        assert c["e_value"]["method"] == "risk_ratio_from_risk_difference"


def test_each_contrast_of_three_or_more_groups_is_the_least_squares_contrast(stressed, no_refuters):
    """Every group against the reference itself, on the rows that hold a group: with
    the reference the largest group and with one named that is not, on data with 12
    rows that hold none. One least-squares fit per group on C and E."""
    df, by_default = stressed
    named = refute(payload(df, STRESS_GRAPH, refs={"race": "Asian"}, mediators=()))
    for env, reference in ((by_default, "White"), (named, "Asian")):
        want = per_group_total(df, reference, ["C", "E"])
        contrasts = env["data"]["contrasts"]
        assert {c["treatment_value"] for c in contrasts} == set(want)
        for c in contrasts:
            assert c["control_value"] == reference
            assert c["base_estimate"] == pytest.approx(want[c["treatment_value"]], abs=1e-9), c[
                "treatment_value"
            ]


def test_a_thin_group_is_not_stress_tested():
    src = simulate(2, 300, seed=21)
    df = src[src["race"].eq("White") | src.index.isin(src.index[src["race"] == "Black"][:4])]
    d = refute(payload(df, gml(route_edges())))["data"]
    n_white = int((df["race"] == "White").sum())
    assert (d["treatment_value"], d["n_treatment"], d["n_control"]) == ("Black", 4, n_white)
    assert d["base_estimate"] is None and d["outcomes"] == []
    sentence = (
        f"Not stress-tested: 'Black' of 'race' has 4 row(s) and the reference group 'White' "
        f"has {n_white}, below the 5 this module treats as a minimum, so this contrast was "
        f"not stress-tested."
    )
    read_by("thin_not_tested", sentence)
    assert d["warnings"][-1] == sentence
    read_by("largest", d["warnings"][0])


@pytest.mark.parametrize(
    "ticks, n_run",
    [
        # The budget spent: the first contrast ends at 150.5 s.
        ([0.0, 0.0, 0.0, 150.5, 150.5, 151.0], 1),
        # m6 (third review): 50 s left, and the first contrast took 100 s. Read only
        # before a contrast starts, the budget let one begun at 149 s end near 260 s
        # (at 100000 rows one contrast took about 110 s), close to the task's 300 s.
        ([0.0, 0.0, 0.0, 100.0, 100.0, 100.0], 1),
        # Room left: every contrast runs.
        ([0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 30.0], 3),
    ],
)
def test_the_time_budget_leaves_the_later_contrasts_untested(monkeypatch, k4, ticks, n_run):
    from types import SimpleNamespace

    from vfairness.operations.causal import refute as rf

    ran: List[str] = []

    def fake_refute_into(result, *args, **kwargs):
        ran.append(result.treatment_value)
        result.base_estimate = 0.1
        return result

    clock = iter(ticks)
    monkeypatch.setattr(rf, "_refute_into", fake_refute_into)
    monkeypatch.setattr(rf, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    out = rf.run_refutation_suite(gml(route_edges()), k4, "race", "Y")
    assert ran == [c.treatment_value for c in out.contrasts[:n_run]]
    for c in out.contrasts[n_run:]:
        sentence = (
            f"Not stress-tested in this run: testing {c.treatment_value!r} as well would have "
            f"taken the stress tests of 'race' past this module's time budget of 150 s."
        )
        assert read_by("budget", sentence) == (repr(c.treatment_value), "race", "150")
        assert c.warnings == [sentence]
        assert c.base_estimate is None and c.outcomes == []


# ---------------------------------------------------------------- 9. the DoWhy facts the design rests on


def _dowhy_model(df: pd.DataFrame):
    from dowhy import CausalModel

    model = CausalModel(data=df, treatment="race", outcome="Y", graph=gml(route_edges()))
    return model, model.identify_effect(proceed_when_unidentifiable=True)


def test_dowhy_fails_on_raw_labels_where_the_outcome_has_another_parent(k4):
    """Pinned: the production failure, and the reason for the per-modifier flag."""
    model, estimand = _dowhy_model(k4)
    with pytest.raises(ValueError, match="Found unknown categories"):
        model.estimate_effect(
            estimand,
            method_name="backdoor.linear_regression",
            treatment_value="Black",
            control_value="White",
        )


@pytest.mark.skipif(
    int(pd.__version__.split(".")[0]) < 3,
    reason="pandas 3 introduced the text dtype a CSV column of words is read as",
)
def test_dowhys_placebo_fails_on_the_text_dtype_so_the_keys_are_categories(k4):
    """Pinned: the reason the attribute is handed to DoWhy as a category column (DoWhy's
    per-modifier re-estimates are turned off here, which fail on text values)."""
    model, estimand = _dowhy_model(k4)
    base = model.estimate_effect(
        estimand,
        method_name="backdoor.linear_regression",
        treatment_value="Black",
        control_value="White",
        method_params={"init_params": {"need_conditional_estimates": False}},
    )
    with pytest.raises(UnboundLocalError):
        model.refute_estimate(estimand, base, method_name="placebo_treatment_refuter")


# ---------------------------------------------------------------- 10. one person's what-if

WHATIF_GRAPH = gml(route_edges(confounder=False))
#: White to Black in the linear model with each person's own noise kept.
WHITE_TO_BLACK = (DIRECT["Black"] - DIRECT["White"]) + THETA * (ALPHA["Black"] - ALPHA["White"])


@pytest.fixture(scope="module")
def whatif_data() -> pd.DataFrame:
    return as_read(simulate(4, 300, seed=31, confounder=False))


def _person(df: pd.DataFrame, group: str = "White") -> Dict[str, Any]:
    row = df[df["race"] == group].iloc[0]
    return {k: (v if k == "race" else float(v)) for k, v in row.items()}


def whatif(df: pd.DataFrame, record: Dict[str, Any], value: Any, graph: str = WHATIF_GRAPH):
    from dowhy import gcm

    from vfairness.operations.causal.counterfactual import compute_counterfactual

    np.random.seed(1)
    # Model selection in this process: the same answer without starting a pool
    # of worker processes (see the module docstring).
    before = gcm.config.default_n_jobs
    gcm.config.set_default_n_jobs(1)
    try:
        return compute_counterfactual(graph, df, "race", "Y", record, value)
    finally:
        gcm.config.set_default_n_jobs(before)


@pytest.fixture(scope="module")
def white_to_black(whatif_data):
    return whatif(whatif_data, _person(whatif_data), "Black")


def test_a_person_is_moved_to_another_group(white_to_black):
    assert white_to_black.notes == []
    assert white_to_black.effect == pytest.approx(WHITE_TO_BLACK, abs=0.3)


@pytest.mark.parametrize("spelling, value", [("as text", "Black"), ("with spaces", " Black ")])
def test_a_record_sent_as_text_or_with_spaces_gives_the_typed_answer(
    whatif_data, white_to_black, spelling, value
):
    record = _person(whatif_data)
    if spelling == "as text":
        record = {k: str(v) for k, v in record.items()}
    if spelling == "with spaces":
        record["race"] = " White "
    got = whatif(whatif_data, record, value)
    assert got.effect == pytest.approx(white_to_black.effect, abs=1e-9)
    assert got.counterfactual_value == pytest.approx(white_to_black.counterfactual_value, abs=1e-9)
    if spelling == "as text":
        assert len(got.notes) == 1 and got.notes[0].startswith("The factual 'Y' arrived as text")
    else:
        assert got.notes == []
        assert got.individual_id is None and got.treatment == "race"


@pytest.fixture
def nothing_is_fitted(monkeypatch):
    def fitted(*args, **kwargs):
        raise AssertionError("a model was fitted")

    monkeypatch.setattr("dowhy.gcm.auto.assign_causal_mechanisms", fitted)
    monkeypatch.setattr("dowhy.gcm.fit", fitted)


GROUPS_OF_RACE = "'Asian', 'Black', 'Hispanic', 'White'"


def test_a_group_that_does_not_exist_is_refused_before_anything_is_fitted(
    whatif_data, nothing_is_fitted
):
    got = whatif(whatif_data, _person(whatif_data), "Martian")
    sentence = (
        f"The intervention value 'Martian' is not one of the groups of 'race' "
        f"({GROUPS_OF_RACE}), so there is no such group to set it to and no counterfactual "
        f"was computed."
    )
    assert got.notes == [sentence]
    assert read_by("intervention", sentence)[2] == GROUPS_OF_RACE
    assert got.effect is None and got.counterfactual_value is None


def test_a_record_whose_group_does_not_exist_is_refused_before_anything_is_fitted(
    whatif_data, nothing_is_fitted
):
    record = dict(_person(whatif_data), race="Purple")
    got = whatif(whatif_data, record, "Black")
    sentence = (
        f"The factual record holds 'Purple' for 'race', which is not one of its groups "
        f"({GROUPS_OF_RACE}), so this individual's group is unknown to the fitted model and "
        f"no counterfactual was computed."
    )
    assert got.notes == [sentence]
    read_by("factual", sentence)
    assert got.effect is None


@pytest.mark.parametrize("dropped", [("race",), ("race", "M")])
def test_a_record_without_the_group_is_refused_before_anything_is_fitted(
    whatif_data, nothing_is_fitted, dropped
):
    """The sentence the check after the fit writes, now written before it."""
    record = {k: v for k, v in _person(whatif_data).items() if k not in dropped}
    got = whatif(whatif_data, record, "Black")
    assert got.notes == [
        f"The factual record carries no value for {sorted(dropped)}, which the noise of each "
        f"mechanism is recovered from, so no counterfactual was computed."
    ]
    assert got.effect is None and got.counterfactual_value is None


def test_a_number_that_cannot_be_read_is_refused_before_anything_is_fitted(
    whatif_data, nothing_is_fitted
):
    record = dict(_person(whatif_data), M="about two")
    got = whatif(whatif_data, record, "Black")
    assert got.notes == [
        "The variable 'M' holds 'about two', which is not a number, so no numeric variable "
        "value could be read.",
        "The factual record carries no value for ['M'], which the noise of each mechanism is "
        "recovered from, so no counterfactual was computed.",
    ]
    assert got.effect is None


def test_an_attribute_with_a_cause_is_set_and_answered():
    df = as_read(simulate(4, 300, seed=32))
    got = whatif(df, _person(df), "Black", graph=gml(route_edges()))
    sentence = (
        "Arrows into 'race' were left out for this what-if: 'race' is set to a group, so "
        "what causes it plays no part in this individual's counterfactual."
    )
    read_by("arrows", sentence)
    assert got.notes == [sentence]
    assert got.effect == pytest.approx(WHITE_TO_BLACK, abs=0.35)


WHATIF_GOLDEN = Path(__file__).parent / "fixtures" / "causal_whatif_golden.json"


def numeric_whatif():
    """A 0/1 attribute, one person coded 0, typed record and as text; recorded before the change."""
    df = as_read(zero_one(simulate(2, 300, seed=33, confounder=False)))
    row = df[df["race"] == 0].iloc[0]
    typed = {k: float(v) for k, v in row.items()}
    as_text = {k: str(v) for k, v in row.items()}
    return df, typed, as_text


def test_a_numeric_attribute_is_answered_as_before_also_from_a_record_sent_as_text():
    df, typed, as_text = numeric_whatif()
    first = whatif(df, typed, 1)
    assert_same(first.to_dict(), json.loads(WHATIF_GOLDEN.read_text(encoding="utf-8")), tol=1e-9)
    assert first.effect == pytest.approx(DIRECT["Black"] + THETA * ALPHA["Black"], abs=0.3)
    # Before the change the same person sent as text raised "unsupported operand
    # type(s) for -: 'str' and 'float'".
    again = whatif(df, as_text, "1")
    assert again.effect == pytest.approx(first.effect, abs=1e-9)
    assert len(again.notes) == 1 and again.notes[0].startswith("The factual 'Y' arrived as text")


# ---------------------------------------------------------------- 11. rows sent as JSON


def _as_strings(df: pd.DataFrame) -> List[Dict[str, str]]:
    return [
        {k: ("" if pd.isna(v) else str(v)) for k, v in r.items()} for r in df.to_dict("records")
    ]


def test_rows_sent_as_json_strings_are_read_the_way_a_csv_is_read():
    df = simulate(3, 50, seed=8)
    df.loc[df.index[:3], "M"] = np.nan
    from_json = th.load_dataset_from_payload({"dataset_ref": {"inline_json": _as_strings(df)}})
    from_csv = th.load_dataset_from_payload({"dataset_ref": {"inline_csv": df.to_csv(index=False)}})
    pd.testing.assert_frame_equal(from_json, from_csv)
    assert pd.api.types.is_float_dtype(from_json["M"]) and from_json["M"].isna().sum() == 3


def test_attribution_windows_sent_as_strings_are_compared_as_numbers(monkeypatch):
    """Sent as strings, the outcome's change was tested as a change of labels."""
    from vfairness.operations.causal import attribute as attr

    rs = np.random.RandomState(9)

    def window(n, p):
        race = rs.choice(["White", "Black", "Asian", "Hispanic"], size=n, p=p)
        m = 1.0 + np.array([ALPHA[g] for g in race]) + rs.normal(0, 1, n)
        return pd.DataFrame({"race": race, "M": m, "Y": 2.0 + 0.9 * m + rs.normal(0, 1, n)})

    base, cur = window(400, [0.6, 0.2, 0.1, 0.1]), window(400, [0.3, 0.4, 0.15, 0.15])
    seen: Dict[str, pd.DataFrame] = {}

    def capture(graph, baseline, current, outcome):
        seen["baseline"], seen["current"] = baseline, current
        return attr.AttributionResult(outcome=outcome)

    monkeypatch.setattr(th, "attribute_distribution_change", capture)
    env = th.handle_attribute(
        {
            "serialized": {"gml": gml([("race", "M"), ("M", "Y")])},
            "dataset_ref": {
                "inline_json_baseline": _as_strings(base),
                "inline_json_current": _as_strings(cur),
            },
            "options": {"outcome": "Y"},
        }
    )
    assert env["success"] is True
    pd.testing.assert_frame_equal(seen["baseline"], as_read(base))
    pd.testing.assert_frame_equal(seen["current"], as_read(cur))
    p_typed, test_typed = attr._change_test(seen["baseline"]["Y"], seen["current"]["Y"])
    assert test_typed == "two-sample Kolmogorov-Smirnov" and p_typed < 0.05
    p_text, test_text = attr._change_test(
        pd.DataFrame(_as_strings(base))["Y"], pd.DataFrame(_as_strings(cur))["Y"]
    )
    assert test_text == "chi-square on level counts" and p_text > 0.05


# ---------------------------------------------------------------- 12. the direct-effect corrections

SCM_GOLDEN = Path(__file__).parent / "fixtures" / "causal_scm_two_groups_golden.json"
SCM_EDGES = [("race", "M"), ("M", "Y"), ("race", "Y")]


def two_group_scm():
    """Two groups, recorded before the change: the coding of two groups did not move."""
    from vfairness.operations.causal.scm_counterfactual import scm_counterfactual_fairness

    df = simulate(2, 2000, seed=99, confounder=False, modifier=False)[["race", "M", "Y"]]
    return scm_counterfactual_fairness(
        df, SCM_EDGES, "race", "Y", "Black", "White", threshold=3.0, n_bootstrap=40
    )


def test_two_groups_give_the_scm_answer_recorded_before_the_change():
    assert_same(two_group_scm().to_dict(), json.loads(SCM_GOLDEN.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def scm_four() -> pd.DataFrame:
    return simulate(4, 50000, seed=120, confounder=False, modifier=False)[["race", "M", "Y"]]


@pytest.mark.parametrize(
    "asked, target", [("Black", "White"), ("Hispanic", "Asian"), ("White", "Black")]
)
def test_the_scm_counterfactual_moves_one_group_of_four_to_another(scm_four, asked, target):
    from vfairness.operations.causal.scm_counterfactual import scm_counterfactual_fairness

    got = scm_counterfactual_fairness(
        scm_four, SCM_EDGES, "race", "Y", asked, target, n_bootstrap=0
    )
    want = (DIRECT[target] - DIRECT[asked]) + THETA * (ALPHA[target] - ALPHA[asked])
    assert got.mean_change == pytest.approx(want, abs=0.05)
    assert (got.n_reference, got.n_rows) == (int((scm_four["race"] == asked).sum()), 50000)
    assert set(got.equations["M"]) == {"intercept"} | {
        f"race={g}" for g in LABELS[4][0] if g != asked
    }


@pytest.mark.parametrize(
    "path, truth_of",
    [
        (("race", "Y"), lambda g: DIRECT[g]),
        (("race", "M", "Y"), lambda g: THETA * ALPHA[g]),
    ],
)
def test_a_path_specific_scm_counterfactual_moves_one_group_of_four_along_the_named_arrows(
    scm_four, path, truth_of
):
    """Black moved to Asian along the direct arrow only, or through the mediator only:
    each answer is that path's part of the change the generator draws (0.65 and 1.44
    of 2.09)."""
    from vfairness.operations.causal.scm_counterfactual import scm_counterfactual_fairness

    got = scm_counterfactual_fairness(
        scm_four, SCM_EDGES, "race", "Y", "Black", "Asian", n_bootstrap=0, unfair_paths=[path]
    )
    assert got.mean_change == pytest.approx(truth_of("Asian") - truth_of("Black"), abs=0.05)
    assert got.active_paths == [list(path)]


def test_a_small_group_that_is_not_named_is_kept_and_survives_the_bootstrap():
    from vfairness.operations.causal.scm_counterfactual import scm_counterfactual_fairness

    df = simulate(3, 3000, seed=121, confounder=False, modifier=False)[["race", "M", "Y"]]
    asian = df.index[df["race"] == "Asian"]
    df = df.drop(index=asian[3:])
    got = scm_counterfactual_fairness(
        df, SCM_EDGES, "race", "Y", "Black", "White", n_bootstrap=60, random_state=2
    )
    want = (DIRECT["White"] - DIRECT["Black"]) + THETA * (ALPHA["White"] - ALPHA["Black"])
    assert got.mean_change == pytest.approx(want, abs=0.15)
    lo, hi = got.mean_change_interval
    assert lo < got.mean_change < hi
    with pytest.raises(ValueError, match="Too few complete rows"):
        scm_counterfactual_fairness(df, SCM_EDGES, "race", "Y", "Asian", "White", n_bootstrap=0)


ALSO_SENTENCE = (
    "NDE also adjusted for causes of the mediator or the outcome that 'race' does not cause: E, R"
)


def test_the_direct_effect_holds_equal_the_other_causes_of_the_mediator_and_the_outcome():
    """R causes the mediator and the outcome and race does not cause R. Held equal
    for the backdoor set alone the direct effect of Black was +0.4 off; R is now
    held equal too (and E, which acts on the outcome)."""
    df = as_read(simulate(4, 20000, seed=110, mo=True))
    got = by_group(mediate(payload(df, gml(route_edges(mo=True)))))
    assert read_by("also_adjusted", ALSO_SENTENCE) == ("race", "E, R")
    for g, want in truth(4).items():
        assert ALSO_SENTENCE in got[g]["notes"]
        assert got[g]["total_effect"] == pytest.approx(want["te"], abs=0.1), g
        assert got[g]["natural_direct_effect"] == pytest.approx(want["nde"], abs=0.1), g
        assert got[g]["natural_indirect_effect"] == pytest.approx(want["nie"], abs=0.1), g
    before = treatment_coded(df, "Y ~ {race} + M + Z")
    assert before["Black"] - truth(4)["Black"]["nde"] > 0.3


def test_the_correction_holds_for_an_attribute_that_holds_numbers():
    df = as_read(zero_one(simulate(2, 20000, seed=111, mo=True)))
    env = mediate(payload(df, gml(route_edges(mo=True))))
    (dec,) = env["data"]["decompositions"]
    want = truth(2)["Black"]
    assert dec["total_effect"] == pytest.approx(want["te"], abs=0.1)
    assert dec["natural_direct_effect"] == pytest.approx(want["nde"], abs=0.1)
    assert ALSO_SENTENCE in dec["notes"]
    assert env["data"]["direct_effect_method"] == "per_group_fits_with_mediator_interaction"


def test_a_text_confounder_is_held_equal_by_its_groups_for_a_numeric_attribute():
    df = as_read(zero_one(simulate(2, 20000, seed=112, text_confounder=True)))
    (dec,) = mediate(payload(df, gml(route_edges())))["data"]["decompositions"]
    want = truth(2)["Black"]
    assert dec["total_effect"] == pytest.approx(want["te"], abs=0.1)
    assert dec["natural_direct_effect"] == pytest.approx(want["nde"], abs=0.1)
    assert not any("ordinal" in n for n in dec["notes"])
    # The codes in text order the op used before (high 0, low 1, mid 2) do not
    # hold the confounder equal: pinned, so the difference is not imagined.
    codes = df["C"].map({"high": 0.0, "low": 1.0, "mid": 2.0}).to_numpy()
    y = df["Y"].to_numpy(dtype=float)
    coded = _ols([df["race"], df["M"], codes, df["E"]], y)[1]
    assert abs(coded - want["nde"]) > 0.1


def caused_cause(n: int = 3000, seed: int = 5) -> pd.DataFrame:
    """W is caused by race and causes both M and Y."""
    rs = np.random.RandomState(seed)
    race = rs.choice(["White", "Black", "Asian"], size=n, p=[0.5, 0.3, 0.2]).astype(object)
    w = (race == "Black") * 0.8 + rs.normal(0, 1, n)
    m = (race == "Asian") * 0.5 + 0.6 * w + rs.normal(0, 1, n)
    y = (race == "Black") * -0.3 + 0.9 * m + 0.7 * w + rs.normal(0, 1, n)
    return pd.DataFrame({"race": race, "W": w, "M": m, "Y": y})


ROUTE = [("race", "Y"), ("race", "M"), ("M", "Y")]


@pytest.mark.parametrize("numeric", [False, True])
def test_a_cause_of_both_that_the_attribute_causes_leaves_only_the_total_effect(numeric):
    df = caused_cause()
    if numeric:
        df["race"] = (df["race"] == "Black").astype(int)
    edges = ROUTE + [("race", "W"), ("W", "M"), ("W", "Y")]
    decs = mediate(payload(df, gml(edges)))["data"]["decompositions"]
    sentence = (
        "The direct and indirect split is not identified: 'W' causes both 'M' and 'Y' and "
        "is itself caused by 'race', so no adjustment separates the direct effect from the "
        "indirect one. Only the total effect is reported."
    )
    assert read_by("descendant", sentence) == ("W", "M", "Y", "race")
    assert len(decs) == (1 if numeric else 2)
    for d in decs:
        assert isinstance(d["total_effect"], float)
        assert d["natural_direct_effect"] is None and d["natural_indirect_effect"] is None
        assert d["proportion_mediated"] is None
        assert d["notes"][-1] == sentence
        assert not any(n.startswith("NDE adjusted") for n in d["notes"])


@pytest.mark.parametrize("how", ["not a column", "named hidden"])
def test_a_hidden_common_cause_of_both_leaves_only_the_total_effect(how):
    df = caused_cause().drop(columns=["W"])
    p = payload(df, gml(ROUTE + [("U", "M"), ("U", "Y")]))
    if how == "named hidden":
        p = payload(
            df.assign(U=np.random.RandomState(6).normal(0, 1, len(df))),
            gml(ROUTE + [("U", "M"), ("U", "Y")]),
        )
        p["serialized"]["latent"] = ["U"]
    sentence = (
        "The direct and indirect split is not identified: a hidden common cause of 'M' and "
        "'Y' is drawn in the graph, so no adjustment separates the direct effect from the "
        "indirect one. Only the total effect is reported."
    )
    assert read_by("hidden", sentence) == ("M", "Y")
    for d in mediate(p)["data"]["decompositions"]:
        assert isinstance(d["total_effect"], float) and d["natural_direct_effect"] is None
        assert d["notes"][-1] == sentence


def test_a_measured_common_cause_of_both_is_held_equal():
    """CONTROL: the same graph with U measured and not named hidden is estimated."""
    df = caused_cause().drop(columns=["W"])
    df["U"] = np.random.RandomState(6).normal(0, 1, len(df))
    decs = mediate(payload(df, gml(ROUTE + [("U", "M"), ("U", "Y")])))["data"]["decompositions"]
    for d in decs:
        assert isinstance(d["natural_direct_effect"], float)
        assert (
            "NDE also adjusted for causes of the mediator or the outcome that 'race' does not "
            "cause: U"
        ) in d["notes"]


# ---------------------------------------------------------------- 13. the review of 25 Nov 2026
#
# Each test holds one finding of the independent statistics review of this change,
# on data whose answer is known. Where the defect was a biased number, the test also
# pins that the old estimate is off on the same rows, so it cannot pass by accident.

REVIEW_DIRECT = {"White": 0.0, "Black": -0.40, "Asian": 0.25}
REVIEW_ALPHA = {"White": 0.0, "Black": -1.00, "Asian": 0.60}
#: How the effect of each group varies with the confounder Z, and with the mediator.
REVIEW_BY_Z = {"White": 0.0, "Black": 0.5, "Asian": -0.4}
REVIEW_BY_M = {"White": 0.0, "Black": 0.4, "Asian": -0.3}
REVIEW_EDGES = [("race", "M"), ("race", "Y"), ("M", "Y"), ("C", "M"), ("C", "Y")]
REVIEW_CONFOUNDED = REVIEW_EDGES + [("Z", "race"), ("Z", "M"), ("Z", "Y")]


def review_data(scenario: str, n: int = 30000, seed: int = 0) -> pd.DataFrame:
    """Three groups; C ~ N(1, 1) causes M and Y; M = alpha + 0.7 C (+ 0.5 Z) + e and
    Y = direct + 0.9 M + 0.5 C (+ 0.6 Z) + e. ``scenario`` adds to it:

    * "tied": Z shifts group membership and causes M and Y, and E = 0.9 Z + e causes Y,
      so E is tied to the groups through Z (the review's mod_via_conf);
    * "varies with Z": the same confounded groups, and each group's effect varies with
      Z, whose mean is 0 (confounded_modifier);
    * "mediator interaction": the mediator acts differently in each group
      (em_interaction).
    """
    rs = np.random.RandomState(seed)
    labels, p = ["White", "Black", "Asian"], [0.55, 0.3, 0.15]
    z = rs.normal(0, 1, n)
    confounded = scenario in ("tied", "varies with Z")
    if confounded:
        logits = np.log(np.array(p))[None, :] + np.linspace(0, 1.2, 3)[None, :] * z[:, None]
        prob = np.exp(logits)
        prob /= prob.sum(1, keepdims=True)
        idx = (prob.cumsum(1) < rs.uniform(size=n)[:, None]).sum(1)
        race = np.array(labels, dtype=object)[idx]
    else:
        race = rs.choice(labels, size=n, p=p).astype(object)
    c = rs.normal(1.0, 1.0, n)
    a = np.array([REVIEW_ALPHA[g] for g in race])
    d = np.array([REVIEW_DIRECT[g] for g in race])
    e = 0.9 * z + rs.normal(0, 1, n)
    m = a + 0.7 * c + (0.5 * z if confounded else 0) + rs.normal(0, 1, n)
    y = d + 0.9 * m + 0.5 * c + (0.6 * z if confounded else 0)
    if scenario == "tied":
        y = y + 1.0 * e
    if scenario == "varies with Z":
        y = y + np.array([REVIEW_BY_Z[g] for g in race]) * z
    if scenario == "mediator interaction":
        y = y + np.array([REVIEW_BY_M[g] for g in race]) * m
    out = pd.DataFrame({"race": race, "C": c, "M": m, "Y": y + rs.normal(0, 1, n)})
    if confounded:
        out["Z"] = z
    if scenario == "tied":
        out["E"] = e
    return out


def review_graph(scenario: str) -> str:
    edges = REVIEW_CONFOUNDED if scenario in ("tied", "varies with Z") else REVIEW_EDGES
    if scenario == "tied":
        edges = edges + [("Z", "E"), ("E", "Y")]
    return gml(edges)


def review_truth(scenario: str, g: str) -> Tuple[float, float]:
    """The true total and direct effect of ``g`` against 'White'."""
    if scenario == "mediator interaction":
        # The mediator at its value in 'White': mean 0.7 (C has mean 1).
        nde = REVIEW_DIRECT[g] + REVIEW_BY_M[g] * 0.7
        return nde + (0.9 + REVIEW_BY_M[g]) * REVIEW_ALPHA[g], nde
    return REVIEW_DIRECT[g] + 0.9 * REVIEW_ALPHA[g], REVIEW_DIRECT[g]


def old_total(df: pd.DataFrame, g: str, backdoor: Sequence[str], modifiers: Sequence[str]) -> float:
    """The total effect as DoWhy's linear regression fitted it before this change: the
    group columns, the backdoor set, and each group column times each modifier with no
    term of its own; averaged over the modifiers' means."""
    groups = [x for x in ("Black", "Asian") if x in set(df["race"])]
    D = [(df["race"] == x).to_numpy(dtype=float) for x in groups]
    B = [df[c].to_numpy(dtype=float) for c in backdoor]
    E = [df[c].to_numpy(dtype=float) for c in modifiers]
    beta = _ols(D + B + [dj * ek for dj in D for ek in E], df["Y"].to_numpy(dtype=float))
    j = groups.index(g)
    start = 1 + len(D) + len(B) + j * len(E)
    return float(beta[1 + j] + sum(b * ek.mean() for b, ek in zip(beta[start:], E)))


@pytest.mark.parametrize("scenario", ["tied", "varies with Z"])
def test_the_total_effect_is_unbiased_where_a_covariate_or_the_effect_varies_with_the_groups(
    no_refuters, scenario
):
    """B1 and M3: on 30000 rows of a correct, linear graph DoWhy's fit was off by about
    0.16 to 0.20 (review, 200 seeds of 1500 rows: -0.2029 at two groups for "tied"),
    because it took E (and C) only as products with the group columns and held Z equal
    with one slope for every group. One fit per group, averaged over every row, is not."""
    df = review_data(scenario)
    p = payload(df, review_graph(scenario))
    decs = by_group(mediate(p))
    stress = by_group_stress(refute(p)["data"])
    modifiers = ["C", "E"] if scenario == "tied" else ["C"]
    for g in ("Black", "Asian"):
        te, nde = review_truth(scenario, g)
        assert decs[g]["total_effect"] == pytest.approx(te, abs=0.05), g
        assert decs[g]["natural_direct_effect"] == pytest.approx(nde, abs=0.05), g
        assert stress[g]["base_estimate"] == pytest.approx(decs[g]["total_effect"], abs=1e-12)
    worst = max(
        abs(old_total(df, g, ["Z"], modifiers) - review_truth(scenario, g)[0])
        for g in ("Black", "Asian")
    )
    assert worst > 0.1, worst


def test_a_mediator_that_acts_differently_in_each_group_leaves_the_direct_effect_unbiased():
    """M3: the mediator's effect differs by group. The direct effect with one mediator
    slope for every group was off by about 0.28 to 0.33 (review, 200 seeds); with the
    mediator fitted within each group and set to its value in the reference group it
    is not, and the total effect stays unbiased."""
    scenario = "mediator interaction"
    df = review_data(scenario)
    decs = by_group(mediate(payload(df, review_graph(scenario))))
    # The formula language reads C as its categorical function, so treatment_coded names
    # the covariate C "Z" (this scenario has no confounder Z of its own).
    common = treatment_coded(df, "Y ~ {race} + M + Z")
    for g in ("Black", "Asian"):
        te, nde = review_truth(scenario, g)
        assert decs[g]["total_effect"] == pytest.approx(te, abs=0.05), g
        assert decs[g]["natural_direct_effect"] == pytest.approx(nde, abs=0.05), g
    assert max(abs(common[g] - review_truth(scenario, g)[1]) for g in ("Black", "Asian")) > 0.2


def intermediate_confounder(n: int = 30000, seed: int = 0) -> pd.DataFrame:
    """race causes L, L causes W, W causes M, and L causes Y (the review's M2)."""
    rs = np.random.RandomState(seed)
    race = rs.choice(["White", "Black"], size=n, p=[0.6, 0.4]).astype(object)
    r = (race == "Black").astype(float)
    ell = r + rs.normal(0, 1, n)
    w = ell + rs.normal(0, 1, n)
    m = -r + 0.8 * w + rs.normal(0, 1, n)
    y = -0.4 * r + 0.9 * m + 0.7 * ell + rs.normal(0, 1, n)
    return pd.DataFrame({"race": race, "L": ell, "W": w, "M": m, "Y": y})


@pytest.mark.parametrize("numeric", [False, True])
def test_a_cause_of_both_the_attribute_causes_through_another_node_leaves_only_the_total(numeric):
    """M2: L, caused by race, confounds M and Y through W, without being a parent of M.
    Only parents were checked, and the direct effect was reported 0.043 too high (truth
    0.300, review: 50 seeds of 3000 rows) with a note about the share alone."""
    df = intermediate_confounder()
    if numeric:
        df["race"] = (df["race"] == "Black").astype(int)
    edges = [
        ("race", "L"),
        ("L", "W"),
        ("W", "M"),
        ("L", "Y"),
        ("race", "M"),
        ("race", "Y"),
        ("M", "Y"),
    ]
    (dec,) = mediate(payload(df, gml(edges)))["data"]["decompositions"]
    sentence = (
        "The direct and indirect split is not identified: 'L' causes both 'M' and 'Y' and is "
        "itself caused by 'race', so no adjustment separates the direct effect from the "
        "indirect one. Only the total effect is reported."
    )
    assert read_by("descendant", sentence) == ("L", "M", "Y", "race")
    assert dec["notes"][-1] == sentence
    assert dec["natural_direct_effect"] is None and dec["proportion_mediated"] is None
    # race -> L -> Y (0.7), race -> M (-1 x 0.9), race -> L -> W -> M (0.8 x 0.9), direct -0.4.
    assert dec["total_effect"] == pytest.approx(-0.4 + 0.7 - 0.9 + 0.72, abs=0.05)


def test_the_total_alone_unidentified_keeps_the_direct_effect(no_refuters):
    """Q causes E, E causes Y, and every 'Asian' row (and no other) holds Q = 1. The total
    effect holds Q equal (DoWhy's effect modifiers are all causes of the outcome the
    attribute does not cause) and cannot be told from it; the direct effect holds the
    parents of the mediator and the outcome equal, E among them but not Q, and is
    measured. The whole contrast was refused before, the direct effect with it."""
    rs = np.random.RandomState(6)
    race = np.array(["White"] * 500 + ["Black"] * 300 + ["Asian"] * 200, dtype=object)
    n = len(race)
    q = (race == "Asian").astype(float)
    e = 0.5 * q + rs.normal(0, 1, n)
    m = 0.6 * (race == "Black") + rs.normal(0, 1, n)
    y = 0.3 * (race == "Asian") + 0.8 * m + 0.7 * e + rs.normal(0, 1, n)
    df = pd.DataFrame({"race": race, "Q": q, "E": e, "M": m, "Y": y})
    graph = gml([("race", "M"), ("race", "Y"), ("M", "Y"), ("Q", "E"), ("E", "Y")])
    decs = by_group(mediate(payload(df, graph)))
    asian = decs["Asian"]
    sentence = (
        "The total effect is not identified for this contrast: every row where 'race' is "
        "'Asian' holds 1 for 'Q', and no row where 'race' is 'White' holds the same, so in "
        "these rows the total effect of 'race' cannot be told apart from the effect of 'Q'. "
        "Only the direct effect is reported."
    )
    assert sentence in asian["notes"]
    assert asian["total_effect"] is None and asian["natural_indirect_effect"] is None
    assert asian["natural_direct_effect"] == pytest.approx(
        per_group_direct(df, "White", ["E"])["Asian"], abs=1e-9
    )
    assert isinstance(decs["Black"]["total_effect"], float)
    stress = by_group_stress(refute(payload(df, graph))["data"])
    assert stress["Asian"]["warnings"][-1].startswith(
        "Not identified: every row where 'race' is 'Asian' holds 1 for 'Q'"
    )


def group_level_confounder(n: int = 1200, seed: int = 4) -> pd.DataFrame:
    """C is a function of the group: 'White' and 'Hispanic' hold 0, 'Black' 1, 'Asian' 2."""
    rs = np.random.RandomState(seed)
    race = rs.choice(["White", "Black", "Asian", "Hispanic"], size=n, p=[0.45, 0.25, 0.17, 0.13])
    c = np.array([{"White": 0, "Black": 1, "Asian": 2, "Hispanic": 0}[g] for g in race], float)
    m = np.array([{"White": 0, "Black": -1, "Asian": 0.6, "Hispanic": -0.5}[g] for g in race])
    m = m + 0.5 * c + rs.normal(0, 1, n)
    y = -0.15 * (race == "Hispanic") + 0.9 * m + 0.4 * c + rs.normal(0, 1, n)
    return pd.DataFrame({"race": race.astype(object), "C": c, "M": m, "Y": y})


def test_a_direct_effect_the_reference_rows_cannot_average_over_every_row_is_not_reported():
    """'Hispanic' and 'White' hold the same C, so their total effect is measured and no
    slope taken from every group moves it (no note). Their direct effect sets the mediator
    to its value in 'White' at every row's C, and no 'White' row shows it at C = 1 or 2
    (nor does any row show how C acts on the mediator apart from the groups), so it
    would rest on a number the data do not determine."""
    df = group_level_confounder()
    graph = gml([("race", "M"), ("race", "Y"), ("M", "Y"), ("C", "race"), ("C", "M"), ("C", "Y")])
    hispanic = by_group(mediate(payload(df, graph)))["Hispanic"]
    rows = df[df["race"].isin(["White", "Hispanic"])]
    assert hispanic["total_effect"] == pytest.approx(
        rows.loc[rows["race"] == "Hispanic", "Y"].mean()
        - rows.loc[rows["race"] == "White", "Y"].mean(),
        abs=1e-9,
    )
    assert not any(n.startswith("Assumed") for n in hispanic["notes"])
    assert hispanic["natural_direct_effect"] is None
    assert hispanic["notes"][-1] == (
        "The direct and indirect split is not identified for this contrast: the rows where "
        "'race' is 'White' do not show what 'M' would be in that group at the values of 'C' "
        "that other rows hold, so the direct effect cannot be averaged over every row. Only "
        "the total effect is reported."
    )


def test_a_text_column_is_taken_whole_so_its_coding_moves_no_contrast():
    """A group that lacks a value of a text column takes all of that column's effect
    from every group together. Taking only the 0/1 column of the value it lacks would
    put that value where the coding's left-out value sits: the contrast then moves with
    which value the coding leaves out."""
    from vfairness.operations.causal._contrasts import _Coded, _GroupFit

    rs = np.random.RandomState(3)
    n = 900
    race = rs.choice(["W", "B", "A"], size=n, p=[0.5, 0.3, 0.2])
    c = rs.choice(["north", "south", "east"], size=n)
    c[(race == "A") & (c == "east")] = "north"
    z = rs.normal(size=n)
    y = (
        0.4 * (race == "B")
        + 0.6 * (c == "north")
        + (c == "east") * (1.0 + 0.5 * (race == "W"))
        + 0.3 * z
        + rs.normal(size=n)
    )
    seen = []
    for left_out in ("north", "south", "east"):
        levels = [v for v in ("north", "south", "east") if v != left_out]
        X = np.column_stack([(c == v).astype(float) for v in levels] + [z])
        fit = _GroupFit(race, _Coded(X=X, source=["C", "C", "Z"]), y)
        at = X.mean(axis=0)
        seen.append([fit.mean(g, at) - fit.mean("W", at) for g in ("A", "B")])
        assert fit.shared("A", "W", at) == {"A": ["C"]}
    assert seen[1] == pytest.approx(seen[0], abs=1e-12)
    assert seen[2] == pytest.approx(seen[0], abs=1e-12)


def test_the_stress_tests_rest_on_the_decompositions_rows(no_refuters, k4):
    """m1: with the mediator empty on every 'Hispanic' row the decomposition leaves the
    group out, and the stress tests (given the request's mediators) do too; before, they
    measured it and gave the other groups numbers from other rows. With 25% of the rows
    holding no group the decomposition's ceiling refused, and the stress tests, which
    counted only the rows that hold a group, published numbers."""
    df = k4.copy()
    hispanic = (df["race"] == "Hispanic").to_numpy()
    df.loc[hispanic, "M"] = np.nan
    p = payload(df, gml(route_edges()))
    decs = by_group(mediate(p))
    stress = by_group_stress(refute(p)["data"])
    assert decs["Hispanic"]["n_treatment"] == stress["Hispanic"]["n_treatment"] == 0
    assert stress["Hispanic"]["base_estimate"] is None
    for g in ("Black", "Asian"):
        assert stress[g]["base_estimate"] == pytest.approx(decs[g]["total_effect"], abs=1e-12)
    n_h = int(hispanic.sum())
    assert refute(p)["data"]["warnings"][-1] == stress_unreadable(f"M ({n_h} of 1000)", n_h, 1000)
    refused = refute(payload(_missing_race(k4, 250), gml(route_edges())))["data"]
    assert refused["warnings"][-1].startswith(
        "Refused: 250 of 1000 row(s) (25.0%) have a value that cannot be read in race, above the "
        "20% ceiling. The stress tests are NOT run"
    )
    assert refused["base_estimate"] is None and "contrasts" not in refused


def test_an_attribute_that_holds_numbers_with_empty_cells_is_stress_tested_on_the_same_rows(
    no_refuters,
):
    """m5: 90 of 900 cells of a 0/1 attribute empty. The stress tests failed with "exog
    contains inf or nans" while the decomposition measured -1.2079."""
    df = zero_one(simulate(2, 900, seed=3))
    df = df.astype({"race": float})
    df.loc[np.random.RandomState(3).choice(900, 90, replace=False), "race"] = np.nan
    p = payload(df, gml(route_edges()))
    (dec,) = mediate(p)["data"]["decompositions"]
    stress = refute(p)["data"]
    assert stress["warnings"][0] == stress_unreadable("race (90 of 900)", 90, 900)
    assert stress["base_estimate"] == pytest.approx(dec["total_effect"], abs=1e-12)


def test_a_hidden_common_cause_of_the_attribute_and_the_outcome_is_a_plain_refusal(no_refuters):
    """m7: DoWhy has no adjustment for it and returned no estimate, which both handlers
    reported as "float() argument must be a string or a real number, not 'NoneType'"."""
    df = simulate(3, 600, seed=4, confounder=False)
    sentence = (
        "A directed path from 'race' to 'Y' exists, and DoWhy found no identification "
        "strategy for it with the variables available."
    )
    read_by("graph_not_identified", sentence)
    for hidden in (("U", "Y"), ("U", "M")):
        graph = gml(route_edges(confounder=False) + [("U", "race"), hidden])
        p = payload(df, graph)
        p["serialized"]["latent"] = ["U"]
        (dec,) = mediate(p)["data"]["decompositions"]
        assert dec["notes"] == [sentence] and all(dec[key] is None for key in EFFECTS)
        stress = refute(p)["data"]
        assert stress["warnings"][-1] == sentence and stress["base_estimate"] is None
        assert "contrasts" not in stress
    zero = zero_one(simulate(2, 600, seed=4, confounder=False))
    stress = refute(payload(zero, gml(route_edges(confounder=False) + [("U", "race"), ("U", "Y")])))
    assert stress["data"]["warnings"][-1] == sentence and stress["data"]["base_estimate"] is None


@pytest.mark.parametrize("as_text", [False, True])
def test_whole_numbers_read_as_a_quantity_say_they_may_be_codes_for_groups(no_refuters, as_text):
    """m8: groups coded 1 to 4 are a dose by the documented rule; the slope (0.0222 in the
    review, where the group contrasts are -1.30, 0.79, -0.60) now carries a note."""
    df = simulate(4, 600, seed=3)
    codes = {"White": 1, "Black": 2, "Asian": 3, "Hispanic": 4}
    df["race"] = df["race"].map(codes)
    if as_text:
        df["race"] = df["race"].astype(str)
    p = payload(df, gml(route_edges()))
    sentence = (
        "'race' holds only the 4 whole numbers 1, 2, 3 and 4, so it is read as a quantity and "
        "each effect is the change in the outcome for one step up in 'race'. If these numbers "
        "are codes for groups, store 'race' as text: each group is then compared with a "
        "reference group."
    )
    assert read_by("whole_numbers", sentence)[:2] == ("race", "4")
    (dec,) = mediate(p)["data"]["decompositions"]
    assert sentence in dec["notes"]
    assert sentence in refute(p)["data"]["warnings"]
    (plain,) = mediate(payload(zero_one(simulate(2, 300, seed=21)), gml(route_edges())))["data"][
        "decompositions"
    ]
    assert not any(n.startswith("'race' holds only") for n in plain["notes"])


def test_the_what_if_refuses_training_data_with_empty_cells(whatif_data, nothing_is_fitted):
    """m6: an empty 'race' cell in the training data raised "Data contains NaN!" from the fit."""
    df = whatif_data.copy().astype({"race": object})
    df.loc[df.index[:7], "race"] = np.nan
    got = whatif(df, _person(whatif_data), "Black")
    sentence = (
        "The training data holds empty cells in race (7 of 300 rows), and no mechanism can be "
        "fitted on an empty cell, so no counterfactual was computed."
    )
    read_by("empty_training_cells", sentence)
    assert got.notes == [sentence]
    assert got.effect is None and got.counterfactual_value is None


# ---------------------------------------------------------------- 14. the second review, 26 Nov 2026

HIDDEN_SENTENCE = (
    "The direct and indirect split is not identified: a hidden common cause of 'M' and 'Y' is "
    "drawn in the graph, so no adjustment separates the direct effect from the indirect one. "
    "Only the total effect is reported."
)


def hidden_paths(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """A hidden U causes M and K; race causes K; K causes Y (the review's graph A)."""
    rs = np.random.RandomState(seed)
    race = rs.choice(["White", "Black"], size=n, p=[0.6, 0.4]).astype(object)
    r = (race == "Black").astype(float)
    u = rs.normal(0, 1, n)
    k = 0.8 * r + u + rs.normal(0, 1, n)
    m = -r + u + rs.normal(0, 1, n)
    y = -0.4 * r + 0.9 * m + 0.7 * k + rs.normal(0, 1, n)
    return pd.DataFrame({"race": race, "K": k, "M": m, "Y": y})


@pytest.mark.parametrize("graph", ["through K", "through a hidden U2"])
def test_a_hidden_cause_of_the_mediator_and_the_outcome_through_another_node_is_refused(graph):
    """M1 (second review): a hidden U causing M and, through K (which race causes) or a
    hidden U2, Y. Only hidden parents of both were refused: the direct effect came out
    0.347 and 0.390 too high (50 seeds of 3000 rows), with no note. The mediator and the
    outcome are now tested for d-separation by what the split holds equal."""
    df = hidden_paths()
    edges = [("race", "M"), ("race", "Y"), ("M", "Y"), ("U", "M")]
    if graph == "through K":
        edges += [("race", "K"), ("K", "Y"), ("U", "K")]
    else:
        df = df.drop(columns=["K"])
        edges += [("U", "U2"), ("U2", "Y")]
    p = payload(df, gml(edges))
    p["serialized"]["latent"] = ["U", "U2"] if graph != "through K" else ["U"]
    (dec,) = mediate(p)["data"]["decompositions"]
    assert dec["notes"][-1] == HIDDEN_SENTENCE
    assert dec["natural_direct_effect"] is None and isinstance(dec["total_effect"], float)


def linear_graph(
    edges: Dict[Tuple[str, str], float], latent: Sequence[str], seed: int, n: int = 3000
):
    """The third review's linear graphs: race 0/1 from a logistic model of its parents,
    every other node the weighted sum of its parents plus noise; the nodes in ``latent``
    have no column. Returns the data (race as 'White' and 'Black') and the true direct
    effect (the paths from race to Y that avoid M)."""
    import networkx as nx

    rs = np.random.RandomState(seed)
    g = nx.DiGraph(list(edges))
    vals: Dict[str, np.ndarray] = {}
    for node in nx.topological_sort(g):
        lin = sum(c * vals[a] for (a, b), c in edges.items() if b == node)
        if node == "race":
            vals[node] = (rs.uniform(size=n) < 1 / (1 + np.exp(0.4 - lin))).astype(float)
        else:
            vals[node] = lin + rs.normal(0, 1, n)
    df = pd.DataFrame({k: v for k, v in vals.items() if k not in latent})
    df["race"] = np.where(df["race"] == 1, "Black", "White").astype(object)
    nde = sum(
        float(np.prod([edges[(a, b)] for a, b in zip(path, path[1:])]))
        for path in nx.all_simple_paths(g, "race", "Y")
        if "M" not in path
    )
    return df, nde


WEIGHTED_ROUTE = {("race", "M"): -1.0, ("race", "Y"): -0.4, ("M", "Y"): 0.9}
#: N causes a hidden A that causes M and a hidden B that causes Y (G2); race causes P and
#: K, with a measured R causing both (G12).
HELD_ABOVE = {
    "G2": (
        {**WEIGHTED_ROUTE, ("N", "A"): 1.0, ("A", "M"): 0.8, ("N", "B"): 1.0, ("B", "Y"): 0.8},
        ["A", "B"],
        "N",
    ),
    "G12": (
        {**WEIGHTED_ROUTE, ("race", "P"): 0.7, ("P", "M"): 0.8, ("race", "K"): 0.6, ("K", "Y"): 0.5}
        | {("R", "P"): 1.0, ("R", "K"): 1.0},
        [],
        "R",
    ),
}


@pytest.mark.parametrize("name", sorted(HELD_ABOVE))
def test_a_measured_cause_that_holds_the_mediator_and_the_outcome_apart_is_held(name):
    """m1 (third review): the split held only the parents of M and Y and the backdoor
    set, so G2 and G12 were refused in 100 of 100 seeds (G2 with "a hidden common cause",
    false there), where holding N (or R) gives a direct effect off by +0.0010. A measured
    cause of M or Y that race does not cause is now held when it separates them."""
    edges, latent, extra = HELD_ABOVE[name]
    df, truth = linear_graph(edges, latent, seed=1)
    p = payload(df, gml(list(edges)))
    p["serialized"]["latent"] = latent
    (dec,) = mediate(p)["data"]["decompositions"]
    assert dec["natural_direct_effect"] == pytest.approx(truth, abs=0.15)
    note = (
        f"NDE also adjusted for causes of the mediator or the outcome that 'race' does not "
        f"cause: {extra}"
    )
    assert note in dec["notes"]


def test_a_held_collider_between_hidden_causes_is_an_open_path_not_a_common_cause():
    """m5 (third review), the review's G8: S, held for the attribute's backdoor, is caused
    by a hidden A that causes M and a hidden B that causes Y. Holding S opens M - A - S - B
    - Y, so the split is refused, but no node causes both M and Y: the note said "a hidden
    common cause"."""
    edges = {**WEIGHTED_ROUTE, ("S", "race"): 0.8, ("A", "M"): 1.0, ("A", "S"): 1.0}
    edges |= {("B", "S"): 1.0, ("B", "Y"): 1.0}
    df, _ = linear_graph(edges, ["A", "B"], seed=1)
    p = payload(df, gml(list(edges)))
    p["serialized"]["latent"] = ["A", "B"]
    (dec,) = mediate(p)["data"]["decompositions"]
    sentence = (
        "The direct and indirect split is not identified: a path between 'M' and 'Y' through "
        "their causes stays open with the variables held equal, so no adjustment separates the "
        "direct effect from the indirect one. Only the total effect is reported."
    )
    assert read_by("open_path", sentence) == ("M", "Y")
    assert dec["notes"][-1] == sentence and dec["natural_direct_effect"] is None


def age_attribute(n: int = 20000, seed: int = 0) -> pd.DataFrame:
    """age uniform on 20 to 70; M = 0.03 age + 0.5 C + e; Y = 0.02 age + 0.8 M + 0.01 age M
    + 0.4 C + e (the review's age_tm)."""
    rs = np.random.RandomState(seed)
    t = rs.uniform(20, 70, n)
    c = rs.normal(1, 1, n)
    m = 0.03 * t + 0.5 * c + rs.normal(0, 1, n)
    y = 0.02 * t + 0.8 * m + 0.01 * t * m + 0.4 * c + rs.normal(0, 1, n)
    return pd.DataFrame({"race": t, "C": c, "M": m, "Y": y})


def test_an_attribute_of_many_numbers_splits_the_same_step_as_its_total_effect():
    """M2 (second review): the total effect is the average step of one, inside the data;
    the direct effect was the step from 0 to 1 with the mediator at its value at 0, so
    the indirect effect mixed the two (share mediated 0.665 where the truth is 0.495).
    The truth for the average step (the derivative averaged over the rows, the mediator at
    the value each row holds): total 0.02 + 0.8 x 0.03 + 0.01 x (2 x 0.03 x 45 + 0.5) =
    0.076, direct 0.02 + 0.01 x (0.03 x 45 + 0.5) = 0.0385."""
    df = age_attribute()
    edges = [("race", "M"), ("race", "Y"), ("M", "Y"), ("C", "M"), ("C", "Y")]
    (dec,) = mediate(payload(df, gml(edges)))["data"]["decompositions"]
    mean_age = float(df["race"].mean())
    te = 0.02 + 0.8 * 0.03 + 0.01 * (2 * 0.03 * mean_age + 0.5)
    nde = 0.02 + 0.01 * (0.03 * mean_age + 0.5)
    assert dec["total_effect"] == pytest.approx(te, abs=0.004)
    assert dec["natural_direct_effect"] == pytest.approx(nde, abs=0.004)
    assert dec["proportion_mediated"] == pytest.approx((te - nde) / te, abs=0.05)
    total, direct = per_step(df, ["C"])
    assert dec["natural_direct_effect"] == pytest.approx(direct, abs=1e-9)
    step = (
        "Each effect of 'race' is the change in the outcome for one step up in 'race', averaged "
        "over the rows; the fits take it to change along a straight line in 'race'."
    )
    assert read_by("step", step) == ("race",)
    assert step in dec["notes"]
    assert "The direct effect holds 'M' at the value each row holds." in dec["notes"]
    read_by("each_row_direct", "The direct effect holds 'M' at the value each row holds.")


def near_island(seed: int = 0) -> pd.DataFrame:
    """The island data with two cells changed: 'island' on 59 of the 60 'Asian' rows and on
    one 'White' row."""
    df = island(60, seed)
    c = df["C"].to_numpy().copy()
    c[np.flatnonzero(df["race"].to_numpy() == "White")[0]] = "island"
    c[np.flatnonzero(df["race"].to_numpy() == "Asian")[0]] = "north"
    return df.assign(C=c)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_contrast_that_rests_on_one_row_of_the_other_groups_is_not_measured(no_refuters, seed):
    """M3 (second review): two cells changed made the exact island's refusal a number
    resting on 2 rows: an 'Asian' total effect with an sd of 0.847 over 30 seeds (truth
    1.0), off by more than 0.5 in 22 of them, with a note alone. The 'island' slope rests
    on one 'White' and one 'Asian' row, and moves the 'Asian' contrast about one to one:
    the information of about 2 rows. 'Black' and 'Hispanic' hold no 'island' row, and
    their contrasts move by 1/300 of it, so they are measured (the total effect of
    'Black' is 0.05: -0.4 directly and 0.5 x 0.9 through M)."""
    df = as_read(near_island(seed))
    p = payload(df, ISLAND_GRAPH)
    decs = by_group(mediate(p))
    asian = decs["Asian"]
    (sentence,) = asian["notes"]
    t, g, names, v, k, minimum, keeps = read_by("thin_support", sentence)
    assert (t, g, names, v, minimum) == ("race", "'Asian'", "'C'", "Y", "5")
    assert 1.0 < float(k) < 5.0 and keeps == "nothing was measured for this contrast"
    assert all(asian[key] is None for key in EFFECTS)
    assert decs["Black"]["total_effect"] == pytest.approx(0.05, abs=0.5)
    assert isinstance(decs["Hispanic"]["total_effect"], float)
    stress = by_group_stress(refute(p)["data"])
    assert stress["Asian"]["warnings"] == [sentence] and stress["Asian"]["base_estimate"] is None
    assert stress["Black"]["base_estimate"] == pytest.approx(decs["Black"]["total_effect"])


def test_a_rare_value_a_few_rows_hold_refuses_no_contrast_it_barely_moves(no_refuters):
    """'phd' on 3 'White' rows and 1 'Asian' row only: 4 rows show its effect, fewer than
    5, but the 'Black' contrast moves by 3/300 of it and gets the information of about
    20000 rows from it. Counted by the rows that show it, every contrast against 'White'
    was refused."""
    rs = np.random.RandomState(2)
    race = np.array(["White"] * 300 + ["Black"] * 150 + ["Asian"] * 100, dtype=object)
    n = len(race)
    edu = rs.choice(["school", "degree"], size=n).astype(object)
    edu[np.flatnonzero(race == "White")[:3]] = "phd"
    edu[np.flatnonzero(race == "Asian")[:1]] = "phd"
    m = 0.5 * (race == "Black") + 0.4 * (edu == "degree") + rs.normal(0, 1, n)
    y = -0.4 * (race == "Black") + 0.3 * (edu == "degree") + 0.9 * m + rs.normal(0, 1, n)
    df = pd.DataFrame({"race": race, "edu": edu, "M": m, "Y": y})
    edges = [("race", "M"), ("race", "Y"), ("M", "Y"), ("edu", "M"), ("edu", "Y")]
    decs = by_group(mediate(payload(df, gml(edges))))
    for g in ("Black", "Asian"):
        refused = ("Not identified", "Too little information")
        assert not any(note.startswith(refused) for note in decs[g]["notes"]), g
        assert all(isinstance(decs[g][key], float) for key in EFFECTS), g
    assert decs["Black"]["total_effect"] == pytest.approx(-0.4 + 0.9 * 0.5, abs=0.3)


def test_which_slopes_a_group_estimates_does_not_depend_on_the_columns_names(no_refuters):
    """m3 (second review): a group chose its own slopes in name order, so renaming a column
    moved its direct effect (by up to 1.954 for a group of 8 rows). Two columns tied within
    'Asian' (A2 = 2 A1 there, not elsewhere), renamed so they sort the other way round."""
    rs = np.random.RandomState(5)
    race = np.array(["White"] * 400 + ["Black"] * 200 + ["Asian"] * 60, dtype=object)
    n = len(race)
    a1 = rs.normal(0, 1, n)
    a2 = np.where(race == "Asian", 2 * a1, rs.normal(0, 1, n))
    m = 0.5 * (race == "Black") + 0.3 * a1 + rs.normal(0, 1, n)
    y = 0.4 * (race == "Asian") + 0.8 * m + 0.5 * a1 - 0.3 * a2 + rs.normal(0, 1, n)
    df = pd.DataFrame({"race": race, "A1": a1, "A2": a2, "M": m, "Y": y})
    edges = [("race", "M"), ("race", "Y"), ("M", "Y"), ("A1", "M"), ("A1", "Y"), ("A2", "Y")]
    runs = []
    for first, second in (("A1", "A2"), ("Z1", "B2")):
        frame = df.rename(columns={"A1": first, "A2": second})
        graph = gml([(first if a == "A1" else second if a == "A2" else a, b) for a, b in edges])
        runs.append(by_group(mediate(payload(frame, graph))))
    for g in ("Black", "Asian"):
        for key in EFFECTS:
            a, b = runs[0][g][key], runs[1][g][key]
            assert (a is None and b is None) or a == pytest.approx(b, abs=1e-9), (g, key)


def test_a_small_group_keeps_every_slope_or_none_whatever_the_columns_names(no_refuters):
    """m3 (second review): 'Other' of 8 rows, A a parent of Y with no effect. Its rows
    allowed two of the direct-effect fit's three slopes, kept in name order, so renaming A
    to ZA moved its direct effect by up to 1.954 over 20 seeds. A group now keeps every
    slope its rows show or none: 8 rows keep both of the total-effect fit's slopes (1 + 2
    coefficients and 5 rows beyond them) and none of the direct-effect fit's three."""
    edges = [("race", "M"), ("race", "Y"), ("M", "Y"), ("C", "M"), ("C", "Y"), ("A", "Y")]
    for seed in range(3):
        rs = np.random.RandomState(seed)
        race = np.array(["White"] * 400 + ["Black"] * 200 + ["Other"] * 8, dtype=object)
        rs.shuffle(race)
        n = len(race)
        shift = {"White": 0.0, "Black": -0.5, "Other": 1.0}
        c = rs.normal(1, 1, n) + np.array([shift[g] for g in race])
        slope = np.where(race == "Other", 1.0, 0.0)
        alpha = {"White": 0.0, "Black": -1.0, "Other": 0.8}
        direct = {"White": 0.0, "Black": -0.4, "Other": 0.5}
        m = np.array([alpha[g] for g in race]) + 0.7 * c + rs.normal(0, 1, n)
        y = np.array([direct[g] for g in race]) + 0.9 * m + (0.5 + slope) * c + rs.normal(0, 1, n)
        df = pd.DataFrame({"race": race, "C": c, "M": m, "Y": y, "A": rs.normal(0, 1, n)})
        runs = []
        for name in ("A", "ZA"):
            graph = gml([(name if a == "A" else a, b) for a, b in edges])
            runs.append(by_group(mediate(payload(df.rename(columns={"A": name}), graph))))
        for key in EFFECTS:
            a, b = runs[0]["Other"][key], runs[1]["Other"][key]
            assert (a is None and b is None) or a == pytest.approx(b, abs=1e-9), (seed, key)


def test_the_e_value_reads_the_rows_the_estimate_rests_on():
    """m7 (second review): 30% of 'White' rows have no C and an outcome of 1, so the
    baseline risk over every 'White' row (0.528 in the review) is not the analysed rows'
    (0.364); the E-value read the first."""
    rs = np.random.RandomState(5)
    n = 1000
    race = rs.choice(["White", "Black"], size=n, p=[0.6, 0.4]).astype(object)
    c = rs.normal(1, 1, n)
    m = np.where(race == "Black", -1.0, 0.0) + 0.7 * c + rs.normal(0, 1, n)
    prob = np.clip(0.3 + 0.05 * m + 0.03 * c - 0.032 * (race == "Black"), 0.01, 0.99)
    y = (rs.uniform(size=n) < prob).astype(float)
    df = pd.DataFrame({"race": race, "C": c, "M": m, "Y": y})
    gap = (race == "White") & (rs.uniform(size=n) < 0.3)
    df.loc[gap, "C"] = np.nan
    df.loc[gap, "Y"] = 1.0
    graph = gml([("race", "M"), ("race", "Y"), ("M", "Y"), ("C", "M"), ("C", "Y")])
    from vfairness.operations.causal import refute as rf

    before = rf._REFUTERS
    rf._REFUTERS = []
    try:
        data = refute(payload(df, graph))["data"]
    finally:
        rf._REFUTERS = before
    kept = df[df["C"].notna()]
    p0 = float(kept.loc[kept["race"] == "White", "Y"].mean())
    rr = (p0 + data["base_estimate"]) / p0
    rr = rr if rr >= 1 else 1 / rr
    assert data["e_value"]["e_value"] == pytest.approx(rr + math.sqrt(rr * (rr - 1)), abs=1e-9)
    assert p0 < float(df.loc[df["race"] == "White", "Y"].mean()) - 0.1


def test_a_reference_group_its_own_island_says_another_reference_may_measure_the_others(
    no_refuters,
):
    """m8 (second review): with 'island' on every 'White' row (the reference) and no other,
    every contrast is refused, though 'Black' against 'Hispanic' could be measured."""
    rs = np.random.RandomState(0)
    race = np.array(["White"] * 300 + ["Black"] * 150 + ["Hispanic"] * 90, dtype=object)
    n = len(race)
    c = np.where(race == "White", "island", rs.choice(["north", "south"], size=n))
    m = 1.0 + 0.5 * (race == "Black") + 0.8 * (c == "north") + rs.normal(0, 1, n)
    y = -0.4 * (race == "Black") + 0.6 * (c == "north") + 0.9 * m + rs.normal(0, 1, n)
    df = pd.DataFrame({"race": race, "C": c, "M": m, "Y": y})
    p = payload(df, ISLAND_GRAPH)
    note = (
        "The rows where 'race' is 'White' are the only rows that hold 'island' for 'C', so no "
        "group can be told apart from the reference group 'White' there; another reference "
        "group may measure the contrasts between the other groups."
    )
    assert read_by("reference_island", note)[:4] == ("race", "'White'", "'island'", "C")
    for d in mediate(p)["data"]["decompositions"]:
        assert d["notes"][0].startswith("Not identified: every row where 'race' is")
        assert d["notes"][-1] == note
    for c_ in refute(p)["data"]["contrasts"]:
        assert c_["warnings"][-1] == note
    named = by_group(mediate(payload(df, ISLAND_GRAPH, refs={"race": "Hispanic"})))
    assert isinstance(named["Black"]["total_effect"], float)


def test_the_notes_say_what_a_number_rests_on(no_refuters, k4):
    """m1, m4 and m5 (second review): a group of fewer than 30 rows says no interval is
    given; a reported direct effect says it holds the mediator at the reference group's
    value; every measured contrast says the fits are straight lines."""
    keep = k4["race"].ne("Hispanic") | k4.index.isin(k4.index[k4["race"] == "Hispanic"][:20])
    p = payload(k4[keep], gml(route_edges()))
    decs = by_group(mediate(p))
    n_white = int((k4[keep]["race"] == "White").sum())
    small = (
        f"Small group: 'Hispanic' of 'race' has 20 row(s) and the reference group 'White' has "
        f"{n_white}; no interval is given, and an effect measured on so few rows can be far "
        f"from the true one."
    )
    assert read_by("small_group", small)[2] == "20"
    assert small in decs["Hispanic"]["notes"]
    assert not any(n.startswith("Small group") for n in decs["Black"]["notes"])
    assert small in by_group_stress(refute(p)["data"])["Hispanic"]["warnings"]
    held = (
        "The direct effect holds 'M' at its value where 'race' is 'White'; held at its value "
        "in another group, it can differ."
    )
    line = "The fits take 'Y' and 'M' to change along a straight line in each variable held equal."
    assert read_by("straight_line", line) == ("'Y' and 'M'",)
    for d in decs.values():
        assert held in d["notes"] and line in d["notes"]


# ---------------------------------------------------------------- 15. the third review, 26 Nov 2026


def near_island_by(a: int, b: int, seed: int = 0) -> pd.DataFrame:
    """The island data with 'island' on 60 - a 'Asian' rows and on b 'White' rows."""
    df = island(60, seed)
    c = df["C"].to_numpy().copy()
    c[np.flatnonzero(df["race"].to_numpy() == "White")[:b]] = "island"
    c[np.flatnonzero(df["race"].to_numpy() == "Asian")[:a]] = "north"
    return df.assign(C=c)


def test_a_contrast_just_above_the_information_line_says_how_little_it_rests_on(no_refuters):
    """m2 (third review): 'island' on 57 of 60 'Asian' rows and on 2 'White' rows gives the
    'Asian' contrast the information of 5.4 rows, just above the 5 that refuse it; its total
    effect had an sd of 0.594 over 100 seeds (truth 1.0), off by more than 0.5 in 37, with
    no word on its precision. Below 30 rows of information it now says so, the line of
    the small-group note, which a group of 60 rows does not get."""
    p = payload(as_read(near_island_by(3, 2)), ISLAND_GRAPH)
    asian = by_group(mediate(p))["Asian"]
    assert isinstance(asian["total_effect"], float)
    (note,) = [n for n in asian["notes"] if n.startswith("Little information")]
    t, g, names, v, k = read_by("little_information", note)
    assert (t, g, names) == ("race", "'Asian'", "'C'") and 5.0 <= float(k) < 30.0
    stress = by_group_stress(refute(p)["data"])["Asian"]
    assert any(n.startswith("Little information") for n in stress["warnings"])
    assert not any(
        n.startswith("Little information") for n in by_group(mediate(p))["Black"]["notes"]
    )
    assert not any(n.startswith("Small group") for n in asian["notes"])


def confounded_by_z(kind: str, n: int = 1500, seed: int = 4) -> pd.DataFrame:
    """Z causes the attribute, M and Y. ``kind``: "text" ('White' and 'Black'), "0/1", or
    "age" (uniform 20 to 70, shifted by Z)."""
    rs = np.random.RandomState(seed)
    z = rs.normal(0, 1, n)
    if kind == "age":
        t = rs.uniform(20, 70, n) + 5 * z
        m = 0.03 * t + 0.5 * z + rs.normal(0, 1, n)
        y = 0.02 * t + 0.9 * m + 0.6 * z + rs.normal(0, 1, n)
        return pd.DataFrame({"race": t, "Z": z, "M": m, "Y": y})
    r = (rs.uniform(size=n) < 1 / (1 + np.exp(-0.8 * z))).astype(float)
    m = -1.0 * r + 0.5 * z + rs.normal(0, 1, n)
    y = -0.4 * r + 0.9 * m + 0.6 * z + rs.normal(0, 1, n)
    race = np.where(r == 1, "Black", "White").astype(object) if kind == "text" else r
    return pd.DataFrame({"race": race, "Z": z, "M": m, "Y": y})


Z_GRAPH = gml([("race", "M"), ("race", "Y"), ("M", "Y"), ("Z", "race"), ("Z", "M"), ("Z", "Y")])
LEFT_OUT_Z = "The column(s) 'Z' named hidden (latent) were left out of every fit."
NO_STRATEGY = (
    "A directed path from 'race' to 'Y' exists, and DoWhy found no identification strategy "
    "for it with the variables available."
)


@pytest.mark.parametrize("kind", ["text", "0/1", "age"])
def test_a_node_named_hidden_is_hidden_in_every_fit_even_with_a_column(no_refuters, kind):
    """m4 (third review): Z causes race, M and Y; named in latent with a column in the data,
    it was held equal in the total effect (-1.2869, as if measured) and hidden for the split
    (refused as a hidden common cause). Now hidden in both: the total is not identified
    either, and the stress tests say the same. m2 (fourth review): the refusal said only
    that no strategy was found; a note now names the column left out."""
    df = confounded_by_z(kind)
    (measured,) = mediate(payload(df, Z_GRAPH))["data"]["decompositions"]
    assert isinstance(measured["total_effect"], float)
    assert isinstance(measured["natural_direct_effect"], float)
    p = payload(df, Z_GRAPH)
    p["serialized"]["latent"] = ["Z"]
    env = mediate(p)["data"]
    (hidden,) = env["decompositions"]
    assert read_by("hidden_columns", LEFT_OUT_Z) == ("'Z'",)
    assert hidden["total_effect"] is None and hidden["natural_direct_effect"] is None
    assert hidden["notes"] == [LEFT_OUT_Z, NO_STRATEGY]
    assert env["warnings"][0] == LEFT_OUT_Z
    stress = refute(p)["data"]
    assert stress["base_estimate"] is None
    assert stress["warnings"][0] == LEFT_OUT_Z and NO_STRATEGY in stress["warnings"]


@pytest.mark.parametrize("kind", ["text", "0/1", "age"])
@pytest.mark.parametrize("role", ["attribute", "mediator", "outcome"])
def test_a_route_whose_own_variable_is_named_hidden_is_refused(no_refuters, kind, role):
    """m2 (fourth review): latent=["M"] with M in the data decomposed the route from M's
    column (a total effect of -1.3611 and a direct effect of -0.3569), though the docstring
    said a node named latent is hidden in every fit. Such a route is now refused, in both
    ops, and the column is left out."""
    df = confounded_by_z(kind)
    name = {"attribute": "race", "mediator": "M", "outcome": "Y"}[role]
    p = payload(df, Z_GRAPH)
    p["serialized"]["latent"] = [name]
    sentence = (
        f"Refused: '{name}' is named hidden (latent) and is also the {role} here, so nothing "
        f"was measured."
    )
    assert read_by("hidden_route", sentence) == (name, role)
    left = f"The column(s) '{name}' named hidden (latent) were left out of every fit."
    (dec,) = mediate(p)["data"]["decompositions"]
    assert dec["notes"] == [left, sentence]
    assert all(dec[key] is None for key in EFFECTS)
    stress = refute(p)["data"]
    if role == "mediator":
        # The stress tests test the attribute on the outcome, without the mediator's column.
        assert stress["warnings"][0] == left
        assert sentence not in stress["warnings"]
    else:
        assert stress["warnings"] == [left, sentence] and stress["base_estimate"] is None


def test_a_mediator_named_hidden_leaves_the_other_routes_measured(no_refuters):
    """The review's probe: mediators M and M2 with latent=["M2"] decomposed the M2 route from
    its column (a direct effect of -1.3965). Now only that route is refused."""
    rs = np.random.RandomState(6)
    df = confounded_by_z("text")
    df["M2"] = 0.5 * (df["race"] == "Black") + rs.normal(0, 1, len(df))
    graph = gml(
        [("race", "M"), ("race", "Y"), ("M", "Y"), ("Z", "race"), ("Z", "M"), ("Z", "Y")]
        + [("race", "M2"), ("M2", "Y")]
    )
    p = payload(df, graph)
    p["serialized"]["mediators"] = ["M", "M2"]
    p["serialized"]["latent"] = ["M2"]
    decs = {d["mediator"]: d for d in mediate(p)["data"]["decompositions"]}
    assert isinstance(decs["M"]["natural_direct_effect"], float)
    assert decs["M2"]["notes"][-1] == (
        "Refused: 'M2' is named hidden (latent) and is also the mediator here, so nothing was "
        "measured."
    )
    assert decs["M2"]["natural_direct_effect"] is None


#: G2 with an instrument Q of race (E1), and Q -> W -> race as well (E1b): the search held
#: Q (and W) beside N.
INSTRUMENTED = {
    "E1": {**WEIGHTED_ROUTE, ("N", "A"): 1.0, ("A", "M"): 0.8, ("N", "B"): 1.0}
    | {("B", "Y"): 0.8, ("Q", "race"): 2.5},
    "E1b": {**WEIGHTED_ROUTE, ("N", "A"): 1.0, ("A", "M"): 0.8, ("N", "B"): 1.0}
    | {("B", "Y"): 0.8, ("Q", "race"): 2.5, ("Q", "W"): 1.0, ("W", "race"): 1.0},
}


@pytest.mark.parametrize("name", sorted(INSTRUMENTED))
def test_the_split_holds_a_minimal_set_not_every_ancestor(name):
    """m1 (fourth review): once the measured ancestors separated M and Y, all of them were
    held, instruments of race among them: an sd of 0.0719 over 100 seeds where holding N
    alone gives 0.0538. The extra set is now reduced to a minimal one that still meets the
    three conditions of the mediation formula."""
    edges = INSTRUMENTED[name]
    df, truth = linear_graph(edges, ["A", "B"], seed=2)
    p = payload(df, gml(list(edges)))
    p["serialized"]["latent"] = ["A", "B"]
    (dec,) = mediate(p)["data"]["decompositions"]
    adjusted = [n for n in dec["notes"] if n.startswith("NDE also adjusted")]
    assert adjusted == [
        "NDE also adjusted for causes of the mediator or the outcome that 'race' does not cause: N"
    ]
    assert dec["natural_direct_effect"] == pytest.approx(truth, abs=0.2)


HASHED_GRAPH = [
    ("M", "X4"),
    ("M", "Y"),
    ("X1", "X0"),
    ("X1", "Y"),
    ("X2", "X0"),
    ("X2", "X4"),
    ("X2", "X5"),
    ("X2", "Y"),
    ("X3", "X1"),
    ("X3", "race"),
    ("Y", "X0"),
    ("race", "M"),
    ("race", "Y"),
]


def test_the_backdoor_set_does_not_follow_the_hash_seed():
    """m3 (fourth review): race <- X3 -> X1 -> Y with X4 hidden has two smallest backdoor
    sets, X1 and X3. DoWhy took the first of a Python set: X1 under PYTHONHASHSEED 1, X3
    under 2 to 6, and on the same data a total effect of -1.3195 against -1.3551. The tie
    now goes to the sorted names, in every process."""
    script = (
        "import sys, warnings, logging, json\n"
        "warnings.filterwarnings('ignore'); logging.disable(logging.CRITICAL)\n"
        "import numpy as np, pandas as pd\n"
        "from vfairness.operations.causal import mediate as med\n"
        f"E = {HASHED_GRAPH!r}\n"
        "nodes = sorted({a for e in E for a in e}); idx = {n: i for i, n in enumerate(nodes)}\n"
        "g = 'graph [ directed 1 ' + ' '.join(f'node [ id {idx[n]} label \"{n}\" ]' for n in nodes)"
        " + ' ' + ' '.join(f'edge [ source {idx[a]} target {idx[b]} ]' for a, b in E) + ' ]'\n"
        "cols = [n for n in nodes if n != 'X4']\n"
        "df = pd.DataFrame(np.random.RandomState(0).normal(size=(200, len(cols))), columns=cols)\n"
        "df['race'] = (df['race'] > 0).astype(float)\n"
        "b = med._total_names(med._import_dowhy(), g, df, 'race', 'Y')[0]\n"
        "d = med.decompose_mediation(g, df, ['race'], ['Y'], ['M'], latent=['X4']).decompositions[0]\n"
        "print(json.dumps([b, round(d.total_effect, 12), round(d.natural_direct_effect, 12)]))\n"
    )
    outs = set()
    for seed in ("2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        outs.add(proc.stdout.strip().splitlines()[-1])
    (out,) = outs
    assert json.loads(out)[0] == ["X1"]
