"""
Counterfactual fairness computed from a stated causal graph (Kusner et al. 2017).

``counterfactual_fairness`` in ``evaluation.vfairness_metrics`` compares two
prediction vectors a caller supplies; it is the Kusner measure only when the
second vector came from a structural causal model. This module builds that
model from the graph the assessor stated and the data, and answers the
counterfactual question with Pearl's three steps:

    abduction    fit one linear structural equation per variable on its parents
                 in the graph (ordinary least squares, numeric columns, the
                 protected attribute as one 0/1 column per group but the
                 reference group, so two groups are coded 0 and 1) and keep
                 each person's residual as their exogenous noise;
    action       set the protected attribute of every person in the reference
                 group to the counterfactual value (their 0/1 columns become
                 those of the counterfactual group);
    prediction   recompute every descendant of the protected attribute, in
                 topological order, with the same equations and each person's
                 own noise.

The measure is the mean change of the outcome for the reference group,
E[Y_{A<-a'} - Y | A = a], and, with a decision threshold, the share of the
reference group whose decision would flip. Its interval is a percentile
bootstrap over people, refitting the equations in every resample. The answer is
conditional on the graph and on additive linear equations; both are stated on
the result, and a graph without a directed path from the protected attribute to
the outcome is answered as such (no counterfactual change by construction),
never as a measured zero.

Path-specific counterfactual fairness (Chiappa 2019): with ``unfair_paths``,
the attribute's counterfactual value travels only along the arrows of those
paths; every other arrow carries each person's factual values. In a linear
model this is the path-specific effect of the arrows given. A path made of
those arrows that was not named is affected too, so the result lists every
path the given arrows form (``active_paths``).

The protected attribute may hold more than two groups. Every child of it is then
fitted on all its 0/1 columns, and only the people of the reference group are
moved, to the counterfactual group: the other groups keep their own values, and
the answer does not depend on which group is left without a column.

Refused (``ValueError``, nothing computed): a cycle; a protected attribute or
outcome that is not a node; a node that is not a numeric column (the protected
attribute excepted); a protected attribute that does not hold both values
named; fewer than ``min_per_group`` complete rows in either of those two groups;
a counterfactual that asks an equation about values of columns the data ties
together (a mediator the attribute fully determines, read along the attribute's
own arrow alone), which no fit can answer;
a ``min_per_group`` that is not an integer of at least 2, an ``n_bootstrap``
that is neither 0 nor at least ``2 / (1 - confidence)`` (40 at 95%), or a
threshold that is not a finite number. An edge listed twice is one arrow.

A row holding an infinite value in a graph variable is left out, as a row with
an empty cell is, and ``notes`` names each such column and its count: an
infinite outcome made every counterfactual NaN, and the flip rate then read the
factual share above the threshold as a measurement.

Coefficients of an equation that the data cannot tell apart (columns tied to
each other) are published as None, with a note, when the counterfactual change
does not depend on them.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from vfairness._json_boundary import _json_boundary

from ...exceptions import ConfigurationError
from .graph_tests import _count_setting, _infinite_cells_sentence

#: The answer when the graph has no directed path protected -> outcome.
NO_CAUSAL_PATH = "no_causal_path"


@dataclass
class SCMCounterfactualResult:
    """Counterfactual fairness of one outcome under a stated graph.

    ``mean_change`` and ``flip_rate`` are None when not measured (no threshold,
    or no causal path); ``state`` is ``measured`` or ``no_causal_path``.
    """

    protected: str
    outcome: str
    reference_value: Any
    counterfactual_value: Any
    state: str
    n_reference: int
    n_rows: int
    mean_change: Optional[float] = None
    mean_change_interval: Optional[Tuple[float, float]] = None
    flip_rate: Optional[float] = None
    flip_rate_interval: Optional[Tuple[float, float]] = None
    threshold: Optional[float] = None
    descendants: List[str] = field(default_factory=list)
    equations: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    confidence: float = 0.95
    n_bootstrap: int = 0
    assumptions: List[str] = field(default_factory=list)
    #: True when only the paths named unfair carried the counterfactual change.
    path_specific: bool = False
    #: Every directed path from the attribute to the outcome that the active arrows form.
    active_paths: List[List[str]] = field(default_factory=list)
    #: Rows left out and intervals withheld, each with its reason.
    notes: List[str] = field(default_factory=list)

    @_json_boundary
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("reference_value", "counterfactual_value"):
            # A group label read from a numpy column is a numpy scalar, which
            # json.dumps refuses.
            if isinstance(d[k], np.generic):
                d[k] = d[k].item()
        for k in ("mean_change_interval", "flip_rate_interval"):
            if d[k] is not None:
                d[k] = [float(d[k][0]), float(d[k][1])]
        return d


def _min_resamples(confidence: float) -> int:
    """The fewest resamples whose percentile interval puts a draw in each tail."""
    return int(math.ceil(round(2.0 / (1.0 - confidence), 9)))


def _topological(nodes: Sequence[str], edges: Sequence[Tuple[str, str]]) -> List[str]:
    parents: Dict[str, List[str]] = {n: [] for n in nodes}
    children: Dict[str, List[str]] = {n: [] for n in nodes}
    for a, b in edges:
        parents[b].append(a)
        children[a].append(b)
    indeg = {n: len(parents[n]) for n in nodes}
    order, ready = [], [n for n in nodes if indeg[n] == 0]
    while ready:
        n = ready.pop(0)
        order.append(n)
        for c in children[n]:
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
    if len(order) != len(nodes):
        raise ValueError(
            "The stated graph has a cycle, so no structural causal model can be built from it."
        )
    return order


def _descendants(start: str, edges: Sequence[Tuple[str, str]]) -> List[str]:
    children: Dict[str, List[str]] = {}
    for a, b in edges:
        children.setdefault(a, []).append(b)
    seen, stack = set(), [start]
    while stack:
        n = stack.pop()
        for c in children.get(n, []):
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return sorted(seen)


def _fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS with an intercept; returns [intercept, coef...]."""
    A = np.column_stack([np.ones(len(y)), X]) if X.size else np.ones((len(y), 1))
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def _predict(coef: np.ndarray, X: np.ndarray) -> np.ndarray:
    return coef[0] + (X @ coef[1:] if X.size else 0.0)


def _null_directions(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The directions a least-squares fit on ``A`` cannot see, as ``(scale, rows)``.

    Each row v (in the coordinates of ``A / scale``) has ``(A / scale) @ v`` equal to
    0 up to rounding: moving the coefficients along it changes no fitted value, so
    the data cannot tell those coefficients apart. Columns are scaled to unit norm
    first, so the rank does not depend on the units of a column.
    """
    scale = np.linalg.norm(A, axis=0)
    scale[scale == 0] = 1.0
    # Economy size when the rows outnumber the columns: vt is then square and its
    # trailing rows span the null space, and no rows-by-rows U is built.
    _, s, vt = np.linalg.svd(A / scale, full_matrices=A.shape[0] < A.shape[1])
    tol = (s.max() if s.size else 0.0) * max(A.shape) * np.finfo(float).eps
    return scale, vt[int((s > tol).sum()) :]


def _moves_along(scale: np.ndarray, null: np.ndarray, D: np.ndarray) -> np.ndarray:
    """For each null direction, whether any row of ``D`` (changes of the design rows,
    intercept column 0) moves along it, which makes the change it predicts arbitrary."""
    if not len(null) or not len(D):
        return np.zeros(len(null), dtype=bool)
    Ds = D / scale
    load = np.abs(Ds @ null.T)
    return (load > 1e-8 * np.maximum(1e-300, np.linalg.norm(Ds, axis=1))[:, None]).any(axis=0)


def _tied_columns(null: np.ndarray) -> List[int]:
    """The design columns (0 the intercept) that the null directions ``null`` involve."""
    if not len(null):
        return []
    return [int(j) for j in np.flatnonzero(np.abs(null).max(axis=0) > 1e-8)]


def _counterfactual_once(
    frame: Dict[str, np.ndarray],
    order: List[str],
    parents: Dict[str, List[str]],
    protected: str,
    outcome: str,
    ref_mask: np.ndarray,
    desc: List[str],
    active: Optional[set] = None,
    target: Optional[np.ndarray] = None,
):
    """Fit, abduct, act, predict on one sample.

    Returns (y, y_cf, equations, tied, undetermined): ``tied`` maps each equation
    whose coefficients the data cannot tell apart to those design columns (0 the
    intercept, then the parents' columns in order); ``undetermined`` maps each
    recomputed variable whose counterfactual change depends on that arbitrary
    split to the columns involved. A non-empty ``undetermined`` means the
    counterfactual is not identified and ``y_cf`` must not be read.

    ``frame[protected]`` is the attribute's 0/1 column, or one 0/1 column per
    group but the reference (a 2-D array); ``target`` is the row of 0/1 values
    the counterfactual group has there (1.0 for a single column).

    ``active``: when given, the arrows (parent, child) along which the
    counterfactual travels; along every other arrow a child reads the parent's
    factual value (path-specific counterfactual).
    """
    eqs: Dict[str, np.ndarray] = {}
    noise: Dict[str, np.ndarray] = {}
    nulls: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    tied: Dict[str, List[int]] = {}
    undetermined: Dict[str, List[int]] = {}
    for v in order:
        if v == protected or not parents[v]:
            continue
        X = np.column_stack([frame[p] for p in parents[v]])
        eqs[v] = _fit(X, frame[v])
        noise[v] = frame[v] - _predict(eqs[v], X)
        # G2 audit (2026-12-01): a mediator the attribute fully determines makes
        # the outcome's equation rank deficient, and lstsq's minimum-norm split of
        # their effects (1.424 each, truth 1.0 and 2.0) was published as the
        # equation and, along the attribute's own arrow alone, as a path-specific
        # mean change of 1.424 with a tight interval and no note.
        scale, null = _null_directions(np.column_stack([np.ones(len(X)), X]))
        if len(null):
            nulls[v] = (scale, null)
            tied[v] = _tied_columns(null)
    cf = {k: v.copy() for k, v in frame.items()}
    if cf[protected].ndim == 1 or target is None:
        cf[protected] = np.where(ref_mask, 1.0, cf[protected])
    else:
        cf[protected] = np.where(ref_mask[:, None], target[None, :], cf[protected])
    for v in order:
        if v in desc and v in eqs:
            X = np.column_stack(
                [cf[p] if active is None or (p, v) in active else frame[p] for p in parents[v]]
            )
            if v in nulls:
                # The change predicted for a row is (X_cf - X) @ coef, fixed by the
                # data only when that change lies in the row space of the fit.
                factual = np.column_stack([frame[p] for p in parents[v]])
                D = (X - factual)[ref_mask]
                D = np.column_stack([np.zeros(len(D)), D])
                scale, null = nulls[v]
                moved = _moves_along(scale, null, D)
                if moved.any():
                    undetermined[v] = _tied_columns(null[moved])
            cf[v] = np.where(ref_mask, _predict(eqs[v], X) + noise[v], frame[v])
    return frame[outcome][ref_mask], cf[outcome][ref_mask], eqs, tied, undetermined


def scm_counterfactual_fairness(
    data: pd.DataFrame,
    edges: Sequence[Tuple[str, str]],
    protected: str,
    outcome: str,
    reference_value: Any,
    counterfactual_value: Any,
    *,
    threshold: Optional[float] = None,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    min_per_group: int = 30,
    random_state: int = 0,
    unfair_paths: Optional[Sequence[Sequence[str]]] = None,
) -> SCMCounterfactualResult:
    """Counterfactual fairness of ``outcome`` for the people with ``protected == reference_value``.

    Args:
        data: one row per person; every graph node a column.
        edges: the stated graph as (cause, effect) pairs over column names.
        protected: the protected attribute: two or more groups, among them
            ``reference_value`` and ``counterfactual_value``.
        outcome: the decision or score whose counterfactual is asked.
        threshold: when given, a decision is ``outcome >= threshold`` and the
            share of the reference group whose decision flips is reported.
        n_bootstrap: resamples over people for the intervals (0: none). A
            percentile interval needs at least ``2 / (1 - confidence)`` of them
            (40 at 95%), so that each tail holds a resample.
        unfair_paths: when given, directed paths from ``protected`` to
            ``outcome`` (lists of node names) along which alone the
            counterfactual travels (path-specific counterfactual fairness).

    Returns:
        :class:`SCMCounterfactualResult`.

    Raises:
        ValueError: on the refusals listed in the module docstring.
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1")
    # P2 audit (2026-11-29): ``min(n_ref, n_alt) < nan`` is False, so a NaN or 0
    # floor measured 200 against 2 rows, with an interval that missed the truth.
    n_bootstrap = _count_setting(n_bootstrap, "n_bootstrap", 0, "scm_counterfactual_fairness")
    min_per_group = _count_setting(min_per_group, "min_per_group", 2, "scm_counterfactual_fairness")
    # R-06 audit (2026-11-30): one resample published (1.2219, 1.2219) as a 95%
    # interval. Below 2 / (1 - confidence) resamples each tail holds less than
    # one draw, so the bounds are the extreme draws, not the quantiles named.
    min_resamples = _min_resamples(confidence)
    if 0 < n_bootstrap < min_resamples:
        raise ConfigurationError(
            f"scm_counterfactual_fairness: n_bootstrap must be 0 (no interval) or at least "
            f"{min_resamples} for a {confidence:.0%} interval, got {n_bootstrap}"
        )
    if threshold is not None:
        # Checked before the no-path answer too, which echoed a NaN threshold.
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            threshold = math.nan
        if not math.isfinite(threshold):
            raise ValueError("threshold must be a finite number")
    # One arrow per pair: listed twice, an edge made the parent's column appear twice
    # in its child's fit, the least-squares split halved the published coefficient
    # (0.2446 for 0.489) and the equations no longer read as the graph's.
    edges = list(dict.fromkeys((str(a), str(b)) for a, b in edges))
    if any(a == b for a, b in edges):
        raise ValueError("The stated graph has an edge from a variable to itself.")
    nodes = sorted({n for e in edges for n in e} | {protected, outcome})
    missing = [n for n in nodes if n not in data.columns]
    if missing:
        raise ValueError(f"These graph variables are not columns of the data: {missing}")
    if reference_value == counterfactual_value:
        raise ValueError(
            "The reference and counterfactual values are the same, so nothing would change."
        )
    order = _topological(nodes, edges)
    parents = {n: [a for a, b in edges if b == n] for n in nodes}
    if parents[protected]:
        raise ValueError(
            f"'{protected}' has causes in the stated graph; a protected attribute is set, not caused, here."
        )

    sub = data[nodes].copy()
    a_raw = sub[protected]
    values = set(a_raw.dropna().unique().tolist())
    if not {reference_value, counterfactual_value} <= values:
        raise ValueError(
            f"'{protected}' must hold both values {reference_value!r} and {counterfactual_value!r}."
        )
    for n in nodes:
        if n == protected:
            continue
        if not pd.api.types.is_numeric_dtype(sub[n]):
            raise ValueError(
                f"'{n}' is not numeric; this model fits linear equations on numeric columns only."
            )
    numeric = [n for n in nodes if n != protected]
    infinite = np.isinf(sub[numeric].astype(float)) if numeric else None
    notes: List[str] = []
    if infinite is not None and bool(infinite.to_numpy().any()):
        listing = ", ".join(
            f"'{c}' ({int(infinite[c].sum())} of {len(sub)} rows)"
            for c in numeric
            if infinite[c].any()
        )
        notes.append(_infinite_cells_sentence(listing))
        sub = sub[~infinite.any(axis=1)]
    sub = sub.dropna()
    labels = sub[protected].to_numpy()
    # One 0/1 column per group but the reference group, the counterfactual group
    # first. For two groups that is the single column "is the counterfactual
    # group", the coding this function has always used. Lumping every other group
    # into one column instead would move them all with the reference group:
    # in simulation that answer was 0.81 off for four groups.
    rest = sorted(
        (v for v in set(labels.tolist()) if v not in (reference_value, counterfactual_value)),
        key=repr,
    )
    columns = [counterfactual_value] + rest
    if rest:
        attribute = np.column_stack([(labels == v).astype(float) for v in columns])
    else:
        attribute = (labels == counterfactual_value).astype(float)
    target = np.array([1.0] + [0.0] * len(rest))
    frame = {n: (attribute if n == protected else sub[n].astype(float).to_numpy()) for n in nodes}
    ref_mask = labels == reference_value
    alt_mask = labels == counterfactual_value
    n_ref, n_alt = int(ref_mask.sum()), int(alt_mask.sum())
    if min(n_ref, n_alt) < min_per_group:
        raise ValueError(
            f"Too few complete rows: {n_ref} and {n_alt} in the two groups, at least {min_per_group} each are needed."
        )

    active: Optional[set] = None
    active_paths: List[List[str]] = []
    if unfair_paths is not None:
        edge_set = set(edges)
        active = set()
        for path in unfair_paths:
            seq = [str(n) for n in path]
            if len(seq) < 2 or seq[0] != protected or seq[-1] != outcome:
                raise ValueError(
                    f"An unfair path must run from '{protected}' to '{outcome}': {seq}"
                )
            pairs = list(zip(seq[:-1], seq[1:]))
            absent = [p for p in pairs if p not in edge_set]
            if absent:
                raise ValueError(
                    f"These arrows of an unfair path are not in the stated graph: {absent}"
                )
            active.update(pairs)
        if not active:
            raise ValueError(
                "No unfair path was given, so the path-specific counterfactual changes nothing."
            )

        # Every directed path protected -> outcome the active arrows form.
        def walk(node: str, seq: List[str]) -> None:
            for a_, b_ in sorted(active):
                if a_ != node or b_ in seq:
                    continue
                if b_ == outcome:
                    active_paths.append(seq + [b_])
                else:
                    walk(b_, seq + [b_])

        walk(protected, [protected])

    desc = _descendants(protected, edges)
    assumptions = [
        "The answer holds only under the stated graph: every cause of every variable on a path from the protected attribute to the outcome is in it.",
        "Each variable is a linear function of its parents plus independent noise (additive linear structural equations, fitted by least squares).",
    ]
    base = SCMCounterfactualResult(
        protected=protected,
        outcome=outcome,
        reference_value=reference_value,
        counterfactual_value=counterfactual_value,
        state="measured",
        n_reference=n_ref,
        n_rows=len(labels),
        threshold=threshold,
        descendants=desc,
        confidence=confidence,
        n_bootstrap=n_bootstrap,
        assumptions=assumptions,
        notes=notes,
    )
    if active is not None:
        base.path_specific = True
        base.active_paths = active_paths
        base.assumptions.append(
            "Path-specific: the attribute's counterfactual value travels only along the arrows of the paths named unfair; every other arrow carries each person's factual values (Chiappa 2019)."
        )
    if outcome not in desc:
        base.state = NO_CAUSAL_PATH
        base.assumptions = assumptions[:1] + [
            f"The stated graph has no directed path from '{protected}' to '{outcome}', so setting it changes nothing by construction; nothing was estimated."
        ]
        return base

    y, y_cf, eqs, tied, undetermined = _counterfactual_once(
        frame, order, parents, protected, outcome, ref_mask, desc, active, target
    )

    def terms(v: str) -> List[str]:
        out: List[str] = []
        for p in parents[v]:
            if p == protected and rest:
                out.extend(f"{protected}={g}" for g in columns)
            else:
                out.append(p)
        return out

    def named(v: str, idx: Sequence[int]) -> List[str]:
        heads = ["intercept"] + terms(v)
        return [heads[i] for i in idx]

    if undetermined:
        v = next(n for n in order if n in undetermined)
        raise ValueError(
            f"The counterfactual of '{v}' is not identified: in the data, "
            f"{named(v, undetermined[v])} are tied to each other in the equation of '{v}' (as "
            f"when the protected attribute fully determines a mediator), and the counterfactual "
            f"asks for '{v}' at values of them that no row holds together, so every split of "
            f"their effects that fits the data gives a different answer. Nothing was computed."
        )
    base.equations = {
        v: {
            "intercept": float(c[0]),
            **{p: float(w) for p, w in zip(terms(v), c[1:])},
        }
        for v, c in eqs.items()
    }
    for v, idx in tied.items():
        # Not published: one split among many that fit equally. The counterfactual
        # change does not depend on it (checked above), so it is still measured.
        for name in named(v, idx):
            base.equations[v][name] = None  # type: ignore[assignment]
        base.notes.append(
            f"The coefficients of {named(v, idx)} in the equation of '{v}' are not identified: "
            f"in the data they are tied to each other, so least squares picks one split of "
            f"their effects among many that fit equally, and it is not reported. The "
            f"counterfactual change does not depend on that split."
        )
    base.mean_change = float(np.mean(y_cf - y))
    if threshold is not None:
        base.flip_rate = float(np.mean((y >= threshold) != (y_cf >= threshold)))

    if n_bootstrap:
        rng = np.random.default_rng(random_state)
        n_people = len(labels)
        changes: List[float] = []
        flips: List[float] = []
        # Counted, not only skipped (G2-R audit, 2026-12-01): a resample in which
        # the counterfactual is not identified was dropped without a word unless
        # fewer than the minimum remained, so an interval over a near-determined
        # mediator read as if every resample had answered (0.667 [-0.82, 2.13],
        # notes []), while the resamples that could answer are a selected subset.
        n_thin = n_unread = 0
        for _ in range(int(n_bootstrap)):
            idx = rng.integers(0, n_people, size=n_people)
            fr = {k: v[idx] for k, v in frame.items()}
            rm = ref_mask[idx]
            if rm.sum() < 2 or alt_mask[idx].sum() < 2:
                n_thin += 1
                continue
            tb = target
            if rest:
                # A group no resampled person belongs to leaves an all-zero
                # column, which no fit can give a coefficient: it is dropped.
                # The counterfactual group's own column always stays.
                keep = fr[protected].any(axis=0)
                fr[protected] = fr[protected][:, keep]
                tb = target[keep]
            yb, ycb, _, _, unread = _counterfactual_once(
                fr, order, parents, protected, outcome, rm, desc, active, tb
            )
            if unread:
                n_unread += 1
                continue  # this resample cannot answer the question; skipped and counted
            changes.append(float(np.mean(ycb - yb)))
            if threshold is not None:
                flips.append(float(np.mean((yb >= threshold) != (ycb >= threshold))))
        lo, hi = (1.0 - confidence) / 2.0, 1.0 - (1.0 - confidence) / 2.0
        skipped = []
        if n_thin:
            skipped.append(f"{n_thin} held fewer than two people of a group")
        if n_unread:
            skipped.append(
                f"{n_unread} could not answer, because the counterfactual is not identified "
                f"in them (a variable on the path is tied to the attribute in that resample)"
            )
        if len(changes) < min_resamples:
            # Skipped resamples are counted; too few usable ones give no interval
            # rather than one read from the extreme draws.
            base.notes.append(
                f"No interval: only {len(changes)} of {n_bootstrap} resamples could be used "
                f"({'; '.join(skipped)}), and a {confidence:.0%} interval needs at least "
                f"{min_resamples}."
            )
            changes, flips = [], []
        elif skipped:
            base.notes.append(
                f"The interval rests on {len(changes)} of {n_bootstrap} resamples: "
                f"{'; '.join(skipped)}, and were left out. The resamples that remain are not a "
                f"random draw of all of them, so the interval may be narrower than the "
                f"uncertainty it stands for."
            )
        if changes:
            base.mean_change_interval = (
                float(np.quantile(changes, lo)),
                float(np.quantile(changes, hi)),
            )
        if flips:
            base.flip_rate_interval = (float(np.quantile(flips, lo)), float(np.quantile(flips, hi)))
    return base
