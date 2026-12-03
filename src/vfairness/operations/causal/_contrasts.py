"""Least-squares effects of a protected attribute: one fit per group.

The decomposition and the stress tests both estimate the total effect of a
protected attribute with :func:`_fit_total`, so a contrast's total effect is the
same number in both. Every name here starts with an underscore: nothing in this
module is a public unit.

Why one fit per group. A single least-squares fit with one 0/1 column per group
and one slope per covariate (or DoWhy's linear regression, which took a parent
of the outcome only as products with the group columns and never as a term of
its own) measures a group's effect only when every covariate acts the same way
in every group, and when a covariate it leaves out of its main terms is not
correlated with the groups. Measured with a parent E of the outcome that a
confounder ties to the groups (two groups, 200 seeds): a total-effect bias of
-0.20 against a truth of -1.30; and with an effect of the group that varies
with a confounder, biases up to -0.49. Both vanish when each group's outcome is
fitted on the covariates within that group and the fits are averaged over
every row of the analysis (regression standardisation, also called
g-computation): the effect of ``g`` against ``r`` is the mean over all rows of
the outcome ``g``'s fit predicts minus the one ``r``'s fit predicts. Because no
fit depends on which group is the reference, a contrast re-expresses exactly:
``g`` against ``b`` is ``g`` against ``w`` minus ``b`` against ``w``, and
swapping the reference of two groups negates it.

A group whose rows cannot show how a covariate acts within it (the covariate
holds one value there, the group lacks one of its text values, or the group has
too few rows beyond its own coefficients) takes that covariate's slope from one
fit over every group with a slope of its own per covariate and an intercept per
group; the contrast says so. That fit is the same for every reference, so the
contrast still re-expresses exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

#: Rows that must show a column's variation (rows off its commonest value) for a group
#: to estimate its own slope; the rows a group needs beyond the coefficients of its own
#: fit; and the information, in rows, a contrast must get from a slope it takes from
#: every group (see :func:`_thin`). The 5 the sibling ops treat as a minimum
#: (``_groups._MIN_GROUP_ROWS``).
_MIN_SUPPORT = 5

#: A column adds to the span of the ones before it when the part of it they do not
#: explain is larger than this share of its length (each column scaled to a largest
#: size of 1 first, so units do not matter).
_RANK_TOL = 1e-9


def _block(values: np.ndarray, is_text: bool) -> np.ndarray:
    """A column as the fits take it.

    A quantity enters as itself. A text column enters as one 0/1 column per
    value except the commonest (ties to the text that sorts first), never as
    ordinal codes: codes in alphabetical order put an order and a spacing on the
    values that the data do not have, and a text confounder held equal that way
    is not held equal.
    """
    if not is_text:
        return np.asarray(values, dtype=float).reshape(-1, 1)
    labels = pd.Series(values, dtype=object).astype(str)
    counts = labels.value_counts()
    levels = sorted(counts.index, key=lambda v: (-int(counts[v]), str(v)))[1:]
    if not levels:
        return np.empty((len(labels), 0))
    return np.column_stack([(labels == v).to_numpy(dtype=float) for v in levels])


class _Basis:
    """An orthonormal basis of the columns added so far, to tell whether a new one adds to it."""

    def __init__(self, n: int) -> None:
        # Room for the columns kept in place, grown by doubling: a new array per added
        # column copied the whole basis each time, and the stress tests refit hundreds
        # of times.
        self._room = np.empty((n, 8))
        self._k = 0

    @property
    def q(self) -> np.ndarray:
        return self._room[:, : self._k]

    def _rest(self, column: np.ndarray) -> Tuple[np.ndarray, float]:
        c = np.asarray(column, dtype=float)
        top = float(np.abs(c).max()) if len(c) else 0.0
        if top == 0.0:
            return c, 0.0
        c = c / top
        q = self.q
        rest = c - q @ (q.T @ c)
        rest = rest - q @ (q.T @ rest)
        return rest, float(np.linalg.norm(c))

    def adds(self, column: np.ndarray) -> bool:
        rest, size = self._rest(column)
        return size > 0.0 and float(np.linalg.norm(rest)) > _RANK_TOL * size

    def add(self, column: np.ndarray) -> bool:
        """Add ``column`` when it adds to the span; say whether it did."""
        rest, size = self._rest(column)
        norm = float(np.linalg.norm(rest))
        if size == 0.0 or norm <= _RANK_TOL * size:
            return False
        if self._k == self._room.shape[1]:
            self._room = np.concatenate([self._room, np.empty_like(self._room)], axis=1)
        self._room[:, self._k] = rest / norm
        self._k += 1
        return True

    def add_all(self, columns: Sequence[np.ndarray]) -> bool:
        """Add every one of ``columns`` when each adds to the span in turn, else none."""
        before = self._k
        for c in columns:
            if not self.add(c):
                self._k = before
                return False
        return True


def _blocks(source: Sequence[str]) -> List[List[int]]:
    """The columns of each source column, in order: a text column's 0/1 columns are one
    block. A block is kept or taken whole: taking one 0/1 column of a text column and
    keeping the others would make an effect depend on which value is left out of the
    coding (the omitted value stands in for the missing one)."""
    out: List[List[int]] = []
    for j, name in enumerate(source):
        if out and source[out[-1][-1]] == name:
            out[-1].append(j)
        else:
            out.append([j])
    return out


def _support(column: np.ndarray) -> int:
    """The rows that show a column's variation: those off its commonest value."""
    if len(column) == 0:
        return 0
    ones = int(np.count_nonzero(column == 1.0))
    if ones + int(np.count_nonzero(column == 0.0)) == len(column):
        # A 0/1 column (each value of a text column): no sort needed.
        return min(ones, len(column) - ones)
    _, counts = np.unique(column, return_counts=True)
    return int(len(column) - int(np.max(counts)))


def _rank(columns: Sequence[np.ndarray], n: int) -> int:
    basis = _Basis(n)
    return sum(1 for c in columns if basis.add(c))


def _own_blocks(
    X: np.ndarray,
    blocks: Sequence[List[int]],
    base: Sequence[np.ndarray],
    outside: Optional[np.ndarray] = None,
) -> List[int]:
    """The columns a group's rows estimate themselves, chosen whatever the columns' order.

    A block is a candidate when every one of its columns has at least
    ``_MIN_SUPPORT`` rows off its commonest value. Candidates that too few rows of
    the other groups show (``outside``, per column) come first, since no other
    group can supply their slopes; the rest follow, each kept when it adds its full
    width to what ``base`` and every other kept or candidate block span (two blocks
    tied to each other within these rows both leave, and are taken from every group).
    The rows keep the blocks left only if they number ``_MIN_SUPPORT`` beyond the
    coefficients (the intercept and every slope kept), else none. Chosen in column
    order, while the rows allowed, a no-effect column named before another one took
    its place in a group of 8 rows and moved its direct effect by up to 1.954.
    """
    cands = [b for b in blocks if all(_support(X[:, j]) >= _MIN_SUPPORT for j in b)]
    if outside is None:
        kept = _independent(X, cands, base)
    else:
        alone = [b for b in cands if any(int(outside[j]) < _MIN_SUPPORT for j in b)]
        first = _independent(X, alone, base)
        rest = [b for b in cands if b not in alone]
        kept = first + _independent(X, rest, list(base) + [X[:, j] for c in first for j in c])
    columns = [j for b in kept for j in b]
    if X.shape[0] < 1 + len(columns) + _MIN_SUPPORT:
        return []
    return columns


def _independent(
    X: np.ndarray, cands: Sequence[List[int]], base: Sequence[np.ndarray]
) -> List[List[int]]:
    """The blocks of ``cands`` that each add their full width to ``base`` and the others,
    those that do not leaving together until every block left does."""
    n = X.shape[0]
    cands = list(cands)
    while True:
        full = _rank(list(base) + [X[:, j] for b in cands for j in b], n)
        if full == _rank(list(base), n) + sum(len(b) for b in cands):
            # Every block adds its full width: one rank instead of one per block (most
            # fits; the stress tests refit hundreds of times).
            return cands
        out = [
            b
            for b in cands
            if full - _rank(list(base) + [X[:, j] for c in cands if c is not b for j in c], n)
            < len(b)
        ]
        if not out:
            return cands
        cands = [b for b in cands if b not in out]


def _supported_blocks(
    X: np.ndarray, blocks: Sequence[List[int]], base: Sequence[np.ndarray]
) -> List[int]:
    """The supported blocks of ``X`` that add to ``base`` (see :func:`_own_blocks`), with no
    floor of rows beyond the coefficients: every row estimates them."""
    cands = [b for b in blocks if all(_support(X[:, j]) >= _MIN_SUPPORT for j in b)]
    return [j for b in _independent(X, cands, base) for j in b]


def _null_space(A: np.ndarray) -> np.ndarray:
    """The directions (rows, in the units of ``A``'s columns) that ``A`` maps to 0."""
    if A.shape[1] == 0 or A.shape[0] == 0:
        return np.empty((0, A.shape[1]))
    top = np.abs(A).max(axis=0)
    top[top == 0] = 1.0
    # Only the right singular vectors are needed: the full left ones of a long design
    # would be n by n.
    _, s, vt = np.linalg.svd(A / top, full_matrices=A.shape[0] < A.shape[1])
    tol = (float(s.max()) if len(s) else 0.0) * max(A.shape) * float(np.finfo(float).eps)
    rank = int((s > tol).sum())
    return vt[rank:] / top


def _solve(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares on a design of full column rank (an empty design gives nothing)."""
    if A.shape[1] == 0:
        return np.empty(0)
    return np.linalg.lstsq(A, y, rcond=None)[0]


@dataclass
class _Coded:
    """Covariates as numeric columns: the matrix, and the column each one comes from."""

    X: np.ndarray
    source: List[str]

    @property
    def mean(self) -> np.ndarray:
        return self.X.mean(axis=0) if len(self.X) else np.zeros(self.X.shape[1])


def _code(columns: Sequence[Tuple[str, np.ndarray, bool]], n: int) -> _Coded:
    """Each ``(name, values, is_text)`` as the fits take it, columns that hold one value
    on these rows left out (they change no estimate)."""
    blocks: List[np.ndarray] = []
    source: List[str] = []
    # A column the intercept and the columns before it already span over every row
    # carries nothing (Z = 2 C + 1): left out, so no fit has to choose between the two.
    # Which one is left out changes no fitted value: the span is the same.
    basis = _Basis(n)
    basis.add(np.ones(n))
    for name, values, is_text in columns:
        block = _block(values, is_text)
        for j in range(block.shape[1]):
            col = block[:, j]
            if np.isfinite(col).all() and (float(np.ptp(col)) == 0.0 or not basis.add(col)):
                continue
            blocks.append(col)
            source.append(name)
    X = np.column_stack(blocks) if blocks else np.empty((n, 0))
    return _Coded(X=X, source=source)


class _GroupFit:
    """One least-squares fit of ``y`` on the covariates within each group.

    A group estimates its own slopes for the covariates its rows show (see
    :func:`_own_blocks`: a text covariate's 0/1 columns together, enough rows off
    each column's commonest value, enough rows beyond its coefficients, whatever the
    columns' order); every other slope it takes from the pooled fit (an intercept
    per group, a slope per covariate, over every row). :meth:`shared` names the
    covariates whose slope taken that way moves a contrast, and :meth:`thin` those
    among them too few rows of the other groups show.
    """

    def __init__(self, labels: np.ndarray, coded: _Coded, y: np.ndarray) -> None:
        labels = np.asarray(labels).astype(str)
        X = coded.X
        n, p = X.shape
        self.source = list(coded.source)
        self.top = np.abs(X).max(axis=0) if n else np.zeros(p)
        self.groups = sorted(set(labels.tolist()))
        G = np.column_stack([(labels == g).astype(float) for g in self.groups])
        basis = _Basis(n)
        for j in range(G.shape[1]):
            basis.add(G[:, j])
        keep = [j for j in range(p) if basis.add(X[:, j])]
        pooled = np.zeros(p)
        #: The pooled slopes' covariance per unit of the outcome's variance, (D'D)^-1 of
        #: the pooled design D (an intercept per group and the columns it keeps).
        self.cov = np.zeros((p, p))
        if keep:
            D = np.column_stack([G, X[:, keep]])
            pooled[keep] = _solve(D, y)[len(self.groups) :]
            k = len(self.groups)
            self.cov[np.ix_(keep, keep)] = np.linalg.pinv(D.T @ D)[k:, k:]
        self.pooled = pooled
        self.null = _null_space(np.column_stack([G, X]))
        self.intercept: Dict[str, float] = {}
        self.slopes: Dict[str, np.ndarray] = {}
        self.kept: Dict[str, List[int]] = {}
        #: Per group, each column's rows off its commonest value within the group.
        self.support: Dict[str, np.ndarray] = {}
        #: Per group, each column it takes from the pooled fit and that column's own
        #: least-squares fit on the intercept and the columns the group keeps.
        self.bridge: Dict[str, Dict[int, np.ndarray]] = {}
        blocks = _blocks(coded.source)
        for g in self.groups:
            rows = labels == g
            self.support[g] = np.array([_support(X[rows, j]) for j in range(p)], dtype=int)
        everyone = sum(self.support.values()) if p else np.zeros(0, dtype=int)
        for g in self.groups:
            rows = labels == g
            Xg, yg = X[rows], y[rows]
            n_g = int(rows.sum())
            kept = _own_blocks(Xg, blocks, [np.ones(n_g)], everyone - self.support[g])
            taken = [j for j in range(p) if j not in kept]
            A = np.column_stack([np.ones(n_g), Xg[:, kept]])
            rest = yg - Xg[:, taken] @ pooled[taken]
            coef = _solve(A, rest)
            slopes = pooled.copy()
            slopes[kept] = coef[1:]
            self.intercept[g] = float(coef[0])
            self.slopes[g] = slopes
            self.kept[g] = kept
            self.bridge[g] = {j: _solve(A, Xg[:, j]) for j in taken}

    def mean(self, g: str, xbar: np.ndarray) -> float:
        """The mean outcome group ``g``'s fit predicts at the covariate means ``xbar``
        (the mean over the rows, since the fit is linear in the covariates)."""
        return self.intercept[g] + float(np.asarray(xbar) @ self.slopes[g])

    def unknown_at(self, g: str, xbar: np.ndarray) -> List[str]:
        """The covariates on which :meth:`mean` of ``g`` at ``xbar`` is not determined by
        the rows (empty when it is).

        A slope a group takes from the pooled fit is determined only up to the pooled
        fit's own ambiguity: along a direction ``u`` that leaves every pooled fitted
        value unchanged, the mean of ``g`` at ``xbar`` moves by ``u_X @ xbar +
        u_g``, which is zero at the group's own rows and need not be elsewhere (a
        covariate that holds one value within every group: no row shows how it acts).
        """
        k = len(self.groups)
        i = self.groups.index(g)
        xbar = np.asarray(xbar, dtype=float)
        names: Set[str] = set()
        for u in self.null:
            moved = float(u[k:] @ xbar + u[i])
            size = 1.0 + float(np.abs(u[k:]) @ np.abs(xbar)) + abs(float(u[i]))
            if abs(moved) > 1e-8 * size:
                names |= {self.source[j] for j in range(len(u) - k) if abs(u[k + j]) > 1e-8}
        return sorted(names)

    def sensitivity(self, g: str, xbar: np.ndarray) -> np.ndarray:
        """How :meth:`mean` of ``g`` at ``xbar`` moves with each pooled slope (0 for a
        slope the group estimates itself): the fit is linear in the pooled slopes."""
        xbar = np.asarray(xbar, dtype=float)
        out = np.zeros(len(self.pooled))
        point = np.concatenate([[1.0], xbar[self.kept[g]]])
        for j, b in self.bridge[g].items():
            out[j] = xbar[j] - float(point @ b)
        return out

    def shared(self, g: str, r: str, xbar: np.ndarray) -> Dict[str, List[str]]:
        """For ``g`` and ``r``, the covariates whose slope that group takes from every
        group together and which move the contrast of ``g`` against ``r`` at ``xbar``."""
        return _moved(self, g, r, xbar, self.sensitivity(g, xbar) - self.sensitivity(r, xbar))

    def thin(
        self, g: str, r: str, xbar: np.ndarray, limit: float = _MIN_SUPPORT
    ) -> List[Tuple[str, List[str], float]]:
        """(group, covariates, rows) for each of ``g`` and ``r`` whose slopes taken from
        every group give the contrast the information of fewer than ``limit`` rows (see
        :func:`_thin`). Empty when they give more."""
        moves = self.sensitivity(g, xbar) - self.sensitivity(r, xbar)
        return _thin(self, (g, r), moves, limit=limit)


def _thin(
    fit: _GroupFit,
    who: Sequence[str],
    moves: np.ndarray,
    unit: Optional[np.ndarray] = None,
    limit: float = _MIN_SUPPORT,
) -> List[Tuple[str, List[str], float]]:
    """See :meth:`_GroupFit.thin`. ``moves`` is the contrast's change per unit of each
    pooled slope, and picks the slopes that move it; ``unit`` (``moves`` by default) is
    that change in the units the information is read in.

    The slopes a group takes from every group and that move the contrast add
    ``unit' C unit`` times the outcome's variance to the contrast's variance, ``C`` their
    covariance per unit of it (:attr:`_GroupFit.cov`); a mean of ``k`` rows has the
    variance ``1 / k`` times it, so the contrast gets the information of ``k = 1 /
    (unit' C unit)`` rows from them. Below ``_MIN_SUPPORT`` it is not measured, as a
    group of fewer rows is not; ``limit`` is the line read (30 for the note that a
    contrast rests on little: just above 5, at 5.4 rows, an 'Asian' total effect had an
    sd of 0.594 over 100 seeds, off by more than 0.5 in 37 of them). With 'island' on 59 of 60 'Asian' rows and on 1 'White'
    row such a fit gave an 'Asian' total effect with an sd of 0.847 over 30 seeds (truth
    1.0), off by more than 0.5 in 22 of them. A count of the rows that show a column,
    for any slope that moves the contrast at all, also refused a contrast that moves by
    1/300 of the slope ('Black' there, whose total effect is measured on the exact
    island).
    """
    scale = np.where(fit.top > 0, fit.top, 1.0)
    per = moves if unit is None else unit
    out: List[Tuple[str, List[str], float]] = []
    for g in dict.fromkeys(who):
        weak = [
            j
            for j in fit.bridge[g]
            if abs(float(moves[j])) > _RANK_TOL * scale[j] and fit.cov[j, j] > 0
        ]
        if not weak:
            continue
        u = np.asarray(per, dtype=float)[weak]
        var = float(u @ fit.cov[np.ix_(weak, weak)] @ u)
        if var <= 0 or 1.0 / var >= limit:
            continue
        # The covariates that give most of it: each one's own share at least an equal
        # split of the 1 / limit the contrast may take, else all of them.
        share = [float(u[i] ** 2 * fit.cov[j, j]) for i, j in enumerate(weak)]
        named = [j for j, c in zip(weak, share) if c >= 1.0 / (limit * len(weak))]
        named = named or weak
        out.append((g, sorted({fit.source[j] for j in named}), 1.0 / var))
    return out


def _moved(
    fit: _GroupFit, g: str, r: str, xbar: np.ndarray, moves: np.ndarray
) -> Dict[str, List[str]]:
    """Per group of ``g`` and ``r``: the covariates it takes from the pooled fit whose
    ``moves`` (the contrast's change per unit of the pooled slope) is not zero."""
    scale = np.where(fit.top > 0, fit.top, 1.0)
    out: Dict[str, List[str]] = {}
    for who in dict.fromkeys((g, r)):
        names = {
            fit.source[j] for j in fit.bridge[who] if abs(float(moves[j])) > _RANK_TOL * scale[j]
        }
        if names:
            out[who] = sorted(names)
    return out


class _SlopeFit:
    """One least-squares fit for an attribute that holds three numbers or more.

    The outcome on the attribute T, each covariate and T times each covariate
    (one that adds to the design), so the effect of one step in T may vary with
    every covariate; averaged over the rows it is the coefficient of T plus each
    product's coefficient times its covariate's mean.
    """

    def __init__(self, T: np.ndarray, coded: _Coded, y: np.ndarray) -> None:
        X = coded.X
        n, p = X.shape
        basis = _Basis(n)
        basis.add(np.ones(n))
        basis.add(T)
        mains = [j for j in range(p) if basis.add(X[:, j])]
        # The products the rows support, chosen as a group's own slopes are (see
        # _own_blocks), with no rows-per-coefficient floor: every row estimates them.
        TX = T[:, None] * X
        base = [np.ones(n), T] + [X[:, j] for j in mains]
        products = sorted(_supported_blocks(TX, _blocks(coded.source), base))
        A = np.column_stack(
            [np.ones(n), T] + [X[:, j] for j in mains] + [T * X[:, j] for j in products]
        )
        beta = _solve(A, y)
        self.b0, self.bT = float(beta[0]), float(beta[1])
        self.bW = np.zeros(p)
        self.bW[mains] = beta[2 : 2 + len(mains)]
        self.bTW = np.zeros(p)
        self.bTW[products] = beta[2 + len(mains) :]

    def at(self, t: float, xbar: np.ndarray) -> float:
        xbar = np.asarray(xbar)
        return self.b0 + t * self.bT + float(xbar @ self.bW) + t * float(xbar @ self.bTW)


def _finite(X: np.ndarray, what: str) -> None:
    if not np.isfinite(X).all():
        raise ValueError(f"{what} contains inf or nans")


def _is_text(s: pd.Series) -> bool:
    """A column is text to the fits when it is neither numbers nor booleans."""
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s))


def _covariates(frame: pd.DataFrame, names: Sequence[str]) -> _Coded:
    """``names`` over the rows of ``frame``, in name order, as the fits take them."""
    columns: List[Tuple[str, np.ndarray, bool]] = []
    for c in sorted(set(names)):
        s = frame[c]
        if _is_text(s):
            columns.append((c, s.astype(object).to_numpy(), True))
        else:
            values = s.to_numpy(dtype=float)
            _finite(values, "exog")
            columns.append((c, values, False))
    return _code(columns, len(frame))


@dataclass
class _Attribute:
    """The protected attribute as the fits take it: groups, two numbers, or a quantity."""

    kind: str  # "groups", "two" or "slope"
    labels: Optional[np.ndarray] = None
    T: Optional[np.ndarray] = None
    #: Two numbers only: the lower and the higher value.
    lo: float = 0.0
    hi: float = 1.0


def _attribute(s: pd.Series) -> Optional[_Attribute]:
    """None when the attribute holds one value (no contrast)."""
    if _is_text(s):
        labels = s.astype(str).to_numpy()
        return _Attribute("groups", labels=labels) if len(set(labels)) >= 2 else None
    T = s.to_numpy(dtype=float)
    _finite(T, "exog")
    values = np.unique(T)
    if len(values) < 2:
        return None
    if len(values) == 2:
        lo, hi = float(values[0]), float(values[1])
        return _Attribute("two", labels=np.where(T == hi, "hi", "lo"), T=T, lo=lo, hi=hi)
    return _Attribute("slope", T=T)


@dataclass
class _Total:
    """The fitted total effect of one attribute on one outcome."""

    attribute: Optional[_Attribute]
    xbar: np.ndarray
    groups: Optional[_GroupFit] = None
    slope: Optional[_SlopeFit] = None

    def _at(self, value: object) -> float:
        a = self.attribute
        assert a is not None
        if a.kind == "groups":
            assert self.groups is not None
            g = str(value)
            if g not in self.groups.intercept:
                return float("nan")
            return self.groups.mean(g, self.xbar)
        t = float(value)  # type: ignore[arg-type]
        if a.kind == "two":
            assert self.groups is not None
            low = self.groups.mean("lo", self.xbar)
            high = self.groups.mean("hi", self.xbar)
            return low + (t - a.lo) / (a.hi - a.lo) * (high - low)
        assert self.slope is not None
        return self.slope.at(t, self.xbar)

    def effect(self, treatment_value: object, control_value: object) -> float:
        """The mean over the rows of the outcome at ``treatment_value`` minus at
        ``control_value``."""
        if self.attribute is None:
            return float("nan")
        return self._at(treatment_value) - self._at(control_value)

    def shared(self, treatment_value: object, control_value: object) -> Dict[str, List[str]]:
        """Per group of the contrast (its labels, "hi" and "lo" for two numbers): the
        covariates whose slope it takes from every group together and which move the
        contrast (none for an attribute of three numbers or more)."""
        a = self.attribute
        if self.groups is None or a is None:
            return {}
        g, r = ("hi", "lo") if a.kind == "two" else (str(treatment_value), str(control_value))
        if g not in self.groups.intercept or r not in self.groups.intercept:
            return {}
        return self.groups.shared(g, r, self.xbar)


def _total_thin(
    total: "_Total", treatment_value: object, control_value: object, limit: float = _MIN_SUPPORT
) -> List[Tuple[str, List[str], float]]:
    """See :meth:`_GroupFit.thin`, for a total effect (none for three numbers or more)."""
    a = total.attribute
    if total.groups is None or a is None:
        return []
    g, r = ("hi", "lo") if a.kind == "two" else (str(treatment_value), str(control_value))
    if g not in total.groups.intercept or r not in total.groups.intercept:
        return []
    return total.groups.thin(g, r, total.xbar, limit)


def _fit_total(frame: pd.DataFrame, t: str, y: str, names: Sequence[str]) -> _Total:
    """The total effect of ``t`` on ``y`` over the rows of ``frame``, holding ``names`` equal.

    A text attribute (or one of category dtype) is a set of groups: one fit per
    group. One that holds two numbers is two groups, and an effect is per step
    of one between them. One that holds three numbers or more is a quantity (see
    :class:`_SlopeFit`). A covariate that is not a finite number in some row
    makes the fit refuse ("exog contains inf or nans"); an outcome that is not
    finite gives a total effect that is not finite.
    """
    covariates = [c for c in names if c in frame.columns and c not in (t, y)]
    coded = _covariates(frame, covariates)
    Y = pd.to_numeric(frame[y], errors="coerce").to_numpy(dtype=float)
    attribute = _attribute(frame[t])
    total = _Total(attribute=attribute, xbar=coded.mean)
    if attribute is None:
        return total
    if attribute.kind == "slope":
        assert attribute.T is not None
        total.slope = _SlopeFit(attribute.T, coded, Y)
    else:
        total.groups = _GroupFit(attribute.labels, coded, Y)  # type: ignore[arg-type]
    return total


@dataclass
class _Direct:
    """The fitted direct effect of one attribute on one outcome: the mediator at the
    value it takes in the reference group (in the lower value, for two numbers), or,
    for three numbers or more, at the value each row holds."""

    attribute: _Attribute
    #: The fit of the outcome on the mediator's columns and the covariates.
    outcome: Any
    #: One fit of each of the mediator's columns on the covariates.
    mediator: List[Any]
    w_mean: np.ndarray
    n_mediator: int
    #: The mediator's columns' means over the rows.
    m_mean: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def effect(self, g: object, r: object) -> float:
        """The direct effect of ``g`` against ``r``: the mean over the rows of the outcome
        with the attribute at ``g`` and the mediator at what it would be at ``r``, minus
        the same with the attribute at ``r``."""
        a = self.attribute
        if a.kind == "slope":
            # For an attribute of three numbers or more, the change in the outcome for one
            # step up, averaged over the rows, with the mediator at the value each row holds:
            # the same average step as the total effect, inside the data. With the outcome
            # linear in the attribute given the mediator, that is the step at the mediator's
            # mean. It was the step from 0 to 1 with the mediator at its value at 0, outside
            # the data for an age, while the total effect is the average step, so the
            # indirect effect mixed the two (an age with an interaction of the attribute and
            # the mediator: a share mediated of 0.665 where the truth is 0.495).
            assert isinstance(self.outcome, _SlopeFit)
            t1, t0 = float(g), float(r)  # type: ignore[arg-type]
            x = np.concatenate([self.m_mean, self.w_mean])
            return self.outcome.at(t1, x) - self.outcome.at(t0, x)
        assert isinstance(self.outcome, _GroupFit)
        if a.kind == "two":
            t1, t0 = float(g), float(r)  # type: ignore[arg-type]
            # Per step of one: the direct effect from the lower value to the higher one,
            # the mediator at its mean among the rows of the lower value.
            return (t1 - t0) / (a.hi - a.lo) * self._groups("hi", "lo")
        return self._groups(str(g), str(r))

    def unknown(self, g: object, r: object) -> List[str]:
        """The covariates at whose values elsewhere the rows of ``r`` do not show the
        mediator, when that leaves the direct effect of ``g`` against ``r`` undetermined
        (empty when it is determined)."""
        if not isinstance(self.outcome, _GroupFit):
            return []
        r = "lo" if self.attribute.kind == "two" else str(r)
        names: Set[str] = set()
        for f in self.mediator:
            assert isinstance(f, _GroupFit)
            if r in f.intercept:
                names |= set(f.unknown_at(r, self.w_mean))
        return sorted(names)

    def shared(self, g: object, r: object, y: str, m: str) -> List[Tuple[str, str, List[str]]]:
        """(group, variable, covariates) for each slope taken from every group together
        that moves the direct effect of ``g`` against ``r``: on the outcome ``y`` in the
        outcome fits, and on the mediator ``m`` in the reference's mediator fits."""
        a = self.attribute
        if not isinstance(self.outcome, _GroupFit):
            return []
        if a.kind == "two":
            g, r = "hi", "lo"
        g, r = str(g), str(r)
        fit = self.outcome
        if g not in fit.intercept or r not in fit.intercept:
            return []
        m_r = np.array([f.mean(r, self.w_mean) for f in self.mediator])
        x = np.concatenate([m_r, self.w_mean])
        out = [(who, y, names) for who, names in fit.shared(g, r, x).items()]
        on_m: List[str] = []
        for k, f in enumerate(self.mediator):
            assert isinstance(f, _GroupFit)
            weight = float(fit.slopes[g][k] - fit.slopes[r][k])
            moves = weight * f.sensitivity(r, self.w_mean)
            on_m += _moved(f, r, r, self.w_mean, moves).get(r, [])
        if on_m:
            out.append((r, m, sorted(set(on_m))))
        return out

    def thin(
        self, g: object, r: object, limit: float = _MIN_SUPPORT
    ) -> List[Tuple[str, str, List[str], float]]:
        """(group, variable, covariates, rows) for the slopes taken from every group that
        give the direct effect of ``g`` against ``r`` the information of fewer than
        ``limit`` rows (see :func:`_thin`): in the outcome fits, and in the
        reference's mediator fits, whose mean over the rows the direct effect needs
        wherever the mediator acts differently in the two groups (read in the mediator's
        units, as its intercept is)."""
        if not isinstance(self.outcome, _GroupFit):
            return []
        if self.attribute.kind == "two":
            g, r = "hi", "lo"
        g, r = str(g), str(r)
        fit = self.outcome
        if g not in fit.intercept or r not in fit.intercept:
            return []
        m_r = np.array([f.mean(r, self.w_mean) for f in self.mediator])
        x = np.concatenate([m_r, self.w_mean])
        out = [(who, "y", names, k) for who, names, k in fit.thin(g, r, x, limit)]
        for k, f in enumerate(self.mediator):
            assert isinstance(f, _GroupFit)
            weight = float(fit.slopes[g][k] - fit.slopes[r][k])
            sens = f.sensitivity(r, self.w_mean)
            for who, names, rows in _thin(f, (r,), weight * sens, sens, limit):
                out.append((who, "m", names, rows))
        return out

    def _groups(self, g: str, r: str) -> float:
        assert isinstance(self.outcome, _GroupFit)
        if g not in self.outcome.intercept or r not in self.outcome.intercept:
            return float("nan")
        m_r = np.array([fit.mean(r, self.w_mean) for fit in self.mediator])
        x = np.concatenate([m_r, self.w_mean])
        return self.outcome.mean(g, x) - self.outcome.mean(r, x)


def _fit_direct(
    attribute_values: pd.Series,
    mediator: Tuple[str, np.ndarray, bool],
    covariates: Sequence[Tuple[str, np.ndarray, bool]],
    y: np.ndarray,
) -> Optional[_Direct]:
    """The direct effect's fits (VanderWeele's regression approach with an interaction
    of the attribute and the mediator, one fit per group).

    The outcome is fitted on the mediator and the covariates within each group,
    so the mediator's effect may differ between groups; each of the mediator's
    columns is fitted on the covariates within each group. The direct effect of
    ``g`` against ``r`` is then ``g``'s outcome fit minus ``r``'s, both at the
    covariates' means and at the mediator's mean in ``r``. With the same
    mediator effect in every group it is the difference of the two fits alone.
    """
    attribute = _attribute(attribute_values)
    if attribute is None:
        return None
    n = len(y)
    _finite(y, "endog")
    m_coded = _code([mediator], n)
    w_coded = _code(list(covariates), n)
    for coded in (m_coded, w_coded):
        _finite(coded.X, "exog")
    both = _Coded(X=np.column_stack([m_coded.X, w_coded.X]), source=m_coded.source + w_coded.source)
    q = m_coded.X.shape[1]
    out = _Direct(
        attribute=attribute,
        outcome=None,
        mediator=[],
        w_mean=w_coded.mean,
        n_mediator=q,
        m_mean=m_coded.mean,
    )
    if attribute.kind == "slope":
        assert attribute.T is not None
        out.outcome = _SlopeFit(attribute.T, both, y)
        return out
    labels = attribute.labels
    outcome = _GroupFit(labels, both, y)  # type: ignore[arg-type]
    fits = [_GroupFit(labels, w_coded, m_coded.X[:, k]) for k in range(q)]  # type: ignore[arg-type]
    out.outcome, out.mediator = outcome, fits
    return out
