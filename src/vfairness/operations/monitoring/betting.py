"""Anytime-valid monitoring of group gaps by betting, with e-BH across groups (G-07).

A monitor that looks at a fairness gap again and again (every batch, every
day, every re-check) cannot use a fixed-sample test at each look: the chance
that at least one look rejects grows with the number of looks, towards
certainty. A Wald SPRT avoids that only for the alternative it was built for.
:func:`betting_fairness_audit` uses a test that stays valid under continuous
monitoring whatever the alternative and whenever the monitor stops.

THE METHOD (Chugg, Cortes-Gomez, Ramdas et al., "Auditing fairness by betting",
NeurIPS 2023; Waudby-Smith and Ramdas, JRSS B 2024; Ramdas et al., Stat. Sci.
2023), reimplemented from the papers:

1. Each row is one decision, in the order it arrived. Its value ``y`` is 1 when
   the decision was favourable (``metric="selection_rate"``) or when the model
   was wrong (``metric="error_rate"``), else 0.
2. For each group ``g`` and its reference group ``r``, observations are paired
   as they arrive: a pair is formed as soon as both sides hold an unpaired
   observation, from the LATEST observation of each side; earlier unpaired
   observations of the more frequent side are skipped. The pairing depends on
   the group labels only, never on an outcome, and keeps the two members of a
   pair close in time. Each pair gives ``z = y_g - y_r`` in [-1, 1], whose mean
   is the gap ``Delta = rate_g - rate_r``.
3. A bettor starts with wealth 1 and stakes a fraction ``lambda_t`` on each
   pair, chosen from the past pairs only by online Newton steps (Cutkosky and
   Orabona 2018, as in Chugg et al.): ``W_t = prod (1 + lambda_i (z_i - m))``.
   If the true gap is ``m`` the wealth is a nonnegative martingale, so by
   Ville's inequality it ever reaches ``1 / alpha`` with probability at most
   ``alpha``, over the WHOLE stream, however often it is looked at.
4. The e-value of "no gap" is the wealth at ``m = 0``; it rejects once it
   reaches ``1 / alpha``. The confidence sequence keeps every ``m`` on a grid
   whose wealth has never reached ``1 / alpha`` (the running intersection);
   it covers the true gap at every time at once with probability at least
   ``1 - alpha``. The two agree: the gap is shown exactly when 0 leaves the
   sequence.
5. Across groups (and declared intersections) the e-values go into e-BH (Wang
   and Ramdas, JRSS B 2022), which controls the false discovery rate under any
   dependence between them. Applied to e-processes it holds at any stopping
   time; the alarm is the first time e-BH rejects anything, and the groups
   named are those it rejects then.

WHAT THE GUARANTEE NEEDS. Within a group, outcomes are independent given the
order in which the groups arrived, and under "no gap" a group's mean equals the
reference's mean at the times their observations are paired. A rate that
drifts for everyone together keeps the guarantee as far as the paired
observations are close in time, which is why the latest observations are
paired. A selection of rows that depends on the outcomes (for example only
appealed decisions) breaks it.

The state of every bettor is returned (``state``) and can be passed back with
``resume=`` to continue the same e-processes on the next batch, so a
re-check months later is one more look at the same test, not a new test.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ...exceptions import ConfigurationError

STATE_SCHEMA = "vfairness.betting-monitor-state/1"

# Online Newton step constant from Cutkosky and Orabona (2018), used by
# Chugg et al. (2023): lambda_{t+1} = clip(lambda_t + c * g_t / A_t).
_ONS_STEP = 2.0 / (2.0 - math.log(3.0))
# The bet is kept within this fraction of the largest stake that cannot ruin
# the bettor, as in Chugg et al. (their lambda in [-1/2, 1/2] for m = 0).
_BET_CAP = 0.5

LIMITS = [
    "A gap shown here is a gap in the stream as observed: it says nothing about why the "
    "rates differ, and a gap that is not shown is not evidence that the rates are equal.",
    "The guarantee needs outcomes that are independent given the order in which groups "
    "arrived, and, under no gap, equal means at the times paired observations arrived; "
    "rows selected because of their outcome break it.",
    "Observations of the more frequent group that arrive while no partner is waiting are "
    "skipped, so the test spends the smaller group's rows; its power follows the number of "
    "pairs, not the number of rows.",
    "The confidence sequence is read on a grid of step 0.005 and widened by half a step; "
    "it is time-uniform, so it is wider than a fixed-sample interval at the same row count.",
]


def _ebh(log_e: np.ndarray, alpha: float) -> np.ndarray:
    """e-BH (Wang and Ramdas 2022) on one vector of log e-values; a boolean mask.

    Reject the k largest e-values, k the largest index with
    ``e_(k) >= K / (alpha * k)``.
    """
    k_total = len(log_e)
    order = np.argsort(-log_e, kind="stable")
    ranks = np.arange(1, k_total + 1)
    ok = log_e[order] >= np.log(k_total / (alpha * ranks))
    out = np.zeros(k_total, dtype=bool)
    if ok.any():
        k = int(np.max(np.nonzero(ok)[0])) + 1
        out[order[:k]] = True
    return out


class _Bettor:
    """Online-Newton-step bettors on a grid of candidate gaps m, run together."""

    def __init__(self, grid: np.ndarray, log_threshold: float) -> None:
        self.grid = grid
        self.log_threshold = log_threshold
        self.lo = -_BET_CAP / (1.0 - grid)
        self.hi = _BET_CAP / (1.0 + grid)
        self.lam = np.zeros_like(grid)
        self.a = np.ones_like(grid)
        self.log_w = np.zeros_like(grid)
        self.excluded = np.zeros(grid.shape, dtype=bool)
        self.zero = int(np.argmin(np.abs(grid)))
        self.n_pairs = 0
        self.sum_z = 0.0
        self.g_slot: Optional[float] = None
        self.r_slot: Optional[float] = None

    def bet(self, z: float) -> None:
        g = z - self.grid
        step = self.lam * g
        self.log_w += np.log1p(step)
        grad = g / (1.0 + step)
        self.a += grad * grad
        self.lam = np.clip(self.lam + _ONS_STEP * grad / self.a, self.lo, self.hi)
        self.excluded |= self.log_w >= self.log_threshold
        self.n_pairs += 1
        self.sum_z += z

    def log_e0(self) -> float:
        return float(self.log_w[self.zero])

    def interval(self) -> Tuple[Optional[float], Optional[float]]:
        kept = self.grid[~self.excluded]
        if kept.size == 0:
            return None, None
        half = 0.5 * float(self.grid[1] - self.grid[0])
        lo = max(-1.0, float(kept.min()) - half)
        hi = min(1.0, float(kept.max()) + half)
        return round(lo, 6), round(hi, 6)

    def to_state(self) -> Dict[str, Any]:
        return {
            "lam": self.lam.tolist(),
            "a": self.a.tolist(),
            "log_w": self.log_w.tolist(),
            "excluded": self.excluded.astype(int).tolist(),
            "n_pairs": self.n_pairs,
            "sum_z": self.sum_z,
            "g_slot": self.g_slot,
            "r_slot": self.r_slot,
        }

    def load(self, st: Mapping[str, Any]) -> None:
        g = len(self.grid)
        for key in ("lam", "a", "log_w", "excluded"):
            if len(st[key]) != g:
                raise ValueError(f"state field {key} has {len(st[key])} entries, expected {g}")
        self.lam = np.asarray(st["lam"], dtype=float)
        self.a = np.asarray(st["a"], dtype=float)
        self.log_w = np.asarray(st["log_w"], dtype=float)
        self.excluded = np.asarray(st["excluded"], dtype=bool)
        self.n_pairs = int(st["n_pairs"])
        self.sum_z = float(st["sum_z"])
        self.g_slot = None if st["g_slot"] is None else float(st["g_slot"])
        self.r_slot = None if st["r_slot"] is None else float(st["r_slot"])


def _grid(step: float) -> np.ndarray:
    k = int(round(1.0 / step))
    return np.arange(-(k - 1), k) * step


def _label(v: Any) -> str:
    return str(getattr(v, "item", lambda: v)())


def _cell_labels(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    out = None
    for c in cols:
        part = c + "=" + df[c].map(_label)
        part = part.where(df[c].notna(), None)
        out = part if out is None else (out + " + " + part).where(out.notna() & part.notna(), None)
    assert out is not None
    return out


def _families(
    df: pd.DataFrame,
    group: Union[str, Sequence[str]],
    declared_intersections: Optional[Sequence[Union[str, Sequence[str]]]],
) -> List[Tuple[str, pd.Series]]:
    attrs = [group] if isinstance(group, str) else list(group)
    if not attrs:
        raise ConfigurationError("betting_fairness_audit: name at least one group column")
    fams: List[Tuple[str, pd.Series]] = []
    for a in attrs:
        if a not in df.columns:
            raise ConfigurationError(f"betting_fairness_audit: {a!r} is not a column of the stream")
        fams.append((str(a), df[a].map(_label).where(df[a].notna(), None)))
    for inter in declared_intersections or []:
        cols = [c.strip() for c in inter.split("+")] if isinstance(inter, str) else list(inter)
        if len(cols) < 2:
            raise ConfigurationError(
                f"betting_fairness_audit: a declared intersection names two or more columns, "
                f"got {inter!r}"
            )
        for c in cols:
            if c not in df.columns:
                raise ConfigurationError(
                    f"betting_fairness_audit: {c!r} (in a declared intersection) is not a column"
                )
        fams.append((" + ".join(cols), _cell_labels(df, cols)))
    return fams


def _outcome(
    df: pd.DataFrame,
    metric: str,
    decision: Optional[str],
    label: Optional[str],
    prediction: Optional[str],
    favourable_value: Any,
) -> Tuple[Optional[np.ndarray], Dict[str, Any], Optional[str]]:
    """y per row (nan where it cannot be read), what it means, or a refusal reason."""
    from ..._favourable import normalise_label, resolve_favourable_label

    if metric == "selection_rate":
        if decision is None:
            raise ConfigurationError(
                "betting_fairness_audit: metric='selection_rate' needs decision=<column>"
            )
        if decision not in df.columns:
            raise ConfigurationError(
                f"betting_fairness_audit: {decision!r} is not a column of the stream"
            )
        col = df[decision]
        labels = list(pd.unique(col.dropna()))
        info: Dict[str, Any] = {"column": str(decision), "harm_direction": "lower"}
        if len(labels) > 2:
            return (
                None,
                info,
                (
                    f"the decision column {decision!r} holds {len(labels)} values; a selection "
                    f"rate needs two"
                ),
            )
        fav, basis, reason = resolve_favourable_label(
            labels,
            str(decision),
            None if favourable_value is None else {str(decision): favourable_value},
            # This function's parameter, so the refusal names a keyword it takes.
            declare_with="favourable_value=<the favourable label>",
        )
        if fav is None:
            return None, info, reason or "the favourable decision could not be determined"
        info["favourable_value"] = _label(fav)
        info["direction_basis"] = basis
        y = np.where(col.isna(), np.nan, (col == fav).astype(float))
        return y.astype(float), info, None
    if metric == "error_rate":
        if label is None or prediction is None:
            raise ConfigurationError(
                "betting_fairness_audit: metric='error_rate' needs label=<column> and "
                "prediction=<column>"
            )
        for c in (label, prediction):
            if c not in df.columns:
                raise ConfigurationError(f"betting_fairness_audit: {c!r} is not a column")
        lab, pred = df[label], df[prediction]
        miss = lab.isna() | pred.isna()
        y = np.where(
            miss, np.nan, (lab.map(normalise_label) != pred.map(normalise_label)).astype(float)
        )
        info = {
            "label_column": str(label),
            "prediction_column": str(prediction),
            "harm_direction": "higher",
        }
        return y.astype(float), info, None
    raise ConfigurationError(
        f"betting_fairness_audit: metric={metric!r}; use 'selection_rate' or 'error_rate'"
    )


def _reference_for(
    fam: str, labels: pd.Series, reference: Any, n_families: int
) -> Tuple[Optional[str], str, Optional[str]]:
    counts = labels.value_counts()
    want = None
    if isinstance(reference, Mapping):
        want = reference.get(fam)
    elif reference is not None and n_families == 1:
        want = reference
    if want is not None:
        if isinstance(want, Mapping):
            want = " + ".join(f"{k}={_label(v)}" for k, v in want.items())
        want = _label(want)
        if want not in counts.index:
            return None, "declared", f"the reference group {want!r} has no row in {fam!r}"
        return want, "declared", None
    if counts.empty:
        return None, "", f"{fam!r} has no recorded value"
    top = counts[counts == counts.max()].index
    return str(sorted(top)[0]), "most rows (group labels only, never outcomes)", None


def betting_fairness_audit(
    stream: pd.DataFrame,
    group: Union[str, Sequence[str]],
    *,
    metric: str = "selection_rate",
    reference: Any = None,
    alpha: float = 0.05,
    decision: Optional[str] = None,
    label: Optional[str] = None,
    prediction: Optional[str] = None,
    favourable_value: Any = None,
    time: Optional[str] = None,
    declared_intersections: Optional[Sequence[Union[str, Sequence[str]]]] = None,
    n_checkpoints: int = 50,
    grid_step: float = 0.005,
    resume: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Anytime-valid test of each group's gap to its reference, with e-BH across groups.

    Args:
        stream: one row per decision, in arrival order (or ordered by ``time``).
        group: the protected attribute column, or a list of them; every group
            of every attribute is compared with that attribute's reference.
        metric: ``"selection_rate"`` (needs ``decision``) or ``"error_rate"``
            (needs ``label`` and ``prediction``; rows without a label are
            skipped).
        reference: the reference group: a value (one attribute) or
            ``{attribute: value}``; for an intersection the key is
            ``"a + b"`` and the value ``"a=x + b=y"`` or ``{a: x, b: y}``.
            Default: the group with the most rows, chosen on group labels only.
        alpha: the level of every per-group test, of the confidence sequences
            (``1 - alpha`` coverage) and of e-BH's false discovery rate.
        decision: the decision column (selection rate).
        label, prediction: the label and model columns (error rate).
        favourable_value: the favourable decision; undeclared, a recognised
            label (1, "approved") is assumed and ``direction_basis`` says so.
        time: a column to order the rows by (stable sort); positions refer to
            the ordered stream.
        declared_intersections: column lists (or ``"a + b"`` strings) whose
            cells are compared with a reference cell in the same family.
        n_checkpoints: points of the trajectory returned per comparison.
        grid_step: step of the grid the confidence sequence is read on.
        resume: the ``state`` of an earlier call on the previous rows of the
            same stream: the bettors continue where they stopped, so the
            guarantee covers both batches together.

    Returns:
        A dict with ``status`` (``measured`` or ``could_not_check`` with
        ``reason``), ``metric``, ``alpha``, ``favourable_value`` and
        ``direction_basis`` (selection rate), ``n_rows``, ``n_rows_used``,
        ``rows_before`` (rows of resumed batches), ``comparisons`` (per group:
        ``family``, ``group``, ``reference_group``, ``reference_basis``,
        ``n_group``, ``n_reference``, ``rate_group``, ``rate_reference`` (this
        batch), ``n_pairs``, ``gap_estimate`` (mean of the paired
        differences), ``e_value``, ``log_e_value``, ``crossed`` (its own
        e-value reached 1 / alpha at some time), ``first_crossing``
        (position and time), ``confidence_sequence`` {lower, upper, level,
        time_uniform}, ``direction`` (lower, higher or not_shown),
        ``ebh_rejected``, ``state`` (gap_shown or not_shown), ``trajectory``
        [{position, n_pairs, e_value, lower, upper}], ``plain``), ``ebh``
        {alpha, family_size, alarm, alarm_position, alarm_time,
        rejected_at_alarm, rejected_at_end}, ``uncompared_families``
        [{family, reason}] (families e-BH did not cover, also named in the
        statement), ``state`` (for ``resume=``), ``method``, ``assumption``,
        ``statement`` and ``limits``. A ``could_not_check`` result carries no
        ``ebh`` block: there is no alarm flag over zero comparisons.

        Only ``ebh.rejected_at_alarm`` is the multiplicity-controlled
        finding: the false discovery rate of the groups named at the first
        alarm is at most ``alpha``, however long the stream was watched.
        ``rejected_at_end`` is valid on its own when the end of the stream
        was fixed before looking; reporting the union of the two is not.
    """
    if not isinstance(stream, pd.DataFrame):
        raise ConfigurationError("betting_fairness_audit: stream must be a pandas DataFrame")
    if not (0.0 < float(alpha) < 1.0):
        raise ConfigurationError("betting_fairness_audit: alpha lies in (0, 1)")
    if not (0.0 < float(grid_step) <= 0.05) or abs(round(1.0 / grid_step) * grid_step - 1) > 1e-9:
        raise ConfigurationError(
            "betting_fairness_audit: grid_step lies in (0, 0.05] and divides 1 (for example 0.005)"
        )
    if isinstance(n_checkpoints, bool) or not isinstance(n_checkpoints, int) or n_checkpoints < 1:
        raise ConfigurationError("betting_fairness_audit: n_checkpoints is a positive integer")
    alpha = float(alpha)
    df = stream
    if time is not None:
        if time not in df.columns:
            raise ConfigurationError(f"betting_fairness_audit: {time!r} is not a column")
        df = df.sort_values(time, kind="stable")
    df = df.reset_index(drop=True)
    families = _families(df, group, declared_intersections)
    y, info, refusal = _outcome(df, metric, decision, label, prediction, favourable_value)
    base: Dict[str, Any] = {
        "test": "betting_fairness_audit",
        "method": (
            "pairwise betting martingale per group against its reference (online Newton step "
            "bets, Chugg et al. 2023), confidence sequence by the running intersection over a "
            "grid of gaps, e-BH across groups (Wang and Ramdas 2022)"
        ),
        "metric": metric,
        "alpha": alpha,
        **info,
        "n_rows": int(len(df)),
        "comparisons": [],
        "assumption": (
            "outcomes independent given the order in which groups arrived; under no gap, a "
            "group's mean equals its reference's at the times paired observations arrived"
        ),
        "limits": LIMITS,
    }

    def refuse(reason: str) -> Dict[str, Any]:
        return {**base, "status": "could_not_check", "reason": reason}

    if refusal is not None or y is None:
        return refuse(refusal or "the outcome could not be read")

    prior: Dict[Tuple[str, str], Any] = {}
    rows_before = 0
    if resume is not None:
        if not isinstance(resume, Mapping) or resume.get("schema") != STATE_SCHEMA:
            return refuse(f"resume= is not a {STATE_SCHEMA} state")
        same = (
            resume.get("metric") == metric
            and math.isclose(float(resume.get("alpha", -1)), alpha)
            and math.isclose(float(resume.get("grid_step", -1)), float(grid_step))
            and resume.get("favourable_value") == info.get("favourable_value")
        )
        if not same:
            return refuse(
                "resume= was produced with another metric, alpha, grid step or favourable "
                "value; continuing it would mix two tests"
            )
        prior = {
            (c["family"], c["group"]): c for c in resume.get("comparisons", []) if "family" in c
        }
        rows_before = int(resume.get("rows_seen", 0))
    base["rows_before"] = rows_before

    grid = _grid(float(grid_step))
    log_thr = math.log(1.0 / alpha)
    finite = np.isfinite(y)
    base["n_rows_used"] = int(finite.sum())

    comps: List[Dict[str, Any]] = []
    bettors: List[_Bettor] = []
    # (position, comparison index, log e0, lower, upper) after every pair
    events: List[Tuple[int, int, float, Optional[float], Optional[float]]] = []
    for fam, labels in families:
        prior_refs = {g_: c["reference_group"] for (f_, g_), c in prior.items() if f_ == fam}
        declared = reference is not None
        ref, ref_basis, why = _reference_for(fam, labels[finite], reference, len(families))
        if prior_refs and not declared:
            # A resumed test keeps the reference it started with: choosing it again
            # on this batch could swap the comparison in the middle of a test.
            ref = next(iter(prior_refs.values()))
            ref_basis = next(
                (c["reference_basis"] for (f_, _g), c in prior.items() if f_ == fam), ref_basis
            )
            why = None
        if why is not None or ref is None:
            comps.append(
                {"family": fam, "status": "could_not_check", "reason": why or "no reference"}
            )
            continue
        if prior_refs and ref not in prior_refs.values():
            return refuse(
                f"resume= compared {fam!r} with {next(iter(prior_refs.values()))!r}; "
                f"this call names {ref!r}"
            )
        lab = labels.to_numpy(dtype=object)
        groups = sorted(
            {str(v) for v in lab[finite] if v is not None} | {g_ for (f_, g_) in prior if f_ == fam}
        )
        groups = [g_ for g_ in groups if g_ != ref]
        idx: Dict[str, int] = {}
        for g_ in groups:
            b = _Bettor(grid, log_thr)
            st = prior.get((fam, g_))
            if st is not None:
                try:
                    b.load(st["bettor"])
                except (KeyError, ValueError, TypeError) as exc:
                    return refuse(f"resume= state for {fam!r} / {g_!r} is unreadable ({exc})")
            idx[g_] = len(bettors)
            bettors.append(b)
            prev = (st or {}).get("first_crossing") or None
            comps.append(
                {
                    "family": fam,
                    "group": g_,
                    "reference_group": ref,
                    "reference_basis": ref_basis,
                    "_first": prev,
                    "_n_before": (int(st["n_group_total"]), int(st["n_reference_total"]))
                    if st
                    else (0, 0),
                }
            )
        for pos_ in np.nonzero(finite)[0]:
            pos = int(pos_)
            v = lab[pos]
            if v is None:
                continue
            val = float(y[pos])
            if v == ref:
                for b_i in idx.values():
                    b = bettors[b_i]
                    if b.g_slot is not None:
                        b.bet(b.g_slot - val)
                        b.g_slot = None
                        b.r_slot = None
                        events.append((int(pos), b_i, b.log_e0(), *b.interval()))
                    else:
                        b.r_slot = val
            elif v in idx:
                b_i = idx[v]
                b = bettors[b_i]
                if b.r_slot is not None:
                    b.bet(val - b.r_slot)
                    b.g_slot = None
                    b.r_slot = None
                    events.append((int(pos), b_i, b.log_e0(), *b.interval()))
                else:
                    b.g_slot = val

    events.sort(key=lambda e: (e[0], e[1]))
    n = len(df)
    marks = sorted(
        {int(round(k * (n - 1) / max(1, n_checkpoints - 1))) for k in range(n_checkpoints)}
    )
    first_cross: Dict[int, int] = {}
    ev_by_b: Dict[int, List[Tuple[int, float, Optional[float], Optional[float]]]] = {}
    for pos, b_i, le, lo_, hi_ in events:
        if b_i not in first_cross and le >= log_thr:
            first_cross[b_i] = pos
        ev_by_b.setdefault(b_i, []).append((pos, le, lo_, hi_))

    # e-BH at every event, in stream order: the alarm is the first time it
    # rejects anything (a stopping time, where e-BH's guarantee holds). Once a
    # resumed state carries an alarm, the stopping time has passed and stays.
    alarm_pos: Optional[int] = None
    rejected_alarm: List[int] = []
    prior_alarm = resume.get("alarm") if resume is not None else None
    start_log_e = np.zeros(len(bettors))
    start_bounds: List[Tuple[Optional[float], Optional[float]]] = [(-1.0, 1.0)] * len(bettors)
    for i, c in enumerate(c_ for c_ in comps if "group" in c_):
        st = prior.get((c["family"], c["group"]))
        if st is not None:
            tmp = _Bettor(grid, log_thr)
            tmp.load(st["bettor"])
            start_log_e[i] = tmp.log_e0()
            start_bounds[i] = tmp.interval()
    rejected_end: List[int] = []
    if bettors:
        if prior_alarm is None:
            cur = start_log_e.copy()
            for pos, b_i, le, _lo, _hi in events:
                cur[b_i] = le
                rej = _ebh(cur, alpha)
                if rej.any():
                    alarm_pos = pos
                    rejected_alarm = list(np.nonzero(rej)[0])
                    break
        final = np.array([b.log_e0() for b in bettors])
        rejected_end = list(np.nonzero(_ebh(final, alpha))[0])

    out_comps: List[Dict[str, Any]] = []
    gi = 0
    tvals = df[time].tolist() if time is not None else None
    rejected_alarm_keys = set()
    for c in comps:
        if "group" not in c:
            out_comps.append(c)
            continue
        b = bettors[gi]
        fam, g_, ref = c["family"], c["group"], c["reference_group"]
        labels = dict(families)[fam]
        in_g = (labels == g_).to_numpy() & finite
        in_r = (labels == ref).to_numpy() & finite
        lo, hi = b.interval()
        e_log = b.log_e0()
        first = c["_first"]
        if first is None and gi in first_cross:
            p = first_cross[gi]
            first = {
                "position": rows_before + p,
                "time": None if tvals is None else _label(tvals[p]),
            }
        crossed = first is not None
        ebh_rej = gi in rejected_alarm
        if ebh_rej:
            rejected_alarm_keys.add((fam, g_))
        empty = lo is None
        if empty:
            # Every candidate gap, the true one included, reached 1/alpha: this
            # happens with probability at most alpha when the assumption holds.
            direction = "lower" if b.sum_z < 0 else "higher" if b.sum_z > 0 else "not_shown"
        elif lo is not None and lo > 0:
            direction = "higher"
        elif hi is not None and hi < 0:
            direction = "lower"
        else:
            direction = "not_shown"
        evs = ev_by_b.get(gi, [])
        n_pairs_before = b.n_pairs - len(evs)
        le_now = float(start_log_e[gi])
        lo_now, hi_now = start_bounds[gi]
        traj = []
        j = cnt = 0
        for mk in marks:
            while j < len(evs) and evs[j][0] <= mk:
                _p, le_now, lo_now, hi_now = evs[j]
                j += 1
                cnt += 1
            traj.append(
                {
                    "position": rows_before + mk,
                    "n_pairs": n_pairs_before + cnt,
                    "e_value": float(math.exp(min(le_now, 700.0))),
                    "lower": lo_now,
                    "upper": hi_now,
                }
            )
        n_g0, n_r0 = c["_n_before"]
        gap = b.sum_z / b.n_pairs if b.n_pairs else None
        rate_g = float(np.mean(y[in_g])) if in_g.any() else None
        rate_r = float(np.mean(y[in_r])) if in_r.any() else None
        state = "gap_shown" if ebh_rej else "not_shown"
        what = "favourable-decision rate" if metric == "selection_rate" else "error rate"
        if b.n_pairs == 0:
            plain = f"{g_} and {ref} formed no pair yet, so nothing is measured."
        elif empty:
            plain = (
                f"The confidence sequence for {g_} against {ref} became empty: no gap is "
                f"consistent with the stream. That happens with probability at most "
                f"{alpha:g} when outcomes are independent with a steady gap; otherwise the "
                f"stream breaks that assumption (for example a gap that changed over time)."
            )
        elif ebh_rej:
            side = "below" if direction == "lower" else "above"
            plain = (
                f"{g_}'s {what} is {side} {ref}'s: e-BH named it at the first alarm, with the "
                f"gap between {lo:+.3f} and {hi:+.3f} at every time at once "
                f"({100 * (1 - alpha):.0f}%)."
            )
        else:
            plain = (
                f"No gap shown between {g_} and {ref} after {b.n_pairs} pairs; the gap lies "
                f"between {lo:+.3f} and {hi:+.3f} ({100 * (1 - alpha):.0f}%, time-uniform). "
                f"This is not evidence that the rates are equal."
            )
        out_comps.append(
            {
                "family": fam,
                "group": g_,
                "reference_group": ref,
                "reference_basis": c["reference_basis"],
                "n_group": int(in_g.sum()),
                "n_reference": int(in_r.sum()),
                "n_group_total": n_g0 + int(in_g.sum()),
                "n_reference_total": n_r0 + int(in_r.sum()),
                "rate_group": rate_g,
                "rate_reference": rate_r,
                "n_pairs": b.n_pairs,
                "gap_estimate": gap,
                "e_value": float(math.exp(min(e_log, 700.0))),
                "log_e_value": e_log,
                "crossed": crossed,
                "first_crossing": first,
                "confidence_sequence": {
                    "lower": lo,
                    "upper": hi,
                    "level": 1.0 - alpha,
                    "time_uniform": True,
                    "empty": empty,
                },
                "direction": direction,
                "ebh_rejected": ebh_rej,
                "state": state,
                "trajectory": traj,
                "plain": plain,
            }
        )
        gi += 1

    measured = [c for c in out_comps if "group" in c]
    if prior_alarm is not None:
        alarm = dict(prior_alarm)
    elif alarm_pos is not None:
        alarm = {
            "position": rows_before + alarm_pos,
            "time": None if tvals is None else _label(tvals[alarm_pos]),
            "rejected": [
                {"family": f_, "group": g_}
                for (f_, g_) in [(m["family"], m["group"]) for m in measured]
                if (f_, g_) in rejected_alarm_keys
            ],
        }
    else:
        alarm = None
    if prior_alarm is not None:
        keys = {(r["family"], r["group"]) for r in prior_alarm.get("rejected", [])}
        for m in measured:
            m["ebh_rejected"] = (m["family"], m["group"]) in keys
            m["state"] = "gap_shown" if m["ebh_rejected"] else "not_shown"
    base["ebh"] = {
        "alpha": alpha,
        "family_size": len(measured),
        "alarm": alarm is not None,
        "alarm_position": None if alarm is None else alarm["position"],
        "alarm_time": None if alarm is None else alarm["time"],
        "rejected_at_alarm": [] if alarm is None else alarm["rejected"],
        "rejected_at_end": [
            {"family": measured[i]["family"], "group": measured[i]["group"]} for i in rejected_end
        ],
        "note": (
            "rejected_at_alarm is the finding: e-BH applied at the first time it rejects anything "
            "keeps the false discovery rate at alpha however long the stream was watched. "
            "rejected_at_end holds on its own only when the end was fixed before looking."
        ),
    }
    base["comparisons"] = out_comps
    base["state"] = {
        "schema": STATE_SCHEMA,
        "metric": metric,
        "alpha": alpha,
        "grid_step": float(grid_step),
        "favourable_value": info.get("favourable_value"),
        "rows_seen": rows_before + len(df),
        "alarm": alarm,
        "comparisons": [
            {
                "family": m["family"],
                "group": m["group"],
                "reference_group": m["reference_group"],
                "reference_basis": m["reference_basis"],
                "first_crossing": m["first_crossing"],
                "n_group_total": m["n_group_total"],
                "n_reference_total": m["n_reference_total"],
                "bettor": bettors[i].to_state(),
            }
            for i, m in enumerate(measured)
        ],
    }
    if not measured:
        # NO ALARM FLAG OVER ZERO COMPARISONS (P2-04 audit, 2026-11-29). The e-BH
        # block above is built before this refusal, so a stream holding only the
        # reference group came back could_not_check WITH ebh.alarm False and
        # family_size 0: an answer to "did anything alarm?" over nothing compared,
        # while the zero-row refusal carried no ebh key at all. Every refusal now
        # carries none. The state stays, so a resumed call keeps its row count.
        base.pop("ebh", None)
        return refuse(
            "no group had a reference to be compared with"
            + (": " + "; ".join(c["reason"] for c in out_comps) if out_comps else "")
        )
    # THE SCOPE OF THE VERDICT (P2-04 audit, 2026-11-29). A family whose reference
    # is missing is skipped above and e-BH runs over the others, so with
    # group=["g", "r"] and no row of r's reference the statement read "No alarm
    # ... e-BH rejected no comparison" while r was never compared; only a
    # comparisons entry said so. The skipped families are named here and in the
    # statement, as the tracker names its uncompared metrics.
    skipped = [
        {"family": c["family"], "reason": c.get("reason")} for c in out_comps if "group" not in c
    ]
    base["uncompared_families"] = skipped
    scope = (
        " Not compared, so nothing is said about "
        + ("it" if len(skipped) == 1 else "them")
        + ": "
        + "; ".join(f"{s['family']} ({s['reason']})" for s in skipped)
        + "."
        if skipped
        else ""
    )
    n_shown = len(base["ebh"]["rejected_at_alarm"])
    base["status"] = "measured"
    base["reason"] = None
    base["statement"] = (
        f"{n_shown} of {len(measured)} group comparison(s) named by e-BH at the first alarm "
        f"(false discovery rate at most {alpha:g}, valid under continuous monitoring)."
        if alarm is not None
        else f"No alarm over {rows_before + len(df)} rows: e-BH rejected none of the "
        f"{len(measured)} comparison(s) made at any time. This is not evidence that the "
        f"rates are equal."
    ) + scope
    return base
