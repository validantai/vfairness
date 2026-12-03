"""Subgroup search beyond attribute pairs, confirmed on held-out rows (G-01, G-02).

The disparity screen tests each protected attribute and each PAIR of protected
attributes with one omnibus test. A model can look fair on every predefined
group and still treat a structured subgroup badly (Kearns, Neel, Roth and Wu,
ICML 2018), and a subgroup can be described by ordinary features as well as by
protected attributes. :func:`scan_subgroups` searches conjunctions of feature
conditions ("region = south & tier = c & income in (20, 35]") to a set depth and
compares each with the rest of the data on one rate:

* ``selection``: the share of favourable decisions (lower is the harm);
* ``error``: the share of decisions that differ from the recorded label;
* ``fnr``: among rows whose label is favourable, the share decided
  unfavourably (deserving and refused);
* ``fpr``: among rows whose label is unfavourable, the share decided
  favourably.

For the three error rates higher is the harm.

THE SEARCH (G-01). A level-wise lattice over the conditions, as in SliceLine
(Sagadeeva and Boehm, SIGMOD 2021) and the Pulse error-cohort scan this
generalises: depth 1 is every level of every usable column (numeric columns cut
into quantile bands, ``protected_binning._quantile_bands``), and depth d + 1
extends a depth-d slice by one condition on a later column. A slice needs
``min_support`` rows. Each slice is scored by the one-sided two-proportion z
statistic of the slice against the rest, in the direction of harm. Pruning is
exact: support is anti-monotone, and the z statistic of ANY slice inside a slice
with ``n`` rows and ``h`` harmful rows is at most the larger of its value at
``max(min_support, h)`` rows all harmful and at the slice itself (the z statistic
with a fixed harmful count is decreasing and then increasing in the slice size,
so its maximum over an interval sits at an end), so a slice whose bound cannot
beat the current K-th best is not expanded.

THE CONTROL (G-02). A searched maximum is not a finding: testing it on the rows
it was found on turns noise into findings (Hamalainen and Webb, DMKD 2019).
Two routes:

* ``confirmation="split"`` (default): a seeded split stratified by the
  measured outcome and the protected attributes, drawn the way the platform's
  plan holdout is drawn (stratified systematic sampling, numpy's frozen legacy
  generator). The search runs on one part; the top ``top_k`` rules are tested
  ONCE on the other part against the rest with a one-sided Fisher exact test
  (a two-proportion test that is exact at any size), and Benjamini-Yekutieli
  controls the false discovery rate across those K tests, which overlap and can
  depend on each other in either direction. The rate, difference (with a
  Newcombe interval) and ratio are re-estimated on the held-out part, so the
  winner's curse of the search does not reach the reported effect.
* ``confirmation="max_permutation"``, for data too small to split: the
  measured indicator is permuted (within ``permutation_strata`` when given)
  and the whole search rerun; the null distribution of the maximum score gives
  one family-wise p-value for "some subgroup deviates" and a single-step
  adjusted p-value per rule (Westfall and Young 1993). The effect is then
  estimated on the rows the rule was found on, and the reported effect of the
  top rule is biased upward; the result says so.
* ``confirmation="none"``: exploration only. Every slice is returned with its
  counts and stage ``discovered``; nothing is a finding.

Declared subgroups (``declared``) skip the search: each cell is tested on all
rows as a confirmatory comparison, with Benjamini-Yekutieli across the declared
cells and joint intervals over each declared cross from
``simultaneous_disparity_bounds``.

Every subgroup carries a role (``declared`` or ``discovered``) and a stage
(``discovered``, ``confirmed`` or ``not_confirmed``); only ``confirmed`` ones
are findings. A rule that is not confirmed is not shown to be fair: it was not
shown to deviate at the held-out size.

References:
    - Kearns, M., Neel, S., Roth, A., & Wu, Z. S. (2018). Preventing fairness
      gerrymandering. ICML.
    - Sagadeeva, S., & Boehm, M. (2021). SliceLine: Fast, linear-algebra-based
      slice finding for ML model debugging. SIGMOD.
    - Hamalainen, W., & Webb, G. I. (2019). A tutorial on statistically sound
      pattern discovery. Data Mining and Knowledge Discovery 33:325-377.
    - Benjamini, Y., & Yekutieli, D. (2001). The control of the false discovery
      rate in multiple testing under dependency. Annals of Statistics 29.
    - Westfall, P. H., & Young, S. S. (1993). Resampling-Based Multiple
      Testing. Wiley.
    - Zhang, Z., & Neill, D. B. (2016). Identifying significant predictive bias
      in classifiers. arXiv:1611.08292.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from vfairness._json_boundary import _json_boundary
from vfairness.exceptions import ConfigurationError

from .model_error import (
    MEASURED_IN_DECISIONS,
    MEASURED_IN_LABELS,
    STATUS_COULD_NOT_CHECK,
    STATUS_MEASURED,
)
from .model_error import _coded as _coded_outcome

#: The rates a scan can read, and the direction in which each one harms.
SUBGROUP_RATES: Dict[str, str] = {
    "selection": "lower",
    "error": "higher",
    "fnr": "higher",
    "fpr": "higher",
}

#: The confirmation routes of G-02.
CONFIRMATION_MODES = ("split", "max_permutation", "none")

#: Stages a subgroup passes through. Only "confirmed" is a finding.
STAGE_DISCOVERED = "discovered"
STAGE_CONFIRMED = "confirmed"
STAGE_NOT_CONFIRMED = "not_confirmed"

ROLE_DECLARED = "declared"
ROLE_DISCOVERED = "discovered"

#: The split's method name, echoed beside its seed and row hash.
SPLIT_METHOD = "stratified_systematic"

_MISSING_LEVEL = "missing"


@dataclass
class SubgroupFinding:
    """One subgroup (a conjunction of conditions) compared with the rest.

    Attributes:
        rule: The conditions in words, ``"region=south & tier=c"``.
        predicates: One dict per condition: ``column``, ``value`` and ``kind``
            (``level`` for a value of the column, ``band`` for a quantile band
            of a numeric column).
        depth: How many conditions.
        role: ``declared`` (named before the run) or ``discovered`` (found by
            the search).
        stage: ``discovered`` (found, not tested on held-out rows),
            ``confirmed`` (deviates after the false discovery rate control) or
            ``not_confirmed``.
        rate_kind: ``selection``, ``error``, ``fnr`` or ``fpr``.
        n, n_rest: Rows the rate is read on, in the subgroup and in the rest.
        events, events_rest: Rows counted by the rate (favourable decisions
            for ``selection``, errors for the others).
        rate, rate_rest: ``events / n`` and ``events_rest / n_rest``.
        difference: ``rate - rate_rest``.
        difference_ci: Newcombe hybrid score interval of the difference.
        ratio: ``rate / rate_rest``; None when the rest's rate is 0.
        pvalue: One-sided p-value in the direction of harm (Fisher exact on
            the held-out or all rows; single-step permutation for
            ``max_permutation``); None when no test ran.
        adjusted_pvalue: After the family's control.
        correction: The control applied.
        family_size: How many tests the control covered.
        estimated_on: Which rows the rate and difference come from:
            ``held_out_rows``, ``all_rows`` or ``search_rows``.
        search: The slice on the search rows: ``n``, ``rate``, ``rate_rest``
            and ``score`` (the z statistic); None for a declared subgroup.
        protected_columns: The protected attributes among the conditions.
        reason: Why no test ran, when none did.
    """

    rule: str
    predicates: List[Dict[str, Any]]
    depth: int
    role: str
    stage: str
    rate_kind: str
    n: int
    n_rest: int
    events: int
    events_rest: int
    rate: Optional[float]
    rate_rest: Optional[float]
    difference: Optional[float] = None
    difference_ci: Optional[List[float]] = None
    ratio: Optional[float] = None
    pvalue: Optional[float] = None
    adjusted_pvalue: Optional[float] = None
    correction: Optional[str] = None
    family_size: Optional[int] = None
    estimated_on: str = "all_rows"
    search: Optional[Dict[str, Any]] = None
    protected_columns: List[str] = field(default_factory=list)
    reason: Optional[str] = None

    @_json_boundary
    def to_dict(self) -> Dict[str, Any]:
        """The record as plain JSON-ready data."""
        return asdict(self)


# --------------------------------------------------------------------- helpers


def _rows_sha256(positions: Sequence[int]) -> str:
    """SHA-256 of the sorted row positions, comma-joined (the plan holdout's hash)."""
    joined = ",".join(str(int(p)) for p in sorted(positions))
    return hashlib.sha256(joined.encode("ascii")).hexdigest()


def _select_holdout(strata: Sequence[str], fraction: float, seed: int) -> np.ndarray:
    """Held-out row positions by stratified systematic sampling.

    The rows are ordered by stratum and, inside a stratum, by a random key; a
    systematic grid with a random start takes every 1/fraction-th row of that
    order, so each stratum gets its proportional share within one row. numpy's
    legacy RandomState is used because its stream is frozen across versions:
    the same data, seed and fraction give the same rows on any engine. This is
    the draw the platform's evaluation-plan holdout makes.
    """
    n = len(strata)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    rs = np.random.RandomState(seed)
    tie = rs.random_sample(n)
    start = rs.random_sample()
    _, codes = np.unique(np.asarray(strata, dtype=object).astype(str), return_inverse=True)
    order = np.lexsort((tie, codes))
    j = np.arange(n, dtype=np.float64)
    take = (np.floor((j + 1.0 + start) * fraction) - np.floor((j + start) * fraction)) >= 1.0
    return np.sort(order[take]).astype(np.int64)


def _as_text(series: pd.Series) -> np.ndarray:
    """A column as strings, absent values as the level ``missing``."""
    return series.astype("string").fillna(_MISSING_LEVEL).to_numpy(dtype=object)


def _prepare_columns(
    df: pd.DataFrame, columns: Sequence[str], numeric_bins: int, max_levels: int
) -> Tuple[Dict[str, Tuple[np.ndarray, List[str], str]], List[Dict[str, str]]]:
    """Each usable column as (integer codes, level names, kind), and the skipped ones.

    Codes follow the order in which the levels first appear, so the search
    order is the data's own and repeatable.
    """
    from vfairness.preprocessing.protected_binning import _quantile_bands

    prepared: Dict[str, Tuple[np.ndarray, List[str], str]] = {}
    skipped: List[Dict[str, str]] = []
    for col in columns:
        s = df[col]
        kind = "level"
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if numeric and int(s.nunique(dropna=True)) > numeric_bins:
            banded = _quantile_bands(s, q=numeric_bins)
            if banded is None:
                skipped.append(
                    {"column": str(col), "reason": "numeric column that could not be banded"}
                )
                continue
            text = banded.to_numpy(dtype=object)
            kind = "band"
        else:
            text = _as_text(s)
        codes, uniques = pd.factorize(text, sort=False)
        n_levels = len(uniques)
        if n_levels < 2:
            skipped.append({"column": str(col), "reason": "fewer than two levels"})
            continue
        if n_levels > max_levels:
            skipped.append(
                {
                    "column": str(col),
                    "reason": (
                        f"{n_levels} levels, above max_levels={max_levels}; group or band it "
                        "first, or raise max_levels"
                    ),
                }
            )
            continue
        prepared[str(col)] = (codes.astype(np.int64), [str(u) for u in uniques], kind)
    return prepared, skipped


def _z_scores(h: np.ndarray, n: np.ndarray, total_h: float, total_n: float) -> np.ndarray:
    """One-sided two-proportion z of slices (h harmful of n) against the rest.

    The pooled-variance score statistic, rewritten so that it needs only the
    slice counts: z = (h - n P) sqrt(N) / sqrt(P (1 - P) n (N - n)), P = H / N.
    Positive values point toward harm.
    """
    p = total_h / total_n
    if not (0.0 < p < 1.0):
        # Every row has the same outcome: no slice deviates.
        return np.zeros(len(n), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (h - n * p) * math.sqrt(total_n) / np.sqrt(p * (1.0 - p) * n * (total_n - n))
    return np.where((n > 0) & (n < total_n), z, -np.inf)


def _subtree_bound(h: int, n: int, total_h: float, total_n: float, min_support: int) -> float:
    """The largest z any slice inside this one can reach (see the module text)."""
    if n < min_support:
        return -math.inf
    cands = {max(min_support, min(h, n)), n}
    best = -math.inf
    p = total_h / total_n
    for m in cands:
        if m <= 0 or m >= total_n:
            continue
        hh = min(h, m)
        z = (hh - m * p) * math.sqrt(total_n) / math.sqrt(p * (1.0 - p) * m * (total_n - m))
        best = max(best, z)
    return best


@dataclass
class _Slice:
    preds: Tuple[Tuple[int, int], ...]  # (column index, level code)
    rows: Optional[np.ndarray]
    n: int
    h: int
    score: float


def _search(
    codes: List[np.ndarray],
    harm: np.ndarray,
    *,
    max_depth: int,
    min_support: int,
    top_k: int,
    protected_idx: Sequence[int],
    require_protected: bool,
    exhaustive: bool,
    max_slices: int,
) -> Dict[str, Any]:
    """The level-wise lattice search on one set of rows.

    ``harm`` is the 0/1 indicator in the direction of harm on the rows the
    rate is defined on. Returns the candidates (top_k by score, or every slice
    when ``exhaustive``) and the search counts.
    """
    total_n = float(len(harm))
    total_h = float(harm.sum())
    out: Dict[str, Any] = {
        "candidates": [],
        "n_slices_evaluated": 0,
        "pruned_subtrees": 0,
        "truncated": False,
        "max_score": -math.inf,
        "degenerate": False,
    }
    if total_n < 2 or total_h <= 0 or total_h >= total_n:
        out["degenerate"] = True
        if not exhaustive:
            return out
    protected = set(protected_idx)
    last_protected = max(protected) if protected else -1
    kept: List[_Slice] = []  # candidates (exhaustive: every slice)

    def threshold() -> float:
        if exhaustive or len(kept) < top_k:
            return 0.0
        return kept[-1].score

    def offer(s: _Slice, parent_score: Optional[float]) -> None:
        if require_protected and not any(c in protected for c, _ in s.preds):
            return
        if not exhaustive:
            if not (s.score > 0.0):
                return
            # A refinement that does not deviate more than the slice it refines
            # adds a condition and no information.
            if parent_score is not None and not (s.score > parent_score):
                return
            if len(kept) >= top_k and s.score <= kept[-1].score:
                return
        kept.append(s)
        if not exhaustive:
            kept.sort(key=lambda x: -x.score)
            del kept[top_k:]

    frontier: List[_Slice] = []
    n_cols = len(codes)
    evaluated = 0
    # Depth 1.
    for ci in range(n_cols):
        c = codes[ci]
        n_lv = int(c.max()) + 1
        cnt = np.bincount(c, minlength=n_lv)
        hc = np.bincount(c, weights=harm, minlength=n_lv)
        z = _z_scores(hc, cnt.astype(float), total_h, total_n)
        for lv in range(n_lv):
            if cnt[lv] < min_support or cnt[lv] >= total_n:
                continue
            evaluated += 1
            s = _Slice(((ci, lv),), None, int(cnt[lv]), int(round(hc[lv])), float(z[lv]))
            out["max_score"] = max(out["max_score"], s.score)
            offer(s, None)
            frontier.append(s)
    depth = 1
    while depth < max_depth and frontier:
        nxt: List[_Slice] = []
        for parent in frontier:
            last = parent.preds[-1][0]
            if last >= n_cols - 1:
                continue
            if (
                require_protected
                and last >= last_protected
                and not any(c in protected for c, _ in parent.preds)
            ):
                # Conditions are added on later columns only, and no later
                # column is protected: nothing inside can qualify.
                out["pruned_subtrees"] += 1
                continue
            if not exhaustive and (
                _subtree_bound(parent.h, parent.n, total_h, total_n, min_support) <= threshold()
            ):
                out["pruned_subtrees"] += 1
                continue
            if parent.rows is None:
                ci0, lv0 = parent.preds[0]
                parent.rows = np.flatnonzero(codes[ci0] == lv0)
            rows = parent.rows
            hr = harm[rows]
            for ci in range(last + 1, n_cols):
                c = codes[ci][rows]
                n_lv = int(codes[ci].max()) + 1
                cnt = np.bincount(c, minlength=n_lv)
                hc = np.bincount(c, weights=hr, minlength=n_lv)
                z = _z_scores(hc, cnt.astype(float), total_h, total_n)
                for lv in range(n_lv):
                    if cnt[lv] < min_support:
                        continue
                    if not exhaustive and cnt[lv] >= parent.n:
                        # The same rows as the parent: no new slice.
                        continue
                    evaluated += 1
                    if evaluated > max_slices:
                        out["truncated"] = True
                        break
                    s = _Slice(
                        parent.preds + ((ci, lv),),
                        None,
                        int(cnt[lv]),
                        int(round(hc[lv])),
                        float(z[lv]),
                    )
                    out["max_score"] = max(out["max_score"], s.score)
                    offer(s, parent.score)
                    if depth + 1 < max_depth:
                        s.rows = rows[c == lv]
                        nxt.append(s)
                if out["truncated"]:
                    break
            parent.rows = None if depth > 1 else parent.rows
            if out["truncated"]:
                break
        frontier = nxt
        depth += 1
        if out["truncated"]:
            break
    out["n_slices_evaluated"] = int(min(evaluated, max_slices))
    if exhaustive:
        kept.sort(key=lambda x: -x.score)
    out["candidates"] = kept
    return out


def _fisher_greater(h: int, n: int, total_h: int, total_n: int) -> float:
    """One-sided Fisher exact p: P(X >= h) for a slice of n from total_n with total_h events."""
    from scipy.stats import hypergeom

    return float(min(1.0, max(0.0, hypergeom.sf(h - 1, total_n, total_h, n))))


def _difference(events: int, n: int, events_rest: int, n_rest: int, confidence: float):
    from vfairness.evaluation.vfairness_metrics._statistics import newcombe_difference_ci

    if n == 0 or n_rest == 0:
        return None, None, None
    res = newcombe_difference_ci(events, n, events_rest, n_rest, confidence_level=confidence)
    diff = float(res.point_estimate)
    lo, hi = float(res.lower_bound), float(res.upper_bound)
    ci = [lo, hi] if math.isfinite(lo) and math.isfinite(hi) else None
    rest_rate = events_rest / n_rest
    ratio = (events / n) / rest_rate if rest_rate > 0 else None
    return diff, ci, ratio


def _rule(preds: Sequence[Dict[str, Any]]) -> str:
    return " & ".join(f"{p['column']}={p['value']}" for p in preds)


def _by_adjust(pvals: List[Optional[float]], alpha: float) -> np.ndarray:
    from vfairness.evaluation.vfairness_metrics._statistics import (
        benjamini_yekutieli_correction,
    )

    arr = np.array([np.nan if p is None else float(p) for p in pvals], dtype=float)
    if not np.isfinite(arr).any():
        return np.full(len(arr), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = benjamini_yekutieli_correction(arr, alpha=alpha)
    return np.asarray(res.adjusted_p_values, dtype=float)


# ------------------------------------------------------------------ public API


def scan_subgroups(
    df: pd.DataFrame,
    outcome: Optional[str] = None,
    *,
    prediction: Optional[str] = None,
    features: Optional[Sequence[str]] = None,
    protected_attributes: Optional[Sequence[str]] = None,
    rate: str = "selection",
    max_depth: int = 3,
    min_support: int = 30,
    numeric_bins: int = 5,
    max_levels: int = 12,
    declared: Optional[Sequence[Any]] = None,
    confirmation: str = "split",
    confirmation_fraction: float = 0.5,
    top_k: int = 10,
    alpha: float = 0.05,
    seed: int = 0,
    n_permutations: int = 199,
    permutation_strata: Optional[Sequence[str]] = None,
    require_protected: Optional[bool] = None,
    favourable_values: Optional[Mapping[str, Any]] = None,
    confidence_level: float = 0.95,
    max_slices: int = 50000,
) -> Dict[str, Any]:
    """Search subgroups beyond attribute pairs and confirm them (G-01, G-02).

    Args:
        df: The rows.
        outcome: The recorded label column (what happened). Needed for the
            ``error``, ``fnr`` and ``fpr`` rates; read for ``selection`` when
            no ``prediction`` is given.
        prediction: The model's decision column. ``selection`` reads it when
            given.
        features: Columns whose conditions describe subgroups. Defaults to every
            column except the outcome and prediction. Protected attributes are
            added to the search when not already named.
        protected_attributes: The protected attributes. With ``rate="selection"``
            a discovered subgroup must include at least one of them
            (``require_protected`` defaults to True there and to False for the
            error rates): a low selection rate in a group described only by
            ordinary features is not a disparity across protected groups.
        rate: ``selection``, ``error``, ``fnr`` or ``fpr`` (see the module text).
        max_depth: Most conditions in one subgroup (default 3).
        min_support: Fewest rows a subgroup needs on the search rows (default 30).
        numeric_bins: Quantile bands per numeric column (default 5).
        max_levels: Columns with more levels are skipped and listed.
        declared: Subgroups named before the run, tested on all rows as
            confirmatory comparisons. Each entry is either a mapping
            ``{column: value}`` (one cell) or a sequence of column names (every
            cell of their cross reaching ``min_support``).
        confirmation: ``split`` (default), ``max_permutation`` or ``none``.
        confirmation_fraction: Share of rows held out for the split (default 0.5).
        top_k: How many discovered rules are confirmed (default 10).
        alpha: False discovery rate (split, declared) or family-wise level
            (max_permutation).
        seed: Seed of the split and of the permutations.
        n_permutations: Permutations for ``max_permutation`` (default 199).
        permutation_strata: Columns within whose levels the indicator is
            permuted; default none (the indicator is exchangeable across all rows
            under the null that no subgroup deviates).
        require_protected: See ``protected_attributes``.
        favourable_values: Per column, the favourable label; without it a 0/1
            column is read with 1 favourable and the result says so.
        confidence_level: Of the difference intervals (default 0.95).
        max_slices: Most slices evaluated before the search stops; a stopped
            search says so in ``search.truncated``.

    Returns:
        A dict with ``status`` (``measured`` or ``could_not_check`` with the
        ``reason``), ``rate``, ``harm_direction``, ``column``,
        ``measured_in``, ``favourable_value``, ``direction_basis``,
        ``features_used``, ``features_skipped``, ``search`` (rows, slices
        evaluated, pruned subtrees, truncated), ``confirmation`` (mode, test,
        correction, family size, the split echo with seed, fraction and the
        SHA-256 of the held-out row positions, or the permutation count and the
        family-wise p-value), ``subgroups`` (every :class:`SubgroupFinding` as a
        dict, declared first), ``findings`` (the confirmed ones), ``declared``
        (cells, excluded cells with their counts, joint bounds) and
        ``statement``.

    Raises:
        ConfigurationError: on an unknown rate or confirmation mode, a column
            that is not in the frame, or a setting out of range.
    """
    if rate not in SUBGROUP_RATES:
        raise ConfigurationError(
            f"scan_subgroups: rate={rate!r} must be one of {sorted(SUBGROUP_RATES)}"
        )
    if confirmation not in CONFIRMATION_MODES:
        raise ConfigurationError(
            f"scan_subgroups: confirmation={confirmation!r} must be one of {CONFIRMATION_MODES}"
        )
    if not (0.0 < float(alpha) < 1.0):
        raise ConfigurationError(f"scan_subgroups: alpha={alpha!r} must lie strictly in (0, 1)")
    if not (0.0 < float(confirmation_fraction) < 1.0):
        raise ConfigurationError(
            f"scan_subgroups: confirmation_fraction={confirmation_fraction!r} must lie in (0, 1)"
        )
    for name, value, low in (
        ("max_depth", max_depth, 1),
        ("min_support", min_support, 2),
        ("numeric_bins", numeric_bins, 2),
        ("max_levels", max_levels, 2),
        ("top_k", top_k, 1),
        ("n_permutations", n_permutations, 19),
        ("max_slices", max_slices, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
            raise ConfigurationError(
                f"scan_subgroups: {name}={value!r} must be an integer of at least {low}"
            )
    protected = [str(a) for a in (protected_attributes or [])]
    for col in [outcome, prediction, *protected, *(permutation_strata or [])]:
        if col is not None and col not in df.columns:
            raise ConfigurationError(f"scan_subgroups: {col!r} is not a column of the frame")
    harm_dir = SUBGROUP_RATES[rate]
    needs_both = rate != "selection"
    if needs_both and (outcome is None or prediction is None):
        raise ConfigurationError(
            f"scan_subgroups: rate={rate!r} compares decisions with recorded labels; pass both "
            "outcome and prediction"
        )
    if outcome is None and prediction is None:
        raise ConfigurationError("scan_subgroups: pass an outcome or a prediction column")
    if outcome is not None and outcome == prediction:
        raise ConfigurationError(
            "scan_subgroups: outcome and prediction are the same column; a model cannot be "
            "evaluated against its own output"
        )
    decision_col = prediction if prediction is not None else outcome
    assert decision_col is not None
    measured_in = MEASURED_IN_DECISIONS if prediction is not None else MEASURED_IN_LABELS
    if require_protected is None:
        require_protected = rate == "selection" and bool(protected)

    base: Dict[str, Any] = {
        "rate": rate,
        "harm_direction": harm_dir,
        "column": str(decision_col),
        "label_column": None if outcome is None else str(outcome),
        "measured_in": measured_in,
        "protected_attributes": protected,
        "require_protected": bool(require_protected),
        "max_depth": int(max_depth),
        "min_support": int(min_support),
        "top_k": int(top_k),
        "alpha": float(alpha),
        "subgroups": [],
        "findings": [],
        "n_confirmed": 0,
    }

    def refuse(reason: str) -> Dict[str, Any]:
        return {**base, "status": STATUS_COULD_NOT_CHECK, "reason": reason}

    # The measured indicator, coded from the favourable value.
    coded_d, fav, basis, refusal = _code(df[decision_col], str(decision_col), favourable_values)
    base["favourable_value"] = None if fav is None else _plain(fav)
    base["direction_basis"] = basis
    if coded_d is None:
        return refuse(refusal or "the decision column could not be coded")
    if needs_both:
        assert outcome is not None
        coded_y, _fav_y, _basis_y, refusal_y = _code(df[outcome], str(outcome), favourable_values)
        if coded_y is None:
            return refuse(refusal_y or "the label column could not be coded")
        eligible = ~np.isnan(coded_d) & ~np.isnan(coded_y)
        if rate == "error":
            value = (coded_d != coded_y).astype(float)
        elif rate == "fnr":
            eligible &= coded_y == 1.0
            value = (coded_d == 0.0).astype(float)
        else:  # fpr
            eligible &= coded_y == 0.0
            value = (coded_d == 1.0).astype(float)
    else:
        eligible = ~np.isnan(coded_d)
        value = np.nan_to_num(coded_d)
    # Harm points up for every rate: an unfavourable decision for selection.
    harm_all = (1.0 - value) if harm_dir == "lower" else value

    excluded = {str(decision_col)}
    if outcome is not None:
        excluded.add(str(outcome))
    if features is None:
        cols = [str(c) for c in df.columns if str(c) not in excluded]
    else:
        missing = [c for c in features if c not in df.columns]
        if missing:
            raise ConfigurationError(f"scan_subgroups: features {missing} are not columns")
        cols = [str(c) for c in features if str(c) not in excluded]
        cols += [a for a in protected if a not in cols and a not in excluded]
    if require_protected:
        # Protected attributes first, so every slice that can qualify starts
        # with one and the rest of the lattice is never entered.
        cols = [c for c in cols if c in protected] + [c for c in cols if c not in protected]
    prepared, skipped = _prepare_columns(df, cols, int(numeric_bins), int(max_levels))
    names = list(prepared)
    base["features_used"] = names
    base["features_skipped"] = skipped
    base["numeric_bands"] = {c: prepared[c][1] for c in names if prepared[c][2] == "band"}
    protected_idx = [i for i, c in enumerate(names) if c in protected]
    if not names:
        return refuse("no usable column to describe a subgroup with (see features_skipped)")
    if require_protected and not protected_idx:
        return refuse(
            "a selection-rate scan reads subgroups that include a protected attribute, and no "
            "protected attribute is a usable column"
        )

    all_codes = [prepared[c][0] for c in names]
    n_rows = len(df)
    elig_pos = np.flatnonzero(eligible)

    def describe(preds: Tuple[Tuple[int, int], ...]) -> List[Dict[str, Any]]:
        return [
            {
                "column": names[ci],
                "value": prepared[names[ci]][1][lv],
                "kind": prepared[names[ci]][2],
            }
            for ci, lv in preds
        ]

    def slice_mask(preds: Tuple[Tuple[int, int], ...], positions: np.ndarray) -> np.ndarray:
        m = np.ones(len(positions), dtype=bool)
        for ci, lv in preds:
            m &= all_codes[ci][positions] == lv
        return m

    def measure(preds, positions) -> Tuple[int, int, int, int]:
        """(n, events, n_rest, events_rest) of a slice on these eligible positions."""
        m = slice_mask(preds, positions)
        v = value[positions]
        n_in = int(m.sum())
        return n_in, int(round(v[m].sum())), int(len(positions) - n_in), int(round(v[~m].sum()))

    def run_search(positions: np.ndarray, harm: np.ndarray, *, k: int, exhaustive: bool):
        return _search(
            [c[positions] for c in all_codes],
            harm,
            max_depth=int(max_depth),
            min_support=int(min_support),
            top_k=k,
            protected_idx=protected_idx,
            require_protected=bool(require_protected),
            exhaustive=exhaustive,
            max_slices=int(max_slices),
        )

    subgroups: List[SubgroupFinding] = []

    # Declared subgroups: confirmatory, on all eligible rows.
    declared_block = _declared_cells(
        df,
        declared,
        eligible=eligible,
        value=value,
        harm=harm_all,
        harm_dir=harm_dir,
        rate=rate,
        min_support=int(min_support),
        alpha=float(alpha),
        confidence=float(confidence_level),
        protected=protected,
    )
    subgroups.extend(declared_block.pop("_findings"))

    discovered: List[SubgroupFinding] = []
    search_info: Dict[str, Any]
    confirm_info: Dict[str, Any] = {"mode": confirmation}
    if confirmation == "split":
        strata_cols = [c for c in protected if c in df.columns]
        strata = [
            "\x1f".join(parts)
            for parts in zip(
                np.where(eligible, value.astype(int).astype(str), "na").astype(str),
                *[_as_text(df[c]).astype(str) for c in strata_cols],
            )
        ]
        hold = _select_holdout(strata, float(confirmation_fraction), int(seed))
        is_hold = np.zeros(n_rows, dtype=bool)
        is_hold[hold] = True
        dev_pos = elig_pos[~is_hold[elig_pos]]
        hold_pos = elig_pos[is_hold[elig_pos]]
        confirm_info.update(
            {
                "test": "one-sided Fisher exact test of the rule against the rest, on the "
                "held-out rows",
                "correction": "benjamini_yekutieli",
                "split": {
                    "method": SPLIT_METHOD,
                    "fraction": float(confirmation_fraction),
                    "seed": int(seed),
                    "stratify_by": ["measured outcome", *strata_cols],
                    "row_count": int(n_rows),
                    "holdout_rows": int(len(hold)),
                    "development_rows": int(n_rows - len(hold)),
                    "holdout_rows_sha256": _rows_sha256(hold.tolist()),
                    "strata": int(len(set(strata))),
                },
            }
        )
        if len(dev_pos) < 2 * min_support or len(hold_pos) < 2 * min_support:
            return refuse(
                f"the split leaves {len(dev_pos)} search and {len(hold_pos)} held-out rows on "
                f"which the rate is defined; each part needs {2 * min_support} "
                "(use confirmation='max_permutation' for data this small)"
            ) | {"confirmation": confirm_info, "declared": declared_block}
        res = run_search(dev_pos, harm_all[dev_pos], k=int(top_k), exhaustive=False)
        search_info = _search_summary(res, len(dev_pos), "search_rows")
        h_harm = harm_all[hold_pos]
        tot_n, tot_h = int(len(hold_pos)), int(round(h_harm.sum()))
        pvals: List[Optional[float]] = []
        rows_out: List[Tuple[_Slice, Tuple[int, int, int, int], Optional[str]]] = []
        for s in res["candidates"]:
            n_in, ev, n_rest, ev_rest = measure(s.preds, hold_pos)
            m = slice_mask(s.preds, hold_pos)
            h_in = int(round(h_harm[m].sum()))
            reason = None
            if n_in == 0 or n_rest == 0 or tot_h == 0 or tot_h == tot_n:
                p = None
                reason = (
                    f"on the held-out rows the rule covers {n_in} of {tot_n} rows with "
                    f"{tot_h} harmful outcomes, so no comparison with the rest exists"
                )
            else:
                p = _fisher_greater(h_in, n_in, tot_h, tot_n)
            pvals.append(p)
            rows_out.append((s, (n_in, ev, n_rest, ev_rest), reason))
        adj = _by_adjust(pvals, float(alpha)) if pvals else np.zeros(0)
        family = int(sum(p is not None for p in pvals))
        confirm_info["family_size"] = family
        for (s, (n_in, ev, n_rest, ev_rest), reason), p, a in zip(rows_out, pvals, adj):
            diff, ci, ratio = _difference(ev, n_in, ev_rest, n_rest, float(confidence_level))
            a_val = float(a) if p is not None and math.isfinite(float(a)) else None
            stage = STAGE_CONFIRMED if a_val is not None and a_val < alpha else STAGE_NOT_CONFIRMED
            discovered.append(
                _finding(
                    s,
                    describe,
                    protected,
                    rate,
                    stage=stage,
                    counts=(n_in, ev, n_rest, ev_rest),
                    diff=(diff, ci, ratio),
                    pvalue=p,
                    adjusted=a_val,
                    correction="benjamini_yekutieli",
                    family=family,
                    estimated_on="held_out_rows",
                    search=_search_view(s, dev_pos, value, measure),
                    reason=reason,
                )
            )
    elif confirmation == "max_permutation":
        res = run_search(elig_pos, harm_all[elig_pos], k=int(top_k), exhaustive=False)
        search_info = _search_summary(res, len(elig_pos), "all_rows")
        rng = np.random.default_rng(int(seed))
        harm_e = harm_all[elig_pos]
        if permutation_strata:
            strata_arr = pd.factorize(
                pd.Series(
                    [
                        "\x1f".join(t)
                        for t in zip(*[_as_text(df[c])[elig_pos] for c in permutation_strata])
                    ]
                )
            )[0]
        else:
            strata_arr = np.zeros(len(elig_pos), dtype=np.int64)
        maxima = np.empty(int(n_permutations))
        for b in range(int(n_permutations)):
            perm = harm_e.copy()
            for st in np.unique(strata_arr):
                idx = np.flatnonzero(strata_arr == st)
                perm[idx] = perm[idx][rng.permutation(len(idx))]
            # The same statistic as observed: the top candidate's score (the
            # search is exact for its top one whatever K is).
            rb = run_search(elig_pos, perm, k=1, exhaustive=False)
            mb = rb["candidates"][0].score if rb["candidates"] else 0.0
            maxima[b] = max(0.0, float(mb))
        obs_max = max(0.0, float(res["candidates"][0].score)) if res["candidates"] else 0.0
        fw_p = float((1 + np.sum(maxima >= obs_max)) / (1 + len(maxima)))
        confirm_info.update(
            {
                "test": "single-step maximum-score permutation test (the search rerun on each "
                "permutation of the measured outcome)",
                "correction": "max_permutation_single_step",
                "n_permutations": int(n_permutations),
                "permutation_strata": list(permutation_strata or []),
                "family_wise_pvalue": fw_p,
                "family_size": len(res["candidates"]),
                "seed": int(seed),
                "winners_curse": (
                    "the effects are estimated on the rows the rules were found on, so the "
                    "reported effect of the top rule is biased upward"
                ),
            }
        )
        for s in res["candidates"]:
            n_in, ev, n_rest, ev_rest = measure(s.preds, elig_pos)
            diff, ci, ratio = _difference(ev, n_in, ev_rest, n_rest, float(confidence_level))
            adj_p = float((1 + np.sum(maxima >= s.score)) / (1 + len(maxima)))
            stage = STAGE_CONFIRMED if adj_p < alpha else STAGE_NOT_CONFIRMED
            discovered.append(
                _finding(
                    s,
                    describe,
                    protected,
                    rate,
                    stage=stage,
                    counts=(n_in, ev, n_rest, ev_rest),
                    diff=(diff, ci, ratio),
                    pvalue=adj_p,
                    adjusted=adj_p,
                    correction="max_permutation_single_step",
                    family=len(res["candidates"]),
                    estimated_on="all_rows",
                    search={"score": float(s.score)},
                    reason=None,
                )
            )
    else:
        res = run_search(elig_pos, harm_all[elig_pos], k=int(top_k), exhaustive=True)
        search_info = _search_summary(res, len(elig_pos), "all_rows")
        confirm_info.update(
            {
                "test": None,
                "correction": None,
                "note": "exploration only: no subgroup was tested, none is a finding",
            }
        )
        for s in res["candidates"]:
            n_in, ev, n_rest, ev_rest = measure(s.preds, elig_pos)
            rate_in = ev / n_in if n_in else None
            rate_rest = ev_rest / n_rest if n_rest else None
            discovered.append(
                SubgroupFinding(
                    rule=_rule(describe(s.preds)),
                    predicates=describe(s.preds),
                    depth=len(s.preds),
                    role=ROLE_DISCOVERED,
                    stage=STAGE_DISCOVERED,
                    rate_kind=rate,
                    n=n_in,
                    n_rest=n_rest,
                    events=ev,
                    events_rest=ev_rest,
                    rate=rate_in,
                    rate_rest=rate_rest,
                    difference=(
                        None if rate_in is None or rate_rest is None else rate_in - rate_rest
                    ),
                    estimated_on="all_rows",
                    search={"score": float(s.score)},
                    protected_columns=[names[ci] for ci, _ in s.preds if names[ci] in protected],
                )
            )
    if search_info["degenerate"] and confirmation != "none":
        return refuse(
            "every row has the same measured outcome on the search rows, so no subgroup can "
            "deviate from the rest"
        ) | {"confirmation": confirm_info, "declared": declared_block, "search": search_info}
    subgroups.extend(discovered)
    confirmed = [s for s in subgroups if s.stage == STAGE_CONFIRMED]
    out = {
        **base,
        "status": STATUS_MEASURED,
        "search": search_info,
        "confirmation": confirm_info,
        "declared": declared_block,
        "subgroups": [s.to_dict() for s in subgroups],
        "findings": [s.to_dict() for s in confirmed],
        "n_confirmed": len(confirmed),
        "n_discovered": len(discovered),
    }
    out["statement"] = _statement(out, confirmed)
    return out


def _code(
    series: pd.Series, column: str, favourable_values: Optional[Mapping[str, Any]]
) -> Tuple[Optional[np.ndarray], Optional[Any], Optional[str], Optional[str]]:
    """``(coded 0/1 with NaN, favourable label, basis, refusal)``.

    The disparity screen's coding, plus one case it refuses on purpose and a
    subgroup scan must read: a 0/1 column in which only one of the two values
    occurs (every decision favourable, say). Its favourable value is still 1
    (or the declared one), so its rate is defined.
    """
    coded, fav, basis, refusal = _coded_outcome(series, column, favourable_values)
    if coded is not None:
        return coded, fav, basis, refusal
    present = series.dropna()
    if len(present) and pd.api.types.is_numeric_dtype(present):
        values = set(pd.unique(present).tolist())
        if len(values) == 1 and values <= {0, 1}:
            declared = (favourable_values or {}).get(column)
            fav_v = 1 if declared is None else declared
            if fav_v in (0, 1):
                basis_v = "declared" if declared is not None else "assumed: 1 is favourable"
                out = np.where(series.isna(), np.nan, (series == fav_v).astype(float))
                return out.astype(float), fav_v, basis_v, None
    return coded, fav, basis, refusal


def _plain(value: Any) -> Any:
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def _search_summary(res: Dict[str, Any], n_rows: int, rows: str) -> Dict[str, Any]:
    return {
        "rows": rows,
        "n_rows": int(n_rows),
        "n_slices_evaluated": int(res["n_slices_evaluated"]),
        "n_candidates": len(res["candidates"]),
        "pruned_subtrees": int(res["pruned_subtrees"]),
        "truncated": bool(res["truncated"]),
        "degenerate": bool(res["degenerate"]),
        "score": "one-sided two-proportion z statistic of the slice against the rest, toward harm",
    }


def _search_view(s: _Slice, dev_pos: np.ndarray, value: np.ndarray, measure) -> Dict[str, Any]:
    n_in, ev, n_rest, ev_rest = measure(s.preds, dev_pos)
    return {
        "n": n_in,
        "rate": ev / n_in if n_in else None,
        "rate_rest": ev_rest / n_rest if n_rest else None,
        "score": float(s.score),
    }


def _finding(
    s: _Slice,
    describe,
    protected: Sequence[str],
    rate: str,
    *,
    stage: str,
    counts: Tuple[int, int, int, int],
    diff: Tuple[Optional[float], Optional[List[float]], Optional[float]],
    pvalue: Optional[float],
    adjusted: Optional[float],
    correction: str,
    family: int,
    estimated_on: str,
    search: Optional[Dict[str, Any]],
    reason: Optional[str],
) -> SubgroupFinding:
    preds = describe(s.preds)
    n_in, ev, n_rest, ev_rest = counts
    return SubgroupFinding(
        rule=_rule(preds),
        predicates=preds,
        depth=len(preds),
        role=ROLE_DISCOVERED,
        stage=stage,
        rate_kind=rate,
        n=n_in,
        n_rest=n_rest,
        events=ev,
        events_rest=ev_rest,
        rate=ev / n_in if n_in else None,
        rate_rest=ev_rest / n_rest if n_rest else None,
        difference=diff[0],
        difference_ci=diff[1],
        ratio=diff[2],
        pvalue=pvalue,
        adjusted_pvalue=adjusted,
        correction=correction,
        family_size=family,
        estimated_on=estimated_on,
        search=search,
        protected_columns=[p["column"] for p in preds if p["column"] in protected],
        reason=reason,
    )


def _declared_cells(
    df: pd.DataFrame,
    declared: Optional[Sequence[Any]],
    *,
    eligible: np.ndarray,
    value: np.ndarray,
    harm: np.ndarray,
    harm_dir: str,
    rate: str,
    min_support: int,
    alpha: float,
    confidence: float,
    protected: Sequence[str],
) -> Dict[str, Any]:
    """Declared subgroups tested on all eligible rows, with joint bounds per cross."""
    from vfairness.evaluation.vfairness_metrics._statistics import (
        simultaneous_disparity_bounds,
    )

    block: Dict[str, Any] = {
        "cells": [],
        "excluded_cells": [],
        "simultaneous_bounds": [],
        "_findings": [],
    }
    if not declared:
        block["correction"] = None
        block["family_size"] = 0
        return block
    tot_n = int(eligible.sum())
    tot_h = int(round(harm[eligible].sum()))
    cells: List[Tuple[List[Dict[str, Any]], np.ndarray, str]] = []
    for entry in declared:
        if isinstance(entry, Mapping):
            cols = [str(c) for c in entry]
            for c in cols:
                if c not in df.columns:
                    raise ConfigurationError(
                        f"scan_subgroups: declared column {c!r} is not in the frame"
                    )
            mask = np.ones(len(df), dtype=bool)
            preds = []
            for c, v in entry.items():
                try:
                    raw = (df[c] == v).to_numpy(dtype=bool)
                except (TypeError, ValueError):
                    raw = np.zeros(len(df), dtype=bool)
                if not raw.any():
                    raw = _as_text(df[c]).astype(str) == str(v)
                mask &= raw
                preds.append({"column": str(c), "value": str(v), "kind": "level"})
            cells.append((preds, mask, " x ".join(cols)))
        else:
            cols = [str(c) for c in entry]
            for c in cols:
                if c not in df.columns:
                    raise ConfigurationError(
                        f"scan_subgroups: declared column {c!r} is not in the frame"
                    )
            text = [_as_text(df[c]).astype(str) for c in cols]
            keys = pd.Series(["\x1f".join(t) for t in zip(*text)])
            for key in pd.unique(keys):
                values = str(key).split("\x1f")
                preds = [{"column": c, "value": v, "kind": "level"} for c, v in zip(cols, values)]
                cells.append((preds, (keys == key).to_numpy(dtype=bool), " x ".join(cols)))
    tested: List[Tuple[List[Dict[str, Any]], int, int, int, int, int, str]] = []
    for preds, mask, cross in cells:
        m = mask & eligible
        n_in = int(m.sum())
        ev = int(round(value[m].sum()))
        if n_in < min_support:
            block["excluded_cells"].append(
                {
                    "rule": _rule(preds),
                    "n": n_in,
                    "events": ev,
                    "reason": f"{n_in} rows, below min_support={min_support}; not tested",
                }
            )
            continue
        h_in = int(round(harm[m].sum()))
        tested.append(
            (preds, n_in, ev, tot_n - n_in, int(round(value[eligible & ~mask].sum())), h_in, cross)
        )
    pvals: List[Optional[float]] = []
    for preds, n_in, ev, n_rest, ev_rest, h_in, _cross in tested:
        if n_rest == 0 or tot_h in (0, tot_n):
            pvals.append(None)
        else:
            pvals.append(_fisher_greater(h_in, n_in, tot_h, tot_n))
    adj = _by_adjust(pvals, alpha) if pvals else np.zeros(0)
    family = int(sum(p is not None for p in pvals))
    block["correction"] = "benjamini_yekutieli"
    block["family_size"] = family
    by_cross: Dict[str, Dict[str, Tuple[int, int]]] = {}
    for (preds, n_in, ev, n_rest, ev_rest, _h, cross), p, a in zip(tested, pvals, adj):
        diff, ci, ratio = _difference(ev, n_in, ev_rest, n_rest, confidence)
        a_val = float(a) if p is not None and math.isfinite(float(a)) else None
        stage = STAGE_CONFIRMED if a_val is not None and a_val < alpha else STAGE_NOT_CONFIRMED
        f = SubgroupFinding(
            rule=_rule(preds),
            predicates=preds,
            depth=len(preds),
            role=ROLE_DECLARED,
            stage=stage,
            rate_kind=rate,
            n=n_in,
            n_rest=n_rest,
            events=ev,
            events_rest=ev_rest,
            rate=ev / n_in,
            rate_rest=ev_rest / n_rest if n_rest else None,
            difference=diff,
            difference_ci=ci,
            ratio=ratio,
            pvalue=p,
            adjusted_pvalue=a_val,
            correction="benjamini_yekutieli",
            family_size=family,
            estimated_on="all_rows",
            search=None,
            protected_columns=[q["column"] for q in preds if q["column"] in protected],
            reason=None if p is not None else "no comparison with the rest exists",
        )
        block["_findings"].append(f)
        block["cells"].append(f.rule)
        by_cross.setdefault(cross, {})[f.rule] = (ev, n_in)
    for cross, groups in by_cross.items():
        if len(groups) == 1:
            # One declared cell: its joint statement is with the rest.
            ((rule, (ev, n_in)),) = groups.items()
            rest_n = tot_n - n_in
            rest_ev = int(round(value[eligible].sum())) - ev
            groups = {rule: (ev, n_in), "rest": (rest_ev, rest_n)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            bounds = simultaneous_disparity_bounds(groups, confidence_level=confidence)
        block["simultaneous_bounds"].append({"cross": cross, **bounds})
    return block


def _statement(out: Dict[str, Any], confirmed: List[SubgroupFinding]) -> str:
    rate = out["rate"]
    word = {
        "selection": "favourable-decision rate",
        "error": "error rate",
        "fnr": "rate of favourable labels decided unfavourably",
        "fpr": "rate of unfavourable labels decided favourably",
    }[rate]
    if not confirmed:
        return (
            f"No subgroup's {word} was shown to deviate from the rest toward harm after the "
            f"false discovery rate control ({out['n_discovered']} discovered rule(s) tested, "
            f"{len(out['declared']['cells'])} declared cell(s)). This is not a finding of "
            "fairness: a deviation smaller than the test could see may exist."
        )
    top = confirmed[0]
    parts = (
        f"{len(confirmed)} subgroup(s) confirmed. First: {top.rule} (n={top.n}), {word} "
        f"{(top.rate or 0.0):.3f} against {(top.rate_rest or 0.0):.3f} for the rest"
    )
    if top.estimated_on == "held_out_rows":
        parts += ", measured on held-out rows"
    return parts + "."
