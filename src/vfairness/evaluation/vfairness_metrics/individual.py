"""Individual-level fairness readings: consistency, Theil, flip, situation testing, FlipTest.

G-30 (2026-11-23). These three readings lived inside Pulse (the orchestrator's
``_individual_fairness`` and the scoring module's counterfactual flip pass),
so only a Pulse run could produce them. They are now one public module that
Pulse and ``BiasDetector`` both call, so the two report the same figure for
the same data.

* :func:`knn_consistency`: the share of each row's ``k`` nearest neighbours,
  on the non-protected features, that received the same decision (Zemel et
  al. 2013). Group-level parity metrics cannot see similar people being
  treated differently; this can. Label-free.
* :func:`theil_decomposition`: the Theil-T inequality of the favourable
  outcome split into a between-group and a within-group part per protected
  attribute. A large between-group share says group membership, not
  individual variation, drives who receives the favourable outcome.
* :func:`counterfactual_flip`: re-score every row with a protected attribute
  the model takes as an input set to another value, and count the decisions
  that change. A changed decision on an otherwise identical row is direct
  evidence that the decision depends on the protected attribute itself (direct
  use, as opposed to use through a proxy).

G-30b (2026-11-25) adds two readings that compare people across groups:

* :func:`situation_testing`: for each person of a compared group, the
  favourable rate among the most similar people of the reference group set
  against the rate among the most similar people of their own group (Luong,
  Ruggieri and Turini 2011). A per-row flag, and per group the flagged share
  with a Wilson interval and the mean gap tested by conditional
  randomisation of the group labels. Label-free; no model needed.
* :func:`fliptest_quantile`: a FlipTest (Black, Yeom and Fredrikson 2020)
  whose counterparts move every numeric model input that is not held fixed to
  the same quantile of the reference group, so correlated features move with
  the group and the counterpart stays in the reference group's observed
  values. Needs model query access.

Who counts as similar, and what may differ between counterparts, is the
user's normative decision: the similarity space is the declared legitimate
variables when there are any, else the columns with the feature role, and the
FlipTest holds the declared legitimate variables fixed.

The documented thresholds are the ones Pulse has published since G-25:
consistency floor 0.80 (critical below 0.60) and between-group share ceiling
0.20 (critical above 0.50). They are conventions for when a reading is worth a
person's attention, not legal thresholds.

Results are plain dicts with snake_case keys. A reading that could not be made
says so (``available`` False with ``reason_code`` and ``reason``); it is never
returned as a clean result.

References:
    - Dwork, C., Hardt, M., Pitassi, T., Reingold, O., & Zemel, R. (2012).
      Fairness through awareness. ITCS.
    - Zemel, R., Wu, Y., Swersky, K., Pitassi, T., & Dwork, C. (2013).
      Learning fair representations. ICML.
    - Speicher, T., et al. (2018). A unified approach to quantifying algorithmic
      unfairness: measuring individual and group unfairness via inequality
      indices. KDD.
    - Kusner, M., Loftus, J., Russell, C., & Silva, R. (2017). Counterfactual
      fairness. NeurIPS (the flip is the observational screen, not their
      causal-model definition).
    - Luong, B. T., Ruggieri, S., & Turini, F. (2011). k-NN as an
      implementation of situation testing for discrimination discovery and
      prevention. KDD.
    - Black, E., Yeom, S., & Fredrikson, M. (2020). FlipTest: fairness testing
      via optimal transport. FAT*.
    - Candès, E., Fan, Y., Janson, L., & Lv, J. (2018). Panning for gold:
      model-X knockoffs (the conditional randomisation test). JRSS B.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ...exceptions import ConfigurationError

#: One value per row: a list, a numpy array or a pandas Series.
Values = Union[Sequence[Any], np.ndarray, pd.Series]

#: Fewer rows than this and the neighbour agreement is noise.
MIN_ROWS = 100
#: Neighbours per row.
DEFAULT_K = 10
#: Above this many rows the neighbour search runs on a seeded subsample.
SAMPLE_CAP = 2000
#: A group needs this many evaluated rows before its own consistency is shown.
MIN_GROUP_ROWS = 5
#: Documented consistency floor (Zemel et al. 2013 convention) and critical bar.
CONSISTENCY_FLOOR = 0.80
CONSISTENCY_CRITICAL = 0.60
#: Documented between-group share ceiling of the Theil decomposition, and critical bar.
BETWEEN_SHARE_CEILING = 0.20
BETWEEN_SHARE_CRITICAL = 0.50
#: The counterfactual level scan is skipped above this many observed levels.
MAX_FLIP_LEVELS = 6

#: Reason codes of a reading that could not be made.
TOO_FEW_ROWS = "too_few_rows"
NO_SIMILARITY_FEATURES = "no_similarity_features"
NO_FAVOURABLE_OUTCOMES = "no_favourable_outcomes"
NOT_A_MODEL_INPUT = "not_a_model_input"
NOTHING_SCANNABLE = "nothing_scannable"
NOT_DECISIONS = "not_decisions"
NO_UNFAVOURABLE_OUTCOMES = "no_unfavourable_outcomes"
NO_GROUP_COMPARISON = "no_group_comparison"


def _aligned(name: str, values: np.ndarray, df: pd.DataFrame) -> None:
    """Refuse a decision column that is not one value per row of ``df``.

    The readings used to cut both to the shorter length (P2 audit, 2026-11-29):
    600 decisions against a 300-row frame scored the first 300 with no error,
    which pairs decisions with rows they may not belong to.
    """
    if len(values) != len(df):
        raise ValueError(
            f"{name} has {len(values)} values and the frame {len(df)} rows; they must be "
            f"aligned row for row"
        )


def _identifiers_among(
    df: pd.DataFrame,
    exclude: Iterable[Any] = (),
    feature_columns: Optional[Sequence[Any]] = None,
) -> Dict[str, str]:
    """``{column: reason}`` for the candidate similarity columns that identify rows.

    A numeric row id passed as a feature (R-02 re-audit, 2026-11-30):
    ``knn_consistency`` named ``row_id`` in ``features_used`` and its consistency
    moved from 0.9961 to 0.9695, because neighbours were partly chosen by their
    position in the file. Text ids were already kept out by the 20-level cap; a
    number was not. The rule is the one the proxy scans use, so it stays narrow.
    Only columns picked up by default are judged: a column the caller names in
    ``feature_columns`` was chosen on purpose and is used, listed in
    ``features_used``.
    """
    from vfairness._identifiers import identifier_columns

    if feature_columns is not None:
        return {}
    never = {str(c).lower() for c in exclude}
    return identifier_columns(df, [c for c in df.columns if str(c).lower() not in never])


def similarity_columns(
    df: pd.DataFrame,
    exclude: Iterable[Any] = (),
    feature_columns: Optional[Sequence[Any]] = None,
) -> List[Tuple[str, str]]:
    """The columns that define who counts as similar, as ``(kind, column)``.

    ``kind`` is ``"num"`` for a numeric column with at least half its values
    present and more than one distinct value, ``"cat"`` for a non-numeric
    column with 2 to 20 distinct values (a genuine category, not free text or
    an identifier). A numeric column that fails the presence test is left out.
    Columns named in ``exclude`` are left out, compared without case, and so is
    anything that is neither. With ``feature_columns`` only those are
    considered, in the frame's order. A column that identifies rows (the
    library's identifier rule, :func:`vfairness._identifiers.identifier_columns`:
    named as an id with at least 90% distinct values, or a row number) is left
    out too when ``feature_columns`` is not given; the readings that call this
    name it in ``identifier_columns``.
    """
    never = {str(c).lower() for c in exclude}
    allowed = None if feature_columns is None else {str(c) for c in feature_columns}
    ids = _identifiers_among(df, exclude, feature_columns)
    spec: List[Tuple[str, str]] = []
    for c in df.columns:
        if str(c).lower() in never or str(c) in ids:
            continue
        if allowed is not None and str(c) not in allowed:
            continue
        s = df[c]
        if (
            pd.api.types.is_numeric_dtype(s)
            and s.notna().mean() >= 0.5
            and s.nunique(dropna=True) > 1
        ):
            spec.append(("num", str(c)))
        elif pd.api.types.is_numeric_dtype(s):
            # A numeric column that failed the test above is NOT a category
            # (leftovers wave, 2026-11-30). One 70% missing with five present
            # values came back ('cat', 'income_band'), so "missing" became a
            # level most rows shared and missingness chose the neighbours,
            # which the half-present rule exists to stop.
            continue
        else:
            nu = int(s.astype("string").nunique(dropna=True))
            if 2 <= nu <= 20:
                spec.append(("cat", str(c)))
    return spec


def _group_labels(df: pd.DataFrame, column: Any, n_rows: int) -> np.ndarray:
    """A protected column as text, a missing value as ``"missing"``."""
    return df[column].astype("string").fillna("missing").to_numpy()[:n_rows]


def _feature_matrix(
    df: pd.DataFrame, spec: Sequence[Tuple[str, str]], n_rows: int, idx: np.ndarray
) -> np.ndarray:
    """The similarity space of rows ``idx``: numeric columns standardised, categories one-hot.

    A missing numeric value takes the median of the column's present values.
    """
    cols: List[np.ndarray] = []
    for kind, c in spec:
        if kind == "num":
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)[:n_rows][idx]
            finite = v[np.isfinite(v)]
            fill = float(np.median(finite)) if finite.size else 0.0
            v = np.where(np.isfinite(v), v, fill)
            sd = float(v.std())
            cols.append(((v - float(v.mean())) / sd) if sd > 0 else np.zeros_like(v))
        else:
            sv = df[c].astype("string").fillna("missing").to_numpy()[:n_rows][idx]
            for lev in sorted({str(x) for x in sv}):
                cols.append((sv == lev).astype(float))
    return np.column_stack(cols)


def _squared_distances(X: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, a row's distance to itself infinite."""
    sq = np.einsum("ij,ij->i", X, X)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.fill_diagonal(d2, np.inf)
    return d2


def knn_consistency(
    df: pd.DataFrame,
    decisions: Values,
    group_columns: Sequence[Any] = (),
    *,
    exclude: Iterable[Any] = (),
    feature_columns: Optional[Sequence[Any]] = None,
    k: int = DEFAULT_K,
    min_rows: int = MIN_ROWS,
    sample_cap: int = SAMPLE_CAP,
    min_group_rows: int = MIN_GROUP_ROWS,
    random_state: int = 0,
) -> Dict[str, Any]:
    """The share of each row's nearest neighbours that received the same decision.

    Similarity is measured on :func:`similarity_columns` of ``df``: numeric
    columns standardised (a missing value takes the median), categorical
    columns one-hot. ``group_columns`` (the protected attributes) and
    ``exclude`` (decision, label, identifier and other columns that must not
    define who is similar) are never part of it. Above ``sample_cap`` rows the
    neighbour search runs on a seeded subsample, and the result says so.

    Args:
        df: The rows, aligned with ``decisions``.
        decisions: One decision per row; only equality is compared, so the
            coding of the favourable value does not matter.
        group_columns: Protected attributes; each gets its groups' own mean
            consistency (groups with at least ``min_group_rows`` evaluated rows).
        exclude: Further columns kept out of the similarity space.
        feature_columns: When given, only these columns may define similarity.
        k: Neighbours per row (reduced to the evaluated rows minus one).
        min_rows: Below this many evaluated rows the reading is not made.
        sample_cap: Rows above which a seeded subsample of this many is
            evaluated. When it applies it must leave at least ``k + 2`` rows,
            or the reading is not made (``too_few_rows``).
        min_group_rows: Rows a group needs before its consistency is shown.
        random_state: Seed of the subsample.

    Returns:
        ``available`` True with ``consistency``, ``k``, ``n_rows`` (rows with a
        decision), ``n_dropped`` (rows without one, left out), ``n_evaluated``,
        ``sampled``, ``features_used``, ``identifier_columns`` ({column:
        reason} for the columns left out because they identify rows),
        ``per_group`` ({attribute: {group:
        consistency}}) and ``groups_not_shown`` ({attribute: {group: evaluated
        rows}} for the groups under ``min_group_rows``); or ``available`` False
        with ``reason_code`` (``too_few_rows``, ``no_similarity_features`` or
        ``not_decisions``) and ``reason``.

    Raises:
        ValueError: if ``decisions`` is not one value per row of ``df``.
        ConfigurationError: if ``k`` is not a whole number of at least 1, or
            ``sample_cap`` not a whole number of at least 0.
    """
    # k IS A COUNT OF NEIGHBOURS (G2 audit, 2026-12-01). k=-3 published a
    # consistency of 0.501 and k=0 a NaN, both with available True and no reason,
    # and k=1.5 or True silently became 1; situation_testing already refuses k < 1.
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ConfigurationError(
            f"knn_consistency: k must be a whole number of at least 1, got {k!r}; it is the "
            "number of nearest neighbours each row is compared with"
        )
    # So is sample_cap: 1.5 raised numpy's error from the subsample draw.
    if (
        isinstance(sample_cap, (bool, np.bool_))
        or not isinstance(sample_cap, (int, np.integer))
        or int(sample_cap) < 0
    ):
        raise ConfigurationError(
            f"knn_consistency: sample_cap must be a whole number of rows, got {sample_cap!r}"
        )
    y = np.asarray(decisions, dtype=float).ravel()
    _aligned("decisions", y, df)
    present = np.isfinite(y)
    finite = y[present]
    if finite.size and bool(np.any(finite != np.round(finite))):
        # Probability scores are never equal between neighbours, so agreement
        # read 0.0 for every group (P2 audit, 2026-11-29).
        shown = ", ".join(f"{v:g}" for v in finite[finite != np.round(finite)][:3])
        return {
            "available": False,
            "reason_code": NOT_DECISIONS,
            "n_rows": int(present.sum()),
            "reason": (
                f"decisions hold values that are not whole numbers (for example {shown}), "
                "such as probability scores; neighbours almost never share a score exactly, "
                "so the agreement would read near 0.0 whatever the model does. Threshold the "
                "scores into decisions first"
            ),
        }
    # A ROW WITH NO DECISION AGREES WITH NOBODY (P2 audit, 2026-11-29): NaN is
    # never equal to NaN, so 200 missing decisions of 600 dropped consistency from
    # 0.958 to 0.425 with every row counted as evaluated. They are left out and
    # counted.
    n_dropped = int((~present).sum())
    groups = [g for g in group_columns if g in df.columns]
    # Identifiers are judged on the rows as given: once rows without a decision
    # are gone, a row number no longer steps evenly.
    ids = _identifiers_among(df, list(groups) + list(exclude), feature_columns)
    if n_dropped:
        df = df.iloc[np.flatnonzero(present)]
        y = finite
    n_rows = int(len(y))
    # THE FLOORS READ THE ROWS THAT ARE EVALUATED (G2-R3 re-audit, 2026-12-01).
    # They read the rows supplied, and above sample_cap only sample_cap of them are
    # evaluated: sample_cap=1 on 300 rows returned available True with a NaN
    # consistency (k reduced to 0), and sample_cap=2 a consistency of 0.0 from 2 of
    # 300 rows. A neighbourhood of k needs k + 2 evaluated rows, so that it is not
    # the whole rest of the sample (k + 1 rows, the overall agreement rate).
    n_eval = min(n_rows, int(sample_cap))
    if n_rows > n_eval and n_eval < int(k) + 2:
        return {
            "available": False,
            "reason_code": TOO_FEW_ROWS,
            "n_rows": n_rows,
            "n_dropped": n_dropped,
            "n_evaluated": n_eval,
            "reason": (
                f"sample_cap={int(sample_cap)} evaluates {n_eval} of the {n_rows} rows, and a "
                f"neighbourhood of k={int(k)} needs at least k + 2 = {int(k) + 2} evaluated rows "
                "(with fewer, every row's neighbours are all the other evaluated rows or there "
                "are none); raise sample_cap"
            ),
        }
    if n_eval < min_rows:
        return {
            "available": False,
            "reason_code": TOO_FEW_ROWS,
            "n_rows": n_rows,
            "n_dropped": n_dropped,
            "reason": (
                f"the neighbour agreement needs at least {min_rows} rows to be stable; "
                + (
                    f"sample_cap={int(sample_cap)} evaluates {n_eval} of the {n_rows}"
                    if n_eval < n_rows
                    else f"there are {n_rows}"
                )
            ),
        }
    # A ROW'S NEIGHBOURS ARE THE OTHER ROWS (G2-R2 re-audit, 2026-12-01). With one
    # row (min_rows lowered to 1) there is nobody to compare it with, and the refusal
    # came from the column scan instead, which finds no column that varies over one
    # row: "no usable non-protected feature column", the wrong reason.
    if n_rows < 2:
        return {
            "available": False,
            "reason_code": TOO_FEW_ROWS,
            "n_rows": n_rows,
            "n_dropped": n_dropped,
            "reason": (
                f"a row's neighbours are the other rows, and there {'is' if n_rows == 1 else 'are'} "
                f"{n_rows} row{'' if n_rows == 1 else 's'} with a decision, so no row has a "
                "neighbour to agree with"
            ),
        }
    never = list(groups) + list(exclude) + list(ids)
    ids.update(_identifiers_among(df, never, feature_columns))
    spec = similarity_columns(df, never, feature_columns)
    if not spec:
        return {
            "available": False,
            "reason_code": NO_SIMILARITY_FEATURES,
            "n_rows": n_rows,
            "n_dropped": n_dropped,
            "identifier_columns": ids,
            "reason": "no usable non-protected feature column to define similarity on",
        }
    idx = np.arange(n_rows)
    sampled = False
    if n_rows > sample_cap:
        idx = np.sort(np.random.default_rng(random_state).choice(n_rows, sample_cap, replace=False))
        sampled = True
    yp = y[:n_rows][idx]
    m = int(len(idx))
    kk = min(int(k), m - 1)
    # A REDUCED k IS SAID, NOT ONLY SHOWN (G2-R re-audit, 2026-12-01). k=600 on 600
    # rows became 599, the whole sample as every row's neighbourhood, and the result
    # (0.49997, the overall agreement rate rather than a neighbourhood consistency)
    # carried only the reduced number in "k". The request and the reason travel too.
    k_reduced_reason = None
    if kk < int(k):
        k_reduced_reason = (
            f"k={int(k)} asked for more neighbours than the {m} evaluated row(s) have "
            f"({m - 1} each), so k was reduced to {kk}"
            + (
                "; every row's neighbourhood is then the whole sample, so the figure is the "
                "overall agreement rate, not a neighbourhood consistency"
                if kk == m - 1
                else ""
            )
        )
        warnings.warn(f"knn_consistency: {k_reduced_reason}.", UserWarning, stacklevel=2)
    d2 = _squared_distances(_feature_matrix(df, spec, n_rows, idx))
    nn = np.argpartition(d2, kth=kk - 1, axis=1)[:, :kk]
    agree = (yp[nn] == yp[:, None]).mean(axis=1)
    per_group: Dict[str, Dict[str, float]] = {}
    # A group under min_group_rows is named with its row count, not dropped from
    # per_group unnamed (P2 audit, 2026-11-29): a 3-row group vanished, and an
    # absent key reads the same as a group nobody had.
    not_shown: Dict[str, Dict[str, int]] = {}
    for attr in groups:
        gv = _group_labels(df, attr, n_rows)[idx]
        row: Dict[str, float] = {}
        small: Dict[str, int] = {}
        for lab in pd.unique(gv):
            mask = gv == lab
            if int(mask.sum()) >= min_group_rows:
                row[str(lab)] = float(agree[mask].mean())
            else:
                small[str(lab)] = int(mask.sum())
        if row:
            per_group[str(attr)] = row
        if small:
            not_shown[str(attr)] = small
    return {
        "available": True,
        "consistency": float(agree.mean()),
        "k": int(kk),
        "k_requested": int(k),
        "k_reduced_reason": k_reduced_reason,
        "n_rows": n_rows,
        "n_dropped": n_dropped,
        "groups_not_shown": not_shown,
        "min_group_rows": int(min_group_rows),
        "n_evaluated": m,
        "sampled": bool(sampled),
        "features_used": [c for _kind, c in spec],
        "identifier_columns": ids,
        "per_group": per_group,
        "floor": CONSISTENCY_FLOOR,
        "critical": CONSISTENCY_CRITICAL,
    }


def theil_decomposition(
    df: pd.DataFrame,
    favourable: Values,
    group_columns: Sequence[Any],
) -> Dict[str, Any]:
    """The Theil-T inequality of a 0/1 favourable outcome, split by group.

    For a binary outcome with favourable share ``mu`` the total Theil-T is
    ``ln(1/mu)``, and the between-group part of attribute ``a`` is
    ``sum_g (n_g/n) (mu_g/mu) ln(mu_g/mu)``; the within-group part is the rest.
    A missing group value counts as its own group ``"missing"``. An attribute
    with fewer than two recorded groups, or not in ``df``, is not decomposed and
    is named in ``not_decomposed``.

    Args:
        df: The rows, aligned with ``favourable``.
        favourable: 1 where the row received the favourable outcome, else 0.
        group_columns: The protected attributes to decompose by.

    Returns:
        ``available`` True with ``n_rows``, ``n_dropped`` (rows with no
        outcome, left out), ``per_attribute`` (``attribute``, ``total``,
        ``between_groups``, ``within_groups``, ``between_share``),
        ``not_decomposed`` ({attribute: reason}) and ``worst`` (the attribute
        with the largest between-group share), or ``available`` False with
        ``reason_code`` ``no_favourable_outcomes``, ``no_unfavourable_outcomes``,
        ``not_decisions`` or ``no_group_comparison`` (no attribute had two
        recorded groups).

    Raises:
        ValueError: if ``favourable`` is not one value per row of ``df``.
    """
    from ._validation import read_binary

    def _refused(code: str, reason: str, **extra: Any) -> Dict[str, Any]:
        return {
            "available": False,
            "reason_code": code,
            "reason": reason,
            "per_attribute": [],
            "worst": None,
            **extra,
        }

    # READ AS 0/1 OR REFUSED (P2 audit, 2026-11-29). Outcomes coded 1/2 gave mu
    # 1.5, the total was clamped to 0 and the result read available True with
    # between_share 0.0, "no between-group inequality"; probability scores went
    # through the binary-only ln(1/mu) formula.
    y, problem = read_binary(favourable, "favourable")
    _aligned("favourable", y, df)
    if problem is not None:
        return _refused(NOT_DECISIONS, problem)
    # A row with no outcome is left out and counted. One NaN among 600 made the
    # mean NaN and refused the whole column as "no row received the favourable
    # outcome", which was false.
    present = np.isfinite(y)
    n_dropped = int((~present).sum())
    if n_dropped:
        df = df.iloc[np.flatnonzero(present)]
        y = y[present]
    n_rows = int(len(y))
    mu = float(y.mean()) if n_rows else 0.0
    if not mu > 0.0:
        return _refused(
            NO_FAVOURABLE_OUTCOMES,
            "no row received the favourable outcome, so there is no distribution to decompose",
            n_dropped=n_dropped,
        )
    if mu >= 1.0:
        # Everyone favoured: the total is 0 and a share of it is 0/0, which this
        # returned as between_share 0.0 (P2 audit, 2026-11-29).
        return _refused(
            NO_UNFAVOURABLE_OUTCOMES,
            "every row received the favourable outcome, so there is no inequality to split "
            "between and within groups",
            n_dropped=n_dropped,
        )
    t_total = float(np.log(1.0 / mu))
    rows: List[Dict[str, Any]] = []
    # AN ATTRIBUTE WITH FEWER THAN TWO RECORDED GROUPS IS NOT DECOMPOSED (G2 audit,
    # 2026-12-01). A one-group column, an all-missing column and a two-row frame
    # each published between_share 0.0 with available True, the "no inequality
    # between groups" reading, for a comparison that never had two groups; a
    # column not in df was skipped with no trace. Each is named here with its
    # reason, and with nothing decomposed the reading is refused.
    not_decomposed: Dict[str, str] = {}
    for attr in group_columns:
        if attr not in df.columns:
            not_decomposed[str(attr)] = "not a column of the data"
            continue
        recorded = pd.unique(df[attr].iloc[:n_rows].dropna().astype("string").to_numpy())
        if len(recorded) < 2:
            not_decomposed[str(attr)] = (
                f"{len(recorded)} recorded group(s) among the {n_rows} row(s) with an "
                "outcome; a between-group share needs at least two"
            )
            continue
        gv = _group_labels(df, attr, n_rows)
        t_between = 0.0
        for lab in pd.unique(gv):
            mask = gv == lab
            n_g = int(mask.sum())
            if n_g == 0:
                continue
            mu_g = float(y[mask].mean())
            if mu_g > 0:
                t_between += (n_g / float(n_rows)) * (mu_g / mu) * float(np.log(mu_g / mu))
        t_between = min(max(0.0, float(t_between)), t_total)
        rows.append(
            {
                "attribute": attr,
                "total": t_total,
                "between_groups": t_between,
                "within_groups": t_total - t_between,
                "between_share": t_between / t_total,
            }
        )
    if not rows:
        return _refused(
            NO_GROUP_COMPARISON,
            "no protected attribute could be decomposed: "
            + "; ".join(f"'{a}': {why}" for a, why in not_decomposed.items())
            if not_decomposed
            else "no protected attribute was given to decompose by",
            n_rows=n_rows,
            n_dropped=n_dropped,
            not_decomposed=not_decomposed,
        )
    worst = dict(max(rows, key=lambda r: r["between_share"]))
    return {
        "available": True,
        "n_rows": n_rows,
        "n_dropped": n_dropped,
        "per_attribute": rows,
        "not_decomposed": not_decomposed,
        "worst": worst,
        "ceiling": BETWEEN_SHARE_CEILING,
        "critical": BETWEEN_SHARE_CRITICAL,
    }


def _swap_levels(series: pd.Series) -> Optional[pd.Series]:
    """Swap the two observed levels of a column; None unless it has exactly two."""
    levels = pd.unique(series.dropna())
    if len(levels) != 2:
        return None
    a, b = levels[0], levels[1]
    return series.map(lambda v: v if pd.isna(v) else (b if v == a else a))


def counterfactual_flip(
    df: pd.DataFrame,
    attributes: Sequence[Any],
    predict: Callable[[pd.DataFrame], Any],
    *,
    base_scores: Optional[Values] = None,
    max_levels: int = MAX_FLIP_LEVELS,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Re-score the rows with each protected model input varied; count changed decisions.

    ``predict`` takes a frame shaped like ``df`` and returns one score per row;
    it is the caller's model, with whatever encoding the model needs. Only
    attributes the model actually takes as inputs belong in ``attributes``: a
    model that never sees an attribute cannot react to it, and the result then
    says the direct pathway is invariant by construction rather than reporting a
    fabricated zero.

    A two-level attribute is swapped in one extra call and each row is compared
    with itself. An attribute with 3 to ``max_levels`` levels is scored once per
    level with every row set to that level; a row flips when its decision is not
    the same under every assignment, and the worst pair of levels is named.
    Above ``max_levels`` levels the scan is skipped and the reason given.

    How a changed decision is counted follows the base scores: 0/1 scores are
    decisions; scores within [0, 1] are read at ``threshold``; unbounded scores
    get only the size of the change (``flip_rate`` None), and the level scan,
    which needs decisions, is skipped for them.

    A row whose score is missing (NaN) on either side of a comparison is not a
    flip and not a non-flip: it is left out and counted in ``n_unscored``. In a
    two-level swap a row whose protected value is missing has nothing to swap; it
    is left out the same way and counted in ``n_no_level``.

    Returns:
        ``available``, ``per_attribute`` (``attribute``, ``levels``, ``n_rows``
        (rows compared), ``n_unscored``, ``n_no_level`` (swap only),
        ``score_scale``, ``flip_rate``, ``model_calls`` and, for a swap,
        ``mean_abs_delta`` / ``max_abs_delta``, for a scan ``worst_pair`` /
        ``worst_pair_flip_rate``), ``skipped`` ({``attribute``, ``reason``}),
        ``model_calls_added`` and ``max_levels``. With no attribute given:
        ``available`` False, ``not_applicable`` True, ``reason_code``
        ``not_a_model_input``. With nothing scannable: ``reason_code``
        ``nothing_scannable`` and the reasons joined in ``reason``.

    Raises:
        ConfigurationError: if ``threshold`` is not a number strictly between 0
            and 1.
    """
    from ._statistics import validate_parameter

    # A NaN threshold made every probability decision 0, so a model that flips
    # half its decisions on the attribute read flip_rate 0.0, invariant (P2
    # audit, 2026-11-29). Refused the way counterfactual_fairness refuses it.
    threshold = validate_parameter(threshold, "threshold", fn="counterfactual_flip")
    flip_cols = [c for c in attributes if c in df.columns]
    if not flip_cols:
        return {
            "available": False,
            "not_applicable": True,
            "reason_code": NOT_A_MODEL_INPUT,
            "reason": (
                "The model does not take any protected attribute as an "
                "input, so flipping one cannot change its output by "
                "construction (the direct pathway is invariant). Indirect "
                "pathways through correlated features are what the proxy "
                "battery screens."
            ),
        }
    if base_scores is None:
        base = np.asarray(predict(df.copy()), dtype=float).ravel()
        calls_added = 1
    else:
        base = np.asarray(base_scores, dtype=float).ravel()
        calls_added = 0
    finite = base[np.isfinite(base)]
    is_binary = finite.size > 0 and set(np.unique(finite)) <= {0.0, 1.0}
    is_prob = (
        not is_binary
        and finite.size > 0
        and float(finite.min()) >= 0.0
        and float(finite.max()) <= 1.0
    )
    scale = "binary" if is_binary else ("probability" if is_prob else "raw")

    def _decisions(scores: np.ndarray) -> Optional[np.ndarray]:
        # A missing score stays missing: (nan >= t) is False, which read a NaN
        # probability as a 0 decision, and nan != nan read a NaN binary score as
        # a flip (P2 audit, 2026-11-29).
        if scale == "binary":
            return scores
        if scale == "probability":
            return np.where(np.isfinite(scores), (scores >= threshold).astype(float), np.nan)
        return None

    per_attribute: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    for col in flip_cols:
        observed = pd.unique(df[col].dropna())
        n_levels = int(len(observed))
        swapped = _swap_levels(df[col])
        if swapped is not None:
            frame = df.copy()
            frame[col] = swapped
            flipped = np.asarray(predict(frame), dtype=float).ravel()
            calls_added += 1
            if len(flipped) != len(base):
                skipped.append(
                    {
                        "attribute": str(col),
                        "reason": "the model returned a mismatched score "
                        "count on the flipped frame",
                    }
                )
                continue
            # A ROW WITH NO LEVEL WAS NEVER SWAPPED (G2 audit, 2026-12-01). The
            # swap maps one level onto the other and leaves a missing value
            # missing, so such a row was scored twice on the same frame and
            # counted as "did not flip": half the column missing halved the
            # published flip rate (0.225 over 600 rows against 0.472 over the 286
            # rows that carry a level). Those rows are left out and counted.
            has_level = df[col].notna().to_numpy()
            n_no_level = int((~has_level).sum())
            scored = np.isfinite(base) & np.isfinite(flipped) & has_level
            n_scored = int(scored.sum())
            deltas = (flipped - base)[scored]
            entry: Dict[str, Any] = {
                "attribute": str(col),
                "levels": [str(v) for v in observed],
                "n_rows": n_scored,
                "n_unscored": int((has_level & ~(np.isfinite(base) & np.isfinite(flipped))).sum()),
                "n_no_level": n_no_level,
                "score_scale": scale,
                "mean_abs_delta": float(np.mean(np.abs(deltas))) if n_scored else float("nan"),
                "max_abs_delta": float(np.max(np.abs(deltas))) if n_scored else float("nan"),
                "model_calls": 1,
            }
            base_dec = _decisions(base)
            flip_dec = _decisions(flipped)
            if n_scored == 0:
                entry["flip_rate"] = None
                entry["note"] = (
                    "No row with a level has a score on both sides of the swap, so no "
                    "decision could be compared."
                )
            elif base_dec is not None and flip_dec is not None:
                entry["flip_rate"] = float(np.mean(flip_dec[scored] != base_dec[scored]))
                if scale == "probability":
                    entry["threshold"] = threshold
            else:
                entry["flip_rate"] = None
                entry["note"] = (
                    "Scores are not probabilities, so no decision "
                    "threshold is assumed; only the magnitude of the "
                    "score change is reported."
                )
            per_attribute.append(entry)
            continue
        if n_levels < 2:
            skipped.append(
                {
                    "attribute": str(col),
                    "reason": (
                        "the column has {0} observed level(s); a flip needs at least two".format(
                            n_levels
                        )
                    ),
                }
            )
            continue
        if n_levels > max_levels:
            skipped.append(
                {
                    "attribute": str(col),
                    "reason": (
                        "the column has {0} observed levels; the level scan "
                        "is capped at {1} to bound model calls in triage".format(
                            n_levels, max_levels
                        )
                    ),
                }
            )
            continue
        if scale == "raw":
            skipped.append(
                {
                    "attribute": str(col),
                    "reason": (
                        "the model returns unbounded raw scores; the "
                        "multi-level scan reads decision invariance and "
                        "would need an assumed threshold, so it is skipped "
                        "rather than invented"
                    ),
                }
            )
            continue
        level_dec: List[np.ndarray] = []
        ok = True
        for lev in observed:
            frame = df.copy()
            frame[col] = pd.Series([lev] * len(df), index=df.index)
            lev_scores = np.asarray(predict(frame), dtype=float).ravel()
            calls_added += 1
            if len(lev_scores) != len(base):
                skipped.append(
                    {
                        "attribute": str(col),
                        "reason": "the model returned a mismatched score "
                        "count on a level-assigned frame",
                    }
                )
                ok = False
                break
            dec = _decisions(lev_scores)
            if dec is None:  # pragma: no cover - raw scales are skipped above
                ok = False
                break
            level_dec.append(dec)
        if not ok or len(level_dec) < 2:
            continue
        stack = np.vstack(level_dec)
        # Only rows scored under every assignment are compared; see _decisions.
        scored_all = np.isfinite(stack).all(axis=0)
        n_scored = int(scored_all.sum())
        if n_scored == 0:
            skipped.append(
                {
                    "attribute": str(col),
                    "reason": "no row has a score under every level assignment, so no "
                    "decision could be compared",
                }
            )
            continue
        stack = stack[:, scored_all]
        any_flip = (stack != stack[0]).any(axis=0)
        worst_pair: Optional[List[str]] = None
        worst_rate = 0.0
        for i in range(len(level_dec)):
            for j in range(i + 1, len(level_dec)):
                rate = float(np.mean(stack[i] != stack[j]))
                if worst_pair is None or rate > worst_rate:
                    worst_pair = [str(observed[i]), str(observed[j])]
                    worst_rate = rate
        per_attribute.append(
            {
                "attribute": str(col),
                "levels": [str(v) for v in observed],
                "n_rows": n_scored,
                "n_unscored": int(len(base) - n_scored),
                "score_scale": scale,
                "flip_rate": float(np.mean(any_flip)),
                "worst_pair": worst_pair,
                "worst_pair_flip_rate": worst_rate,
                "model_calls": n_levels,
                "note": (
                    "Multi-level scan: the frame was scored once per level "
                    "with every row assigned that level; the flip rate is "
                    "the share of rows whose decision is not identical across "
                    "all assignments."
                ),
            }
        )
    out: Dict[str, Any] = {
        "available": bool(per_attribute),
        "per_attribute": per_attribute,
        "skipped": skipped,
        "model_calls_added": calls_added,
        "max_levels": int(max_levels),
    }
    if not per_attribute and skipped:
        out["reason_code"] = NOTHING_SCANNABLE
        out["reason"] = (
            "No protected model input was scannable: "
            + "; ".join(s["reason"] for s in skipped)
            + "."
        )
    return out


# ── Situation testing and the quantile FlipTest (G-30b) ──────────────────

#: Neighbour-rate gap at or above which a row is flagged (Luong et al.'s t).
SITUATION_T = 0.3
#: Conditional randomisation draws behind the group-level p-value.
SITUATION_RESAMPLES = 200
#: Median ratio of the distance to the k-th reference neighbour over the distance
#: to the k-th own-group neighbour at or above which the groups overlap too
#: little for neighbours to be alike; the reading is then withheld.
SITUATION_MAX_DISTANCE_RATIO = 2.0
#: Rows a compared group needs before the quantile FlipTest reads it.
FLIP_MIN_GROUP_ROWS = 20
#: Label permutations behind the FlipTest's p-value.
FLIP_PERMUTATIONS = 99
#: Rows the FlipTest runs on at most; above this a seeded sample stratified by
#: group is drawn, so the model is asked about a bounded number of rows.
FLIP_MAX_ROWS = 1000
#: Each group keeps at least this many sampled rows (or all it has), as long as
#: the cap allows it, so a small group is not sampled away.
FLIP_SAMPLE_FLOOR = 100
#: Rows per model call for the permuted counterparts; larger runs are split.
FLIP_BATCH_ROWS = 20000

#: Reason codes of the G-30b readings.
NO_REFERENCE_GROUP = "no_reference_group"
NO_COMPARED_GROUP = "no_compared_group"
NO_MODEL_ACCESS = "no_model_access"
NO_DECISIONS = "no_decisions"

_ST_STATEMENT = (
    "Situation testing compares each person with the most similar people of their own group and "
    "of the reference group. Who counts as similar is a normative choice: it is made by the "
    "columns named in similarity_basis, and a different choice can give a different reading. "
    "A flag is a lead for a person to review, not proof of discrimination, and a reading that "
    "shows nothing is not evidence that there is none."
)
_FT_STATEMENT = (
    "Each member of a compared group was moved to the matching quantile of the reference group "
    "on every numeric model input that is not held fixed, and the model was asked again. A "
    "changed decision says the model treats corresponding people of the two groups differently "
    "through what moved. Each feature is mapped on its own, so the joint distribution is only "
    "approximated, and the reading needs model query access. It is a lead for review, not proof."
)


def _holm(ps: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the input order (NaN stays NaN)."""
    idx = [i for i, p in enumerate(ps) if p == p]
    out = [float("nan")] * len(ps)
    run = 0.0
    for r, i in enumerate(sorted(idx, key=lambda j: ps[j])):
        run = max(run, min(1.0, (len(idx) - r) * float(ps[i])))
        out[i] = run
    return out


def _wilson(k: int, n: int) -> Optional[List[float]]:
    if n <= 0:
        return None
    from ._statistics import wilson_score_interval

    w = wilson_score_interval(int(k), int(n))
    return [float(w.lower_bound), float(w.upper_bound)]


def _reference(labels: np.ndarray, reference_group: Any) -> Tuple[Optional[str], str]:
    """The reference group and how it was chosen."""
    present = [str(v) for v in pd.unique(labels) if str(v) != "missing"]
    if reference_group is not None:
        ref = str(reference_group)
        return (ref if ref in present else None), "declared"
    if not present:
        return None, "largest group"
    counts = pd.Series(labels[labels != "missing"]).value_counts()
    return str(counts.index[0]), "largest group; declare reference_group to choose"


def _neighbour_rates(
    order: np.ndarray, is_own: np.ndarray, favourable: np.ndarray, k: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Favourable rate among the ``k`` nearest own-group and other-group neighbours.

    ``order`` holds, per evaluated row, every pooled row by distance (the row
    itself last, its distance being infinite); ``is_own`` marks the pooled rows
    of the row's own group and ``favourable`` those with the favourable
    decision. Only the nearest columns are read, widened for the rows that
    have not yet met ``k`` of each group, so the result equals a full read.
    """
    n, m = order.shape
    rate_own = np.empty(n)
    rate_other = np.empty(n)
    todo = np.arange(n)
    width = min(m, 8 * int(k))
    while todo.size:
        o = order[todo, :width]
        own = is_own[o]
        other = ~own
        fav = favourable[o]
        c_own = np.cumsum(own, axis=1)
        c_other = np.cumsum(other, axis=1)
        done = ((c_own[:, -1] >= k) & (c_other[:, -1] >= k)) | (width == m)
        rate_own[todo[done]] = (own & (c_own <= k) & fav)[done].sum(axis=1) / k
        rate_other[todo[done]] = (other & (c_other <= k) & fav)[done].sum(axis=1) / k
        todo = todo[~done]
        width = min(m, width * 4)
    return rate_own, rate_other


def situation_testing(
    df: pd.DataFrame,
    decisions: Values,
    group_column: Any,
    *,
    reference_group: Any = None,
    feature_columns: Optional[Sequence[Any]] = None,
    legitimate_columns: Optional[Sequence[Any]] = None,
    exclude: Iterable[Any] = (),
    k: int = DEFAULT_K,
    t: float = SITUATION_T,
    alpha: float = 0.05,
    n_resamples: int = SITUATION_RESAMPLES,
    min_rows: int = MIN_ROWS,
    sample_cap: int = SAMPLE_CAP,
    random_state: int = 0,
) -> Dict[str, Any]:
    """Situation testing after Luong, Ruggieri and Turini (KDD 2011).

    For each row of a compared group, the favourable rate among its ``k``
    nearest neighbours in the reference group is set against the rate among
    its ``k`` nearest neighbours in its own group. The row is flagged when it
    received the unfavourable decision and the reference neighbours were
    favoured by at least ``t`` more (Luong et al.'s t-discrimination). Per
    compared group the reading gives the flagged share of its unfavourable
    rows with a Wilson interval, and the mean gap over all its rows tested by
    conditional randomisation: group labels are redrawn from each row's
    neighbourhood share of the compared group, so the null keeps how the
    groups sit in the similarity space and only the link between group and
    decision at equal features is broken. The flagged share expected with no
    such link is reported beside the observed one. Holm across compared
    groups. The redrawn labels keep the compared group's size. Where the
    groups barely overlap (the median row's k-th reference
    neighbour at least twice as far as its k-th own-group neighbour), the
    nearest reference rows are not alike, the null no longer absorbs the
    difference, and the reading is withheld as ``could_not_check`` with the
    numbers kept.

    Who counts as similar is the user's decision. With ``legitimate_columns``
    only those define similarity; otherwise ``feature_columns``; with neither
    every other column of ``df`` is used and the result says that no choice
    was declared. ``group_column`` and ``exclude`` never define similarity.

    Args:
        df: The rows, aligned with ``decisions``.
        decisions: 1 where the row received the favourable outcome, 0 where
            not; a missing value drops the row.
        group_column: The protected attribute.
        reference_group: The group compared against; default the largest.
        feature_columns: The columns with the feature role.
        legitimate_columns: Declared legitimate variables; when given, only
            these define similarity.
        exclude: Further columns kept out of the similarity space.
        k: Neighbours taken in each group, a whole number of at least 1
            (anything else raises ConfigurationError).
        t: Rate gap at or above which a row with the unfavourable decision is
            flagged.
        alpha: Level of the group-level test.
        n_resamples: Conditional randomisation draws.
        min_rows: Below this many rows the reading is not made.
        sample_cap: Rows above which a seeded subsample is evaluated.
        random_state: Seed of the subsample and of the draws.

    Returns:
        ``available``, ``method``, ``attribute``, ``reference_group``,
        ``reference_basis``, ``similarity_basis``, ``features_used``,
        ``identifier_columns`` (columns left out because they identify rows,
        with the reason), ``k``,
        ``t``, ``n_rows``, ``n_evaluated``, ``sampled``, ``cost`` (rows
        available and evaluated, the cap, comparisons, resamples, no model
        call) and ``comparisons``
        (per compared group: ``n_rows``, ``n_unfavourable``, ``overlap``, ``mean_gap``,
        ``null_mean_gap``, ``gap_adjusted``, ``gap_interval``, ``p_value``,
        ``p_adjusted``, ``n_flagged``, ``flagged_share``,
        ``flagged_share_ci95``, ``null_flagged_share``, ``flagged`` (index,
        gap, own and reference rates of every flagged row), ``reading``
        (``worse_than_similar_reference``, ``better_than_similar_reference``,
        ``not_shown`` or ``could_not_check``) and ``reason``), the overall
        ``reading``, ``min_attainable_p_adjusted`` (the smallest Holm-adjusted
        p the redrawn label sets used can give; when it is not below
        ``alpha`` every tested comparison is ``could_not_check``, never
        ``not_shown``) and ``statement``. A reading that could not be made has
        ``available`` False with ``reason_code`` and ``reason``.
    """
    from ._statistics import validate_alpha, validate_parameter
    from ._validation import read_binary

    alpha = validate_alpha(alpha, fn="situation_testing")
    # A NaN t flagged no row (gap >= nan is False) while the reading still
    # reported 0 of N flagged (P2 audit, 2026-11-29).
    t = validate_parameter(t, "t", high_inclusive=True, fn="situation_testing")
    # The knn_consistency rule (G2 consolidation, 2026-12-01): k=1.5 or True was
    # read as 1 and the reading published "k": 1 for a k nobody asked for.
    # ConfigurationError is a ValueError, so a caller catching that still does.
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ConfigurationError(
            f"situation_testing: k must be a whole number of at least 1, got {k!r}; it is "
            "the number of nearest neighbours each row is compared with"
        )
    out: Dict[str, Any] = {
        "available": False,
        "method": "situation_testing",
        "method_source": (
            "Luong, Ruggieri and Turini (KDD 2011), k-NN situation testing; group-level "
            "p-value by conditional randomisation of the group labels"
        ),
        "attribute": str(group_column),
        "k": int(k),
        "t": float(t),
        "alpha": float(alpha),
        "statement": _ST_STATEMENT,
    }
    if group_column not in df.columns:
        out.update(reason_code=NO_REFERENCE_GROUP, reason=f"{group_column!r} is not a column")
        return out
    # Decisions coded 1/2 were read with 1 as favourable, so a group worse off
    # than its similar reference rows came back better_than_similar_reference;
    # probability scores read not_shown with a gap of 0.0 (P2 audit, 2026-11-29).
    y_all, problem = read_binary(decisions, "decisions")
    _aligned("decisions", y_all, df)
    if problem is not None:
        out.update(reason_code=NOT_DECISIONS, reason=problem)
        return out
    n_all = int(len(df))
    frame = df
    labels_all = _group_labels(frame, group_column, n_all)
    keep = np.isfinite(y_all) & (labels_all != "missing")
    frame = frame.loc[keep]
    y = y_all[keep]
    labels = labels_all[keep]
    n_rows = int(len(y))
    out["n_rows"] = n_rows
    out["n_dropped"] = int(n_all - n_rows)
    if n_rows < min_rows:
        out.update(
            reason_code=TOO_FEW_ROWS,
            reason=(
                f"situation testing needs at least {min_rows} rows with a decision and a group; "
                f"there are {n_rows}"
            ),
        )
        return out
    if legitimate_columns:
        allowed: Optional[Sequence[Any]] = list(legitimate_columns)
        out["similarity_basis"] = "declared legitimate variables"
    elif feature_columns is not None:
        allowed = list(feature_columns)
        out["similarity_basis"] = "columns with the feature role"
    else:
        allowed = None
        out["similarity_basis"] = (
            "every other column, because no feature role or legitimate variable was declared; "
            "declare them to choose who counts as similar"
        )
    # Identifiers judged on the rows as given (a row number with gaps no longer
    # steps evenly), then on the rows kept.
    ids = _identifiers_among(df, [group_column, *exclude], allowed)
    never = [group_column, *exclude, *ids]
    ids.update(_identifiers_among(frame, never, allowed))
    spec = similarity_columns(frame, never, allowed)
    out["features_used"] = [c for _kind, c in spec]
    out["identifier_columns"] = ids
    if not spec:
        out.update(
            reason_code=NO_SIMILARITY_FEATURES,
            reason="no usable column to define who is similar",
        )
        return out
    ref, basis = _reference(labels, reference_group)
    out["reference_group"] = ref
    out["reference_basis"] = basis
    if ref is None:
        out.update(
            reason_code=NO_REFERENCE_GROUP,
            reason=f"the reference group {reference_group!r} has no row with a decision",
        )
        return out
    rng = np.random.default_rng(random_state)
    idx = np.arange(n_rows)
    sampled = n_rows > sample_cap
    if sampled:
        idx = np.sort(rng.choice(n_rows, sample_cap, replace=False))
    out["sampled"] = bool(sampled)
    out["n_evaluated"] = int(len(idx))
    out["n_resamples"] = int(n_resamples)
    yv = y[idx]
    lv = labels[idx]
    index_v = np.asarray(frame.index)[idx]
    d2 = _squared_distances(_feature_matrix(frame, spec, n_rows, idx))
    kk = int(k)
    others = [str(g) for g in pd.unique(lv) if str(g) != ref]
    out["cost"] = {
        "rows_available": n_rows,
        "rows_evaluated": int(len(idx)),
        "sampled": bool(sampled),
        "sample_cap": int(sample_cap),
        "comparisons": len(others),
        "n_resamples": int(n_resamples),
        "model_calls": 0,
        "note": (
            f"label-free, no model call; the neighbour search ran on a seeded sample of "
            f"{len(idx)} of {n_rows} rows"
            if sampled
            else f"label-free, no model call; all {n_rows} rows were evaluated (cap {sample_cap})"
        ),
    }
    comparisons: List[Dict[str, Any]] = []
    for g in others:
        pool = np.flatnonzero((lv == g) | (lv == ref))
        is_g = lv[pool] == g
        n_g, n_r = int(is_g.sum()), int((~is_g).sum())
        entry: Dict[str, Any] = {"group": g, "n_rows": n_g, "n_reference_rows": n_r}
        if n_g < kk + 1 or n_r < kk:
            entry.update(
                reading="could_not_check",
                reason=(
                    f"each row needs {kk} neighbours in its own group and in the reference "
                    f"group; there are {n_g} rows in '{g}' and {n_r} in '{ref}'"
                ),
                p_value=float("nan"),
            )
            comparisons.append(entry)
            continue
        order = np.argsort(d2[np.ix_(pool, pool)], axis=1, kind="stable")
        yp = yv[pool]
        rows_g = np.flatnonzero(is_g)
        rate_own, rate_ref = _neighbour_rates(order[rows_g], is_g, yp == 1, kk)
        gap = rate_ref - rate_own
        unfav = yp[rows_g] == 0
        # Overlap: how much farther the k-th reference neighbour is than the
        # k-th own-group one. Where the reference group is sparse, its nearest
        # members are unlike the row and the comparison says little.
        dist = d2[np.ix_(pool[rows_g], pool)]
        k_own = np.sqrt(np.partition(dist[:, is_g], kk - 1, axis=1)[:, kk - 1])
        k_ref = np.sqrt(np.partition(dist[:, ~is_g], kk - 1, axis=1)[:, kk - 1])
        ratio = k_ref / np.maximum(k_own, 1e-12)
        overlap = {
            "median_distance_ratio": float(np.median(ratio)),
            "share_ratio_above_2": float(np.mean(ratio > 2.0)),
            "limit": SITUATION_MAX_DISTANCE_RATIO,
        }
        flag = unfav & (gap >= float(t) - 1e-12)
        # Conditional randomisation: each pooled row's chance of belonging to
        # the compared group, from its 2k nearest pooled neighbours.
        k_p = min(2 * kk, len(pool) - 1)
        near = order[:, :k_p]
        prop = (is_g[near].sum(axis=1) + 0.5) / (k_p + 1.0)
        # Each draw keeps the compared group's observed size: the n_g rows with
        # the largest log-odds plus logistic noise. Without noise and with a
        # threshold of zero this is a Bernoulli(prop) draw per row; fixing the
        # count conditions on the group sizes, as a permutation test does (an
        # unconditioned draw over-rejected with fixed group sizes).
        log_odds = np.log(prop) - np.log1p(-prop)
        null_gaps: List[float] = []
        null_flags: List[float] = []
        for _ in range(int(n_resamples)):
            score = log_odds + rng.logistic(size=len(pool))
            star = np.zeros(len(pool), dtype=bool)
            star[np.argpartition(-score, n_g - 1)[:n_g]] = True
            if int(star.sum()) < kk + 1 or int((~star).sum()) < kk:
                continue
            r_g = np.flatnonzero(star)
            o_s, r_s = _neighbour_rates(order[r_g], star, yp == 1, kk)
            gap_s = r_s - o_s
            un_s = yp[r_g] == 0
            null_gaps.append(float(gap_s.mean()))
            null_flags.append(
                float((un_s & (gap_s >= float(t) - 1e-12)).sum() / max(1, un_s.sum()))
            )
        mean_gap = float(gap.mean())
        n_unfav = int(unfav.sum())
        n_flag = int(flag.sum())
        entry.update(
            n_unfavourable=n_unfav,
            overlap=overlap,
            mean_gap=mean_gap,
            n_flagged=n_flag,
            flagged_share=(n_flag / n_unfav) if n_unfav else None,
            flagged_share_ci95=_wilson(n_flag, n_unfav),
            n_resamples_used=len(null_gaps),
            flagged=[
                {
                    "index": _plain(index_v[pool[rows_g[i]]]),
                    "gap": float(gap[i]),
                    "rate_own": float(rate_own[i]),
                    "rate_reference": float(rate_ref[i]),
                }
                for i in np.flatnonzero(flag)
            ],
        )
        if len(null_gaps) < 20:
            entry.update(
                reading="could_not_check",
                reason="too few redrawn label sets kept both groups large enough to compare",
                p_value=float("nan"),
            )
            comparisons.append(entry)
            continue
        ng = np.asarray(null_gaps)
        centre = float(ng.mean())
        extreme = int(np.sum(np.abs(ng - centre) >= abs(mean_gap - centre) - 1e-12))
        entry.update(
            null_mean_gap=centre,
            gap_adjusted=mean_gap - centre,
            gap_interval=[
                float(mean_gap - np.quantile(ng, 0.975)),
                float(mean_gap - np.quantile(ng, 0.025)),
            ],
            null_flagged_share=float(np.mean(null_flags)),
            test="conditional randomisation of the group labels, two-sided",
            p_value=(1.0 + extreme) / (len(ng) + 1.0),
        )
        comparisons.append(entry)
    adjusted = _holm([c["p_value"] for c in comparisons])
    # THE SMALLEST ADJUSTED P THE TEST CAN REACH, as fliptest_quantile reports it
    # (follow-up, 2026-11-29). With r redrawn label sets kept no p-value is below
    # 1 / (r + 1), and Holm multiplies the smallest one by the number of groups
    # tested. With the default 200 draws and eleven compared groups that floor is
    # 0.055, so no comparison could be shown at alpha 0.05: eleven groups each
    # disadvantaged at every draw all read not_shown. "Not shown" is a result only
    # where something could have been shown. Every comparison with a p-value is
    # in the Holm family, so every one counts here.
    tested = [c for c in comparisons if c["p_value"] == c["p_value"]]
    m_tested = len(tested)
    most_draws = max((int(c["n_resamples_used"]) for c in tested), default=0)
    min_adjusted = min(1.0, m_tested / (most_draws + 1.0)) if m_tested else None
    out["min_attainable_p_adjusted"] = min_adjusted
    underpowered = min_adjusted is not None and not min_adjusted < float(alpha)
    needed = int(math.floor(m_tested / float(alpha))) if m_tested else 0
    worst = "not_shown"
    for c, adj in zip(comparisons, adjusted):
        c["p_adjusted"] = adj
        if c.get("reading") == "could_not_check":
            continue
        if underpowered:
            c["reading"] = "could_not_check"
            c["reason"] = (
                f"with {most_draws} redrawn label set(s) the smallest p-value the test can "
                f"give is {1.0 / (most_draws + 1.0):.3g}, and Holm across {m_tested} compared "
                f"group(s) makes the smallest attainable adjusted p {min_adjusted:.3g}, not "
                f"below alpha {float(alpha):g}: no comparison could have been shown, so this "
                f"is not a finding either way (rows of '{c['group']}': mean gap "
                f"{c['mean_gap']:+.3f}, {c['null_mean_gap']:+.3f} expected with no link). "
                f"Run at least {needed} resamples"
            )
            continue
        ov = c["overlap"]["median_distance_ratio"]
        if ov >= SITUATION_MAX_DISTANCE_RATIO:
            c["reading"] = "could_not_check"
            c["reason"] = (
                f"the groups overlap too little: for the median row of '{c['group']}' the "
                f"{kk}th most similar '{ref}' row is {ov:.1f} times as far as the {kk}th most "
                f"similar own-group row (limit {SITUATION_MAX_DISTANCE_RATIO:g}), so the "
                "reference neighbours are not alike and the gap "
                f"({c['gap_adjusted']:+.3f} after the null) is not read"
            )
            continue
        if adj < float(alpha) and c["gap_adjusted"] > 0:
            c["reading"] = "worse_than_similar_reference"
            worst = c["reading"]
        elif adj < float(alpha):
            c["reading"] = "better_than_similar_reference"
            if worst == "not_shown":
                worst = c["reading"]
        else:
            c["reading"] = "not_shown"
        c["reason"] = (
            f"rows of '{c['group']}': their {kk} most similar '{ref}' neighbours were favoured "
            f"{c['mean_gap']:+.3f} more often on average than their {kk} most similar own-group "
            f"neighbours ({c['null_mean_gap']:+.3f} expected with no link between group and "
            f"decision, Holm p = {adj:.3g}); {c['n_flagged']} of {c['n_unfavourable']} rows "
            f"with the unfavourable decision flagged at t = {float(t):g}"
        )
    if not comparisons:
        out.update(
            reason_code=NO_COMPARED_GROUP,
            reason=f"no group other than the reference group '{ref}' has a row with a decision",
        )
        return out
    if all(c["reading"] == "could_not_check" for c in comparisons):
        worst = "could_not_check"
    out.update(available=True, comparisons=comparisons, reading=worst)
    return out


def _plain(v: Any) -> Any:
    """A numpy scalar as its Python value, so a result serialises."""
    return v.item() if isinstance(v, np.generic) else v


def _decision_scale(scores: np.ndarray) -> str:
    """``binary`` for 0/1 scores, ``probability`` for scores in [0, 1], else ``raw``."""
    finite = scores[np.isfinite(scores)]
    if finite.size and set(np.unique(finite)) <= {0.0, 1.0}:
        return "binary"
    if finite.size and float(finite.min()) >= 0.0 and float(finite.max()) <= 1.0:
        return "probability"
    return "raw"


def _quantile_map(values: pd.Series, reference: pd.Series) -> np.ndarray:
    """Each value moved to the same quantile of ``reference`` (missing stays missing).

    The quantile of a value is its mid-rank in its own group; the reference
    quantile is read with the inverted empirical distribution, so every mapped
    value is one the reference group actually holds.
    """
    v = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    ref = pd.to_numeric(reference, errors="coerce").to_numpy(dtype=float)
    return _quantile_map_array(v, ref[np.isfinite(ref)])


def _quantile_map_array(v: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """:func:`_quantile_map` on arrays; ``ref`` holds only present values."""
    from scipy.stats import rankdata

    out = np.full(len(v), np.nan)
    present = np.isfinite(v)
    if not present.any() or ref.size == 0:
        return out
    q = (rankdata(v[present], method="average") - 0.5) / float(present.sum())
    out[present] = np.quantile(ref, q, method="inverted_cdf")
    return out


def _stratified_sample(
    labels: np.ndarray, max_rows: int, floor: int, rng: np.random.Generator
) -> Tuple[np.ndarray, bool]:
    """At most ``max_rows`` labelled rows, each group's share kept above a floor.

    Rows labelled ``"missing"`` are never drawn. Returns sorted positions and
    whether a sample was drawn. The cap is hard: the floor shrinks when there
    are more groups than ``max_rows / floor``.
    """
    keep = np.flatnonzero(labels != "missing")
    if len(keep) <= int(max_rows):
        return keep, False
    groups = {str(g): keep[labels[keep] == g] for g in pd.unique(labels[keep])}
    floor_eff = min(int(floor), int(max_rows) // len(groups))
    base = {g: min(len(ix), floor_eff) for g, ix in groups.items()}
    rest = int(max_rows) - sum(base.values())
    spare = sum(len(ix) - base[g] for g, ix in groups.items())
    alloc = {
        g: min(len(ix), base[g] + (int(rest * (len(ix) - base[g]) // spare) if spare else 0))
        for g, ix in groups.items()
    }
    # Rounding leaves a few rows; they go to the largest groups with rows to spare.
    left = int(max_rows) - sum(alloc.values())
    for g in sorted(groups, key=lambda h: -len(groups[h])):
        add = min(left, len(groups[g]) - alloc[g])
        alloc[g] += add
        left -= add
    take = [rng.choice(ix, alloc[g], replace=False) for g, ix in groups.items()]
    return np.sort(np.concatenate(take)), True


def fliptest_quantile(
    df: pd.DataFrame,
    group_column: Any,
    predict: Optional[Callable[[pd.DataFrame], Any]],
    *,
    reference_group: Any = None,
    model_features: Optional[Sequence[Any]] = None,
    hold_columns: Iterable[Any] = (),
    threshold: float = 0.5,
    alpha: float = 0.05,
    min_group_rows: int = FLIP_MIN_GROUP_ROWS,
    n_permutations: int = FLIP_PERMUTATIONS,
    max_rows: int = FLIP_MAX_ROWS,
    batch_rows: int = FLIP_BATCH_ROWS,
    random_state: int = 0,
) -> Dict[str, Any]:
    """A FlipTest whose counterparts come from per-group quantile mapping.

    After Black, Yeom and Fredrikson (FAT* 2020): each member of a compared
    group gets a counterpart in the reference group, the model scores both,
    and the members whose decision differs form the flipset. FlipTest finds
    counterparts by optimal transport; here every numeric model input that is
    not held fixed is moved on its own to the same quantile of the reference
    group, so features that differ between the groups move with the group and
    the counterpart stays inside the reference group's observed values. The
    protected attribute, when the model takes it, is set to the reference
    group. Declared legitimate variables belong in ``hold_columns``: a
    difference in them is accepted, so it is not moved. A category has no
    order to map by and is kept as observed; the result names it.

    Per compared group: the flipset size and share (Wilson interval), the
    positive flips (unfavourable for the member, favourable for the
    counterpart) and the negative ones, and the net flip rate (positive less
    negative, over the group's rows) tested against random splits of the
    pooled rows mapped the same way: two samples of one distribution differ,
    and the mapping moves every counterpart by that difference at once, so
    the flips of one run are not independent and a sign test would not hold
    its level. Holm across compared groups, and how far each moved feature
    shifted on average for the positive and the negative flips.

    The cost is bounded. Above ``max_rows`` rows the reading runs on a seeded
    sample stratified by group (each group keeps at least
    ``FLIP_SAMPLE_FLOOR`` rows, or all it has, while the cap allows) and says
    so. The model then scores the sampled rows once, each compared group's
    counterparts once, and each compared group's rows once per permutation,
    in calls of at most ``batch_rows`` rows (or one permutation, if a group
    is larger). The compared groups hold at most ``max_rows`` rows together,
    so with the defaults at most 1,000 + 100 x 1,000 = 101,000 rows are
    scored in all, whatever the frame's size or the number of groups;
    ``cost`` gives the estimate before the run and what was scored.

    Args:
        df: The rows.
        group_column: The protected attribute.
        predict: The model: takes a frame of ``model_features`` (or ``df``)
            and returns one score per row. None reads ``could_not_check``.
        reference_group: The group counterparts are drawn from; default the
            largest.
        model_features: The columns ``predict`` takes, in its order.
        hold_columns: Columns never moved (declared legitimate variables).
        threshold: Decision threshold for probability scores.
        alpha: Level of the permutation test.
        min_group_rows: Rows a compared group needs.
        n_permutations: Random splits behind the p-value (default 99).
        max_rows: Rows the reading runs on at most (default 1,000).
        batch_rows: Rows per model call for the permuted counterparts.
        random_state: Seed of the sample and of the splits.

    Returns:
        ``available``, ``method``, ``attribute``, ``reference_group``,
        ``reference_basis``, ``moved``, ``held``, ``not_moved`` (with
        reasons), ``score_scale``, ``model_calls``, ``cost`` (``rows_available``,
        ``rows_used``, ``sampled``, ``max_rows``, ``n_permutations``,
        ``batch_rows``, ``estimated_rows_scored``, ``rows_scored``,
        ``model_calls``, ``largest_call_rows``, ``note``) and ``comparisons`` (per
        compared group: ``n_rows``, ``n_flipped``, ``flip_rate``,
        ``flip_rate_ci95``, ``n_positive``, ``n_negative``,
        ``net_flip_rate``, ``null_net_flip_interval``, ``p_value``,
        ``p_adjusted``, ``shifts`` and
        ``reading``: ``counterparts_favoured``, ``counterparts_disfavoured``,
        ``not_shown`` or ``could_not_check``), the overall ``reading`` and
        ``statement``.
    """
    from ._statistics import validate_alpha, validate_parameter

    alpha = validate_alpha(alpha, fn="fliptest_quantile")
    # A NaN threshold made every decision 0, 0 flips either way and p 1.0, read as
    # not_shown (P2 audit, 2026-11-29).
    threshold = validate_parameter(threshold, "threshold", fn="fliptest_quantile")
    if int(max_rows) < 2 or int(batch_rows) < 1 or int(n_permutations) < 0:
        raise ValueError("max_rows must be at least 2, batch_rows at least 1, n_permutations >= 0")
    rng = np.random.default_rng(random_state)
    out: Dict[str, Any] = {
        "available": False,
        "method": "fliptest_quantile",
        "method_source": (
            "after Black, Yeom and Fredrikson (FAT* 2020), with counterparts by per-feature "
            "quantile mapping instead of optimal transport"
        ),
        "attribute": str(group_column),
        "alpha": float(alpha),
        "statement": _FT_STATEMENT,
    }
    if predict is None:
        out.update(
            reason_code=NO_MODEL_ACCESS,
            reason="the FlipTest asks the model about each counterpart and needs query access "
            "to it (a predict function or endpoint)",
        )
        return out
    if group_column not in df.columns:
        out.update(reason_code=NO_REFERENCE_GROUP, reason=f"{group_column!r} is not a column")
        return out
    cols = [str(c) for c in (model_features if model_features is not None else df.columns)]
    absent = [c for c in cols if c not in df.columns]
    if absent:
        raise ValueError(f"model_features {absent} are not columns of the frame")
    labels = _group_labels(df, group_column, len(df))
    ref, basis = _reference(labels, reference_group)
    out["reference_group"] = ref
    out["reference_basis"] = basis
    if ref is None:
        out.update(
            reason_code=NO_REFERENCE_GROUP,
            reason=f"the reference group {reference_group!r} has no row",
        )
        return out
    # A separate seed for the sample, so a frame under the cap keeps the
    # permutations it had before the cap existed.
    rows_available = int(len(df))
    take, sampled = _stratified_sample(
        labels, int(max_rows), FLIP_SAMPLE_FLOOR, np.random.default_rng([int(random_state), 7])
    )
    if sampled:
        df = df.iloc[take]
        labels = labels[take]
    cost: Dict[str, Any] = {
        "rows_available": rows_available,
        "rows_used": int(len(df)),
        "sampled": bool(sampled),
        "max_rows": int(max_rows),
        "n_permutations": int(n_permutations),
        "batch_rows": int(batch_rows),
        "estimated_rows_scored": None,
        "rows_scored": 0,
        "model_calls": 0,
        "largest_call_rows": 0,
        "note": (
            f"the reading ran on a seeded sample of {len(df)} of {rows_available} rows, "
            f"stratified by group (each group keeps at least {FLIP_SAMPLE_FLOOR} rows, or all it "
            "has, while the cap allows)"
            if sampled
            else f"all {rows_available} rows were used (cap {int(max_rows)})"
        ),
    }
    out["cost"] = cost

    def _score(frame: pd.DataFrame) -> np.ndarray:
        cost["model_calls"] += 1
        cost["rows_scored"] += int(len(frame))
        cost["largest_call_rows"] = max(cost["largest_call_rows"], int(len(frame)))
        return np.asarray(predict(frame), dtype=float).ravel()

    held = {str(c) for c in hold_columns}
    moved: List[str] = []
    not_moved: List[Dict[str, str]] = []
    for c in cols:
        if c == str(group_column):
            continue
        if c in held:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            moved.append(c)
        else:
            not_moved.append(
                {
                    "feature": c,
                    "reason": "a category has no order to map by quantile; kept as observed",
                }
            )
    out.update(moved=moved, held=sorted(held & set(cols)), not_moved=not_moved)
    sizes = {str(g): int((labels == g).sum()) for g in pd.unique(labels) if str(g) != "missing"}
    per_rows = 1 + (int(n_permutations) if moved else 0)
    cost["estimated_rows_scored"] = int(len(df)) + sum(
        n * per_rows for g, n in sizes.items() if g != ref and n >= int(min_group_rows)
    )
    base = _score(df[cols].copy())
    calls = 1
    if len(base) != len(df):
        raise ValueError(f"predict returned {len(base)} scores for {len(df)} rows")
    scale = _decision_scale(base)
    out["score_scale"] = scale
    if scale == "raw":
        out.update(
            reason_code=NO_DECISIONS,
            model_calls=calls,
            reason="the model returns unbounded scores; the FlipTest compares decisions and "
            "would need an assumed threshold, so it is not run",
        )
        return out

    def _dec(s: np.ndarray) -> np.ndarray:
        return s if scale == "binary" else (s >= float(threshold)).astype(float)

    base_dec = _dec(base)
    ref_mask = labels == ref
    comparisons: List[Dict[str, Any]] = []
    for g in [str(v) for v in pd.unique(labels) if str(v) not in (ref, "missing")]:
        mask = labels == g
        n_g = int(mask.sum())
        entry: Dict[str, Any] = {"group": g, "n_rows": n_g}
        if n_g < int(min_group_rows):
            entry.update(
                reading="could_not_check",
                reason=f"'{g}' has {n_g} rows; the FlipTest reads a group from {min_group_rows}",
                p_value=float("nan"),
            )
            comparisons.append(entry)
            continue
        cf = df.loc[mask, cols].copy()
        for c in moved:
            cf[c] = _quantile_map(df.loc[mask, c], df.loc[ref_mask, c])
        if str(group_column) in cols:
            cf[str(group_column)] = df.loc[ref_mask, group_column].iloc[0]
        cf_scores = _score(cf)
        calls += 1
        if len(cf_scores) != n_g:
            raise ValueError(f"predict returned {len(cf_scores)} scores for {n_g} counterparts")
        b = base_dec[mask]
        c_dec = _dec(cf_scores)
        pos = (b == 0) & (c_dec == 1)
        neg = (b == 1) & (c_dec == 0)
        n_pos, n_neg = int(pos.sum()), int(neg.sum())
        n_flip = n_pos + n_neg
        shifts = []
        for c in moved:
            orig = pd.to_numeric(df.loc[mask, c], errors="coerce").to_numpy(dtype=float)
            delta = cf[c].to_numpy(dtype=float) - orig
            shifts.append(
                {
                    "feature": c,
                    "mean_shift": float(np.nanmean(delta)) if np.isfinite(delta).any() else None,
                    "mean_shift_positive_flips": float(np.nanmean(delta[pos]))
                    if np.isfinite(delta[pos]).any()
                    else None,
                    "mean_shift_negative_flips": float(np.nanmean(delta[neg]))
                    if np.isfinite(delta[neg]).any()
                    else None,
                }
            )
        net = (n_pos - n_neg) / n_g
        # The null: the same mapping between random splits of the pooled rows.
        # Two samples of one distribution still differ, and the mapping moves
        # every counterpart by that difference at once, so flips within a run
        # are not independent; the permutation carries that. The attribute
        # itself is never set in a permuted run, so its direct effect counts
        # only in the observed run.
        pool = np.flatnonzero(mask | ref_mask)
        null_net = np.zeros(int(n_permutations))
        if moved and int(n_permutations) > 0:
            values = {c: pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) for c in moved}
            picks = []
            mapped: Dict[str, List[np.ndarray]] = {c: [] for c in moved}
            for _ in range(int(n_permutations)):
                perm = rng.permutation(pool)
                g_star, r_star = perm[:n_g], perm[n_g:]
                picks.append(g_star)
                for c in moved:
                    r_vals = values[c][r_star]
                    mapped[c].append(
                        _quantile_map_array(values[c][g_star], r_vals[np.isfinite(r_vals)])
                    )
            per_call = max(1, int(batch_rows) // n_g)
            chunks: List[np.ndarray] = []
            for lo in range(0, len(picks), per_call):
                rows = np.concatenate(picks[lo : lo + per_call])
                big = df[cols].iloc[rows].reset_index(drop=True)
                for c in moved:
                    big[c] = np.concatenate(mapped[c][lo : lo + per_call])
                part = _score(big)
                calls += 1
                if part.size != len(rows):
                    raise ValueError(f"predict returned {part.size} scores for {len(rows)} rows")
                chunks.append(part)
            null_scores = np.concatenate(chunks)
            d_s = _dec(null_scores).reshape(len(picks), n_g)
            b_s = base_dec[np.asarray(picks)]
            null_net = (
                ((b_s == 0) & (d_s == 1)).sum(axis=1) - ((b_s == 1) & (d_s == 0)).sum(axis=1)
            ) / n_g
        extreme = int(np.sum(np.abs(null_net) >= abs(net) - 1e-12))
        entry.update(
            n_flipped=n_flip,
            flip_rate=n_flip / n_g,
            flip_rate_ci95=_wilson(n_flip, n_g),
            n_positive=n_pos,
            n_negative=n_neg,
            net_flip_rate=net,
            null_net_flip_interval=[
                float(np.quantile(null_net, 0.025)),
                float(np.quantile(null_net, 0.975)),
            ]
            if null_net.size
            else None,
            test="permutation of the group labels over the pooled rows, net flip rate, two-sided",
            n_permutations=int(n_permutations),
            p_value=(1.0 + extreme) / (null_net.size + 1.0) if net != 0 else 1.0,
            shifts=shifts,
        )
        comparisons.append(entry)
    out["model_calls"] = calls
    if not comparisons:
        out.update(
            reason_code=NO_COMPARED_GROUP,
            reason=f"no group other than the reference group '{ref}' has a row",
        )
        return out
    adjusted = _holm([row["p_value"] for row in comparisons])
    # THE SMALLEST ADJUSTED P THE TEST CAN REACH (P2 audit, 2026-11-29). With
    # n_permutations draws no p-value is below 1 / (n_permutations + 1), and Holm
    # multiplies the smallest one by the number of groups tested. With the
    # default 99 draws and five or more compared groups that floor is 0.05, so no
    # comparison could ever be shown at alpha 0.05: six groups with about 90
    # positive flips and none negative each all read not_shown. Without a single
    # draw no test ran at all, and p 1.0 was read the same way. "Not shown" is a
    # result only where something could have been shown.
    m_tested = sum(1 for row in comparisons if row["p_value"] == row["p_value"])
    p_floor = 1.0 / (int(n_permutations) + 1.0)
    min_adjusted = min(1.0, m_tested * p_floor) if m_tested else None
    out["min_attainable_p_adjusted"] = min_adjusted
    underpowered = min_adjusted is not None and not min_adjusted < float(alpha)
    needed = int(math.floor(m_tested / float(alpha))) if m_tested else 0
    worst = "not_shown"
    for row, adj in zip(comparisons, adjusted):
        row["p_adjusted"] = adj
        if row.get("reading") == "could_not_check":
            continue
        if underpowered:
            row["reading"] = "could_not_check"
            row["reason"] = (
                f"with {int(n_permutations)} permutation(s) the smallest p-value the test can "
                f"give is {p_floor:.3g}, and Holm across {m_tested} compared group(s) makes the "
                f"smallest attainable adjusted p {min_adjusted:.3g}, not below alpha "
                f"{float(alpha):g}: no comparison could have been shown, so this is not a "
                f"finding either way ({row['n_positive']} would be favoured and "
                f"{row['n_negative']} would not, of {row['n_rows']} rows of "
                f"'{row['group']}'). Run at least {needed} permutations"
            )
            continue
        if adj < float(alpha) and row["n_positive"] > row["n_negative"]:
            row["reading"] = "counterparts_favoured"
            worst = row["reading"]
        elif adj < float(alpha):
            row["reading"] = "counterparts_disfavoured"
            if worst == "not_shown":
                worst = row["reading"]
        else:
            row["reading"] = "not_shown"
        row["reason"] = (
            f"{row['n_flipped']} of {row['n_rows']} rows of '{row['group']}' change decision as their "
            f"'{ref}' counterpart: {row['n_positive']} would be favoured, {row['n_negative']} would "
            f"not (Holm p = {adj:.3g})"
        )
    if all(row["reading"] == "could_not_check" for row in comparisons):
        worst = "could_not_check"
    out.update(available=True, comparisons=comparisons, reading=worst)
    return out
