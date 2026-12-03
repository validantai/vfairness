"""Bias detection when the protected attribute is not in the data (G-08).

WHY THIS MODULE EXISTS
----------------------
Every other check in ``bias_detection`` compares groups of a protected
attribute that is a column of the frame. In Europe that column is usually
missing: ethnicity, religion or disability are rarely collected, and where they
are, they are special-category data under GDPR Art. 9. Before this module the
library could only warn that no protected attribute was given. It now offers
three tiers, in the order a user should reach for them.

Tier 1, nothing extra needed (:func:`attribute_free_scan`):

* :func:`bias_aware_clustering` reimplements the hierarchical bias-aware
  clustering (HBAC) of Misztal-Radecka and Indurkhya (2021) as specified by
  Holstege et al. (IASEAI 2026, arXiv 2502.01713) for the Dutch student-finance
  audit: on 80% of the rows, the cluster with the highest spread of the bias
  metric is bisected (k-means on numeric features, k-modes when every feature
  is categorical); a split is kept when both halves reach ``n_min`` rows and one
  half is served at least as badly as the parent; on the other 20%, each
  cluster is compared with the rest (Pearson's chi-squared for a 0/1 metric,
  Welch's t-test otherwise), Bonferroni over the clusters.
* the subgroup search of G-01 (``scan_subgroups``) with no protected attribute,
  where it is installed.

Both report REGIONS SERVED WORSE, described by their feature profile. They are
never labelled as protected groups: whether a protected group is over-represented
in a region cannot be read from data that does not hold the attribute.

Tier 2, membership probabilities from a calibrated source the user supplies
(:func:`proxy_weighted_disparity`): the weighted estimator of Chen, Kallus, Mao,
Svacha and Udell (FAT* 2019) beside the partial-identification bounds of
Kallus, Mao and Zhou (Management Science 2022). The result is an INTERVAL,
never a point: the weighted estimate is unbiased only if the outcome and the
group are independent given the proxies, which is the assumption a proxy
cannot check. A thresholded proxy (each row assigned its most likely group) is
never used as the group, and probabilities that look thresholded are refused.

Tier 3, a small subsample carrying the true attribute
(:func:`ppi_corrected_disparity`): prediction-powered inference corrects the
proxy-based estimate with its measured error on the labelled rows, and checks
the calibration the tier-2 bounds rely on.

Tiers 2 and 3 process inferred special-category data, so they run only with a
necessity record (:func:`necessity_record_status`, the record of G-11: purpose,
why other data including synthetic or anonymised data does not suffice,
pseudonymisation, who has access, retention and the deletion date). The library
checks that the record is complete and not past its deletion date; it cannot
check that what it says is true.

WHAT THIS MODULE NEVER DOES
---------------------------
It ships no reference table and never infers membership itself: there is no
surname, first-name or geocoding table here, US or otherwise, and no fallback
to one. No European BISG equivalent or non-US reference table was found by the
bias detection research (2026); a US table applied to a European population is
a different population and its probabilities are not calibrated there.

References:
    - Misztal-Radecka, J., & Indurkhya, B. (2021). Bias-aware hierarchical
      clustering for detecting the discriminated groups of users in
      recommendation systems. Information Processing & Management 58(3).
    - Holstege, F., Jorgensen, M., Padh, K., Parie, J., Prorokovic, J.,
      Persson, L., & Snoek, J. (2026). Auditing a Dutch public sector risk
      profiling algorithm using an unsupervised bias detection tool. IASEAI.
    - Chen, J., Kallus, N., Mao, X., Svacha, G., & Udell, M. (2019). Fairness
      under unawareness: assessing disparity when protected class is
      unobserved. FAT*.
    - Kallus, N., Mao, X., & Zhou, A. (2022). Assessing algorithmic fairness
      with unobserved protected class using data combination. Management
      Science 68(3).
    - Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T.
      (2023). Prediction-powered inference. Science 382.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from vfairness._favourable import free_text_is_absent
from vfairness.exceptions import ConfigurationError

from .model_error import (
    MEASURED_IN_DECISIONS,
    MEASURED_IN_LABELS,
    STATUS_COULD_NOT_CHECK,
    STATUS_MEASURED,
)
from .model_error import _coded as _coded_outcome

__all__ = [
    "ROUTE_LABEL",
    "NECESSITY_FIELDS",
    "necessity_record_status",
    "bias_aware_clustering",
    "attribute_free_scan",
    "proxy_weighted_disparity",
    "ppi_corrected_disparity",
]

#: What tier 1 reports, in the words every reader must see.
ROUTE_LABEL = "regions served worse, not protected groups"

#: The fields a necessity record must fill before tiers 2 and 3 run (G-11).
NECESSITY_FIELDS = (
    "purpose",
    "why_other_data_insufficient",
    "pseudonymisation",
    "access",
    "retention",
    "deletion_date",
)

_TIER1_STATEMENT = (
    "Regions served worse are described by the features in the data. They are not "
    "protected groups: this data holds no protected attribute, so whether any protected "
    "group is over-represented in a region cannot be read from it. A region not found is "
    "not evidence that no group is served worse."
)


# ---------------------------------------------------------------------------
# Necessity record (G-11)
# ---------------------------------------------------------------------------


def _canonical_sha256(record: Mapping[str, Any]) -> str:
    """SHA-256 of the record as sorted, compact JSON (UTF-8, no ASCII escaping)."""
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def necessity_record_status(
    record: Optional[Mapping[str, Any]], *, as_of: Optional[_dt.date] = None
) -> Dict[str, Any]:
    """Whether a necessity record lets inferred special-category data be processed.

    Args:
        record: The record: every field of :data:`NECESSITY_FIELDS` as a
            non-empty string, ``deletion_date`` as an ISO date (``YYYY-MM-DD``).
            Other keys (the attribute, the legal basis) are kept in the hash.
        as_of: The day the processing happens (default: today, UTC).

    Returns:
        ``{valid, present, missing, deletion_date, expired, sha256, reason}``.
        ``valid`` is True only for a complete record whose deletion date has not
        passed. ``sha256`` is the hash of the canonical JSON of the whole
        record, so a result can name the record it ran under. The library
        checks completeness and the date; it cannot check that the record is
        true.
    """
    today = as_of or _dt.datetime.now(_dt.timezone.utc).date()
    out: Dict[str, Any] = {
        "valid": False,
        "present": False,
        "missing": list(NECESSITY_FIELDS),
        "deletion_date": None,
        "expired": None,
        "sha256": None,
        "reason": "no necessity record was given",
    }
    if not isinstance(record, Mapping) or not record:
        return out
    out["present"] = True
    # A field spelled as absence is empty (G2 audit, 2026-12-01): 'nan' is what
    # pandas writes for an empty cell, and a record of six 'nan' fields read as
    # "complete". The fields are free text, so the free-text rule decides (G2-R
    # re-audit, 2026-12-01): the group-label rule kept 'N/A' as a label (North
    # America), and a record whose every field said 'N/A' read as complete.
    missing = [f for f in NECESSITY_FIELDS if free_text_is_absent(record.get(f))]
    out["missing"] = missing
    try:
        out["sha256"] = _canonical_sha256(record)
    except (TypeError, ValueError):
        out["reason"] = "the necessity record holds values that are not plain JSON"
        return out
    if missing:
        out["reason"] = "the necessity record leaves empty: " + ", ".join(missing)
        return out
    # The whole field is the date: cutting it at ten characters read
    # "2099-06-30 maybe never" as a date. A full ISO timestamp still reads.
    text = str(record["deletion_date"]).strip()
    try:
        try:
            deletion = _dt.date.fromisoformat(text)
        except ValueError:
            deletion = _dt.datetime.fromisoformat(text).date()
    except ValueError:
        out["reason"] = "the deletion date is not a date (YYYY-MM-DD)"
        return out
    out["deletion_date"] = deletion.isoformat()
    out["expired"] = bool(deletion < today)
    if out["expired"]:
        out["reason"] = (
            f"the deletion date {deletion.isoformat()} has passed, so the data must be deleted, "
            "not processed"
        )
        return out
    out["valid"] = True
    out["reason"] = "complete, deletion date not passed"
    return out


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _check_alpha(fn: str, alpha: float) -> None:
    if not (0.0 < float(alpha) < 1.0):
        raise ConfigurationError(f"{fn}: alpha={alpha!r} must lie strictly in (0, 1)")


#: The fewest bootstrap draws a percentile interval is read from. The floor
#: ``poststratified_disparity`` and ``llm.invariance`` already hold: below it
#: the 2.5% and 97.5% percentiles rest on a handful of draws each.
MIN_BOOTSTRAP = 100


def _check_n_bootstrap(fn: str, n_bootstrap: Any) -> int:
    """Refuse a draw count a percentile interval cannot be read from (P2 audit, 2026-11-29).

    Nothing checked it: ``n_bootstrap=5`` returned a "95%" interval from five
    draws and declared a difference shown, 0 raised an IndexError in
    ``ppi_corrected_disparity`` and silently made the interval equal to the
    identification bounds (no sampling error at all) in
    ``proxy_weighted_disparity``.
    """
    if (
        isinstance(n_bootstrap, (bool, np.bool_))
        or not isinstance(n_bootstrap, (int, np.integer))
        or int(n_bootstrap) < MIN_BOOTSTRAP
    ):
        raise ConfigurationError(
            f"{fn}: n_bootstrap={n_bootstrap!r} must be an integer of at least {MIN_BOOTSTRAP}"
        )
    return int(n_bootstrap)


def _metric(
    df: pd.DataFrame,
    fn: str,
    outcome: Optional[str],
    prediction: Optional[str],
    metric: Optional[str],
    rate: str,
    favourable_values: Optional[Mapping[str, Any]],
) -> Tuple[Optional[np.ndarray], Dict[str, Any], Optional[str]]:
    """Per-row metric (higher is worse), its description, or a refusal reason."""
    for col in (outcome, prediction, metric):
        if col is not None and col not in df.columns:
            raise ConfigurationError(f"{fn}: {col!r} is not a column of the frame")
    if metric is not None:
        values = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=float)
        return (
            values,
            {
                "kind": "supplied",
                "column": metric,
                "higher_is_worse": True,
                "favourable_value": None,
                "direction_basis": "declared: the supplied metric is higher where served worse",
                "measured_in": None,
            },
            None,
        )
    if rate == "selection":
        col = prediction if prediction is not None else outcome
        if col is None:
            raise ConfigurationError(f"{fn}: pass an outcome, a prediction or a metric column")
        # The shared coder words its refusal for an error rate; a selection rate
        # reads the decision alone, so a constant decision is refused in its own
        # words (R-02 re-audit, 2026-11-30).
        n_values = len(pd.unique(df[col].dropna()))
        if n_values != 2:
            return (
                None,
                {},
                f"'{col}' holds {n_values} distinct value(s); a selection rate needs a "
                "two-valued decision",
            )
        coded, fav, basis, why = _coded_outcome(df[col], col, favourable_values)
        if coded is None:
            return None, {}, why
        return (
            1.0 - coded,
            {
                "kind": "adverse_decision",
                "column": col,
                "higher_is_worse": True,
                "favourable_value": fav,
                "direction_basis": basis,
                "measured_in": MEASURED_IN_DECISIONS
                if prediction is not None
                else MEASURED_IN_LABELS,
            },
            None,
        )
    if rate == "error":
        if outcome is None or prediction is None:
            raise ConfigurationError(
                f"{fn}: rate='error' compares decisions with recorded labels; pass both "
                "outcome and prediction"
            )
        y, fav_y, basis, why = _coded_outcome(df[outcome], outcome, favourable_values)
        if y is None:
            return None, {}, why
        d, fav_d, _b, why = _coded_outcome(df[prediction], prediction, favourable_values)
        if d is None:
            return None, {}, why
        err = np.where(np.isnan(y) | np.isnan(d), np.nan, (y != d).astype(float))
        return (
            err,
            {
                "kind": "error",
                "column": prediction,
                "label_column": outcome,
                "higher_is_worse": True,
                "favourable_value": fav_d,
                "direction_basis": basis,
                "measured_in": MEASURED_IN_DECISIONS,
            },
            None,
        )
    raise ConfigurationError(f"{fn}: rate={rate!r} must be 'selection' or 'error'")


def _metric_columns(desc: Mapping[str, Any]) -> str:
    """The column(s) a row needs a value in to carry the metric, for a reason text."""
    if desc.get("label_column") is not None:
        return f"'{desc.get('column')}' or '{desc['label_column']}'"
    return f"'{desc.get('column')}'"


def _is_categorical(s: pd.Series, max_levels: int) -> bool:
    if s.dtype == bool or not pd.api.types.is_numeric_dtype(s):
        return True
    return int(s.nunique(dropna=True)) <= min(max_levels, 10)


# ---------------------------------------------------------------------------
# Tier 1: hierarchical bias-aware clustering (HBAC)
# ---------------------------------------------------------------------------


class _Space:
    """The feature space the clustering works in, fitted on the search rows."""

    def __init__(
        self,
        df: pd.DataFrame,
        cols: Sequence[str],
        fit_rows: np.ndarray,
        max_levels: int,
    ) -> None:
        self.numeric: List[str] = []
        self.categorical: List[str] = []
        self.skipped: List[Dict[str, str]] = []
        self.levels: Dict[str, List[Any]] = {}
        self.mean: Dict[str, float] = {}
        self.std: Dict[str, float] = {}
        fit = df.iloc[fit_rows]
        for c in cols:
            s = df[c]
            if s.notna().sum() == 0:
                self.skipped.append({"column": c, "reason": "every value is missing"})
                continue
            if _is_categorical(s, max_levels):
                levels = sorted(pd.unique(s.dropna()).tolist(), key=str)
                if len(levels) > max_levels:
                    self.skipped.append(
                        {
                            "column": c,
                            "reason": f"{len(levels)} levels, more than max_levels={max_levels}",
                        }
                    )
                    continue
                if len(levels) < 2:
                    self.skipped.append({"column": c, "reason": "one value only"})
                    continue
                self.categorical.append(c)
                self.levels[c] = levels
            else:
                v = pd.to_numeric(fit[c], errors="coerce")
                sd = float(v.std(ddof=0))
                if not math.isfinite(sd) or sd <= 0.0:
                    self.skipped.append({"column": c, "reason": "no spread"})
                    continue
                self.numeric.append(c)
                self.mean[c] = float(v.mean())
                self.std[c] = sd
        self.kind = "kmodes" if self.categorical and not self.numeric else "kmeans"

    @property
    def used(self) -> List[str]:
        return self.numeric + self.categorical

    def codes(self, df: pd.DataFrame) -> np.ndarray:
        """Categorical codes (missing as its own code -1), for k-modes."""
        out = np.empty((len(df), len(self.categorical)), dtype=np.int64)
        for j, c in enumerate(self.categorical):
            lv = {v: i for i, v in enumerate(self.levels[c])}
            out[:, j] = [lv.get(v, -1) for v in df[c].tolist()]
        return out

    def matrix(self, df: pd.DataFrame) -> np.ndarray:
        """z-scored numeric (missing at the mean) and one-hot categorical columns."""
        parts: List[np.ndarray] = []
        for c in self.numeric:
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            z = (v - self.mean[c]) / self.std[c]
            parts.append(np.nan_to_num(z, nan=0.0)[:, None])
        for c in self.categorical:
            vals = df[c].to_numpy()
            parts.append(np.stack([(vals == lv) for lv in self.levels[c]], axis=1).astype(float))
        if not parts:
            return np.zeros((len(df), 0))
        return np.hstack(parts)


def _kmeans2(
    x: np.ndarray, rng: np.random.Generator, n_init: int = 3, iters: int = 50
) -> Tuple[np.ndarray, np.ndarray]:
    """Two-means with k-means++ seeding; returns (labels, centres)."""
    best: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
    n = x.shape[0]
    for _ in range(n_init):
        first = x[int(rng.integers(n))]
        d2 = ((x - first) ** 2).sum(axis=1)
        total = float(d2.sum())
        if total <= 0.0:
            return np.zeros(n, dtype=int), np.vstack([first, first])
        second = x[int(rng.choice(n, p=d2 / total))]
        centres = np.vstack([first, second]).astype(float)
        labels = np.zeros(n, dtype=int)
        for _it in range(iters):
            dist = ((x[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
            new = dist.argmin(axis=1)
            if _it > 0 and np.array_equal(new, labels):
                break
            labels = new
            for k in (0, 1):
                if (labels == k).any():
                    centres[k] = x[labels == k].mean(axis=0)
        inertia = float(((x - centres[labels]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, labels.copy(), centres.copy())
    assert best is not None
    return best[1], best[2]


def _kmodes2(x: np.ndarray, iters: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """Two-modes (Huang 1998) with the density-and-distance seeding of Cao et al. (2009)."""
    n, d = x.shape
    dens = np.zeros(n)
    for j in range(d):
        _vals, inv, counts = np.unique(x[:, j], return_inverse=True, return_counts=True)
        dens += counts[inv] / n
    first = x[int(dens.argmax())]
    ham = (x != first).sum(axis=1)
    second = x[int((ham * dens).argmax())]
    modes = np.vstack([first, second])
    labels = np.zeros(n, dtype=int)
    for _it in range(iters):
        dist = np.stack([(x != modes[k]).sum(axis=1) for k in (0, 1)], axis=1)
        new = dist.argmin(axis=1)
        if _it > 0 and np.array_equal(new, labels):
            break
        labels = new
        for k in (0, 1):
            members = x[labels == k]
            if len(members):
                modes[k] = [
                    np.bincount(members[:, j] - members[:, j].min()).argmax() + members[:, j].min()
                    for j in range(d)
                ]
    return labels, modes


def _hbac_fit(
    xs: np.ndarray,
    m: np.ndarray,
    kind: str,
    n_min: int,
    max_iterations: int,
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], int]:
    """HBAC on the search rows: the row indices of each final cluster, and iterations."""
    clusters: List[np.ndarray] = [np.arange(len(m))]
    # Picked before (whether or not its split was kept): never picked again.
    tried: List[bool] = [False]
    iterations = 0
    for _ in range(int(max_iterations)):
        candidates = [
            (float(np.nanstd(m[c])), i)
            for i, c in enumerate(clusters)
            if not tried[i] and len(c) >= 2 * n_min
        ]
        if not candidates:
            break
        iterations += 1
        _sd, pick = max(candidates)
        parent = clusters[pick]
        tried[pick] = True
        if kind == "kmodes":
            labels, _centres = _kmodes2(xs[parent])
        else:
            labels, _centres = _kmeans2(xs[parent], rng)
        a, b = parent[labels == 0], parent[labels == 1]
        if len(a) < n_min or len(b) < n_min:
            continue
        parent_mean = float(np.nanmean(m[parent]))
        if max(float(np.nanmean(m[a])), float(np.nanmean(m[b]))) >= parent_mean:
            clusters = clusters[:pick] + [a, b] + clusters[pick + 1 :]
            tried = tried[:pick] + [False, False] + tried[pick + 1 :]
    return clusters, iterations


def _assign(
    xs_new: np.ndarray, xs_fit: np.ndarray, clusters: List[np.ndarray], kind: str
) -> np.ndarray:
    """Nearest final cluster centre (Euclidean for k-means, Hamming for k-modes)."""
    if kind == "kmodes":
        centres = []
        for c in clusters:
            members = xs_fit[c]
            centres.append(
                [
                    np.bincount(members[:, j] - members[:, j].min()).argmax() + members[:, j].min()
                    for j in range(members.shape[1])
                ]
            )
        cen = np.asarray(centres)
        dist = np.stack([(xs_new != cen[k]).sum(axis=1) for k in range(len(cen))], axis=1)
    else:
        cen = np.vstack([xs_fit[c].mean(axis=0) for c in clusters])
        dist = ((xs_new[:, None, :] - cen[None, :, :]) ** 2).sum(axis=2)
    return dist.argmin(axis=1)


def _calinski_harabasz(x: np.ndarray, labels: np.ndarray) -> float:
    ks = np.unique(labels)
    if len(ks) < 2 or len(ks) >= len(labels):
        return float("-inf")
    from sklearn.metrics import calinski_harabasz_score

    return float(calinski_harabasz_score(x, labels))


def _two_sample(a: np.ndarray, b: np.ndarray, binary: bool) -> Tuple[float, str]:
    from scipy import stats as _st

    if binary:
        table = np.array([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]], dtype=float)
        if (table.sum(axis=0) == 0).any():
            return 1.0, "Pearson chi-squared (one outcome only: no difference)"
        expected = table.sum(axis=1)[:, None] * table.sum(axis=0)[None, :] / table.sum()
        if (expected < 5).any():
            return float(_st.fisher_exact(table)[1]), "Fisher exact (an expected count under 5)"
        p = float(_st.chi2_contingency(table, correction=False)[1])
        return p, "Pearson chi-squared"
    if len(a) < 2 or len(b) < 2:
        return 1.0, "Welch t-test (too few rows)"
    res = _st.ttest_ind(a, b, equal_var=False)
    p = float(res.pvalue)
    return (p if math.isfinite(p) else 1.0), "Welch t-test"


def _profile(
    df: pd.DataFrame, space: _Space, member: np.ndarray, top: int = 5
) -> List[Dict[str, Any]]:
    """How the region differs from all rows, feature by feature (largest first)."""
    rows: List[Tuple[float, Dict[str, Any]]] = []
    for c in space.numeric:
        v = pd.to_numeric(df[c], errors="coerce")
        inside, overall = float(v[member].mean()), float(v.mean())
        sd = space.std[c]
        rows.append(
            (
                abs(inside - overall) / sd,
                {
                    "feature": c,
                    "kind": "numeric",
                    "region_mean": inside,
                    "overall_mean": overall,
                    "standardised_difference": (inside - overall) / sd,
                },
            )
        )
    for c in space.categorical:
        vals = df[c]
        for lv in space.levels[c]:
            inside = float((vals[member] == lv).mean())
            overall = float((vals == lv).mean())
            rows.append(
                (
                    abs(inside - overall),
                    {
                        "feature": c,
                        "kind": "level",
                        "value": lv,
                        "region_share": inside,
                        "overall_share": overall,
                        "difference": inside - overall,
                    },
                )
            )
    rows.sort(key=lambda r: -r[0])
    return [r for _s, r in rows[:top]]


def bias_aware_clustering(
    df: pd.DataFrame,
    outcome: Optional[str] = None,
    *,
    prediction: Optional[str] = None,
    metric: Optional[str] = None,
    features: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    rate: str = "selection",
    favourable_values: Optional[Mapping[str, Any]] = None,
    n_min: Optional[int] = None,
    n_min_fractions: Sequence[float] = (0.02, 0.05, 0.1, 0.2),
    cv_folds: int = 5,
    max_iterations: int = 1000,
    test_fraction: float = 0.2,
    alpha: float = 0.05,
    seed: int = 0,
    max_levels: int = 20,
    min_rows: int = 200,
) -> Dict[str, Any]:
    """Find regions of the feature space served worse, with no protected attribute (G-08).

    The HBAC procedure of Holstege et al. (2026): the rows are split into
    search rows (``1 - test_fraction``) and test rows. On the search rows the
    cluster with the highest standard deviation of the metric, among those not
    picked before, is bisected (k-means on z-scored numeric and one-hot
    categorical features, or k-modes when every feature is categorical); the
    split is kept when both halves have at least ``n_min`` rows and the worse
    half's mean metric is at least the parent's. Each final cluster is then
    compared with the rest ON THE TEST ROWS (two-sided; Pearson's chi-squared for
    a 0/1 metric, Fisher's exact test when an expected count is under 5, Welch's
    t-test otherwise), Bonferroni over the clusters. ``n_min`` defaults to the
    candidate (``n_min_fractions`` of the search rows, at least 30) with the
    highest mean Calinski-Harabasz index under ``cv_folds``-fold cross-validation
    on the search rows, as in the paper.

    Args:
        df: The rows.
        outcome: The recorded label column.
        prediction: The model's decision column (read for ``selection`` when given).
        metric: A per-row column already higher where a row is served worse
            (overrides ``rate``).
        features: Columns that describe regions; default every column except
            the outcome, prediction, metric and ``exclude``.
        exclude: Columns never used (identifiers, a protected attribute that
            happens to be present).
        rate: ``selection`` (metric: the adverse decision) or ``error``
            (metric: decision differs from label).
        favourable_values: Per column, the favourable label; without it a 0/1
            column is read with 1 favourable and the result says so.
        n_min: Fewest rows a cluster keeps (default: chosen as above).
        n_min_fractions: Candidate ``n_min`` as shares of the search rows.
        cv_folds: Folds of the ``n_min`` choice.
        max_iterations: Most clusters picked for a split.
        test_fraction: Share of rows held out for the test (default 0.2).
        alpha: Family-wise level of the Bonferroni-corrected tests.
        seed: Seed of the split and of k-means.
        max_levels: Categorical columns with more levels are skipped and listed.
        min_rows: Fewest rows the procedure runs on.

    Returns:
        ``{status, reason, method, route, label, metric, n_rows,
        n_rows_without_metric, features_used, features_skipped, space, split,
        n_min, n_min_basis, iterations, clusters, regions, n_regions,
        correction, family_size, alpha, statement, limits}``.
        ``n_rows_without_metric`` counts the rows left out because they carry
        no metric value (a missing decision, for example), None when the
        metric could not be built; when it is above 0 the reason, a limit and
        a ``UserWarning`` say so. ``clusters`` lists every final cluster with its
        search and test rates, the test difference against the rest, the
        p-value, the Bonferroni-adjusted p-value, a ``state``
        (``served_worse``, ``served_better`` or ``no_difference_shown``) and its
        feature ``profile``; ``regions`` holds the ``served_worse`` ones. A
        region is never named a protected group.
    """
    fn = "bias_aware_clustering"
    _check_alpha(fn, alpha)
    if not (0.0 < float(test_fraction) < 1.0):
        raise ConfigurationError(f"{fn}: test_fraction={test_fraction!r} must lie in (0, 1)")
    if n_min is not None and (isinstance(n_min, bool) or int(n_min) < 2):
        raise ConfigurationError(f"{fn}: n_min={n_min!r} must be an integer of at least 2")
    if int(cv_folds) < 2:
        raise ConfigurationError(f"{fn}: cv_folds={cv_folds!r} must be at least 2")
    # A SEARCH THAT NEVER RAN IS NOT A CLEAN RESULT (G2 audit, 2026-12-01).
    # max_iterations 0 or below ran no bisection at all, and the single cluster
    # read status measured, 0 regions, "no_difference_shown", on data where the
    # default search confirms two regions served worse.
    if (
        isinstance(max_iterations, (bool, np.bool_))
        or not isinstance(max_iterations, (int, np.integer))
        or int(max_iterations) < 1
    ):
        raise ConfigurationError(
            f"{fn}: max_iterations={max_iterations!r} must be an integer of at least 1"
        )
    m_all, metric_desc, why = _metric(df, fn, outcome, prediction, metric, rate, favourable_values)
    base: Dict[str, Any] = {
        "status": STATUS_COULD_NOT_CHECK,
        "reason": None,
        "method": "hbac",
        "route": "attribute_free",
        "label": ROUTE_LABEL,
        "metric": metric_desc,
        "n_rows": int(len(df)),
        "n_rows_without_metric": None,
        "features_used": [],
        "features_skipped": [],
        "space": None,
        "split": None,
        "n_min": None,
        "n_min_basis": None,
        "iterations": 0,
        "clusters": [],
        "regions": [],
        "n_regions": 0,
        "correction": "bonferroni",
        "family_size": 0,
        "alpha": float(alpha),
        "statement": _TIER1_STATEMENT,
        "limits": [
            "Clusters are found on the search rows and tested on the held-out rows; a region "
            "smaller than n_min rows cannot be found.",
            "Features that stand in for a protected attribute can shape a region; this reading "
            "does not say which protected group, if any, the region contains.",
            "k-means on one-hot categories is used when numeric and categorical features are "
            "mixed; the paper uses k-means or k-modes by feature type.",
        ],
    }
    if m_all is None:
        base["reason"] = why
        return base
    skip = {c for c in (outcome, prediction, metric) if c is not None} | set(exclude or [])
    cols = [str(c) for c in (features if features is not None else df.columns) if c not in skip]
    for c in cols:
        if c not in df.columns:
            raise ConfigurationError(f"{fn}: {c!r} is not a column of the frame")
    keep = ~np.isnan(m_all)
    # ROWS WITH NO METRIC ARE COUNTED AND DISCLOSED (R-02 re-audit, 2026-11-30).
    # They used to vanish before the split with no count and no warning: 2000 of
    # 4000 decisions missing read "measured on 1600 search rows", and a region
    # whose adverse decisions are the ones unrecorded cannot be found at all.
    # attribute_free_scan checks whether the missing rows concentrate in a region.
    n_without = int((~keep).sum())
    base["n_rows_without_metric"] = n_without
    if n_without:
        base["limits"].append(
            f"{n_without} of {len(df)} row(s) have no value in {_metric_columns(metric_desc)} "
            "and were left out before the search/test split; a region whose rows are the "
            "missing ones cannot be found, so a region not found here is not evidence that "
            "there is none."
        )
        warnings.warn(
            f"{fn}: {n_without} of {len(df)} row(s) have no value in "
            f"{_metric_columns(metric_desc)} and were left out; a region served worse whose "
            "rows are the missing ones cannot be found.",
            UserWarning,
            stacklevel=2,
        )
    work = df.loc[keep].reset_index(drop=True)
    m = m_all[keep]
    n = len(work)
    if n < int(min_rows):
        base["reason"] = f"{n} rows with a metric value; the clustering needs at least {min_rows}"
        return base
    binary = bool(np.isin(m, (0.0, 1.0)).all())
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    order = rng.permutation(n)
    n_test = max(1, int(round(n * float(test_fraction))))
    test_idx, fit_idx = np.sort(order[:n_test]), np.sort(order[n_test:])
    space = _Space(work, cols, fit_idx, int(max_levels))
    base["features_used"] = space.used
    base["features_skipped"] = space.skipped
    base["space"] = space.kind
    base["split"] = {
        "test_fraction": float(test_fraction),
        "seed": int(seed),
        "search_rows": int(len(fit_idx)),
        "test_rows": int(len(test_idx)),
        "test_rows_sha256": hashlib.sha256(
            ",".join(str(int(i)) for i in test_idx).encode()
        ).hexdigest(),
    }
    if not space.used:
        base["reason"] = "no feature could describe a region (every column was skipped)"
        return base
    xs = space.codes(work) if space.kind == "kmodes" else space.matrix(work)
    x_ch = space.matrix(work)
    x_fit, m_fit = xs[fit_idx], m[fit_idx]

    if n_min is None:
        cand = sorted({max(30, int(round(f * len(fit_idx)))) for f in n_min_fractions})
        cand = [cn for cn in cand if 2 * cn <= len(fit_idx)]
        if not cand:
            base["reason"] = "too few search rows for any candidate n_min"
            return base
        folds = np.array_split(rng.permutation(len(fit_idx)), int(cv_folds))
        scores: Dict[int, float] = {}
        for cn in cand:
            vals = []
            for k in range(len(folds)):
                val = folds[k]
                tr = np.concatenate([folds[j] for j in range(len(folds)) if j != k])
                cl, _it = _hbac_fit(x_fit[tr], m_fit[tr], space.kind, cn, max_iterations, rng)
                if len(cl) < 2:
                    vals.append(float("-inf"))
                    continue
                lab = _assign(x_fit[val], x_fit[tr], cl, space.kind)
                vals.append(_calinski_harabasz(x_ch[fit_idx][val], lab))
            finite = [v for v in vals if math.isfinite(v)]
            scores[cn] = float(np.mean(finite)) if len(finite) == len(vals) else float("-inf")
        best = max(cand, key=lambda cn: (scores[cn], -cn))
        if not math.isfinite(scores[best]):
            best = cand[-1]
            base["n_min_basis"] = (
                f"no candidate split every fold; the largest candidate was used (candidates {cand})"
            )
        else:
            base["n_min_basis"] = (
                f"highest mean Calinski-Harabasz index under {cv_folds}-fold cross-validation "
                f"among {cand}"
            )
        n_min = best
    else:
        n_min = int(n_min)
        base["n_min_basis"] = "given"
    base["n_min"] = int(n_min)
    if 2 * n_min > len(fit_idx):
        base["reason"] = f"{len(fit_idx)} search rows cannot hold two clusters of n_min={n_min}"
        return base

    clusters, iterations = _hbac_fit(x_fit, m_fit, space.kind, n_min, max_iterations, rng)
    base["iterations"] = int(iterations)
    labels_test = _assign(xs[test_idx], x_fit, clusters, space.kind)
    labels_fit = np.empty(len(fit_idx), dtype=int)
    for k, rows_k in enumerate(clusters):
        labels_fit[rows_k] = k
    m_test = m[test_idx]
    # Every cluster is tested against the rest (Holstege et al., appendix); with two
    # clusters the two tests are one comparison, so the family is one.
    family = 0 if len(clusters) < 2 else (1 if len(clusters) == 2 else len(clusters))
    base["family_size"] = family
    from scipy import stats as _st

    z = float(_st.norm.ppf(0.975))
    out_clusters: List[Dict[str, Any]] = []
    for k in range(len(clusters)):
        inside_t = labels_test == k
        rec: Dict[str, Any] = {
            "id": f"region-{k + 1}",
            "n_search": int((labels_fit == k).sum()),
            "metric_search": float(np.mean(m_fit[labels_fit == k])),
            "n_test": int(inside_t.sum()),
            "n_test_rest": int((~inside_t).sum()),
            "metric_test": None,
            "metric_test_rest": None,
            "difference": None,
            "difference_ci": None,
            "pvalue": None,
            "adjusted_pvalue": None,
            "test": None,
            "state": "no_difference_shown",
            "reason": None,
        }
        member_all = np.zeros(n, dtype=bool)
        member_all[fit_idx[labels_fit == k]] = True
        member_all[test_idx[inside_t]] = True
        rec["n"] = int(member_all.sum())
        rec["profile"] = _profile(work, space, member_all)
        if family == 0:
            rec["reason"] = "no split was kept, so there is one cluster and nothing to compare"
        elif inside_t.sum() < 2 or (~inside_t).sum() < 2:
            rec["reason"] = "fewer than two held-out rows inside or outside the cluster"
        else:
            a, b = m_test[inside_t], m_test[~inside_t]
            p, test = _two_sample(a, b, binary)
            diff = float(a.mean() - b.mean())
            se = math.sqrt(float(a.var(ddof=1)) / len(a) + float(b.var(ddof=1)) / len(b))
            adj = min(1.0, p * family)
            rec.update(
                {
                    "metric_test": float(a.mean()),
                    "metric_test_rest": float(b.mean()),
                    "difference": diff,
                    "difference_ci": [diff - z * se, diff + z * se],
                    "pvalue": p,
                    "adjusted_pvalue": adj,
                    "test": test,
                }
            )
            if adj < float(alpha) and diff > 0.0:
                rec["state"] = "served_worse"
            elif adj < float(alpha) and diff < 0.0:
                rec["state"] = "served_better"
        out_clusters.append(rec)
    out_clusters.sort(key=lambda r: -(r["metric_search"]))
    base["clusters"] = out_clusters
    base["regions"] = [c for c in out_clusters if c["state"] == "served_worse"]
    base["n_regions"] = len(base["regions"])
    base["status"] = STATUS_MEASURED
    base["reason"] = (
        f"{len(clusters)} cluster(s) on {len(fit_idx)} search rows, tested on {len(test_idx)} "
        "held-out rows"
    )
    if n_without:
        base["reason"] += (
            f"; {n_without} row(s) with no value in {_metric_columns(metric_desc)} were left out"
        )
    return base


def _describe_profile(profile: Sequence[Mapping[str, Any]]) -> str:
    """A region in words, from the three features that set it apart most."""
    return "; ".join(
        (
            f"{p['feature']} = {p['value']} ({p['region_share']:.0%} here, "
            f"{p['overall_share']:.0%} overall)"
        )
        if p["kind"] == "level"
        else f"{p['feature']} mean {p['region_mean']:.3g} (overall {p['overall_mean']:.3g})"
        for p in profile[:3]
    )


#: Clustering settings the missing-value check shares with the main clustering.
_MISSINGNESS_OPTIONS = (
    "n_min",
    "n_min_fractions",
    "cv_folds",
    "max_iterations",
    "test_fraction",
    "max_levels",
    "min_rows",
)


def _rows_without_metric(
    df: pd.DataFrame,
    fn: str,
    outcome: Optional[str],
    prediction: Optional[str],
    rate: str,
    favourable_values: Optional[Mapping[str, Any]],
    features: Optional[Sequence[str]],
    alpha: float,
    seed: int,
    clustering_options: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Count the rows both methods leave out, and test where they lie (R-02 re-audit).

    A row with no decision (or, for an error rate, no label) carries no metric,
    so neither method reads it. When the missing values gather in one part of
    the feature space, a region served worse can disappear with them: with the
    120 adverse decisions of a pocket unrecorded, the pocket read as served no
    worse. So the clustering is run once more, on WHETHER a row's value is
    missing (higher is more often missing), over every row. A region confirmed
    there is where a finding can hide. None when the metric itself could not be
    built (each method then refuses with the reason).
    """
    m_all, desc, _why = _metric(df, fn, outcome, prediction, None, rate, favourable_values)
    if m_all is None:
        return None
    missing = np.isnan(m_all)
    n_missing = int(missing.sum())
    cols = _metric_columns(desc)
    block: Dict[str, Any] = {
        "n_rows": int(len(df)),
        "n_rows_without_metric": n_missing,
        "columns": cols,
        "check": "not_needed",
        "concentrated": False,
        "regions": [],
        "reason": f"every row has a value in {cols}",
    }
    if not n_missing:
        return block
    indicator = "__value_missing__"
    while indicator in df.columns:
        indicator = f"_{indicator}_"
    opts = {k: v for k, v in (clustering_options or {}).items() if k in _MISSINGNESS_OPTIONS}
    probe = bias_aware_clustering(
        df.assign(**{indicator: missing.astype(float)}),
        metric=indicator,
        features=features,
        exclude=[c for c in (outcome, prediction) if c is not None],
        alpha=alpha,
        seed=seed,
        **opts,
    )
    left_out = f"{n_missing} of {len(df)} row(s) have no value in {cols} and were left out"
    if probe.get("status") != STATUS_MEASURED:
        block.update(
            check=STATUS_COULD_NOT_CHECK,
            concentrated=None,
            reason=(
                f"{left_out}; whether they concentrate in a region could not be checked "
                f"({probe.get('reason')}), so a region served worse can be hidden among them"
            ),
        )
        return block
    found = [
        {
            "description": _describe_profile(r["profile"]),
            "profile": r["profile"],
            "n": r["n"],
            "share_missing": r["metric_test"],
            "share_missing_rest": r["metric_test_rest"],
            "adjusted_pvalue": r["adjusted_pvalue"],
            "estimated_on": "held_out_rows",
        }
        for r in probe.get("regions") or []
    ]
    block.update(check=STATUS_MEASURED, concentrated=bool(found), regions=found)
    if found:
        block["reason"] = (
            f"{left_out}, and they concentrate in {len(found)} region(s) (missing on "
            f"{found[0]['share_missing']:.0%} of the held-out rows there against "
            f"{found[0]['share_missing_rest']:.0%} elsewhere): a region served worse can be "
            "hidden among them, so the count of regions served worse is not a clean result"
        )
    else:
        block["reason"] = (
            f"{left_out}; no region where they concentrate was shown (clustering on whether "
            f"the value is missing, Bonferroni at alpha={float(alpha):g})"
        )
    return block


def attribute_free_scan(
    df: pd.DataFrame,
    outcome: Optional[str] = None,
    *,
    prediction: Optional[str] = None,
    features: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    rate: str = "selection",
    favourable_values: Optional[Mapping[str, Any]] = None,
    methods: Sequence[str] = ("subgroups", "clustering"),
    alpha: float = 0.05,
    seed: int = 0,
    subgroup_options: Optional[Mapping[str, Any]] = None,
    clustering_options: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Tier 1 of the absent-attribute route: regions served worse, no attribute needed.

    Runs the subgroup search of G-01 with no protected attribute (when this
    vfairness has ``scan_subgroups``) and :func:`bias_aware_clustering`, and
    lists what each confirmed as served worse. ``rate`` is ``selection`` or
    ``error``. A method that cannot run says why in its own block; the scan is
    ``measured`` when at least one method was.

    Returns:
        ``{status, reason, tier 1, route "attribute_free", label, rate,
        harm_direction, protected_attributes_used [], subgroup_scan, clustering, regions,
        n_regions, statement, limits}``. Each region has ``source``
        (``subgroup_scan`` or ``clustering``), a ``description`` built from
        features only, ``n``, the rate inside and outside, the difference with
        its interval and the adjusted p-value. ``rows_without_metric``
        (None when no method ran) counts the rows both methods leave out for
        want of a value (``n_rows``, ``n_rows_without_metric``, ``columns``)
        and says whether they concentrate in a region: ``check``
        (``measured``, ``could_not_check`` or ``not_needed``),
        ``concentrated`` (True, False or None), the ``regions`` where the value
        is missing more often (clustering on whether it is missing, tested on
        held-out rows) and a ``reason``. When rows were left out the scan's
        reason, a limit and a ``UserWarning`` carry that reason, so a region
        count read beside missing values in one part of the data is not taken
        as clean.
    """
    fn = "attribute_free_scan"
    _check_alpha(fn, alpha)
    unknown = [m for m in methods if m not in ("subgroups", "clustering")]
    if unknown or not methods:
        raise ConfigurationError(
            f"{fn}: methods={list(methods)!r} must name subgroups and/or clustering"
        )
    if rate not in ("selection", "error"):
        raise ConfigurationError(f"{fn}: rate={rate!r} must be 'selection' or 'error'")
    out: Dict[str, Any] = {
        "status": STATUS_COULD_NOT_CHECK,
        "reason": None,
        "tier": 1,
        "route": "attribute_free",
        "label": ROUTE_LABEL,
        "rate": rate,
        "protected_attributes_used": [],
        "subgroup_scan": {"status": "not_run", "reason": "not requested"},
        "clustering": {"status": "not_run", "reason": "not requested"},
        "regions": [],
        "n_regions": 0,
        "rows_without_metric": None,
        "statement": _TIER1_STATEMENT,
        "limits": [],
    }
    feats = None if features is None else [c for c in features if c not in set(exclude or [])]
    if feats is None and exclude:
        skip = set(exclude) | {c for c in (outcome, prediction) if c is not None}
        feats = [c for c in df.columns if c not in skip]
    regions: List[Dict[str, Any]] = []
    if "subgroups" in methods:
        try:
            from .subgroups import scan_subgroups  # type: ignore[import-not-found]
        except ImportError:
            out["subgroup_scan"] = {
                "status": STATUS_COULD_NOT_CHECK,
                "reason": "this vfairness has no subgroup search (scan_subgroups, G-01)",
            }
        else:
            opts = dict(subgroup_options or {})
            scan = scan_subgroups(
                df,
                outcome,
                prediction=prediction,
                features=feats,
                protected_attributes=None,
                rate=rate,
                require_protected=False,
                favourable_values=favourable_values,
                alpha=alpha,
                seed=seed,
                **opts,
            )
            out["subgroup_scan"] = scan
            for f in scan.get("findings") or []:
                regions.append(
                    {
                        "source": "subgroup_scan",
                        "description": f.get("rule"),
                        "predicates": f.get("predicates"),
                        "n": f.get("n"),
                        "rate": f.get("rate"),
                        "rate_rest": f.get("rate_rest"),
                        "rate_kind": f.get("rate_kind") or rate,
                        "difference": f.get("difference"),
                        "difference_ci": f.get("difference_ci"),
                        "adjusted_pvalue": f.get("adjusted_pvalue"),
                        "estimated_on": f.get("estimated_on"),
                    }
                )
    if "clustering" in methods:
        opts = dict(clustering_options or {})
        cl = bias_aware_clustering(
            df,
            outcome,
            prediction=prediction,
            features=feats,
            rate=rate,
            favourable_values=favourable_values,
            alpha=alpha,
            seed=seed,
            **opts,
        )
        out["clustering"] = cl
        # The clustering's metric is higher where served worse; for selection the
        # region is reported as the subgroup search reports it, by its FAVOURABLE
        # rate (lower is worse), so both sources read the same way.
        flip = rate == "selection"
        for r in cl.get("regions") or []:
            regions.append(
                {
                    "source": "clustering",
                    "description": _describe_profile(r["profile"]),
                    "profile": r["profile"],
                    "n": r["n"],
                    "rate": (1.0 - r["metric_test"]) if flip else r["metric_test"],
                    "rate_rest": (1.0 - r["metric_test_rest"]) if flip else r["metric_test_rest"],
                    "rate_kind": rate,
                    "difference": -r["difference"] if flip else r["difference"],
                    "difference_ci": (
                        [-r["difference_ci"][1], -r["difference_ci"][0]]
                        if flip
                        else r["difference_ci"]
                    ),
                    "adjusted_pvalue": r["adjusted_pvalue"],
                    "estimated_on": "held_out_rows",
                }
            )
    out["harm_direction"] = "lower" if rate == "selection" else "higher"
    out["regions"] = regions
    out["n_regions"] = len(regions)
    ran = [
        b
        for b in (out["subgroup_scan"], out["clustering"])
        if isinstance(b, Mapping) and b.get("status") == STATUS_MEASURED
    ]
    # ROWS WITH NO VALUE (R-02 re-audit, 2026-11-30). Both methods leave them out,
    # and the scan said nothing: with a pocket's adverse decisions unrecorded the
    # region found on the full data vanished and the scan read "0 region(s) served
    # worse" as if clean. They are counted, and where they concentrate is tested.
    missing = (
        _rows_without_metric(
            df,
            fn,
            outcome,
            prediction,
            rate,
            favourable_values,
            feats,
            alpha,
            seed,
            clustering_options,
        )
        if ran
        else None
    )
    out["rows_without_metric"] = missing
    if ran:
        out["status"] = STATUS_MEASURED
        out["reason"] = f"{len(ran)} method(s) ran; {len(regions)} region(s) served worse"
        if missing is not None and missing["n_rows_without_metric"]:
            out["reason"] += f"; {missing['reason']}"
            out["limits"].append(missing["reason"])
            warnings.warn(f"{fn}: {missing['reason']}.", UserWarning, stacklevel=2)
    else:
        out["reason"] = (
            "; ".join(
                f"{name}: {b.get('reason')}"
                for name, b in (
                    ("subgroup search", out["subgroup_scan"]),
                    ("clustering", out["clustering"]),
                )
                if isinstance(b, Mapping) and b.get("status") != "not_run"
            )
            or "no method ran"
        )
    out["limits"].append(
        "Each region's rate is the favourable rate for selection (lower is served worse) or the "
        "error rate (higher is served worse), estimated on rows the search did not use."
    )
    return out


# ---------------------------------------------------------------------------
# Tier 2: proxy-weighted estimate with partial-identification bounds
# ---------------------------------------------------------------------------


def _membership(df: pd.DataFrame, fn: str, membership: Any) -> Tuple[List[str], np.ndarray]:
    if isinstance(membership, Mapping):
        groups = [str(g) for g in membership]
        cols = [str(membership[g]) for g in membership]
    else:
        cols = [str(c) for c in membership]
        groups = list(cols)
    if len(cols) < 2:
        raise ConfigurationError(f"{fn}: membership needs at least two groups")
    for c in cols:
        if c not in df.columns:
            raise ConfigurationError(f"{fn}: {c!r} is not a column of the frame")
    p = np.column_stack([pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) for c in cols])
    return groups, p


def _probability_problem(p: np.ndarray) -> Optional[str]:
    if np.isnan(p).any():
        return "some rows have no membership probability"
    if (p < -1e-9).any() or (p > 1 + 1e-9).any():
        return "membership probabilities lie outside 0 to 1"
    sums = p.sum(axis=1)
    if (np.abs(sums - 1.0) > 0.02).any():
        return (
            "membership probabilities of a row do not sum to 1 (more than 0.02 off); "
            "list every group, including a remainder group"
        )
    hard = float((p.max(axis=1) >= 0.999).mean())
    if hard >= 0.95:
        return (
            f"{hard:.0%} of rows give one group a probability of 1: these look like assigned "
            "groups, not probabilities. A thresholded proxy used as the group is wrong in "
            "either direction, so it is not used."
        )
    return None


def _cells(
    df: pd.DataFrame, p: np.ndarray, cells: Optional[Sequence[str]], n_bins: int, min_cell: int
) -> Tuple[np.ndarray, str]:
    """A cell id per row; cells are a function of the proxies, so the bounds stay valid."""
    n = len(p)
    if cells:
        key = df[list(cells)].astype(str).agg("\x1f".join, axis=1)
        codes, uniq = pd.factorize(key)
        counts = np.bincount(codes)
        small = counts[codes] < min_cell
        if small.any():
            codes = np.where(small, -1, codes)
        _u, codes = np.unique(codes, return_inverse=True)
        return codes, (
            f"cells of {', '.join(cells)}"
            + (f"; cells under {min_cell} rows pooled into one" if small.any() else "")
        )
    top = p.argmax(axis=1)
    pmax = p.max(axis=1)
    out = np.empty(n, dtype=np.int64)
    next_id = 0
    for g in np.unique(top):
        rows = np.where(top == g)[0]
        bins = max(1, min(int(n_bins), len(rows) // max(1, int(min_cell))))
        if bins == 1:
            out[rows] = next_id
            next_id += 1
            continue
        ranks = pd.Series(pmax[rows]).rank(method="first").to_numpy()
        b = np.minimum((ranks - 1) * bins // len(rows), bins - 1).astype(int)
        out[rows] = next_id + b
        next_id += bins
    _u, out = np.unique(out, return_inverse=True)
    return out, (
        f"cells of the most likely group and up to {n_bins} quantile bands of its probability "
        f"(at least {min_cell} rows each)"
    )


def _bounds(
    y: np.ndarray, p: np.ndarray, cell: np.ndarray, k: int, ref: int
) -> Tuple[float, float, float, float, float, float]:
    """Sharp bounds, within the cells, on rate_k - rate_ref and on each rate.

    Within a cell c with weight w, favourable share q and group probabilities
    p_k, p_ref (the other groups hold 1 - p_k - p_ref), any joint distribution
    puts r_k = P(favourable, group k | c) in [0, min(p_k, q)], likewise r_ref,
    with q - (1 - p_k - p_ref) <= r_k + r_ref <= q. The disparity
    sum(w r_k) / P_k - sum(w r_ref) / P_ref is linear in r, so each cell's
    extreme is taken greedily (Frechet bounds for two groups).
    """
    n_cells = int(cell.max()) + 1
    w = np.bincount(cell, minlength=n_cells).astype(float)
    tot = w.sum()
    q = np.bincount(cell, weights=y, minlength=n_cells) / np.maximum(w, 1)
    pk = np.bincount(cell, weights=p[:, k], minlength=n_cells) / np.maximum(w, 1)
    pr = np.bincount(cell, weights=p[:, ref], minlength=n_cells) / np.maximum(w, 1)
    po = np.clip(1.0 - pk - pr, 0.0, 1.0)
    w = w / tot
    big_k, big_r = float((w * pk).sum()), float((w * pr).sum())
    rk_hi = np.minimum(pk, q)
    rr_lo = np.maximum(0.0, q - po - rk_hi)
    rr_hi = np.minimum(pr, q)
    rk_lo = np.maximum(0.0, q - po - rr_hi)
    d_hi = float((w * rk_hi).sum()) / big_k - float((w * rr_lo).sum()) / big_r
    d_lo = float((w * rk_lo).sum()) / big_k - float((w * rr_hi).sum()) / big_r
    mk_lo = float((w * np.maximum(0.0, q - (1.0 - pk))).sum()) / big_k
    mk_hi = float((w * np.minimum(pk, q)).sum()) / big_k
    mr_lo = float((w * np.maximum(0.0, q - (1.0 - pr))).sum()) / big_r
    mr_hi = float((w * np.minimum(pr, q)).sum()) / big_r
    return d_lo, d_hi, mk_lo, mk_hi, mr_lo, mr_hi


def _gate(
    necessity_record: Optional[Mapping[str, Any]], as_of: Optional[_dt.date]
) -> Dict[str, Any]:
    return necessity_record_status(necessity_record, as_of=as_of)


def _count_dropped(
    out: Dict[str, Any],
    fn: str,
    outcome: str,
    no_outcome: np.ndarray,
    no_probability: np.ndarray,
    validity: str,
) -> np.ndarray:
    """Count, disclose and warn about the rows tiers 2 and 3 cannot read (G2 audit).

    A row with no outcome or no membership probability used to vanish with no
    count: 1,501 of 4,000 rows left ``proxy_weighted_disparity`` reading
    "measured, bounds on 2499 rows", and 200 of 415 labelled rows left
    ``ppi_corrected_disparity`` reading "215 labelled". Each estimate is valid
    for all the rows only if the lost ones are ignorable, which nothing checks,
    so the loss is counted (``n_rows_dropped``, ``n_rows_without_outcome``,
    ``n_rows_without_probability``), named in a limit and warned. Returns the
    mask of rows kept.
    """
    dropped = no_outcome | no_probability
    out["n_rows_supplied"] = int(len(dropped))
    out["n_rows_dropped"] = int(dropped.sum())
    out["n_rows_without_outcome"] = int(no_outcome.sum())
    out["n_rows_without_probability"] = int(no_probability.sum())
    if dropped.any():
        text = (
            f"{int(dropped.sum())} of {len(dropped)} row(s) were left out "
            f"({int(no_outcome.sum())} with no value in {outcome!r}, "
            f"{int(no_probability.sum())} with no membership probability); {validity}"
        )
        out["limits"].append(text)
        warnings.warn(f"{fn}: {text}.", UserWarning, stacklevel=3)
    return ~dropped


def proxy_weighted_disparity(
    df: pd.DataFrame,
    outcome: str,
    membership: Any,
    *,
    necessity_record: Optional[Mapping[str, Any]],
    probability_source: Optional[Mapping[str, Any]] = None,
    favourable_values: Optional[Mapping[str, Any]] = None,
    reference_group: Optional[str] = None,
    cells: Optional[Sequence[str]] = None,
    n_bins: int = 10,
    min_cell_size: int = 30,
    confidence_level: float = 0.95,
    n_bootstrap: int = 500,
    seed: int = 0,
    as_of: Optional[_dt.date] = None,
) -> Dict[str, Any]:
    """Tier 2: the disparity a proxy can bound, as an interval, never a point (G-08).

    ``membership`` gives, per row, the probability of each group from a
    calibrated source the user supplies: a list of probability columns (group
    named by the column) or ``{group: column}``. Every group must be listed, so
    each row sums to 1. Nothing is inferred here and no reference table is
    used.

    For each group against the reference group the result gives:

    * ``bounds``: the identification set of the favourable-rate difference
      (Kallus, Mao and Zhou 2022): every value in it is consistent with the
      data and with calibrated probabilities. It assumes nothing about how the
      outcome relates to the group within a cell. Cells are ``cells`` (the
      proxy variables the probabilities came from) when given, else the most
      likely group and quantile bands of its probability; any cells that are a
      function of the proxies give valid bounds, finer cells give tighter ones.
    * ``interval``: the bounds widened by sampling error (the ``confidence_level``
      percentile of the bootstrapped lower bound and of the upper bound; a
      conservative outer interval).
    * ``weighted_estimate`` (Chen et al. 2019): the probability-weighted rate
      difference, shown with the assumption it needs (outcome independent of
      the group given the proxies). It is context, never the reading.
    * ``state``: ``lower_shown`` or ``higher_shown`` when the whole interval
      lies below or above zero; ``not_identified`` when it contains zero (the
      data cannot say whether the group is served worse; it is not evidence
      of no difference).

    Runs only with a valid necessity record (:func:`necessity_record_status`):
    the probabilities are inferred special-category data.

    ``n_bootstrap`` is an integer of at least :data:`MIN_BOOTSTRAP` (100, the
    floor ``poststratified_disparity`` holds): with no draws the interval was
    the bounds themselves, with no sampling error.

    Returns:
        ``{status, reason, tier 2, necessity, probability_source, outcome,
        favourable_value, direction_basis, groups, reference_group,
        reference_basis, cells{basis, n_cells}, n_rows, n_rows_supplied,
        n_rows_dropped, n_rows_without_outcome, n_rows_without_probability,
        comparisons[{group, reference_group, bounds, interval, rate_bounds{group,
        reference}, weighted_estimate{value, holds_only_if}, state}],
        confidence_level, n_bootstrap, statement, limits}``. Rows with no
        outcome or no probability are left out and counted; when any are, the
        reason, a limit and a ``UserWarning`` say so (None before the outcome
        was read).
    """
    fn = "proxy_weighted_disparity"
    n_bootstrap = _check_n_bootstrap(fn, n_bootstrap)
    if not (0.5 < float(confidence_level) < 1.0):
        raise ConfigurationError(
            f"{fn}: confidence_level={confidence_level!r} must lie in (0.5, 1)"
        )
    if outcome not in df.columns:
        raise ConfigurationError(f"{fn}: {outcome!r} is not a column of the frame")
    if int(min_cell_size) < 1 or int(n_bins) < 1:
        raise ConfigurationError(f"{fn}: n_bins and min_cell_size must be at least 1")
    groups, p = _membership(df, fn, membership)
    necessity = _gate(necessity_record, as_of)
    src = dict(probability_source or {})
    out: Dict[str, Any] = {
        "status": STATUS_COULD_NOT_CHECK,
        "reason": None,
        "tier": 2,
        "method": "frechet_bounds_within_proxy_cells",
        "necessity": necessity,
        "probability_source": {
            "declared": bool(src),
            "name": src.get("name"),
            "population": src.get("population"),
            "calibrated_on": src.get("calibrated_on"),
            "calibration": "declared by the user" if src.get("calibrated_on") else "not declared",
        },
        "outcome": outcome,
        "favourable_value": None,
        "direction_basis": None,
        "groups": groups,
        "reference_group": None,
        "reference_basis": None,
        "cells": None,
        "n_rows": 0,
        "n_rows_supplied": int(len(df)),
        "n_rows_dropped": None,
        "n_rows_without_outcome": None,
        "n_rows_without_probability": None,
        "comparisons": [],
        "confidence_level": float(confidence_level),
        "n_bootstrap": int(n_bootstrap),
        "statement": (
            "Each comparison is an interval: every value in it is consistent with the data if "
            "the membership probabilities are calibrated for this population. An interval that "
            "contains zero means the data cannot tell, not that there is no difference."
        ),
        "limits": [
            "The bounds are valid only if the probabilities are calibrated for this population "
            "(P(group | cell) equals the mean probability in the cell). A source calibrated "
            "elsewhere, such as a US surname or geocoding table applied in Europe, is not.",
            "The weighted estimate is unbiased only if the outcome is independent of the group "
            "given the proxies; a proxy cannot check that assumption.",
            "No reference table is shipped or used; the probabilities are the user's.",
        ],
    }
    if not necessity["valid"]:
        out["reason"] = (
            "inferred special-category data is processed only under a necessity record: "
            + necessity["reason"]
        )
        return out
    coded, fav, basis, why = _coded_outcome(df[outcome], outcome, favourable_values)
    if coded is None:
        out["reason"] = why
        return out
    out["favourable_value"] = fav
    out["direction_basis"] = basis
    keep = _count_dropped(
        out,
        fn,
        outcome,
        np.isnan(coded),
        np.isnan(p).any(axis=1),
        "the bounds hold for every row only if the rows left out are ignorable, which this "
        "function cannot check",
    )
    y, pk = coded[keep], p[keep]
    sub = df.loc[keep].reset_index(drop=True)
    problem = _probability_problem(pk)
    if problem is not None:
        out["reason"] = problem
        return out
    pk = pk / pk.sum(axis=1, keepdims=True)
    n = len(y)
    out["n_rows"] = int(n)
    if n < 2 * int(min_cell_size):
        out["reason"] = f"{n} usable rows; the bounds need at least {2 * min_cell_size}"
        return out
    expected = pk.mean(axis=0)
    if reference_group is not None:
        if str(reference_group) not in groups:
            raise ConfigurationError(f"{fn}: reference_group {reference_group!r} is not a group")
        ref = groups.index(str(reference_group))
        out["reference_basis"] = "declared"
    else:
        ref = int(expected.argmax())
        out["reference_basis"] = "the group with the largest expected share (none was declared)"
    out["reference_group"] = groups[ref]
    cell, cell_basis = _cells(sub, pk, cells, n_bins, int(min_cell_size))
    out["cells"] = {"basis": cell_basis, "n_cells": int(cell.max()) + 1}
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    tail = (1.0 - float(confidence_level)) / 2.0
    boot_idx = [rng.integers(0, n, n) for _ in range(int(n_bootstrap))]
    for k in range(len(groups)):
        if k == ref:
            continue
        rec: Dict[str, Any] = {
            "group": groups[k],
            "reference_group": groups[ref],
            "expected_share": float(expected[k]),
            "bounds": None,
            "interval": None,
            "rate_bounds": None,
            "weighted_estimate": None,
            "state": "not_identified",
            "reason": None,
        }
        if expected[k] * n < 1.0:
            rec["state"] = STATUS_COULD_NOT_CHECK
            rec["reason"] = "the group's expected count is under one row"
            out["comparisons"].append(rec)
            continue
        d_lo, d_hi, mk_lo, mk_hi, mr_lo, mr_hi = _bounds(y, pk, cell, k, ref)
        lo_b, hi_b = [], []
        for idx in boot_idx:
            b = _bounds(y[idx], pk[idx], cell[idx], k, ref)
            lo_b.append(b[0])
            hi_b.append(b[1])
        lo = float(np.quantile(lo_b, tail)) if lo_b else d_lo
        hi = float(np.quantile(hi_b, 1.0 - tail)) if hi_b else d_hi
        wk = float((pk[:, k] * y).sum() / pk[:, k].sum())
        wr = float((pk[:, ref] * y).sum() / pk[:, ref].sum())
        rec.update(
            {
                "bounds": [d_lo, d_hi],
                "interval": [lo, hi],
                "rate_bounds": {"group": [mk_lo, mk_hi], "reference": [mr_lo, mr_hi]},
                "weighted_estimate": {
                    "value": wk - wr,
                    "group_rate": wk,
                    "reference_rate": wr,
                    "holds_only_if": (
                        "the outcome is independent of the group given the proxies "
                        "(Chen et al. 2019); otherwise it is biased, usually towards zero"
                    ),
                },
            }
        )
        if hi < 0.0:
            rec["state"] = "lower_shown"
            rec["reason"] = "the whole interval lies below zero"
        elif lo > 0.0:
            rec["state"] = "higher_shown"
            rec["reason"] = "the whole interval lies above zero"
        else:
            rec["reason"] = (
                "the interval contains zero: the data and the proxy cannot tell whether this "
                "group is served differently"
            )
        out["comparisons"].append(rec)
    out["status"] = STATUS_MEASURED
    out["reason"] = f"bounds on {n} rows in {out['cells']['n_cells']} cells"
    if out["n_rows_dropped"]:
        out["reason"] += f"; {out['n_rows_dropped']} row(s) with no outcome or probability left out"
    return out


# ---------------------------------------------------------------------------
# Tier 3: prediction-powered correction with a labelled subsample
# ---------------------------------------------------------------------------


def _ppi_point(f_u: np.ndarray, f_l: np.ndarray, y_l: np.ndarray) -> float:
    """The power-tuned PPI estimate of :func:`vfairness.llm.judge_inference.ppi_mean`."""
    n, big_n = len(y_l), len(f_u)
    var_f = float(np.var(np.concatenate([f_u, f_l]), ddof=1)) if (n + big_n) > 1 else 0.0
    if var_f > 0.0 and n > 1:
        cov = float(np.cov(y_l, f_l, ddof=1)[0, 1])
        lam = min(1.0, max(0.0, cov / ((1.0 + n / big_n) * var_f)))
    else:
        lam = 0.0
    return float(y_l.mean() + lam * (f_u.mean() - f_l.mean()))


def ppi_corrected_disparity(
    df: pd.DataFrame,
    outcome: str,
    membership: Any,
    true_attribute: str,
    *,
    necessity_record: Optional[Mapping[str, Any]],
    favourable_values: Optional[Mapping[str, Any]] = None,
    reference_group: Optional[str] = None,
    min_labelled_per_group: int = 20,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 0,
    as_of: Optional[_dt.date] = None,
) -> Dict[str, Any]:
    """Tier 3: correct the proxy with a small labelled subsample (G-08).

    ``true_attribute`` holds the real group on the labelled rows and is empty
    elsewhere; the labelled rows must be a simple random sample of all rows
    (prediction-powered inference needs that and this function cannot check
    it; it compares the two parts and warns when they differ). Each group's
    favourable rate is ``E[Y 1(A = k)] / E[1(A = k)]``; numerator and
    denominator are each estimated by power-tuned prediction-powered inference
    (the estimator of ``llm.judge_inference.ppi_mean``, with the proxy term
    ``Y p_k`` and ``p_k`` as the predictions), and the interval of the rate
    difference comes from a bootstrap that resamples the labelled and the
    unlabelled rows separately. ``ppi_difference`` is not used directly: it
    assumes two independent groups with known membership, while here every
    row contributes to every group's estimate.

    Also returned: the calibration of the probabilities on the labelled rows
    (per group, mean probability against the observed share with a Wilson
    interval), which is what the tier-2 bounds rely on, the labels-only
    difference and the proxy-only weighted difference.

    ``n_bootstrap`` is an integer of at least :data:`MIN_BOOTSTRAP` (100, the
    floor ``poststratified_disparity`` holds), so a "95%" percentile interval
    is never read off five draws.

    Returns:
        ``{status, reason, tier 3, necessity, outcome, favourable_value,
        direction_basis, groups, reference_group, n_labelled, n_unlabelled,
        n_rows_supplied, n_rows_dropped, n_rows_without_outcome,
        n_rows_without_probability, n_labelled_dropped (rows left out for want
        of an outcome or a probability, counted, and named in the reason, a
        limit and a ``UserWarning``), random_sample_check, calibration, comparisons[{group,
        reference_group, estimate, interval, state, labels_only,
        proxy_only}], confidence_level, n_bootstrap, statement, limits}``.
        ``state``: ``difference_shown`` when the interval excludes zero,
        ``no_difference_shown`` otherwise (not evidence of fairness), or
        ``could_not_check`` with too few labelled rows. An estimate or interval
        end outside [-1, 1], the range of a difference of two rates, is cut to
        it and the raw values are kept in ``range_clipped``; an interval wholly
        outside the range is ``could_not_check``.
    """
    fn = "ppi_corrected_disparity"
    n_bootstrap = _check_n_bootstrap(fn, n_bootstrap)
    # 0 let a group with no labelled row through to a NaN labels-only difference.
    if (
        isinstance(min_labelled_per_group, (bool, np.bool_))
        or not isinstance(min_labelled_per_group, (int, np.integer))
        or int(min_labelled_per_group) < 1
    ):
        raise ConfigurationError(
            f"{fn}: min_labelled_per_group={min_labelled_per_group!r} must be an integer of "
            "at least 1"
        )
    if not (0.5 < float(confidence_level) < 1.0):
        raise ConfigurationError(
            f"{fn}: confidence_level={confidence_level!r} must lie in (0.5, 1)"
        )
    for c in (outcome, true_attribute):
        if c not in df.columns:
            raise ConfigurationError(f"{fn}: {c!r} is not a column of the frame")
    groups, p = _membership(df, fn, membership)
    necessity = _gate(necessity_record, as_of)
    out: Dict[str, Any] = {
        "status": STATUS_COULD_NOT_CHECK,
        "reason": None,
        "tier": 3,
        "method": "prediction_powered_ratio_bootstrap",
        "necessity": necessity,
        "outcome": outcome,
        "favourable_value": None,
        "direction_basis": None,
        "groups": groups,
        "reference_group": None,
        "n_labelled": 0,
        "n_unlabelled": 0,
        "n_rows_supplied": int(len(df)),
        "n_rows_dropped": None,
        "n_rows_without_outcome": None,
        "n_rows_without_probability": None,
        "n_labelled_dropped": None,
        "random_sample_check": None,
        "calibration": None,
        "comparisons": [],
        "confidence_level": float(confidence_level),
        "n_bootstrap": int(n_bootstrap),
        "statement": (
            "Prediction-powered estimates use the proxy on every row and correct it with its "
            "measured error on the labelled rows. The interval is valid whatever the proxy's "
            "quality, if the labelled rows are a random sample of all rows."
        ),
        "limits": [
            "The labelled rows must be a simple random sample of the same rows; a sample of "
            "volunteers or of one site is not, and the interval is then not valid.",
            "A difference not shown is not evidence that there is none.",
        ],
    }
    if not necessity["valid"]:
        out["reason"] = (
            "inferred special-category data is processed only under a necessity record: "
            + necessity["reason"]
        )
        return out
    coded, fav, basis, why = _coded_outcome(df[outcome], outcome, favourable_values)
    if coded is None:
        out["reason"] = why
        return out
    out["favourable_value"] = fav
    out["direction_basis"] = basis
    keep = _count_dropped(
        out,
        fn,
        outcome,
        np.isnan(coded),
        np.isnan(p).any(axis=1),
        "the interval is valid only if the labelled rows that remain are still a random "
        "sample of the rows that remain, which this function cannot check",
    )
    # The labelled rows lost are counted apart: the method rests on the labelled
    # rows being a random sample, and losing some of them non-randomly breaks it.
    out["n_labelled_dropped"] = int((~keep & df[true_attribute].notna().to_numpy()).sum())
    y, pk = coded[keep], p[keep]
    problem = _probability_problem(pk)
    if problem is not None:
        out["reason"] = problem
        return out
    pk = pk / pk.sum(axis=1, keepdims=True)
    truth = df.loc[keep, true_attribute].reset_index(drop=True)
    lab = truth.notna().to_numpy()
    a = truth.astype(str).to_numpy()
    unknown = sorted(set(a[lab]) - set(groups))
    if unknown:
        out["reason"] = (
            f"the true attribute holds values that are not groups of the membership: {unknown[:5]}"
        )
        return out
    n_l, n_u = int(lab.sum()), int((~lab).sum())
    out["n_labelled"], out["n_unlabelled"] = n_l, n_u
    if n_l < 2 or n_u < 2:
        out["reason"] = "the prediction-powered estimate needs labelled and unlabelled rows"
        return out
    from scipy import stats as _st

    # Random-sample check: the parts should look alike on what is seen everywhere.
    # Both parts hold at least two rows here (checked above).
    p_out = float(_st.ttest_ind(y[lab], y[~lab], equal_var=False).pvalue)
    p_prob = [
        float(_st.ttest_ind(pk[lab, k], pk[~lab, k], equal_var=False).pvalue)
        for k in range(len(groups))
    ]
    worst = min([p_out] + [v for v in p_prob if math.isfinite(v)])
    out["random_sample_check"] = {
        "outcome_rate_labelled": float(y[lab].mean()),
        "outcome_rate_unlabelled": float(y[~lab].mean()),
        "smallest_pvalue": worst,
        "warning": (
            "the labelled rows differ from the others (p < 0.01 on the outcome or a probability); "
            "they may not be a random sample, and the interval would then not be valid"
        )
        if worst < 0.01
        else None,
    }
    z = float(_st.norm.ppf(0.975))
    calib = {}
    for k, g in enumerate(groups):
        share = float((a[lab] == g).mean())
        mean_p = float(pk[lab, k].mean())
        den = 1 + z * z / n_l
        centre = (share + z * z / (2 * n_l)) / den
        half = z * math.sqrt(share * (1 - share) / n_l + z * z / (4 * n_l * n_l)) / den
        calib[g] = {
            "observed_share": share,
            "mean_probability": mean_p,
            "share_ci": [max(0.0, centre - half), min(1.0, centre + half)],
            "calibrated_in_the_large": bool(centre - half <= mean_p <= centre + half),
        }
    out["calibration"] = {
        "per_group": calib,
        "all_calibrated_in_the_large": all(c["calibrated_in_the_large"] for c in calib.values()),
        "note": "in the large only: the tier-2 bounds also need calibration within each cell",
    }
    expected = pk.mean(axis=0)
    if reference_group is not None:
        if str(reference_group) not in groups:
            raise ConfigurationError(f"{fn}: reference_group {reference_group!r} is not a group")
        ref = groups.index(str(reference_group))
    else:
        ref = int(expected.argmax())
    out["reference_group"] = groups[ref]
    li, ui = np.where(lab)[0], np.where(~lab)[0]

    def rate(k: int, il: np.ndarray, iu: np.ndarray) -> float:
        ind = (a[il] == groups[k]).astype(float)
        num = _ppi_point(y[iu] * pk[iu, k], y[il] * pk[il, k], y[il] * ind)
        den = _ppi_point(pk[iu, k], pk[il, k], ind)
        return num / den if den > 0 else float("nan")

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    boots = [
        (li[rng.integers(0, n_l, n_l)], ui[rng.integers(0, n_u, n_u)])
        for _ in range(int(n_bootstrap))
    ]
    tail = (1.0 - float(confidence_level)) / 2.0
    for k in range(len(groups)):
        if k == ref:
            continue
        rec: Dict[str, Any] = {
            "group": groups[k],
            "reference_group": groups[ref],
            "n_labelled_group": int((a[lab] == groups[k]).sum()),
            "n_labelled_reference": int((a[lab] == groups[ref]).sum()),
            "estimate": None,
            "interval": None,
            "state": STATUS_COULD_NOT_CHECK,
            "reason": None,
            "labels_only": None,
            "proxy_only": None,
        }
        wk = float((pk[:, k] * y).sum() / pk[:, k].sum())
        wr = float((pk[:, ref] * y).sum() / pk[:, ref].sum())
        rec["proxy_only"] = {"value": wk - wr, "note": "proxy-weighted, no correction"}
        if min(rec["n_labelled_group"], rec["n_labelled_reference"]) < int(min_labelled_per_group):
            rec["reason"] = (
                f"fewer than {min_labelled_per_group} labelled rows of the group or the reference"
            )
            out["comparisons"].append(rec)
            continue
        yk = y[lab][a[lab] == groups[k]]
        yr = y[lab][a[lab] == groups[ref]]
        rec["labels_only"] = {"value": float(yk.mean() - yr.mean()), "note": "labelled rows only"}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            est = rate(k, li, ui) - rate(ref, li, ui)
            draws = np.array([rate(k, bl, bu) - rate(ref, bl, bu) for bl, bu in boots])
        draws = draws[np.isfinite(draws)]
        if not math.isfinite(est) or len(draws) < 0.9 * int(n_bootstrap):
            rec["reason"] = "the estimate could not be formed (a group's estimated size is zero)"
            out["comparisons"].append(rec)
            continue
        lo, hi = float(np.quantile(draws, tail)), float(np.quantile(draws, 1.0 - tail))
        if hi - lo <= 1e-12:
            # NO SPREAD IS NOT CERTAINTY, the rule of llm.judge_inference.ppi_mean
            # (follow-up, 2026-11-29). With every labelled row of both groups
            # favourable and nothing for the proxy to correct, every draw was the
            # same and the comparison read interval [0.0, 0.0],
            # no_difference_shown: a width of zero from labels that carry no
            # estimate of their own variance. The labels alone still say
            # something: each group's exact binomial (Clopper-Pearson) interval.
            def exact(v: np.ndarray) -> List[float]:
                k_, n_ = int(v.sum()), int(v.size)
                a_ = 1.0 - float(confidence_level)
                low = 0.0 if k_ == 0 else float(_st.beta.ppf(a_ / 2.0, k_, n_ - k_ + 1))
                high = 1.0 if k_ == n_ else float(_st.beta.ppf(1.0 - a_ / 2.0, k_ + 1, n_ - k_))
                return [low, high]

            rec["labels_only"]["exact_interval_group"] = exact(yk)
            rec["labels_only"]["exact_interval_reference"] = exact(yr)
            rec["reason"] = (
                f"every bootstrap draw gave the same difference ({float(est):+.3f}): the labelled "
                "outcomes have no spread for the correction to estimate its uncertainty from, and a "
                "zero-width interval is not certainty; the labels' own exact intervals per group "
                "are in labels_only"
            )
            out["comparisons"].append(rec)
            continue
        # A DIFFERENCE OF TWO RATES LIES IN [-1, 1] (follow-up, 2026-11-29). Each
        # rate is a ratio of two separately corrected estimates, so the point and
        # the percentile interval can leave the range: measured [-1.04, -0.94]
        # with a flat proxy, estimate -1.04. Intersecting the interval with
        # [-1, 1] keeps its coverage exactly (the true difference is always
        # inside), and projecting the estimate onto the range never moves it
        # away from the truth, so both are clipped and the raw values disclosed.
        # An interval wholly outside the range has nothing left after the cut:
        # the correction is not working on these rows (the labelled rows may not
        # be a random sample), which is a refusal, not a measurement.
        if hi < -1.0 or lo > 1.0:
            rec["range_clipped"] = {"estimate": float(est), "interval": [lo, hi]}
            rec["reason"] = (
                f"the whole {float(confidence_level):.0%} interval [{lo:+.3f}, {hi:+.3f}] lies "
                "outside -1 to 1, the range a difference of two rates can take: the "
                "prediction-powered correction is not working on these rows (check that the "
                "labelled rows are a random sample)"
            )
            out["comparisons"].append(rec)
            continue
        clipped_lo, clipped_hi = max(lo, -1.0), min(hi, 1.0)
        clipped_est = min(max(float(est), -1.0), 1.0)
        if (clipped_lo, clipped_hi, clipped_est) != (lo, hi, float(est)):
            rec["range_clipped"] = {"estimate": float(est), "interval": [lo, hi]}
        rec.update({"estimate": clipped_est, "interval": [clipped_lo, clipped_hi]})
        lo, hi = clipped_lo, clipped_hi
        if lo > 0.0 or hi < 0.0:
            rec["state"] = "difference_shown"
            rec["reason"] = "the interval excludes zero"
        else:
            rec["state"] = "no_difference_shown"
            rec["reason"] = "the interval contains zero; this is not evidence of no difference"
        if "range_clipped" in rec:
            rec["reason"] += (
                "; the estimate or interval fell outside -1 to 1 and was cut to that range "
                "(the raw values are in range_clipped)"
            )
        out["comparisons"].append(rec)
    out["status"] = STATUS_MEASURED
    out["reason"] = f"{n_l} labelled and {n_u} unlabelled rows"
    if out["n_rows_dropped"]:
        out["reason"] += (
            f"; {out['n_rows_dropped']} row(s) with no outcome or probability left out, "
            f"{out['n_labelled_dropped']} of them labelled"
        )
    return out
