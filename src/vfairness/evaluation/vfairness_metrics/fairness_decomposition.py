"""Additive decomposition of a group-fairness disparity (Lundberg-style).

Attributes a demographic-parity-style group disparity in the model's mean score
to individual input features, and does so EXACTLY. Because the per-instance
Shapley contributions sum to ``prediction - base_value`` (the completeness
axiom), the group-mean difference of those contributions sums to the group-mean
prediction difference, which is the disparity. The base value cancels, so

    sum_j per_feature[j]  ==  total_disparity      (to within ~1e-6)

This makes the fairness disparity and the feature attributions ONE object: it
shows WHICH features carry the disparity, and, cross-referenced with each
feature's correlation to the protected attribute, which carry it via a proxy.

Model-agnostic (any ``predict(X) -> scores`` callable). No ``shap`` / ``dowhy``
dependency: it uses the permutation-Shapley matrix from
``FeatureAttributionExplainer`` (which is exact-additive by construction).

Not imported from the package __init__ (keeps ``import vfairness`` light):

    from vfairness.evaluation.vfairness_metrics.fairness_decomposition import (
        fairness_decomposition,
    )
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from vfairness._json_boundary import _json_boundary

from .attribution import FeatureAttributionExplainer, _as_2d_array, _feature_names


@dataclass
class FairnessDecompositionResult:
    metric: str  # e.g. 'demographic_parity'
    protected_attribute: str
    group_advantaged: str  # the higher-mean-prediction group
    group_disadvantaged: str
    total_disparity: float  # mean_adv(pred) - mean_dis(pred)
    base_value: float
    per_feature: Dict[str, float]  # signed contribution of each feature to the disparity
    # |corr(feature, protected indicator)|, 0..1, or None when that correlation
    # could NOT be measured (too few rows, a constant column, non-finite values).
    # None is a third state: such a feature is neither flagged as a proxy nor
    # cleared of being one, and `notes` names it with the reason. Until
    # 2026-09-16 the unmeasurable cases returned 0.0, "definitely not a proxy".
    proxy_scores: Dict[str, Optional[float]]
    flagged_proxies: List[
        str
    ]  # features that carry disparity AND correlate with the protected attr
    residual: float  # total_disparity - sum(per_feature); ~0 by construction
    n: int
    severity: str
    interpretation: str
    notes: List[str] = field(default_factory=list)
    # READINESS-6, 2026-09-10. The rows this verdict was actually measured on.
    # `n` alone cannot say whether it is the whole dataset or a budgeted sample,
    # and the answer changes the verdict; see `fairness_decomposition`.
    n_rows_supplied: int = 0
    subsampled: bool = False
    # Rows behind the compared pair. A 'critical' verdict off 1 row per group is
    # not the same evidence as one off 500, and `n` alone cannot say so.
    n_advantaged: int = 0
    n_disadvantaged: int = 0
    # Whether the additivity identity in `notes` was CHECKED, and not merely
    # asserted. None is could-not-check (a non-finite residual), never a pass.
    additivity_verified: Optional[bool] = None
    # G-25, 2026-11-23. Bootstrap intervals, filled only when n_bootstrap > 0:
    # the rows of each compared group are resampled with replacement and the
    # per-row contributions re-averaged. They carry the sampling error of the
    # rows, not the Monte Carlo error of the permutations. ``per_feature_share_ci``
    # is the contribution over the total disparity per draw, None for a feature
    # when a draw's disparity is not on the point estimate's side.
    n_bootstrap: int = 0
    total_disparity_ci: Optional[List[float]] = None
    per_feature_ci: Dict[str, Optional[List[float]]] = field(default_factory=dict)
    per_feature_share_ci: Dict[str, Optional[List[float]]] = field(default_factory=dict)
    # G2-R2 re-audit, 2026-12-01. The smallest group the comparison may be made on,
    # and the groups left out for being smaller ({label: rows measured}).
    min_group_size: int = 0
    groups_below_minimum: Dict[str, int] = field(default_factory=dict)
    # G2-R3 re-audit, 2026-12-01. Rows whose group label is absent (the package's
    # one absence rule, _favourable.group_label_is_absent): left out of every
    # group and every figure above, and counted here.
    n_rows_without_group: int = 0
    # The lower end of the disparity's own interval (see _graded_severity), and
    # why no severity band was graded when ``severity`` is 'not_graded'.
    disparity_lower_bound: Optional[float] = None
    severity_reason: Optional[str] = None

    @_json_boundary
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _grade(total_disparity: float) -> str:
    mag = abs(total_disparity)
    # NaN COMPARES FALSE AGAINST EVERY BOUND, so an unmeasurable disparity fell
    # through all four bands to "info", the band that means "no material
    # disparity". Measured 2026-09-10 with a model whose predictions are all
    # NaN: severity 'info' and the interpretation "No material demographic
    # parity disparity". Not measured is not the all-clear.
    if not np.isfinite(mag):
        return "not_assessable"
    if mag >= 0.20:
        return "critical"
    if mag >= 0.10:
        return "high"
    if mag >= 0.05:
        return "medium"
    if mag > 1e-9:
        return "low"
    return "info"


#: Lower edge of each graded band; the band below it is the next entry down.
_BAND_FLOORS = {"critical": 0.20, "high": 0.10, "medium": 0.05, "low": 1e-9}
_NEXT_LOWER = {"critical": "high", "high": "medium", "medium": "low", "low": "info"}
#: Two-sided level of the interval the severity rule reads.
_SEVERITY_CONFIDENCE = 0.95


def _graded_severity(
    preds_a: "np.ndarray", preds_d: "np.ndarray", total_disparity: float, n_pairs: int
) -> "tuple[str, Optional[float], Optional[str]]":
    """``(severity, lower_bound, reason)``: a band only where the uncertainty excludes the one below.

    A BAND IS GRADED FROM WHAT THE ROWS CAN SHOW, NOT FROM THE POINT ALONE (G2-R3
    re-audit, 2026-12-01). The 8-row floor kept single rows out, but a model blind
    to the group still read high or critical in 12 of 40 seeds with an 8-row third
    group and 17 of 40 at 8 + 8 rows (0 of 40 at 200 + 200): a mean over eight rows
    is noisy, and the reported pair is the most extreme of several. The disparity
    is a difference of two group means of the predictions, so its standard error is
    Welch's, ``sqrt(s_a^2/n_a + s_d^2/n_d)`` over the measured rows, and its lower
    bound is ``|disparity| - t * se`` at the lower end of a two-sided 95% interval
    with Welch-Satterthwaite degrees of freedom, Bonferroni-adjusted over the
    ``n_pairs`` pairs the reported one was chosen from (the pair of most extreme
    means is a selection). The point's band is graded only when that bound clears
    the band's floor, i.e. excludes the next-lower band; otherwise the value is
    reported with severity 'not_graded' and the reason. 'info' (no disparity at
    all) and 'not_assessable' have no lower band and pass through.
    """
    band = _grade(total_disparity)
    if band not in _BAND_FLOORS:
        return band, None, None
    mag = abs(total_disparity)
    n_a, n_d = int(preds_a.size), int(preds_d.size)
    va = float(np.var(preds_a, ddof=1)) if n_a > 1 else float("nan")
    vd = float(np.var(preds_d, ddof=1)) if n_d > 1 else float("nan")
    se = float(np.sqrt(va / n_a + vd / n_d)) if n_a > 1 and n_d > 1 else float("nan")
    tail = (1.0 - _SEVERITY_CONFIDENCE) / 2.0 / max(1, int(n_pairs))
    if not np.isfinite(se):
        lower = float("nan")
    elif se == 0.0:
        # Constant predictions within each group: the difference is exact.
        lower = mag
    else:
        num = (va / n_a + vd / n_d) ** 2
        den = (va / n_a) ** 2 / (n_a - 1) + (vd / n_d) ** 2 / (n_d - 1)
        dof = num / den if den > 0 else float(n_a + n_d - 2)
        try:
            from scipy import stats as _st

            crit = float(_st.t.ppf(1.0 - tail, dof))
        except ImportError:  # pragma: no cover - scipy ships with the package
            from ._statistics import _norm_ppf

            crit = float(_norm_ppf(1.0 - tail))
        lower = mag - crit * se
    floor = _BAND_FLOORS[band]
    if np.isfinite(lower) and lower >= floor:
        return band, float(lower), None
    shown = "could not be computed" if not np.isfinite(lower) else f"is {lower:.3f}"
    reason = (
        f"the disparity's magnitude {mag:.3f} falls in the '{band}' band, but the lower end of "
        f"its {_SEVERITY_CONFIDENCE:.0%} interval {shown} (Welch standard error over "
        f"{n_a} and {n_d} rows"
        + (f", Bonferroni over {int(n_pairs)} candidate pairs" if n_pairs > 1 else "")
        + f"), which does not exclude the '{_NEXT_LOWER[band]}' band below {floor:g}, so no "
        "severity is graded. The value is measured; its band is not established by these rows"
    )
    return "not_graded", (float(lower) if np.isfinite(lower) else None), reason


def _rows_of(prot: "np.ndarray", label: Any) -> "np.ndarray":
    """Rows whose label equals ``label``, compared one by one as Python values."""
    return np.fromiter((bool(v == label) for v in prot), dtype=bool, count=len(prot))


def _label_names(groups: Sequence[Any]) -> Dict[Any, str]:
    """Text of each group label: ``str``, or ``repr`` where two labels print the same.

    1 and '1' are two groups when the column holds both types, and ``str`` would
    publish both as '1'.
    """
    texts = [str(g) for g in groups]
    return {
        g: (repr(g.item() if isinstance(g, np.generic) else g) if texts.count(t) > 1 else t)
        for g, t in zip(groups, texts)
    }


# Minimum rows in the compared pair before a |correlation| means anything.
# A Pearson correlation through 2 points is +-1 BY CONSTRUCTION (a line through
# two points is exact) and has no degrees of freedom until n = 3; 8 is the
# stated floor below which this module will not publish a proxy score.
_MIN_PROXY_CORR_ROWS = 8

# Minimum rows a group needs before it may be one side of the compared pair. The
# same small-n reason as the proxy floor above, and the same number: with no
# advantaged_group the pair is the two groups with the most extreme mean
# predictions, and a group of one row is almost always one of them, so a single
# row was graded 'critical' (G2-R2 re-audit, 2026-12-01).
MIN_GROUP_ROWS = _MIN_PROXY_CORR_ROWS


def _abs_corr(feature_col: "np.ndarray", indicator: "np.ndarray") -> Optional[float]:
    """|Pearson correlation| between a feature and the protected indicator.

    Point-biserial when the feature is continuous and the indicator binary; a
    plain correlation otherwise.

    Returns ``None`` -- COULD NOT CHECK -- when the correlation is not
    measurable. BGL-S2 (2026-09-16), two fabrications lived here at once and
    they ran in opposite directions:

      * NO SAMPLE-SIZE FLOOR. At n = 2 every feature scores exactly 1.0, an
        arithmetic artefact, and 1.0 clears the 0.30 proxy threshold. Executed
        on 2 rows: proxy_scores {'f0': 1.0, 'f1': 1.0, 'f2': 1.0}, f0 entered
        flagged_proxies and was written into prose a human reads as "Proxy
        features carrying it: f0" -- a named accusation against a feature whose
        correlation with the protected attribute was never measurable.
      * THE 0.0 FALLBACKS. A constant feature and an all-NaN feature both
        returned 0.0 on perfectly healthy 400-row data, i.e. "measured, and
        definitely not a proxy", for a correlation whose denominator is zero.

    None keeps both out of ``flagged_proxies`` (as 0.0 did) while saying which
    features were not checked, so "no proxy found" cannot be read off a feature
    nobody could look at. Variation is tested with np.unique on the RAW column,
    never a std/variance comparison against zero.
    """
    f = np.asarray(feature_col, dtype=float)
    g = np.asarray(indicator, dtype=float)
    if f.size < _MIN_PROXY_CORR_ROWS:
        return None
    if not (np.isfinite(f).all() and np.isfinite(g).all()):
        return None
    if np.unique(f).size < 2 or np.unique(g).size < 2:
        return None
    c = float(np.corrcoef(f, g)[0, 1])
    if not np.isfinite(c):
        return None
    return abs(c)


def _abs_corr_reason(feature_col: "np.ndarray", indicator: "np.ndarray") -> str:
    """Why ``_abs_corr`` could not measure this column. Reported, not guessed."""
    f = np.asarray(feature_col, dtype=float)
    if f.size < _MIN_PROXY_CORR_ROWS:
        return f"only {f.size} rows in the compared pair, below the floor of {_MIN_PROXY_CORR_ROWS}"
    if not np.isfinite(f).all():
        return f"{int((~np.isfinite(f)).sum())} of {f.size} values are not finite"
    if np.unique(f).size < 2:
        return "the column has a single distinct value, so a correlation is undefined"
    return "the correlation did not evaluate to a finite number"


def fairness_decomposition(
    predict,
    X: Any,
    protected: Sequence,
    feature_names: Optional[Sequence[str]] = None,
    metric: str = "demographic_parity",
    advantaged_group: Optional[Any] = None,
    n_permutations: int = 25,
    max_rows: int = 200,
    random_state: int = 42,
    proxy_corr_threshold: float = 0.30,
    proxy_contribution_share: float = 0.10,
    baseline: str = "mean",
    n_bootstrap: int = 0,
    confidence: float = 0.95,
) -> FairnessDecompositionResult:
    """Decompose a group-fairness disparity into per-feature contributions.

    Parameters
    ----------
    predict : callable ``predict(X_2d) -> scores`` (probabilities preferred).
    X : 2D feature matrix (DataFrame or array).
    protected : per-row protected-attribute values (aligned with X rows).
    metric : the disparity being decomposed. ``'demographic_parity'`` (default)
        decomposes the difference in mean predicted score between groups.
    advantaged_group : which protected value is the higher-scoring reference. If
        omitted, the two groups with the most extreme mean predictions are used
        (advantaged = higher mean), so the reported disparity is non-negative.
    proxy_corr_threshold / proxy_contribution_share : a feature is flagged as a
        proxy when it both correlates with the protected attribute (|corr| >=
        threshold) and carries a meaningful share of the disparity.
    max_rows : attribution budget. When ``X`` has more rows than this, the
        decomposition is measured on a SEEDED STRATIFIED SAMPLE of ``max_rows``
        rows (proportional within each protected value, at least one row per
        value), a warning is raised, and the result records it in ``notes``,
        ``n_rows_supplied`` and ``subsampled``. It was a head slice until
        2026-09-10; see the comment at the sampling site.
    n_bootstrap : when above 0, percentile intervals at ``confidence`` for the
        total disparity, each feature's contribution and each feature's share
        of the disparity, from that many resamples of the compared groups' rows
        (``total_disparity_ci``, ``per_feature_ci``, ``per_feature_share_ci``).
        They describe the sampling error of the rows; the permutation error of
        the attribution is not in them. Default 0: no interval, as before.

    Rows whose ``protected`` value is absent (``_favourable.group_label_is_absent``:
    missing, None, pd.NA, a blank or an absence spelling such as 'nan') belong to
    no group: they are left out and counted in ``n_rows_without_group``. Labels
    keep their own type, so 1 and '1' are two groups (published as ``1`` and
    ``'1'``).

    ``severity`` is the band of ``|total_disparity|`` (critical 0.20, high 0.10,
    medium 0.05, low above 0, info 0) only when the lower end of the disparity's
    95% interval (Welch standard error over the compared rows, Bonferroni over
    the pairs the reported one was chosen from) clears that band's floor. Else it
    is ``'not_graded'``: the value is reported, ``severity_reason`` says why, and
    ``disparity_lower_bound`` carries the bound.

    Raises
    ------
    ValueError
        When no two groups can be ranked, including when a group's mean
        prediction is not a finite number. Refusing is deliberate: there is no
        honest advantaged/disadvantaged pair to report, and reporting one would
        be a fabricated verdict.
        Also when fewer than two groups have ``MIN_GROUP_ROWS`` (8) measured rows,
        or ``advantaged_group`` has fewer: a group below the floor is left out of
        the comparison with a warning, and named with its row count in
        ``groups_below_minimum`` and ``notes``.
    ConfigurationError
        When ``n_permutations`` is not a whole number of at least 1, ``max_rows``
        not one of at least 1, or ``n_bootstrap`` not one of at least 0.

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: fairness_decomposition. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    # No ordering sampled means no attribution, and the all-NaN matrix that
    # follows was refused further down as "check that predict returns finite
    # scores", blaming the model for the caller's budget (G2 consolidation,
    # 2026-12-01). Refused here, by name.
    from vfairness.evaluation.vfairness_metrics._statistics import _whole_count
    from vfairness.exceptions import ConfigurationError

    n_permutations = _whole_count("fairness_decomposition", "n_permutations", n_permutations)
    if n_permutations < 1:
        raise ConfigurationError(
            f"fairness_decomposition: n_permutations must be at least 1, got {n_permutations}: "
            "a Shapley value is an average over sampled feature orderings, and none would be "
            "sampled"
        )
    # The same for the row budget and the resample count: max_rows=0 still measured
    # two rows, -3 one, and n_bootstrap=1.5 raised a raw TypeError.
    max_rows = _whole_count("fairness_decomposition", "max_rows", max_rows)
    if max_rows < 1:
        raise ConfigurationError(
            f"fairness_decomposition: max_rows must be at least 1, got {max_rows}: it is the "
            "number of rows the attribution is measured on"
        )
    n_bootstrap = _whole_count("fairness_decomposition", "n_bootstrap", n_bootstrap)
    if n_bootstrap < 0:
        raise ConfigurationError(
            f"fairness_decomposition: n_bootstrap must be 0 (no interval) or more, got {n_bootstrap}"
        )
    Xarr = _as_2d_array(X).astype(float)
    if Xarr.ndim != 2:
        raise ValueError("X must be 2D (n_samples, n_features)")
    # THE LABELS ARE KEPT AS THEY WERE WRITTEN (G2-R3 re-audit, 2026-12-01).
    # np.asarray made one dtype of them: 1 and '1' merged into the group '1', and
    # a pandas string column with <NA> raised a raw TypeError at the floor below.
    # An object array keeps each label's own type and value.
    labels = list(protected)
    if len(labels) != Xarr.shape[0]:
        raise ValueError(f"protected length ({len(labels)}) must match X rows ({Xarr.shape[0]}).")
    names = list(_feature_names(X, Xarr.shape[1], feature_names))

    # A ROW WITH NO GROUP LABEL BELONGS TO NO GROUP (G2-R3 re-audit, 2026-12-01).
    # NaN and None became groups named 'nan' and 'None': 200 + 200 rows of 'a' and
    # 'b' with 30 unlabelled rows read 'nan' as the advantaged group, 0.331,
    # 'critical'. The package's one absence rule decides; those rows are left out
    # of the attribution and every group, warned about and counted.
    from vfairness._favourable import group_label_is_absent

    absent = np.fromiter((group_label_is_absent(v) for v in labels), dtype=bool, count=len(labels))
    n_without_group = int(absent.sum())
    n_supplied = int(Xarr.shape[0])
    if n_without_group:
        if n_without_group == len(labels):
            raise ValueError(
                f"COULD NOT CHECK: all {n_without_group} rows have no group label, so no group "
                "could be compared and no disparity was measured. This is not a finding of parity."
            )
        warnings.warn(
            f"fairness_decomposition: {n_without_group} of {n_supplied} row(s) have no group "
            "label (missing, None or a blank) and were left out of every group and of the "
            "attribution. They are counted in n_rows_without_group.",
            UserWarning,
            stacklevel=2,
        )
        Xarr = Xarr[~absent]
        labels = [v for v, a in zip(labels, absent) if not a]
    prot = np.empty(len(labels), dtype=object)
    for i, v in enumerate(labels):
        prot[i] = v

    # Subsample BEFORE attribution so X and protected stay aligned.
    #
    # READINESS-6, 2026-09-10. THIS WAS `Xarr[:max_rows]`, A HEAD SLICE, and a
    # head slice is not a sample. Row order carries meaning in real data (sorted
    # by date, by branch, by score, by the order an export ran), so the first 200
    # rows are a population, not a draw from one. Measured this day on 2000 rows
    # whose first 200 happened to be disparity-free: the verdict read
    # severity='low', disparity +0.0002, flagged_proxies=[], where the data the
    # caller passed gives severity='critical', disparity +0.7200,
    # flagged_proxies=['proxy']. 1800 of 2000 rows were discarded with no
    # warning, no note, and no field recording that anything had been dropped.
    #
    # Fixed as a SEEDED STRATIFIED sample: proportional within each protected
    # value, at least one row per value, so the budget cannot silently delete a
    # group and turn a disparity into a missing comparison. Deterministic for a
    # given ``random_state``, and the truncation is now disclosed three ways: a
    # warning, a note on the result, and the ``n_rows_supplied`` /
    # ``subsampled`` fields.
    n_labelled = int(Xarr.shape[0])
    subsampled = n_labelled > max_rows
    if subsampled:
        sample_rng = np.random.default_rng(random_state)
        by_value: Dict[Any, List[int]] = {}
        for i, v in enumerate(prot.tolist()):
            by_value.setdefault(v, []).append(i)
        picked: List[np.ndarray] = []
        for idx_list in by_value.values():
            idx_arr = np.asarray(idx_list)
            take = max(1, int(np.floor(max_rows * idx_arr.size / n_labelled)))
            take = min(take, idx_arr.size)
            picked.append(sample_rng.choice(idx_arr, size=take, replace=False))
        sel = np.concatenate(picked) if picked else np.arange(0)
        if sel.size < max_rows:
            # Proportional allocation floors, so top the budget back up from the
            # rows not already drawn rather than under-using it.
            rest = np.setdiff1d(np.arange(n_labelled), sel)
            extra = min(max_rows - sel.size, rest.size)
            if extra:
                sel = np.concatenate([sel, sample_rng.choice(rest, size=extra, replace=False)])
        sel = np.sort(sel)
        Xarr = Xarr[sel]
        prot = prot[sel]
        warnings.warn(
            f"fairness_decomposition measured {Xarr.shape[0]} of {n_labelled} rows: "
            f"max_rows={max_rows} caps the attribution budget. The rows are a seeded "
            f"stratified sample (random_state={random_state}), not the first "
            f"{max_rows}, but the disparity reported is a SAMPLE ESTIMATE. Raise "
            "max_rows to decompose every row.",
            UserWarning,
            stacklevel=2,
        )

    explainer = FeatureAttributionExplainer(predict, feature_names=names)
    mat = explainer.shapley_matrix(
        Xarr,
        background=Xarr,
        n_permutations=n_permutations,
        random_state=random_state,
        baseline=baseline,
    )
    values = np.asarray(mat["values"], dtype=float)  # (n_rows, n_feat)
    base_value = float(mat["base_value"])
    preds = np.asarray(mat["predictions"], dtype=float)

    # Resolve the two groups to compare.
    all_groups = list(dict.fromkeys(prot.tolist()))
    label_text = _label_names(all_groups)

    # A GROUP BELOW THE FLOOR IS NOT COMPARED (G2-R2 re-audit, 2026-12-01). Without
    # an advantaged_group the pair is the two most extreme group means, and a mean
    # over one row is extreme by chance: 200 + 200 rows of 'a' and 'b' with one row
    # of 'c', the model blind to the group, read 'a' over 'c' at 0.224, 'critical',
    # with no word about the size of 'c' (the same rows without 'c': 0.043, 'low').
    # Left out, counted, and said, on the rows actually measured.
    group_rows = {g: int(np.sum(_rows_of(prot, g))) for g in all_groups}
    below = {g: n for g, n in group_rows.items() if n < MIN_GROUP_ROWS}
    uniques = [g for g in all_groups if g not in below]
    if below:
        shown = ", ".join(
            f"'{label_text[g]}' ({n} row{'s' if n != 1 else ''})" for g, n in below.items()
        )
        warnings.warn(
            f"fairness_decomposition: {len(below)} group(s) have fewer than {MIN_GROUP_ROWS} "
            f"measured rows and were left out of the comparison: {shown}. A mean over so few "
            "rows is extreme by chance, so it cannot be one side of the reported disparity."
            + (" Raise max_rows to measure more of their rows." if subsampled else ""),
            UserWarning,
            stacklevel=2,
        )
    if advantaged_group is not None and advantaged_group in below:
        raise ValueError(
            f"COULD NOT CHECK: advantaged_group '{label_text[advantaged_group]}' has "
            f"{below[advantaged_group]} "
            f"measured row(s), below the minimum of {MIN_GROUP_ROWS}, so no disparity from it "
            "was measured. This is not a finding of parity."
        )
    if len(all_groups) >= 2 and len(uniques) < 2:
        raise ValueError(
            f"COULD NOT CHECK: fewer than two groups have at least {MIN_GROUP_ROWS} measured rows "
            f"({', '.join(f'{label_text[g]!r}: {n}' for g, n in group_rows.items())}), so no pair "
            "could be compared and no disparity was measured. This is not a finding of parity."
        )

    # A GROUP WHOSE MEAN PREDICTION IS NOT A NUMBER CANNOT BE RANKED, and
    # `max`/`min` over NaN do not say so: they return whichever key they saw
    # first. Measured 2026-09-10 with a model returning all-NaN scores,
    # group_advantaged and group_disadvantaged both came back 'A' and the
    # interpretation read "No material demographic parity disparity between
    # groups 'A' and 'A'". Refused here rather than ranked, because there is no
    # honest advantaged/disadvantaged pair to report and no disparity was
    # measured: this is COULD NOT CHECK, not a finding of parity.
    unrankable = [
        g
        for g in uniques
        if not np.isfinite(
            float(np.mean(preds[_rows_of(prot, g)])) if np.any(_rows_of(prot, g)) else np.nan
        )
    ]
    if unrankable:
        raise ValueError(
            "mean prediction is not a finite number for group(s) "
            f"{', '.join(repr(label_text[g]) for g in unrankable)}, so no advantaged/disadvantaged "
            "pair could be resolved and no disparity was measured. This is COULD NOT "
            "CHECK, not a finding of parity: check that `predict` returns finite scores "
            "for every row."
        )

    if advantaged_group is not None:
        adv = advantaged_group
        others = [u for u in uniques if u != adv]
        if not others:
            raise ValueError("advantaged_group leaves no comparison group.")
        # Disadvantaged = the remaining group with the lowest mean prediction.
        dis = min(others, key=lambda g: float(preds[_rows_of(prot, g)].mean()))
    else:
        if len(uniques) < 2:
            raise ValueError("protected attribute must have at least two groups.")
        group_means = {g: float(preds[_rows_of(prot, g)].mean()) for g in uniques}
        adv = max(group_means, key=group_means.__getitem__)
        dis = min(group_means, key=group_means.__getitem__)

    mask_a = _rows_of(prot, adv)
    mask_d = _rows_of(prot, dis)
    if mask_a.sum() == 0 or mask_d.sum() == 0:
        raise ValueError("both groups must be present in the sample.")

    total_disparity = float(preds[mask_a].mean() - preds[mask_d].mean())

    per_feature: Dict[str, float] = {}
    for j, name in enumerate(names):
        contrib = float(values[mask_a, j].mean() - values[mask_d, j].mean())
        per_feature[name] = contrib

    residual = float(total_disparity - sum(per_feature.values()))

    total_ci: Optional[List[float]] = None
    feature_ci: Dict[str, Optional[List[float]]] = {}
    share_ci: Dict[str, Optional[List[float]]] = {}
    if n_bootstrap > 0:
        if not 0.0 < confidence < 1.0:
            raise ValueError(f"confidence must lie strictly between 0 and 1, got {confidence}")
        boot_rng = np.random.default_rng(random_state)
        idx_a = np.flatnonzero(mask_a)
        idx_d = np.flatnonzero(mask_d)
        totals = np.empty(n_bootstrap)
        contribs = np.empty((n_bootstrap, len(names)))
        for b in range(n_bootstrap):
            ra = boot_rng.choice(idx_a, size=idx_a.size, replace=True)
            rd = boot_rng.choice(idx_d, size=idx_d.size, replace=True)
            totals[b] = preds[ra].mean() - preds[rd].mean()
            contribs[b] = values[ra].mean(axis=0) - values[rd].mean(axis=0)
        q = [100 * (1 - confidence) / 2, 100 * (1 + confidence) / 2]
        if np.isfinite(totals).all():
            total_ci = [float(v) for v in np.percentile(totals, q)]
        same_side = (
            np.isfinite(totals).all()
            and abs(total_disparity) > 1e-9
            and bool(np.all(np.sign(totals) == np.sign(total_disparity)))
            and bool(np.all(np.abs(totals) > 1e-12))
        )
        for j, name in enumerate(names):
            col = contribs[:, j]
            feature_ci[name] = (
                [float(v) for v in np.percentile(col, q)] if np.isfinite(col).all() else None
            )
            share_ci[name] = (
                [float(v) for v in np.percentile(col / totals, q)] if same_side else None
            )

    # Proxy diagnosis: correlation of each feature with the advantaged-group
    # indicator, restricted to the two compared groups.
    two_group = mask_a | mask_d
    indicator = mask_a.astype(float)[two_group]
    proxy_scores: Dict[str, Optional[float]] = {}
    unmeasured_proxies: Dict[str, str] = {}
    for j, name in enumerate(names):
        score = _abs_corr(Xarr[two_group, j], indicator)
        proxy_scores[name] = score
        if score is None:
            unmeasured_proxies[name] = _abs_corr_reason(Xarr[two_group, j], indicator)

    # A feature whose correlation could NOT be measured is neither flagged nor
    # cleared: it is excluded here and named in `notes` and the interpretation
    # below, so "no proxy found" can never be read off a feature nobody looked
    # at. `None >= threshold` would also raise in Python 3, so the check is
    # explicit rather than incidental.
    flagged_proxies: List[str] = []
    if abs(total_disparity) > 1e-9:
        for name in names:
            score = proxy_scores[name]
            if score is None:
                continue
            carries = abs(per_feature[name]) >= proxy_contribution_share * abs(total_disparity)
            correlated = score >= proxy_corr_threshold
            if carries and correlated:
                flagged_proxies.append(name)

    # The pair was chosen from every pair of comparable groups when no
    # advantaged_group was given, and from the others against it when one was.
    n_pairs = (
        len(uniques) - 1 if advantaged_group is not None else len(uniques) * (len(uniques) - 1) // 2
    )
    severity, disparity_lower, severity_reason = _graded_severity(
        preds[mask_a], preds[mask_d], total_disparity, n_pairs
    )
    adv_text, dis_text = label_text[adv], label_text[dis]
    top = sorted(per_feature.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
    top_str = ", ".join(f"{n} ({v:+.3f})" for n, v in top) if top else "no feature"
    if severity == "not_assessable":
        # Defence in depth: the guard above refuses an unrankable group, so this
        # is only reachable if the disparity itself is unmeasurable for some
        # other reason. It must still never read as the all-clear.
        interpretation = (
            f"COULD NOT CHECK the {metric.replace('_', ' ')} disparity between groups "
            f"'{adv_text}' and '{dis_text}': it evaluated to {total_disparity}. This is not a "
            "finding of parity."
        )
    elif severity == "info":
        interpretation = (
            f"No material {metric.replace('_', ' ')} disparity between groups "
            f"'{adv_text}' and '{dis_text}' (disparity {total_disparity:+.3f})."
        )
    else:
        # The "diffuse" sentence is an affirmative all-clear about proxies, so it
        # may only be said about features that were actually measured. Anything
        # unmeasurable is named instead of being absorbed into the clearance.
        if flagged_proxies:
            proxy_note = f" Proxy features carrying it: {', '.join(flagged_proxies)}."
        elif len(unmeasured_proxies) == len(names):
            proxy_note = (
                " NO feature's correlation with the protected attribute could be measured "
                f"({'; '.join(f'{k}: {v}' for k, v in unmeasured_proxies.items())}), so "
                "whether this disparity runs through a proxy is UNKNOWN, not ruled out."
            )
        elif unmeasured_proxies:
            proxy_note = (
                " No MEASURABLE feature both correlates with the protected attribute and"
                f" carries a large share; {len(unmeasured_proxies)} feature(s) could not be"
                f" checked ({', '.join(unmeasured_proxies)}), so a proxy there is not ruled"
                " out."
            )
        else:
            proxy_note = (
                " No single feature both correlates with the protected attribute and"
                " carries a large share, so the disparity is diffuse."
            )
        interpretation = (
            f"A {total_disparity:+.3f} {metric.replace('_', ' ')} disparity favours "
            f"group '{adv_text}' over '{dis_text}'. It decomposes additively across features; "
            f"the largest contributors are {top_str}.{proxy_note}"
        )
        if severity == "not_graded":
            interpretation += f" No severity is graded: {severity_reason}."

    # THE ADDITIVITY GUARANTEE IS NOW STATED ONLY WHERE IT WAS CHECKED.
    # The first note asserted "per-feature contributions sum to the total
    # disparity" unconditionally, and the only thing that could contradict it was
    # `abs(residual) > 1e-6`, which is False for a NaN residual. Measured
    # 2026-09-10 on an unmeasurable decomposition: residual=nan, and the result
    # carried the guarantee as its sole note with nothing having been verified.
    # Three states: verified / exceeded / could-not-check.
    notes: List[str] = []
    additivity_verified: Optional[bool] = None
    if not np.isfinite(residual):
        notes.append(
            f"COULD NOT CHECK the additive identity: the decomposition residual is "
            f"{residual}, so it is unknown whether the per-feature contributions sum "
            "to the total disparity. This is not a verified decomposition."
        )
    elif abs(residual) > 1e-6:
        additivity_verified = False
        notes.append(
            "Additive Shapley decomposition: per-feature contributions sum to the "
            "total disparity (the base value cancels across groups)."
        )
        notes.append(
            f"Decomposition residual {residual:.2e} exceeds 1e-6; increase "
            "n_permutations for a tighter identity."
        )
    else:
        additivity_verified = True
        notes.append(
            "Additive Shapley decomposition: per-feature contributions sum to the "
            f"total disparity (the base value cancels across groups); verified, "
            f"residual {residual:.2e} is within 1e-6."
        )
    if unmeasured_proxies:
        notes.append(
            "COULD NOT CHECK the proxy correlation for "
            f"{', '.join(f'{k} ({v})' for k, v in unmeasured_proxies.items())}. "
            "Their proxy_scores are None, not 0.0: they are neither flagged as proxies "
            "nor cleared of being one."
        )
    # What the attribution itself disclosed (a feature with no baseline to be
    # measured against) is carried into this result, so it does not stop one
    # layer down in a dict nobody holding the decomposition ever sees.
    notes.extend(f"shapley_matrix: {note}" for note in mat.get("notes") or [])
    if n_bootstrap > 0:
        notes.append(
            f"Intervals: {int(n_bootstrap)} bootstrap resamples of each compared group's rows, "
            f"percentile at {confidence:.0%}. They carry the sampling error of the rows, not the "
            "Monte Carlo error of the permutations behind each contribution."
        )
    if subsampled:
        notes.append(
            f"Measured on a seeded stratified sample of {int(Xarr.shape[0])} of the "
            f"{n_labelled} rows "
            + ("with a group label" if n_without_group else "supplied")
            + f" (max_rows={max_rows}); the disparity and every "
            "per-feature contribution are sample estimates, not the whole dataset."
        )
    if below:
        notes.append(
            f"Left out of the comparison for having fewer than {MIN_GROUP_ROWS} measured rows: "
            + ", ".join(f"'{label_text[g]}' ({n})" for g, n in below.items())
            + "."
        )
    if n_without_group:
        notes.append(
            f"Left out of every group: {n_without_group} row(s) with no group label (missing, "
            "None or a blank); they are counted in n_rows_without_group, not read as a group."
        )
    if severity == "not_graded":
        notes.append(f"Severity not graded: {severity_reason}.")
    if len(uniques) > 2:
        notes.append(
            f"Protected attribute has {len(uniques)} groups; compared the "
            f"highest-mean ('{adv_text}') against the lowest-mean ('{dis_text}')."
        )

    return FairnessDecompositionResult(
        metric=metric,
        protected_attribute=str(getattr(protected, "name", "protected")),
        group_advantaged=adv_text,
        group_disadvantaged=dis_text,
        total_disparity=total_disparity,
        base_value=base_value,
        per_feature=per_feature,
        proxy_scores=proxy_scores,
        flagged_proxies=flagged_proxies,
        residual=residual,
        n=int(Xarr.shape[0]),
        severity=severity,
        interpretation=interpretation,
        notes=notes,
        n_rows_supplied=n_supplied,
        subsampled=subsampled,
        n_advantaged=int(mask_a.sum()),
        n_disadvantaged=int(mask_d.sum()),
        additivity_verified=additivity_verified,
        n_bootstrap=int(max(0, n_bootstrap)),
        total_disparity_ci=total_ci,
        per_feature_ci=feature_ci,
        per_feature_share_ci=share_ci,
        min_group_size=MIN_GROUP_ROWS,
        groups_below_minimum={label_text[g]: n for g, n in below.items()},
        n_rows_without_group=n_without_group,
        disparity_lower_bound=disparity_lower,
        severity_reason=severity_reason,
    )
