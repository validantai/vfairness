"""
Unit 4: A/B Testing for Fairness: ExperimentAnalysis
=====================================================

Multi-objective analysis, causal inference, and automated decision
recommendation for fairness A/B tests.

Once :class:`FairnessExperiment` has produced an :class:`ExperimentResult`,
this module provides deeper analytics:

- **Pareto frontier**: Identify variants that are optimal across multiple
  objectives (e.g. revenue *and* fairness).
- **Mediation analysis**: Decompose total treatment effects into direct and
  indirect pathways (Baron & Kenny framework).
- **Heterogeneous treatment effects (CATE)**: Conditional Average Treatment
  Effect per intersection.
- **Temporal stability**: Assess whether treatment effects are stable over
  time.
- **Spillover detection**: Check for interference between treatment and
  control groups in clustered designs.
- **Decision recommendation**: Automated deployment guidance that balances
  fairness and business objectives.

References
----------
Baron, R. M. & Kenny, D. A. (1986).  The moderator–mediator variable
  distinction in social psychological research.
Deng, A. et al. (2023).  Multi-objective optimization in online
  controlled experiments.
Module 4, Part 4, Unit 4: A/B Testing for Fairness.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from vfairness._json_boundary import _json_boundary

from ..._not_assessed import warn_not_assessed
from ...evaluation.vfairness_metrics._statistics import (
    _norm_cdf,
    validate_parameter,
)
from ...exceptions import ConfigurationError
from .power import _json_number

try:
    from scipy import stats as scipy_stats

    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def _is_ranked_value(value: Any) -> bool:
    """True only for a real, finite, non-bool number: the only kind of metric
    value that can take part in a dominance comparison.

    A numpy bool is a bool too (G2-09 audit, 2026-12-01): ``np.True_`` is not a
    Python ``bool``, so it was read as 1.0 and a yes/no flag dominated a measured
    0.5 on the Pareto frontier.
    """
    if value is None or isinstance(value, (bool, np.bool_)):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _verdict_is_known(verdict: Any) -> bool:
    """True only for a three-state verdict something actually decided.

    ``None`` is the could-not-check state that :mod:`experiment` produces when
    a test cannot run, and pandas leaves ``NaN`` behind when a column carrying
    ``None`` is coerced to float, so both answer the same way here. Written as
    a positive test because a bare ``if verdict:`` reads ``None`` as ``False``,
    which re-collapses the producer's three states into two one layer down.

    Written without a ``return False`` under an ``is None`` guard on purpose:
    that is the exact shape scripts/scan_fabricated_verdicts.py exists to find,
    and a three-state helper should not have to be argued out of the ledger.
    """
    unmeasured = verdict is None or (isinstance(verdict, float) and not np.isfinite(verdict))
    return not unmeasured


#: Rounding at the size of the data below which a residual spread is no spread at all.
_ROUNDING_TOLERANCE = 1e-12


def _no_spread(spread: float, scale: float) -> bool:
    """True when ``spread`` is zero up to rounding at the size of ``scale``.

    The idea of ``vfairness.llm.clustered.no_spread``, kept here so this module
    does not import the LLM package: a fit whose residuals are zero up to
    rounding is a deterministic relation, measured without spread, and its test
    is decided exactly (p 0 for a coefficient that is not zero, p 1 for one that
    is), never by a standard error of 0 turned into a t of 0 and a p of 1.
    """
    return bool(np.isfinite(spread)) and abs(spread) <= _ROUNDING_TOLERANCE * max(1.0, abs(scale))


def _sums_of_squares_finite(*columns: np.ndarray) -> bool:
    """Whether every column's centred sum of squares is a finite number."""
    with np.errstate(over="ignore", invalid="ignore"):
        for col in columns:
            centred = col - np.mean(col)
            if not (np.all(np.isfinite(centred)) and np.isfinite(np.sum(centred * centred))):
                return False
    return True


def _inference_line(metadata: Any) -> str:
    """The methodology line naming how the rows were treated, or nothing.

    "Design: cluster" was printed above a row-level analysis (G2-09 audit,
    2026-12-01); the result now records how its tests treated the rows, and the
    report says it. A result built before that record existed prints nothing.
    """
    inference = (metadata or {}).get("inference")
    if inference == "cluster_means":
        # A result kept from before G2-R3 (2026-12-01) carries no test name and
        # was tested by the pooled t; a newer one names its test.
        test = metadata.get("cluster_test") or "pooled t on cluster means"
        return (
            f"Inference: {test}, by {metadata.get('cluster_column')!r} "
            "(each cluster weighs equally)\n"
        )
    if inference == "cluster_robust":
        return f"Inference: cluster-robust, by {metadata.get('cluster_column')!r}\n"
    if inference == "independent_rows":
        return "Inference: rows treated as independent\n"
    return ""


def _p_display(p_value: Any) -> str:
    """``p=0.0123`` for a measured p-value, a phrase for one nobody measured.

    ``f"{float('nan'):.4f}"`` renders ``nan``, which reads as a value in a
    sentence that also states a verdict, so the two are never printed together.
    """
    if not _is_ranked_value(p_value):
        return "no p-value reported"
    return f"p={float(p_value):.4f}"


# Result Dataclasses


@dataclass
class ParetoPoint:
    """A single point in the multi-objective space.

    Attributes
    ----------
    variant : str
        Variant identifier (e.g. ``'treatment'``, ``'control'``).
    metrics : dict[str, float]
        Metric name → value.
    is_pareto_optimal : bool or None
        ``True`` if this point is on the Pareto frontier, ``False`` if another
        ranked variant dominates it, ``None`` when the variant could not be
        ranked at all because it has no measured value for a metric in the
        comparison set (listed in ``missing_metrics``).
    dominates : list[str]
        Variants dominated by this point.
    missing_metrics : list[str]
        Metrics in the comparison set this variant has no measured value for.
        Non-empty whenever ``is_pareto_optimal`` is ``None``, except when no
        variant carries any metric at all, where there is no comparison set to
        be missing from and every variant is ``None``.
    """

    variant: str
    metrics: Dict[str, float]
    is_pareto_optimal: Optional[bool] = False
    dominates: List[str] = field(default_factory=list)
    missing_metrics: List[str] = field(default_factory=list)

    @_json_boundary
    def to_dict(self) -> Dict[str, Any]:
        # The one to_dict of this module without the boundary (G2-09 audit,
        # 2026-12-01): a pd.NA metric, which compute_pareto_frontier itself reads
        # as unmeasured, passed through and json.dumps raised "Object of type NAType
        # is not JSON serializable". The boundary writes it as null.
        return {
            "variant": self.variant,
            # An unmeasured float (nan, inf) is null at the JSON boundary, as in
            # every other to_dict here; any other unranked value (None, a label)
            # passes through as before. `missing_metrics` says which were absent.
            "metrics": {
                k: (
                    round(float(v), 6)
                    if _is_ranked_value(v)
                    else (None if isinstance(v, (float, np.floating)) else v)
                )
                for k, v in self.metrics.items()
            },
            "is_pareto_optimal": self.is_pareto_optimal,
            "dominates": self.dominates,
            "missing_metrics": self.missing_metrics,
        }


@dataclass
class CausalDecomposition:
    """Mediation analysis decomposition.

    Implements the Baron & Kenny (1986) four-step framework to separate
    the total treatment effect into direct and indirect components.

    Attributes
    ----------
    total_effect : float
        Total treatment effect on outcome.
    direct_effect : float
        Effect not mediated by the mediator variable.
    indirect_effect : float
        Effect transmitted through the mediator.
    mediator : str
        Name of the mediating variable.
    proportion_mediated : float
        ``|indirect_effect / total_effect|``, clamped into 0–1, or ``nan`` when
        there is no total effect to apportion (Baron & Kenny step 1 did not
        hold) or no fittable regression at all. ``nan`` is a could-not-check
        and is NOT a proportion of zero: read it beside
        ``proportion_mediated_raw``, which carries the unclamped ratio, so a
        clamped 1.0 is visible as a clamp rather than as full mediation
        (G04, 2026-09-30).
    proportion_mediated_raw : float
        The unclamped ``|indirect / total|`` ratio behind
        ``proportion_mediated``, ``nan`` when the proportion was not computed.
        Greater than 1 means the indirect path exceeds the total effect
        (inconsistent, or suppression), which the clamped field cannot show.
    steps_satisfied : dict[str, bool or None]
        Which Baron & Kenny steps passed. ``None`` for a step that could not be
        tested at all, which is not the same as a step that failed; every value
        is ``None`` when the decomposition itself could not be fitted.
    """

    total_effect: float
    direct_effect: float
    indirect_effect: float
    mediator: str
    proportion_mediated: float
    steps_satisfied: Dict[str, Optional[bool]] = field(default_factory=dict)
    proportion_mediated_raw: float = float("nan")

    def to_dict(self) -> Dict[str, Any]:
        """The decomposition as STRICT-JSON data; a could-not-check is ``None``.

        Every effect and proportion here is ``nan`` when it was not computed,
        and ``round(nan, 4)`` stayed ``nan``, which ``json.dumps`` writes as the
        bare token ``NaN``: not JSON, refused outright under
        ``allow_nan=False``, so the one decomposition with a refusal to report
        was the one a strict consumer could not read (BGL4 audit). ``None``
        is the encoding this package uses for the third state at a JSON
        boundary (see ``vfairness.llm._base._json_safe``), and the key stays
        present holding null, so it is still not a measured 0.0. The dataclass
        fields keep the float ``nan`` for in-process callers.
        """
        return {
            "total_effect": _json_number(self.total_effect, 6),
            "direct_effect": _json_number(self.direct_effect, 6),
            "indirect_effect": _json_number(self.indirect_effect, 6),
            "mediator": self.mediator,
            "proportion_mediated": _json_number(self.proportion_mediated, 4),
            "proportion_mediated_raw": _json_number(self.proportion_mediated_raw, 4),
            "steps_satisfied": self.steps_satisfied,
        }


@dataclass
class TemporalStabilityResult:
    """Temporal stability assessment of treatment effects.

    Attributes
    ----------
    periods : list[str]
        Time period labels that yielded an effect estimate.
    effects_over_time : list[float]
        Treatment effect per period, one entry per label in ``periods``.
    is_stable : bool or None
        ``True`` if the effect is statistically stable over time, ``False`` if
        a trend was found, and ``None`` when the trend could not be tested:
        fewer than two periods held enough rows to estimate an effect, or only
        two did (a line through two points leaves its test no degree of
        freedom). ``None`` is NOT a synonym for ``True``: an empty ``periods``
        list means nothing was measured, not that everything was steady.
    trend_slope : float
        OLS slope of effect vs. period index (near-zero = stable), ``nan`` when
        fewer than two period effects were measured; with exactly two it is
        their difference, measured but untested.
    trend_p_value : float
        P-value for the trend slope (t test at n - 2 degrees of freedom),
        ``nan`` when ``is_stable`` is ``None``.
    n_periods_measured : int
        How many period bins produced an effect estimate.
    n_periods_unmeasurable : int
        How many period bins were dropped for holding too few rows in one arm.
    n_rows_without_time : int
        Rows that carry no timestamp, so belong to no period and take no part in
        any period effect (G2-09 audit, 2026-12-01).
    """

    periods: List[str]
    effects_over_time: List[float]
    is_stable: Optional[bool]
    trend_slope: float
    trend_p_value: float = 1.0
    n_periods_measured: int = 0
    n_periods_unmeasurable: int = 0
    n_rows_without_time: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "periods": self.periods,
            # The p-value is nan exactly when is_stable is None (the slope too,
            # unless two periods measured it); at the JSON boundary that is null,
            # not the bare NaN token.
            "effects_over_time": [_json_number(e, 6) for e in self.effects_over_time],
            "is_stable": self.is_stable,
            "trend_slope": _json_number(self.trend_slope, 6),
            "trend_p_value": _json_number(self.trend_p_value, 6),
            "n_periods_measured": self.n_periods_measured,
            "n_periods_unmeasurable": self.n_periods_unmeasurable,
            "n_rows_without_time": self.n_rows_without_time,
        }


#: Column order of the CATE frame :meth:`ExperimentAnalysis.
#: heterogeneous_treatment_effects` builds, kept beside it so an EMPTY frame can
#: carry the same schema instead of the (0, 0) frame with no columns at all that
#: it used to return (G04, 2026-09-30). Pinned against the populated frame by
#: tests/test_surface_grade_g04.py so the two cannot drift apart.
_CATE_COLUMNS: Tuple[str, ...] = (
    "intersection",
    "cate",
    "ci_lower",
    "ci_upper",
    "p_value",
    "effect_size_d",
    "significant",
    "powered",
    "n_control",
    "n_treatment",
)


class RecommendationDecision(Enum):
    """Automated recommendation for experiment outcome."""

    DEPLOY_TREATMENT = "deploy_treatment"
    KEEP_CONTROL = "keep_control"
    EXTEND_EXPERIMENT = "extend_experiment"
    INVESTIGATE_FURTHER = "investigate_further"


@dataclass
class ExperimentRecommendation:
    """Automated deployment recommendation.

    Attributes
    ----------
    decision : RecommendationDecision
        Recommended action.
    confidence : float
        Confidence in the recommendation (0–1).
    reasoning : list[str]
        Bullet-point reasoning chain.
    trade_offs : dict[str, str]
        Key trade-offs identified.
    caveats : list[str]
        Important caveats and limitations.
    """

    decision: RecommendationDecision
    confidence: float
    reasoning: List[str]
    trade_offs: Dict[str, str] = field(default_factory=dict)
    caveats: List[str] = field(default_factory=list)

    @_json_boundary
    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision.value,
            "confidence": round(self.confidence, 4),
            "reasoning": self.reasoning,
            "trade_offs": self.trade_offs,
            "caveats": self.caveats,
        }


class ExperimentAnalysis:
    """Multi-objective analysis and decision support for fairness A/B tests.

    Accepts an :class:`ExperimentResult` (from :class:`FairnessExperiment`)
    and optionally a :class:`MetricsStore` for integration with the
    reporting pipeline.

    Parameters
    ----------
    experiment_result : ExperimentResult
        Result from ``FairnessExperiment.run_full_analysis()``.
    experiment : FairnessExperiment, optional
        The experiment instance (needed for mediation / temporal analysis
        that requires raw data access).
    store : MetricsStore, optional
        Optional integration with the Unit 3 reporting store.

    Examples
    --------
    >>> analysis = ExperimentAnalysis(result, experiment=exp)
    >>> pareto = analysis.compute_pareto_frontier(metrics)
    >>> rec = analysis.decision_recommendation()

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

    Ledger row: experiment_analysis. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """

    def __init__(
        self,
        experiment_result,
        experiment=None,
        store=None,
    ) -> None:
        self.result = experiment_result
        self.experiment = experiment
        self.store = store

    # Pareto Frontier

    def compute_pareto_frontier(
        self,
        metrics_dict: Dict[str, Dict[str, float]],
        maximize: Optional[List[str]] = None,
    ) -> List[ParetoPoint]:
        """Compute the Pareto frontier for multi-objective optimisation.

        Given a set of variants with multiple metric values, identifies
        which variants are *Pareto-optimal*, i.e. no other variant is
        better in all objectives simultaneously.

        Parameters
        ----------
        metrics_dict : dict[str, dict[str, float]]
            ``{variant_name: {metric_name: value, ...}, ...}``
        maximize : list[str], optional
            Metric names to maximise (all others are minimised). Defaults
            to maximise all metrics.

        Returns
        -------
        list[ParetoPoint]
            One point per variant, in input order. The comparison set is the
            union of metric names over all variants. A variant with no
            measured value for one of them cannot be ranked: it is returned
            with ``is_pareto_optimal=None`` and ``missing_metrics`` filled, a
            warning names it, and it takes no part in the dominance
            comparison among the fully measured variants.

        Examples
        --------
        >>> metrics = {
        ...     "treatment": {"revenue": 1.05, "fairness": 0.95},
        ...     "control":   {"revenue": 1.00, "fairness": 0.98},
        ... }
        >>> pareto = analysis.compute_pareto_frontier(metrics)
        """
        if not metrics_dict:
            return []

        variants = list(metrics_dict.keys())

        # PARETO (audit 6, 2026-09-09). The comparison set used to be the FIRST
        # variant's keys and a variant missing one of them got
        # `.get(m, 0)`: an unmeasured metric entered the dominance comparison
        # as a measured 0 and the variant came out is_pareto_optimal=True, a
        # legitimate-looking trade-off point. Measured: A={acc:0.5,fair:0.9},
        # B={acc:0.9} -> both optimal=True, no warning, B's fairness unknown.
        # Now the comparison set is the union over all variants (first-seen
        # order) and a variant that lacks any of it is not ranked at all.
        metric_names: List[str] = []
        for v in variants:
            for m in metrics_dict[v]:
                if m not in metric_names:
                    metric_names.append(m)
        if not metric_names:
            # NOTHING TO COMPARE IS NOT A FRONTIER (G2-09 audit, 2026-12-01). With no
            # metric on any variant the dominance test below compared empty vectors,
            # found nobody dominated, and published every variant Pareto-optimal with
            # no warning, while the same variants holding NaN metrics read None. A
            # variant with no measured metric cannot be ranked, however it was encoded.
            warnings.warn(
                f"compute_pareto_frontier: none of the {len(variants)} variant(s) carries "
                f"any metric, so there is nothing to rank them on: every variant is "
                f"reported with is_pareto_optimal=None, not as optimal.",
                UserWarning,
                stacklevel=2,
            )
            return [
                ParetoPoint(variant=v, metrics=metrics_dict[v], is_pareto_optimal=None)
                for v in variants
            ]
        # G04 (2026-09-30): `maximize or metric_names` INVERTED THE FRONTIER for
        # a caller who passed an empty list, because an empty list is falsy and
        # the default took over. "Maximise none of them" is the natural way to
        # say "every one of these metrics is a cost", which is the normal case
        # for disparity metrics, and it was answered with "maximise all of
        # them". Measured that day on {"A": {"cost": 10.0}, "B": {"cost": 1.0}}:
        #
        #   maximize=None   -> A optimal, B dominated   (correct default)
        #   maximize=[]     -> A optimal, B dominated   (the exact inversion)
        #   maximize=["x"]  -> B optimal, A dominated   (refused since P2: no metric "x")
        #
        # The cheapest variant was returned as the dominated one, silently, and
        # the direction machinery underneath was working the whole time.
        # `is None` is the only test that distinguishes "not supplied" from
        # "supplied as empty".
        maximize = metric_names if maximize is None else list(maximize)
        # P2 audit (2026-11-29): a name that matches no metric (a typo,
        # "accuracy" for "acc", or another case) was ignored in silence and every
        # real metric minimised, the same inversion the empty-list fix above
        # closed for one input form. A direction nobody can apply is refused.
        unknown = [m for m in maximize if m not in metric_names]
        if unknown:
            raise ConfigurationError(
                f"compute_pareto_frontier: maximize names {unknown}, which match no metric "
                f"of these variants ({metric_names}). Every metric not named is minimised, "
                f"so a misspelt name would turn its metric into a cost."
            )

        missing: Dict[str, List[str]] = {}
        for v in variants:
            gaps = [m for m in metric_names if not _is_ranked_value(metrics_dict[v].get(m))]
            if gaps:
                missing[v] = gaps
        if missing:
            warnings.warn(
                "compute_pareto_frontier: "
                + "; ".join(
                    f"variant '{v}' has no measured value for {gaps}" for v, gaps in missing.items()
                )
                + ". These variants cannot be ranked: reported with is_pareto_optimal=None "
                "and left out of the dominance comparison among the others.",
                UserWarning,
                stacklevel=2,
            )
        ranked = [v for v in variants if v not in missing]

        # Build matrix (rows = ranked variants, cols = metrics), with sign
        # flip for minimised metrics so that Pareto = max in all cols.
        matrix = np.zeros((len(ranked), len(metric_names)))
        for i, v in enumerate(ranked):
            for j, m in enumerate(metric_names):
                val = float(metrics_dict[v][m])
                matrix[i, j] = val if m in maximize else -val

        # Find Pareto-optimal points among the ranked variants
        verdict: Dict[str, Tuple[bool, List[str]]] = {}
        for i, v in enumerate(ranked):
            dominated_by_any = False
            dominates = []
            for k, other in enumerate(ranked):
                if k == i:
                    continue
                # Does other dominate i?
                if np.all(matrix[k] >= matrix[i]) and np.any(matrix[k] > matrix[i]):
                    dominated_by_any = True
                # Does i dominate other?
                if np.all(matrix[i] >= matrix[k]) and np.any(matrix[i] > matrix[k]):
                    dominates.append(other)
            verdict[v] = (not dominated_by_any, dominates)

        points: List[ParetoPoint] = []
        for v in variants:
            if v in missing:
                points.append(
                    ParetoPoint(
                        variant=v,
                        metrics=metrics_dict[v],
                        is_pareto_optimal=None,
                        dominates=[],
                        missing_metrics=missing[v],
                    )
                )
            else:
                is_optimal, dominates = verdict[v]
                points.append(
                    ParetoPoint(
                        variant=v,
                        metrics=metrics_dict[v],
                        is_pareto_optimal=is_optimal,
                        dominates=dominates,
                    )
                )

        return points

    # Mediation Analysis (Baron & Kenny)

    def mediation_analysis(
        self,
        mediator_column: str,
    ) -> CausalDecomposition:
        """Baron & Kenny mediation analysis.

        Decomposes the total treatment effect into direct and indirect
        components mediated through ``mediator_column``.

        Four steps:

        1. Treatment → Outcome (total effect, *c*)
        2. Treatment → Mediator (*a*)
        3. Treatment + Mediator → Outcome (*c′* direct, *b* mediator)
        4. Indirect = *a × b*; Proportion mediated = indirect / total

        Parameters
        ----------
        mediator_column : str
            Column name of the mediating variable.

        Returns
        -------
        CausalDecomposition
        """
        if self.experiment is None:
            raise ValueError(
                "mediation_analysis requires the experiment instance "
                "(pass experiment= to ExperimentAnalysis)."
            )

        # Build combined data with treatment indicator
        ctrl = self.experiment.control.copy()
        treat = self.experiment.treatment.copy()
        ctrl["_treatment"] = 0
        treat["_treatment"] = 1
        combined = pd.concat([ctrl, treat], ignore_index=True)

        outcome = self.experiment.outcome
        T = combined["_treatment"].values.astype(float)
        Y = combined[outcome].values.astype(float)
        M = combined[mediator_column].values.astype(float)

        # Remove rows that hold no finite value. AN INFINITY IS NOT A MEASUREMENT
        # (G2-09 audit, 2026-12-01): only NaN was filtered, so one infinite outcome
        # (log(0) in a log metric) in 200 rows left every effect NaN while the step
        # verdicts read False, True, True, False, and an infinite mediator value
        # published step 2 "treatment does not move the mediator" from a NaN fit.
        # The rows dropped are counted in a warning.
        valid = np.isfinite(T) & np.isfinite(Y) & np.isfinite(M)
        n_infinite = int(np.sum(np.isinf(Y) | np.isinf(M)))
        if n_infinite:
            warnings.warn(
                f"ExperimentAnalysis.mediation_analysis: {n_infinite} row(s) hold an "
                f"infinite outcome or {mediator_column!r} value and are left out of every "
                f"fit, like rows with a missing value ({int(valid.size - valid.sum())} "
                f"of {valid.size} rows dropped in all). An infinity is not a measurement "
                f"(a log of zero, an overflow); check the outcome's transformation.",
                UserWarning,
                stacklevel=2,
            )
        T, Y, M = T[valid], Y[valid], M[valid]

        # GUARD ABOVE THE DISPATCH (G04, 2026-09-30). Every number below comes
        # out of an OLS fit, and both fits answer a fabricated value rather
        # than refusing when they have nothing to fit: `_ols_coef` returns
        # `(0.0, 1.0)` for a regressor with no variance, and
        # `_ols_two_predictors` substitutes `sigma2 = 1e10` for n <= 3, which
        # drives every p-value to 1.0. Measured that day on a mediator column
        # that was entirely missing, so ZERO rows survived the filter above:
        #
        #   {'total_effect': 0.0, 'direct_effect': 0.0, 'indirect_effect': 0.0,
        #    'proportion_mediated': 0.0,
        #    'steps_satisfied': {'step1...': False, 'step2...': False,
        #                        'step3_mediator_controls_treatment': True,
        #                        'step4...': False}}
        #
        # A complete causal decomposition, including a satisfied Baron & Kenny
        # step, out of no data at all, announced by nothing louder than a numpy
        # "Mean of empty slice" RuntimeWarning. The three preconditions checked
        # here are shared by all four steps, so they are checked once, above the
        # fits, and sabotaging this block reddens every step at once.
        n_valid = int(T.size)
        if n_valid < 4:
            reason = (
                f"only {n_valid} row(s) carry a treatment indicator, an outcome AND a "
                f"{mediator_column!r} value; the two-predictor regression of step 3 needs "
                f"more observations than coefficients (at least 4)"
            )
        elif np.unique(T).size < 2:
            reason = (
                "every surviving row is in the same arm, so there is no treatment "
                "contrast to decompose"
            )
        elif np.ptp(Y) <= 0.0:
            reason = f"the outcome {outcome!r} is constant over the surviving rows"
        elif not _sums_of_squares_finite(Y, M):
            # A FINITE VALUE CAN STILL OVERFLOW THE FIT (G2-R re-audit, 2026-12-01):
            # one outcome of 1e308 is finite, passes the filter above, and its
            # square overflows the regression, which published a total effect of
            # 1e306 beside step verdicts False/True/True/False.
            reason = (
                f"the outcome {outcome!r} or {mediator_column!r} holds values so large "
                "that their squares overflow the regression (above about 1e154); rescale "
                "the column"
            )
        else:
            reason = ""
        if reason:
            warn_not_assessed(
                "ExperimentAnalysis.mediation_analysis",
                measured=0,
                total=int(valid.size),
                unit=f"rows could support a mediation fit ({reason})",
                requirement="Baron & Kenny needs a fittable regression at every step",
                reporting="every effect nan, every step None (could not check)",
                instead_of="a complete decomposition of zeros with step 3 satisfied",
            )
            nan = float("nan")
            return CausalDecomposition(
                total_effect=nan,
                direct_effect=nan,
                indirect_effect=nan,
                mediator=mediator_column,
                proportion_mediated=nan,
                proportion_mediated_raw=nan,
                steps_satisfied={
                    "step1_treatment_to_outcome": None,
                    "step2_treatment_to_mediator": None,
                    "step3_mediator_controls_treatment": None,
                    "step4_mediator_significant": None,
                },
            )

        steps: Dict[str, Optional[bool]] = {}

        # A STEP IS DECIDED BY A TEST THAT RAN (G2-09 audit, 2026-12-01): `nan <
        # 0.05` is False, which reads "this path is absent", so a step whose p-value
        # is not a number is None (could not check) and never a verdict.
        def _below(p_value: float) -> Optional[bool]:
            return bool(p_value < 0.05) if np.isfinite(p_value) else None

        # Step 1: T → Y (total effect c)
        c, c_p = self._ols_coef(T, Y)
        steps["step1_treatment_to_outcome"] = _below(c_p)

        # Step 2: T → M (path a)
        a, a_p = self._ols_coef(T, M)
        steps["step2_treatment_to_mediator"] = _below(a_p)

        # A MEDIATOR THE TREATMENT DETERMINES CANNOT BE SEPARATED FROM IT (P2
        # audit, 2026-11-29). With M a linear function of T (M = T exactly) the
        # design of step 3 is rank-deficient, and least squares answered with its
        # minimum-norm split: direct 1.533, indirect 1.533, proportion_mediated
        # 0.5, for a decomposition the data cannot identify. The total effect and
        # path a are still measured; the split and steps 3 and 4 are not.
        design = np.column_stack([np.ones(n_valid), T, M])
        if np.linalg.matrix_rank(design) < 3:
            warn_not_assessed(
                "ExperimentAnalysis.mediation_analysis",
                measured=0,
                total=1,
                unit=(
                    f"direct/indirect splits were identifiable ({mediator_column!r} is a "
                    f"linear function of the treatment in these rows)"
                ),
                requirement="step 3 needs a mediator that varies apart from the treatment",
                reporting="the total effect and path a measured; direct, indirect, the "
                "proportion and steps 3 and 4 nan / None",
                instead_of="a minimum-norm split of the collinear fit (proportion 0.5)",
            )
            nan = float("nan")
            steps["step3_mediator_controls_treatment"] = None
            steps["step4_mediator_significant"] = None
            return CausalDecomposition(
                total_effect=float(c),
                direct_effect=nan,
                indirect_effect=nan,
                mediator=mediator_column,
                proportion_mediated=nan,
                steps_satisfied=steps,
                proportion_mediated_raw=nan,
            )

        # Step 3: T + M → Y (c′ = direct, b = mediator path)
        c_prime, b, cp_p, b_p = self._ols_two_predictors(T, M, Y)
        steps["step3_mediator_controls_treatment"] = (
            bool(cp_p > 0.05 or abs(c_prime) < abs(c))
            if np.isfinite(cp_p) and np.isfinite(c_prime) and np.isfinite(c)
            else None
        )
        # Step 4: the mediator coefficient b in Y ~ T + M must itself be
        # significant (Baron & Kenny's b path). Previously hardcoded True,
        # which certified mediation through pure-noise mediators.
        steps["step4_mediator_significant"] = _below(b_p)

        indirect = a * b
        # A PROPORTION OF NOTHING IS NOT A PROPORTION (G04, 2026-09-30).
        #
        # `total = c if abs(c) > 1e-10 else 1e-10` and the clamp around it
        # published a number on the 0-to-1 "proportion mediated" scale for
        # experiments with no total effect to apportion. Measured that day on
        # 300 rows per arm where the treatment moved the MEDIATOR by 5 sd and
        # the outcome not at all:
        #
        #   total_effect      -0.010805     (step 1 NOT satisfied)
        #   indirect_effect   +2.167258     (200 times the total)
        #   proportion_mediated 1.0         "100 percent mediated"
        #
        # The clamp alone produced that 1.0; the 1e-10 substitution was not even
        # needed. A reader of the field cannot tell it from a genuine, fully
        # mediated effect. Baron & Kenny's step 1, a total effect
        # distinguishable from zero, IS the precondition for apportioning that
        # effect, and it is already computed above, so it is used rather than a
        # new threshold on a scale-dependent quantity.
        #
        # The clamp is KEPT for a measured total effect whose indirect path
        # slightly exceeds it: that is sampling noise around full mediation, not
        # a fabrication, and refusing it would delete the real finding. The raw
        # ratio is reported beside it so a clamp is visible as a clamp.
        if steps["step1_treatment_to_outcome"] is not True:
            proportion = float("nan")
            ratio = float("nan")
            warn_not_assessed(
                "ExperimentAnalysis.mediation_analysis",
                measured=0,
                total=1,
                unit=(
                    f"total effects were distinguishable from zero (c={c:.6g}, {_p_display(c_p)})"
                ),
                requirement=(
                    "a proportion mediated apportions a total effect, so Baron & Kenny "
                    "step 1 must hold before there is anything to apportion"
                ),
                reporting="proportion_mediated=nan",
                instead_of=(
                    f"the clamped ratio |{indirect:.6g} / {c:.6g}|, which reads as a "
                    f"measured share of an effect that was not established"
                ),
            )
        else:
            ratio = abs(indirect / c)
            proportion = min(max(ratio, 0.0), 1.0)

        return CausalDecomposition(
            total_effect=float(c),
            direct_effect=float(c_prime),
            indirect_effect=float(indirect),
            mediator=mediator_column,
            proportion_mediated=float(proportion),
            steps_satisfied=steps,
            proportion_mediated_raw=float(ratio),
        )

    @staticmethod
    def _ols_coef(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """Simple OLS: y = β₀ + β₁·x.  Returns (β₁, p-value).

        The p-value is the t test's at n - 2 degrees of freedom (the normal
        fallback only without scipy), NaN with no residual degree of freedom
        (two points are always fitted exactly, so nothing can be tested), and
        exact for residuals that are zero up to rounding: p 0 for a slope that is
        not zero, 1 for one that is. P2 audit (2026-11-29): the normal
        approximation at 3 degrees of freedom read a trend at exact p 0.118 as
        p 0.029, a standard error of 0 turned an exact Y = 2T into t 0 and p 1
        ("no total effect"), and two points (se 1e10) always read p 1.
        """
        n = len(x)
        x_mean, y_mean = x.mean(), y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        if ss_xx < 1e-12:
            return 0.0, 1.0
        beta = np.sum((x - x_mean) * (y - y_mean)) / ss_xx
        beta0 = y_mean - beta * x_mean
        y_hat = beta0 + beta * x
        residuals = y - y_hat
        if n <= 2:
            return float(beta), float("nan")
        scale = float(np.max(np.abs(y)))
        if _no_spread(float(np.sqrt(np.mean(residuals**2))), scale):
            return float(beta), 1.0 if _no_spread(float(beta * np.ptp(x)), scale) else 0.0
        se_beta = np.sqrt(np.sum(residuals**2) / (n - 2) / ss_xx)
        t_stat = beta / se_beta
        if _HAS_SCIPY:
            return float(beta), float(2 * scipy_stats.t.sf(abs(t_stat), df=n - 2))
        return float(beta), float(2 * _norm_cdf(-abs(t_stat)))

    @staticmethod
    def _ols_two_predictors(
        x1: np.ndarray,
        x2: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        """OLS: y = β₀ + β₁·x1 + β₂·x2.  Returns (β₁, β₂, p_β₁, p_β₂)."""
        n = len(y)
        X = np.column_stack([np.ones(n), x1, x2])
        try:
            betas = np.linalg.lstsq(X, y, rcond=None)[0]
        except np.linalg.LinAlgError:
            return 0.0, 0.0, 1.0, 1.0

        y_hat = X @ betas
        residuals = y - y_hat
        rss = np.sum(residuals**2)
        scale = float(np.max(np.abs(y))) if n else 0.0
        if n > 3 and _no_spread(float(np.sqrt(rss / n)), scale):
            # An exact fit decides each test exactly (see _ols_coef): before, a
            # residual of rounding size gave a pure-noise mediator a t in the
            # millions and certified it "significant" on an exact Y = 2T.
            exact = [
                1.0 if _no_spread(float(betas[j] * np.ptp(x)), scale) else 0.0
                for j, x in ((1, x1), (2, x2))
            ]
            return (float(betas[1]), float(betas[2]), exact[0], exact[1])
        sigma2 = rss / (n - 3) if n > 3 else 1e10

        try:
            cov = sigma2 * np.linalg.inv(X.T @ X)
            se_b1 = np.sqrt(cov[1, 1])
            se_b2 = np.sqrt(cov[2, 2])
        except np.linalg.LinAlgError:
            se_b1 = 1e10
            se_b2 = 1e10

        def _p_from_t(t_stat: float) -> float:
            # t-distribution when scipy is present (exact for OLS
            # coefficient tests); normal approximation as the fallback,
            # matching the module's existing convention.
            if _HAS_SCIPY and n > 3:
                return float(2 * scipy_stats.t.sf(abs(t_stat), df=n - 3))
            return float(2 * _norm_cdf(-abs(t_stat)))

        t1 = betas[1] / se_b1 if se_b1 > 0 else 0
        t2 = betas[2] / se_b2 if se_b2 > 0 else 0
        return (float(betas[1]), float(betas[2]), _p_from_t(t1), _p_from_t(t2))

    # Heterogeneous Treatment Effects (CATE)

    def heterogeneous_treatment_effects(self) -> pd.DataFrame:
        """Conditional Average Treatment Effect per intersection.

        Summarises the effect, CI, significance, and effect size for
        each demographic intersection from the experiment result.

        Returns
        -------
        pd.DataFrame
            One row per intersection the experiment compared. An EMPTY result
            is disclosed rather than returned in silence: the frame carries the
            column schema, a warning says why it is empty, and
            ``frame.attrs['coverage']`` records the analysed and excluded
            counts. An absence of rows here is an absence of evidence, not a
            finding that the treatment affected no intersection.
        """
        if not self.result.intersection_effects:
            # G04 (2026-09-30). `return pd.DataFrame()` made "every
            # intersection was dropped before anything was compared" and "the
            # treatment moved no intersection" the same output: shape (0, 0),
            # no columns, no warning, no coverage. This is the same defect
            # BGL5 A-operations-3 fixed in ExperimentResult.to_dataframe, at
            # the sibling surface, reached from ExperimentAnalysis instead.
            # Measured that day on two 200-row arms with min_group_size=500, so
            # both intersections were excluded:
            #   before  shape=(0, 0) columns=[] warnings=[] attrs={}, while the
            #           same result object knew n_excluded=2, and
            #           to_report_sections() then dropped the whole
            #           "Intersectional Treatment Effects" section, so the
            #           report named no intersection at all.
            #   after   shape=(0, 10) with the documented columns, one warning
            #           naming '2 intersection(s) were EXCLUDED', and
            #           attrs['coverage'].
            n_excluded = int(getattr(self.result, "n_excluded", 0) or 0)
            n_intersections = int(getattr(self.result, "n_intersections", 0) or 0)
            if n_excluded:
                why = (
                    f"{n_excluded} intersection(s) were EXCLUDED before any comparison "
                    f"(below the configured min_group_size), so no CATE was estimated "
                    f"for them"
                )
            elif n_intersections == 0:
                why = "no intersection was analysed at all, so no CATE was estimated anywhere"
            else:
                why = (
                    f"{n_intersections} intersection(s) are recorded as analysed but this "
                    f"result carries no per-intersection effect"
                )
            warnings.warn(
                f"heterogeneous_treatment_effects returned an EMPTY frame because {why}. "
                f"This is a could-not-check, not a finding that the treatment had no "
                f"effect on any intersection. See frame.attrs['coverage'].",
                UserWarning,
                stacklevel=2,
            )
            empty = pd.DataFrame(columns=list(_CATE_COLUMNS))
            empty.attrs["coverage"] = {
                "n_intersections": n_intersections,
                "n_excluded": n_excluded,
                "measured": False,
                "notes": why,
            }
            return empty

        rows = []
        for e in self.result.intersection_effects:
            rows.append(
                {
                    "intersection": str(e.intersection),
                    "cate": round(e.effect, 6),
                    "ci_lower": round(e.ci_lower, 6),
                    "ci_upper": round(e.ci_upper, 6),
                    "p_value": round(e.p_value, 6),
                    "effect_size_d": round(e.effect_size_d, 4),
                    "significant": e.significant,
                    "powered": e.powered,
                    "n_control": e.n_control,
                    "n_treatment": e.n_treatment,
                }
            )
        frame = pd.DataFrame(rows)
        frame.attrs["coverage"] = {
            "n_intersections": int(getattr(self.result, "n_intersections", len(rows)) or 0),
            "n_excluded": int(getattr(self.result, "n_excluded", 0) or 0),
            "measured": True,
            "notes": (
                f"{len(rows)} intersection(s) compared; "
                f"{int(getattr(self.result, 'n_excluded', 0) or 0)} excluded before comparison"
            ),
        }
        return frame

    # Temporal Stability

    def temporal_stability_check(
        self,
        time_column: str,
        n_periods: int = 5,
        alpha: float = 0.05,
    ) -> TemporalStabilityResult:
        """Check whether treatment effects are stable over time.

        Splits data into ``n_periods`` equal time bins and computes the
        treatment effect in each.  A linear regression of effect vs.
        period index tests for trend.

        Parameters
        ----------
        time_column : str
            Column containing time information (must be sortable).
        n_periods : int
            Number of time bins.
        alpha : float
            Significance level for trend test.

        Returns
        -------
        TemporalStabilityResult
            ``is_stable`` is ``None`` when fewer than two period bins held at
            least 5 control and 5 treatment rows, because the trend regression
            then has nothing to fit; ``trend_slope`` and ``trend_p_value`` are
            ``nan`` in that case and a warning names how many bins qualified.
        """
        if self.experiment is None:
            raise ValueError("temporal_stability_check requires the experiment instance.")

        # G04 (2026-09-30). `is_stable = p_val >= alpha` was handed an
        # UNCHECKED alpha, so the verdict could be decided by the threshold
        # alone. Measured that day on 800 rows whose trend p-value was 0.6003:
        #
        #   alpha=0.0  -> is_stable=True    a test that can NEVER find a trend
        #   alpha=1.0  -> is_stable=False   one that ALWAYS finds one
        #   alpha=-1.0 -> is_stable=True
        #   alpha=nan  -> is_stable=False   `0.6003 >= nan` is False
        #
        # The nan case is the worst: a definite "the effect is NOT stable over
        # time" out of a threshold nobody supplied, from data that showed no
        # trend at all. The refusal matches the one
        # FairnessExperiment.detect_heterogeneous_effects already applies to
        # its own alpha, so the two entries answer alike.
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
            raise ConfigurationError(
                f"temporal_stability_check: alpha must be a number, got {alpha!r}."
            )
        if not np.isfinite(float(alpha)) or not 0.0 < float(alpha) < 1.0:
            raise ConfigurationError(
                f"temporal_stability_check: alpha must be strictly between 0 and 1, got "
                f"{alpha!r}. alpha=0 can never report a trend and alpha=1 always reports "
                f"one, so the verdict would be a property of the threshold and not of "
                f"these data."
            )
        alpha = float(alpha)
        # A TREND NEEDS TWO POINTS. n_periods=0 reached pandas and produced 0
        # bins, so the method reported is_stable=None with
        # n_periods_unmeasurable=0: an honest refusal carrying a coverage line
        # that said nothing was dropped. n_periods=-3 died inside
        # `pd.qcut` with "Number of samples, -2, must be non-negative", which
        # names neither this method nor its parameter.
        if isinstance(n_periods, bool) or not isinstance(n_periods, (int, np.integer)):
            raise ConfigurationError(
                f"temporal_stability_check: n_periods must be an int, got {n_periods!r}."
            )
        if n_periods < 2:
            raise ConfigurationError(
                f"temporal_stability_check: n_periods must be at least 2, got {n_periods!r}. "
                f"A trend over fewer than two periods is not a trend, so there would be "
                f"no regression to fit and no stability to report."
            )

        ctrl = self.experiment.control.copy()
        treat = self.experiment.treatment.copy()
        ctrl["_treatment"] = 0
        treat["_treatment"] = 1
        combined = pd.concat([ctrl, treat], ignore_index=True)

        # A ROW WITH NO TIMESTAMP IS IN NO PERIOD, AND SAYS SO (G2-09 audit,
        # 2026-12-01). qcut dropped those rows in silence: 111 of 800 rows (all
        # treatment, outcome +5) without a timestamp left no count anywhere in the
        # result, the defect R-06 closed in spillover_detection.
        from ...multi_agent.harness import _label_not_recorded

        no_time = combined[time_column].map(_label_not_recorded).astype(bool).to_numpy()
        n_rows_without_time = int(no_time.sum())
        if n_rows_without_time:
            warnings.warn(
                f"ExperimentAnalysis.temporal_stability_check: {n_rows_without_time} of "
                f"{len(combined)} row(s) carry NO {time_column!r} value, so they belong to "
                f"no period and take no part in any period effect. The count is in the "
                f"result as 'n_rows_without_time'.",
                UserWarning,
                stacklevel=2,
            )
        combined = combined[~no_time].sort_values(time_column, kind="stable")

        # PERIODS ARE SPANS OF TIME, NOT OF ROW ORDER (G2-09 audit, 2026-12-01). The
        # bins were quantiles of rank(method="first"), which breaks ties by ROW
        # ORDER, and control rows precede treatment rows in the concat above: with
        # dates as timestamps a bin held the control rows of one day and the
        # treatment rows of the next, and the day-to-day drift was published as a
        # treatment effect (0.47, 3.45, 0.57, 3.53, 0.46 for a constant effect of
        # 0.5). Rows sharing a timestamp now always share a period: each distinct
        # timestamp is its own period when there are at most n_periods of them,
        # and otherwise the bins are quantiles of the tie-averaged rank.
        times = combined[time_column]
        distinct = np.sort(times.unique())
        if len(distinct) <= n_periods:
            codes = np.searchsorted(distinct, times.to_numpy())
        else:
            codes = pd.qcut(
                times.rank(method="average"), q=n_periods, labels=False, duplicates="drop"
            ).to_numpy()
        n_bins = int(len(np.unique(codes))) if len(codes) else 0
        if 0 < n_bins < n_periods:
            warnings.warn(
                f"ExperimentAnalysis.temporal_stability_check: {n_periods} periods were "
                f"asked for and the data hold {n_bins}: rows sharing a timestamp share a "
                f"period, so ties ({len(distinct)} distinct value(s) of {time_column!r}) "
                f"set how many periods exist.",
                UserWarning,
                stacklevel=2,
            )
        combined["_period"] = [f"P{int(i) + 1}" for i in np.unique(codes, return_inverse=True)[1]]

        outcome = self.experiment.outcome
        periods = []
        effects = []

        for period_label in [f"P{i + 1}" for i in range(n_bins)]:
            subset = combined[combined["_period"] == period_label]
            c_vals = subset[subset["_treatment"] == 0][outcome].dropna()
            t_vals = subset[subset["_treatment"] == 1][outcome].dropna()

            if len(c_vals) >= 5 and len(t_vals) >= 5:
                periods.append(str(period_label))
                effects.append(float(t_vals.mean() - c_vals.mean()))

        # This branch used to answer is_stable=True, trend_slope=0.0,
        # trend_p_value=1.0 with periods=[] and effects_over_time=[], and no
        # warning: the exact signature of an OLS trend test that ran and found a
        # flat line, from a function where not one period effect was computed and
        # no regression ran. The empty lists were the proof, and nothing read
        # them. Measured 2026-09-10 on 6 rows per arm binned into 5 periods:
        # {'periods': [], 'effects_over_time': [], 'is_stable': True,
        #  'trend_slope': 0.0, 'trend_p_value': 1.0}. An experiment too small to
        # measure is not an experiment whose effect held steady.
        if len(effects) < 2:
            warn_not_assessed(
                "ExperimentAnalysis.temporal_stability_check",
                measured=len(effects),
                total=n_bins,
                unit="period bins held at least 5 control and 5 treatment rows",
                requirement="a trend regression needs at least 2 period effects to fit",
                reporting="is_stable=None with a nan slope and p-value",
                instead_of="True with a slope of 0.0 and p 1.0",
            )
            return TemporalStabilityResult(
                periods=periods,
                effects_over_time=effects,
                is_stable=None,
                trend_slope=float("nan"),
                trend_p_value=float("nan"),
                n_periods_measured=len(effects),
                n_periods_unmeasurable=n_bins - len(effects),
                n_rows_without_time=n_rows_without_time,
            )

        if len(effects) < n_bins:
            warnings.warn(
                f"ExperimentAnalysis.temporal_stability_check: {n_bins - len(effects)} of "
                f"{n_bins} period bins held too few rows in one arm and were excluded; "
                f"the trend rests on the {len(effects)} that remain.",
                UserWarning,
                stacklevel=2,
            )

        # Linear regression of effect vs. period index
        x = np.arange(len(effects), dtype=float)
        y = np.array(effects)
        slope, p_val = self._ols_coef(x, y)

        if not np.isfinite(p_val):
            # TWO POINTS CANNOT REJECT (P2 audit, 2026-11-29). A line through two
            # period effects fits them exactly and leaves no degree of freedom for
            # its test, so the old p 1.0 read an effect that went from 0 to 5 as
            # stable. The change between them is measured and reported as the
            # slope; whether it is a trend could not reach any alpha.
            warn_not_assessed(
                "ExperimentAnalysis.temporal_stability_check",
                measured=0,
                total=1,
                unit=(
                    f"trend tests could reach alpha={alpha} ({len(effects)} period effects "
                    f"leave no residual degree of freedom)"
                ),
                requirement="a trend test needs at least 3 period effects",
                reporting="is_stable=None with the measured slope and a nan p-value",
                instead_of="True with p 1.0, which no data could have changed",
            )
            return TemporalStabilityResult(
                periods=periods,
                effects_over_time=effects,
                is_stable=None,
                trend_slope=float(slope),
                trend_p_value=float("nan"),
                n_periods_measured=len(effects),
                n_periods_unmeasurable=n_bins - len(effects),
                n_rows_without_time=n_rows_without_time,
            )

        return TemporalStabilityResult(
            periods=periods,
            effects_over_time=effects,
            is_stable=p_val >= alpha,
            trend_slope=float(slope),
            trend_p_value=float(p_val),
            n_periods_measured=len(effects),
            n_periods_unmeasurable=n_bins - len(effects),
            n_rows_without_time=n_rows_without_time,
        )

    # Spillover Detection

    def spillover_detection(
        self,
        cluster_column: str,
    ) -> Dict[str, Any]:
        """Detect treatment–control interference in clustered designs.

        For each cluster, computes the fraction of treated units.  If
        control units in *partially-treated* clusters have different
        outcomes from control units in *purely-control* clusters, this
        suggests spillover.

        Parameters
        ----------
        cluster_column : str
            Column identifying clusters.

        Returns
        -------
        dict
            Keys: ``spillover_detected``, ``p_value``,
            ``pure_control_mean``, ``contaminated_control_mean``,
            ``n_pure_clusters``, ``n_mixed_clusters``, ``n_pure_control_obs``,
            ``n_mixed_control_obs``, ``n_rows_missing_cluster_id``,
            ``n_assignments`` (the distinct assignments of the clusters the test
            had, ``None`` when it did not run), ``note``.

            ``n_rows_missing_cluster_id`` counts rows carrying no cluster id at
            all. They belong to neither side of the comparison, so the verdict
            says nothing about them; a non-zero count also raises a warning.

            ``spillover_detected`` is ``None`` and ``p_value`` is ``nan`` when
            the two-sample test could not run at all: fewer than two
            pure-control or two mixed clusters, or fewer than 5 control
            observations on either side. ``None`` is NOT a synonym for
            ``False``, and ``note`` says which of those it was (it is ``None``
            when the test did run).

            THE TEST IS BETWEEN CLUSTERS (G2-09 audit, 2026-12-01). The units
            compared are clusters: the mean control outcome of each pure-control
            cluster against that of each mixed cluster, and the two means
            reported are the averages of those cluster means. It was a row-level
            test of the control rows, so any difference between clusters read as
            spillover: with no spillover at all and an intra-cluster correlation
            of 0.2 it reported ``spillover_detected`` True in 19 of 40 seeds (5
            against 5 clusters), where the nominal rate is 2.

            THE TEST IS A RANDOMISATION TEST OVER WHICH CLUSTERS ARE MIXED (G2-R3,
            2026-12-01), ``experiment._cluster_randomisation_test``, which the
            experiment's own cluster tests share. Welch's t and then the pooled t
            on the cluster means took every cluster mean as equally precise, but a
            mixed cluster's control mean rests on its few control rows: with no
            spillover, 10 pure-control clusters against 2 mixed ones whose rows
            were 90% treated reported spillover in 24% of runs (nominal 5%). The
            test's statistic weighs each cluster by the number of control rows
            behind its mean, and the labels "mixed" and "pure" are reassigned
            to whole clusters in every way the design allows. ``n_assignments``
            and ``note`` say when there are too few assignments for any result
            to fall below 0.05 (2 against 2 clusters have six), which is
            ``spillover_detected`` None, not False.
        """
        if self.experiment is None:
            raise ValueError("spillover_detection requires the experiment instance.")

        ctrl = self.experiment.control.copy()
        treat = self.experiment.treatment.copy()
        ctrl["_treatment"] = 0
        treat["_treatment"] = 1
        combined = pd.concat([ctrl, treat], ignore_index=True)

        outcome = self.experiment.outcome

        # ROWS WITH NO CLUSTER ID ARE DROPPED BY groupby, IN SILENCE (G04,
        # 2026-09-30). They can be neither pure-control nor mixed, so leaving
        # them out of the comparison is right; leaving them out of the RESULT is
        # not. Measured that day with 30 pure-control, 30 mixed-control and 20
        # further control rows whose cluster id was absent, whose outcome mean
        # was 5.0 against 0.0 for the rest:
        #   spillover_detected False, p 0.516822, n_pure_control_obs 30,
        #   n_mixed_control_obs 30, note None, warnings []
        # which is byte-identical to the run without those rows. A fifth of the
        # control arm took no part in the verdict and nothing said so. The count
        # is now in the returned dict on every path and warned about once. The
        # import is local for the same reason as in `experiment`.
        from ...multi_agent.harness import _label_not_recorded

        no_cluster = combined[cluster_column].map(_label_not_recorded).astype(bool)
        n_rows_missing_cluster_id = int(no_cluster.sum())
        if n_rows_missing_cluster_id:
            warnings.warn(
                f"spillover_detection: {n_rows_missing_cluster_id} of {len(combined)} row(s) "
                f"carry NO {cluster_column!r} value, so they are in neither a pure-control "
                f"nor a mixed cluster and take no part in this test. The verdict below "
                f"rests on the rest; it is not a statement about those rows. The count is "
                f"in the result as 'n_rows_missing_cluster_id'.",
                UserWarning,
                stacklevel=2,
            )
        # R-06 audit (2026-11-30): groupby drops only NaN, so an absent id
        # written '' or 'None' stayed in as a cluster of its own. With 20 such
        # control rows it formed a second pure-control cluster and turned
        # p 0.52 into 2.4e-05, while the warning above said those rows took no
        # part. The rows the count names are now the rows left out.
        combined = combined[~no_cluster.to_numpy()]

        # Fraction treated per cluster
        cluster_frac = combined.groupby(cluster_column)["_treatment"].mean().to_dict()

        # Pure control clusters (0% treated) vs mixed clusters
        pure_control_clusters = [c for c, f in cluster_frac.items() if f == 0]
        mixed_clusters = [c for c, f in cluster_frac.items() if 0 < f < 1]

        # Both refusal branches used to answer spillover_detected=False with
        # p_value=1.0, carrying the refusal ONLY in a `note` key that the
        # documented Returns shape above did not list. A consumer coded against
        # the docstring read a definite negative: "no interference between arms",
        # from a design where the comparison that would show interference has no
        # two sides to compare. Measured 2026-09-10: 4 pure-control clusters and
        # 0 mixed clusters returned {'spillover_detected': False, 'p_value': 1.0}
        # with no warning. `note` is now documented, and present on every path.
        if not pure_control_clusters or not mixed_clusters:
            warn_not_assessed(
                "ExperimentAnalysis.spillover_detection",
                measured=min(len(pure_control_clusters), len(mixed_clusters)),
                total=len(cluster_frac),
                unit=(
                    "clusters gave the test a side it needs "
                    f"({len(pure_control_clusters)} pure-control, "
                    f"{len(mixed_clusters)} mixed)"
                ),
                requirement="the two-sample test needs at least one cluster of each kind",
                reporting="spillover_detected=None with a nan p-value",
                instead_of="False with p 1.0",
            )
            return {
                "spillover_detected": None,
                "p_value": float("nan"),
                "pure_control_mean": None,
                "contaminated_control_mean": None,
                "n_pure_clusters": len(pure_control_clusters),
                "n_mixed_clusters": len(mixed_clusters),
                "n_pure_control_obs": 0,
                "n_mixed_control_obs": 0,
                "n_rows_missing_cluster_id": n_rows_missing_cluster_id,
                "n_assignments": None,
                "note": "Insufficient cluster variation for spillover test.",
            }

        # Control units in pure vs mixed clusters
        pure_ctrl = (
            combined[
                (combined[cluster_column].isin(pure_control_clusters))
                & (combined["_treatment"] == 0)
            ][outcome]
            .dropna()
            .values.astype(float)
        )

        mixed_ctrl = (
            combined[
                (combined[cluster_column].isin(mixed_clusters)) & (combined["_treatment"] == 0)
            ][outcome]
            .dropna()
            .values.astype(float)
        )

        if len(pure_ctrl) < 5 or len(mixed_ctrl) < 5:
            warn_not_assessed(
                "ExperimentAnalysis.spillover_detection",
                measured=min(len(pure_ctrl), len(mixed_ctrl)),
                total=len(pure_ctrl) + len(mixed_ctrl),
                unit=(
                    "control observations landed on the thinner side "
                    f"({len(pure_ctrl)} pure, {len(mixed_ctrl)} mixed)"
                ),
                requirement="the two-sample test needs at least 5 on each side",
                reporting="spillover_detected=None with a nan p-value",
                instead_of="False with p 1.0",
            )
            return {
                "spillover_detected": None,
                "p_value": float("nan"),
                "pure_control_mean": float(pure_ctrl.mean()) if len(pure_ctrl) else None,
                "contaminated_control_mean": float(mixed_ctrl.mean()) if len(mixed_ctrl) else None,
                "n_pure_clusters": len(pure_control_clusters),
                "n_mixed_clusters": len(mixed_clusters),
                "n_pure_control_obs": len(pure_ctrl),
                "n_mixed_control_obs": len(mixed_ctrl),
                "n_rows_missing_cluster_id": n_rows_missing_cluster_id,
                "n_assignments": None,
                "note": "Insufficient control observations for spillover test.",
            }

        # One mean per cluster: the cluster is the unit that was randomised.
        control_rows = combined[(combined["_treatment"] == 0) & combined[outcome].notna()]
        cluster_means = control_rows.groupby(cluster_column)[outcome].mean()
        pure_means = cluster_means[cluster_means.index.isin(pure_control_clusters)].to_numpy(float)
        mixed_means = cluster_means[cluster_means.index.isin(mixed_clusters)].to_numpy(float)
        if len(pure_means) < 2 or len(mixed_means) < 2:
            warn_not_assessed(
                "ExperimentAnalysis.spillover_detection",
                measured=min(len(pure_means), len(mixed_means)),
                total=len(pure_means) + len(mixed_means),
                unit=(
                    "clusters with control outcomes landed on the thinner side "
                    f"({len(pure_means)} pure-control, {len(mixed_means)} mixed)"
                ),
                requirement=(
                    "the test compares clusters, so it needs at least 2 on each side to "
                    "have a between-cluster spread"
                ),
                reporting="spillover_detected=None with a nan p-value",
                instead_of="a row-level test that reads any cluster difference as spillover",
            )
            return {
                "spillover_detected": None,
                "p_value": float("nan"),
                "pure_control_mean": float(pure_means.mean()) if len(pure_means) else None,
                "contaminated_control_mean": (
                    float(mixed_means.mean()) if len(mixed_means) else None
                ),
                "n_pure_clusters": len(pure_control_clusters),
                "n_mixed_clusters": len(mixed_clusters),
                "n_pure_control_obs": len(pure_ctrl),
                "n_mixed_control_obs": len(mixed_ctrl),
                "n_rows_missing_cluster_id": n_rows_missing_cluster_id,
                "n_assignments": None,
                "note": "Fewer than two clusters on a side of the cluster-level spillover test.",
            }

        # The cluster randomisation test: the one cluster-level test of this
        # package, shared with FairnessExperiment. Each cluster's mean carries
        # the sampling variance of its own control rows.
        from .experiment import _cluster_test_from_rows

        side = control_rows[cluster_column].isin(mixed_clusters).to_numpy()
        ctrl_values = control_rows[outcome].to_numpy(float)
        ctrl_ids = control_rows[cluster_column].to_numpy()
        in_test = side | control_rows[cluster_column].isin(pure_control_clusters).to_numpy()
        test = _cluster_test_from_rows(
            ctrl_values[side],
            ctrl_ids[side],
            ctrl_values[in_test & ~side],
            ctrl_ids[in_test & ~side],
            0.05,
            getattr(self.experiment.config, "random_state", None),
            want_interval=False,
        )
        p_val = test["p_value"]

        # `p_val < 0.05` is False for NaN, and scipy answers NaN for a
        # degenerate pair (both sides constant, so no variance to test against).
        # That is the same fabricated negative one layer in, so the verdict is
        # taken through the same three states the two guards above use.
        measured = _is_ranked_value(p_val)
        if not measured:
            warn_not_assessed(
                "ExperimentAnalysis.spillover_detection",
                measured=0,
                total=len(pure_means) + len(mixed_means),
                unit="cluster means produced a usable p-value",
                requirement=(
                    "the randomisation test needs cluster means that vary and enough "
                    f"assignments of the clusters for p to fall below 0.05 ({test['reason']})"
                ),
                reporting="spillover_detected=None with a nan p-value",
                instead_of="False, which `p_value < 0.05` returns for NaN",
            )
        return {
            "spillover_detected": bool(float(p_val) < 0.05) if measured else None,
            "p_value": round(float(p_val), 6) if measured else float("nan"),
            "pure_control_mean": round(float(pure_means.mean()), 6),
            "contaminated_control_mean": round(float(mixed_means.mean()), 6),
            "n_pure_clusters": len(pure_control_clusters),
            "n_mixed_clusters": len(mixed_clusters),
            "n_pure_control_obs": len(pure_ctrl),
            "n_mixed_control_obs": len(mixed_ctrl),
            "n_rows_missing_cluster_id": n_rows_missing_cluster_id,
            "n_assignments": test["n_assignments"],
            "note": None
            if measured
            else f"The cluster randomisation test returned no p-value: {test['reason']}.",
        }

    # Decision Recommendation

    def decision_recommendation(
        self,
        fairness_weight: float = 0.5,
        business_weight: float = 0.5,
    ) -> ExperimentRecommendation:
        """Automated deployment recommendation.

        Weighs fairness improvements against business metric impacts and
        considers statistical confidence, heterogeneity, and power.

        Parameters
        ----------
        fairness_weight : float
            Weight given to fairness considerations (0 to 1). The heavier it is
            against ``business_weight``, the smaller the harm to a group that a
            positive overall effect may carry and still be deployed.
        business_weight : float
            Weight given to business metrics (0–1).

        Returns
        -------
        ExperimentRecommendation
        """
        r = self.result
        reasoning: List[str] = []
        caveats: List[str] = []
        trade_offs: Dict[str, str] = {}

        # Normalise weights. P2 audit (2026-11-29): a NaN or negative weight
        # became 0.5 in silence (``nan > 0`` is False), so the caller's balance
        # was replaced by an even one; both weights 0 did the same.
        fairness_weight = validate_parameter(
            fairness_weight,
            "fairness_weight",
            low_inclusive=True,
            high_inclusive=True,
            fn="decision_recommendation",
        )
        business_weight = validate_parameter(
            business_weight,
            "business_weight",
            low_inclusive=True,
            high_inclusive=True,
            fn="decision_recommendation",
        )
        total_w = fairness_weight + business_weight
        if total_w <= 0:
            raise ConfigurationError(
                "decision_recommendation: fairness_weight and business_weight are both 0, "
                "so there is no balance to weigh harm against benefit with."
            )
        fw = fairness_weight / total_w

        # Gather signals

        # 1. Overall effect direction and significance
        # `overall_p_value` is NaN when no overall test could run (both arms
        # constant, so the t statistic is undefined). `nan < 0.05` is False, so
        # the bare comparison reported "is not statistically significant
        # (p=nan)": a verdict, printed beside a value nobody measured.
        overall_p_measured = _is_ranked_value(r.overall_p_value)
        overall_sig = bool(overall_p_measured and r.overall_p_value < 0.05)
        overall_positive = r.overall_effect > 0

        # 2. Heterogeneity: are some groups harmed?
        # `IntersectionEffect.significant` is three-state: None means the
        # per-intersection test could not run. `and e.significant` dropped such
        # an intersection out of `harmed_groups` entirely, so a group with a
        # NEGATIVE effect and no verdict left the recommendation saying "with
        # no harmed groups" at confidence 0.85. Measured 2026-09-10 on
        # effect=-3.0, significant=None. Unknown harm is neither harm nor
        # safety, so it gets its own list and its own modifier below.
        harmed_groups = [
            e
            for e in r.intersection_effects
            if e.effect < 0 and _verdict_is_known(e.significant) and bool(e.significant)
        ]
        unassessed_harm = [
            e
            for e in r.intersection_effects
            if e.effect < 0 and not _verdict_is_known(e.significant)
        ]
        # A NEGATIVE EFFECT THE TEST COULD NOT HAVE CAUGHT (P2 audit, 2026-11-29).
        # An intersection with effect -0.9, p 0.2 and power 0.2 is not significant
        # because its test was too weak to be, and the recommendation said "with no
        # harmed groups" at 0.85. Not significant AND measured as underpowered is
        # not an absence of harm; it withholds the phrase and downgrades a deploy
        # as an unassessed harm does.
        underpowered_harm = [
            e
            for e in r.intersection_effects
            if e.effect < 0
            and _verdict_is_known(e.significant)
            and not bool(e.significant)
            and getattr(e, "powered", None) is False
        ]
        # 2b. INTERSECTIONS NOBODY COMPARED AT ALL (G04, 2026-09-30).
        #
        # `unassessed_harm` above catches an intersection that HAS an effect and
        # no verdict. It cannot catch the two commoner cases, and both were
        # being banked as safety:
        #
        #   (a) an intersection EXCLUDED before comparison never enters
        #       `intersection_effects`, so it is invisible to every filter here.
        #       Measured that day on 1600 rows per arm at min_group_size=2000,
        #       so both intersections were excluded while the power figures
        #       (0.98, 0.98) were still computed and published:
        #         decision deploy_treatment, confidence 0.7225, reasoning
        #         "Overall positive effect (0.4523, p=0.0000) with no harmed
        #         groups." and the report's executive section said the same.
        #       Not one intersection had been compared. "No harmed groups" is a
        #       finding about every group, produced from a run that graded none.
        #   (b) an intersection whose EFFECT is not a finite number (an arm with
        #       nothing in it) passes `e.effect < 0` as False, because
        #       `nan < 0` is False, so a group with no comparison at all was
        #       read as a group that came to no harm.
        #
        # Treated exactly as `unassessed_harm` is: it blocks the "no harmed
        # groups" phrase, names itself in the reasoning, adds a caveat, and
        # downgrades a deploy. An experiment that graded every intersection is
        # untouched and still deploys at 0.85.
        #   (c) ROWS whose protected attribute is absent belong to no
        #       intersection at all, so they are in the overall effect and in no
        #       per-intersection comparison. The producer records the count in
        #       metadata; before that count existed, 40 of 200 rows with a blank
        #       or 'None' demographic were either minted as a group of their own
        #       or dropped in silence, and this recommendation said "with no
        #       harmed groups" either way.
        n_excluded = int(getattr(r, "n_excluded", 0) or 0)
        unmeasured_effect = [e for e in r.intersection_effects if not _is_ranked_value(e.effect)]
        n_unassessed_groups = n_excluded + len(unmeasured_effect)
        metadata = getattr(r, "metadata", None) or {}
        n_rows_no_group = int(metadata.get("rows_without_intersection") or 0)
        # 3. Power: fraction of intersections adequately powered.
        # `p >= 0.8` is False for NaN, which is the could-not-check
        # `calculate_intersectional_power` publishes below its size floor, so an
        # unmeasured power lands in the denominator and lowers the fraction.
        # That is the safe direction for the DECISION and the wrong direction
        # for the SENTENCE: "Only 0% of intersections are adequately powered"
        # is a measurement, and with no power figure at all there is none to
        # report. The two counts are therefore kept apart.
        power_vals = list(r.power_results.values())
        measured_powers = [p for p in power_vals if _is_ranked_value(p)]
        n_power_unmeasured = len(power_vals) - len(measured_powers)
        powered_frac = sum(1 for p in power_vals if p >= 0.8) / len(power_vals) if power_vals else 0

        # Decision logic

        confidence = 0.5  # start neutral

        if not overall_sig:
            decision = RecommendationDecision.EXTEND_EXPERIMENT
            if overall_p_measured:
                reasoning.append(
                    f"Overall effect ({r.overall_effect:.4f}) is not statistically "
                    f"significant (p={r.overall_p_value:.4f})."
                )
            else:
                reasoning.append(
                    f"Overall effect ({r.overall_effect:.4f}) COULD NOT BE TESTED: "
                    f"no finite p-value was reported, so significance is unknown, "
                    f"not absent."
                )
                caveats.append(
                    "No overall significance test was reported for this experiment: "
                    "treat the missing verdict as unknown, not as a negative result."
                )
            confidence = 0.3
        elif overall_positive and not harmed_groups:
            decision = RecommendationDecision.DEPLOY_TREATMENT
            reasoning.append(
                f"Overall positive effect ({r.overall_effect:.4f}, "
                f"{_p_display(r.overall_p_value)})"
                # "no harmed groups" is a finding about every intersection, so
                # it may only be stated when every intersection was graded:
                # graded here means compared AND given a verdict, so an
                # excluded or uncomparable intersection withholds the phrase
                # exactly as an ungraded one does.
                + (
                    "."
                    if (
                        unassessed_harm
                        or underpowered_harm
                        or n_unassessed_groups
                        or n_rows_no_group
                    )
                    else " with no harmed groups."
                )
            )
            confidence = 0.85
        elif overall_positive and harmed_groups:
            # Trade-off: positive overall but some groups harmed
            harm_severity = max(abs(e.effect) for e in harmed_groups)
            # The harm a deploy may carry shrinks as fairness weighs more. It was
            # ``* fw``, which worked backwards (P2 audit, 2026-11-29): on the same
            # result a fairness weight of 0.9 deployed and 0.1 investigated. At
            # the default even balance the bound is unchanged.
            if harm_severity < abs(r.overall_effect) * (1.0 - fw):
                decision = RecommendationDecision.DEPLOY_TREATMENT
                reasoning.append(
                    f"Positive overall effect ({r.overall_effect:.4f}), "
                    f"but {len(harmed_groups)} group(s) show negative effects."
                )
                reasoning.append("Harm is within acceptable bounds given fairness weight.")
                confidence = 0.6
            else:
                decision = RecommendationDecision.INVESTIGATE_FURTHER
                reasoning.append(
                    f"Positive overall effect, but {len(harmed_groups)} group(s) "
                    f"show significant harm (max |effect|={harm_severity:.4f})."
                )
                confidence = 0.5
        else:
            # Overall negative
            decision = RecommendationDecision.KEEP_CONTROL
            reasoning.append(
                f"Overall negative effect ({r.overall_effect:.4f}). Treatment worsens outcomes."
            )
            confidence = 0.75

        # Heterogeneity modifier
        #
        # THREE STATES. `heterogeneity_detected` is None when the test could not
        # run, and `if r.heterogeneity_detected:` read that as "no heterogeneity":
        # no reasoning line, no trade-off, no caveat, and the confidence penalty
        # skipped, so the recommendation went out at 0.85 as though between-group
        # consistency had been established. Measured 2026-09-10 on het=None with
        # p=nan. A missing test is not reassurance, so it takes the same penalty
        # as a detected one, and says which of the two it is.

        if not _verdict_is_known(r.heterogeneity_detected):
            reasoning.append(
                "The heterogeneity test COULD NOT BE RUN, so whether effects vary "
                "across demographic groups is unknown, not absent."
            )
            trade_offs["heterogeneity"] = (
                "Unknown: no heterogeneity test was reported for this experiment, "
                "so a single deploy/no-deploy decision cannot be shown to serve "
                "all demographics equally."
            )
            caveats.append(
                "Heterogeneity across demographic groups was not assessed: the "
                "absence of a finding here is not a finding of consistency."
            )
            confidence *= 0.85
        elif r.heterogeneity_detected:
            reasoning.append(
                f"Significant heterogeneity detected ({_p_display(r.heterogeneity_p_value)}). "
                f"Effects vary across demographic groups."
            )
            trade_offs["heterogeneity"] = (
                "Treatment effects differ across groups: a single deploy/no-deploy "
                "decision may not serve all demographics equally."
            )
            confidence *= 0.85  # reduce confidence due to heterogeneity

        # Unassessed-harm modifier
        #
        # An intersection with a negative effect and no significance verdict is
        # an open question about harm. It never counted as harm above, and it
        # must not be banked as safety here either, so it downgrades a deploy
        # the same way insufficient power does.

        if unassessed_harm:
            named = ", ".join(str(e.intersection) for e in unassessed_harm[:5])
            reasoning.append(
                f"{len(unassessed_harm)} intersection(s) with a negative effect carry "
                f"no significance verdict ({named}): whether they were harmed COULD "
                f"NOT BE DETERMINED."
            )
            caveats.append(
                "Harm could not be assessed for every intersection: read the absence "
                "of a harm finding for those groups as unknown, not as safety."
            )
            if decision == RecommendationDecision.DEPLOY_TREATMENT:
                decision = RecommendationDecision.EXTEND_EXPERIMENT
            confidence *= 0.7

        if underpowered_harm:
            named = ", ".join(str(e.intersection) for e in underpowered_harm[:5])
            reasoning.append(
                f"{len(underpowered_harm)} intersection(s) with a negative effect are not "
                f"significant but are UNDERPOWERED ({named}): their test could not have "
                f"shown harm of this size, so the absence of harm is not established."
            )
            caveats.append(
                "An underpowered intersection's non-significant negative effect is not "
                "evidence of safety: extend the experiment until it is powered."
            )
            if decision == RecommendationDecision.DEPLOY_TREATMENT:
                decision = RecommendationDecision.EXTEND_EXPERIMENT
            confidence *= 0.7

        # Unassessed-GROUP modifier: see 2b above.

        if n_unassessed_groups or n_rows_no_group:
            parts = []
            if n_excluded:
                parts.append(f"{n_excluded} excluded before any comparison")
            if unmeasured_effect:
                named = ", ".join(str(e.intersection) for e in unmeasured_effect[:5])
                parts.append(f"{len(unmeasured_effect)} with no measurable effect ({named})")
            if n_rows_no_group:
                parts.append(
                    f"{n_rows_no_group} row(s) whose protected attribute is absent, so they "
                    f"belong to no intersection"
                )
            reasoning.append(
                f"{n_unassessed_groups} intersection(s) were NOT ASSESSED "
                f"({'; '.join(parts)}), so whether the treatment harmed them COULD NOT "
                f"BE DETERMINED and this recommendation rests on the "
                f"{len(r.intersection_effects) - len(unmeasured_effect)} that were compared."
            )
            caveats.append(
                f"{n_unassessed_groups} intersection(s) and {n_rows_no_group} row(s) carry "
                f"no treatment-effect comparison at all: read the absence of a harm "
                f"finding for them as unknown, not as safety."
            )
            if decision == RecommendationDecision.DEPLOY_TREATMENT:
                decision = RecommendationDecision.EXTEND_EXPERIMENT
            confidence *= 0.7

        # Power modifier

        if powered_frac < 0.5:
            if measured_powers:
                reasoning.append(
                    f"Only {powered_frac:.0%} of intersections are adequately powered"
                    + (
                        f" ({n_power_unmeasured} of {len(power_vals)} carry no power figure "
                        f"at all and are counted as not powered)."
                        if n_power_unmeasured
                        else "."
                    )
                )
            elif power_vals:
                # Every entry present and not one of them measured: reporting a
                # percentage here would be a figure derived from no power
                # calculation whatsoever.
                reasoning.append(
                    f"NO intersection carries a power figure ({len(power_vals)} reported "
                    f"as could-not-check), so whether this experiment could detect an "
                    f"effect is unknown, not zero."
                )
            else:
                reasoning.append(
                    "No power analysis was reported for this experiment, so whether it "
                    "could detect an effect is unknown, not zero."
                )
            caveats.append(
                "Many intersections lack sufficient power: effects may be "
                "undetectable. Consider extending the experiment."
            )
            if decision == RecommendationDecision.DEPLOY_TREATMENT:
                decision = RecommendationDecision.EXTEND_EXPERIMENT
                confidence *= 0.7

        # Final caveats

        if r.n_excluded > 0:
            caveats.append(
                f"{r.n_excluded} intersection(s) excluded due to insufficient sample size."
            )

        caveats.append("Automated recommendation: review with domain experts before action.")

        return ExperimentRecommendation(
            decision=decision,
            confidence=round(min(confidence, 1.0), 4),
            reasoning=reasoning,
            trade_offs=trade_offs,
            caveats=caveats,
        )

    # Report Integration

    @_json_boundary
    def to_report_sections(self) -> List[Dict[str, Any]]:
        """Generate report-ready sections for the ReportGenerator.

        Returns a list of dicts, each with ``title``, ``content``, and
        ``tier`` (executive / operational / technical). STRICT JSON: an
        unmeasured number in a section's ``data`` is ``None`` with its key kept
        (G2-09 audit, 2026-12-01: an intersection whose p-value and interval were
        not measured was embedded as bare NaN, and ``json.dumps(sections,
        allow_nan=False)`` raised).

        Returns
        -------
        list[dict]
        """
        sections: List[Dict[str, Any]] = []

        # Executive summary
        rec = self.decision_recommendation()
        sections.append(
            {
                "title": "Experiment Decision",
                "content": (
                    f"**Recommendation**: {rec.decision.value.replace('_', ' ').title()}\n\n"
                    f"**Confidence**: {rec.confidence:.0%}\n\n"
                    + "\n".join(f"- {r}" for r in rec.reasoning)
                ),
                "tier": "executive",
            }
        )

        # Operational: per-intersection effects
        cate_df = self.heterogeneous_treatment_effects()
        if cate_df.empty:
            # G04 (2026-09-30). `if not cate_df.empty:` DROPPED THE WHOLE
            # SECTION when no intersection was compared, so the report a reader
            # reads carried an executive "Deploy Treatment ... with no harmed
            # groups" and a technical methodology block, and said nothing
            # whatever about demographic groups. Measured that day on two arms
            # at min_group_size=2000, both intersections excluded:
            #   before  sections = ['Experiment Decision',
            #                       'Statistical Methodology']
            #   after   the section is present and says COULD NOT CHECK, with
            #           the excluded count.
            # The silent omission is worse than a wrong number here: a missing
            # section reads as "nothing to report", which is the finding the
            # run did not make.
            coverage = cate_df.attrs.get("coverage", {})
            n_excluded = int(coverage.get("n_excluded", 0) or 0)
            sections.append(
                {
                    "title": "Intersectional Treatment Effects",
                    "content": (
                        "COULD NOT CHECK: no intersection was compared, so no "
                        "conditional treatment effect was estimated for any demographic "
                        f"group ({n_excluded} intersection(s) excluded before comparison). "
                        "This is an absence of evidence, not a finding that the treatment "
                        "affected every group equally."
                    ),
                    "tier": "operational",
                    "data": [],
                    "coverage": coverage,
                }
            )
        if not cate_df.empty:
            # THE REPORT SURFACE. Both counts below used to flatten the
            # producer's three states back into two: `.sum()` over a column
            # holding None counted an ungraded intersection as not significant,
            # and `'Detected' if ... else 'Not detected'` printed a finding of
            # consistency for a test that never ran, next to "(p=nan)".
            # Measured 2026-09-10: "2 intersections analysed, 1 statistically
            # significant.\n\nHeterogeneity: Not detected (p=nan)." A verdict a
            # producer withheld must not be re-created by the surface that
            # renders it.
            verdicts = list(cate_df["significant"])
            graded = [v for v in verdicts if _verdict_is_known(v)]
            sig_count = sum(1 for v in graded if bool(v))
            ungraded = len(verdicts) - len(graded)
            if ungraded:
                counted = (
                    f"{len(cate_df)} intersections analysed, {sig_count} of "
                    f"{len(graded)} graded statistically significant, {ungraded} "
                    f"could not be graded."
                )
            else:
                counted = (
                    f"{len(cate_df)} intersections analysed, {sig_count} statistically significant."
                )
            het = self.result.heterogeneity_detected
            if not _verdict_is_known(het):
                het_line = (
                    "Heterogeneity: COULD NOT CHECK (no heterogeneity test was "
                    "reported for this experiment)."
                )
            else:
                het_line = (
                    f"Heterogeneity: {'Detected' if het else 'Not detected'} "
                    f"({_p_display(self.result.heterogeneity_p_value)})."
                )
            sections.append(
                {
                    "title": "Intersectional Treatment Effects",
                    "content": f"{counted}\n\n{het_line}",
                    "tier": "operational",
                    "data": cate_df.to_dict(orient="records"),
                }
            )

        # Technical: power and methodology
        #
        # `f"{nan:.6f}"` renders "nan", which in a line that otherwise carries
        # numbers reads as a measurement that went wrong rather than one that
        # was never made. Measured 2026-09-30 on a result with no overall test:
        # "Overall effect: nan [nan, nan]".
        effect_line = (
            f"{self.result.overall_effect:.6f}"
            if _is_ranked_value(self.result.overall_effect)
            else "NOT MEASURED"
        )
        ci = self.result.overall_ci
        ci_line = (
            f" [{ci[0]:.6f}, {ci[1]:.6f}]"
            if ci is not None and len(ci) == 2 and all(_is_ranked_value(bound) for bound in ci)
            else " [no confidence interval reported]"
        )
        sections.append(
            {
                "title": "Statistical Methodology",
                "content": (
                    f"Design: {self.result.design_type.value}\n"
                    + _inference_line(self.result.metadata)
                    + f"Correction: {self.result.metadata.get('correction_method', 'N/A')}\n"
                    f"Alpha: {self.result.metadata.get('alpha', 0.05)}\n"
                    f"Overall effect: {effect_line}{ci_line}"
                ),
                "tier": "technical",
            }
        )

        return sections
