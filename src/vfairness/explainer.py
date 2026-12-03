"""
FairnessExplainer: Unified Explanation Facade for the vfairness Library.

This module implements the **registry-pattern facade** that dispatches
educational, context-aware explanations for *any* result object produced by
the library: from bias audit reports to drift detection results.

Architecture
~~~~~~~~~~~~
* ``ExplanationReport``: container for one or more ``MetricExplanation``
  items, plus a title, summary, and overall severity.
* ``FairnessExplainer``: the public facade.  Call ``FairnessExplainer.explain(obj)``
  with any supported result object and get back an ``ExplanationReport``.
* Each major class also exposes a convenience ``get_explanation()`` method
  that delegates here.

Example::

    from vfairness.explainer import FairnessExplainer

    # Works with any result object
    report = detector.full_audit()
    explanation = FairnessExplainer.explain(report)
    print(explanation)

    # Or use the convenience method on the class itself
    explanation = detector.get_explanation()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, cast

from . import _bands
from ._triage import is_measured, unmeasurable_reason
from .evaluation.vfairness_metrics.explainer import MetricExplanation

# Severity vocabulary shared by MetricExplanation and ExplanationReport. The
# _bands helpers return a plain ``str`` from this same closed set, so narrowing
# their output back to the Literal at the boundary is a pure type refinement
# (no runtime change): every value they can produce is a member of this set.
Severity = Literal["info", "low", "medium", "high", "critical"]


def _sev(value: str) -> Severity:
    """Narrow a band/severity ``str`` to the ``Severity`` Literal.

    The ``_bands`` helpers and ``BAND_SEVERITY`` only ever yield members of the
    severity vocabulary; this cast records that fact for the type checker
    without altering the value.
    """
    return cast(Severity, value)


# ExplanationReport: multi-item explanation container


@dataclass
class ExplanationReport:
    """Container for multiple explanations from a complex result object.

    Attributes
    ----------
    title : str
        Short human-readable title (e.g. "Bias Audit Explanation").
    summary : str
        One-paragraph narrative summarising the findings.
    explanations : list[MetricExplanation]
        Individual metric / concept explanations.
    severity : str
        Aggregate severity across all explanations.
    recommendations : list[str]
        Top-level action items distilled from the explanations.
    """

    title: str
    summary: str
    explanations: List[MetricExplanation]
    severity: Literal["info", "low", "medium", "high", "critical"] = "info"
    recommendations: List[str] = field(default_factory=list)

    # Serialisation

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "summary": self.summary,
            "severity": self.severity,
            "recommendations": self.recommendations,
            "explanations": [e.to_dict() for e in self.explanations],
        }

    # Pretty-printing

    def __str__(self) -> str:
        width = 72
        lines: List[str] = [
            "=" * width,
            f"  {self.title}  [{self.severity.upper()}]",
            "=" * width,
            "",
            self.summary,
            "",
        ]
        if self.recommendations:
            lines.append("ACTION ITEMS:")
            for i, rec in enumerate(self.recommendations, 1):
                lines.append(f"  {i}. {rec}")
            lines.append("")
        lines.append("-" * width)
        for expl in self.explanations:
            lines.append(str(expl))
            lines.append("-" * width)
        return "\n".join(lines)


# Severity helpers

_SEVERITY_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def _worst_severity(*severities: str) -> Severity:
    return _sev(max(severities, key=lambda s: _SEVERITY_ORDER.get(s, 0)))


# Could-not-check vocabulary, spelled the way the library's other reader
# surfaces already spell it: ``rendering.explain._COULD_NOT_CHECK``,
# ``operations.reporting.reports._drift_verdict_word``,
# ``post_processing.calibration.analyzer._yes_no_unknown`` and
# ``operations.experimentation.experiment._yes_no_not_assessed``. The explainer
# is the surface most readers see, so it must not contradict the object it is
# explaining by turning that object's honest "nobody looked" into the all-clear
# its measured negative would carry.
_COULD_NOT_CHECK = "COULD NOT CHECK"

# An unmeasured verdict is not benign news, and it is not a finding either:
# nothing was measured to be wrong. Same floor band, and the same reasoning, as
# ``rendering.explain._UNKNOWN_SEV``.
_UNKNOWN_SEV: Severity = "medium"

# Sentinel for "the result object does not carry this field at all", which is a
# different answer from "it carries None" only where the two must be told apart.
_MISSING = object()


def _verdict(obj: Any, name: str) -> Optional[bool]:
    """Read a three-state verdict field from a result object: True/False/None.

    ``getattr(obj, name, False)`` is a TWO-state read of a three-state field.
    It collapses both "the object reported None" and "the object never reported
    this verdict at all" into the measured negative, which is the one answer
    neither of them gives. Every verdict this module reads that way is declared
    ``Optional[bool]`` by its own dataclass with None documented as
    could-not-check (``MultiscaleDriftResult.drift_detected``,
    ``CalibrationReport.has_significant_disparity``,
    ``ExperimentResult.heterogeneity_detected``,
    ``IntersectionEffect.significant``, ``WindowMetrics.any_alert``), so the
    explainer used to contradict the same object's own ``summary()``,
    ``__repr__`` and ``to_dict()``.

    An absent attribute is could-not-check for the same reason
    ``rendering.explain`` treats an absent key that way: a duck-typed result
    that never reported the verdict has not reported a negative one.
    """
    return _verdict_value(getattr(obj, name, None))


def _verdict_value(value: Any) -> Optional[bool]:
    """A reported verdict as True/False, or None when it is not one.

    G2 audit, 2026-12-01: ``bool(value)`` read NaN, which is how None comes
    back from any DataFrame or CSV round trip, as True, so ``passed=nan`` was
    "Validation PASSED" and ``any_alert=nan`` raised "0 alert(s) active" at
    high. Only a real boolean, numpy's included, and the integers 0 and 1 are a
    verdict, the reader ``rendering.adapters_validation._coerce_passed`` applies
    (``result._coerce_success`` is the same rule, stdlib only, and is used here
    so this module keeps no import-time edge into the rendering layer).
    """
    from .result import _coerce_success

    return None if value is None else _coerce_success(value)


#: Printed where a number a result should carry is absent or not a number.
_NOT_REPORTED = "not reported"


def _num(value: Any, spec: str) -> str:
    """*value* formatted with *spec* when it is a measurement, else "not reported".

    G2 audit, 2026-12-01: the drift and experiment handlers formatted
    ``getattr(result, field, 0.0)`` and ``getattr(..., 1.0)``, so a result
    that carried no score read "overall score 0.0000" and a heterogeneity
    verdict without its p-value read "p=1.0000". An absent value is said to be
    absent.
    """
    return format(float(value), spec) if is_measured(value) else _NOT_REPORTED


def _measured(value: Any) -> bool:
    """Did a test actually produce this p-value?

    THE THIRD STATE ON A FLOAT. ``_verdict`` above gives Optional[bool] fields
    their three states; a p-value carries the same three states in a float, and
    NaN is the could-not-check one. Every comparison against NaN is False, so
    ``if p >= 0.05`` silently skips the not-significant branch AND ``if p <
    0.05`` silently skips the significant one, leaving the unmeasured case to
    fall through to whatever the code says last.

    Measured 2026-09-10 on ``_explain_experiment_result``, whose producer
    (``FairnessExperiment.analyze``) sets ``overall_p_value`` to NaN
    DELIBERATELY when both arms are constant and no t statistic exists:

        measured p=0.90    sev=info ['Overall effect not significant. Consider
                                     extending the experiment.']
        measured p=0.001   sev=low  ['Results look consistent. Proceed with
                                     deployment review.']
        NOT MEASURED p=nan sev=info ['Results look consistent. Proceed with
                                     deployment review.']

    The unmeasured reading was byte-identical to the STRONG REAL EFFECT one.

    READINESS-6, 2026-09-10. Delegated to ``_triage.is_measured``. This
    implementation was the CORRECT one of the six and is what the canonical
    module now uses; the delegation is so there is one of it rather than two
    that happen to agree today.
    """
    return is_measured(value)


# The significance vocabulary of
# ``preprocessing.bias_detection.statistical.SignificanceLevel``. Anything
# outside it is a verdict this module cannot read, which is could-not-check.
_SIGNIFICANCE_VERDICTS = {
    "highly_significant": True,
    "significant": True,
    "marginally_significant": True,
    "not_significant": False,
}


def _disparity_is_significant(finding: Any) -> Optional[bool]:
    """Three-state significance verdict for one statistical disparity finding.

    ``getattr(finding, "is_significant", False)`` named a field that
    ``StatisticalDisparityResult`` does not have, and a wrong name is silent:
    EVERY finding counted as not significant. Reproduced 2026-09-10 on a real
    ``BiasDetector.full_audit()`` whose single finding carried
    ``pvalue=5.3e-50`` and ``significance=HIGHLY_SIGNIFICANT``, while this card
    read "0 of 1 comparisons are statistically significant" at severity 'info'.

    The field that carries the verdict is ``significance``, and the canonical
    reader is ``significance != NOT_SIGNIFICANT``
    (``statistical.analyze_statistical_disparities``). A finding carrying no
    readable verdict is None, never False.
    """
    raw = getattr(finding, "significance", None)
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    return _SIGNIFICANCE_VERDICTS.get(_enum_str(raw).lower().strip())


def _unknown_tail(count: int, noun: str) -> str:
    """Name the items that carry no verdict, or say nothing when all do.

    Mirrors ``rendering.explain._ungraded_tail``: a count of graded items is
    only honest beside a count of the ungraded ones.
    """
    if count <= 0:
        return ""
    return f" {_COULD_NOT_CHECK}: {count} {noun}."


def _enum_str(value: Any) -> str:
    """String form of a severity/risk field that may be an Enum.

    ``str(SomeEnum.HIGH)`` is ``'SomeEnum.HIGH'``, so comparing it against
    'high' silently fails, which zeroed out every severity count built this
    way. Unwrap ``.value`` first.
    """
    return str(getattr(value, "value", value))


# NOTE: the old _score_to_severity helper (0.2/0.4/0.6/0.8 bands) was removed:
# it was unused and its bands diverged from the canonical 0.25/0.50/0.75 badge
# scale in _bands. All risk severities must come from _bands.risk_band_severity.


def _risk_band(score: float) -> str:
    """Map a 0-1 risk score to the SAME band label the SVG risk badge shows.

    Delegates to ``_bands.risk_band``, the canonical 0.25/0.50/0.75 scale
    that ``rendering.engine._risk_label`` also follows. A report's summary
    must never contradict its own badge, so the score's band label is
    computed from the score here, not borrowed from the worst finding's
    severity."""
    return _bands.risk_band(score)


# Domain-specific handlers (one per result type)


def _explain_bias_audit(report: Any) -> ExplanationReport:
    raw_score = getattr(report, "overall_risk_score", None)
    # AN ABSENT SCORE IS NOT A SCORE OF 0.0 (P2 audit, 2026-11-29). This read
    # `getattr(report, "overall_risk_score", 0.0)`, so a report that carried no
    # score was banded as MINIMAL risk: measured on an empty object, 'info' and
    # "The dataset appears suitable for training with standard monitoring." A
    # missing or non-numeric score is could-not-check, and so is NaN, which the
    # band comparisons below would otherwise all answer False.
    if raw_score is None or not _measured(raw_score):
        return _bias_audit_not_measured(report, raw_score)
    score = raw_score
    # Severity, evaluation text and interpretation guide all derive from the
    # SAME band scale the SVG badge uses (_risk_band: 0.25/0.50/0.75), so the
    # explanation can never contradict the badge. Previously the severity used
    # a divergent 0.2/0.4/0.6/0.8 scale, disagreeing for ~40% of scores.
    band = _risk_band(score)
    sev = _sev(_bands.BAND_SEVERITY[band])

    explanations: List[MetricExplanation] = []

    # 1. Overall risk
    if score < 0.25:
        eval_text = f"The overall risk score of {score:.2f} is in the MINIMAL band. The dataset appears suitable for training with standard monitoring."
    elif score < 0.50:
        eval_text = f"The overall risk score of {score:.2f} is in the LOW band. Several bias indicators were flagged; review before proceeding."
    elif score < 0.75:
        eval_text = f"The overall risk score of {score:.2f} is in the MEDIUM band. Mitigation is recommended before model training."
    else:
        eval_text = f"The overall risk score of {score:.2f} is in the HIGH band. Multiple bias sources compound; do not train without intervention."

    explanations.append(
        MetricExplanation(
            metric_name="Overall Bias Risk Score",
            definition=(
                "Aggregate measure of dataset bias risk (0 = no risk, 1 = critical). "
                "Combines historical patterns, representation balance, statistical "
                "disparities, and proxy variable exposure."
            ),
            interpretation_guide=(
                "0.00-0.25: MINIMAL, proceed with monitoring. "
                "0.25-0.50: LOW, review flagged items. "
                "0.50-0.75: MEDIUM, apply mitigation before training. "
                "0.75-1.00: HIGH, do not train without intervention."
            ),
            value=score,
            evaluation=eval_text,
            benchmark_context=(
                "Industry best practice targets a score below 0.3. Regulatory frameworks "
                "(EU AI Act, ECOA, EEOC) require documented bias assessment for high-risk systems."
            ),
            recommendation=(
                "Run BiasDetector.full_audit() to identify specific issues, then apply "
                "targeted mitigations (e.g. rebalancing, proxy removal, feature engineering)."
                if score >= 0.50
                else "Continue with standard fairness monitoring during training and deployment."
            ),
            severity=sev,
            related_metrics=["representation_bias", "statistical_disparity", "proxy_risk"],
        )
    )

    # 2. Historical patterns
    hist = getattr(report, "historical_findings", [])
    if hist:
        n_high = sum(
            1
            for h in hist
            if getattr(h, "risk_level", None)
            and _enum_str(getattr(h, "risk_level", "")).lower() in ("high", "critical")
        )
        explanations.append(
            MetricExplanation(
                metric_name="Historical Pattern Detection",
                definition=(
                    "Identifies column names and value patterns historically associated "
                    'with discrimination (e.g. "zip_code", "marital_status").'
                ),
                interpretation_guide=(
                    "Each finding is rated by risk level. High/Critical findings indicate "
                    "features with known discriminatory associations."
                ),
                value=f"{len(hist)} patterns found ({n_high} high/critical)",
                evaluation=(
                    f"Found {len(hist)} historical pattern(s); {n_high} rated high or critical."
                ),
                benchmark_context=(
                    "Established case law (Griggs v. Duke Power, 1971) and the EEOC Uniform "
                    "Guidelines highlight specific proxies. The EU AI Act Annex III lists "
                    "high-risk application domains."
                ),
                recommendation=(
                    "Review each flagged feature; consider removal or fairness-aware "
                    "transformation (ResidualTransformer, CorrelationReducer)."
                ),
                severity="high" if n_high > 0 else ("medium" if hist else "info"),
                related_metrics=["proxy_variables", "feature_correlation"],
            )
        )

    # 3. Representation bias
    rep = getattr(report, "representation_findings", [])
    if rep:
        n_severe = sum(
            1
            for r in rep
            if _enum_str(getattr(r, "severity", "")).lower() in ("high", "critical", "severe")
        )
        explanations.append(
            MetricExplanation(
                metric_name="Representation Bias",
                definition=(
                    "Measures whether demographic groups are proportionally represented "
                    "in the dataset relative to the target population."
                ),
                interpretation_guide=(
                    "Under-representation leads to higher error rates for minority groups. "
                    "The ratio of observed vs expected frequency quantifies imbalance."
                ),
                value=f"{len(rep)} group imbalances found ({n_severe} severe)",
                evaluation=(
                    f"Detected {len(rep)} representation issue(s); {n_severe} rated severe."
                ),
                benchmark_context=(
                    "The 4/5 rule (EEOC) expects no group to have selection rates below "
                    "80% of the most-favoured group. Under-represented groups typically "
                    "suffer higher misclassification rates."
                ),
                recommendation=(
                    "Consider oversampling under-represented groups, collecting additional "
                    "data, or applying sample weights to restore balance."
                ),
                severity="high" if n_severe > 0 else ("medium" if rep else "info"),
                related_metrics=["statistical_disparity", "sample_size"],
            )
        )

    # 4. Statistical disparities
    disp = getattr(report, "disparity_findings", [])
    if disp:
        verdicts = [_disparity_is_significant(d) for d in disp]
        n_sig = sum(1 for v in verdicts if v is True)
        n_unknown = sum(1 for v in verdicts if v is None)
        unknown_tail = _unknown_tail(n_unknown, "comparison(s) carry no significance verdict")
        explanations.append(
            MetricExplanation(
                metric_name="Statistical Disparity Analysis",
                definition=(
                    "Tests whether outcome rates differ significantly across groups "
                    "using chi-squared tests, Fisher exact tests, and effect-size measures."
                ),
                interpretation_guide=(
                    "Significant disparities (p < 0.05) with large effect sizes indicate "
                    "systematic differences unlikely to be random."
                ),
                value=f"{len(disp)} comparisons, {n_sig} statistically significant",
                evaluation=(
                    f"{n_sig} of {len(disp)} comparisons are statistically significant."
                    + unknown_tail
                ),
                benchmark_context=(
                    "Disparate impact analysis is required by US federal lending "
                    "regulations (ECOA, FHA) and the EU AI Act risk assessment."
                ),
                recommendation=(
                    "For significant disparities, investigate root causes: is the "
                    "label itself biased, or does a proxy feature drive the gap?"
                ),
                severity=_worst_severity(
                    "high" if n_sig > len(disp) * 0.5 else ("medium" if n_sig else "info"),
                    _UNKNOWN_SEV if n_unknown else "info",
                ),
                related_metrics=["proxy_variables", "demographic_parity_difference"],
            )
        )

    # 5. Proxy variables
    prox = getattr(report, "proxy_findings", [])
    if prox:
        n_high_risk = sum(
            1
            for p in prox
            if _enum_str(getattr(p, "risk_level", "")).lower() in ("high", "critical")
        )
        explanations.append(
            MetricExplanation(
                metric_name="Proxy Variable Detection",
                definition=(
                    "Identifies features that are strongly correlated with protected "
                    "attributes and may act as indirect proxies for discrimination."
                ),
                interpretation_guide=(
                    "A proxy with correlation > 0.5 or mutual information > 0.3 carries "
                    'high risk; even "neutral" features like zip code can encode race.'
                ),
                value=f"{len(prox)} proxies found ({n_high_risk} high risk)",
                evaluation=(f"{len(prox)} proxy variable(s) detected; {n_high_risk} high risk."),
                benchmark_context=(
                    "The concept of disparate impact (Griggs v. Duke Power) means even "
                    "facially neutral features can be unlawful if they disproportionately "
                    "affect protected groups without business necessity."
                ),
                recommendation=(
                    "Apply ResidualTransformer to orthogonalise proxy features, or remove "
                    "them entirely if business justification is insufficient."
                ),
                severity="high" if n_high_risk > 0 else ("medium" if prox else "info"),
                related_metrics=["historical_patterns", "feature_correlation"],
            )
        )

    # Build recommendations
    recs = list(getattr(report, "recommendations", []))[:5]

    all_sevs = [e.severity for e in explanations]
    overall = _worst_severity(*all_sevs) if all_sevs else "info"

    return ExplanationReport(
        title="Bias Audit Explanation",
        summary=(
            f"The bias audit analysed {len(getattr(report, 'protected_attributes', []))} "
            f"protected attribute(s) and produced an overall bias-risk score of {score:.2f} "
            f"({_risk_band(score)}). "
            f"{len(getattr(report, 'critical_issues', []))} critical issue(s) require "
            f"immediate attention."
        ),
        explanations=explanations,
        severity=overall,
        recommendations=recs,
    )


def _bias_audit_not_measured(report: Any, raw_score: Any) -> ExplanationReport:
    """The explanation of a bias audit report that carries no measured risk score.

    Nothing else on such a report is read: the per-module cards are built from
    the same object whose aggregate is missing, so this says what is missing and
    withholds every verdict instead of grading a partial picture.
    """
    statement = (
        f"{_COULD_NOT_CHECK}: this report carries no measured overall risk score "
        f"({raw_score!r}), so no risk band was assigned. This is not a finding of low risk."
    )
    return ExplanationReport(
        title="Bias Audit Explanation",
        summary=statement,
        explanations=[
            MetricExplanation(
                metric_name="Overall Bias Risk Score",
                definition=(
                    "Aggregate measure of dataset bias risk (0 = no risk, 1 = critical). "
                    "Combines historical patterns, representation balance, statistical "
                    "disparities, and proxy variable exposure."
                ),
                interpretation_guide=(
                    "A band can only be read once the score has a value; this report carries none."
                ),
                value=_COULD_NOT_CHECK,
                evaluation=statement,
                benchmark_context=(
                    "Industry best practice targets a score below 0.3. Regulatory frameworks "
                    "(EU AI Act, ECOA, EEOC) require documented bias assessment for "
                    "high-risk systems."
                ),
                recommendation="Run BiasDetector.full_audit() and explain the report it returns.",
                severity=_UNKNOWN_SEV,
                related_metrics=["representation_bias", "statistical_disparity", "proxy_risk"],
            )
        ],
        severity=_UNKNOWN_SEV,
        recommendations=list(getattr(report, "recommendations", None) or [])[:5],
    )


def _explain_feature_analysis(report: Any) -> ExplanationReport:
    # THREE STATES. P2 re-audit R-05, 2026-11-30: proxy_variables was read with
    # a default of [], so a report carrying no screen at all (measured on an
    # object with no fields) said "0 proxy variable(s) detected" at severity
    # 'info', the all-clear a completed screen that found nothing earns. And a
    # real report whose screen skipped pairs (proxy_screen_complete False: the
    # report's own rule is that the empty list then means "not looked at") was
    # graded the same way. Both are now said to be not assessed.
    proxies = getattr(report, "proxy_variables", None)
    screened = proxies is not None
    complete = screened and getattr(report, "proxy_screen_complete", None) is True
    n_prox = len(proxies) if proxies is not None else 0
    n_high = len(getattr(report, "high_risk_features", None) or [])
    sev: Severity = (
        "high" if n_high > 2 else ("medium" if n_high else ("low" if n_prox else "info"))
    )
    if not complete:
        sev = _worst_severity(sev, _UNKNOWN_SEV)
    if not screened:
        evaluation = (
            f"{_COULD_NOT_CHECK}: this report carries no proxy screen, so no proxy variable "
            f"was looked for. This is not a finding of zero proxies."
        )
    elif not complete:
        evaluation = (
            f"{n_prox} proxy variable(s) detected; {n_high} high-risk feature(s) flagged. "
            f"NOT ASSESSED in full: the proxy screen did not cover every feature/attribute "
            f"pair (proxy_screen_complete is not True), so pairs it skipped may hold proxies."
        )
    else:
        evaluation = f"{n_prox} proxy variable(s) detected; {n_high} high-risk feature(s) flagged."

    explanations: List[MetricExplanation] = []

    explanations.append(
        MetricExplanation(
            metric_name="Feature-Attribute Correlation Analysis",
            definition=(
                "Measures the Pearson, Spearman, and mutual-information correlation "
                "between each feature and each protected attribute."
            ),
            interpretation_guide=(
                "Correlations above 0.3 are moderate; above 0.5 strong. High mutual "
                "information (> 0.1 nats) suggests non-linear associations."
            ),
            value=f"{getattr(report, 'n_features', '?')} features analysed",
            evaluation=evaluation,
            benchmark_context=(
                "Feldman et al. (2015) showed that even low-correlation features can "
                "compound to produce disparate impact when used jointly."
            ),
            recommendation=(
                "Use CorrelationReducer or ResidualTransformer on high-risk features "
                "to decorrelate them from protected attributes."
            ),
            severity=sev,
            related_metrics=["proxy_variables", "representation_bias"],
        )
    )

    chains = getattr(report, "proxy_chains", [])
    if chains:
        explanations.append(
            MetricExplanation(
                metric_name="Proxy Chain Detection",
                definition=(
                    "Identifies indirect proxy pathways: feature A correlates with "
                    "feature B, which correlates with a protected attribute."
                ),
                interpretation_guide=(
                    "Even individually innocuous features may form chains that "
                    "collectively reconstruct protected information."
                ),
                value=f"{len(chains)} proxy chain(s) found",
                evaluation=f"{len(chains)} indirect proxy chain(s) detected.",
                benchmark_context=(
                    "Datta et al. (2017) demonstrated that proxy chains can survive "
                    "simple feature removal; decorrelation is required."
                ),
                recommendation=(
                    "Apply ResidualTransformer to break proxy chains, or use "
                    "adversarial representation learning."
                ),
                severity="medium" if chains else "info",
                related_metrics=["proxy_variables", "feature_correlation"],
            )
        )

    recs = [
        r.get("recommendation", str(r)) if isinstance(r, dict) else str(r)
        for r in getattr(report, "recommendations", [])
    ][:5]

    return ExplanationReport(
        title="Feature Engineering Explanation",
        summary=(
            f"Analysed {getattr(report, 'n_features', '?')} features across "
            f"{getattr(report, 'n_protected_attributes', '?')} protected attribute(s). "
            + (
                f"{n_prox} proxy variable(s) and {n_high} high-risk feature(s) identified."
                if complete
                else evaluation
            )
        ),
        explanations=explanations,
        severity=sev,
        recommendations=recs,
    )


def _explain_calibration(report: Any) -> ExplanationReport:
    explanations: List[MetricExplanation] = []
    overall = getattr(report, "overall_metrics", {})
    ece = overall.get("ece", overall.get("expected_calibration_error"))
    # THREE STATES. ``CalibrationReport.has_significant_disparity`` is
    # Optional[bool]: None when fewer than two groups were measured, so no
    # between-group comparison was made (CAL-DISP, 2026-09-09). The report's own
    # ``summary()`` prints "Not assessable (not measured)" through
    # ``analyzer._yes_no_unknown`` and ``to_dict()`` carries the None; read
    # through `getattr(..., False)` this handler contradicted both and told the
    # reader "No significant calibration disparity."
    has_disparity = _verdict(report, "has_significant_disparity")

    # The ECE card's severity derives from the SAME 0.05/0.10/0.15 bands as
    # its own prose (_bands.calibration_ece_severity), so 'well calibrated'
    # can never carry a 'low' badge. The disparity bump applies only to the
    # report-level severity (and the disparity card), never to the ECE card,
    # whose severity must describe the ECE value itself.
    ece_sev = _sev(_bands.calibration_ece_severity(ece)) if ece is not None else "info"
    sev = ece_sev
    if has_disparity:
        sev = _worst_severity(sev, "medium")
    elif has_disparity is None:
        # A missing verdict must not be graded below a measured one: 'info'
        # here is the same unqualified all-clear a measured False earns, on a
        # comparison nobody made.
        sev = _worst_severity(sev, _UNKNOWN_SEV)

    if ece is not None:
        explanations.append(
            MetricExplanation(
                metric_name="Expected Calibration Error (ECE)",
                definition=(
                    "Average absolute difference between predicted probabilities and "
                    "observed frequencies across probability bins. Lower is better."
                ),
                interpretation_guide=(
                    "ECE < 0.05: well calibrated. 0.05-0.10: moderate miscalibration. "
                    "0.10-0.15: poor. 0.15 and above: severely miscalibrated."
                ),
                value=ece,
                evaluation=(
                    f"ECE = {ece:.4f}. "
                    + (
                        "Model is well calibrated."
                        if ece < 0.05
                        else "Moderate miscalibration detected."
                        if ece < 0.10
                        else "Significant miscalibration; consider recalibrating."
                    )
                ),
                benchmark_context=(
                    "Naeini et al. (2015) proposed ECE as the primary calibration metric. "
                    "Modern deep-learning models are often over-confident (Guo et al., 2017)."
                ),
                recommendation=(
                    "Apply Platt scaling or isotonic regression to improve calibration. "
                    "Use GroupCalibrator for per-group calibration."
                ),
                severity=ece_sev,
                related_metrics=["maximum_calibration_error", "brier_score"],
            )
        )

    if has_disparity:
        explanations.append(
            MetricExplanation(
                metric_name="Calibration Disparity Across Groups",
                definition=(
                    "Difference in calibration quality (ECE) between demographic groups. "
                    "High disparity means the model is well calibrated for some groups "
                    "but poorly calibrated for others."
                ),
                interpretation_guide=(
                    "A disparity > 0.03 is noteworthy; > 0.08 is problematic. "
                    "Pleiss et al. (2017) proved calibration and group fairness are "
                    "mathematically incompatible in some regimes."
                ),
                value="Significant disparity detected",
                evaluation=(
                    "Calibration quality varies significantly across groups. "
                    "This can cause systematically different decision outcomes."
                ),
                benchmark_context=(
                    "Kleinberg et al. (2016) formalised the impossibility result: "
                    "perfect calibration, balance for the positive class, and balance "
                    "for the negative class cannot all hold simultaneously."
                ),
                recommendation=(
                    "Use GroupCalibrator to calibrate each group independently, then "
                    "run analyze_calibration_fairness_tradeoff() to quantify the trade-off."
                ),
                severity="medium",
                related_metrics=["expected_calibration_error", "brier_score_decomposition"],
            )
        )
    elif has_disparity is None:
        explanations.append(
            MetricExplanation(
                metric_name="Calibration Disparity Across Groups",
                definition=(
                    "Difference in calibration quality (ECE) between demographic groups. "
                    "High disparity means the model is well calibrated for some groups "
                    "but poorly calibrated for others."
                ),
                interpretation_guide=(
                    "This report carries no disparity verdict, so the question is open: "
                    "it is neither a finding of disparity nor a finding of none."
                ),
                value=f"{_COULD_NOT_CHECK}: no disparity verdict was measured",
                evaluation=(
                    f"{_COULD_NOT_CHECK}: no significance verdict was measured for this "
                    "report, so no between-group comparison was made. This is not a "
                    "finding of no disparity."
                ),
                benchmark_context=(
                    "A between-group comparison needs at least two groups that each "
                    "reached the minimum sample size; below that there is nothing to "
                    "compare, and the spread is NaN rather than 0.0."
                ),
                recommendation=(
                    "Give at least two groups enough samples (or lower min_group_size) "
                    "and re-run the calibration analysis; as it stands this report "
                    "neither clears nor flags calibration disparity."
                ),
                severity=_UNKNOWN_SEV,
                related_metrics=["expected_calibration_error", "brier_score_decomposition"],
            )
        )

    recs = list(getattr(report, "recommendations", []))[:5]

    return ExplanationReport(
        title="Calibration Analysis Explanation",
        summary=(
            f"Calibration analysis for {getattr(report, 'n_groups', '?')} groups. "
            f"ECE = {ece:.4f}. "
            + (
                f"Calibration disparity {_COULD_NOT_CHECK}: no significance verdict "
                "was measured, so this is not a finding of no disparity."
                if has_disparity is None
                else "Significant calibration disparity across groups."
                if has_disparity
                else "No significant calibration disparity."
            )
        )
        if ece is not None
        else "Calibration analysis complete.",
        explanations=explanations,
        severity=sev,
        recommendations=recs,
    )


def _region_status(region: Any) -> str:
    """ "feasible", "infeasible", "not_assessed" or "unknown" for a bare pair.

    A plain ``(lower, upper)`` tuple carries no evidence about which state it is
    in, so it answers "unknown" rather than being credited with either. Asserting
    "assessed" for it is the ambiguity :class:`FeasibleRegion` exists to remove.
    """
    status = getattr(region, "status", None)
    if isinstance(status, str):
        return status
    return "unknown"


def _explain_threshold_analysis(report: Any) -> ExplanationReport:
    explanations: List[MetricExplanation] = []
    feasible = getattr(report, "feasible_regions", {})
    optimal = getattr(report, "optimal_thresholds", {})
    sev: Severity = "info"

    # BGL5 deferral from batch A-post_processing-1 (PP1-A7), closed 2026-09-28.
    #
    # `feasible` holds one entry per constraint REQUESTED, and every count below
    # printed len(feasible) as the number of constraints SATISFIABLE. A region of
    # (None, None) with assessed=False is in that dict, so a sweep in which NOTHING
    # was measurable was reported as three satisfiable constraints.
    #
    # Measured before, on 200 rows of one group where all 100 searched thresholds
    # are could-not-check:
    #   summary     "Analysed 20 threshold(s). 3 constraint(s) are satisfiable
    #                within the threshold range."
    #   severity    "info"
    #   value       "3 constraint(s) analysed, 3 feasible region(s)"
    # printed DIRECTLY ABOVE this report's own recommendation, "NOT ASSESSED:
    # demographic_parity, equalized_odds, equal_opportunity could not be evaluated
    # at any searched threshold". One surface contradicting another on the same
    # page is worse than either being wrong alone, because a reader believes the
    # one that agrees with what they hoped.
    #
    # `if not feasible: sev = "medium"` could never fire for that input either: a
    # dict of three unassessed regions is non-empty. The severity is keyed off the
    # SATISFIABLE count now, so the branch is reachable.
    by_status: Dict[str, List[str]] = {}
    for name, region in (feasible or {}).items():
        by_status.setdefault(_region_status(region), []).append(str(name))
    n_satisfiable = len(by_status.get("feasible", []))
    not_assessed = sorted(by_status.get("not_assessed", []))
    n_infeasible = len(by_status.get("infeasible", []))
    # BGL6 F04-7, 2026-09-29. THE FOURTH STATE FELL INTO NONE OF THE THREE BUCKETS
    # AND CAME OUT AS A MEASURED INFEASIBILITY. `_region_status` answers "unknown"
    # for a bare (lower, upper) pair, exactly as `_region_to_dict` does, and the
    # three reads above skip it, so n_satisfiable 0, not_assessed [] and
    # n_infeasible 0 fell through to "No feasible threshold region found for the
    # given constraints: the model may need retraining with fairness-aware methods".
    #
    # Measured before this, on one hand-built region {"demographic_parity":
    # (0.2, 0.8)}:
    #   summary     "Analysed 20 threshold(s). 0 constraint(s) are satisfiable
    #                within the threshold range."   (no mention of the region)
    #   value       "1 constraint(s) analysed, 0 feasible region(s)"
    #   evaluation  "No feasible threshold region found for the given constraints:
    #                the model may need retraining with fairness-aware methods."
    #   severity    "medium"
    # A recommendation to retrain the model, for a region whose endpoints are 0.2
    # and 0.8 and whose status nobody recorded. Before PP1-A7 the same input read
    # "1 constraint(s) are satisfiable", so the earlier fix left this input worse
    # rather than better: it stopped crediting the pair and started condemning it.
    #
    # Collected by EXCLUSION rather than by name, so a status value nobody has
    # written yet cannot land in the same hole: anything that is not one of the
    # three known states is a could-not-check and is named as one.
    _KNOWN_STATUSES = {"feasible", "not_assessed", "infeasible"}
    no_status = sorted(
        name
        for status, names in by_status.items()
        if status not in _KNOWN_STATUSES
        for name in names
    )

    if not n_satisfiable:
        sev = "medium"

    coverage_clauses = []
    # A region left not assessed by a PARTIAL search says how many thresholds went
    # unchecked, not "at any searched threshold" (G2-R3 re-audit, 2026-12-01).
    partly = sorted(
        name
        for name in not_assessed
        if 0
        < getattr(feasible.get(name), "n_not_assessed", 0)
        < getattr(feasible.get(name), "n_searched", 0)
    )
    none_checked = [name for name in not_assessed if name not in partly]
    if none_checked:
        coverage_clauses.append(
            f"{len(none_checked)} could not be evaluated at any searched threshold "
            f"({', '.join(none_checked)})"
        )
    for name in partly:
        coverage_clauses.append(
            f"{name} was NOT ASSESSED: {getattr(feasible.get(name), 'not_assessed_reason', '')}"
        )
    if no_status:
        coverage_clauses.append(
            f"{len(no_status)} region(s) carry no recorded feasibility status, so "
            f"they were neither assessed nor ruled out ({', '.join(no_status)})"
        )
    # A SEARCH THAT SEPARATED NOTHING (P2 audit, 2026-11-29). Measured on 200 rows
    # whose y_prob was 0.5 for every row: the regions came from two decisions,
    # approve-all and reject-all, and this explanation said "3 constraint(s) are
    # satisfiable within the threshold range" at INFO with no caveat, because it
    # read the region status and nothing else. The test is the analyzer's own,
    # so the report's summary, its recommendations and this explanation cannot
    # disagree about which regions rest on a search.
    from vfairness.post_processing.threshold_optimization.analyzer import (
        _region_not_a_search,
    )

    not_a_search = sorted(
        str(name) for name, region in (feasible or {}).items() if _region_not_a_search(region)
    )
    if not_a_search:
        sev = _UNKNOWN_SEV
        coverage_clauses.append(
            f"NOT A SEARCH for {', '.join(not_a_search)}: the searched thresholds could "
            "not separate the scores (too few distinct values, or every threshold made "
            "the same decision), or the only thresholds that satisfied the constraint "
            "approve everybody or nobody, so those regions describe a fixed decision rule rather "
            "than a range of thresholds, and a cut that puts every row on one side is "
            "trivially equal across groups, not a finding about the model"
        )
    # A GAPPED REGION IS NOT A RANGE (G2 consolidation, 2026-12-01). The region's
    # contiguous flag, which summary() prints, never reached this explanation: a
    # region whose satisfying thresholds were indices 0 to 5 and 94 to 99 read
    # "1 constraint(s) are satisfiable within the threshold range" with nothing
    # said about the violating thresholds between its endpoints. A false flag of
    # any type is read as false (G2-R2 re-audit, 2026-12-01): ``is False`` let a
    # numpy False through as one range. None is an unknown flag, not a split.
    # Read through the analyzer's one helper (G2-R3 re-audit, 2026-12-01): the
    # text 'False' read as one range here, and pd.NA raised.
    from vfairness.post_processing.threshold_optimization.analyzer import _contiguity

    gapped = sorted(
        str(name)
        for name, region in (feasible or {}).items()
        if _region_status(region) == "feasible"
        and _contiguity(getattr(region, "contiguous", True)) is False
    )
    if gapped:
        coverage_clauses.append(
            f"NOT ONE RANGE for {', '.join(gapped)}: the thresholds that satisfy the "
            "constraint do not form one unbroken run, so thresholds between the region's "
            "endpoints were measured as violating it"
        )
    coverage_clause = f" {'; '.join(coverage_clauses)}." if coverage_clauses else ""
    n_uncovered = len(not_assessed) + len(no_status)

    explanations.append(
        MetricExplanation(
            metric_name="Threshold-Fairness Trade-off",
            definition=(
                "Analysis of how varying the classification threshold affects both "
                "performance (accuracy, F1) and fairness (demographic parity, equalized odds)."
            ),
            interpretation_guide=(
                "A feasible region is the range of thresholds satisfying a given fairness "
                "constraint. Wider feasible regions give more room to optimise performance "
                "without violating fairness."
            ),
            value=(
                f"{len(optimal)} constraint(s) analysed, "
                f"{n_satisfiable} feasible region(s)"
                + (f", {n_uncovered} NOT ASSESSED" if n_uncovered else "")
            ),
            evaluation=(
                f"{n_satisfiable} fairness constraint(s) have a feasible threshold "
                f"region.{coverage_clause}"
                if n_satisfiable
                else (
                    "NOT ASSESSED: no fairness constraint was established as "
                    f"feasible or ruled out.{coverage_clause} This is not a finding "
                    "that no region exists."
                    if n_uncovered and not n_infeasible
                    else "No feasible threshold region found for the given "
                    "constraints: the model may need retraining with fairness-aware "
                    f"methods.{coverage_clause}"
                )
            ),
            benchmark_context=(
                "Hardt et al. (2016) showed that post-hoc threshold adjustment can achieve "
                "equalized odds without retraining, though at some performance cost."
            ),
            recommendation=(
                "Use GroupThresholdOptimizer for per-group thresholds, or "
                "MultiObjectiveThresholdOptimizer to find the Pareto-optimal trade-off."
            ),
            severity=sev,
            related_metrics=["equalized_odds_difference", "demographic_parity_difference"],
        )
    )

    recs = list(getattr(report, "recommendations", []))[:5]
    return ExplanationReport(
        title="Threshold Analysis Explanation",
        summary=(
            f"Analysed {len(getattr(report, 'threshold_results', []))} threshold(s). "
            f"{n_satisfiable} constraint(s) are satisfiable within the threshold "
            f"range.{coverage_clause}"
        ),
        explanations=explanations,
        severity=sev,
        recommendations=recs,
    )


def _explain_reweighting_analysis(report: Any) -> ExplanationReport:
    explanations: List[MetricExplanation] = []
    best = getattr(report, "best_method", "unknown")
    methods = getattr(report, "method_results", None) or []
    sev: Severity = "info"

    # NO METHOD COMPARED IS NO RECOMMENDATION (P2 audit, 2026-11-29). Measured on
    # an empty object: 'info', "Recommended method: unknown." and "Apply unknown
    # as the post-processing step". A real report whose every method failed has
    # method_results [] and best_method "None (all methods failed)", and read the
    # same way. With nothing compared there is no winner and no verdict.
    if not methods:
        statement = (
            f"{_COULD_NOT_CHECK}: this report compares no reweighting method "
            f"(best_method={best!r}), so no method was recommended and no fairness "
            f"effect was measured."
        )
        failed = getattr(report, "failed_methods", None) or {}
        return ExplanationReport(
            title="Reweighting Analysis Explanation",
            summary="Compared 0 reweighting method(s). "
            + statement
            + (f" Methods that failed: {sorted(failed)}." if failed else "")
            + " This is not a finding that the predictions need no adjustment.",
            explanations=[
                MetricExplanation(
                    metric_name="Prediction Reweighting Comparison",
                    definition=(
                        "Compares post-processing reweighting strategies that adjust "
                        "predictions or decision boundaries to improve fairness without "
                        "retraining."
                    ),
                    interpretation_guide=(
                        "A comparison needs at least one evaluated method; this report has none."
                    ),
                    value=_COULD_NOT_CHECK,
                    evaluation=statement,
                    benchmark_context=(
                        "Kamiran et al. (2012) introduced reject-option classification; "
                        "Hardt et al. (2016) formalised post-processing equalised odds."
                    ),
                    recommendation="Re-run the reweighting analysis and resolve the failures.",
                    severity=_UNKNOWN_SEV,
                    related_metrics=["demographic_parity_difference", "calibration_disparity"],
                )
            ],
            severity=_UNKNOWN_SEV,
            recommendations=list(getattr(report, "recommendations", None) or [])[:5],
        )

    # A WINNER THAT HELPED NOBODY IS NOT A FIX. The analyzer publishes
    # metadata['no_method_reduced_disparity'] beside best_method for exactly this
    # (G10, 2026-09-30), and this card used to ignore it, telling the reader at
    # 'info' to "Apply <best> as the post-processing step" when not one method
    # reduced the gap.
    metadata = getattr(report, "metadata", None) or {}
    if metadata.get("no_method_reduced_disparity") is True:
        sev = "medium"
        explanations.append(
            MetricExplanation(
                metric_name="Prediction Reweighting Comparison",
                definition=(
                    "Compares post-processing reweighting strategies that adjust predictions "
                    "or decision boundaries to improve fairness without retraining."
                ),
                interpretation_guide=(
                    "Each method trades off fairness improvement against performance loss. "
                    "A method only helps when it reduces the disparity."
                ),
                value=f"{len(methods)} method(s) compared; none reduced the disparity",
                evaluation=(
                    f"Not one of the {len(methods)} evaluated method(s) reduced the "
                    f"demographic-parity gap. {best} won the comparison between them, which "
                    f"is not an improvement in fairness."
                ),
                benchmark_context=(
                    "Kamiran et al. (2012) introduced reject-option classification; "
                    "Hardt et al. (2016) formalised post-processing equalised odds."
                ),
                recommendation=(
                    "Do not apply a reweighting method as a fairness fix here; look at the "
                    "data or the model instead."
                ),
                severity=sev,
                related_metrics=["demographic_parity_difference", "calibration_disparity"],
            )
        )
        return ExplanationReport(
            title="Reweighting Analysis Explanation",
            summary=(f"Compared {len(methods)} reweighting method(s); none reduced the disparity."),
            explanations=explanations,
            severity=sev,
            recommendations=list(getattr(report, "recommendations", None) or [])[:5],
        )

    explanations.append(
        MetricExplanation(
            metric_name="Prediction Reweighting Comparison",
            definition=(
                "Compares post-processing reweighting strategies that adjust predictions "
                "or decision boundaries to improve fairness without retraining."
            ),
            interpretation_guide=(
                "Each method trades off fairness improvement against performance loss. "
                "The best method maximises fairness gain per unit of performance sacrifice."
            ),
            value=f"{len(methods)} method(s) compared; best = {best}",
            evaluation=f"Recommended method: {best}.",
            benchmark_context=(
                "Kamiran et al. (2012) introduced reject-option classification; "
                "Hardt et al. (2016) formalised post-processing equalised odds."
            ),
            recommendation=(
                f"Apply {best} as the post-processing step and monitor fairness metrics "
                "continuously in production."
            ),
            severity=sev,
            related_metrics=["demographic_parity_difference", "calibration_disparity"],
        )
    )

    recs = list(getattr(report, "recommendations", []))[:5]
    return ExplanationReport(
        title="Reweighting Analysis Explanation",
        summary=(
            f"Compared {len(methods)} reweighting method(s). Best trade-off achieved by: {best}."
        ),
        explanations=explanations,
        severity=sev,
        recommendations=recs,
    )


def _explain_training_report(report: Any) -> ExplanationReport:
    explanations: List[MetricExplanation] = []
    rec = getattr(report, "recommendation", None)
    comparisons = getattr(report, "method_comparisons", [])
    baseline = getattr(report, "baseline_metrics", {})
    sev: Severity = "info"

    # Baseline fairness
    dp = baseline.get("demographic_parity_difference")
    # G12, 2026-09-30. THE GATE WAS ``is not None``, WHILE THE CANONICAL
    # PREDICATE FOR THIS QUESTION IS DEFINED FORTY LINES ABOVE IN THIS FILE, and
    # its docstring describes this exact failure at a sibling site. Every
    # comparison against NaN is False, so an unmeasured baseline fell through
    # both bands to 'info'. Measured on this function before the change:
    #   dp = 0.02  -> severity 'info', "Baseline DP = +0.0200. Baseline is
    #                 reasonably fair; light-touch intervention may suffice."
    #   dp = nan   -> severity 'info', "Baseline DP = +nan. Baseline is
    #                 reasonably fair; light-touch intervention may suffice."
    #   dp = inf   -> severity 'high', "Baseline DP = +inf. Baseline exhibits
    #                 unfairness"
    #   dp = True  -> severity 'high', "Baseline DP = +1.0000. Baseline
    #                 exhibits unfairness" (abs(True) == 1; a yes/no flag read
    #                 as the largest disparity the scale has)
    # The NaN line is the dangerous one: word for word the sentence a genuinely
    # fair baseline gets, on a report that measured nothing, and it is the
    # sentence that decides whether an intervention is applied at all.
    if dp is not None and not _measured(dp):
        sev = _worst_severity(sev, _UNKNOWN_SEV)
        explanations.append(
            MetricExplanation(
                metric_name="Baseline Fairness Assessment",
                definition=(
                    "Fairness metrics of the unconstrained baseline model before any "
                    "fairness-aware intervention is applied."
                ),
                interpretation_guide=(
                    "This report carries a baseline demographic parity difference that is "
                    "not a measurement, so the baseline is neither cleared nor flagged."
                ),
                value=f"{_COULD_NOT_CHECK}: baseline demographic parity was not measured",
                evaluation=(
                    f"{_COULD_NOT_CHECK}: the baseline demographic parity difference is "
                    f"{dp!r} ({unmeasurable_reason(dp) or 'not a number'}), so it was never "
                    f"compared to a band. This is NOT a reasonably fair baseline and NOT an "
                    f"unfair one."
                ),
                benchmark_context=(
                    "The 4/5 rule (EEOC) requires selection rates within 80%. A parity "
                    "difference can only be read against it once it has a value."
                ),
                recommendation=(
                    "Re-run the baseline fairness evaluation on data where the metric is "
                    "defined (both groups present and non-empty) before choosing an "
                    "intervention."
                ),
                severity=_UNKNOWN_SEV,
                related_metrics=["equalized_odds_difference", "equal_opportunity_difference"],
            )
        )
    elif dp is not None:
        base_sev: Severity = "high" if abs(dp) > 0.15 else ("medium" if abs(dp) > 0.08 else "info")
        sev = _worst_severity(sev, base_sev)
        explanations.append(
            MetricExplanation(
                metric_name="Baseline Fairness Assessment",
                definition=(
                    "Fairness metrics of the unconstrained baseline model before any "
                    "fairness-aware intervention is applied."
                ),
                interpretation_guide=(
                    # Bands mirror base_sev exactly (|DP| <= 0.08 info, 0.08-0.15
                    # medium, > 0.15 high) so the guide, the severity, and the
                    # evaluation prose cannot disagree at a boundary.
                    "Demographic parity difference |DP| <= 0.08: reasonably fair. "
                    "0.08-0.15: borderline. > 0.15: likely unfair. "
                    "This baseline motivates the choice of intervention."
                ),
                value=dp,
                # Text derives from base_sev, not a second |DP| comparison, so
                # boundary values (exactly 0.08) cannot say 'unfair' at severity
                # 'info': one predicate drives both label and prose.
                evaluation=(
                    f"Baseline DP = {dp:+.4f}. "
                    + (
                        "Baseline is reasonably fair; light-touch intervention may suffice."
                        if base_sev == "info"
                        else "Baseline exhibits unfairness; training-time intervention is recommended."
                    )
                ),
                benchmark_context=(
                    "The 4/5 rule (EEOC) requires selection rates within 80%. "
                    "Agarwal et al. (2018) showed reductions approaches can satisfy constraints "
                    "with minimal accuracy loss."
                ),
                recommendation=(
                    "If baseline is unfair, apply ExponentiatedGradient or FairClassifier."
                ),
                severity=base_sev,
                related_metrics=["equalized_odds_difference", "equal_opportunity_difference"],
            )
        )

    # Method comparison
    if comparisons:
        # THREE STATES PER METHOD (P2 audit, 2026-11-29). This was
        # `getattr(m, "constraint_satisfied", False)` over len(comparisons), and
        # MethodComparison.constraint_satisfied is None when the constraint could
        # not be evaluated (the producer's own summary() prints "not assessed").
        # Measured: two NOT EVALUATED methods gave "0/2 methods satisfy the
        # fairness constraint" at 'medium', byte-identical to two measured
        # breaches (violations 0.31 and 0.40), and one met plus one not evaluated
        # read "1/2". Not evaluated is not failed: the count is over the methods
        # that WERE evaluated, the rest are named, and they floor the card at the
        # unknown band, as the disparity card in _explain_bias_audit does.
        verdicts = [_verdict(m, "constraint_satisfied") for m in comparisons]
        n_met = sum(1 for v in verdicts if v is True)
        n_unknown = sum(1 for v in verdicts if v is None)
        n_evaluated = len(comparisons) - n_unknown
        # Roll the comparison card's severity into the report severity: a
        # report must never be labelled below its own worst card (e.g. 'info'
        # while the comparison card says 'medium' because nothing satisfies
        # the constraint).
        comp_sev: Severity = _worst_severity(
            "low" if n_met else "medium", _UNKNOWN_SEV if n_unknown else "info"
        )
        sev = _worst_severity(sev, comp_sev)
        if not n_unknown:
            comp_value = f"{len(comparisons)} methods compared, {n_met} satisfy constraint"
            comp_eval = f"{n_met}/{len(comparisons)} methods satisfy the fairness constraint."
        elif n_evaluated:
            comp_value = (
                f"{len(comparisons)} methods compared, {n_met} of {n_evaluated} evaluated "
                f"satisfy constraint, {n_unknown} not evaluated"
            )
            comp_eval = (
                f"{n_met}/{n_evaluated} evaluated methods satisfy the fairness constraint."
                + _unknown_tail(n_unknown, "method(s) were not evaluated against it")
            )
        else:
            comp_value = (
                f"{_COULD_NOT_CHECK}: {len(comparisons)} methods compared, none evaluated "
                f"against the constraint"
            )
            comp_eval = (
                f"{_COULD_NOT_CHECK}: the fairness constraint could not be evaluated for any "
                f"of the {len(comparisons)} method(s), so none was found to satisfy it and "
                f"none to breach it."
            )
        explanations.append(
            MetricExplanation(
                metric_name="Training Method Comparison",
                definition=(
                    "Comparison of fairness-aware training methods on accuracy, fairness "
                    "violation, and constraint satisfaction."
                ),
                interpretation_guide=(
                    "Methods satisfying the fairness constraint are preferred. Among those, "
                    "choose the one with highest accuracy."
                ),
                value=comp_value,
                evaluation=comp_eval,
                benchmark_context=(
                    "Agarwal et al. (2018) and Zafar et al. (2017) provide theoretical "
                    "guarantees for different constraint-satisfaction approaches."
                ),
                recommendation=(
                    getattr(rec, "rationale", "Use the recommended method.")
                    if rec
                    else "Select the method with the best fairness-accuracy trade-off."
                ),
                severity=comp_sev,
                related_metrics=["accuracy", "fairness_violation"],
            )
        )

    # Recommendation
    if rec:
        explanations.append(
            MetricExplanation(
                metric_name="Recommended Approach",
                definition="The analyser's recommended fairness-aware training method.",
                interpretation_guide="The recommendation considers accuracy, constraint satisfaction, and implementation complexity.",
                value=getattr(rec, "recommended_method", str(rec)),
                evaluation=getattr(rec, "rationale", ""),
                benchmark_context=getattr(rec, "implementation_notes", ""),
                recommendation=getattr(rec, "rationale", str(rec)),
                severity="info",
                related_metrics=getattr(rec, "alternative_methods", []),
            )
        )

    recs = list(getattr(report, "action_items", []))[:5]
    # G12, 2026-09-30. NOT ONE CARD AND SEVERITY 'info' IS A CLEAN BILL OVER
    # NOTHING. All three sections above are conditional, so a training report
    # carrying no baseline metric, no method comparison and no recommendation --
    # the exact shape tests/test_adapters_training_empty.py says the exhaustive
    # sweep calls with -- produced: explanations=[], severity='info',
    # recommendations=[], summary "Compared 0 training method(s) for the
    # classification task." 'info' is the band a genuinely fair, fully analysed
    # run gets, and this was the only entry point in this module that could
    # return an empty explanation list. Same handling as the precedent next door
    # (``detector._qualify_explanation``, BGL g021, recorded in
    # tests/test_aggregate_explanations_withhold_a_verdict.py): the aggregate
    # verdict is withheld and the severity raised off 'info' to this module's own
    # floor band for an unmeasured verdict, while nothing that WAS measured moves.
    summary = (
        f"Compared {len(comparisons)} training method(s) for the "
        f"{getattr(report, 'task_type', 'classification')} task. "
        + (f"Recommended: {getattr(rec, 'recommended_method', 'N/A')}." if rec else "")
    )
    if not explanations:
        sev = _worst_severity(sev, _UNKNOWN_SEV)
        summary += (
            f" {_COULD_NOT_CHECK}: this report carried no baseline metric, no method "
            f"comparison and no recommendation, so nothing was explained and no fairness "
            f"verdict was reached. This is not a finding that the training was fair."
        )
    return ExplanationReport(
        title="Fairness Training Analysis Explanation",
        summary=summary,
        explanations=explanations,
        severity=sev,
        recommendations=recs,
    )


def _explain_drift_result(result: Any) -> ExplanationReport:
    explanations: List[MetricExplanation] = []
    # THREE STATES. ``MultiscaleDriftResult.drift_detected`` is Optional[bool]
    # and its own field comment says None means no scale could be computed, so
    # drift was NOT LOOKED FOR: neither drift found nor no drift. Read through
    # `getattr(..., False)` this handler told the reader "Drift not detected"
    # and "No immediate action required. Continue standard monitoring." at
    # severity 'info', for a run in which no drift test ran, while
    # ``reports._drift_verdict_word`` printed COULD NOT CHECK for the same
    # object. Reproduced 2026-09-10 with a two-point series.
    detected = _verdict(result, "drift_detected")
    # None, not 0.0, when the result carries no score (G2 audit, 2026-12-01):
    # a drift result with no score read "overall score 0.0000" at 'low'.
    score: Any = getattr(result, "overall_drift_score", None)
    score_measured = is_measured(score)
    score_text = _num(score, ".4f")
    # Severity follows the SAME 0.3/0.6 bands as the SVG drift colouring
    # (rendering.adapters_monitoring._drift_color), so the text can never
    # call amber-charted drift 'low' or red-charted drift 'medium'. With no
    # verdict there is no band to sit in: the score is the aggregate of
    # nothing, so the card floors at the unresolved-unknown band instead. A
    # verdict without a score has no band either.
    sev = (
        _sev(_bands.drift_severity(score, detected))
        if detected is not None and score_measured
        else _UNKNOWN_SEV
    )

    explanations.append(
        MetricExplanation(
            metric_name="Fairness Drift Score",
            definition=(
                "Aggregate drift score combining Kolmogorov-Smirnov tests across "
                "multiple temporal scales (via wavelet decomposition). Higher values "
                "indicate greater divergence from the baseline distribution."
            ),
            interpretation_guide=(
                "< 0.30: no actionable drift, monitor as usual. 0.30-0.60: moderate "
                "drift, investigate the cause. >= 0.60: severe drift, intervene "
                "(retrain or recalibrate)."
            ),
            value=score if score_measured else None,
            evaluation=(
                f"{_COULD_NOT_CHECK}: no temporal scale was analysed, so no drift "
                "test ran and there is no verdict. This is not a finding of stability."
                if detected is None
                else f"Drift {'DETECTED' if detected else 'not detected'} (score = {score_text})."
            ),
            benchmark_context=(
                "Rabanser et al. (2019) recommend multi-scale drift detection to catch "
                "both sudden distribution shifts and gradual concept drift."
            ),
            recommendation=(
                "Collect a longer series and re-run the drift check; as it stands "
                "this result neither confirms nor rules out drift."
                if detected is None
                else "Investigate root cause: data pipeline change, population shift, or "
                "feedback loop. Consider retraining or recalibrating."
                if detected
                else "No immediate action required. Continue standard monitoring."
            ),
            severity=sev,
            related_metrics=["mmd_score", "ks_statistic"],
        )
    )

    # Per-scale details
    scales = getattr(result, "scales", {})
    for scale_name, dr in scales.items():
        if _verdict(dr, "drift_detected") is True:
            explanations.append(
                MetricExplanation(
                    metric_name=f"Drift at Scale: {scale_name}",
                    definition=f"KS test result for the {scale_name} component of the wavelet decomposition.",
                    interpretation_guide="KS statistic measures the maximum CDF divergence; p-value < 0.05 indicates significant drift.",
                    value=(
                        f"KS={_num(getattr(dr, 'ks_statistic', None), '.4f')}, "
                        f"p={_num(getattr(dr, 'p_value', None), '.4f')}"
                    ),
                    evaluation=f"Mean shift: {_num(getattr(dr, 'mean_shift', None), '+.4f')} at scale {scale_name}.",
                    benchmark_context="Wavelet decomposition separates long-term trends from short-term fluctuations.",
                    recommendation=f"Scale {scale_name} shows drift; compare with other scales to determine if drift is sudden or gradual.",
                    severity="medium",
                    related_metrics=["overall_drift_score"],
                )
            )

    worst = getattr(result, "worst_scale", None)
    recs = []
    if detected is None:
        # Word for word the sentence `reports.generate_drift_report` writes for
        # the same object, so the two surfaces about one result agree.
        recs.append(
            f"{_COULD_NOT_CHECK}: no temporal scale was analysed, so the overall "
            "drift score is the aggregate of nothing and no scale was compared "
            "to a reference. This is not a finding of stability. Collect a "
            "longer series and re-run the drift check."
        )
    elif detected:
        recs.append(f"Drift detected (score {_num(score, '.3f')}). Investigate root cause.")
        if worst:
            recs.append(
                f"Worst scale: {getattr(worst, 'scale', '?')} "
                f"(mean shift {_num(getattr(worst, 'mean_shift', None), '+.4f')})."
            )
        recs.append("Consider retraining or recalibrating the model.")

    # Report severity is the worst across ALL cards: the aggregate score can
    # sit below 0.3 ('low') while an individual scale still shows detected
    # drift ('medium'), and the report label must not undercut that card.
    overall_sev = _worst_severity(*(e.severity for e in explanations))

    return ExplanationReport(
        title="Fairness Drift Detection Explanation",
        summary=(
            f"Drift {_COULD_NOT_CHECK}: no drift test ran, so there is no verdict "
            f"and no overall score. Analysed {len(scales)} temporal scale(s)."
            if detected is None
            else (
                f"Drift {'detected' if detected else 'not detected'} with overall score "
                f"{score_text}. Analysed {len(scales)} temporal scale(s)."
            )
        ),
        explanations=explanations,
        severity=overall_sev,
        recommendations=recs,
    )


def _explain_window_metrics(snap: Any) -> ExplanationReport:
    explanations: List[MetricExplanation] = []
    metrics = getattr(snap, "metrics", {})
    alerts = getattr(snap, "alerts", [])
    # ``WindowMetrics.alerts`` maps metric -> BREACHED, so its length is the
    # number of metrics COMPARED to a threshold, not the number that fired: a
    # window with one breach and one clean comparison reported "2 alert(s)
    # fired". Count the breaches. A plain sequence (a duck-typed snapshot that
    # carries alert objects) keeps its old meaning, every entry being an alert.
    fired = (
        [key for key, breached in alerts.items() if breached]
        if hasattr(alerts, "items")
        else list(alerts)
    )
    # THREE STATES. ``WindowMetrics.any_alert`` is Optional[bool]: None means
    # NOTHING in this window was compared to a threshold (R-3, 2026-09-09), so
    # there is no verdict. `getattr(snap, "any_alert", bool(alerts))` read that
    # None as the measured all-clear of a monitor that looked and found nothing
    # wrong, and answered "no alerts" with "No action needed.".
    raw_any_alert = getattr(snap, "any_alert", _MISSING)
    if raw_any_alert is _MISSING:
        # A duck-typed snapshot with no roll-up of its own: derive the verdict
        # from the comparisons it does carry, and stay could-not-check when it
        # carries none. `bool(alerts)` used to stand in here, which called a
        # single CLEAN comparison an active alert.
        any_alert: Optional[bool] = bool(fired) if alerts else None
    else:
        # Through the three-state reader: NaN is no verdict (G2 audit, 2026-12-01).
        any_alert = _verdict_value(raw_any_alert)
    sev: Severity = "high" if any_alert else (_UNKNOWN_SEV if any_alert is None else "info")

    for name, val in metrics.items():
        if isinstance(val, (int, float)):
            explanations.append(
                MetricExplanation(
                    metric_name=name,
                    definition=f"Sliding-window value for {name} over the current monitoring window.",
                    interpretation_guide="Compare against baseline and alert thresholds.",
                    value=val,
                    evaluation=f"{name} = {val:.4f}",
                    benchmark_context="Continuous fairness monitoring treats fairness as a first-class operational metric.",
                    recommendation="Investigate if value deviates significantly from baseline.",
                    severity="info",
                    related_metrics=[],
                )
            )

    if any_alert:
        explanations.append(
            MetricExplanation(
                metric_name="Alert Status",
                definition="Whether the current monitoring window triggered fairness alerts.",
                interpretation_guide="An alert fires when a metric crosses the configured threshold.",
                value=f"{len(fired)} alert(s) active",
                evaluation=f"{len(fired)} alert(s) fired in the current window.",
                benchmark_context="Alert fatigue is real; use AdaptiveThresholdManager to auto-tune thresholds.",
                recommendation="Review alerts, acknowledge valid ones, dismiss false positives to tune thresholds.",
                severity="high",
                related_metrics=["disparate_impact", "demographic_parity"],
            )
        )
    elif any_alert is None:
        explanations.append(
            MetricExplanation(
                metric_name="Alert Status",
                definition="Whether the current monitoring window triggered fairness alerts.",
                interpretation_guide=(
                    "A window with no threshold comparison in it has no alert verdict: "
                    "it is neither a breach nor an all-clear."
                ),
                value=f"{_COULD_NOT_CHECK}: no alert verdict for this window",
                evaluation=(
                    f"{_COULD_NOT_CHECK}: nothing in this window was compared to a "
                    "threshold, so no alert could fire and none could be ruled out. "
                    "This is not a finding of a clean window."
                ),
                benchmark_context=(
                    "A window computes no fairness metric when no protected column is "
                    "found or every group falls below the minimum sample size."
                ),
                recommendation=(
                    "Check that the batch carries a protected-attribute column with "
                    "enough rows per group, then re-run; as it stands this window "
                    "certifies nothing."
                ),
                severity=_UNKNOWN_SEV,
                related_metrics=["disparate_impact", "demographic_parity"],
            )
        )

    return ExplanationReport(
        title="Fairness Monitor Window Explanation",
        summary=(
            f"Window contains {len(metrics)} metric(s); {len(fired)} alert(s) active."
            if any_alert
            else f"Window contains {len(metrics)} metric(s); alert status "
            f"{_COULD_NOT_CHECK}: nothing was compared to a threshold."
            if any_alert is None
            else f"Window contains {len(metrics)} metric(s); no alerts."
        ),
        explanations=explanations,
        severity=sev,
        recommendations=[
            "Investigate and resolve active alerts."
            if any_alert
            else "Give the window a protected-attribute column with enough rows per "
            "group and re-run; no threshold comparison was made."
            if any_alert is None
            else "No action needed."
        ],
    )


def _explain_validation_result(result: Any) -> ExplanationReport:
    explanations: List[MetricExplanation] = []
    # THREE STATES (P2 audit, 2026-11-29). `getattr(result, "passed", True)` read
    # a result that never reported a verdict as a PASS: measured on an empty
    # object, "Validation PASSED. 0 issue(s) found" at 'info' with "All checks
    # passed; proceed to training with confidence." Same reading as _verdict
    # everywhere else in this module: absent or None is could-not-check.
    verdict = _verdict(result, "passed")
    if verdict is None:
        return _validation_not_reported(result)
    passed = verdict
    issues = getattr(result, "issues", [])
    sev: Severity = "info" if passed else "high"

    n_errors = sum(
        1 for i in issues if _enum_str(getattr(i, "severity", "")).lower() in ("error", "critical")
    )
    n_warnings = sum(
        1 for i in issues if _enum_str(getattr(i, "severity", "")).lower() == "warning"
    )

    explanations.append(
        MetricExplanation(
            metric_name="Data Validation Result",
            definition=(
                "Pre-training data validation checking representation balance, outcome "
                "disparities, missing-value patterns, and label quality."
            ),
            interpretation_guide=(
                "PASS: data meets all configured thresholds. FAIL: at least one error-level "
                "issue detected. Warnings are informational but should be reviewed."
            ),
            value="PASS" if passed else "FAIL",
            evaluation=(
                f"Validation {'PASSED' if passed else 'FAILED'}. "
                f"{n_errors} error(s), {n_warnings} warning(s)."
            ),
            benchmark_context=(
                "Data validation is the first gate in a responsible AI pipeline. "
                "Catching bias pre-training is cheaper than post-deployment remediation."
            ),
            recommendation=(
                "All checks passed; proceed to training with confidence."
                if passed
                else "Resolve error-level issues before training. Review warnings."
            ),
            severity=sev,
            related_metrics=["representation_bias", "outcome_disparity"],
        )
    )

    # Add top issues
    for issue in issues[:3]:
        # _enum_str already unwraps Enum severities to their string value,
        # so no further .value unwrap is needed here. Validation uses the
        # vocabulary info/warning/error/critical; map the two terms that are
        # not explainer severities (error, warning) so an ERROR issue reads
        # as 'high' instead of falling through to the 'medium' default.
        i_sev = _enum_str(getattr(issue, "severity", "info")).lower()
        e_sev = _sev(
            {"error": "high", "warning": "medium"}.get(
                i_sev, i_sev if i_sev in _SEVERITY_ORDER else "medium"
            )
        )
        explanations.append(
            MetricExplanation(
                metric_name=f"Issue: {getattr(issue, 'issue_type', 'unknown')}",
                definition=getattr(issue, "message", ""),
                interpretation_guide=f"Severity: {i_sev}.",
                value=i_sev,
                evaluation=getattr(issue, "message", ""),
                benchmark_context="",
                recommendation=getattr(issue, "recommendation", "Review this issue.")
                or "Review this issue.",
                severity=e_sev,
                related_metrics=[],
            )
        )

    return ExplanationReport(
        title="Data Validation Explanation",
        summary=(
            f"Validation {'PASSED' if passed else 'FAILED'}. "
            f"{len(issues)} issue(s) found: {n_errors} errors, {n_warnings} warnings."
        ),
        explanations=explanations,
        severity=sev,
        recommendations=["Fix all error-level issues before proceeding to model training."]
        if not passed
        else ["Validation passed."],
    )


def _validation_not_reported(result: Any) -> ExplanationReport:
    """The explanation of a validation result that carries no pass/fail verdict."""
    n_issues = len(getattr(result, "issues", None) or [])
    statement = (
        f"{_COULD_NOT_CHECK}: this validation result reports no pass/fail verdict, so "
        f"it is neither a pass nor a failure ({n_issues} issue(s) recorded)."
    )
    return ExplanationReport(
        title="Data Validation Explanation",
        summary=statement + " This is not a finding that the data is ready for training.",
        explanations=[
            MetricExplanation(
                metric_name="Data Validation Result",
                definition=(
                    "Pre-training data validation checking representation balance, outcome "
                    "disparities, missing-value patterns, and label quality."
                ),
                interpretation_guide=(
                    "PASS: data meets all configured thresholds. FAIL: at least one "
                    "error-level issue detected. A result without a verdict is neither."
                ),
                value=_COULD_NOT_CHECK,
                evaluation=statement,
                benchmark_context=(
                    "Data validation is the first gate in a responsible AI pipeline. "
                    "Catching bias pre-training is cheaper than post-deployment remediation."
                ),
                recommendation="Run the data validation and explain its result.",
                severity=_UNKNOWN_SEV,
                related_metrics=["representation_bias", "outcome_disparity"],
            )
        ],
        severity=_UNKNOWN_SEV,
        recommendations=["Run the data validation before proceeding to model training."],
    )


def _gate_row_state(evaluation: Any) -> str:
    """The gate's own state for one metric row, from the resolver its reports use.

    G2 audit, 2026-12-01. This explanation read ``passed`` alone, and ``passed`` is
    False for a breach, a could-not-check, an inconclusive interval and a refused
    baseline alike, so every one of them was told to "Improve <metric> to meet the
    threshold", including a refused-baseline row whose value of 0.0 was already
    inside its threshold of 0.1. The gate's reports classify each row with
    ``_metric_row_state``; the explanation now asks the same function. An object
    it cannot read is classed by ``passed``, as before.
    """
    from vfairness.operations.cicd import gate as _gate

    try:
        return _gate._metric_row_state(evaluation)
    except (AttributeError, TypeError, ValueError):
        if getattr(evaluation, "passed", False):
            return _gate._ROW_PASS
        return _gate._ROW_FAIL if getattr(evaluation, "is_blocking", True) else _gate._ROW_WARN


def _gate_metric_advice(evaluation: Any, state: str) -> str:
    """What to do about one gate metric row, true of the row's own state."""
    from vfairness.operations.cicd import gate as _gate

    name = getattr(evaluation, "metric_name", "?")
    reason = getattr(evaluation, "message", "") or "no reason was recorded"
    if state == _gate._ROW_PASS:
        return "No action."
    if state == _gate._ROW_UNMEASURED:
        return (
            f"{name} could not be checked ({reason}). Supply data or a bound it can be "
            f"measured against; nothing about it passed or failed."
        )
    if state == _gate._ROW_INCONCLUSIVE:
        return (
            f"The data could not decide {name} against its threshold. Collect more "
            f"rows for the smallest groups before reading it either way."
        )
    if state == _gate._ROW_REFUSED:
        return (
            f"{name} is inside its threshold, and the gate refused it for another reason: {reason}"
        )
    return f"Improve {name} to meet the threshold."


def _explain_gate_decision(decision: Any) -> ExplanationReport:
    from vfairness.operations.cicd import gate as _gate

    explanations: List[MetricExplanation] = []
    # Three states (G2 audit, 2026-12-01): `getattr(decision, "approved",
    # False)` read a decision that reported no verdict as BLOCKED at high, and
    # a metric with no `passed` as a PASS. Absent is not reported.
    approved = _verdict(decision, "approved")
    status = getattr(decision, "status", None)
    evals = getattr(decision, "metric_evaluations", None) or []
    # One state per row. A row that reports no `passed` verdict is could not check
    # (None); every other row is classed by the gate's own resolver, so a breach,
    # a could-not-check, an inconclusive interval and a refused baseline are told
    # apart (G2-04 and G2-15, both 2026-12-01).
    verdicts = [_verdict(me, "passed") for me in evals]
    states = [None if v is None else _gate_row_state(me) for me, v in zip(evals, verdicts)]
    n_pass = sum(1 for s in states if s == _gate._ROW_PASS)
    n_unknown = sum(1 for s in states if s is None)
    # CONDITIONAL is an approval with something NOT checked: a non-blocking metric
    # could not be measured or the data could not decide it. It read "info", "Model
    # is cleared for deployment" and "All metrics pass." beside its own summary of
    # "1/2 metrics pass" (G2 audit, 2026-12-01). It is approved, so not "high".
    conditional = bool(approved) and (
        status is _gate.GateStatus.CONDITIONAL
        or bool(getattr(decision, "warnings", None))
        or n_pass < len(states)
    )
    if approved is None:
        sev: Severity = _UNKNOWN_SEV
    else:
        sev = ("medium" if conditional else "info") if approved else "high"
    if n_unknown:
        sev = _worst_severity(sev, _UNKNOWN_SEV)

    status_str = (
        getattr(status, "value", str(status))
        if status
        else ("not reported" if approved is None else ("approved" if approved else "blocked"))
    )
    if approved is None:
        gate_advice = (
            f"{_COULD_NOT_CHECK}: the decision reports no approval verdict, so it neither "
            "clears nor blocks the model. Re-run the gate."
        )
    elif not approved:
        gate_advice = "Model is blocked. Address the failing metrics before re-evaluating."
    elif conditional:
        gate_advice = (
            f"Model is approved with conditions: {len(states) - n_pass} of {len(states)} "
            f"metric(s) did not pass a check, because they could not be measured or the "
            f"data could not decide them. Read the warnings before deploying; nothing "
            f"here says those metrics are within their thresholds."
        )
    else:
        gate_advice = "Model is cleared for deployment. Continue monitoring in production."

    explanations.append(
        MetricExplanation(
            metric_name="Deployment Gate Decision",
            definition=(
                "Binary decision on whether the model meets fairness requirements for "
                "deployment. Evaluates configured metrics against thresholds."
            ),
            interpretation_guide=(
                "APPROVED: all blocking metrics pass. BLOCKED: at least one blocking "
                "metric fails. CONDITIONAL: non-blocking metrics have warnings."
            ),
            value=status_str.upper(),
            evaluation=f"Gate status: {status_str.upper()}.",
            benchmark_context=(
                "Deployment gates enforce organisational fairness standards. "
                "Google's Model Cards and Microsoft's Responsible AI Standard "
                "recommend automated fairness gates in CI/CD."
            ),
            recommendation=gate_advice,
            severity=sev,
            related_metrics=[],
        )
    )

    # Per-metric evaluations
    for me, state in zip(evals, states):
        if state is None:
            explanations.append(
                MetricExplanation(
                    metric_name=f"Gate Metric: {getattr(me, 'metric_name', '?')}",
                    definition=f"Evaluation of {getattr(me, 'metric_name', '?')} against threshold.",
                    interpretation_guide=f"Threshold: {getattr(me, 'threshold', 'N/A')}.",
                    value=getattr(me, "value", None),
                    evaluation=f"{_COULD_NOT_CHECK}: this metric reports no pass/fail verdict.",
                    benchmark_context="",
                    recommendation="Re-run the gate so this metric is evaluated.",
                    severity=_UNKNOWN_SEV,
                    related_metrics=[],
                )
            )
            continue
        m_passed = state == _gate._ROW_PASS
        explanations.append(
            MetricExplanation(
                metric_name=f"Gate Metric: {getattr(me, 'metric_name', '?')}",
                definition=f"Evaluation of {getattr(me, 'metric_name', '?')} against threshold.",
                interpretation_guide=f"Threshold: {getattr(me, 'threshold', 'N/A')}. Blocking: {getattr(me, 'is_blocking', True)}.",
                value=getattr(me, "value", None),
                evaluation=getattr(me, "message", "") or ("PASS" if m_passed else state.upper()),
                benchmark_context="",
                recommendation=_gate_metric_advice(me, state),
                severity="info"
                if m_passed
                else ("high" if getattr(me, "is_blocking", True) else "medium"),
                related_metrics=[],
            )
        )

    blocking = list(getattr(decision, "blocking_reasons", None) or [])
    warnings_ = list(getattr(decision, "warnings", None) or [])
    # "All metrics pass." only when every row PASSED and there was a row: a
    # decision with nothing blocking can still hold metrics nobody measured.
    if blocking:
        recommendations = blocking
    elif approved is None:
        recommendations = [
            f"{_COULD_NOT_CHECK}: no approval verdict and no blocking reason were reported."
        ]
    elif warnings_:
        recommendations = warnings_
    elif states and n_pass == len(states):
        recommendations = ["All metrics pass."]
    else:
        recommendations = [
            (
                f"{getattr(me, 'metric_name', '?')} reported no pass/fail verdict; re-run the gate."
                if state is None
                else _gate_metric_advice(me, state)
            )
            for me, state in zip(evals, states)
            if state != _gate._ROW_PASS
        ] or ["No metric was evaluated, so nothing passed."]
    return ExplanationReport(
        title="Fairness Gate Explanation",
        summary=(
            f"Gate status: {status_str.upper()}. {n_pass}/{len(evals)} metrics pass."
            + _unknown_tail(n_unknown, "metric(s) reported no pass/fail verdict")
        ),
        explanations=explanations,
        severity=sev,
        recommendations=recommendations,
    )


def _explain_experiment_result(result: Any) -> ExplanationReport:
    explanations: List[MetricExplanation] = []
    # THREE STATES. ``ExperimentResult.heterogeneity_detected`` is
    # Optional[bool]: None when the heterogeneity test could not run at all, and
    # the object's own ``__repr__`` prints "heterogeneity=not assessed" through
    # ``experiment._yes_no_not_assessed``. Read through `getattr(..., False)`
    # this handler answered "Heterogeneity not detected" and "Effects are
    # consistent; safe to deploy uniformly." for an experiment that ran no such
    # test. ``IntersectionEffect.significant`` is Optional[bool] for the same
    # reason (None when the p-value is not finite, so no test ran on that
    # intersection), and an untested intersection must not be counted as a
    # cleared one.
    het = _verdict(result, "heterogeneity_detected")
    # None, not 1.0 / 0.0, when the result does not carry the field (G2 audit,
    # 2026-12-01): an object with no fields read "Overall effect +0.0000
    # (p=1.0000)" and a heterogeneity verdict without its p-value "Heterogeneous
    # effects detected (p=1.0000)". An absent p-value is an untested overall
    # effect (see `_measured`), an absent effect is "not reported".
    het_p: Any = getattr(result, "heterogeneity_p_value", None)
    overall: Any = getattr(result, "overall_effect", None)
    overall_p: Any = getattr(result, "overall_p_value", None)
    overall_text = _num(overall, "+.4f")
    # ``overall_p_value`` is a THREE-STATE float, not a two-state one: the
    # producer sets NaN when both arms are constant and no test could be run.
    # See `_measured` for the reading this used to give.
    overall_p_measured = _measured(overall_p)
    overall_significant = overall_p_measured and float(overall_p) < 0.05
    effects = getattr(result, "intersection_effects", None)
    # A count nobody reported is not 0 (an object with no fields read "0
    # intersections analysed").
    n_ix_raw = getattr(result, "n_intersections", None)
    n_ix: Any = (
        n_ix_raw if n_ix_raw is not None else (len(effects) if effects is not None else None)
    )
    n_ix_text = "an unreported number of" if n_ix is None else str(n_ix)
    effects = effects or []
    n_untested = sum(1 for e in effects if _verdict(e, "significant") is None)

    # Report-level severity based on heterogeneity
    sev: Severity
    if het and any(
        is_measured(getattr(e, "effect", None))
        and getattr(e, "effect") < 0
        and _verdict(e, "significant") is True
        for e in effects
    ):
        sev = "high"
    elif het:
        sev = "medium"
    elif overall_significant:
        sev = "low"
    else:
        sev = "info"
    if het is None or n_untested or not overall_p_measured:
        # No verdict is not the all-clear a measured 'no heterogeneity' earns,
        # and neither is a set of intersections whose tests never ran, nor an
        # overall effect no test was run on.
        sev = _worst_severity(sev, _UNKNOWN_SEV)

    # The overall-effect card is labelled from its OWN values (effect
    # significance), not the report-level worst-item severity: heterogeneity
    # and harmed groups carry their own cards, and borrowing their severity
    # here would contradict this card's text.
    overall_card_sev: Severity = (
        "low" if overall_significant else ("info" if overall_p_measured else _UNKNOWN_SEV)
    )

    # Overall effect
    explanations.append(
        MetricExplanation(
            metric_name="Overall Treatment Effect",
            definition=(
                "Average difference between treatment and control outcomes, "
                "aggregated across all demographic groups."
            ),
            interpretation_guide=(
                "A positive value indicates the treatment improves the outcome on "
                "average.  Statistical significance (p < 0.05) provides evidence "
                "that the effect is real, not due to chance."
            ),
            value=overall if is_measured(overall) else None,
            evaluation=(
                f"Effect = {overall_text}, p = {overall_p:.4f} "
                f"({'significant' if overall_significant else 'not significant'})."
                if overall_p_measured
                else (
                    f"Effect = {overall_text}. Significance {_COULD_NOT_CHECK}: no overall "
                    "test was run, so no p-value was produced. This is not a finding that "
                    "the effect is real, and it is not a finding that it is absent."
                )
            ),
            benchmark_context=(
                "Compare with the per-intersection effects below to understand "
                "whether the overall average masks heterogeneity across groups."
            ),
            recommendation=(
                "Examine per-intersection effects before deploying."
                if het or het is None
                else "Effect is consistent across groups."
            ),
            severity=overall_card_sev,
            related_metrics=["heterogeneity_p_value"],
        )
    )

    # Heterogeneity
    explanations.append(
        MetricExplanation(
            metric_name="Heterogeneity Test",
            definition=(
                "One-way ANOVA (or Kruskal-Wallis) test of whether treatment "
                "effects differ significantly across demographic intersections."
            ),
            interpretation_guide=(
                "p < 0.05 indicates that the treatment does not affect all "
                "groups equally: some benefit more or less than others."
            ),
            value=het_p if is_measured(het_p) else None,
            evaluation=(
                f"Heterogeneity {_COULD_NOT_CHECK}: the test did not run, so no "
                f"p-value was produced across {n_ix_text} intersections. This is not a "
                "finding of consistent effects."
                if het is None
                else (
                    f"Heterogeneity {'DETECTED' if het else 'not detected'} "
                    f"(p = {_num(het_p, '.4f')}) across {n_ix_text} intersections."
                )
            ),
            benchmark_context=(
                "Athey & Imbens (2017) recommend routinely checking for "
                "heterogeneous treatment effects in controlled experiments."
            ),
            recommendation=(
                "Re-run the heterogeneity test on intersections with enough samples "
                "before deploying uniformly; as it stands consistency across groups "
                "has not been established."
                if het is None
                else "Treatment effects vary across groups: consider group-specific "
                "deployment or further investigation."
                if het
                else "Effects are consistent; safe to deploy uniformly."
            ),
            severity=_UNKNOWN_SEV if het is None else ("medium" if het else "info"),
            related_metrics=["overall_treatment_effect"],
        )
    )

    # Per-intersection highlights (significant only). An intersection whose
    # significance verdict is None had no test run on it, so it is neither
    # confirmed nor cleared: it stays out of `sig_effects` (there is no evidence
    # of harm) and is counted in `n_untested`, which is stated in the summary
    # and floors the report severity above the all-clear.
    sig_effects = [e for e in effects if _verdict(e, "significant") is True]
    harmed = [
        e
        for e in sig_effects
        if is_measured(getattr(e, "effect", None)) and getattr(e, "effect") < 0
    ]

    if harmed:
        for e in harmed:
            ix = getattr(e, "intersection", ("unknown",))
            explanations.append(
                MetricExplanation(
                    metric_name=f"Harmed Group: {ix}",
                    definition="Intersection where the treatment has a significant negative effect.",
                    interpretation_guide="Negative effect means the treatment worsens outcomes for this group.",
                    value=getattr(e, "effect", None),
                    evaluation=(
                        f"Effect = {_num(getattr(e, 'effect', None), '+.4f')}, "
                        f"d = {_num(getattr(e, 'effect_size_d', None), '.3f')}, "
                        f"p = {_num(getattr(e, 'p_value', None), '.4f')}."
                    ),
                    benchmark_context="|d| > 0.2 is a small effect, > 0.5 medium, > 0.8 large.",
                    recommendation=f"Investigate why {ix} is negatively affected before deploying.",
                    severity="high",
                    related_metrics=["overall_treatment_effect"],
                )
            )

    recs = []
    if het is None:
        recs.append(
            f"{_COULD_NOT_CHECK}: the heterogeneity test did not run, so it is "
            "unknown whether the treatment affects all groups equally. This is "
            "not a finding of consistent effects."
        )
    elif het:
        recs.append(
            f"Heterogeneous effects detected (p={_num(het_p, '.4f')}). Review per-group results."
        )
    if harmed:
        recs.append(f"{len(harmed)} group(s) harmed by treatment. Investigate before deploying.")
    if n_untested:
        recs.append(
            f"{_COULD_NOT_CHECK}: {n_untested} intersection(s) reported no significance "
            "verdict, so they were neither confirmed as harmed nor cleared."
        )
    if not overall_p_measured:
        # The NaN branch, which `overall_p >= 0.05` could never reach: it is
        # False for NaN, so an experiment that ran NO overall test fell through
        # to the `if not recs` fallback and was told "Results look consistent.
        # Proceed with deployment review." See `_measured`.
        recs.append(
            f"{_COULD_NOT_CHECK}: no overall significance test was run, so it is unknown "
            "whether the treatment effect is real. This is not a finding of consistency."
        )
    elif float(overall_p) >= 0.05:
        recs.append("Overall effect not significant. Consider extending the experiment.")
    if not recs:
        recs.append("Results look consistent. Proceed with deployment review.")

    return ExplanationReport(
        title="A/B Experiment Explanation",
        summary=(
            (
                f"Overall effect {overall_text} (p={overall_p:.4f}). "
                if overall_p_measured
                else f"Overall effect {overall_text} (significance: not assessed). "
            )
            + (
                f"{n_ix} intersections analysed. "
                if n_ix is not None
                else "Intersection count not reported. "
            )
            + f"Heterogeneity: {'not assessed' if het is None else ('YES' if het else 'no')}."
            + _unknown_tail(n_untested, "intersection(s) reported no significance verdict")
        ),
        explanations=explanations,
        severity=sev,
        recommendations=recs,
    )


# FairnessExplainer: the public facade


class FairnessExplainer:
    """Unified facade for explaining any vfairness result object.

    Uses a **registry pattern**: result types are matched by class name,
    avoiding circular imports.  Each major class also exposes a convenience
    ``get_explanation()`` method that delegates here.

    Examples
    --------
    >>> from vfairness.explainer import FairnessExplainer
    >>> report = bias_detector.full_audit()
    >>> explanation = FairnessExplainer.explain(report)
    >>> print(explanation)

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. An independent
    check has argued with that judgement and upheld it. The pin was sabotage-
    checked: it was shown to go red when the defect is reintroduced, so it can fail.
    This does NOT establish that its statistics are accurate, nor that the pin
    covers every scenario.

    Ledger row: fairness_explainer. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """

    _handlers: Dict[str, Callable[..., ExplanationReport]] = {
        "BiasAuditReport": _explain_bias_audit,
        "FeatureAnalysisReport": _explain_feature_analysis,
        "CalibrationReport": _explain_calibration,
        "ThresholdAnalysisReport": _explain_threshold_analysis,
        "ReweightingAnalysisReport": _explain_reweighting_analysis,
        "FairnessTrainingReport": _explain_training_report,
        "MultiscaleDriftResult": _explain_drift_result,
        "WindowMetrics": _explain_window_metrics,
        "DataValidationResult": _explain_validation_result,
        "GateDecision": _explain_gate_decision,
        "ExperimentResult": _explain_experiment_result,
    }

    # Public API

    @classmethod
    def explain(cls, obj: Any, **kwargs: Any) -> ExplanationReport:
        """Generate an educational explanation for *obj*.

        Parameters
        ----------
        obj : Any
            A result object produced by a vfairness analyzer or detector.
            Supported types: BiasAuditReport, FeatureAnalysisReport,
            CalibrationReport, ThresholdAnalysisReport,
            ReweightingAnalysisReport, FairnessTrainingReport,
            MultiscaleDriftResult, WindowMetrics, DataValidationResult,
            GateDecision.

            If *obj* has a ``get_explanation()`` method, it is called directly.

        Returns
        -------
        ExplanationReport
        """
        # 1. Try the registry by class name (+ MRO)
        for klass in type(obj).__mro__:
            handler = cls._handlers.get(klass.__name__)
            if handler is not None:
                return handler(obj, **kwargs)

        # 2. Duck-type: if the object itself has get_explanation()
        if hasattr(obj, "get_explanation"):
            return obj.get_explanation(**kwargs)

        raise TypeError(
            f"FairnessExplainer does not know how to explain "
            f"{type(obj).__name__!r}. Supported types: "
            f"{', '.join(sorted(cls._handlers))}."
        )

    @classmethod
    def can_explain(cls, obj: Any) -> bool:
        """Return True if *obj* is a supported result type."""
        for klass in type(obj).__mro__:
            if klass.__name__ in cls._handlers:
                return True
        return hasattr(obj, "get_explanation")

    @classmethod
    def register(cls, type_name: str, handler: Callable[..., ExplanationReport]) -> None:
        """Register a custom handler for a result type name."""
        cls._handlers[type_name] = handler

    @classmethod
    def registered_types(cls) -> List[str]:
        """Return a sorted list of registered type names."""
        return sorted(cls._handlers)
