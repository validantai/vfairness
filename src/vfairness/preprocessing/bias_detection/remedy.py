"""One finding-to-remedy map, and findings with one cause grouped (G-52).

Every finding gets a diagnosis class, read from what the data shows, and the
class names a remedy family; findings on the same protected attribute and
decision column with a representation shortfall among them form one group,
the shortfall its parent and the disparity, intersectional and quality
findings on it its children (counted once, kept visible). The library,
Pulse and, through the scan handler, the platform read this one map; the
platform's remedy-family map uses the same five classes and the
same words.

The classes follow the diagnosis sources of Suresh and Guttag (2021):

* ``data_collection``: a representation shortfall, or a gap read on small
  groups (under :data:`MIN_GROUP_N` rows) or with an interval that does not
  exclude no effect: more data decides it before any model change;
* ``feature_treatment``: a feature that tracks a protected attribute (a
  proxy, a feature distribution that differs by group, a measured historical
  association, the model's own use of the attribute);
* ``label_audit``: an outcome gap where a label check answered yes, or a
  finding about the labels or the target itself;
* ``measurement_repair``: data quality that differs by group;
* ``model_or_threshold``: a gap in the decisions with adequate data behind it.

Grouping follows the grouping and inhibition pattern of Prometheus
Alertmanager (pattern only, no code).

The control map (:data:`INTERVENTION_MAP`) is Pulse's former
``_INTERVENTION_MAP`` (``operations/pulse/recommend.py``), moved here as the
one map, with a diagnosis class on every entry and families added for
temporal, specification, intersectional and measurement findings, which used
to come back as "No mapped control".

References:
    - Suresh, H., & Guttag, J. (2021). A framework for understanding sources
      of harm throughout the machine learning life cycle. EAAMO.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

#: The five diagnosis classes, in the platform's vocabulary.
DIAGNOSIS_CLASSES = (
    "data_collection",
    "feature_treatment",
    "label_audit",
    "measurement_repair",
    "model_or_threshold",
)

#: The engine's smallest group for a reliable rate.
MIN_GROUP_N = 30

#: Finding kinds, in the platform's vocabulary (its finding-to-catalogue map).
FINDING_KINDS = (
    "representation_under",
    "representation_over",
    "disparity_outcome",
    "disparity_distribution",
    "disparity_quality",
    "disparity_intersectional",
    "historical_name_match",
    "proxy_correlation",
    "critical_issue",
    "adverse_impact_recorded",
)

#: Remedy family per diagnosis class: label, why, actions (business words).
REMEDY_FAMILIES: Dict[str, Dict[str, Any]] = {
    "data_collection": {
        "label": "Collect or rebalance data",
        "why": (
            "The group is small or the interval does not rule out no effect: more data "
            "decides it before any model change."
        ),
        "actions": [
            "Collect more records for the affected group, or check why it is missing from the data",
            "Reweight or resample the groups in training while more data is collected",
        ],
    },
    "feature_treatment": {
        "label": "Treat the feature",
        "why": "A feature tracks a protected attribute, so the model can use it as a stand-in.",
        "actions": [
            "Review whether the feature is needed for the decision, and drop or coarsen it if not",
            "Reduce its association with the protected attribute before training, and "
            "measure the gap again",
        ],
    },
    "label_audit": {
        "label": "Audit the labels",
        "why": (
            "The recorded outcomes may repeat past decisions, so the model learns the old gap."
        ),
        "actions": [
            "Audit how the outcome labels were recorded for systematic group differences",
            "Relabel a sample with a reviewed procedure, or train against a label that does "
            "not carry the old decisions",
        ],
    },
    "measurement_repair": {
        "label": "Repair the measurement",
        "why": (
            "Data quality differs by group: missing or noisier values for one group distort "
            "everything built on them."
        ),
        "actions": [
            "Find where values go missing or are recorded differently for the affected "
            "group, and fix the collection",
            "Report results for the group with the missing data made visible, never "
            "silently imputed",
        ],
    },
    "model_or_threshold": {
        "label": "Adjust the model or its threshold",
        "why": "The gap is in the decisions themselves and the data behind it is adequate.",
        "actions": [
            "Train with a fairness constraint for the gap the plan judges, and compare "
            "accuracy before and after",
            "Review the decision threshold per group, and record which fairness definition "
            "the change serves",
        ],
    },
}

#: Detected bias type to its control: what to do, which mechanism implements
#: it, the pipeline stage and the diagnosis class. Moved from Pulse (G-52).
INTERVENTION_MAP: Dict[str, Dict[str, str]] = {
    "representation": {
        "title": "Rebalance representation",
        "control": "Reweighting or resampling under-represented groups",
        "mechanism": "vfairness.post_processing.reweighting / pre-processing resample",
        "stage": "pre-processing",
        "how": "Reweight training rows so each group's effective size meets the "
        "minimum, or collect more data for the named small groups before relying "
        "on the model.",
        "diagnosisClass": "data_collection",
    },
    "proxy": {
        "title": "Cut proxy leakage",
        "control": "Suppress or transform proxy features",
        "mechanism": "vfairness.preprocessing.feature_engineering.FeatureSuppressor",
        "stage": "pre-processing",
        "how": "Remove or decorrelate the named proxy columns; dropping the "
        "protected attribute alone is not enough while proxies remain.",
        "diagnosisClass": "feature_treatment",
    },
    "historical": {
        "title": "Break the historical pattern",
        "control": "Relabel / reweight outcomes encoding past discrimination",
        "mechanism": "vfairness.post_processing.reweighting + label audit",
        "stage": "pre-processing",
        "how": "Audit the labels that encode the historical pattern; reweight or "
        "re-source them so the model does not learn the inherited bias.",
        "diagnosisClass": "label_audit",
    },
    "disparity": {
        "title": "Equalize the decision",
        "control": "Group-aware threshold optimization",
        "mechanism": "vfairness.post_processing.threshold_optimization",
        "stage": "post-processing",
        "how": "Tune per-group decision thresholds to equalize the chosen "
        "fairness metric while holding overall accuracy.",
        "diagnosisClass": "model_or_threshold",
    },
    "calibration": {
        "title": "Calibrate within groups",
        "control": "Per-group calibration",
        "mechanism": "vfairness.post_processing.calibration",
        "stage": "post-processing",
        "how": "Fit a per-group calibration map so a given score means the same "
        "thing for every group.",
        "diagnosisClass": "model_or_threshold",
    },
    "intersectional": {
        "title": "Treat each intersection",
        "control": "Disparity controls per intersecting group",
        "mechanism": "vfairness.post_processing.threshold_optimization, per intersection",
        "stage": "post-processing",
        "how": "Run the disparity controls per intersection rather than on the marginal "
        "attributes, and collect more data first for any intersection too small to read.",
        "diagnosisClass": "model_or_threshold",
    },
    "measurement": {
        "title": "Repair the measurement",
        "control": "Fix how the feature or outcome is recorded for the affected group",
        "mechanism": "data collection and instrumentation (upstream of any model control)",
        "stage": "data collection",
        "how": "Find where values go missing or are recorded differently for the affected "
        "group and fix the collection; report the group with its missing data visible, "
        "never silently imputed.",
        "diagnosisClass": "measurement_repair",
    },
    "temporal": {
        "title": "Re-validate over time",
        "control": "Per-period re-validation and monitoring of the group gap",
        "mechanism": "vfairness.preprocessing.bias_detection.detect_temporal_drift + monitoring",
        "stage": "monitoring",
        "how": "Re-validate the decisions on the recent period, retrain or recalibrate when "
        "the group gap has moved, and monitor the gap per period with an alert.",
        "diagnosisClass": "model_or_threshold",
    },
    "specification": {
        "title": "Audit the target",
        "control": "Check that the outcome measures what the decision is about",
        "mechanism": "vfairness.preprocessing.bias_detection.detect_specification_bias + "
        "label audit",
        "stage": "problem formulation",
        "how": "Check the outcome for construct validity, leakage and a proxy target; "
        "replace a target that stands in for something else before tuning any model.",
        "diagnosisClass": "label_audit",
    },
}

#: Bias-type synonyms that route to an intervention family. Whole-word, in
#: order. The KEY is the intervention; the values are the detected-category
#: names that legitimately mean it.
BIAS_TYPE_SYNONYMS: Dict[str, List[str]] = {
    "representation": [
        "representation",
        "representation bias",
        "sample size",
        "underrepresentation",
        "coverage",
    ],
    "proxy": ["proxy", "proxy leakage", "redundant encoding", "surrogate"],
    "historical": [
        "historical",
        "historical bias",
        "label bias",
        "label_bias",
        "legacy bias",
        "inherited bias",
    ],
    "disparity": [
        "disparity",
        "outcome disparity",
        "demographic parity",
        "adverse impact",
        "selection rate",
    ],
    "calibration": ["calibration", "calibration bias", "miscalibration", "score calibration"],
    "intersectional": ["intersectional", "intersectional disparity", "intersectional bias"],
    "measurement": ["measurement", "measurement bias", "data quality"],
    "temporal": ["temporal", "temporal drift", "drift", "temporal bias"],
    "specification": ["specification", "specification bias", "target leakage"],
}

#: Bias types known to have no intervention family, with the reason.
BIAS_TYPES_WITHOUT_CONTROL: Dict[str, str] = {
    "multicalibration": (
        "Multicalibration is a stronger requirement than per-group calibration (it holds "
        "across a whole family of overlapping subgroups). The per-group calibration "
        "control does not satisfy it; see the multicalibration boosting literature."
    ),
    "recalibration_error": (
        "A recalibration error is a defect in a fitted calibration map, not a bias family. "
        "Refit or re-validate the existing map before adding another control."
    ),
}


def _finite(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _crosses_zero(ci: Any) -> bool:
    if not isinstance(ci, (list, tuple)) or len(ci) != 2:
        return False
    lo, hi = _finite(ci[0]), _finite(ci[1])
    return lo is not None and hi is not None and lo <= 0 <= hi


def _is_thin_evidence(
    sample_sizes: Optional[Mapping[Any, Any]] = None, intervals: Iterable[Any] = ()
) -> bool:
    """Small groups (under :data:`MIN_GROUP_N` rows), or an interval that does
    not exclude no effect: the platform's ``isThinEvidence``."""
    sizes = [v for v in (_finite(n) for n in (sample_sizes or {}).values()) if v is not None]
    if sizes and min(sizes) < MIN_GROUP_N:
        return True
    return any(_crosses_zero(ci) for ci in intervals)


def diagnosis_class(
    kind: Optional[str],
    *,
    thin_evidence: bool = False,
    label_check_yes: bool = False,
    name_prior: bool = False,
) -> Optional[str]:
    """The diagnosis class of one finding of ``kind`` (a :data:`FINDING_KINDS`
    word), or None when nothing is measured (a name-only prior, a critical
    issue, an unknown kind). Same rule as the platform's ``diagnosisClassOf``."""
    if name_prior:
        return None
    if kind in ("representation_under", "representation_over"):
        return "data_collection"
    if kind == "disparity_quality":
        return "measurement_repair"
    if kind in ("proxy_correlation", "disparity_distribution", "historical_name_match"):
        return "feature_treatment"
    if kind in ("disparity_outcome", "disparity_intersectional", "adverse_impact_recorded"):
        if thin_evidence:
            return "data_collection"
        return "label_audit" if label_check_yes else "model_or_threshold"
    return None


def _remedy_family(diagnosis: Optional[str]) -> Optional[Dict[str, Any]]:
    """The remedy family of a diagnosis class, with the class, or None."""
    if diagnosis not in REMEDY_FAMILIES:
        return None
    fam = REMEDY_FAMILIES[str(diagnosis)]
    return {
        "diagnosis_class": diagnosis,
        "label": fam["label"],
        "why": fam["why"],
        "actions": list(fam["actions"]),
    }


_CHILD_KINDS = frozenset(
    {
        "disparity_outcome",
        "disparity_intersectional",
        "disparity_quality",
        "adverse_impact_recorded",
    }
)
_SPLIT = re.compile(r"\s*(?:\sx\s|×|\*|&|\+|,|\|)\s*")


def _touches(attr: str, parent: str) -> bool:
    """An intersection named "race x sex", "race*sex", "race & sex" or "race, sex"
    includes "sex"."""
    if attr == parent:
        return True
    return parent in [t.strip() for t in _SPLIT.split(attr)]


def group_finding_records(
    findings: Sequence[Mapping[str, Any]], decision_column: Optional[str] = None
) -> Dict[str, Any]:
    """Findings with one cause grouped, on plain records (G-52).

    Each record needs ``id``, ``kind`` (a :data:`FINDING_KINDS` word) and
    ``attribute``; ``name_prior`` True keeps a record out of every group. For
    every attribute with a representation shortfall, the disparity,
    intersectional and quality findings on it (or on an intersection that
    includes it) join that shortfall as children, under ``group_id``
    ``"group:<attribute>|<decision column>"``; every other finding stands
    alone under ``"single:<id>"``. Same algorithm as the platform's
    ``groupFindings``.

    Returns ``groups`` (``group_id``, ``parent`` id, ``children`` ids) and
    ``place`` (id to ``group_id``, ``role`` parent|child|single, ``parent_id``).
    """
    place: Dict[str, Dict[str, Any]] = {}
    groups: List[Dict[str, Any]] = []
    taken: set = set()

    def attr_of(f: Mapping[str, Any]) -> Optional[str]:
        a = f.get("attribute")
        return str(a).strip() if a is not None and str(a).strip() else None

    for parent in findings:
        if parent.get("kind") != "representation_under" or parent.get("name_prior"):
            continue
        attr = attr_of(parent)
        pid = str(parent.get("id"))
        if not attr or pid in taken:
            continue
        group_id = f"group:{attr}|{decision_column or ''}"
        if any(g["group_id"] == group_id for g in groups):
            continue
        children = [
            f
            for f in findings
            if str(f.get("id")) != pid
            and str(f.get("id")) not in taken
            and f.get("kind") in _CHILD_KINDS
            and not f.get("name_prior")
            and attr_of(f) is not None
            and _touches(str(attr_of(f)), attr)
        ]
        if not children:
            continue
        taken.add(pid)
        place[pid] = {"group_id": group_id, "role": "parent", "parent_id": None}
        for c in children:
            cid = str(c.get("id"))
            taken.add(cid)
            place[cid] = {"group_id": group_id, "role": "child", "parent_id": pid}
        groups.append(
            {
                "group_id": group_id,
                "attribute": attr,
                "decision_column": decision_column,
                "parent": pid,
                "children": [str(c.get("id")) for c in children],
            }
        )
    for f in findings:
        fid = str(f.get("id"))
        if fid not in place:
            place[fid] = {"group_id": f"single:{fid}", "role": "single", "parent_id": None}
    return {"groups": groups, "place": place}


#: Diagnosis class of the bias types Pulse reports that are not detector
#: results (the detector's own findings are read from what they measured).
BIAS_TYPE_DIAGNOSIS: Dict[str, str] = {
    "temporal": "model_or_threshold",
    "specification": "label_audit",
    "label_baserate_skew": "label_audit",
    "annotator_disagreement": "label_audit",
    "calibration_disparity": "model_or_threshold",
    "cohort_error_concentration": "model_or_threshold",
    "individual_fairness": "model_or_threshold",
    "inequality_index": "model_or_threshold",
    # The model takes the protected attribute itself: treat that input.
    "counterfactual_flip": "feature_treatment",
}

_MODULES = (
    ("representation", "representation_findings"),
    ("disparity", "disparity_findings"),
    ("proxy", "proxy_findings"),
    ("historical", "historical_findings"),
)
_DISPARITY_KIND = {
    "outcome": "disparity_outcome",
    "distribution": "disparity_distribution",
    "quality": "disparity_quality",
    "intersectional": "disparity_intersectional",
}


def _as_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    to_dict = getattr(obj, "to_dict", None)
    return dict(to_dict()) if callable(to_dict) else {}


def _record(
    module: str, index: int, fd: Mapping[str, Any], label_check_yes: bool
) -> Dict[str, Any]:
    kind: Optional[str] = None
    attribute: Optional[str] = None
    feature: Optional[str] = None
    name_prior = False
    thin = False
    if module == "representation":
        attribute = fd.get("attribute")
        if fd.get("underrepresented_groups"):
            kind = "representation_under"
        elif fd.get("overrepresented_groups"):
            kind = "representation_over"
    elif module == "disparity":
        dtype = fd.get("disparity_type")
        dtype = getattr(dtype, "value", dtype)
        kind = _DISPARITY_KIND.get(str(dtype))
        attribute = fd.get("protected_attribute")
        feature = fd.get("feature")
        thin = _is_thin_evidence(
            fd.get("sample_sizes"), (fd.get("confidence_interval"), fd.get("shortfall_ci"))
        )
    elif module == "proxy":
        kind = "proxy_correlation"
        attribute = fd.get("protected_attribute")
        feature = fd.get("feature")
        name_prior = fd.get("evidence_kind") == "name_prior"
    elif module == "historical":
        kind = "historical_name_match"
        feature = fd.get("feature")
        attribute = feature
        name_prior = fd.get("evidence_kind") != "measured_association"
    cls = diagnosis_class(
        kind, thin_evidence=thin, label_check_yes=label_check_yes, name_prior=name_prior
    )
    fam = _remedy_family(cls)
    return {
        "id": f"{module}:{index}",
        "module": module,
        "index": index,
        "kind": kind,
        "attribute": None if attribute is None else str(attribute),
        "feature": None if feature is None else str(feature),
        "name_prior": name_prior,
        "thin_evidence": thin,
        "diagnosis_class": cls,
        "remedy_family": None if fam is None else fam["label"],
        "diagnosis_reason": (
            "a name-only prior: nothing was measured, so no remedy is proposed"
            if name_prior
            else "no measured finding to diagnose"
            if cls is None
            else "small groups or an interval that does not exclude no effect"
            if thin and cls == "data_collection"
            else "a label check answered yes"
            if label_check_yes and cls == "label_audit"
            else f"read from the finding's kind ({kind})"
        ),
    }


def finding_records(report: Any, *, label_check_yes: bool = False) -> List[Dict[str, Any]]:
    """One record per detector finding of ``report`` with its diagnosis class.

    ``report`` is a :class:`BiasAuditReport` or its ``to_dict()``. Each record
    has ``id`` (``"<module>:<index>"``, the finding's position in that
    module's list), ``kind``, ``attribute``, ``feature``, ``name_prior``,
    ``thin_evidence``, ``diagnosis_class``, ``remedy_family`` (its label) and
    ``diagnosis_reason``. ``label_check_yes``: the user (or a label check) says
    the recorded outcomes may repeat past decisions, which sends an adequate
    outcome gap to a label audit instead of the model.
    """
    data = _as_dict(report)
    out: List[Dict[str, Any]] = []
    for module, key in _MODULES:
        items = data.get(key) if data else getattr(report, key, None)
        for i, item in enumerate(items or []):
            out.append(_record(module, i, _as_dict(item), label_check_yes))
    return out


def group_findings(
    report: Any,
    *,
    decision_column: Optional[str] = None,
    label_check_yes: bool = False,
) -> Dict[str, Any]:
    """Diagnosis class, remedy family and cause group of every finding (G-52).

    Args:
        report: A :class:`BiasAuditReport` or its ``to_dict()``.
        decision_column: The column the decisions are in; part of the group
            key ``"group:<attribute>|<decision column>"``.
        label_check_yes: See :func:`finding_records`.

    Returns:
        ``findings`` (the records of :func:`finding_records`, each with
        ``group_id``, ``role`` parent|child|single and ``parent_id``),
        ``groups`` (``group_id``, ``attribute``, ``decision_column``,
        ``parent`` id, ``children`` ids), ``cause_count`` (each group once,
        every other finding once; a record with no finding kind, such as an
        adequate or insufficient-data representation result, and a name-only
        prior, which measured nothing, are not causes),
        ``remedy_families`` (the families the
        findings name, with why and actions) and ``decision_column``.
    """
    records = finding_records(report, label_check_yes=label_check_yes)
    grouped = group_finding_records(records, decision_column)
    for r in records:
        r.update(grouped["place"][r["id"]])
    families = sorted({r["diagnosis_class"] for r in records if r["diagnosis_class"]})
    # Only records that ARE findings are causes. A representation result graded
    # adequate, or insufficient_data, has no kind: counting it made a report with
    # no bias read as one cause, and a could-not-check read as a cause (P2 audit).
    # A name prior keeps its kind but measured nothing (G2 audit, 2026-12-01): a
    # no-bias audit with a zip_code and a credit_score column read cause_count 2
    # while the detector counted 0 findings. The platform's own count leaves
    # name priors out the same way.
    return {
        "findings": records,
        "groups": grouped["groups"],
        "cause_count": len(
            {r["group_id"] for r in records if r["kind"] is not None and not r["name_prior"]}
        ),
        "remedy_families": {c: _remedy_family(c) for c in families},
        "decision_column": decision_column,
    }
